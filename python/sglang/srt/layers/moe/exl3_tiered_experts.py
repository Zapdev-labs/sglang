# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU 3-tier (Multi-GPU VRAM -> Exclusive Pinned RAM -> Chunked Zero-Copy Storage)
EXL3 routed-expert engine for Ergo.

Designed to scale seamlessly from 1x A40 (48 GB) to 4x/8x A40 (192-384 GB VRAM + 200+ GB RAM):
- On 4x A40 with Ergo 2.2 bpw (254.7 GiB routed experts):
    * GPU 0 holds ~16 GiB expert VRAM + resident attention/shared/head + KV cache.
    * Peer GPUs 1..3 each hold ~42 GiB expert VRAM (total ~142 GiB = 142/256 experts/layer in VRAM!).
    * Pinned System RAM holds the remaining ~114/256 experts/layer (~113 GiB) -> ZERO DISK I/O!
    * Parallel 4-GPU expert execution: broadcasts tiny activations (16 KB/token), runs each GPU's
      resident experts simultaneously on per-GPU CUDA streams, streams any RAM-resident experts
      across all 4 PCIe Gen4 links in parallel (40-60 GB/s aggregate), and reduces partial sums!
- On 1x A40: automatically degrades to single-GPU 3-tier VRAM -> Exclusive RAM -> 8 MiB chunked pread.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
import json
import logging
import os
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.ops.activation.activation import relu2
from sglang.srt.layers.moe.exl3_fused_kernels import (
    fused_relu2_inplace_,
    fused_rmsnorm_scale_weighted_reduce1,
    fused_rmsnorm_scale_weighted_scatter_add,
)
from sglang.srt.layers.quantization.exl3 import (
    CODEBOOK_MCG,
    CODEBOOK_MUL1,
    CODEBOOK_NAME_TO_ID,
    EXL3_TILE,
    exl3_matmul,
    get_exl3_ext,
)

logger = logging.getLogger(__name__)

_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_LIBC.pread.restype = ctypes.c_ssize_t

_READ_CHUNK_BYTES = int(os.environ.get("SGLANG_EXL3_READ_CHUNK_MB", "8")) << 20


def _detect_cgroup_ram_bytes() -> Optional[int]:
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            val = open(p).read().strip()
            if val.isdigit():
                n = int(val)
                if 0 < n < (1 << 50):
                    return n
        except OSError:
            continue
    return None


@dataclass(frozen=True)
class _TensorSlice:
    offset: int
    nbytes: int
    shape: Tuple[int, ...]


@dataclass(frozen=True)
class _ExpertDiskEntry:
    up_trellis: _TensorSlice
    up_suh: _TensorSlice
    up_svh: _TensorSlice
    dn_trellis: _TensorSlice
    dn_suh: _TensorSlice
    dn_svh: _TensorSlice


@dataclass(frozen=True)
class ExpertViews:
    up_trellis: torch.Tensor
    up_suh: torch.Tensor
    up_svh: torch.Tensor
    dn_trellis: torch.Tensor
    dn_suh: torch.Tensor
    dn_svh: torch.Tensor


class _LayerExpertLayout:
    """Byte layout of one packed expert inside a flat uint8 slot buffer for layer L."""

    def __init__(self, sample: _ExpertDiskEntry) -> None:
        self.up_trellis_shape = sample.up_trellis.shape
        self.up_suh_shape = sample.up_suh.shape
        self.up_svh_shape = sample.up_svh.shape
        self.dn_trellis_shape = sample.dn_trellis.shape
        self.dn_suh_shape = sample.dn_suh.shape
        self.dn_svh_shape = sample.dn_svh.shape

        off = 0
        self.slices: List[Tuple[str, int, int]] = []
        for name, ts in (
            ("up_trellis", sample.up_trellis),
            ("up_suh", sample.up_suh),
            ("up_svh", sample.up_svh),
            ("dn_trellis", sample.dn_trellis),
            ("dn_suh", sample.dn_suh),
            ("dn_svh", sample.dn_svh),
        ):
            off = (off + 15) & ~15
            self.slices.append((name, off, ts.nbytes))
            off += ts.nbytes
        self.total_bytes = (off + 15) & ~15
        self._by_name = {name: (s, n) for name, s, n in self.slices}

    def views_from_flat(self, buf: torch.Tensor) -> ExpertViews:
        def _v(name: str, dtype: torch.dtype, shape: Tuple[int, ...]) -> torch.Tensor:
            s, n = self._by_name[name]
            return buf[s : s + n].view(dtype).view(shape)

        return ExpertViews(
            up_trellis=_v("up_trellis", torch.int16, self.up_trellis_shape),
            up_suh=_v("up_suh", torch.float16, self.up_suh_shape),
            up_svh=_v("up_svh", torch.float16, self.up_svh_shape),
            dn_trellis=_v("dn_trellis", torch.int16, self.dn_trellis_shape),
            dn_suh=_v("dn_suh", torch.float16, self.dn_suh_shape),
            dn_svh=_v("dn_svh", torch.float16, self.dn_svh_shape),
        )


def _parse_safetensors_header(path: str) -> Tuple[int, Dict[str, dict]]:
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return 8 + header_len, header


def _pread_into_ptr(fd: int, dst_ptr: int, file_offset: int, nbytes: int) -> None:
    done = 0
    while done < nbytes:
        rc = _LIBC.pread(fd, ctypes.c_void_p(dst_ptr + done), nbytes - done, file_offset + done)
        if rc < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        if rc == 0:
            raise EOFError(f"Unexpected EOF at offset {file_offset + done} (fd={fd})")
        done += rc


class _LayerTierState:
    """Per-layer disk index + Multi-GPU VRAM pools + Exclusive Pinned RAM pool."""

    def __init__(
        self,
        layer_id: int,
        file_path: str,
        fd: int,
        entries: List[_ExpertDiskEntry],
        layout: _LayerExpertLayout,
        num_gpus: int,
    ) -> None:
        self.layer_id = layer_id
        self.file_path = file_path
        self.fd = fd
        self.entries = entries
        self.layout = layout
        self.num_gpus = num_gpus
        self.hit_counts: List[int] = [0] * len(entries)

        # Per-GPU VRAM pools: gpu_idx -> [slots, total_bytes] uint8
        self.gpu_pools: List[Optional[torch.Tensor]] = [None] * num_gpus
        self.gpu_views: List[List[ExpertViews]] = [[] for _ in range(num_gpus)]
        self.gpu_lrus: List[OrderedDict[int, int]] = [OrderedDict() for _ in range(num_gpus)]
        self.gpu_free_slots: List[List[int]] = [[] for _ in range(num_gpus)]
        # Fast O(1) lookup: expert_id -> (gpu_idx, slot_idx)
        self.expert_gpu_loc: Dict[int, Tuple[int, int]] = {}

        # Tier-2 Exclusive Pinned RAM pool
        self.ram_pool: Optional[torch.Tensor] = None
        self.ram_lru: OrderedDict[int, int] = OrderedDict()
        self.ram_free_slots: List[int] = []

        # Replicated expert_output_norm.scale per GPU (512 MB total across 63 layers)
        self.ex_norm_per_gpu: List[Optional[torch.Tensor]] = [None] * num_gpus

    def allocate_caches(
        self,
        gpu_slots_per_dev: List[int],
        num_ram_slots: int,
        devices: List[torch.device],
    ) -> None:
        tb = self.layout.total_bytes
        for g, (slots, dev) in enumerate(zip(gpu_slots_per_dev, devices)):
            if slots > 0:
                pool = torch.empty((slots, tb), dtype=torch.uint8, device=dev)
                self.gpu_pools[g] = pool
                self.gpu_views[g] = [self.layout.views_from_flat(pool[i]) for i in range(slots)]
                self.gpu_free_slots[g] = list(range(slots - 1, -1, -1))
        if num_ram_slots > 0:
            pin = devices[0].type == "cuda"
            self.ram_pool = torch.empty(
                (num_ram_slots, tb), dtype=torch.uint8, device="cpu", pin_memory=pin
            )
            self.ram_free_slots = list(range(num_ram_slots - 1, -1, -1))


class Exl3TieredExpertStore:
    """Multi-GPU 3-tier EXL3 routed-expert cache & parallel execution engine for Ergo."""

    def __init__(
        self,
        model_dir: str,
        num_hidden_layers: int,
        num_dense_blocks: int,
        num_experts: int,
        top_k: int,
        device: torch.device,
        codebook: str = "mul1",
        gpu_cache_gb: Optional[float] = None,
        ram_cache_gb: Optional[float] = None,
        io_threads: Optional[int] = None,
    ) -> None:
        self.model_dir = model_dir
        self.num_hidden_layers = num_hidden_layers
        self.num_dense_blocks = num_dense_blocks
        self.num_experts = num_experts
        self.top_k = top_k
        self.device = device
        self.codebook_id = CODEBOOK_NAME_TO_ID.get(codebook, CODEBOOK_MUL1)
        self._mcg = self.codebook_id == CODEBOOK_MCG
        self._mul1 = self.codebook_id == CODEBOOK_MUL1
        self._promote_margin = int(os.environ.get("SGLANG_EXL3_PROMOTE_MARGIN", "3"))
        self.fadv_dontneed = os.environ.get("SGLANG_EXL3_FADV_DONTNEED", "1") == "1"

        # Detect all available GPUs (supports 1x, 2x, 4x, 8x A40 seamlessly!)
        if device.type == "cuda":
            avail_gpus = torch.cuda.device_count()
            req_gpus = int(os.environ.get("SGLANG_EXL3_NUM_GPUS", str(avail_gpus)))
            self.num_gpus = max(1, min(avail_gpus, req_gpus))
            self.devices = [torch.device(f"cuda:{i}") for i in range(self.num_gpus)]
        else:
            self.num_gpus = 1
            self.devices = [device]

        if gpu_cache_gb is None:
            gpu_cache_gb = float(
                os.environ.get(
                    "SGLANG_EXL3_GPU_CACHE_GB",
                    "16.0" if device.type == "cuda" else "0.0",
                )
            )
        peer_gpu_cache_gb = float(os.environ.get("SGLANG_EXL3_PEER_GPU_CACHE_GB", "42.0"))

        if ram_cache_gb is None:
            env_ram = os.environ.get("SGLANG_EXL3_RAM_CACHE_GB")
            if env_ram is not None:
                ram_cache_gb = float(env_ram)
            else:
                cg = _detect_cgroup_ram_bytes()
                if cg is not None:
                    # Leave 28 GiB headroom for OS, Python, SGLang processes, and 4 GiB CPU embeddings.
                    ram_cache_gb = max(16.0, (cg / (1024**3)) - 28.0)
                else:
                    ram_cache_gb = 18.0

        if io_threads is None:
            io_threads = int(os.environ.get("SGLANG_EXL3_IO_THREADS", "16"))

        self.gpu0_cache_bytes = int(max(0.0, gpu_cache_gb) * (1024**3))
        self.peer_gpu_cache_bytes = int(max(0.0, peer_gpu_cache_gb) * (1024**3))
        self.ram_cache_bytes = int(max(0.0, ram_cache_gb) * (1024**3))
        self.io_threads = max(1, io_threads)

        self.layers: Dict[int, _LayerTierState] = {}
        self._io_streams = [
            torch.cuda.Stream(device=d) if d.type == "cuda" else None
            for d in self.devices
        ]
        self._compute_streams = [
            torch.cuda.Stream(device=d) if d.type == "cuda" else None
            for d in self.devices
        ]
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.io_threads, thread_name_prefix="exl3-io"
        )
        self._fadv_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="exl3-fadv"
        )

        # Telemetry
        self.stat_gpu_hits = 0
        self.stat_ram_hits = 0
        self.stat_nvme_reads = 0
        self.stat_nvme_bytes = 0
        self._last_log_t = time.monotonic()

        self._index_checkpoint()
        self._allocate_pools()

        preload_default = "1" if self.num_gpus > 1 else "0"
        if os.environ.get("SGLANG_EXL3_PRELOAD", preload_default) == "1":
            self.preload_all_experts()

        atexit.register(self.close)

    def _index_checkpoint(self) -> None:
        t0 = time.monotonic()
        for lid in range(self.num_dense_blocks, self.num_hidden_layers):
            fpath = os.path.join(self.model_dir, f"layer-{lid:03d}.safetensors")
            if not os.path.isfile(fpath):
                fpath = os.path.join(
                    self.model_dir, f"model-{lid + 2:05d}-of-00066.safetensors"
                )
            if not os.path.isfile(fpath):
                raise FileNotFoundError(
                    f"Missing EXL3 layer {lid} file in {self.model_dir}"
                )
            data_start, header = _parse_safetensors_header(fpath)
            fd = os.open(fpath, os.O_RDONLY)
            entries: List[_ExpertDiskEntry] = []
            pfx = f"layers.{lid}.feed_forward."
            use_experts_prefix = f"{pfx}experts.0.up_proj.trellis" in header
            for e in range(self.num_experts):
                def _get(key: str) -> _TensorSlice:
                    meta = header.get(key)
                    if meta is None:
                        raise KeyError(f"Missing tensor {key} in {fpath}")
                    s, end = meta["data_offsets"]
                    return _TensorSlice(
                        offset=data_start + s,
                        nbytes=end - s,
                        shape=tuple(meta["shape"]),
                    )

                if use_experts_prefix:
                    up_k = f"{pfx}experts.{e}.up_proj"
                    dn_k = f"{pfx}experts.{e}.down_proj"
                else:
                    up_k = f"{pfx}up_proj.{e}"
                    dn_k = f"{pfx}down_proj.{e}"

                entries.append(
                    _ExpertDiskEntry(
                        up_trellis=_get(f"{up_k}.trellis"),
                        up_suh=_get(f"{up_k}.suh"),
                        up_svh=_get(f"{up_k}.svh"),
                        dn_trellis=_get(f"{dn_k}.trellis"),
                        dn_suh=_get(f"{dn_k}.suh"),
                        dn_svh=_get(f"{dn_k}.svh"),
                    )
                )
            layout = _LayerExpertLayout(entries[0])
            self.layers[lid] = _LayerTierState(
                lid, fpath, fd, entries, layout, self.num_gpus
            )

        elapsed = (time.monotonic() - t0) * 1000.0
        total_disk_gb = sum(
            st.layout.total_bytes * self.num_experts for st in self.layers.values()
        ) / (1024**3)
        logger.info(
            "EXL3 indexed %d MoE layers (%d experts, %.1f GiB on disk) across %d GPU(s) in %.1f ms",
            len(self.layers),
            len(self.layers) * self.num_experts,
            total_disk_gb,
            self.num_gpus,
            elapsed,
        )

    def _allocate_pools(self) -> None:
        if not self.layers:
            return
        max_expert_bytes = max(st.layout.total_bytes for st in self.layers.values())
        one_expert_all_layers = sum(st.layout.total_bytes for st in self.layers.values())

        # Per-GPU staging slots (for RAM->GPU streaming & double-buffered prefill ring across all GPUs!)
        self._num_staging_per_gpu = max(8, self.top_k // self.num_gpus + 4)
        self._num_staging = self._num_staging_per_gpu * self.num_gpus
        pin = self.devices[0].type == "cuda"
        self._gpu_staging = [
            torch.empty(
                (self._num_staging_per_gpu, max_expert_bytes),
                dtype=torch.uint8,
                device=dev,
            )
            for dev in self.devices
        ]
        self._host_bounce = torch.empty(
            (self._num_staging, max_expert_bytes),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=pin,
        )

        # Pre-allocate per-GPU scratch buffers for zero-alloc decode & DSpark verify (m <= 16).
        sample_layout = next(iter(self.layers.values())).layout
        h_dim = sample_layout.up_trellis_shape[0] * EXL3_TILE
        inter_dim = sample_layout.up_trellis_shape[1] * EXL3_TILE
        self._scratch_max_m = 16
        self._scratch_x_had = [
            torch.empty((self._scratch_max_m, h_dim), dtype=torch.float16, device=dev)
            for dev in self.devices
        ]
        self._scratch_h_up = [
            torch.empty((self._scratch_max_m, inter_dim), dtype=torch.float16, device=dev)
            for dev in self.devices
        ]
        self._scratch_h_up_had = [
            torch.empty((self._scratch_max_m, inter_dim), dtype=torch.float16, device=dev)
            for dev in self.devices
        ]
        self._scratch_y_fp16 = [
            torch.empty((self._scratch_max_m, h_dim), dtype=torch.float16, device=dev)
            for dev in self.devices
        ]
        # Batched per-GPU output buffer:
        # - decode1 uses up to top_k rows; DSpark verify (n_tok <= 16) uses up to 16 * top_k = 128..256 rows!
        # Writing down_proj directly here lets us run ONE batched rms_norm + scale + index_add_ per GPU!
        self._scratch_y_batch = [
            torch.empty((max(self.top_k * 16, 256), h_dim), dtype=torch.float16, device=dev)
            for dev in self.devices
        ]
        self._scratch_acc_1tok = [
            torch.empty((1, h_dim), dtype=torch.float32, device=dev)
            for dev in self.devices
        ]
        # Pinned host staging for cross-GPU activation/partial-sum transfer (avoids 50ms P2P fallback
        # AND avoids per-layer cudaHostAlloc sync stalls in multi-token / DSpark verify!).
        self._host_x_1tok = torch.empty((1, h_dim), dtype=torch.float16, device="cpu", pin_memory=pin)
        self._gpu_x_1tok = [
            torch.empty((1, h_dim), dtype=torch.float16, device=dev)
            for dev in self.devices
        ]
        self._host_acc_1tok = [
            torch.empty((1, h_dim), dtype=torch.float32, device="cpu", pin_memory=pin)
            for _ in range(self.num_gpus)
        ]
        self._gpu0_peer_acc_1tok = [
            torch.empty((1, h_dim), dtype=torch.float32, device=self.devices[0])
            for _ in range(self.num_gpus)
        ]
        # Reusable multi-token staging (for DSpark verify m=9, batch decode, and prefill!)
        self._multi_cap = 32
        self._host_x_multi = torch.empty((self._multi_cap, h_dim), dtype=torch.float16, device="cpu", pin_memory=pin)
        self._host_acc_multi = [
            torch.empty((self._multi_cap, h_dim), dtype=torch.float32, device="cpu", pin_memory=pin)
            for _ in range(self.num_gpus)
        ]
        self._gpu_x_multi = [
            torch.empty((self._multi_cap, h_dim), dtype=torch.float16, device=dev)
            for dev in self.devices
        ]
        self._gpu_acc_multi = [
            torch.empty((self._multi_cap, h_dim), dtype=torch.float32, device=dev)
            for dev in self.devices
        ]
        self._gpu0_peer_acc_multi = [
            torch.empty((self._multi_cap, h_dim), dtype=torch.float32, device=self.devices[0])
            for _ in range(self.num_gpus)
        ]
        self._staging_busy_evs: List[List[Optional[torch.cuda.Event]]] = [
            [None] * self._num_staging_per_gpu for _ in range(self.num_gpus)
        ]

        # Compute per-GPU slots/layer, capped so total GPU slots <= num_experts.
        gpu_slots_per_dev: List[int] = []
        remaining_experts = self.num_experts
        for g in range(self.num_gpus):
            budget = self.gpu0_cache_bytes if g == 0 else self.peer_gpu_cache_bytes
            slots = min(remaining_experts, budget // one_expert_all_layers) if one_expert_all_layers > 0 else 0
            gpu_slots_per_dev.append(slots)
            remaining_experts -= slots

        # Exclusive RAM slots: only need at most `remaining_experts`!
        ram_slots = (
            min(remaining_experts, self.ram_cache_bytes // one_expert_all_layers)
            if one_expert_all_layers > 0
            else 0
        )

        self.total_gpu_slots_per_layer = sum(gpu_slots_per_dev)
        self.ram_slots_per_layer = ram_slots
        self.all_experts_in_memory = (
            self.total_gpu_slots_per_layer + self.ram_slots_per_layer >= self.num_experts
        )

        for st in self.layers.values():
            st.allocate_caches(gpu_slots_per_dev, ram_slots, self.devices)

        gpu_gb_list = [
            (s * one_expert_all_layers + self._gpu_staging[g].nbytes) / (1024**3)
            for g, s in enumerate(gpu_slots_per_dev)
        ]
        actual_ram_gb = (
            ram_slots * one_expert_all_layers + self._host_bounce.nbytes
        ) / (1024**3)
        logger.info(
            "EXL3 multi-GPU cache: %d GPUs slots/layer=%s (GiB=%s), "
            "Exclusive RAM=%d slots/layer (%.2f GiB), coverage=%d/%d (zero_disk=%s)",
            self.num_gpus,
            gpu_slots_per_dev,
            [round(x, 2) for x in gpu_gb_list],
            ram_slots,
            actual_ram_gb,
            self.total_gpu_slots_per_layer + ram_slots,
            self.num_experts,
            self.all_experts_in_memory,
        )

    def register_layer_expert_norm(self, layer_id: int, scale: torch.Tensor) -> None:
        """Replicate small expert_output_norm.scale [E, H] to all peer GPUs for local reduction."""
        st = self.layers.get(layer_id)
        if st is None:
            return
        scale_cpu = scale.detach().cpu() if self.num_gpus > 1 else None
        for g, dev in enumerate(self.devices):
            st.ex_norm_per_gpu[g] = scale if g == 0 else scale_cpu.to(device=dev).contiguous()

    @staticmethod
    def _drop_page_cache(fd: int, offset: int, length: int) -> None:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass

    def _read_expert_sync(
        self, st: _LayerTierState, expert_id: int, host_flat: torch.Tensor
    ) -> Tuple[int, int]:
        entry = st.entries[expert_id]
        base_ptr = host_flat.data_ptr()
        fd = st.fd
        min_off = entry.up_trellis.offset
        max_end = 0
        for name, ts in (
            ("up_trellis", entry.up_trellis),
            ("up_suh", entry.up_suh),
            ("up_svh", entry.up_svh),
            ("dn_trellis", entry.dn_trellis),
            ("dn_suh", entry.dn_suh),
            ("dn_svh", entry.dn_svh),
        ):
            dst_off, nbytes = st.layout._by_name[name]
            _pread_into_ptr(fd, base_ptr + dst_off, ts.offset, nbytes)
            if ts.offset < min_off:
                min_off = ts.offset
            if ts.offset + nbytes > max_end:
                max_end = ts.offset + nbytes
        return min_off, max_end - min_off

    def preload_all_experts(self) -> None:
        """Parallel preload of all experts into Multi-GPU VRAM + Exclusive Pinned RAM at startup."""
        t0 = time.monotonic()
        total_loaded = 0
        total_bytes = 0
        use_cuda = self.devices[0].type == "cuda"

        for lid in sorted(self.layers.keys()):
            st = self.layers[lid]
            tb = st.layout.total_bytes
            # Build target assignment: fill GPU 0..N-1 slots first, then Exclusive RAM slots.
            assignments: List[Tuple[int, str, int, int]] = []  # (eid, kind, gpu_idx, slot)
            eid = 0
            for g in range(self.num_gpus):
                while st.gpu_free_slots[g] and eid < self.num_experts:
                    slot = st.gpu_free_slots[g].pop()
                    assignments.append((eid, "gpu", g, slot))
                    eid += 1
            while st.ram_free_slots and eid < self.num_experts:
                slot = st.ram_free_slots.pop()
                assignments.append((eid, "ram", -1, slot))
                eid += 1

            # Read RAM-targeted experts directly into pinned ram_pool in parallel!
            ram_futs = []
            for e, kind, g, slot in assignments:
                if kind == "ram":
                    st.ram_lru[e] = slot
                    ram_futs.append(
                        self._executor.submit(self._read_expert_sync, st, e, st.ram_pool[slot])
                    )

            # Read GPU-targeted experts in waves of `self._num_staging` through pinned bounce -> async H2D!
            gpu_items = [(e, g, slot) for e, kind, g, slot in assignments if kind == "gpu"]
            step = self._num_staging
            for i in range(0, len(gpu_items), step):
                batch = gpu_items[i : i + step]
                futs = []
                for b_idx, (e, g, slot) in enumerate(batch):
                    hbuf = self._host_bounce[b_idx, :tb]
                    futs.append((e, g, slot, hbuf, self._executor.submit(self._read_expert_sync, st, e, hbuf)))
                for e, g, slot, hbuf, fut in futs:
                    fut.result()
                    st.gpu_lrus[g][e] = slot
                    st.expert_gpu_loc[e] = (g, slot)
                    if use_cuda and self._io_streams[g] is not None:
                        with torch.cuda.stream(self._io_streams[g]):
                            st.gpu_pools[g][slot].copy_(hbuf, non_blocking=True)
                    else:
                        st.gpu_pools[g][slot].copy_(hbuf)
                if use_cuda:
                    for g in range(self.num_gpus):
                        if self._io_streams[g] is not None:
                            self._io_streams[g].synchronize()

            for fut in ram_futs:
                fut.result()

            total_loaded += len(assignments)
            total_bytes += len(assignments) * tb
            if self.fadv_dontneed:
                fsize = os.fstat(st.fd).st_size
                self._drop_page_cache(st.fd, 0, fsize)

            if (lid - self.num_dense_blocks + 1) % 10 == 0 or lid == self.num_hidden_layers - 1:
                dt = time.monotonic() - t0
                logger.info(
                    "EXL3 preload: layer %d/%d (%.1f GiB in %.1fs = %.2f GB/s)",
                    lid + 1,
                    self.num_hidden_layers,
                    total_bytes / (1024**3),
                    dt,
                    (total_bytes / 1e9) / max(0.01, dt),
                )

    def _try_swap_ram_to_gpu(
        self,
        st: _LayerTierState,
        eid: int,
        ram_slot: int,
        target_gpu: int,
        pinned_ids: set[int],
    ) -> Optional[int]:
        """LFU-guarded promotion: swap hot RAM expert with lowest-frequency victim on `target_gpu`."""
        gpu_lru = st.gpu_lrus[target_gpu]
        if st.gpu_pools[target_gpu] is None:
            return None
        if st.gpu_free_slots[target_gpu]:
            gslot = st.gpu_free_slots[target_gpu].pop()
            del st.ram_lru[eid]
            st.ram_free_slots.append(ram_slot)
            gpu_lru[eid] = gslot
            st.expert_gpu_loc[eid] = (target_gpu, gslot)
            return gslot

        best_victim = None
        best_gslot = None
        best_cnt = 1 << 60
        checked = 0
        for victim_id, gslot in gpu_lru.items():
            if victim_id in pinned_ids:
                continue
            cnt = st.hit_counts[victim_id]
            if cnt < best_cnt:
                best_cnt = cnt
                best_victim = victim_id
                best_gslot = gslot
            checked += 1
            if checked >= 6:
                break

        if best_victim is None or best_gslot is None or st.hit_counts[eid] < best_cnt + self._promote_margin:
            return None

        # True 1-to-1 exclusive swap between (target_gpu, best_gslot) and (RAM, ram_slot)!
        del gpu_lru[best_victim]
        del st.expert_gpu_loc[best_victim]
        del st.ram_lru[eid]

        gpu_lru[eid] = best_gslot
        st.expert_gpu_loc[eid] = (target_gpu, best_gslot)
        st.ram_lru[best_victim] = ram_slot
        return best_gslot

    def _ensure_multi_cap(self, n_tok: int, h_dim: int) -> None:
        if n_tok <= self._multi_cap:
            return
        new_cap = max(n_tok, self._multi_cap * 2)
        pin = self.devices[0].type == "cuda"
        self._multi_cap = new_cap
        self._host_x_multi = torch.empty((new_cap, h_dim), dtype=torch.float16, device="cpu", pin_memory=pin)
        self._host_acc_multi = [
            torch.empty((new_cap, h_dim), dtype=torch.float32, device="cpu", pin_memory=pin)
            for _ in range(self.num_gpus)
        ]
        self._gpu_x_multi = [
            torch.empty((new_cap, h_dim), dtype=torch.float16, device=dev)
            for dev in self.devices
        ]
        self._gpu_acc_multi = [
            torch.empty((new_cap, h_dim), dtype=torch.float32, device=dev)
            for dev in self.devices
        ]
        self._gpu0_peer_acc_multi = [
            torch.empty((new_cap, h_dim), dtype=torch.float32, device=self.devices[0])
            for _ in range(self.num_gpus)
        ]

    def _run_expert_decode1_gemm_into(
        self,
        gpu_idx: int,
        x_fp16: torch.Tensor,
        views: ExpertViews,
        y_out_row: torch.Tensor,
        ext,
    ) -> None:
        """Run up_proj -> relu2 -> down_proj writing directly into y_out_row [1, H] fp16."""
        x_had = self._scratch_x_had[gpu_idx][:1]
        h_up = self._scratch_h_up[gpu_idx][:1]
        h_up_had = self._scratch_h_up_had[gpu_idx][:1]
        ext.exl3_gemm(
            x_fp16, views.up_trellis, h_up, views.up_suh, x_had, views.up_svh,
            -1, self._mcg, self._mul1, 0,
        )
        fused_relu2_inplace_(h_up)
        ext.exl3_gemm(
            h_up, views.dn_trellis, y_out_row, views.dn_suh, h_up_had, views.dn_svh,
            -1, self._mcg, self._mul1, 0,
        )

    @staticmethod
    def _finalize_decode1_batch(
        y_batch: torch.Tensor,
        eids_done: List[int],
        ws_done: List[float],
        ex_norm_g: torch.Tensor,
        rms_norm_eps: float,
        acc_g: torch.Tensor,
    ) -> None:
        """Single fused Triton kernel: rms_norm + per-expert scale + weighted sum for GPU g."""
        k_g = len(eids_done)
        if k_g == 0:
            acc_g.zero_()
            return
        dev = acc_g.device
        idx_t = torch.tensor(eids_done, dtype=torch.long, device=dev)
        w_t = torch.tensor(ws_done, dtype=torch.float32, device=dev)
        if acc_g.is_cuda:
            fused_rmsnorm_scale_weighted_reduce1(
                y_batch[:k_g], idx_t, w_t, ex_norm_g, acc_g, rms_norm_eps
            )
            return
        h_dim = y_batch.shape[-1]
        yb = F.rms_norm(y_batch[:k_g].float(), (h_dim,), eps=rms_norm_eps)
        yb.mul_(ex_norm_g.index_select(0, idx_t))
        yb.mul_(w_t.unsqueeze(1))
        torch.sum(yb, dim=0, keepdim=True, out=acc_g)

    def _run_expert_decode1_fast(
        self,
        gpu_idx: int,
        x_fp16: torch.Tensor,
        w_scalar: float,
        views: ExpertViews,
        ex_norm_row: torch.Tensor,
        rms_norm_eps: float,
        acc_dev: torch.Tensor,
        ext,
    ) -> None:
        h_dim = x_fp16.shape[-1]
        if ext is not None:
            x_had = self._scratch_x_had[gpu_idx][:1]
            h_up = self._scratch_h_up[gpu_idx][:1]
            h_up_had = self._scratch_h_up_had[gpu_idx][:1]
            y_fp16 = self._scratch_y_fp16[gpu_idx][:1]
            ext.exl3_gemm(
                x_fp16, views.up_trellis, h_up, views.up_suh, x_had, views.up_svh,
                -1, self._mcg, self._mul1, 0,
            )
            torch.relu_(h_up)
            h_up.mul_(h_up)
            ext.exl3_gemm(
                h_up, views.dn_trellis, y_fp16, views.dn_suh, h_up_had, views.dn_svh,
                -1, self._mcg, self._mul1, 0,
            )
            y = F.rms_norm(y_fp16.float(), (h_dim,), eps=rms_norm_eps) * ex_norm_row
            acc_dev.add_(y, alpha=w_scalar)
        else:
            h_up = exl3_matmul(
                x_fp16, views.up_trellis, views.up_suh, views.up_svh,
                codebook_id=self.codebook_id, out_dtype=x_fp16.dtype,
            )
            h_up = relu2(h_up, fast_math=False)
            y = exl3_matmul(
                h_up, views.dn_trellis, views.dn_suh, views.dn_svh,
                codebook_id=self.codebook_id, out_dtype=torch.float32,
            )
            y = F.rms_norm(y, (h_dim,), eps=rms_norm_eps) * ex_norm_row
            acc_dev.add_(y, alpha=w_scalar)

    def forward_layer_experts_decode1(
        self,
        layer_id: int,
        x: torch.Tensor,
        expert_ids: List[int],
        expert_weights: List[float],
        ex_norm_scale: torch.Tensor,
        rms_norm_eps: float,
        shared_fn,
    ) -> torch.Tensor:
        """Ultra-low-overhead single-token decode path across all GPUs in parallel."""
        st = self.layers[layer_id]
        tb = st.layout.total_bytes
        use_cuda = self.devices[0].type == "cuda"
        ext = get_exl3_ext() if use_cuda else None
        pinned_set = set(expert_ids)

        if st.ex_norm_per_gpu[0] is None:
            self.register_layer_expert_norm(layer_id, ex_norm_scale)

        # 1) Classify the 16 active experts in pure Python (no GPU syncs!)
        gpu_work: List[List[Tuple[int, float, ExpertViews]]] = [[] for _ in range(self.num_gpus)]
        ram_misses: List[Tuple[int, float, int]] = []
        disk_misses: List[Tuple[int, float]] = []

        for eid, w in zip(expert_ids, expert_weights):
            st.hit_counts[eid] += 1
            loc = st.expert_gpu_loc.get(eid)
            if loc is not None:
                g, slot = loc
                st.gpu_lrus[g].move_to_end(eid)
                gpu_work[g].append((eid, w, st.gpu_views[g][slot]))
                self.stat_gpu_hits += 1
            elif eid in st.ram_lru:
                st.ram_lru.move_to_end(eid)
                ram_misses.append((eid, w, st.ram_lru[eid]))
                self.stat_ram_hits += 1
            else:
                disk_misses.append((eid, w))
                self.stat_nvme_reads += 1
                self.stat_nvme_bytes += tb

        # 2) Distribute RAM hits evenly across ALL GPUs (minimizing max RAM transfers per GPU!).
        ram_work_per_gpu: List[List[Tuple[int, float, int]]] = [[] for _ in range(self.num_gpus)]
        for eid, w, rslot in ram_misses:
            # Weight RAM transfers heavily (10x) vs GPU resident (1x) so PCIe load is perfectly balanced!
            g = min(
                range(self.num_gpus),
                key=lambda d: len(ram_work_per_gpu[d]) * 10 + len(gpu_work[d]),
            )
            ram_work_per_gpu[g].append((eid, w, rslot))

        # Pre-cast x to fp16 ONCE on GPU 0 (16 KB!)
        x_fp16_0 = x.to(torch.float16).contiguous() if use_cuda else x

        # 3) Kick off GPU 0 RAM->GPU H2D copies IMMEDIATELY on io_stream[0] BEFORE shared_fn()!
        ram0 = ram_work_per_gpu[0]
        first_w0_evs: List[Tuple[int, float, int, int, torch.Tensor, Optional[torch.cuda.Event]]] = []
        if ram0:
            if use_cuda and self._io_streams[0] is not None:
                iostream0 = self._io_streams[0]
                with torch.cuda.stream(iostream0):
                    for si, (eid, w, rslot) in enumerate(ram0[: self._num_staging_per_gpu]):
                        busy_ev = self._staging_busy_evs[0][si]
                        if busy_ev is not None:
                            iostream0.wait_event(busy_ev)
                        gbuf = self._gpu_staging[0][si, :tb]
                        gbuf.copy_(st.ram_pool[rslot], non_blocking=True)
                        ev = torch.cuda.Event()
                        ev.record(iostream0)
                        first_w0_evs.append((eid, w, rslot, si, gbuf, ev))
            else:
                for si, (eid, w, rslot) in enumerate(ram0[: self._num_staging_per_gpu]):
                    gbuf = self._gpu_staging[0][si, :tb]
                    gbuf.copy_(st.ram_pool[rslot])
                    first_w0_evs.append((eid, w, rslot, si, gbuf, None))

        # 4) Kick off parallel execution on PEER GPUs (1..num_gpus-1) immediately!
        peer_partials: List[Tuple[int, torch.cuda.Event]] = []
        if use_cuda and self.num_gpus > 1:
            main_stream = torch.cuda.current_stream(self.devices[0])
            # Stage 16 KB x_fp16_0 -> pinned host (avoids 50ms direct GPU-to-GPU P2P stall!)
            self._host_x_1tok.copy_(x_fp16_0, non_blocking=True)
            ready_x_ev = torch.cuda.Event()
            ready_x_ev.record(main_stream)

            for g in range(1, self.num_gpus):
                if not gpu_work[g] and not ram_work_per_gpu[g]:
                    continue
                dev = self.devices[g]
                cstream = self._compute_streams[g]
                iostream = self._io_streams[g]
                with torch.cuda.device(dev):
                    # Launch RAM->GPU copies on iostream IMMEDIATELY (don't wait for cstream!)
                    ram_items = ram_work_per_gpu[g]
                    s_cap = self._num_staging_per_gpu
                    ram_evs = []
                    if ram_items:
                        with torch.cuda.stream(iostream):
                            for si, (eid, w, rslot) in enumerate(ram_items[:s_cap]):
                                busy_ev = self._staging_busy_evs[g][si]
                                if busy_ev is not None:
                                    iostream.wait_event(busy_ev)
                                gbuf = self._gpu_staging[g][si, :tb]
                                gbuf.copy_(st.ram_pool[rslot], non_blocking=True)
                                ev = torch.cuda.Event()
                                ev.record(iostream)
                                ram_evs.append((eid, w, rslot, si, gbuf, ev))

                    cstream.wait_event(ready_x_ev)
                    with torch.cuda.stream(cstream):
                        x_g = self._gpu_x_1tok[g]
                        x_g.copy_(self._host_x_1tok, non_blocking=True)
                        acc_g = self._scratch_acc_1tok[g]
                        ex_norm_g = st.ex_norm_per_gpu[g]
                        y_batch_g = self._scratch_y_batch[g]
                        eids_done: List[int] = []
                        ws_done: List[float] = []

                        for eid, w, views in gpu_work[g]:
                            idx = len(eids_done)
                            if ext is not None and idx < y_batch_g.shape[0]:
                                self._run_expert_decode1_gemm_into(
                                    g, x_g, views, y_batch_g[idx : idx + 1], ext
                                )
                                eids_done.append(eid)
                                ws_done.append(w)
                            else:
                                if idx == 0:
                                    acc_g.zero_()
                                self._run_expert_decode1_fast(
                                    g, x_g, w, views, ex_norm_g[eid], rms_norm_eps, acc_g, ext
                                )

                        for eid, w, rslot, si, gbuf, ev in ram_evs:
                            cstream.wait_event(ev)
                            idx = len(eids_done)
                            if ext is not None and idx < y_batch_g.shape[0]:
                                self._run_expert_decode1_gemm_into(
                                    g, x_g, st.layout.views_from_flat(gbuf), y_batch_g[idx : idx + 1], ext
                                )
                                eids_done.append(eid)
                                ws_done.append(w)
                            else:
                                if idx == 0:
                                    acc_g.zero_()
                                self._run_expert_decode1_fast(
                                    g, x_g, w, st.layout.views_from_flat(gbuf), ex_norm_g[eid], rms_norm_eps, acc_g, ext
                                )
                            done_slot_ev = torch.cuda.Event()
                            done_slot_ev.record(cstream)
                            self._staging_busy_evs[g][si] = done_slot_ev
                            # Promote hot RAM expert to peer GPU VRAM (exclusive swap)
                            gslot = self._try_swap_ram_to_gpu(st, eid, rslot, g, pinned_set)
                            if gslot is not None:
                                iostream.wait_event(done_slot_ev)
                                with torch.cuda.stream(iostream):
                                    st.ram_pool[rslot].copy_(st.gpu_pools[g][gslot], non_blocking=True)
                                    st.gpu_pools[g][gslot].copy_(gbuf, non_blocking=True)
                                    swap_done_ev = torch.cuda.Event()
                                    swap_done_ev.record(iostream)
                                    self._staging_busy_evs[g][si] = swap_done_ev

                        # Overflow RAM items (only if > s_cap on 1 GPU, rare)
                        for eid, w, rslot in ram_items[s_cap:]:
                            iostream.wait_stream(cstream)
                            with torch.cuda.stream(iostream):
                                gbuf = self._gpu_staging[g][0, :tb]
                                gbuf.copy_(st.ram_pool[rslot], non_blocking=True)
                                ev = torch.cuda.Event()
                                ev.record(iostream)
                            cstream.wait_event(ev)
                            idx = len(eids_done)
                            if ext is not None and idx < y_batch_g.shape[0]:
                                self._run_expert_decode1_gemm_into(
                                    g, x_g, st.layout.views_from_flat(gbuf), y_batch_g[idx : idx + 1], ext
                                )
                                eids_done.append(eid)
                                ws_done.append(w)
                            else:
                                self._run_expert_decode1_fast(
                                    g, x_g, w, st.layout.views_from_flat(gbuf), ex_norm_g[eid], rms_norm_eps, acc_g, ext
                                )
                            done_slot_ev = torch.cuda.Event()
                            done_slot_ev.record(cstream)
                            self._staging_busy_evs[g][0] = done_slot_ev

                        if eids_done:
                            self._finalize_decode1_batch(
                                y_batch_g, eids_done, ws_done, ex_norm_g, rms_norm_eps, acc_g
                            )

                        # Stage 32 KB acc_g -> pinned host (avoids 50ms direct P2P stall!)
                        self._host_acc_1tok[g].copy_(acc_g, non_blocking=True)
                        done_ev = torch.cuda.Event()
                        done_ev.record(cstream)
                        peer_partials.append((g, done_ev))

        # 5) SIMULTANEOUSLY ON GPU 0: shared_fn() + GPU 0 resident experts + GPU 0 RAM/disk hits!
        sh_n = shared_fn()
        acc_0 = self._scratch_acc_1tok[0]
        ex_norm_0 = st.ex_norm_per_gpu[0]
        cur_s0 = torch.cuda.current_stream(self.devices[0]) if use_cuda else None
        y_batch_0 = self._scratch_y_batch[0]
        eids_done_0: List[int] = []
        ws_done_0: List[float] = []

        for eid, w, views in gpu_work[0]:
            idx = len(eids_done_0)
            if ext is not None and idx < y_batch_0.shape[0]:
                self._run_expert_decode1_gemm_into(0, x_fp16_0, views, y_batch_0[idx : idx + 1], ext)
                eids_done_0.append(eid)
                ws_done_0.append(w)
            else:
                if idx == 0:
                    acc_0.zero_()
                self._run_expert_decode1_fast(
                    0, x_fp16_0, w, views, ex_norm_0[eid], rms_norm_eps, acc_0, ext
                )

        for eid, w, rslot, si, gbuf, ev in first_w0_evs:
            if ev is not None and cur_s0 is not None:
                cur_s0.wait_event(ev)
            idx = len(eids_done_0)
            if ext is not None and idx < y_batch_0.shape[0]:
                self._run_expert_decode1_gemm_into(
                    0, x_fp16_0, st.layout.views_from_flat(gbuf), y_batch_0[idx : idx + 1], ext
                )
                eids_done_0.append(eid)
                ws_done_0.append(w)
            else:
                if idx == 0:
                    acc_0.zero_()
                self._run_expert_decode1_fast(
                    0, x_fp16_0, w, st.layout.views_from_flat(gbuf), ex_norm_0[eid], rms_norm_eps, acc_0, ext
                )
            if use_cuda and cur_s0 is not None:
                done_slot_ev = torch.cuda.Event()
                done_slot_ev.record(cur_s0)
                self._staging_busy_evs[0][si] = done_slot_ev
                gslot = self._try_swap_ram_to_gpu(st, eid, rslot, 0, pinned_set)
                if gslot is not None and self._io_streams[0] is not None:
                    self._io_streams[0].wait_event(done_slot_ev)
                    with torch.cuda.stream(self._io_streams[0]):
                        st.ram_pool[rslot].copy_(st.gpu_pools[0][gslot], non_blocking=True)
                        st.gpu_pools[0][gslot].copy_(gbuf, non_blocking=True)
                        swap_done_ev = torch.cuda.Event()
                        swap_done_ev.record(self._io_streams[0])
                        self._staging_busy_evs[0][si] = swap_done_ev

        for eid, w, rslot in ram0[self._num_staging_per_gpu :]:
            gbuf = self._gpu_staging[0][0, :tb]
            gbuf.copy_(st.ram_pool[rslot], non_blocking=use_cuda)
            idx = len(eids_done_0)
            if ext is not None and idx < y_batch_0.shape[0]:
                self._run_expert_decode1_gemm_into(
                    0, x_fp16_0, st.layout.views_from_flat(gbuf), y_batch_0[idx : idx + 1], ext
                )
                eids_done_0.append(eid)
                ws_done_0.append(w)
            else:
                if idx == 0:
                    acc_0.zero_()
                self._run_expert_decode1_fast(
                    0, x_fp16_0, w, st.layout.views_from_flat(gbuf), ex_norm_0[eid], rms_norm_eps, acc_0, ext
                )

        if eids_done_0:
            self._finalize_decode1_batch(
                y_batch_0, eids_done_0, ws_done_0, ex_norm_0, rms_norm_eps, acc_0
            )
        elif not disk_misses:
            acc_0.zero_()

        if disk_misses:
            s_cap0 = self._num_staging_per_gpu
            for i in range(0, len(disk_misses), s_cap0):
                chunk = disk_misses[i : i + s_cap0]
                futs = []
                for si, (eid, w) in enumerate(chunk):
                    hbuf = self._host_bounce[si, :tb]
                    futs.append((eid, w, si, hbuf, self._executor.submit(self._read_expert_sync, st, eid, hbuf)))
                for eid, w, si, hbuf, fut in futs:
                    min_off, span = fut.result()
                    gbuf = self._gpu_staging[0][si, :tb]
                    gbuf.copy_(hbuf, non_blocking=use_cuda)
                    self._run_expert_decode1_fast(
                        0, x_fp16_0, w, st.layout.views_from_flat(gbuf), ex_norm_0[eid], rms_norm_eps, acc_0, ext
                    )
                    if self.fadv_dontneed and span > 0:
                        self._fadv_executor.submit(self._drop_page_cache, st.fd, min_off, span)

        # 6) Reduce tiny partial sums [1, H] (32 KB) from peer GPUs 1..3 back to GPU 0 via pinned host!
        if peer_partials and cur_s0 is not None:
            for g, done_ev in peer_partials:
                cur_s0.wait_event(done_ev)
                tmp = self._gpu0_peer_acc_1tok[g]
                tmp.copy_(self._host_acc_1tok[g], non_blocking=True)
                acc_0.add_(tmp)

        now = time.monotonic()
        if now - self._last_log_t >= 15.0:
            self._last_log_t = now
            tot = max(1, self.stat_gpu_hits + self.stat_ram_hits + self.stat_nvme_reads)
            logger.info(
                "EXL3 multi-GPU stats: GPU=%.1f%% (%d) | RAM=%.1f%% (%d) | Disk=%.1f%% (%d, %.2f GiB)",
                100.0 * self.stat_gpu_hits / tot,
                self.stat_gpu_hits,
                100.0 * self.stat_ram_hits / tot,
                self.stat_ram_hits,
                100.0 * self.stat_nvme_reads / tot,
                self.stat_nvme_reads,
                self.stat_nvme_bytes / (1024**3),
            )

        return (acc_0 + sh_n.float()).to(x.dtype)

    def _run_expert_multi_gemm_into(
        self,
        gpu_idx: int,
        x_fp16_g: torch.Tensor,
        rows: torch.Tensor,
        views: ExpertViews,
        y_out_slice: torch.Tensor,
        ext,
    ) -> None:
        """Zero-alloc up_proj -> relu2 -> down_proj for m <= 16 writing directly into y_out_slice [m, H] fp16."""
        m = rows.shape[0]
        x_in = x_fp16_g.index_select(0, rows)
        x_had = self._scratch_x_had[gpu_idx][:m]
        h_up = self._scratch_h_up[gpu_idx][:m]
        h_up_had = self._scratch_h_up_had[gpu_idx][:m]
        ext.exl3_gemm(
            x_in, views.up_trellis, h_up, views.up_suh, x_had, views.up_svh,
            -1, self._mcg, self._mul1, 0,
        )
        fused_relu2_inplace_(h_up)
        ext.exl3_gemm(
            h_up, views.dn_trellis, y_out_slice, views.dn_suh, h_up_had, views.dn_svh,
            -1, self._mcg, self._mul1, 0,
        )

    @staticmethod
    def _finalize_multi_batch(
        y_batch: torch.Tensor,
        tot_rows: int,
        all_r_g: torch.Tensor,
        all_w_g: torch.Tensor,
        all_eid_g: torch.Tensor,
        ex_norm_g: torch.Tensor,
        rms_norm_eps: float,
        acc_g: torch.Tensor,
    ) -> None:
        """Single fused Triton kernel: rms_norm + per-expert scale + weighted scatter-add."""
        if tot_rows == 0:
            return
        if acc_g.is_cuda:
            fused_rmsnorm_scale_weighted_scatter_add(
                y=y_batch[:tot_rows],
                tok_rows=all_r_g,
                weights=all_w_g,
                ex_norm_table=ex_norm_g,
                acc=acc_g,
                eps=rms_norm_eps,
                eids=all_eid_g,
                single_eid=-1,
            )
            return
        h_dim = y_batch.shape[-1]
        yb = F.rms_norm(y_batch[:tot_rows].float(), (h_dim,), eps=rms_norm_eps)
        yb.mul_(ex_norm_g.index_select(0, all_eid_g))
        yb.mul_(all_w_g.unsqueeze(1))
        acc_g.index_add_(0, all_r_g, yb)

    def _run_expert_on_gpu(
        self,
        x_dev: torch.Tensor,
        rows: torch.Tensor,
        ww: torch.Tensor,
        views: ExpertViews,
        ex_norm_row: torch.Tensor,
        rms_norm_eps: float,
        acc_dev: torch.Tensor,
        gpu_idx: int = 0,
    ) -> None:
        h_dim = x_dev.shape[-1]
        m = rows.shape[0]
        ext = get_exl3_ext() if x_dev.is_cuda else None
        if ext is not None and 0 < m <= self._scratch_max_m:
            x_in = x_dev.index_select(0, rows)
            if x_in.dtype != torch.float16:
                x_in = x_in.to(torch.float16)
            x_had = self._scratch_x_had[gpu_idx][:m]
            h_up = self._scratch_h_up[gpu_idx][:m]
            h_up_had = self._scratch_h_up_had[gpu_idx][:m]
            y_fp16 = self._scratch_y_fp16[gpu_idx][:m]
            ext.exl3_gemm(
                x_in, views.up_trellis, h_up, views.up_suh, x_had, views.up_svh,
                -1, self._mcg, self._mul1, 0,
            )
            torch.relu_(h_up)
            h_up.mul_(h_up)
            ext.exl3_gemm(
                h_up, views.dn_trellis, y_fp16, views.dn_suh, h_up_had, views.dn_svh,
                -1, self._mcg, self._mul1, 0,
            )
            y = F.rms_norm(y_fp16.float(), (h_dim,), eps=rms_norm_eps) * ex_norm_row
            acc_dev.index_add_(0, rows, y * ww.unsqueeze(1))
            return
        h_up = exl3_matmul(
            x_dev.index_select(0, rows),
            views.up_trellis,
            views.up_suh,
            views.up_svh,
            codebook_id=self.codebook_id,
            out_dtype=torch.float16 if x_dev.is_cuda else x_dev.dtype,
        )
        if x_dev.is_cuda:
            fused_relu2_inplace_(h_up)
            y_fp16 = exl3_matmul(
                h_up,
                views.dn_trellis,
                views.dn_suh,
                views.dn_svh,
                codebook_id=self.codebook_id,
                out_dtype=torch.float16,
            )
            fused_rmsnorm_scale_weighted_scatter_add(
                y=y_fp16,
                tok_rows=rows,
                weights=ww,
                ex_norm_table=ex_norm_row.unsqueeze(0),
                acc=acc_dev,
                eps=rms_norm_eps,
                single_eid=0,
            )
            return
        h_up = relu2(h_up, fast_math=False)
        y = exl3_matmul(
            h_up,
            views.dn_trellis,
            views.dn_suh,
            views.dn_svh,
            codebook_id=self.codebook_id,
            out_dtype=torch.float32,
        )
        y = F.rms_norm(y, (h_dim,), eps=rms_norm_eps) * ex_norm_row
        acc_dev.index_add_(0, rows, y * ww.unsqueeze(1))

    def forward_layer_experts(
        self,
        layer_id: int,
        x: torch.Tensor,
        expert_slices: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        ex_norm_scale: torch.Tensor,
        rms_norm_eps: float,
        shared_fn,
        expert_slices_cpu: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Execute all routed experts across all GPUs in parallel + overlap shared expert on GPU 0."""
        st = self.layers[layer_id]
        tb = st.layout.total_bytes
        n_tok, h_dim = x.shape
        use_cuda = self.devices[0].type == "cuda"
        es_list = list(expert_slices.keys())
        pinned_set = set(es_list)
        update_cache = n_tok <= 16

        # Ensure per-GPU replicated ex_norm is initialized
        if st.ex_norm_per_gpu[0] is None:
            self.register_layer_expert_norm(layer_id, ex_norm_scale)

        # 1) Classify active experts: GPU-resident (per GPU), RAM-resident, or Disk miss.
        gpu_work: List[List[Tuple[int, ExpertViews]]] = [[] for _ in range(self.num_gpus)]
        ram_misses: List[Tuple[int, int]] = []
        disk_misses: List[int] = []

        for eid in es_list:
            st.hit_counts[eid] += 1
            loc = st.expert_gpu_loc.get(eid)
            if loc is not None:
                g, slot = loc
                st.gpu_lrus[g].move_to_end(eid)
                gpu_work[g].append((eid, st.gpu_views[g][slot]))
                self.stat_gpu_hits += 1
            elif eid in st.ram_lru:
                st.ram_lru.move_to_end(eid)
                ram_misses.append((eid, st.ram_lru[eid]))
                self.stat_ram_hits += 1
            else:
                disk_misses.append(eid)
                self.stat_nvme_reads += 1
                self.stat_nvme_bytes += tb

        # 2) Distribute RAM-resident experts across ALL GPUs in parallel (4x PCIe bandwidth!).
        #    Prefer peer GPUs with fewer resident experts to load-balance compute + PCIe!
        ram_work_per_gpu: List[List[Tuple[int, int]]] = [[] for _ in range(self.num_gpus)]
        for i, (eid, ram_slot) in enumerate(ram_misses):
            # Weight RAM transfers heavily (10x) vs GPU resident (1x) so PCIe load is perfectly balanced!
            g = min(
                range(self.num_gpus),
                key=lambda d: len(ram_work_per_gpu[d]) * 10 + len(gpu_work[d]),
            )
            ram_work_per_gpu[g].append((eid, ram_slot))

        # 3) Kick off wave-0 RAM->GPU H2D copies across ALL GPUs simultaneously at t=0!
        ext = get_exl3_ext() if use_cuda else None
        s_cap = self._num_staging_per_gpu
        all_ram_waves: List[List[List[Tuple[int, int]]]] = [
            [ram_work_per_gpu[g][k : k + s_cap] for k in range(0, len(ram_work_per_gpu[g]), s_cap)]
            for g in range(self.num_gpus)
        ]
        all_w0_evs: List[List[Tuple[int, int, int, torch.Tensor, Optional[torch.cuda.Event]]]] = [
            [] for _ in range(self.num_gpus)
        ]
        if use_cuda:
            for g in range(self.num_gpus):
                if all_ram_waves[g] and self._io_streams[g] is not None:
                    dev = self.devices[g]
                    iostream = self._io_streams[g]
                    with torch.cuda.device(dev), torch.cuda.stream(iostream):
                        for si, (eid, rslot) in enumerate(all_ram_waves[g][0]):
                            busy_ev = self._staging_busy_evs[g][si]
                            if busy_ev is not None:
                                iostream.wait_event(busy_ev)
                            gbuf = self._gpu_staging[g][si, :tb]
                            gbuf.copy_(st.ram_pool[rslot], non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(iostream)
                            all_w0_evs[g].append((eid, rslot, si, gbuf, ev))
        else:
            if all_ram_waves[0]:
                for si, (eid, rslot) in enumerate(all_ram_waves[0][0]):
                    gbuf = self._gpu_staging[0][si, :tb]
                    gbuf.copy_(st.ram_pool[rslot])
                    all_w0_evs[0].append((eid, rslot, si, gbuf, None))

        # 3b) Kick off parallel execution on PEER GPUs (1..num_gpus-1) via reusable pinned host staging!
        peer_partials: List[Tuple[int, torch.Tensor, Optional[torch.cuda.Event]]] = []
        x_fp16_0 = x.to(torch.float16).contiguous() if use_cuda else x
        use_batched_verify = use_cuda and ext is not None and n_tok <= self._scratch_max_m
        if use_cuda and self.num_gpus > 1:
            self._ensure_multi_cap(n_tok, h_dim)
            main_stream = torch.cuda.current_stream(self.devices[0])
            x_host = self._host_x_multi[:n_tok]
            x_host.copy_(x_fp16_0, non_blocking=True)
            ready_x_ev = torch.cuda.Event()
            ready_x_ev.record(main_stream)

            for g in range(1, self.num_gpus):
                if not gpu_work[g] and not ram_work_per_gpu[g]:
                    continue
                dev = self.devices[g]
                cstream = self._compute_streams[g]
                iostream = self._io_streams[g]

                # Pack ALL rows, weights (and expert IDs for batched post-norm) into 1 H2D copy!
                g_eids = [eid for eid, _ in gpu_work[g]] + [eid for eid, _ in ram_work_per_gpu[g]]
                r_parts = []
                w_parts = []
                eid_parts = []
                offsets_g: Dict[int, Tuple[int, int]] = {}
                cur_off = 0
                for eid in g_eids:
                    if expert_slices_cpu is not None:
                        rc, wc = expert_slices_cpu[eid]
                    else:
                        r0, w0 = expert_slices[eid]
                        rc, wc = r0.cpu(), w0.cpu()
                    r_parts.append(rc)
                    w_parts.append(wc)
                    ln = rc.shape[0]
                    if use_batched_verify:
                        eid_parts.append(torch.full((ln,), eid, dtype=torch.long))
                    offsets_g[eid] = (cur_off, cur_off + ln)
                    cur_off += ln
                all_r_cpu = torch.cat(r_parts, dim=0)
                all_w_cpu = torch.cat(w_parts, dim=0)
                can_batch_g = use_batched_verify and cur_off <= self._scratch_y_batch[g].shape[0]
                all_eid_cpu = torch.cat(eid_parts, dim=0) if can_batch_g else None

                ram_waves = all_ram_waves[g]
                first_wave_evs = all_w0_evs[g]

                with torch.cuda.device(dev):
                    cstream.wait_event(ready_x_ev)
                    with torch.cuda.stream(cstream):
                        x_g = self._gpu_x_multi[g][:n_tok]
                        x_g.copy_(x_host, non_blocking=True)
                        all_r_g = all_r_cpu.to(dev, non_blocking=True)
                        all_w_g = all_w_cpu.to(dev, non_blocking=True)
                        all_eid_g = all_eid_cpu.to(dev, non_blocking=True) if can_batch_g else None
                        acc_g = self._gpu_acc_multi[g][:n_tok]
                        acc_g.zero_()
                        ex_norm_g = st.ex_norm_per_gpu[g]
                        y_batch_g = self._scratch_y_batch[g]

                        for eid, views in gpu_work[g]:
                            s0, s1 = offsets_g[eid]
                            if can_batch_g:
                                self._run_expert_multi_gemm_into(
                                    g, x_g, all_r_g[s0:s1], views, y_batch_g[s0:s1], ext
                                )
                            else:
                                self._run_expert_on_gpu(
                                    x_g,
                                    all_r_g[s0:s1],
                                    all_w_g[s0:s1],
                                    views,
                                    ex_norm_g[eid],
                                    rms_norm_eps,
                                    acc_g,
                                    gpu_idx=g,
                                )

                        # Consume wave 0 of RAM hits
                        for eid, rslot, si, gbuf, ev in first_wave_evs:
                            cstream.wait_event(ev)
                            s0, s1 = offsets_g[eid]
                            if can_batch_g:
                                self._run_expert_multi_gemm_into(
                                    g, x_g, all_r_g[s0:s1], st.layout.views_from_flat(gbuf), y_batch_g[s0:s1], ext
                                )
                            else:
                                self._run_expert_on_gpu(
                                    x_g,
                                    all_r_g[s0:s1],
                                    all_w_g[s0:s1],
                                    st.layout.views_from_flat(gbuf),
                                    ex_norm_g[eid],
                                    rms_norm_eps,
                                    acc_g,
                                    gpu_idx=g,
                                )
                            done_si = torch.cuda.Event()
                            done_si.record(cstream)
                            self._staging_busy_evs[g][si] = done_si
                            # Promote hot RAM expert to peer GPU VRAM (exclusive swap) during decode!
                            if update_cache:
                                gslot = self._try_swap_ram_to_gpu(st, eid, rslot, g, pinned_set)
                                if gslot is not None:
                                    iostream.wait_event(done_si)
                                    with torch.cuda.stream(iostream):
                                        st.ram_pool[rslot].copy_(st.gpu_pools[g][gslot], non_blocking=True)
                                        st.gpu_pools[g][gslot].copy_(gbuf, non_blocking=True)
                                        swap_ev = torch.cuda.Event()
                                        swap_ev.record(iostream)
                                        self._staging_busy_evs[g][si] = swap_ev

                        # Double-buffered ring for any remaining RAM waves (overlaps H2D with prefill GEMM!)
                        if len(ram_waves) > 1:
                            ring_pos = 0
                            remaining_ram = [item for wave in ram_waves[1:] for item in wave]
                            # Pre-queue first half of ring while compute finishes wave 0
                            pending_q: List[Tuple[int, int, torch.Tensor, torch.cuda.Event]] = []
                            for eid, rslot in remaining_ram:
                                si = ring_pos % s_cap
                                ring_pos += 1
                                busy_ev = self._staging_busy_evs[g][si]
                                if busy_ev is not None:
                                    iostream.wait_event(busy_ev)
                                else:
                                    iostream.wait_stream(cstream)
                                with torch.cuda.stream(iostream):
                                    gbuf = self._gpu_staging[g][si, :tb]
                                    gbuf.copy_(st.ram_pool[rslot], non_blocking=True)
                                    ev = torch.cuda.Event()
                                    ev.record(iostream)
                                pending_q.append((eid, si, gbuf, ev))
                                # Keep up to s_cap // 2 transfers in flight ahead of compute
                                if len(pending_q) >= max(2, s_cap // 2):
                                    p_eid, p_si, p_gbuf, p_ev = pending_q.pop(0)
                                    cstream.wait_event(p_ev)
                                    s0, s1 = offsets_g[p_eid]
                                    if can_batch_g:
                                        self._run_expert_multi_gemm_into(
                                            g, x_g, all_r_g[s0:s1], st.layout.views_from_flat(p_gbuf), y_batch_g[s0:s1], ext
                                        )
                                    else:
                                        self._run_expert_on_gpu(
                                            x_g,
                                            all_r_g[s0:s1],
                                            all_w_g[s0:s1],
                                            st.layout.views_from_flat(p_gbuf),
                                            ex_norm_g[p_eid],
                                            rms_norm_eps,
                                            acc_g,
                                            gpu_idx=g,
                                        )
                                    done_si = torch.cuda.Event()
                                    done_si.record(cstream)
                                    self._staging_busy_evs[g][p_si] = done_si
                            for p_eid, p_si, p_gbuf, p_ev in pending_q:
                                cstream.wait_event(p_ev)
                                s0, s1 = offsets_g[p_eid]
                                if can_batch_g:
                                    self._run_expert_multi_gemm_into(
                                        g, x_g, all_r_g[s0:s1], st.layout.views_from_flat(p_gbuf), y_batch_g[s0:s1], ext
                                    )
                                else:
                                    self._run_expert_on_gpu(
                                        x_g,
                                        all_r_g[s0:s1],
                                        all_w_g[s0:s1],
                                        st.layout.views_from_flat(p_gbuf),
                                        ex_norm_g[p_eid],
                                        rms_norm_eps,
                                        acc_g,
                                        gpu_idx=g,
                                    )
                                done_si = torch.cuda.Event()
                                done_si.record(cstream)
                                self._staging_busy_evs[g][p_si] = done_si

                        if can_batch_g:
                            self._finalize_multi_batch(
                                y_batch_g, cur_off, all_r_g, all_w_g, all_eid_g, ex_norm_g, rms_norm_eps, acc_g
                            )

                        acc_host = self._host_acc_multi[g][:n_tok]
                        acc_host.copy_(acc_g, non_blocking=True)
                        done_ev = torch.cuda.Event()
                        done_ev.record(cstream)
                        peer_partials.append((g, acc_host, done_ev))

        # 4) SIMULTANEOUSLY ON GPU 0: wave-0 H2D was already launched at t=0! Run shared_fn() + GPU 0 work!
        s_cap0 = s_cap
        ram0_waves = all_ram_waves[0]
        first_w0_evs = all_w0_evs[0]

        sh_n = shared_fn()
        if use_cuda:
            self._ensure_multi_cap(n_tok, h_dim)
            acc_0 = self._gpu_acc_multi[0][:n_tok]
            acc_0.zero_()
            cur_s0 = torch.cuda.current_stream(self.devices[0])
        else:
            acc_0 = torch.zeros((n_tok, h_dim), dtype=torch.float32, device=x.device)
            cur_s0 = None
        ex_norm_0 = st.ex_norm_per_gpu[0]

        for eid, views in gpu_work[0]:
            rows0, ww0 = expert_slices[eid]
            self._run_expert_on_gpu(x_fp16_0, rows0, ww0, views, ex_norm_0[eid], rms_norm_eps, acc_0)

        for eid, rslot, si, gbuf, ev in first_w0_evs:
            if ev is not None and cur_s0 is not None:
                cur_s0.wait_event(ev)
            rows0, ww0 = expert_slices[eid]
            self._run_expert_on_gpu(
                x_fp16_0, rows0, ww0, st.layout.views_from_flat(gbuf), ex_norm_0[eid], rms_norm_eps, acc_0
            )
            if use_cuda and cur_s0 is not None:
                done_si = torch.cuda.Event()
                done_si.record(cur_s0)
                self._staging_busy_evs[0][si] = done_si
                if update_cache:
                    gslot = self._try_swap_ram_to_gpu(st, eid, rslot, 0, pinned_set)
                    if gslot is not None and self._io_streams[0] is not None:
                        self._io_streams[0].wait_event(done_si)
                        with torch.cuda.stream(self._io_streams[0]):
                            st.ram_pool[rslot].copy_(st.gpu_pools[0][gslot], non_blocking=True)
                            st.gpu_pools[0][gslot].copy_(gbuf, non_blocking=True)
                            swap_done = torch.cuda.Event()
                            swap_done.record(self._io_streams[0])
                            self._staging_busy_evs[0][si] = swap_done

        # Double-buffered ring for any remaining GPU 0 RAM waves (overlaps H2D with prefill GEMM!)
        if len(ram0_waves) > 1:
            if use_cuda and self._io_streams[0] is not None and cur_s0 is not None:
                iostream0 = self._io_streams[0]
                ring_pos = 0
                remaining_ram0 = [item for wave in ram0_waves[1:] for item in wave]
                pending_q0: List[Tuple[int, int, torch.Tensor, torch.cuda.Event]] = []
                for eid, rslot in remaining_ram0:
                    si = ring_pos % s_cap0
                    ring_pos += 1
                    busy_ev = self._staging_busy_evs[0][si]
                    if busy_ev is not None:
                        iostream0.wait_event(busy_ev)
                    else:
                        iostream0.wait_stream(cur_s0)
                    with torch.cuda.stream(iostream0):
                        gbuf = self._gpu_staging[0][si, :tb]
                        gbuf.copy_(st.ram_pool[rslot], non_blocking=True)
                        ev = torch.cuda.Event()
                        ev.record(iostream0)
                    pending_q0.append((eid, si, gbuf, ev))
                    if len(pending_q0) >= max(2, s_cap0 // 2):
                        p_eid, p_si, p_gbuf, p_ev = pending_q0.pop(0)
                        cur_s0.wait_event(p_ev)
                        rows0, ww0 = expert_slices[p_eid]
                        self._run_expert_on_gpu(
                            x_fp16_0, rows0, ww0, st.layout.views_from_flat(p_gbuf), ex_norm_0[p_eid], rms_norm_eps, acc_0
                        )
                        done_si = torch.cuda.Event()
                        done_si.record(cur_s0)
                        self._staging_busy_evs[0][p_si] = done_si
                for p_eid, p_si, p_gbuf, p_ev in pending_q0:
                    cur_s0.wait_event(p_ev)
                    rows0, ww0 = expert_slices[p_eid]
                    self._run_expert_on_gpu(
                        x_fp16_0, rows0, ww0, st.layout.views_from_flat(p_gbuf), ex_norm_0[p_eid], rms_norm_eps, acc_0
                    )
                    done_si = torch.cuda.Event()
                    done_si.record(cur_s0)
                    self._staging_busy_evs[0][p_si] = done_si
            else:
                for wave in ram0_waves[1:]:
                    for si, (eid, rslot) in enumerate(wave):
                        gbuf = self._gpu_staging[0][si, :tb]
                        gbuf.copy_(st.ram_pool[rslot])
                        rows0, ww0 = expert_slices[eid]
                        self._run_expert_on_gpu(
                            x_fp16_0, rows0, ww0, st.layout.views_from_flat(gbuf), ex_norm_0[eid], rms_norm_eps, acc_0
                        )

        # 5) Fallback disk misses (only happens if total VRAM + RAM < 254.7 GiB, e.g. 1x A40!)
        if disk_misses:
            for i in range(0, len(disk_misses), s_cap0):
                chunk = disk_misses[i : i + s_cap0]
                futs = []
                for si, eid in enumerate(chunk):
                    hbuf = self._host_bounce[si, :tb]
                    futs.append((eid, si, hbuf, self._executor.submit(self._read_expert_sync, st, eid, hbuf)))
                for eid, si, hbuf, fut in futs:
                    min_off, span = fut.result()
                    gbuf = self._gpu_staging[0][si, :tb]
                    gbuf.copy_(hbuf, non_blocking=use_cuda)
                    rows0, ww0 = expert_slices[eid]
                    self._run_expert_on_gpu(
                        x, rows0, ww0, st.layout.views_from_flat(gbuf), ex_norm_0[eid], rms_norm_eps, acc_0
                    )
                    if self.fadv_dontneed and span > 0:
                        self._fadv_executor.submit(self._drop_page_cache, st.fd, min_off, span)

        # 6) Reduce tiny partial sums [N, H] from peer GPUs 1..3 back to GPU 0 via reusable staging!
        if peer_partials:
            cur_s0 = torch.cuda.current_stream(self.devices[0])
            for g, acc_host, done_ev in peer_partials:
                cur_s0.wait_event(done_ev)
                tmp = self._gpu0_peer_acc_multi[g][:n_tok]
                tmp.copy_(acc_host, non_blocking=True)
                acc_0.add_(tmp)

        now = time.monotonic()
        if now - self._last_log_t >= 15.0:
            self._last_log_t = now
            tot = max(1, self.stat_gpu_hits + self.stat_ram_hits + self.stat_nvme_reads)
            logger.info(
                "EXL3 multi-GPU stats: GPU=%.1f%% (%d) | RAM=%.1f%% (%d) | Disk=%.1f%% (%d, %.2f GiB)",
                100.0 * self.stat_gpu_hits / tot,
                self.stat_gpu_hits,
                100.0 * self.stat_ram_hits / tot,
                self.stat_ram_hits,
                100.0 * self.stat_nvme_reads / tot,
                self.stat_nvme_reads,
                self.stat_nvme_bytes / (1024**3),
            )

        return (acc_0 + sh_n.float()).to(x.dtype)

    def close(self) -> None:
        self._executor.shutdown(wait=False)
        self._fadv_executor.shutdown(wait=False)
        for st in self.layers.values():
            try:
                os.close(st.fd)
            except OSError:
                pass
        self.layers.clear()
