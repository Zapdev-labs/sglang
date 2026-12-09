# SPDX-License-Identifier: Apache-2.0
"""3-tier (GPU VRAM -> Pinned Host RAM -> NVMe SSD) EXL3 routed-expert store for Ergo (`ergoq-1`).

Designed to serve 1.1T-parameter EXL3 MoE models (e.g. Ergo 3.25 bpw, ~459 GB) on a single
48 GB GPU + 50 GB RAM + local NVMe host without ever loading all 16,128 experts into RAM/VRAM.

Key properties:
- Zero-copy startup: parses only safetensors JSON headers (~60 ms for 63 layer files).
- Pre-allocated flat GPU & pinned RAM slot pools (no allocator fragmentation / GC spikes).
- Parallel `os.pread` worker pool + `POSIX_FADV_DONTNEED` to prevent Linux page-cache OOM.
- Compute-I/O overlap: async H2D & NVMe reads run concurrently with shared-expert & GPU-hit compute.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import json
import logging
import os
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.quantization.exl3 import CODEBOOK_MUL1, CODEBOOK_NAME_TO_ID

logger = logging.getLogger(__name__)

_DTYPE_BYTES = {
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "F32": 4,
    "U8": 1,
    "I8": 1,
}


@dataclass(frozen=True)
class _TensorSlice:
    offset: int  # absolute file byte offset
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
            # 16-byte align each tensor view inside the flat buffer for vectorized GPU loads.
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
    data_start = 8 + header_len
    return data_start, header


def _pread_into_bytearray(fd: int, dst: memoryview, offset: int, nbytes: int) -> None:
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, nbytes - done, offset + done)
        if not chunk:
            raise EOFError(f"Unexpected EOF at offset {offset + done} (fd={fd})")
        dst[done : done + len(chunk)] = chunk
        done += len(chunk)


class _LayerTierState:
    """Per-layer disk index + Tier-1 GPU LRU cache + Tier-2 pinned RAM LRU cache."""

    def __init__(
        self,
        layer_id: int,
        file_path: str,
        fd: int,
        entries: List[_ExpertDiskEntry],
        layout: _LayerExpertLayout,
    ) -> None:
        self.layer_id = layer_id
        self.file_path = file_path
        self.fd = fd
        self.entries = entries
        self.layout = layout

        # Tier-1 GPU cache: pre-allocated [num_gpu_slots, total_bytes] uint8
        self.gpu_pool: Optional[torch.Tensor] = None
        self.gpu_views: List[ExpertViews] = []
        self.gpu_lru: OrderedDict[int, int] = OrderedDict()  # expert_id -> slot_idx
        self.gpu_free_slots: List[int] = []

        # Tier-2 Pinned RAM cache: pre-allocated [num_ram_slots, total_bytes] uint8
        self.ram_pool: Optional[torch.Tensor] = None
        self.ram_lru: OrderedDict[int, int] = OrderedDict()  # expert_id -> slot_idx
        self.ram_free_slots: List[int] = []

    def allocate_caches(
        self,
        num_gpu_slots: int,
        num_ram_slots: int,
        device: torch.device,
    ) -> None:
        tb = self.layout.total_bytes
        if num_gpu_slots > 0:
            self.gpu_pool = torch.empty(
                (num_gpu_slots, tb), dtype=torch.uint8, device=device
            )
            self.gpu_views = [
                self.layout.views_from_flat(self.gpu_pool[i])
                for i in range(num_gpu_slots)
            ]
            self.gpu_free_slots = list(range(num_gpu_slots - 1, -1, -1))
        if num_ram_slots > 0:
            pin = device.type == "cuda"
            self.ram_pool = torch.empty(
                (num_ram_slots, tb), dtype=torch.uint8, device="cpu", pin_memory=pin
            )
            self.ram_free_slots = list(range(num_ram_slots - 1, -1, -1))


class PreparedLayerExperts:
    """Handle for async-fetched experts of one MoE layer forward pass."""

    def __init__(
        self,
        store: "Exl3TieredExpertStore",
        layer_id: int,
        gpu_hits: Dict[int, ExpertViews],
        ram_pending: List[Tuple[int, ExpertViews, Optional[torch.cuda.Event]]],
        nvme_futures: Dict[
            concurrent.futures.Future, Tuple[int, ExpertViews, int]
        ],
    ) -> None:
        self.store = store
        self.layer_id = layer_id
        self.gpu_hits = gpu_hits
        self.ram_pending = ram_pending
        self.nvme_futures = nvme_futures

    def iter_ready_experts(self):
        """Yield `(expert_id, ExpertViews)` in fastest-ready order: GPU hits -> RAM hits -> NVMe misses."""
        for eid, views in self.gpu_hits.items():
            yield eid, views

        use_cuda = self.store.device.type == "cuda"
        cur_stream = torch.cuda.current_stream(self.store.device) if use_cuda else None

        for eid, views, ev in self.ram_pending:
            if ev is not None and cur_stream is not None:
                cur_stream.wait_event(ev)
            yield eid, views

        if self.nvme_futures:
            for fut in concurrent.futures.as_completed(self.nvme_futures):
                eid, gpu_views, _slot_id = self.nvme_futures[fut]
                ev = fut.result()
                if ev is not None and cur_stream is not None:
                    cur_stream.wait_event(ev)
                yield eid, gpu_views


class Exl3TieredExpertStore:
    """Global 3-tier EXL3 routed-expert cache & streaming manager for Ergo `ergoq-1`."""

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
        self.fadv_dontneed = os.environ.get("SGLANG_EXL3_FADV_DONTNEED", "1") == "1"

        if gpu_cache_gb is None:
            gpu_cache_gb = float(
                os.environ.get(
                    "SGLANG_EXL3_GPU_CACHE_GB",
                    "20.0" if device.type == "cuda" else "0.0",
                )
            )
        if ram_cache_gb is None:
            ram_cache_gb = float(os.environ.get("SGLANG_EXL3_RAM_CACHE_GB", "22.0"))
        if io_threads is None:
            io_threads = int(os.environ.get("SGLANG_EXL3_IO_THREADS", "8"))

        self.gpu_cache_bytes = int(max(0.0, gpu_cache_gb) * (1024**3))
        self.ram_cache_bytes = int(max(0.0, ram_cache_gb) * (1024**3))
        self.io_threads = max(1, io_threads)

        self.layers: Dict[int, _LayerTierState] = {}
        self._lock = threading.Lock()
        self._io_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.io_threads, thread_name_prefix="exl3-nvme"
        )

        # Telemetry
        self.stat_gpu_hits = 0
        self.stat_ram_hits = 0
        self.stat_nvme_reads = 0
        self.stat_nvme_bytes = 0
        self._last_log_t = time.monotonic()

        self._index_checkpoint()
        self._allocate_pools()
        atexit.register(self.close)

    def _index_checkpoint(self) -> None:
        t0 = time.monotonic()
        for lid in range(self.num_dense_blocks, self.num_hidden_layers):
            fpath = os.path.join(self.model_dir, f"layer-{lid:03d}.safetensors")
            if not os.path.isfile(fpath):
                raise FileNotFoundError(f"Missing EXL3 layer file: {fpath}")
            data_start, header = _parse_safetensors_header(fpath)
            fd = os.open(fpath, os.O_RDONLY)
            entries: List[_ExpertDiskEntry] = []
            pfx = f"layers.{lid}.feed_forward."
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

                entries.append(
                    _ExpertDiskEntry(
                        up_trellis=_get(f"{pfx}up_proj.{e}.trellis"),
                        up_suh=_get(f"{pfx}up_proj.{e}.suh"),
                        up_svh=_get(f"{pfx}up_proj.{e}.svh"),
                        dn_trellis=_get(f"{pfx}down_proj.{e}.trellis"),
                        dn_suh=_get(f"{pfx}down_proj.{e}.suh"),
                        dn_svh=_get(f"{pfx}down_proj.{e}.svh"),
                    )
                )
            layout = _LayerExpertLayout(entries[0])
            self.layers[lid] = _LayerTierState(lid, fpath, fd, entries, layout)

        elapsed = (time.monotonic() - t0) * 1000.0
        total_disk_gb = sum(
            st.layout.total_bytes * self.num_experts for st in self.layers.values()
        ) / (1024**3)
        logger.info(
            "EXL3 indexed %d MoE layers (%d experts, %.1f GiB on disk) in %.1f ms",
            len(self.layers),
            len(self.layers) * self.num_experts,
            total_disk_gb,
            elapsed,
        )

    def _allocate_pools(self) -> None:
        if not self.layers:
            return
        max_expert_bytes = max(st.layout.total_bytes for st in self.layers.values())
        one_expert_all_layers = sum(st.layout.total_bytes for st in self.layers.values())

        # Shared staging pool (top_k slots) for streaming misses when GPU cache is small or during prefill.
        self._num_staging = max(self.top_k, 8)
        pin = self.device.type == "cuda"
        self._gpu_staging = torch.empty(
            (self._num_staging, max_expert_bytes), dtype=torch.uint8, device=self.device
        )
        self._host_bounce = torch.empty(
            (self._num_staging, max_expert_bytes),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=pin,
        )

        # Compute per-layer GPU and RAM cache slot counts.
        gpu_slots = (
            min(self.num_experts, self.gpu_cache_bytes // one_expert_all_layers)
            if one_expert_all_layers > 0
            else 0
        )
        ram_slots = (
            min(self.num_experts, self.ram_cache_bytes // one_expert_all_layers)
            if one_expert_all_layers > 0
            else 0
        )

        for st in self.layers.values():
            st.allocate_caches(gpu_slots, ram_slots, self.device)

        actual_gpu_gb = (
            gpu_slots * one_expert_all_layers + self._gpu_staging.nbytes
        ) / (1024**3)
        actual_ram_gb = (
            ram_slots * one_expert_all_layers + self._host_bounce.nbytes
        ) / (1024**3)
        logger.info(
            "EXL3 3-tier cache allocated: GPU=%d slots/layer (%.2f GiB), "
            "RAM=%d slots/layer (%.2f GiB), IO threads=%d, fadv_dontneed=%s",
            gpu_slots,
            actual_gpu_gb,
            ram_slots,
            actual_ram_gb,
            self.io_threads,
            self.fadv_dontneed,
        )

    def _read_expert_into_host_buf(
        self, st: _LayerTierState, expert_id: int, host_flat: torch.Tensor
    ) -> None:
        entry = st.entries[expert_id]
        raw_mv = memoryview(host_flat.numpy()).cast("B")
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
            _pread_into_bytearray(fd, raw_mv[dst_off : dst_off + nbytes], ts.offset, nbytes)
            if ts.offset < min_off:
                min_off = ts.offset
            if ts.offset + nbytes > max_end:
                max_end = ts.offset + nbytes
        if self.fadv_dontneed and hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(fd, min_off, max_end - min_off, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def _acquire_gpu_slot(
        self, st: _LayerTierState, expert_id: int, pinned_ids: set[int]
    ) -> Optional[int]:
        """Allocate or evict a GPU cache slot for `expert_id`, never evicting `pinned_ids`."""
        if st.gpu_pool is None:
            return None
        if st.gpu_free_slots:
            slot = st.gpu_free_slots.pop()
            st.gpu_lru[expert_id] = slot
            return slot
        for victim_id, slot in list(st.gpu_lru.items()):
            if victim_id not in pinned_ids:
                del st.gpu_lru[victim_id]
                st.gpu_lru[expert_id] = slot
                return slot
        return None

    def _acquire_ram_slot(
        self, st: _LayerTierState, expert_id: int, pinned_ids: set[int]
    ) -> Optional[int]:
        if st.ram_pool is None:
            return None
        if st.ram_free_slots:
            slot = st.ram_free_slots.pop()
            st.ram_lru[expert_id] = slot
            return slot
        for victim_id, slot in list(st.ram_lru.items()):
            if victim_id not in pinned_ids:
                del st.ram_lru[victim_id]
                st.ram_lru[expert_id] = slot
                return slot
        return None

    def prepare_layer_experts(
        self,
        layer_id: int,
        expert_ids: List[int],
        update_cache: bool = True,
    ) -> PreparedLayerExperts:
        """Kick off async RAM->GPU and NVMe->RAM->GPU transfers for a wave of `expert_ids`.

        Callers must ensure at most `self._num_staging` non-GPU-cached experts are in one wave
        (or use `iter_expert_waves`).
        """
        st = self.layers[layer_id]
        tb = st.layout.total_bytes
        pinned_set = set(expert_ids)
        use_cuda = self.device.type == "cuda"

        gpu_hits: Dict[int, ExpertViews] = {}
        ram_pending: List[Tuple[int, ExpertViews, Optional[torch.cuda.Event]]] = []
        nvme_futures: Dict[concurrent.futures.Future, Tuple[int, ExpertViews, int]] = {}

        staging_idx = 0

        def _get_gpu_target(eid: int) -> Tuple[torch.Tensor, ExpertViews]:
            nonlocal staging_idx
            if update_cache and st.gpu_pool is not None:
                slot = self._acquire_gpu_slot(st, eid, pinned_set)
                if slot is not None:
                    return st.gpu_pool[slot], st.gpu_views[slot]
            assert staging_idx < self._num_staging, (
                f"Wave exceeded staging capacity ({self._num_staging})"
            )
            buf = self._gpu_staging[staging_idx, :tb]
            staging_idx += 1
            return buf, st.layout.views_from_flat(buf)

        # Classify every requested expert.
        ram_hits_list: List[Tuple[int, int]] = []
        nvme_misses_list: List[int] = []

        for eid in expert_ids:
            if eid in st.gpu_lru:
                st.gpu_lru.move_to_end(eid)
                gpu_hits[eid] = st.gpu_views[st.gpu_lru[eid]]
                self.stat_gpu_hits += 1
            elif eid in st.ram_lru:
                st.ram_lru.move_to_end(eid)
                ram_hits_list.append((eid, st.ram_lru[eid]))
                self.stat_ram_hits += 1
            else:
                nvme_misses_list.append(eid)
                self.stat_nvme_reads += 1
                self.stat_nvme_bytes += tb

        # 1) Launch async H2D copies for RAM hits immediately on io_stream.
        for eid, ram_slot in ram_hits_list:
            gpu_buf, gpu_views = _get_gpu_target(eid)
            ram_buf = st.ram_pool[ram_slot]
            if use_cuda and self._io_stream is not None:
                with torch.cuda.stream(self._io_stream):
                    gpu_buf.copy_(ram_buf, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self._io_stream)
            else:
                gpu_buf.copy_(ram_buf)
                ev = None
            ram_pending.append((eid, gpu_views, ev))

        # 2) Submit parallel NVMe pread -> pinned RAM -> async H2D for NVMe misses.
        bounce_idx = 0
        for eid in nvme_misses_list:
            gpu_buf, gpu_views = _get_gpu_target(eid)
            ram_slot = (
                self._acquire_ram_slot(st, eid, pinned_set)
                if (update_cache and st.ram_pool is not None)
                else None
            )
            if ram_slot is not None:
                host_buf = st.ram_pool[ram_slot]
            else:
                assert bounce_idx < self._num_staging, (
                    f"Wave exceeded bounce capacity ({self._num_staging})"
                )
                host_buf = self._host_bounce[bounce_idx, :tb]
                bounce_idx += 1

            def _nvme_worker(
                _st=st, _eid=eid, _hbuf=host_buf, _gbuf=gpu_buf
            ) -> Optional[torch.cuda.Event]:
                self._read_expert_into_host_buf(_st, _eid, _hbuf)
                if use_cuda and self._io_stream is not None:
                    with self._lock:
                        with torch.cuda.stream(self._io_stream):
                            _gbuf.copy_(_hbuf, non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(self._io_stream)
                    return ev
                _gbuf.copy_(_hbuf)
                return None

            fut = self._executor.submit(_nvme_worker)
            nvme_futures[fut] = (eid, gpu_views, 0)

        now = time.monotonic()
        if now - self._last_log_t >= 30.0:
            self._last_log_t = now
            tot = max(1, self.stat_gpu_hits + self.stat_ram_hits + self.stat_nvme_reads)
            logger.info(
                "EXL3 cache stats: GPU=%.1f%% (%d) | RAM=%.1f%% (%d) | NVMe=%.1f%% (%d, %.2f GiB read)",
                100.0 * self.stat_gpu_hits / tot,
                self.stat_gpu_hits,
                100.0 * self.stat_ram_hits / tot,
                self.stat_ram_hits,
                100.0 * self.stat_nvme_reads / tot,
                self.stat_nvme_reads,
                self.stat_nvme_bytes / (1024**3),
            )

        return PreparedLayerExperts(
            self, layer_id, gpu_hits, ram_pending, nvme_futures
        )

    def split_waves(
        self, layer_id: int, expert_ids: List[int]
    ) -> List[List[int]]:
        """Split `expert_ids` into waves where each wave has <= `_num_staging` non-GPU-cached experts.

        Wave 0 always includes all GPU hits plus up to `_num_staging` misses, so decode (<= top_k
        unique experts) is always a single wave.
        """
        st = self.layers[layer_id]
        hits = [e for e in expert_ids if e in st.gpu_lru]
        misses = [e for e in expert_ids if e not in st.gpu_lru]
        if not misses:
            return [hits] if hits else []
        waves: List[List[int]] = []
        step = self._num_staging
        for i in range(0, len(misses), step):
            chunk = misses[i : i + step]
            if i == 0 and hits:
                waves.append(hits + chunk)
            else:
                waves.append(chunk)
        return waves

    def close(self) -> None:
        self._executor.shutdown(wait=False)
        for st in self.layers.values():
            try:
                os.close(st.fd)
            except OSError:
                pass
        self.layers.clear()
