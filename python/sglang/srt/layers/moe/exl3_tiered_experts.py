# SPDX-License-Identifier: Apache-2.0
"""3-tier (GPU VRAM -> Exclusive Pinned RAM Victim Cache -> Chunked Zero-Copy NVMe/Storage)
EXL3 routed-expert store for Ergo (`ergoq-1`).

Optimizations:
- Zero-copy `libc.pread` directly into pinned host tensors (no Python `bytes` allocs, no memcpy, GIL-free).
- 4 MiB chunked parallel reads across `io_threads` (default 16) to saturate high-latency networked
  storage (e.g. Runpod Vast/NFS) and NVMe even when only 2-4 experts miss in a layer.
- Exclusive Tier-2 Pinned RAM victim cache: GPU evictions demote D2H into pinned RAM instead of
  duplicating GPU-resident experts, nearly doubling unique cached experts.
- `POSIX_FADV_DONTNEED` after reads to prevent Linux page-cache OOM in 50 GB RAM containers.
- Wave-safe prefill and compute-I/O overlap with Ergo's shared expert.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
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

# Load libc.pread once for zero-copy, GIL-releasing reads directly into pinned tensor memory.
_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_LIBC.pread.restype = ctypes.c_ssize_t

_READ_CHUNK_BYTES = int(os.environ.get("SGLANG_EXL3_READ_CHUNK_MB", "8")) << 20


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


def _pread_into_ptr(fd: int, dst_ptr: int, file_offset: int, nbytes: int) -> None:
    """Zero-copy, GIL-releasing pread directly into raw memory pointer."""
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
    """Per-layer disk index + Tier-1 GPU LRU cache + Exclusive Tier-2 pinned RAM victim cache."""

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
        self.hit_counts: List[int] = [0] * len(entries)

        # Tier-2 Exclusive Pinned RAM victim cache: pre-allocated [num_ram_slots, total_bytes] uint8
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
    """Handle for async-fetched experts of one MoE layer wave."""

    def __init__(
        self,
        store: "Exl3TieredExpertStore",
        layer_id: int,
        gpu_hits: Dict[int, ExpertViews],
        ram_pending: List[Tuple[int, ExpertViews, Optional[torch.cuda.Event]]],
        nvme_items: List[Tuple[int, ExpertViews, torch.Tensor, torch.Tensor, List[concurrent.futures.Future], int, int]],
    ) -> None:
        self.store = store
        self.layer_id = layer_id
        self.gpu_hits = gpu_hits
        self.ram_pending = ram_pending
        self.nvme_items = nvme_items

    def iter_ready_experts(self):
        """Yield `(expert_id, ExpertViews)` in fastest-ready order: GPU hits -> RAM hits -> NVMe misses."""
        for eid, views in self.gpu_hits.items():
            yield eid, views

        use_cuda = self.store.device.type == "cuda"
        cur_stream = torch.cuda.current_stream(self.store.device) if use_cuda else None
        io_stream = self.store._io_stream

        for eid, views, ev in self.ram_pending:
            if ev is not None and cur_stream is not None:
                cur_stream.wait_event(ev)
            yield eid, views

        if self.nvme_items:
            st = self.store.layers[self.layer_id]
            # Wait for each expert's chunk futures; fire H2D immediately once all chunks of an expert finish.
            # Track remaining chunks per expert so whichever expert finishes all its chunks first runs first!
            fut_to_idx: Dict[concurrent.futures.Future, int] = {}
            remaining = [len(item[4]) for item in self.nvme_items]
            for idx, item in enumerate(self.nvme_items):
                for fut in item[4]:
                    fut_to_idx[fut] = idx

            for fut in concurrent.futures.as_completed(fut_to_idx):
                fut.result()  # raise if read error
                idx = fut_to_idx[fut]
                remaining[idx] -= 1
                if remaining[idx] == 0:
                    eid, gpu_views, host_buf, gpu_buf, _futs, min_off, span = self.nvme_items[idx]
                    if use_cuda and io_stream is not None and cur_stream is not None:
                        with torch.cuda.stream(io_stream):
                            gpu_buf.copy_(host_buf, non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(io_stream)
                        cur_stream.wait_event(ev)
                    else:
                        gpu_buf.copy_(host_buf)
                    if self.store.fadv_dontneed and span > 0 and hasattr(os, "posix_fadvise"):
                        # Async page-cache drop off the critical path
                        self.store._fadv_executor.submit(
                            self.store._drop_page_cache, st.fd, min_off, span
                        )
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
                    "23.0" if device.type == "cuda" else "0.0",
                )
            )
        if ram_cache_gb is None:
            ram_cache_gb = float(os.environ.get("SGLANG_EXL3_RAM_CACHE_GB", "18.0"))
        if io_threads is None:
            io_threads = int(os.environ.get("SGLANG_EXL3_IO_THREADS", "16"))

        self.gpu_cache_bytes = int(max(0.0, gpu_cache_gb) * (1024**3))
        self.ram_cache_bytes = int(max(0.0, ram_cache_gb) * (1024**3))
        self.io_threads = max(1, io_threads)

        self.layers: Dict[int, _LayerTierState] = {}
        self._io_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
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
        atexit.register(self.close)

    def _index_checkpoint(self) -> None:
        t0 = time.monotonic()
        for lid in range(self.num_dense_blocks, self.num_hidden_layers):
            # Support both `ergoq-1` (`layer-NNN.safetensors`) and HF-sharded (`model-{lid+2:05d}-of-00066.safetensors`)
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
            # Auto-detect key layout: `up_proj.{e}.*` (ergoq-1) vs `experts.{e}.up_proj.*` (SourceHat)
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

        # Shared staging pool (top_k slots) for wave streaming & zero-copy bounce buffers.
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
            "EXL3 exclusive 3-tier cache: GPU=%d slots/layer (%.2f GiB), "
            "Exclusive RAM=%d slots/layer (%.2f GiB), total=%d cached/layer, "
            "IO threads=%d, chunk=%dMiB, fadv_dontneed=%s",
            gpu_slots,
            actual_gpu_gb,
            ram_slots,
            actual_ram_gb,
            gpu_slots + ram_slots,
            self.io_threads,
            _READ_CHUNK_BYTES >> 20,
            self.fadv_dontneed,
        )

    def _acquire_ram_slot(
        self, st: _LayerTierState, expert_id: int, pinned_ids: set[int]
    ) -> Optional[int]:
        if st.ram_pool is None:
            return None
        if expert_id in st.ram_lru:
            st.ram_lru.move_to_end(expert_id)
            return st.ram_lru[expert_id]
        if st.ram_free_slots:
            slot = st.ram_free_slots.pop()
            st.ram_lru[expert_id] = slot
            return slot
        best_victim = None
        best_slot = None
        best_cnt = 1 << 60
        checked = 0
        for victim_id, slot in st.ram_lru.items():
            if victim_id in pinned_ids:
                continue
            cnt = st.hit_counts[victim_id]
            if cnt < best_cnt:
                best_cnt = cnt
                best_victim = victim_id
                best_slot = slot
            checked += 1
            if checked >= 4:
                break
        if best_victim is not None and best_slot is not None:
            if st.hit_counts[expert_id] < best_cnt:
                return None
            del st.ram_lru[best_victim]
            st.ram_lru[expert_id] = best_slot
            return best_slot
        return None

    @staticmethod
    def _drop_page_cache(fd: int, offset: int, length: int) -> None:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass

    def _acquire_gpu_slot_with_demotion(
        self, st: _LayerTierState, expert_id: int, pinned_ids: set[int]
    ) -> Optional[int]:
        """Allocate or evict a GPU slot (LFU-admission + 4-way LFU-LRU), demoting victim to RAM."""
        if st.gpu_pool is None:
            return None
        if st.gpu_free_slots:
            slot = st.gpu_free_slots.pop()
            st.gpu_lru[expert_id] = slot
            return slot
        # Sample up to 4 oldest non-pinned candidates and find the lowest-frequency victim.
        best_victim = None
        best_slot = None
        best_cnt = 1 << 60
        checked = 0
        for victim_id, slot in st.gpu_lru.items():
            if victim_id in pinned_ids:
                continue
            cnt = st.hit_counts[victim_id]
            if cnt < best_cnt:
                best_cnt = cnt
                best_victim = victim_id
                best_slot = slot
            checked += 1
            if checked >= 4:
                break
        # Admission guard: do not let a cold/1-hit expert evict a proven hotter expert!
        if best_victim is not None and best_slot is not None:
            if st.hit_counts[expert_id] < best_cnt:
                return None
            del st.gpu_lru[best_victim]
            if st.ram_pool is not None and best_victim not in st.ram_lru:
                ram_slot = self._acquire_ram_slot(st, best_victim, pinned_ids)
                if ram_slot is not None:
                    if self.device.type == "cuda" and self._io_stream is not None:
                        with torch.cuda.stream(self._io_stream):
                            st.ram_pool[ram_slot].copy_(
                                st.gpu_pool[best_slot], non_blocking=True
                            )
                    else:
                        st.ram_pool[ram_slot].copy_(st.gpu_pool[best_slot])
            st.gpu_lru[expert_id] = best_slot
            return best_slot
        return None

    def _submit_chunked_expert_read(
        self, st: _LayerTierState, expert_id: int, host_flat: torch.Tensor
    ) -> Tuple[List[concurrent.futures.Future], int, int]:
        """Submit 4 MiB parallel zero-copy libc.pread tasks for one expert."""
        entry = st.entries[expert_id]
        base_ptr = host_flat.data_ptr()
        fd = st.fd
        futs: List[concurrent.futures.Future] = []
        min_off = entry.up_trellis.offset
        max_end = 0

        # Group tiny scale vectors (suh/svh) into one small task; split large trellis tensors into 4 MiB chunks.
        small_ops: List[Tuple[int, int, int]] = []
        for name, ts in (
            ("up_trellis", entry.up_trellis),
            ("up_suh", entry.up_suh),
            ("up_svh", entry.up_svh),
            ("dn_trellis", entry.dn_trellis),
            ("dn_suh", entry.dn_suh),
            ("dn_svh", entry.dn_svh),
        ):
            dst_off, nbytes = st.layout._by_name[name]
            if ts.offset < min_off:
                min_off = ts.offset
            if ts.offset + nbytes > max_end:
                max_end = ts.offset + nbytes

            if nbytes <= _READ_CHUNK_BYTES // 4:
                small_ops.append((base_ptr + dst_off, ts.offset, nbytes))
            else:
                for off in range(0, nbytes, _READ_CHUNK_BYTES):
                    clen = min(_READ_CHUNK_BYTES, nbytes - off)
                    futs.append(
                        self._executor.submit(
                            _pread_into_ptr,
                            fd,
                            base_ptr + dst_off + off,
                            ts.offset + off,
                            clen,
                        )
                    )

        if small_ops:
            def _read_small(ops=small_ops, _fd=fd):
                for p, fo, nb in ops:
                    _pread_into_ptr(_fd, p, fo, nb)
            futs.append(self._executor.submit(_read_small))

        return futs, min_off, max_end - min_off

    def prepare_layer_experts(
        self,
        layer_id: int,
        expert_ids: List[int],
        update_cache: bool = True,
    ) -> PreparedLayerExperts:
        """Kick off async RAM->GPU promotions and chunked zero-copy storage reads for one wave."""
        st = self.layers[layer_id]
        tb = st.layout.total_bytes
        pinned_set = set(expert_ids)
        use_cuda = self.device.type == "cuda"

        gpu_hits: Dict[int, ExpertViews] = {}
        ram_pending: List[Tuple[int, ExpertViews, Optional[torch.cuda.Event]]] = []
        nvme_items = []

        staging_idx = 0

        def _get_gpu_target(eid: int) -> Tuple[torch.Tensor, ExpertViews]:
            nonlocal staging_idx
            if update_cache and st.gpu_pool is not None:
                slot = self._acquire_gpu_slot_with_demotion(st, eid, pinned_set)
                if slot is not None:
                    return st.gpu_pool[slot], st.gpu_views[slot]
            assert staging_idx < self._num_staging, (
                f"Wave exceeded staging capacity ({self._num_staging})"
            )
            buf = self._gpu_staging[staging_idx, :tb]
            staging_idx += 1
            return buf, st.layout.views_from_flat(buf)

        # Ensure io_stream waits for current stream compute before reusing any GPU cache slot.
        if use_cuda and self._io_stream is not None:
            self._io_stream.wait_stream(torch.cuda.current_stream(self.device))

        ram_hits_list: List[Tuple[int, int]] = []
        nvme_misses_list: List[int] = []

        for eid in expert_ids:
            st.hit_counts[eid] += 1
            if eid in st.gpu_lru:
                st.gpu_lru.move_to_end(eid)
                gpu_hits[eid] = st.gpu_views[st.gpu_lru[eid]]
                self.stat_gpu_hits += 1
            elif eid in st.ram_lru:
                ram_slot = st.ram_lru.pop(eid) if update_cache and st.gpu_pool is not None else st.ram_lru[eid]
                if not (update_cache and st.gpu_pool is not None):
                    st.ram_lru.move_to_end(eid)
                ram_hits_list.append((eid, ram_slot))
                self.stat_ram_hits += 1
            else:
                nvme_misses_list.append(eid)
                self.stat_nvme_reads += 1
                self.stat_nvme_bytes += tb

        # 1) Promote RAM hits -> GPU via fast async PCIe H2D (and return RAM slot to free pool if promoted).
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
            if update_cache and st.gpu_pool is not None:
                st.ram_free_slots.append(ram_slot)
            ram_pending.append((eid, gpu_views, ev))

        # 2) Submit chunked zero-copy parallel pread tasks.
        bounce_idx = 0
        for eid in nvme_misses_list:
            gpu_buf, gpu_views = _get_gpu_target(eid)
            admitted_to_gpu = eid in st.gpu_lru
            # If not admitted to GPU (still warm or RAM has free space), admit into exclusive Tier-2 RAM!
            if (not admitted_to_gpu) and update_cache and st.ram_pool is not None:
                ram_slot = self._acquire_ram_slot(st, eid, pinned_set)
                if ram_slot is not None:
                    host_buf = st.ram_pool[ram_slot]
                else:
                    assert bounce_idx < self._num_staging, (
                        f"Wave exceeded bounce capacity ({self._num_staging})"
                    )
                    host_buf = self._host_bounce[bounce_idx, :tb]
                    bounce_idx += 1
            else:
                assert bounce_idx < self._num_staging, (
                    f"Wave exceeded bounce capacity ({self._num_staging})"
                )
                host_buf = self._host_bounce[bounce_idx, :tb]
                bounce_idx += 1

            futs, min_off, span = self._submit_chunked_expert_read(st, eid, host_buf)
            nvme_items.append((eid, gpu_views, host_buf, gpu_buf, futs, min_off, span))

        now = time.monotonic()
        if now - self._last_log_t >= 30.0:
            self._last_log_t = now
            tot = max(1, self.stat_gpu_hits + self.stat_ram_hits + self.stat_nvme_reads)
            logger.info(
                "EXL3 cache stats: GPU=%.1f%% (%d) | RAM=%.1f%% (%d) | Storage=%.1f%% (%d, %.2f GiB read)",
                100.0 * self.stat_gpu_hits / tot,
                self.stat_gpu_hits,
                100.0 * self.stat_ram_hits / tot,
                self.stat_ram_hits,
                100.0 * self.stat_nvme_reads / tot,
                self.stat_nvme_reads,
                self.stat_nvme_bytes / (1024**3),
            )

        return PreparedLayerExperts(self, layer_id, gpu_hits, ram_pending, nvme_items)

    def split_waves(
        self, layer_id: int, expert_ids: List[int]
    ) -> List[List[int]]:
        """Split `expert_ids` into waves where each wave has <= `_num_staging` non-GPU-cached experts."""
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
        self._fadv_executor.shutdown(wait=False)
        for st in self.layers.values():
            try:
                os.close(st.fd)
            except OSError:
                pass
        self.layers.clear()
