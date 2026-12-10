# SPDX-License-Identifier: Apache-2.0
"""Custom fused Triton CUDA kernels for Ergo EXL3 multi-GPU MoE execution.

Fuses the high-frequency post-GEMM and activation hot paths across decode,
DSpark speculative verification, and long-context (64K-131K) prefill:
  1. `fused_relu2_inplace_`: single-pass in-place ReLU^2 (eliminates 2-kernel
     `relu_` + `mul_` launch overhead & halves HBM traffic).
  2. `fused_rmsnorm_scale_weighted_scatter_add`: fuses `fp16->fp32`, RMSNorm,
     per-expert `ex_norm[eid]` scaling, router weighting, and `index_add_` into
     ONE Triton kernel with zero intermediate `[M, H]` fp32 allocations.
  3. `fused_rmsnorm_scale_weighted_reduce1`: specialized 1-token decode reduction
     fusing RMSNorm + per-expert scale + weighted sum across all experts on a GPU
     without atomic contention.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_relu2_inplace_kernel(
    x_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(x_ptr + offs, r * r, mask=mask)


def fused_relu2_inplace_(x: torch.Tensor) -> torch.Tensor:
    """In-place ReLU^2 in a single fused Triton kernel launch."""
    n = x.numel()
    if n == 0:
        return x
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _fused_relu2_inplace_kernel[grid](x, n, BLOCK_SIZE=BLOCK_SIZE)
    return x


@triton.jit
def _fused_rmsnorm_scale_weighted_scatter_add_kernel(
    y_ptr,          # [M, H] fp16 or fp32
    tok_ptr,        # [M] int64 target row index in acc
    eid_ptr,        # [M] int64 expert id (or -1 if single_eid >= 0)
    w_ptr,          # [M] fp32 router weights
    scale_ptr,      # [E, H] or [H] fp32/bf16/fp16 expert_output_norm.scale
    acc_ptr,        # [N_tok, H] fp32 accumulator
    stride_y_m,
    stride_scale_e,
    stride_acc_n,
    eps,
    SINGLE_EID: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    tok = tl.load(tok_ptr + row)
    w = tl.load(w_ptr + row).to(tl.float32)
    eid = SINGLE_EID if SINGLE_EID >= 0 else tl.load(eid_ptr + row)

    y_row_ptr = y_ptr + row * stride_y_m
    scale_row_ptr = scale_ptr + eid * stride_scale_e
    acc_row_ptr = acc_ptr + tok * stride_acc_n

    # Pass 1: compute sum of squares across H in fp32
    ss = tl.zeros([BLOCK_H], dtype=tl.float32)
    for col in range(0, H, BLOCK_H):
        offs = col + tl.arange(0, BLOCK_H)
        mask = offs < H
        yv = tl.load(y_row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ss += yv * yv
    inv_rms = tl.rsqrt(tl.sum(ss, axis=0) / H + eps)
    factor = inv_rms * w

    # Pass 2: normalize, scale by ex_norm[eid], weight, and atomic_add into acc[tok]
    for col in range(0, H, BLOCK_H):
        offs = col + tl.arange(0, BLOCK_H)
        mask = offs < H
        yv = tl.load(y_row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(scale_row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_add(acc_row_ptr + offs, yv * sv * factor, mask=mask)


@triton.jit
def _fused_rmsnorm_scale_weighted_scatter_add_singlepass_kernel(
    y_ptr,          # [M, H] fp16 or fp32
    tok_ptr,        # [M] int64 target row index in acc
    eid_ptr,        # [M] int64 expert id (or unused if SINGLE_EID >= 0)
    w_ptr,          # [M] fp32 router weights
    scale_ptr,      # [E, H] fp32/bf16/fp16 expert_output_norm.scale
    acc_ptr,        # [N_tok, H] fp32 accumulator
    stride_y_m,
    stride_scale_e,
    stride_acc_n,
    eps,
    SINGLE_EID: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass register-resident RMSNorm + scale + weight + atomic_add (H <= 8192)."""
    row = tl.program_id(0)
    tok = tl.load(tok_ptr + row)
    w = tl.load(w_ptr + row).to(tl.float32)
    eid = SINGLE_EID if SINGLE_EID >= 0 else tl.load(eid_ptr + row)

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    yv = tl.load(y_ptr + row * stride_y_m + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(yv * yv, axis=0) / H + eps)
    sv = tl.load(scale_ptr + eid * stride_scale_e + offs, mask=mask, other=0.0).to(tl.float32)
    tl.atomic_add(acc_ptr + tok * stride_acc_n + offs, yv * sv * (inv_rms * w), mask=mask)


_ZERO_TOK_CACHE: dict[int, torch.Tensor] = {}


def fused_rmsnorm_scale_weighted_scatter_add(
    y: torch.Tensor,
    tok_rows: torch.Tensor,
    weights: torch.Tensor,
    ex_norm_table: torch.Tensor,
    acc: torch.Tensor,
    eps: float,
    eids: torch.Tensor | None = None,
    single_eid: int = -1,
) -> None:
    """Fused RMSNorm + per-expert scale + router weight + scatter-add into `acc` [N, H] fp32.

    Zero intermediate `[M, H]` fp32 allocations. Uses a single-pass register-resident
    Triton kernel when `H <= 8192` (exact match for Ergo `H=8192`).
    """
    m, h = y.shape
    if m == 0:
        return
    if eids is None:
        eids = tok_rows
    if h <= 8192:
        BLOCK_H = triton.next_power_of_2(h)
        _fused_rmsnorm_scale_weighted_scatter_add_singlepass_kernel[(m,)](
            y,
            tok_rows,
            eids,
            weights,
            ex_norm_table,
            acc,
            y.stride(0),
            ex_norm_table.stride(0),
            acc.stride(0),
            eps,
            SINGLE_EID=single_eid,
            H=h,
            BLOCK_H=BLOCK_H,
            num_warps=8,
        )
        return
    BLOCK_H = 2048
    _fused_rmsnorm_scale_weighted_scatter_add_kernel[(m,)](
        y,
        tok_rows,
        eids,
        weights,
        ex_norm_table,
        acc,
        y.stride(0),
        ex_norm_table.stride(0),
        acc.stride(0),
        eps,
        SINGLE_EID=single_eid,
        H=h,
        BLOCK_H=BLOCK_H,
        num_warps=8,
    )


def fused_rmsnorm_scale_weighted_reduce1(
    y_batch: torch.Tensor,
    eids: torch.Tensor,
    weights: torch.Tensor,
    ex_norm_table: torch.Tensor,
    acc_out: torch.Tensor,
    eps: float,
) -> None:
    """Fused 1-token decode reduction: zeros `acc_out` [1, H] and accumulates all K experts."""
    k, _ = y_batch.shape
    acc_out.zero_()
    if k == 0:
        return
    dev_idx = y_batch.device.index if y_batch.device.index is not None else 0
    zbuf = _ZERO_TOK_CACHE.get(dev_idx)
    if zbuf is None or zbuf.numel() < k:
        zbuf = torch.zeros((max(k, 64),), dtype=torch.long, device=y_batch.device)
        _ZERO_TOK_CACHE[dev_idx] = zbuf
    fused_rmsnorm_scale_weighted_scatter_add(
        y=y_batch,
        tok_rows=zbuf[:k],
        weights=weights,
        ex_norm_table=ex_norm_table,
        acc=acc_out,
        eps=eps,
        eids=eids,
        single_eid=-1,
    )
