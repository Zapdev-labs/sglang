# SPDX-License-Identifier: Apache-2.0
"""EXL3 (ExLlamaV3 trellis quantization) support for SGLang.

Supports `exllamav3_ext` CUDA kernels (2, 3, 4, 5, 6, 8 bits; 3inst / mcg / mul1 codebooks)
with a pure-PyTorch reference fallback for CPU unit testing.
"""
from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Dict, List, Optional

import torch
from torch import nn

from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)

logger = logging.getLogger(__name__)

EXL3_TILE = 16
EXL3_BLOCK = 128
CODEBOOK_3INST = 0
CODEBOOK_MCG = 1
CODEBOOK_MUL1 = 2
CODEBOOK_NAME_TO_ID = {
    "3inst": CODEBOOK_3INST,
    "mcg": CODEBOOK_MCG,
    "mul1": CODEBOOK_MUL1,
}
EXL3_PARTS = ("trellis", "suh", "svh", "mul1", "mcg")

_EXL3_EXT = None
_EXL3_EXT_CHECKED = False
_DENSE_SLICE_BYTES = int(os.environ.get("SGLANG_EXL3_DENSE_SLICE_MB", "64")) << 20
_GEMM_MAX_M = int(os.environ.get("SGLANG_EXL3_GEMM_MAX_M", "16"))
_XHAD_SCRATCH: Dict[int, torch.Tensor] = {}
_RECON_SCRATCH: Dict[int, torch.Tensor] = {}


def _get_xhad_scratch(device: torch.device, m: int, k: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else 0
    buf = _XHAD_SCRATCH.get(dev_idx)
    need = m * k
    if buf is None or buf.numel() < need:
        buf = torch.empty((max(need, _GEMM_MAX_M * max(k, 8192)),), dtype=torch.float16, device=device)
        _XHAD_SCRATCH[dev_idx] = buf
    return buf[:need].view(m, k)


def _get_recon_scratch(device: torch.device, k: int, n: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else 0
    buf = _RECON_SCRATCH.get(dev_idx)
    need = k * n
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.float16, device=device)
        _RECON_SCRATCH[dev_idx] = buf
    return buf[:need].view(k, n)


def get_exl3_ext():
    """Lazily load `exllamav3_ext` (or `exllamav3.exllamav3_ext`). Returns None if unavailable."""
    global _EXL3_EXT, _EXL3_EXT_CHECKED
    if _EXL3_EXT_CHECKED:
        return _EXL3_EXT
    _EXL3_EXT_CHECKED = True
    for mod_name in ("exllamav3_ext", "exllamav3.exllamav3_ext"):
        try:
            _EXL3_EXT = importlib.import_module(mod_name)
            logger.info("Loaded EXL3 CUDA extension from %s", mod_name)
            return _EXL3_EXT
        except ImportError:
            continue
    logger.warning(
        "exllamav3_ext not found; EXL3 will use pure-PyTorch fallback (testing only)."
    )
    return None


def _pytorch_hadamard_128(x: torch.Tensor) -> torch.Tensor:
    """Normalized 128-point Walsh-Hadamard transform along the last dim (CPU/testing fallback)."""
    orig_shape = x.shape
    h = x.float().reshape(-1, EXL3_BLOCK)
    step = 1
    while step < EXL3_BLOCK:
        h = h.view(-1, EXL3_BLOCK // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, EXL3_BLOCK)
        step *= 2
    h = h * (EXL3_BLOCK**-0.5)
    return h.reshape(orig_shape)


def _pytorch_fallback_matmul(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    codebook_id: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Lightweight deterministic PyTorch fallback when `exllamav3_ext` is unavailable (CPU tests)."""
    k = trellis.shape[0] * EXL3_TILE
    n = trellis.shape[1] * EXL3_TILE
    xh = _pytorch_hadamard_128(x.float() * suh.float())
    # Deterministic low-cost surrogate weight from trellis words for CPU shape/plumbing tests.
    w_blocks = trellis[..., : EXL3_TILE].float() * (1.0 / 32768.0)
    w = w_blocks.reshape(k // EXL3_TILE, n // EXL3_TILE, EXL3_TILE)
    w = w.unsqueeze(-1).expand(-1, -1, -1, EXL3_TILE).permute(0, 2, 1, 3).reshape(k, n)
    y = xh @ w
    y = _pytorch_hadamard_128(y) * svh.float()
    return y.to(out_dtype)


def exl3_matmul(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    codebook_id: int = CODEBOOK_MUL1,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Compute `x @ W_exl3` where `W_exl3` is encoded as `(trellis, suh, svh, codebook_id)`.

    Args:
        x: `[..., K]` activation tensor (fp16 or bf16).
        trellis: `[K // 16, N // 16, 16 * bits]` contiguous int16 tensor.
        suh: `[K]` float16 input Hadamard sign/scale vector.
        svh: `[N]` float16 output Hadamard sign/scale vector.
        codebook_id: 0 = 3inst, 1 = mcg, 2 = mul1.
        out_dtype: Output dtype (defaults to `x.dtype`).
    """
    if out_dtype is None:
        out_dtype = x.dtype
    orig_shape = x.shape
    k = trellis.shape[0] * EXL3_TILE
    n = trellis.shape[1] * EXL3_TILE
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    if m == 0:
        return x.new_empty((*orig_shape[:-1], n), dtype=out_dtype)

    ext = get_exl3_ext() if x_2d.is_cuda else None
    if ext is None:
        y = _pytorch_fallback_matmul(x_2d, trellis, suh, svh, codebook_id, out_dtype)
        return y.reshape(*orig_shape[:-1], n)

    x_fp16 = x_2d if (x_2d.dtype == torch.float16 and x_2d.is_contiguous()) else x_2d.to(torch.float16).contiguous()
    mcg = codebook_id == CODEBOOK_MCG
    mul1 = codebook_id == CODEBOOK_MUL1

    if m <= _GEMM_MAX_M:
        out = torch.empty((m, n), dtype=torch.float16, device=x_fp16.device)
        x_had = _get_xhad_scratch(x_fp16.device, m, k)
        ext.exl3_gemm(x_fp16, trellis, out, suh, x_had, svh, -1, mcg, mul1, 0)
        if out_dtype == torch.float16:
            return out.reshape(*orig_shape[:-1], n)
        return out.to(out_dtype).reshape(*orig_shape[:-1], n)

    # Large-M (prefill) path: Hadamard + sliced reconstruct + cuBLAS GEMM (reusing scratch buffers!).
    bits = trellis.shape[2] / EXL3_TILE
    xh = _get_xhad_scratch(x_fp16.device, m, k)
    ext.had_r_128(x_fp16, xh, suh, None, 1.0)
    y = torch.empty((m, n), dtype=torch.float16, device=x_fp16.device)

    max_cols = max(EXL3_BLOCK, (_DENSE_SLICE_BYTES // (2 * k)) // EXL3_BLOCK * EXL3_BLOCK)
    if max_cols >= n:
        w = _get_recon_scratch(x_fp16.device, k, n)
        ext.reconstruct(w, trellis, bits, mcg, mul1)
        torch.mm(xh, w, out=y)
    elif hasattr(ext, "reconstruct_slice"):
        w = _get_recon_scratch(x_fp16.device, k, max_cols)
        for start in range(0, n, max_cols):
            width = min(max_cols, n - start)
            w_view = w if width == max_cols else w[:, :width].contiguous()
            ext.reconstruct_slice(w_view, trellis, bits, mcg, mul1, start)
            torch.mm(xh, w_view, out=y[:, start : start + width])
    else:
        # Fallback if exllamav3_ext lacks reconstruct_slice: chunked exl3_gemm.
        x_had = torch.empty((_GEMM_MAX_M, k), dtype=torch.float16, device=x_fp16.device)
        for start in range(0, m, _GEMM_MAX_M):
            end = min(m, start + _GEMM_MAX_M)
            chunk = x_fp16[start:end]
            ext.exl3_gemm(
                chunk,
                trellis,
                y[start:end],
                suh,
                x_had[: end - start],
                svh,
                -1,
                mcg,
                mul1,
                0,
            )
        return y.to(out_dtype).reshape(*orig_shape[:-1], n)

    ext.had_r_128(y, y, None, svh, 1.0)
    return y.to(out_dtype).reshape(*orig_shape[:-1], n)


class Exl3Config(QuantizationConfig):
    """QuantizationConfig for EXL3 checkpoints (including Ergo `ergoq-1` layout)."""

    def __init__(
        self,
        codebook: str = "mul1",
        layout: Optional[str] = None,
        bits_per_weight: Optional[float] = None,
        widths: Optional[Dict[str, Any]] = None,
        model_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.codebook = codebook
        self.codebook_id = CODEBOOK_NAME_TO_ID.get(codebook, CODEBOOK_MUL1)
        self.layout = layout
        self.bits_per_weight = bits_per_weight
        self.widths = widths or {}
        self.model_path = model_path

    def get_name(self) -> str:
        return "exl3"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "Exl3Config":
        hf_config = config.get("hf_config")
        model_path = getattr(hf_config, "_name_or_path", None) if hf_config else None
        if not model_path or not os.path.isdir(model_path):
            env_path = os.environ.get("SGLANG_EXL3_MODEL_PATH")
            if env_path and os.path.isdir(env_path):
                model_path = env_path
        return cls(
            codebook=config.get("codebook", "mul1"),
            layout=config.get("layout"),
            bits_per_weight=config.get("bits_per_weight"),
            widths=config.get("widths"),
            model_path=model_path,
        )

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg: Dict[str, Any], user_quant: Optional[str]
    ) -> Optional[str]:
        if (
            isinstance(hf_quant_cfg, dict)
            and hf_quant_cfg.get("quant_method") == "exl3"
            and user_quant in (None, "exl3")
        ):
            return "exl3"
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        if isinstance(layer, ParallelLMHead):
            return Exl3LinearMethod(self, prefix)
        if isinstance(layer, VocabParallelEmbedding):
            return None
        if isinstance(layer, LinearBase):
            return Exl3LinearMethod(self, prefix)
        return None


class Exl3LinearMethod(LinearMethodBase):
    """EXL3 quantized linear method for dense projections and ParallelLMHead (TP=1)."""

    def __init__(self, quant_config: Exl3Config, prefix: str = "") -> None:
        self.quant_config = quant_config
        self.prefix = prefix

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if input_size_per_partition != input_size or sum(output_partition_sizes) != output_size:
            raise NotImplementedError(
                f"EXL3 {self.prefix}: tensor-parallel EXL3 is not implemented (use tp_size=1)"
            )
        layer.exl3_in_size = input_size
        layer.exl3_out_size = output_size
        layer.exl3_codebook_id = self.quant_config.codebook_id
        layer.exl3_trellis = None
        layer.exl3_suh = None
        layer.exl3_svh = None
        layer.exl3_dense_weight = None
        # Zero-width placeholder weight so SGLang's lm_head / model inspection works cleanly.
        if not hasattr(layer, "weight"):
            layer.register_parameter(
                "weight",
                nn.Parameter(
                    torch.empty((output_size, 0), dtype=params_dtype),
                    requires_grad=False,
                ),
            )

    def load_dense_weight(self, layer: nn.Module, tensor: torch.Tensor) -> None:
        dev = layer.weight.device
        layer.exl3_dense_weight = tensor.to(device=dev, dtype=layer.weight.dtype).contiguous()

    def load_exl3_part(
        self, layer: nn.Module, part: str, tensor: torch.Tensor
    ) -> None:
        dev = layer.weight.device
        layer.exl3_dense_weight = None
        if part == "trellis":
            layer.exl3_trellis = tensor.to(device=dev, dtype=torch.int16).contiguous()
        elif part == "suh":
            layer.exl3_suh = tensor.to(device=dev, dtype=torch.float16).contiguous()
        elif part == "svh":
            layer.exl3_svh = tensor.to(device=dev, dtype=torch.float16).contiguous()
        elif part == "mul1":
            layer.exl3_codebook_id = CODEBOOK_MUL1
        elif part == "mcg":
            layer.exl3_codebook_id = CODEBOOK_MCG
        else:
            raise ValueError(f"Unknown EXL3 tensor part: {part} for {self.prefix}")

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if layer.exl3_dense_weight is not None:
            return torch.nn.functional.linear(x, layer.exl3_dense_weight, bias)
        if layer.exl3_trellis is None or layer.exl3_suh is None or layer.exl3_svh is None:
            raise RuntimeError(f"EXL3 weights not loaded for {self.prefix}")
        out = exl3_matmul(
            x,
            layer.exl3_trellis,
            layer.exl3_suh,
            layer.exl3_svh,
            codebook_id=layer.exl3_codebook_id,
            out_dtype=x.dtype,
        )
        if bias is not None:
            out = out + bias
        return out
