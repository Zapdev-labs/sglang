# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import logging
import os
import re
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_norm_residual_norm
from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm
from sglang.kernels.ops.moe.ep_moe_kernels import (
    expert_rmsnorm_masked_inplace,
    expert_rmsnorm_weighted_sum,
)
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.layers import linear as _lin
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.exl3_tiered_experts import Exl3TieredExpertStore
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.token_dispatcher import base as _td
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.exl3 import (
    EXL3_PARTS,
    Exl3Config,
    Exl3LinearMethod,
    exl3_matmul,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod, Mxfp4OnlineMoEMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)
_EXL3_EXPERT_KEY_RE = re.compile(
    r"^(?:model\.)?layers\.\d+\.feed_forward\.((up_proj|down_proj)\.\d+\.|experts\.\d+\.)"
)


class ErgoCpuEmbedding(nn.Module):
    """CPU-resident token embedding table (saves ~8.6 GB VRAM on single-GPU EXL3 serving)."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.num_embeddings = vocab_size
        self.embedding_dim = hidden_size
        self.weight = nn.Parameter(
            torch.empty((vocab_size, hidden_size), dtype=torch.bfloat16, device="cpu"),
            requires_grad=False,
        )

    def _apply(self, fn, recurse=True):
        # Never allow `.to(cuda)` to pull the 4.3 GB embedding table onto GPU VRAM.
        return self

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        param.data.copy_(loaded_weight.to(device="cpu", dtype=param.dtype))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.weight[input_ids.to("cpu", non_blocking=False)]
        return out.to(device=input_ids.device, non_blocking=False)


class ErgoModel(nn.Module):
    def __init__(self, c: ErgoConfig, qcfg=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.compute_dtype = c, torch.get_default_dtype()
        self._is_exl3 = isinstance(qcfg, Exl3Config)
        self._exl3_qcfg = qcfg if self._is_exl3 else None
        self._exl3_store: Optional[Exl3TieredExpertStore] = None
        use_cpu_emb = self._is_exl3 and (
            os.environ.get("SGLANG_ERGO_CPU_EMBEDDING", "1") == "1"
        )
        if use_cpu_emb:
            self.tok_embeddings = ErgoCpuEmbedding(c.vocab_size, c.hidden_size)
        else:
            dp, pfx = is_dp_attention_enabled(), add_prefix("tok_embeddings", prefix)
            kw = {"params_dtype": torch.float32, "use_attn_tp_group": dp, "prefix": pfx}
            self.tok_embeddings = VocabParallelEmbedding(c.vocab_size, c.hidden_size, **kw)
        self.layers = nn.ModuleList(
            ErgoBlock(c, i, qcfg, add_prefix(f"layers.{i}", prefix))
            for i in range(c.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(c.hidden_size, c.rms_norm_eps)
        self.aux_capture_layer_ids: tuple[int, ...] = ()

    def init_exl3_expert_store(self, model_dir: Optional[str] = None) -> None:
        if not self._is_exl3 or self._exl3_store is not None:
            return
        if not self.config.num_experts:
            return
        resolved_dir = (
            model_dir
            or os.environ.get("SGLANG_EXL3_MODEL_PATH")
            or (self._exl3_qcfg.model_path if self._exl3_qcfg else None)
            or getattr(self.config, "_name_or_path", None)
        )
        if not resolved_dir or not os.path.isdir(resolved_dir):
            raise ValueError(
                f"Cannot initialize EXL3 tiered expert store: invalid model_dir={resolved_dir!r}"
            )
        device = self.norm.weight.device
        store = Exl3TieredExpertStore(
            model_dir=resolved_dir,
            num_hidden_layers=self.config.num_hidden_layers,
            num_dense_blocks=self.config.num_dense_blocks,
            num_experts=self.config.num_experts,
            top_k=self.config.num_experts_per_tok,
            device=device,
            codebook=self._exl3_qcfg.codebook if self._exl3_qcfg else "mul1",
        )
        self._exl3_store = store
        for layer in self.layers:
            if isinstance(layer.feed_forward, ErgoMoEFeedForward):
                layer.feed_forward._exl3_store = store

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        x = self.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        res = x.float()
        hidden = self.layers[0].attention_norm(res).to(self.compute_dtype)
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        aux = []
        for lid, layer in enumerate(self.layers):
            res, hidden = layer(res, hidden, next_norms[lid], positions, forward_batch)
            if lid in self.aux_capture_layer_ids:
                aux.append(res.to(self.compute_dtype))
        return hidden, aux or None


class ErgoForCausalLM(nn.Module):
    def __init__(self, config: ErgoConfig, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self._is_exl3 = isinstance(quant_config, Exl3Config)
        self.config, self.model = config, ErgoModel(config, quant_config, prefix)
        dp_lm, pfx = get_parallel().enable_dp_lm_head, add_prefix("output", prefix)
        o_kw = {"prefix": pfx, "use_attn_tp_group": dp_lm}
        if self._is_exl3:
            o_kw["quant_config"] = quant_config
        self.output = ParallelLMHead(config.vocab_size, config.hidden_size, **o_kw)
        self.logits_processor, self._weights_loaded = LogitsProcessor(config), False

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        h, aux = self.model(input_ids, positions, forward_batch, input_embeds)
        lp = self.logits_processor
        return lp(input_ids, h, self.output, forward_batch, aux_hidden_states=aux)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        if self._is_exl3:
            self._load_weights_exl3(weights)
            return
        expected, loaded, local_ex = _checkpoint_weight_names(self), set(), {}
        p = get_parallel()
        for ckpt_name, weight in weights:
            m = re.fullmatch(r"(.+)\[(\d+):\d+\]", ckpt_name)
            name, first_id = (m.group(1), int(m.group(2))) if m else (ckpt_name, 0)
            name = name if name.startswith("output.") else f"model.{name}"
            if name not in expected:
                raise ValueError(f"Unexpected Ergo weight: {ckpt_name} (r={p.tp_rank})")
            mod_name, _, leaf = name.rpartition(".")
            mod = self.get_submodule(mod_name)
            is_ex = isinstance(mod, ErgoMoEFeedForward)
            if is_ex and leaf in _expert_stack_params(mod):
                seen = local_ex.setdefault(name, set())
                nw = weight.shape[0] if weight.ndim else 0
                lo = max(first_id, mod.first_local_expert_id)
                hi = min(first_id + nw, mod.end_local_expert_id)
                dup = () if self._weights_loaded else seen.intersection(range(lo, hi))
                if dup:
                    msg = f"Duplicate Ergo experts {name}: {sorted(dup)[:8]}"
                    raise ValueError(msg)
                seen.update(_load_experts(mod, leaf, weight, first_id))
            else:
                _load_checkpoint_weight(mod, leaf, weight)
                loaded.add(name)
        if not self._weights_loaded:
            for name, cov in local_ex.items():
                mod_e = self.get_submodule(name.rpartition(".")[0]).experts
                if len(cov) != (n_loc := mod_e.num_local_experts):
                    msg = f"Ergo {name}: {len(cov)}/{n_loc} (ep={p.moe_ep_rank})"
                    raise ValueError(msg)
                loaded.add(name)
            if missing := sorted(expected - loaded):
                msg = f"Missing Ergo weights (r={p.tp_rank}): {missing[:10]}"
                raise ValueError(msg)
        self.post_load_weights()

    def _load_weights_exl3(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        loaded_count = 0
        for ckpt_name, weight in weights:
            if _EXL3_EXPERT_KEY_RE.match(ckpt_name):
                # Routed experts are streamed on demand via Exl3TieredExpertStore.
                continue
            name = ckpt_name if ckpt_name.startswith("output.") else f"model.{ckpt_name}"
            mod_name, _, leaf = name.rpartition(".")
            if leaf in EXL3_PARTS:
                mod = self.get_submodule(mod_name)
                qm = getattr(mod, "quant_method", None)
                if not isinstance(qm, Exl3LinearMethod):
                    raise ValueError(
                        f"Expected Exl3LinearMethod for {ckpt_name}, got {type(qm).__name__}"
                    )
                qm.load_exl3_part(mod, leaf, weight)
            else:
                mod = self.get_submodule(mod_name)
                if leaf == "weight" and isinstance(getattr(mod, "quant_method", None), Exl3LinearMethod):
                    # Skip unquantized output.weight if overridden by EXL3 patch; load dense BF16 for layer 0 etc.
                    if name == "output.weight" and os.environ.get("SGLANG_EXL3_PATCH_FILE"):
                        continue
                    mod.quant_method.load_dense_weight(mod, weight)
                    loaded_count += 1
                    continue
                _load_checkpoint_weight(mod, leaf, weight)
            loaded_count += 1
        logger.info("Loaded %d resident Ergo EXL3 tensors", loaded_count)
        # Optional uncensored patch override (e.g. 39 attention.wo + 6-bit EXL3 output head)
        patch_path = os.environ.get("SGLANG_EXL3_PATCH_FILE")
        if patch_path and os.path.isfile(patch_path):
            from safetensors import safe_open
            patched = 0
            with safe_open(patch_path, framework="pt", device="cpu") as pf:
                for ckpt_name in pf.keys():
                    weight = pf.get_tensor(ckpt_name)
                    name = ckpt_name if ckpt_name.startswith("output.") else f"model.{ckpt_name}"
                    mod_name, _, leaf = name.rpartition(".")
                    mod = self.get_submodule(mod_name)
                    if leaf in EXL3_PARTS:
                        mod.quant_method.load_exl3_part(mod, leaf, weight)
                    else:
                        _load_checkpoint_weight(mod, leaf, weight)
                    patched += 1
            logger.info("Applied %d override tensors from %s", patched, patch_path)
        self.post_load_weights()
        self.model.init_exl3_expert_store()

    def post_load_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
        self._weights_loaded = True

    def get_input_embeddings(self) -> nn.Module:
        return self.model.tok_embeddings

    lm_head = property(lambda self: self.output)

    @property
    def capture_aux_hidden_states(self) -> bool:
        return bool(self.model.aux_capture_layer_ids)

    def get_embed_and_head(self):
        return self.model.tok_embeddings.weight, self.output.weight

    def get_attention_sliding_window_size(self) -> int:
        return self.config.local_attention_window - 1

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= lid < len(self.model.layers) for lid in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)


class ErgoBlock(nn.Module):
    def __init__(self, c: ErgoConfig, lid: int, qcfg, prefix: str) -> None:
        super().__init__()
        h, eps = c.hidden_size, c.rms_norm_eps
        exl3_qcfg = qcfg if isinstance(qcfg, Exl3Config) else None
        self.attention_norm, self.ffn_norm = ErgoRMSNorm(h, eps), ErgoRMSNorm(h, eps)
        self.attention = ErgoAttention(c, lid, add_prefix("attention", prefix), qcfg=exl3_qcfg)
        self.post_attention_norm = ErgoRMSNorm(h, eps)
        self.post_attention_residual = ErgoResidual(h)
        pfx = add_prefix("feed_forward", prefix)
        if not c.num_experts or lid < c.num_dense_blocks:
            self.feed_forward = ErgoDenseFeedForward(c, not c.num_experts, pfx, qcfg=exl3_qcfg)
        else:
            self.feed_forward = ErgoMoEFeedForward(c, lid, qcfg, pfx)
        self.post_ffn_norm = ErgoRMSNorm(h, eps)
        self.post_ffn_residual = ErgoResidual(h)

    def forward(self, res, x, next_norm, pos, fb):
        an, ar = self.post_attention_norm, self.post_attention_residual
        res, ffn_in = _blend(self.attention(x, pos, fb), res, an, ar, self.ffn_norm)
        fn, fr = self.post_ffn_norm, self.post_ffn_residual
        return _blend(self.feed_forward(ffn_in, fb), res, fn, fr, next_norm)


class ErgoAttention(nn.Module):
    def __init__(self, c: ErgoConfig, layer_id: int, prefix: str, qcfg=None) -> None:
        super().__init__()
        h, hd, eps = c.hidden_size, c.head_dim, c.rms_norm_eps
        nh, nkv, self.head_dim = c.num_attention_heads, c.num_key_value_heads, hd
        is_local = (layer_id + 1) % c.global_attention_every_n_layers != 0
        kw = {"bias": False, "parallel_group": "attn_tp", "quant_config": qcfg}
        wp, op = add_prefix("wqkv", prefix), add_prefix("wo", prefix)
        self.wqkv = _lin.QKVParallelLinear(h, hd, nh, nkv, prefix=wp, **kw)
        wo_kw = {"prefix": op, "use_dp_attention_reduce": True, **kw}
        self.wo = _lin.RowParallelLinear(nh * hd, h, **wo_kw)
        self.q_norm, self.k_norm = ErgoRMSNorm(hd, eps), ErgoRMSNorm(hd, eps)
        r_kw = {"rotary_dim": hd, "max_position": c.max_position_embeddings}
        r_kw |= {"base": c.rope_theta, "is_neox_style": False}
        self.rotary_emb = get_rope(hd, **r_kw) if is_local else None
        gs, win = c.global_attention_scale, c.local_attention_window - 1
        g_scale = gs if not is_local and gs is not None else 1.0
        q = self.wqkv
        a_kw = {"num_kv_heads": q.num_kv_heads, "layer_id": layer_id}
        a_kw |= {"sliding_window_size": win if is_local else -1}
        a_kw["prefix"] = add_prefix("attn", prefix)
        self.attn = RadixAttention(q.num_heads, hd, hd**-0.5 * g_scale, **a_kw)

    def forward(self, hidden_states, positions, forward_batch) -> torch.Tensor:
        # Idle DP ranks run empty batches, which RoPE cannot reshape.
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.wqkv(hidden_states)
        qs, kvs = self.wqkv.q_proj_shard_size, self.wqkv.kv_proj_shard_size
        q, k, v = qkv.split([qs, kvs, kvs], dim=-1)
        q, k = self._norm_heads(q, self.q_norm), self._norm_heads(k, self.k_norm)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        return self.wo(self.attn(q, k, v, forward_batch))[0]

    def _norm_heads(self, heads: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        rows = heads.contiguous().view(-1, self.head_dim)
        return _rms_norm_rows_(rows, norm.weight, norm.eps).view(heads.shape)


class ErgoDenseFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, gated: bool, prefix: str, qcfg=None) -> None:
        super().__init__()
        h = c.hidden_size
        d = c.intermediate_size if gated else c.first_dense_intermediate_size
        kw = {"bias": False, "parallel_group": "attn_tp", "quant_config": qcfg}
        if gated:
            p_ug = add_prefix("up_gate", prefix)
            self.up_gate = _lin.MergedColumnParallelLinear(h, [d, d], prefix=p_ug, **kw)
        else:
            self.up = _lin.ColumnParallelLinear(
                h, d, prefix=add_prefix("up", prefix), **kw
            )
        dn = {"prefix": add_prefix("down", prefix), "use_dp_attention_reduce": True}
        self.down, self._gated = _lin.RowParallelLinear(d, h, **dn, **kw), gated

    def forward(self, hidden_states, forward_batch) -> torch.Tensor:
        if self._gated:
            up, gate = self.up_gate(hidden_states)[0].chunk(2, dim=-1)
            return self.down(up * F.silu(gate))[0]
        return self.down(relu2(self.up(hidden_states)[0], fast_math=False))[0]


class ErgoMoEFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, lid: int, qcfg, prefix: str) -> None:
        super().__init__()
        p = get_parallel()
        # Per-expert norm precedes route reduction, so experts cannot shard across TP.
        if p.moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        self.layer_id = lid
        self._is_exl3 = isinstance(qcfg, Exl3Config)
        self._exl3_store: Optional[Exl3TieredExpertStore] = None
        self._exl3_codebook_id = qcfg.codebook_id if self._is_exl3 else 0
        self._routed_scaling_factor = c.moe_routed_scaling_factor
        self._top_k = c.num_experts_per_tok
        h, ne, self.rms_norm_eps = c.hidden_size, c.num_experts, c.rms_norm_eps
        self.attn_tp_size, self.attn_tp_rank = p.attn_tp_size, p.attn_tp_rank
        n_loc = ne // p.moe_ep_size
        self.first_local_expert_id = p.moe_ep_rank * n_loc
        self.end_local_expert_id = self.first_local_expert_id + n_loc
        self.gate_kernel = nn.Parameter(torch.empty(ne, h, dtype=torch.bfloat16))
        self.router_bias = nn.Parameter(torch.empty(ne, dtype=torch.float32))
        tk = {"top_k": c.num_experts_per_tok, "layer_id": lid, "renormalize": True}
        tk |= {"scoring_func": "sigmoid", "correction_bias": self.router_bias}
        tk |= {"routed_scaling_factor": c.moe_routed_scaling_factor}
        tk |= {"apply_routed_scaling_factor_on_output": True}
        self.topk_router = TopK(**tk, output_format=TopKOutputFormat.STANDARD)
        if self._is_exl3:
            self.quantize_experts_on_load = False
            self.experts = None
        else:
            is_mxfp8 = isinstance(qcfg, Fp8Config) and qcfg.use_mxfp8
            dg = get_moe_runner_backend().is_deep_gemm()
            q_on_load = is_mxfp8 and not qcfg.is_checkpoint_fp8_serialized and dg
            self.quantize_experts_on_load = q_on_load
            ex_qcfg = copy.copy(qcfg) if q_on_load else qcfg
            if q_on_load:
                ex_qcfg.is_checkpoint_fp8_serialized = True
            ex = {"num_experts": ne, "top_k": c.num_experts_per_tok, "hidden_size": h}
            ex |= {"intermediate_size": c.moe_intermediate_size, "layer_id": lid}
            ex |= {"quant_config": ex_qcfg, "prefix": add_prefix("experts", prefix)}
            ex |= {"activation": "relu2", "is_gated": False, "inplace": False}
            self.experts = FusedMoE(**ex, no_combine=True)
        self.expert_output_norm = ErgoNormScale((ne, h))
        sh_tp = p.enable_shared_experts_attn_tp and self.attn_tp_size > 1
        si = c.shared_intermediate_size
        sh_qcfg = qcfg if self._is_exl3 else None
        s_kw = {
            "bias": False,
            "parallel_group": "attn_tp" if sh_tp else "replicated",
            "quant_config": sh_qcfg,
        }
        up_p = add_prefix("shared_up_proj", prefix)
        dn_p = add_prefix("shared_down_proj", prefix)
        self.shared_up_proj = _lin.ColumnParallelLinear(h, si, prefix=up_p, **s_kw)
        d_kw = {"prefix": dn_p, "use_dp_attention_reduce": sh_tp, **s_kw}
        self.shared_down_proj = _lin.RowParallelLinear(si, h, **d_kw)
        self.shared_expert_output_norm = ErgoNormScale((h,))

    def forward(self, x: torch.Tensor, fb) -> torch.Tensor:
        if self._is_exl3:
            return self._forward_exl3(x)
        sh, _ = self.shared_up_proj(x)
        sh, _ = self.shared_down_proj(relu2(sh, fast_math=False))
        if self.attn_tp_size == 1:
            routed = self._run_routed_experts(x)
        else:
            n = x.shape[0]
            q, rem = divmod(n, self.attn_tp_size)
            # Match tensor_split so DeepEP v2 shards differ by at most one row.
            shard = x.tensor_split(self.attn_tp_size)[self.attn_tp_rank]
            r_sl, grp = self._run_routed_experts(shard), get_parallel().attn_tp_group
            if n == 0 or rem == 0:
                routed = r_sl if n == 0 else grp.all_gather(r_sl, dim=0)
            else:
                sz, h = q + 1, r_sl.shape[-1]
                pad = r_sl if r_sl.shape[0] == sz else r_sl.new_zeros((sz, h))
                if pad is not r_sl:
                    pad[: r_sl.shape[0]] = r_sl
                g = grp.all_gather(pad, dim=0).view(self.attn_tp_size, sz, h)
                head, tail = g[:rem].reshape(-1, h), g[rem:, :q].reshape(-1, h)
                routed = head if q == 0 else torch.cat((head, tail), 0)
        sh_n = _rms_norm_rows_(
            sh, self.shared_expert_output_norm.scale, self.rms_norm_eps
        )
        return (routed.float() + sh_n.float()).to(x.dtype)

    def _route_exl3(self, x: torch.Tensor):
        logits = F.linear(x.float(), self.gate_kernel.float())
        if x.is_cuda:
            topk_out = self.topk_router(x, logits)
            return topk_out.topk_ids, topk_out.topk_weights
        # CPU path (used in local unit tests without CUDA).
        scores = torch.sigmoid(logits)
        biased = scores + self.router_bias.unsqueeze(0)
        topk_ids = torch.topk(biased, k=self._top_k, dim=-1).indices
        topk_w = scores.gather(1, topk_ids)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        if self._routed_scaling_factor is not None:
            topk_w = topk_w * self._routed_scaling_factor
        return topk_ids, topk_w

    def _forward_exl3(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        store = self._exl3_store
        if store is None:
            raise RuntimeError(
                f"EXL3 tiered expert store not initialized for layer {self.layer_id}"
            )
        n_tok, h_dim = x.shape
        topk_ids, topk_weights = self._route_exl3(x)
        k = topk_ids.shape[1]

        flat_ids = topk_ids.reshape(-1)
        tok_idx = torch.arange(n_tok, device=x.device).repeat_interleave(k)
        order = torch.argsort(flat_ids, stable=True)
        unique_es, counts = torch.unique_consecutive(flat_ids[order], return_counts=True)
        tok_s = tok_idx[order]
        w_s = topk_weights.reshape(-1)[order].float()

        es_list = unique_es.tolist()
        counts_list = counts.tolist()
        expert_slices = {}
        start = 0
        for e, c in zip(es_list, counts_list):
            expert_slices[e] = (tok_s[start : start + c], w_s[start : start + c])
            start += c

        # Update LRU cache during decode / small batches; avoid thrashing on large prefill.
        update_cache = n_tok <= 16
        waves = store.split_waves(self.layer_id, es_list)

        # 1) Kick off wave 0 async RAM->GPU and NVMe->RAM->GPU transfers immediately.
        wave0 = (
            store.prepare_layer_experts(
                self.layer_id, waves[0], update_cache=update_cache
            )
            if waves
            else None
        )

        # 2) Overlap: run shared expert on GPU while wave 0 misses stream from RAM/NVMe.
        sh, _ = self.shared_up_proj(x)
        sh, _ = self.shared_down_proj(relu2(sh, fast_math=False))
        sh_n = _rms_norm_rows_(
            sh, self.shared_expert_output_norm.scale, self.rms_norm_eps
        )

        # 3) Run routed experts wave by wave as each expert becomes ready on GPU.
        acc = torch.zeros((n_tok, h_dim), dtype=torch.float32, device=x.device)
        cb = self._exl3_codebook_id
        ex_norm_scale = self.expert_output_norm.scale

        def _run_prepared(prep) -> None:
            for eid, views in prep.iter_ready_experts():
                rows, ww = expert_slices[eid]
                h_up = exl3_matmul(
                    x[rows],
                    views.up_trellis,
                    views.up_suh,
                    views.up_svh,
                    codebook_id=cb,
                    out_dtype=x.dtype,
                )
                h_up = relu2(h_up, fast_math=False)
                y = exl3_matmul(
                    h_up,
                    views.dn_trellis,
                    views.dn_suh,
                    views.dn_svh,
                    codebook_id=cb,
                    out_dtype=torch.float32,
                )
                y = F.rms_norm(y, (h_dim,), eps=self.rms_norm_eps) * ex_norm_scale[eid]
                acc.index_add_(0, rows, y.to(x.dtype).float() * ww.unsqueeze(1))

        if wave0 is not None:
            _run_prepared(wave0)
        for wave in waves[1:]:
            prep = store.prepare_layer_experts(
                self.layer_id, wave, update_cache=update_cache
            )
            _run_prepared(prep)

        return (acc + sh_n.float()).to(x.dtype)

    def _run_routed_experts(self, x: torch.Tensor) -> torch.Tensor:
        topk_out = self.topk_router(x, F.linear(x.float(), self.gate_kernel.float()))
        disp = self.experts.dispatcher
        d_out = disp.dispatch(hidden_states=x, topk_output=topk_out)
        routes = self.experts.run_moe_core(dispatch_output=d_out)
        return disp.combine(combine_input=self._finalize_routes(d_out, routes))

    def _finalize_routes(self, d_out: _td.DispatchOutput, routes: _td.CombineInput):
        lo, hi = self.first_local_expert_id, self.end_local_expert_id
        sc, hs = self.expert_output_norm.scale[lo:hi], routes.hidden_states
        eps = self.rms_norm_eps
        is_std = isinstance(routes, StandardCombineInput)
        if is_std or routes.routewise_layout == _td.RoutewiseLayout.TOKEN_TOPK:
            ids = d_out.topk_output.topk_ids if is_std else d_out.topk_ids
            w = d_out.topk_output.topk_weights if is_std else routes.topk_weights
            out = expert_rmsnorm_weighted_sum(
                hs, ids.to(torch.int32), w.float(), sc, eps
            )
            cls = StandardCombineInput if is_std else DeepEPv2CombineInput
            return cls(out) if is_std else cls(out, routes.topk_weights)
        assert isinstance(routes, DeepEPv2CombineInput)
        tp = min(32, max(8, -(-d_out.expected_m // 32)))
        rw, ends = routes.topk_weights.float(), d_out.psum_num_recv_tokens_per_expert
        kw = {"alignment": d_out.expert_alignment, "token_programs": tp}
        expert_rmsnorm_masked_inplace(hs, ends, sc, eps, **kw, route_weights=rw)
        return DeepEPv2CombineInput(hs, None)


class ErgoRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(size, dtype=torch.float32)), eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), self.weight.shape, self.weight, self.eps)


class ErgoNormScale(nn.Module):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    _direct_weight_update_error = (
        "ErgoResidual caches derived coefficients and requires checkpoint-format "
        "weight updates to refresh them; load_format='direct' is not supported."
    )

    def __init__(self, h: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(h, dtype=torch.float32))
        for buf in ("branch_coefficient", "residual_coefficient"):
            self.register_buffer(buf, torch.empty(h, dtype=torch.float32), False)

    def forward(self, branch: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        return self.branch_coefficient * branch + self.residual_coefficient * res

    def refresh_coefficients(self) -> None:
        s = self.scale.data
        sig = torch.sigmoid(s)
        # Update in place so captured CUDA graphs keep valid buffer addresses.
        self.branch_coefficient.copy_(sig)
        # Rewritten sqrt(1 - sigmoid^2) avoids cancellation at large positive scales.
        hi = sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s))
        rc = torch.where(s < 1.0, torch.sqrt(1.0 - sig * sig), hi)
        self.residual_coefficient.copy_(rc)


_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")


def _blend(br, res, bn: ErgoRMSNorm, blend: ErgoResidual, nn_: ErgoRMSNorm):
    if br.shape[0] == 0:
        res = blend(bn(br), res)
        return res, nn_(res).to(br.dtype)
    bc, rc = blend.branch_coefficient, blend.residual_coefficient
    return ergo_norm_residual_norm(br, res, bn.weight, bc, rc, nn_.weight, eps=bn.eps)


def _rms_norm_rows_(rows: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return rows if rows.shape[0] == 0 else fused_rmsnorm(rows, w, eps, inplace=True)


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    sfx = _SHARED_EXPERT_WEIGHT_SUFFIXES
    names = {
        n.removesuffix(".weight") if n.endswith(sfx) else n
        for n, _ in model.named_parameters()
        if ".experts." not in n
    }
    for name, mod in model.named_modules():
        if isinstance(mod, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(mod)}
    return names


def _expert_stack_params(mod: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    ex = mod.experts
    qm = ex.quant_method
    params = {"up_proj": ex.w13_weight, "down_proj": ex.w2_weight}
    online = mod.quantize_experts_on_load or isinstance(qm, Mxfp4OnlineMoEMethod)
    if not online and ex.w13_weight.element_size() == 1:
        if isinstance(qm, Fp8MoEMethod):
            s1, s2 = ex.w13_weight_scale_inv, ex.w2_weight_scale_inv
        elif isinstance(qm, Mxfp4MoEMethod):
            s1, s2 = ex.w13_weight_scale, ex.w2_weight_scale
        else:
            raise ValueError(f"Unsupported Ergo expert quant: {type(qm).__name__}")
        params |= {"up_proj_scale": s1, "down_proj_scale": s2}
    return params


def _load_checkpoint_weight(mod: nn.Module, leaf: str, weight: torch.Tensor) -> None:
    if isinstance(mod, _lin.QKVParallelLinear):
        hs = mod.head_size
        qs, kvs = mod.total_num_heads * hs, mod.total_num_kv_heads * hs
        for sid, shard in zip(("q", "k", "v"), weight.split([qs, kvs, kvs], dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(mod, _lin.MergedColumnParallelLinear):
        for sid, shard in enumerate(weight.chunk(2, dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(
        mod, (_lin.ColumnParallelLinear, _lin.RowParallelLinear)
    ) or isinstance(mod, (VocabParallelEmbedding, ErgoCpuEmbedding)):
        mod.weight_loader(mod.weight, weight)
    elif leaf in ("shared_up_proj", "shared_down_proj"):
        lin = getattr(mod, leaf)
        lin.weight_loader(lin.weight, weight.t())
    elif leaf == "gate_kernel":
        mod.gate_kernel.data.copy_(weight.t().to(torch.bfloat16))
    else:
        param = getattr(mod, leaf)
        if param.shape != weight.shape:
            msg = f"Ergo {leaf}: {tuple(weight.shape)} != {tuple(param.shape)}"
            raise ValueError(msg)
        param.data.copy_(weight)


def _load_experts(mod, leaf_name: str, experts: torch.Tensor, first_id: int):
    ex = mod.experts
    qm, param = ex.quant_method, _expert_stack_params(mod)[leaf_name]
    is_mxfp4_online = isinstance(qm, Mxfp4OnlineMoEMethod)
    bad_f = not (experts.is_floating_point() and param.dtype == torch.uint8)
    if is_mxfp4_online and bad_f:
        msg = f"Ergo online MXFP4 {leaf_name}: {experts.dtype}->{param.dtype}"
        raise ValueError(msg)
    if not (is_mxfp4_online or mod.quantize_experts_on_load):
        if experts.dtype != param.dtype:
            msg = f"Ergo expert {leaf_name}: {experts.dtype} != {param.dtype}"
            raise ValueError(msg)
    lo0 = mod.first_local_expert_id
    lo = max(first_id, lo0)
    hi = min(first_id + experts.shape[0], mod.end_local_expert_id)
    if lo >= hi:
        return range(0)
    loc_sl, loc = slice(lo - lo0, hi - lo0), experts[lo - first_id : hi - first_id]
    # Packed weights and UE8M0 scales already store the input dim last.
    if mod.quantize_experts_on_load or is_mxfp4_online or param.element_size() != 1:
        loc = loc.transpose(1, 2)
    up = leaf_name == "up_proj"
    if is_mxfp4_online:
        qm.load_online_slab(ex, "w13_weight" if up else "w2_weight", loc_sl, loc)
    elif not mod.quantize_experts_on_load:
        param.data[loc_sl].copy_(loc)
    else:
        scale = ex.w13_weight_scale_inv if up else ex.w2_weight_scale_inv
        loc = loc.to(param.device, ex.params_dtype).contiguous()
        qw, su8 = mxfp8_group_quantize(loc.view(-1, loc.shape[-1]))
        param.data[loc_sl].copy_(qw.view(loc.shape))
        scale.data[loc_sl].copy_(su8.view(scale.data[loc_sl].shape))
    return range(lo, hi)


EntryClass = ErgoForCausalLM
