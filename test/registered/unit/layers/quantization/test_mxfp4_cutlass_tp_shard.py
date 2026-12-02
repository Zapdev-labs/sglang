import math
import sys
import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.models.gpt_oss import GptOssForCausalLM
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MXFP4_BLOCK = 32
GPT_OSS_INTERMEDIATE = 2880
GPT_OSS_HIDDEN = 2880


def loader_rank_intermediate(intermediate_size, tp_size):
    # Mirrors per_rank_intermediate_size in
    # GptOssForCausalLM._load_mxfp4_experts_weights (models/gpt_oss.py).
    blocks = intermediate_size // MXFP4_BLOCK
    return math.ceil(blocks / tp_size) * MXFP4_BLOCK


class TestMxfp4CutlassTpShard(CustomTestCase):
    """Loading gpt-oss MXFP4 weights with tp=4 or tp=8 on the CUTLASS MoE path
    crashed with a size mismatch: the checkpoint is split into whole 32-element
    blocks per rank, which is wider than the buffer allocated for
    intermediate_size / tp.
    """

    def _create_weights(
        self, fi_kernel, tp_size, tp_rank=0, intermediate=GPT_OSS_INTERMEDIATE
    ):
        method = object.__new__(Mxfp4MoEMethod)
        method.use_marlin = False
        method.use_deep_gemm = False
        method.use_mega_moe = False
        method.use_aiter_moe = False
        method.use_flashinfer = True
        method._fi_kernel = fi_kernel
        self.method = method
        layer = torch.nn.Module()
        layer.moe_runner_config = MoeRunnerConfig()
        layer.num_local_experts = 2
        layer.moe_tp_size = tp_size
        layer.moe_tp_rank = tp_rank
        with override_platform(is_sm100=False):
            method.create_weights(
                layer,
                num_experts=2,
                hidden_size=GPT_OSS_HIDDEN,
                intermediate_size_per_partition=intermediate // tp_size,
                params_dtype=torch.bfloat16,
                with_bias=True,
            )
        return layer

    def test_buffers_match_the_loader_shard(self):
        for fi_kernel in ("cutlass_sm90", "cutlass_sm120"):
            for tp_size in (1, 2, 4, 8):
                with self.subTest(fi_kernel=fi_kernel, tp_size=tp_size):
                    layer = self._create_weights(fi_kernel, tp_size)
                    rows = loader_rank_intermediate(GPT_OSS_INTERMEDIATE, tp_size)
                    self.assertEqual(layer.w2_weight.shape[2], rows // 2)
                    self.assertEqual(
                        layer.w2_weight_scale.shape[2], rows // MXFP4_BLOCK
                    )
                    self.assertEqual(layer.w13_weight.shape[1], 2 * rows)
                    self.assertEqual(layer.w13_weight_bias.shape[1], 2 * rows)

    def test_humming_range_ignores_short_shard_tail(self):
        # The last rank loads fewer channels than its buffer holds; the rest
        # keeps scale 127 and must not reach Humming's per-expert range.
        # (3072, 2880): the config is wider than the checkpoint.
        tp_size, tp_rank = 4, 3
        for config_inter, expect_loaded in (
            (GPT_OSS_INTERMEDIATE, 672),
            (3072, 576),
        ):
            with self.subTest(config_intermediate=config_inter):
                self._check_humming_inputs(
                    config_inter, tp_size, tp_rank, expect_loaded
                )

    def _load_through_gpt_oss_loader(self, layer, config_inter, loaded, tp_rank):
        gen = torch.Generator().manual_seed(0)

        def checkpoint(*shape):
            return torch.randint(100, 111, shape, generator=gen).to(torch.uint8)

        n = GPT_OSS_INTERMEDIATE
        e = layer.num_local_experts
        ckpt_w13 = checkpoint(e, 2 * n, GPT_OSS_HIDDEN // MXFP4_BLOCK)
        ckpt_w2 = checkpoint(e, GPT_OSS_HIDDEN, n // MXFP4_BLOCK)

        def copy_into_leading_slice(param, loaded_weight, **kwargs):
            param.data[tuple(slice(0, d) for d in loaded_weight.shape)] = loaded_weight

        mlp = torch.nn.Module()
        mlp.experts = layer
        model = GptOssForCausalLM.__new__(GptOssForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = types.SimpleNamespace(
            intermediate_size=config_inter,
            original_intermediate_size=n,
            num_local_experts=e,
        )
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.model.layers[0].mlp = mlp
        layer.moe_ep_rank, layer.moe_ep_size = 0, 1
        for name in ("w13_weight_scale", "w2_weight_scale"):
            param = getattr(layer, name)
            param.data.fill_(127)
            param.weight_loader = copy_into_leading_slice
        model._load_mxfp4_experts_weights(
            iter(
                [
                    ("model.layers.0.mlp.experts.gate_up_proj_scales", ckpt_w13),
                    ("model.layers.0.mlp.experts.down_proj_scales", ckpt_w2),
                ]
            )
        )

        start = tp_rank * loader_rank_intermediate(config_inter, 4)
        w13_src = torch.full_like(layer.w13_weight_scale.data, 127)
        w2_src = torch.full_like(layer.w2_weight_scale.data, 127)
        w13_src[:, : 2 * loaded] = ckpt_w13[:, 2 * start : 2 * (start + loaded)]
        w2_src[:, :, : loaded // MXFP4_BLOCK] = ckpt_w2[
            :, :, start // MXFP4_BLOCK : (start + loaded) // MXFP4_BLOCK
        ]
        return w13_src, w2_src

    def _check_humming_inputs(self, config_inter, tp_size, tp_rank, loaded):
        captured = []

        def fake_humming(weights, scales, **kwargs):
            captured.append(scales.clone())
            return weights, scales, torch.zeros(scales.shape[0], 2)

        fake_fused_moe = types.ModuleType("flashinfer.fused_moe")
        fake_fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming = fake_humming
        fake_flashinfer = types.ModuleType("flashinfer")
        fake_flashinfer.fused_moe = fake_fused_moe

        layer = self._create_weights("cutlass_sm90", tp_size, tp_rank, config_inter)
        layer.moe_runner_config = types.SimpleNamespace(gate_up_interleaved=True)
        w13_src, w2_src = self._load_through_gpt_oss_loader(
            layer, config_inter, loaded, tp_rank
        )
        n_groups = loaded // MXFP4_BLOCK
        self.assertTrue(torch.equal(layer.w13_weight_scale.data, w13_src))
        self.assertTrue(torch.equal(layer.w2_weight_scale.data, w2_src))

        method = self.method
        method._use_sm90_humming = True
        with mock.patch.dict(
            sys.modules,
            {"flashinfer": fake_flashinfer, "flashinfer.fused_moe": fake_fused_moe},
        ):
            method._process_weights_for_sm90_cutlass(layer)

        w13_in, w2_in = captured
        n_pad = method._padded_intermediate
        k_groups = GPT_OSS_HIDDEN // MXFP4_BLOCK
        for name, got, src in (("w13", w13_in, w13_src), ("w2", w2_in, w2_src)):
            expected = src[:, 0, 0].view(-1, 1, 1).expand_as(got).clone()
            if name == "w13":
                expected[:, :loaded, :k_groups] = src[:, 1 : 2 * loaded : 2, :k_groups]
                expected[:, n_pad : n_pad + loaded, :k_groups] = src[
                    :, 0 : 2 * loaded : 2, :k_groups
                ]
            else:
                expected[:, :GPT_OSS_HIDDEN, :n_groups] = src[
                    :, :GPT_OSS_HIDDEN, :n_groups
                ]
            self.assertTrue(torch.equal(got, expected), name)
            self.assertFalse((got == 127).any(), name)

    def test_online_mxfp4_slab_and_ipc_restore(self):
        from sglang.srt.layers.quantization import fp8_utils, mxfp4
        from sglang.srt.model_executor.model_runner_components import (
            weight_updater as wu,
        )

        get, ns = getattr, types.SimpleNamespace
        nop, pt = mock.Mock(return_value=None), mock.patch.object
        M, P, u8, bf = torch.nn.Module, torch.nn.Parameter, torch.uint8, torch.bfloat16
        eq, ok_eq = self.assertEqual, lambda a, b: self.assertTrue(torch.equal(a, b))

        def _mk(gated=False, tp=1, rank=0):
            qm = object.__new__(mxfp4.Mxfp4OnlineMoEMethod)
            qm.use_marlin = qm.use_mega_moe = qm.use_aiter_moe = False
            qm.use_flashinfer, qm.use_deep_gemm, qm._fi_kernel = False, True, None
            ly = M()
            ly.moe_runner_config = MoeRunnerConfig(is_gated=gated)
            ly.num_local_experts, ly.quant_method = 2, qm
            ly.moe_tp_size, ly.moe_tp_rank, ly.use_presharded_weights = tp, rank, False
            ly._weight_loader_expert_ids = lambda _p, e: [e - 2] if 2 <= e < 4 else []
            qm.create_weights(ly, 2, 64, 32, bf, weight_loader=nop if gated else None)
            return qm, ly

        m, ly = _mk()
        w = torch.randn(2, 32, 64, dtype=bf)
        m.load_online_slab(ly, "w13_weight", slice(0, 2), w)
        ep, es = mxfp4.quantize_to_mxfp4(w)
        eq((ly.w13_weight.dtype, ly.w13_weight.shape), (u8, (2, 32, 32)))
        ok_eq(ly.w13_weight.data, ep)
        ok_eq(ly.w13_weight_scale.data, es)
        with self.assertRaises(ValueError):
            m.load_online_slab(ly, "w13_weight", slice(0, 2), w[:, :16])
        ly.w13_weight.data = torch.ones(2, 48, 32, dtype=u8)
        ly.w13_weight_scale.data = torch.zeros(2, 48, 2, dtype=u8)
        m.load_online_slab(ly, "w13_weight", slice(0, 2), w)
        ok_eq(ly.w13_weight.data[:, :32], ep)
        self.assertTrue((ly.w13_weight.data[:, 32:] == 0).all())
        self.assertTrue((ly.w13_weight_scale.data[:, 32:] == 127).all())
        wk = (
            "tp_rank device gpu_id model_config custom_weight_loaders "
            "get_model update_model_fields recapture_cuda_graph get_model_runner"
        ).split()
        ce = "sglang.srt.checkpoint_engine.checkpoint_engine_worker"
        off = pt(wu, "assert_weight_cache_inactive")

        def _ipc(mod, fn, post=False):
            ld = lambda _: lambda ts: ts and mod.lm_head.weight.data.copy_(ts[0][1])
            d = {"__init__": lambda s, _: None, "get_model_loader": ld}
            d["update_weights_from_ipc"] = lambda s, _: fn(s)
            if post:
                d["get_post_hook"] = lambda s: lambda: None
            wv = (0, "cpu", 0, None, {}, lambda: mod, nop, nop, nop)
            up = wu.WeightUpdater(**dict(zip(wk, wv)))
            wm = {ce: ns(SGLangCheckpointEngineWorkerExtensionImpl=type("_W", (), d))}
            with mock.patch.dict(sys.modules, wm), off:
                return up.update_weights_from_ipc(ns(zmq_handles={}))

        nv, nv_d, nv_h = M(), M(), M()
        nv.dense, nv.lm_head, nv_d.nvfp4_online_quantized = nv_d, nv_h, True
        bad = mock.Mock(side_effect=AssertionError())
        nv_d.quant_method = ns(restore_weights_before_loading=bad)
        nv_d.weight = P(torch.full((4, 4), 7, dtype=u8), False)
        nv_h.weight = P(torch.zeros(2, 2), False)
        t1 = [("lm", torch.ones(2, 2))]
        ok, _ = _ipc(nv, lambda s: s.get_model_loader()(t1))
        self.assertTrue(ok and (nv_d.weight == 7).all() and (nv_h.weight == 1).all())
        m2, ps = M(), ("w13", "w2")
        m2.l0, m2.l1 = _mk()[1], _mk()[1]
        lbs, ptrs, unp = (m2.l0, m2.l1), [], []
        u0 = fp8_utils.unpack_deepgemm_ue8m0_scale
        for lb in lbs:
            for p in ps:
                wp, sc = get(lb, f"{p}_weight"), get(lb, f"{p}_weight_scale")
                wp.data = wp.data.view(torch.int8)
                pad = torch.zeros((*sc.shape[:-1], (-sc.shape[-1]) % 4), dtype=u8)
                sc.data = torch.cat([sc.data, pad], -1).contiguous().view(torch.int32)
                ptrs.append(sc.data.data_ptr())
                unp.append(u0(sc.data, wp.shape[2] // 16))
        oom_seq = [*unp[:3], MemoryError("OOM")]
        with pt(fp8_utils, "unpack_deepgemm_ue8m0_scale", side_effect=oom_seq):
            ok, msg = _ipc(m2, lambda s: s.get_model_loader()([]))
        cur_p = [get(b, f"{p}_weight_scale").data.data_ptr() for b in lbs for p in ps]
        cur_dt = [get(b, f"{p}_weight").dtype for b in lbs for p in ps]
        eq((ok, "OOM" in msg, cur_p, cur_dt), (False, True, ptrs, [torch.int8] * 4))
        sw = lambda s: (
            s.get_model_loader()([]),
            self.assertRaises(RuntimeError, s.get_post_hook()),
        )
        re = RuntimeError("rp")
        with pt(wu.DefaultModelLoader, "postprocess_weights", side_effect=re):
            ok, msg = _ipc(m2, sw, post=True)
        cp = [get(b, f"{p}_weight_scale").data.data_ptr() for b in lbs for p in ps]
        cs = [get(b, f"{p}_weight_scale").dtype for b in lbs for p in ps]
        cw = [get(b, f"{p}_weight").dtype for b in lbs for p in ps]
        eq((ok, "rp" in msg, cp, cs), (False, True, ptrs, [torch.int32] * 4))
        eq(cw, [torch.int8] * 4)
        p0, p1 = (pt(b.quant_method, "process_weights_after_loading") for b in lbs)
        with p0 as m0, p1 as m1:
            ok, _ = _ipc(m2, lambda s: (s.get_model_loader()([]), 1 / 0))
        eq((ok, m0.call_count, m1.call_count), (False, 1, 1))
        dq = lambda x, n="w13_weight": mxfp4._dequant_mxfp4_to_bf16_torch(
            get(x, n).data, get(x, f"{n}_scale").data
        )
        mu = lambda t: t.mean().item()
        vs = [torch.full((2, 32, 64), v) for v in (1.0, 2.0, -2.0, -4.0)]
        g3, w1 = torch.cat(vs, 1).to(bf), torch.full((64, 64), 3.0, dtype=bf)
        ep13 = torch.cat([torch.zeros(2, 128, 64, dtype=bf), g3], 0)
        z4, f4 = torch.zeros(2, 64, 64), torch.full((2, 64, 64), 4.0)
        ep2 = torch.cat([z4, f4], 0).to(bf)
        wl = lambda x, *a, **k: x.weight_loader(x, *a, **k)
        for rank, want in ((0, (1.0, -2.0)), (1, (2.0, -4.0))):
            _, lg = _mk(True, 2, rank)
            w13, w2 = lg.w13_weight, lg.w2_weight
            wl(w13, g3, "w13", "w13")
            d = dq(lg)
            eq((mu(d[0, :32]), mu(d[0, 32:])), want)
            wl(w13, g3[0], "w13", shard_id="w13", expert_id=2)
            wl(w13, w1, "w1", shard_id="w1", expert_id=3)
            d = dq(lg)
            eq((mu(d[0, 32:]), mu(d[1, :32])), (want[1], 3.0))
            wl(w13, ep13, "w13", "w13")
            wl(w2, ep2, "w2", "w2")
            d13, d2 = dq(lg), dq(lg, "w2_weight")
            eq((mu(d13[1, :32]), mu(d13[1, 32:]), mu(d2[0])), (*want, 4.0))
        with self.assertRaises(ValueError):
            wl(w13, torch.zeros(65, 64, dtype=bf), "w1", shard_id="w1", expert_id=3)
        from sglang.srt.models import ergo as emod

        em = object.__new__(emod.ErgoForCausalLM)
        ff = object.__new__(emod.ErgoMoEFeedForward)
        M.__init__(em)
        M.__init__(ff)
        em._weights_loaded, em.model, ff.quantize_experts_on_load = False, M(), False
        ff.first_local_expert_id, ff.end_local_expert_id = 0, 32
        ff.experts, em.model.ff = M(), ff
        ff.experts.num_local_experts, ff.experts.quant_method = 32, None
        ff.experts.w13_weight = P(torch.full((32, 4, 4), -1.0, dtype=bf), False)
        ff.experts.w2_weight = P(torch.zeros(32, 4, 4, dtype=bf), False)
        s1, s2 = torch.ones(16, 4, 4, dtype=bf), torch.full((24, 4, 4), 2.0, dtype=bf)
        with pt(emod, "get_parallel", return_value=ns(tp_rank=0, moe_ep_rank=0)):
            with self.assertRaisesRegex(ValueError, "Duplicate Ergo experts"):
                em.load_weights([("ff.up_proj[0:16]", s1), ("ff.up_proj[8:32]", s2)])
            ok1 = (ff.experts.w13_weight[:16] == 1).all()
            ok2 = (ff.experts.w13_weight[16:] == -1).all()
            self.assertTrue(ok1 and ok2)


if __name__ == "__main__":
    unittest.main()
