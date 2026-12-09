"""Local CPU unit tests for Ergo EXL3 (`ergoq-1`) quantization and 3-tier expert streaming."""
from __future__ import annotations

import os
import re
import tempfile

import torch
from safetensors.torch import save_file

from sglang.srt.layers.moe.exl3_tiered_experts import Exl3TieredExpertStore
from sglang.srt.layers.quantization import get_quantization_config
from sglang.srt.layers.quantization.exl3 import (
    CODEBOOK_MUL1,
    Exl3Config,
    exl3_matmul,
)
from sglang.srt.model_loader.weight_utils import safetensors_weights_iterator


def _make_exl3_tensors(k: int, n: int, bits: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    trellis = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * bits), dtype=torch.int16, generator=g)
    suh = torch.where(torch.rand(k, generator=g) > 0.5, 1.0, -1.0).to(torch.float16)
    svh = torch.where(torch.rand(n, generator=g) > 0.5, 1.0, -1.0).to(torch.float16)
    mul1 = torch.tensor(1, dtype=torch.int32)
    return trellis, suh, svh, mul1


def test_exl3_registry_and_matmul():
    cfg_cls = get_quantization_config("exl3")
    assert cfg_cls is Exl3Config
    cfg = Exl3Config.from_config({"quant_method": "exl3", "codebook": "mul1", "layout": "ergoq-1"})
    assert cfg.get_name() == "exl3"
    assert cfg.codebook_id == CODEBOOK_MUL1

    x = torch.randn(4, 256, dtype=torch.bfloat16)
    trellis, suh, svh, _ = _make_exl3_tensors(256, 128, bits=3, seed=42)
    y = exl3_matmul(x, trellis, suh, svh, codebook_id=CODEBOOK_MUL1, out_dtype=torch.bfloat16)
    assert y.shape == (4, 128)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
    print("[PASS] test_exl3_registry_and_matmul")


def test_tiered_expert_store_and_exclude_regex():
    with tempfile.TemporaryDirectory() as tmpdir:
        h, inter, num_experts, top_k = 256, 128, 12, 4
        # Create layer-001.safetensors and layer-002.safetensors in ergoq-1 layout
        expected_up = {}
        for lid, (ub, db) in ((1, (2, 3)), (2, (4, 3))):
            td = {}
            # Add a non-expert tensor to test exclude_regex keeps it
            td[f"layers.{lid}.attention_norm.weight"] = torch.ones(h, dtype=torch.float32)
            for e in range(num_experts):
                ut, us, uv, um = _make_exl3_tensors(h, inter, ub, seed=lid * 1000 + e)
                dt, ds, dv, dm = _make_exl3_tensors(inter, h, db, seed=lid * 2000 + e)
                td[f"layers.{lid}.feed_forward.up_proj.{e}.trellis"] = ut
                td[f"layers.{lid}.feed_forward.up_proj.{e}.suh"] = us
                td[f"layers.{lid}.feed_forward.up_proj.{e}.svh"] = uv
                td[f"layers.{lid}.feed_forward.up_proj.{e}.mul1"] = um
                td[f"layers.{lid}.feed_forward.down_proj.{e}.trellis"] = dt
                td[f"layers.{lid}.feed_forward.down_proj.{e}.suh"] = ds
                td[f"layers.{lid}.feed_forward.down_proj.{e}.svh"] = dv
                td[f"layers.{lid}.feed_forward.down_proj.{e}.mul1"] = dm
                expected_up[(lid, e)] = (ut.clone(), us.clone(), uv.clone())
            save_file(td, os.path.join(tmpdir, f"layer-{lid:03d}.safetensors"))

        # 1) Test exclude_regex skips all routed experts
        excl = re.compile(r"^layers\.\d+\.feed_forward\.(up_proj|down_proj)\.\d+\.")
        files = [os.path.join(tmpdir, f"layer-{lid:03d}.safetensors") for lid in (1, 2)]
        yielded = [name for name, _ in safetensors_weights_iterator(files, exclude_regex=excl)]
        assert yielded == ["layers.1.attention_norm.weight", "layers.2.attention_norm.weight"], yielded

        # 2) Test Exl3TieredExpertStore indexing, RAM LRU hits, eviction, and wave splitting
        store = Exl3TieredExpertStore(
            model_dir=tmpdir,
            num_hidden_layers=3,
            num_dense_blocks=1,
            num_experts=num_experts,
            top_k=top_k,
            device=torch.device("cpu"),
            codebook="mul1",
            gpu_cache_gb=0.0,
            ram_cache_gb=0.001,  # tiny RAM cache -> ~6 slots/layer -> exercises hits & evictions!
            io_threads=4,
        )
        # First pass: all NVMe misses
        prep1 = store.prepare_layer_experts(1, [0, 1, 2, 3], update_cache=True)
        got1 = {eid: v.up_trellis.clone() for eid, v in prep1.iter_ready_experts()}
        for e in [0, 1, 2, 3]:
            assert torch.equal(got1[e], expected_up[(1, e)][0]), f"mismatch on expert {e}"
        assert store.stat_nvme_reads == 4
        assert store.stat_ram_hits == 0

        # Second pass: same experts -> all RAM hits!
        prep2 = store.prepare_layer_experts(1, [0, 1, 2, 3], update_cache=True)
        got2 = {eid: v.up_trellis.clone() for eid, v in prep2.iter_ready_experts()}
        for e in [0, 1, 2, 3]:
            assert torch.equal(got2[e], expected_up[(1, e)][0])
        assert store.stat_ram_hits == 4

        # Third pass: wave splitting for all 12 experts (prefill > staging=8)
        waves = store.split_waves(2, list(range(num_experts)))
        assert len(waves) == 2 and len(waves[0]) == 8 and len(waves[1]) == 4
        seen = set()
        for w in waves:
            prep = store.prepare_layer_experts(2, w, update_cache=False)
            for eid, views in prep.iter_ready_experts():
                assert torch.equal(views.up_trellis, expected_up[(2, eid)][0])
                assert torch.equal(views.up_suh, expected_up[(2, eid)][1])
                assert torch.equal(views.up_svh, expected_up[(2, eid)][2])
                seen.add(eid)
        assert seen == set(range(num_experts))
        store.close()
    print("[PASS] test_tiered_expert_store_and_exclude_regex")


if __name__ == "__main__":
    test_exl3_registry_and_matmul()
    test_tiered_expert_store_and_exclude_regex()
    print("ALL TESTS PASSED!")
