"""``expand_llama_fused`` 的验收测试：融合 → 拆分 → ``load_llama_weights`` 往返。

判据：把 IR 参数经 ``llama_hf_tensors`` 转成 HF 形态、再手动拼成 ``qkv_proj`` /
``gate_up_proj``，拆分后必须逐位恢复成原 HF 张量；整条链路装回一个新 store 后
与原 store 逐位一致。另加形状不符、关闭融合、未知融合名的拒绝面。
"""

from __future__ import annotations

import unittest

import numpy as np

from aetherflow.models import (
    LlamaSpec,
    build_llama,
    expand_llama_fused,
    llama_hf_tensors,
    load_llama_weights,
)
from aetherflow.train import ParameterStore


def _spec() -> LlamaSpec:
    return LlamaSpec(
        vocab_size=32,
        d_model=16,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        d_ff=32,
        seq=4,
    )


def _store(spec: LlamaSpec, seed: int) -> ParameterStore:
    graph, _inputs = build_llama(spec)
    return ParameterStore.from_graph(graph, exclude=("tokens",), seed=seed)


class TestExpand(unittest.TestCase):
    def test_fused_round_trip_restores_store(self):
        spec = _spec()
        source = _store(spec, seed=0)
        hf = llama_hf_tensors(spec, source)
        fused = dict(hf)
        for layer in range(spec.num_layers):
            prefix = f"model.layers.{layer}"
            q = fused.pop(f"{prefix}.self_attn.q_proj.weight")
            k = fused.pop(f"{prefix}.self_attn.k_proj.weight")
            v = fused.pop(f"{prefix}.self_attn.v_proj.weight")
            fused[f"{prefix}.self_attn.qkv_proj.weight"] = np.concatenate(
                [q, k, v], axis=0
            )
            gate = fused.pop(f"{prefix}.mlp.gate_proj.weight")
            up = fused.pop(f"{prefix}.mlp.up_proj.weight")
            fused[f"{prefix}.mlp.gate_up_proj.weight"] = np.concatenate(
                [gate, up], axis=0
            )

        expanded = expand_llama_fused(fused, spec)
        self.assertEqual(set(expanded), set(hf))
        for name in hf:
            np.testing.assert_array_equal(expanded[name], hf[name])

        restored = _store(spec, seed=1)
        unused = load_llama_weights(spec, restored, expanded)
        self.assertEqual(unused, ())
        for name in source.names:
            np.testing.assert_array_equal(restored[name], source[name])

    def test_qkv_bias_is_split_too(self):
        spec = LlamaSpec(
            vocab_size=16,
            d_model=8,
            num_layers=1,
            num_heads=2,
            num_kv_heads=1,
            d_ff=16,
            seq=4,
            qkv_bias=True,
        )
        source = _store(spec, seed=2)
        hf = llama_hf_tensors(spec, source)
        prefix = "model.layers.0"
        q = hf.pop(f"{prefix}.self_attn.q_proj.bias")
        k = hf.pop(f"{prefix}.self_attn.k_proj.bias")
        v = hf.pop(f"{prefix}.self_attn.v_proj.bias")
        fused = dict(hf)
        fused[f"{prefix}.self_attn.qkv_proj.bias"] = np.concatenate([q, k, v])
        expanded = expand_llama_fused(fused, spec)
        np.testing.assert_array_equal(expanded[f"{prefix}.self_attn.q_proj.bias"], q)
        np.testing.assert_array_equal(expanded[f"{prefix}.self_attn.k_proj.bias"], k)
        np.testing.assert_array_equal(expanded[f"{prefix}.self_attn.v_proj.bias"], v)

    def test_bad_qkv_width_is_refused(self):
        spec = _spec()
        bad = np.zeros((3, spec.d_model), dtype=np.float32)
        with self.assertRaises(ValueError):
            expand_llama_fused(
                {"model.layers.0.self_attn.qkv_proj.weight": bad}, spec
            )

    def test_disabled_fusion_is_refused(self):
        spec = _spec()
        q_dim = spec.num_heads * spec.head_dim
        kv_dim = spec.kv_dim
        fused = np.zeros((q_dim + 2 * kv_dim, spec.d_model), dtype=np.float32)
        with self.assertRaises(KeyError):
            expand_llama_fused(
                {"model.layers.0.self_attn.qkv_proj.weight": fused},
                spec,
                fused=("gate_up",),
            )

    def test_unknown_fusion_name_is_refused(self):
        spec = _spec()
        with self.assertRaises(ValueError):
            expand_llama_fused({}, spec, fused=("qkv", "nope"))

    def test_unfused_tensors_pass_through(self):
        spec = _spec()
        value = np.zeros((spec.d_model, spec.d_ff), dtype=np.float32)
        out = expand_llama_fused(
            {"model.layers.0.mlp.down_proj.weight": value}, spec
        )
        self.assertIs(out["model.layers.0.mlp.down_proj.weight"], value)


if __name__ == "__main__":
    unittest.main()
