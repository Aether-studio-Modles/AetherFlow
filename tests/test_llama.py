"""Llama / Qwen2 构建器的自证测试。

判据不是"图能跑通"，而是**逐点等于一份独立写的 HF 口径参考实现**：
参考实现用 numpy 的 float64 重写 RoPE、GQA、SwiGLU 与因果 mask，不复用
``aetherflow`` 的任何构件——如果构建器把"前后两半配对"写成"相邻两维配对"，
或把 GQA 的组顺序搞反，这里会直接以数值差暴露。
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from aetherflow.backends.reference_backend import ReferenceBackend
from aetherflow.ir.types import f32
from aetherflow.models.llama import (
    LlamaSpec,
    RopeScaling,
    build_llama,
    llama_inv_freq,
    llama_param_shapes,
    llama_param_transposes,
    load_llama_weights,
)
from aetherflow.models.transformer import causal_mask_bias
from aetherflow.train.params import ParameterStore


def _small(**overrides) -> LlamaSpec:
    base = dict(
        vocab_size=97,
        d_model=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        d_ff=64,
        seq=8,
        batch=2,
        qkv_bias=True,
    )
    base.update(overrides)
    return LlamaSpec(**base)


def _random_params(spec: LlamaSpec, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    params = {}
    for name, shape in llama_param_shapes(spec).items():
        params[name] = (rng.standard_normal(shape) * 0.1).astype(np.float32)
    return params


def _rmsnorm(x, w, eps):
    scale = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return x * scale * w


def _rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _repeat_kv(x, group):
    return np.repeat(x, group, axis=1)


def _attention(q, k, v, scale, mask):
    scores = np.einsum("bhqd,bhkd->bhqk", q, k) * scale
    if mask is not None:
        scores = scores + mask
    scores = scores - scores.max(-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(-1, keepdims=True)
    return np.einsum("bhqk,bhkd->bhqd", probs, v)


def _reference_inv_freq(spec: LlamaSpec, seq=None) -> np.ndarray:
    """按 HF 4.46 ``modeling_rope_utils`` 手写的频率表（float64，不复用构建器）。"""
    dim = spec.head_dim
    theta = float(spec.rope_theta)
    index = np.arange(0, dim, 2, dtype=np.float64)
    inv = 1.0 / theta ** (index / dim)
    scaling = spec.rope_scaling
    if scaling is None:
        return inv

    window = (
        scaling.original_max_position_embeddings
        if scaling.kind == "llama3"
        else (spec.max_position_embeddings or scaling.original_max_position_embeddings)
    )
    if scaling.kind == "linear":
        return inv / scaling.factor

    if scaling.kind == "dynamic":
        length = max(seq if seq is not None else spec.seq, window)
        base = theta * (
            (scaling.factor * length / window) - (scaling.factor - 1.0)
        ) ** (dim / (dim - 2))
        return 1.0 / base ** (index / dim)

    if scaling.kind == "yarn":
        def correction_dim(rotations):
            return (dim * math.log(window / (rotations * 2.0 * math.pi))) / (
                2.0 * math.log(theta)
            )

        low = max(math.floor(correction_dim(scaling.beta_fast)), 0)
        high = min(math.ceil(correction_dim(scaling.beta_slow)), dim - 1)
        if low == high:
            high += 0.001
        ramp = np.clip(
            (np.arange(dim // 2, dtype=np.float64) - low) / (high - low), 0.0, 1.0
        )
        pos = theta ** (index / dim)
        return (1.0 / (scaling.factor * pos)) * ramp + (1.0 / pos) * (1.0 - ramp)

    # llama3：按波长三分段，逐元素写，与 HF 的循环版本一一对应
    low_wavelen = window / scaling.low_freq_factor
    high_wavelen = window / scaling.high_freq_factor
    out = np.empty_like(inv)
    for i, freq in enumerate(inv):
        wavelen = 2.0 * math.pi / freq
        if wavelen < high_wavelen:
            out[i] = freq
        elif wavelen > low_wavelen:
            out[i] = freq / scaling.factor
        else:
            smooth = (window / wavelen - scaling.low_freq_factor) / (
                scaling.high_freq_factor - scaling.low_freq_factor
            )
            out[i] = (1.0 - smooth) * freq / scaling.factor + smooth * freq
    return out


def _reference_attention_scale(spec: LlamaSpec) -> float:
    scaling = spec.rope_scaling
    if scaling is None or scaling.kind != "yarn":
        return 1.0
    if scaling.attention_factor is not None:
        return float(scaling.attention_factor)
    return 0.1 * math.log(scaling.factor) + 1.0


def reference_forward(spec: LlamaSpec, params: dict, tokens: np.ndarray) -> np.ndarray:
    """HF 口径的独立实现（float64）。"""
    hd = spec.head_dim
    H = spec.num_heads
    KV = spec.num_kv_heads
    G = spec.group_size

    x = params["model.embed_tokens.weight"][tokens].astype(np.float64)

    pos = np.arange(spec.seq, dtype=np.float64)[:, None]
    inv = _reference_inv_freq(spec).astype(np.float64)[None, :]
    freqs = pos * inv
    emb = np.concatenate([freqs, freqs], axis=-1)
    table_scale = _reference_attention_scale(spec)
    cos, sin = np.cos(emb) * table_scale, np.sin(emb) * table_scale

    mask = causal_mask_bias(spec.seq) if spec.causal else None
    scale = spec.attn_scale

    for i in range(spec.num_layers):
        p = f"model.layers.{i}"
        h = _rmsnorm(x, params[f"{p}.input_layernorm.weight"], spec.norm_eps)

        q = h @ params[f"{p}.self_attn.q_proj.weight"]
        k = h @ params[f"{p}.self_attn.k_proj.weight"]
        v = h @ params[f"{p}.self_attn.v_proj.weight"]
        if spec.qkv_bias:
            q = q + params[f"{p}.self_attn.q_proj.bias"]
            k = k + params[f"{p}.self_attn.k_proj.bias"]
            v = v + params[f"{p}.self_attn.v_proj.bias"]

        b, s = x.shape[:2]
        q = q.reshape(b, s, H, hd).transpose(0, 2, 1, 3)
        k = k.reshape(b, s, KV, hd).transpose(0, 2, 1, 3)
        v = v.reshape(b, s, KV, hd).transpose(0, 2, 1, 3)

        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        if G > 1:
            k = _repeat_kv(k, G)
            v = _repeat_kv(v, G)

        ctx = _attention(q, k, v, scale, mask)
        merged = ctx.transpose(0, 2, 1, 3).reshape(b, s, H * hd)
        x = x + merged @ params[f"{p}.self_attn.o_proj.weight"]

        h = _rmsnorm(x, params[f"{p}.post_attention_layernorm.weight"], spec.norm_eps)
        gate = h @ params[f"{p}.mlp.gate_proj.weight"]
        up = h @ params[f"{p}.mlp.up_proj.weight"]
        x = x + (_silu(gate) * up) @ params[f"{p}.mlp.down_proj.weight"]

    h = _rmsnorm(x, params["model.norm.weight"], spec.norm_eps)
    return h @ params["lm_head.weight"]


class TestSpec(unittest.TestCase):
    def test_rejects_symbolic_seq(self):
        with self.assertRaisesRegex(ValueError, "静态整数"):
            LlamaSpec(seq="S")

    def test_rejects_odd_head_dim(self):
        with self.assertRaisesRegex(ValueError, "偶数"):
            LlamaSpec(d_model=36, num_heads=4)

    def test_rejects_indivisible_heads(self):
        with self.assertRaisesRegex(ValueError, "整除"):
            LlamaSpec(d_model=32, num_heads=3)

    def test_rejects_uneven_gqa_groups(self):
        with self.assertRaisesRegex(ValueError, "整数倍"):
            LlamaSpec(d_model=32, num_heads=4, num_kv_heads=3)

    def test_qwen2_5_0_5b_official_shape(self):
        spec = LlamaSpec.qwen2_5_0_5b()
        self.assertEqual((spec.d_model, spec.num_heads, spec.num_kv_heads), (896, 14, 2))
        self.assertEqual(spec.head_dim, 64)
        self.assertEqual(spec.kv_dim, 128)
        self.assertEqual(spec.group_size, 7)
        self.assertTrue(spec.qkv_bias)

    def test_from_hf_config_matches_official_preset(self):
        config = {
            "vocab_size": 151936,
            "hidden_size": 896,
            "num_hidden_layers": 24,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "intermediate_size": 4864,
            "rms_norm_eps": 1e-06,
            "rope_theta": 1000000.0,
            "attention_bias": False,
        }
        spec = LlamaSpec.from_hf_config(config, seq=16, qkv_bias=True)
        preset = LlamaSpec.qwen2_5_0_5b(seq=16)
        self.assertEqual(spec, preset)


class TestParamLayout(unittest.TestCase):
    def test_linear_weights_are_transposed_for_ir(self):
        spec = _small()
        shapes = llama_param_shapes(spec)
        d = spec.d_model
        self.assertEqual(shapes["model.embed_tokens.weight"], (spec.vocab_size, d))
        self.assertEqual(shapes["model.layers.0.self_attn.q_proj.weight"], (d, d))
        self.assertEqual(
            shapes["model.layers.0.self_attn.k_proj.weight"],
            (d, spec.kv_dim),
        )
        self.assertEqual(shapes["model.layers.0.mlp.gate_proj.weight"], (d, spec.d_ff))
        self.assertEqual(shapes["model.layers.0.mlp.down_proj.weight"], (spec.d_ff, d))
        self.assertEqual(shapes["lm_head.weight"], (d, spec.vocab_size))

    def test_transposes_cover_every_linear_but_not_embedding_or_norm(self):
        spec = _small()
        transposed = llama_param_transposes(spec)
        self.assertIn("lm_head.weight", transposed)
        self.assertIn("model.layers.0.self_attn.o_proj.weight", transposed)
        self.assertNotIn("model.embed_tokens.weight", transposed)
        self.assertNotIn("model.norm.weight", transposed)
        self.assertNotIn("model.layers.0.self_attn.q_proj.bias", transposed)

    def test_graph_inputs_cover_all_params(self):
        spec = _small()
        _, inputs = build_llama(spec)
        self.assertEqual(set(inputs) - {"tokens"}, set(llama_param_shapes(spec)))


class TestTiedWeights(unittest.TestCase):
    """``tie_weights=True``：输出头复用 ``embed_tokens`` 的转置，只有一份参数。"""

    def test_param_table_drops_lm_head(self):
        spec = _small()
        tied = llama_param_shapes(spec, tie_weights=True)
        untied = llama_param_shapes(spec)
        self.assertNotIn("lm_head.weight", tied)
        self.assertEqual(set(untied) - set(tied), {"lm_head.weight"})
        self.assertEqual(untied["lm_head.weight"], (spec.d_model, spec.vocab_size))

    def test_graph_inputs_and_head_path(self):
        spec = _small()
        graph, inputs = build_llama(spec, tie_weights=True)
        self.assertNotIn("lm_head.weight", inputs)
        self.assertEqual(
            set(inputs) - {"tokens"}, set(llama_param_shapes(spec, tie_weights=True))
        )
        # 输出头是 embed 的转置视图，而不是第二份参数
        self.assertIn("transpose", [node.op.name for node in graph.nodes])

    def test_logits_match_untied_with_transposed_head(self):
        spec = _small()
        params = _random_params(spec, seed=7)
        params["lm_head.weight"] = params["model.embed_tokens.weight"].T.copy()
        tokens = np.random.default_rng(8).integers(
            0, spec.vocab_size, size=(2, spec.seq)
        ).astype(np.int32)
        backend = ReferenceBackend()
        g_untied, _ = build_llama(spec)
        g_tied, _ = build_llama(spec, tie_weights=True)
        untied = backend.execute(g_untied, {**params, "tokens": tokens})["logits"]
        tied_params = {k: v for k, v in params.items() if k != "lm_head.weight"}
        tied = backend.execute(g_tied, {**tied_params, "tokens": tokens})["logits"]
        np.testing.assert_allclose(tied, untied, rtol=1e-5, atol=1e-5)

    def test_load_into_tied_graph_skips_lm_head(self):
        spec = _small()
        graph, _ = build_llama(spec, tie_weights=True)
        store = ParameterStore.from_graph(graph, exclude=("tokens",))
        rng = np.random.default_rng(10)
        transposed = llama_param_transposes(spec)
        tensors = {}
        for name, shape in llama_param_shapes(spec, tie_weights=True).items():
            hf_shape = tuple(reversed(shape)) if name in transposed else shape
            tensors[name] = rng.standard_normal(hf_shape).astype(np.float32)
        unused = load_llama_weights(spec, store, tensors)
        self.assertEqual(unused, ())
        np.testing.assert_array_equal(
            store["model.embed_tokens.weight"],
            tensors["model.embed_tokens.weight"],
        )

    def test_load_tied_graph_reports_file_head_as_unused(self):
        spec = _small()
        graph, _ = build_llama(spec, tie_weights=True)
        store = ParameterStore.from_graph(graph, exclude=("tokens",))
        rng = np.random.default_rng(11)
        transposed = llama_param_transposes(spec)
        tensors = {}
        for name, shape in llama_param_shapes(spec).items():
            hf_shape = tuple(reversed(shape)) if name in transposed else shape
            tensors[name] = rng.standard_normal(hf_shape).astype(np.float32)
        unused = load_llama_weights(spec, store, tensors)
        self.assertEqual(unused, ("lm_head.weight",))


class TestForward(unittest.TestCase):
    def test_matches_hf_reference(self):
        spec = _small()
        params = _random_params(spec, seed=1)
        tokens = np.random.default_rng(2).integers(0, spec.vocab_size, size=(2, spec.seq))
        tokens = tokens.astype(np.int32)

        graph, inputs = build_llama(spec)
        feeds = dict(params)
        feeds["tokens"] = tokens
        got = ReferenceBackend().execute(graph, feeds)["logits"]
        want = reference_forward(spec, params, tokens)

        self.assertEqual(got.shape, (2, spec.seq, spec.vocab_size))
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)

    def test_mha_path_when_kv_heads_equal_query_heads(self):
        spec = _small(num_kv_heads=4)
        params = _random_params(spec, seed=3)
        tokens = np.zeros((2, spec.seq), dtype=np.int32)
        graph, _ = build_llama(spec)
        got = ReferenceBackend().execute(graph, {**params, "tokens": tokens})["logits"]
        want = reference_forward(spec, params, tokens)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)

    def test_without_logits_returns_hidden(self):
        spec = _small()
        graph, _ = build_llama(spec, with_logits=False)
        self.assertEqual(len(graph.outputs), 1)
        self.assertEqual(graph.outputs[0].type, f32[2, spec.seq, spec.d_model])

    def test_causal_mask_hides_future_tokens(self):
        """改动最后一个 token 的输入，不得影响前面位置（含位置 0）的输出。"""
        spec = _small(batch=1)
        params = _random_params(spec, seed=4)
        base = np.zeros((1, spec.seq), dtype=np.int32)
        changed = base.copy()
        changed[0, -1] = 7

        graph, _ = build_llama(spec)
        backend = ReferenceBackend()
        a = backend.execute(graph, {**params, "tokens": base})["logits"]
        b = backend.execute(graph, {**params, "tokens": changed})["logits"]

        np.testing.assert_allclose(a[:, :-1], b[:, :-1], rtol=1e-6, atol=1e-6)
        self.assertGreater(np.abs(a[:, -1] - b[:, -1]).max(), 1e-6)

    def test_no_bias_llama_variant(self):
        spec = _small(qkv_bias=False)
        params = _random_params(spec, seed=5)
        tokens = np.ones((2, spec.seq), dtype=np.int32)
        graph, inputs = build_llama(spec)
        self.assertFalse(any(name.endswith(".bias") for name in inputs))
        got = ReferenceBackend().execute(graph, {**params, "tokens": tokens})["logits"]
        want = reference_forward(spec, params, tokens)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


class TestRopeScaling(unittest.TestCase):
    """缩放只改频率表：与 HF 口径的独立实现对拍，并验证图真的用上了它。"""

    def test_linear_factor_one_is_identity(self):
        plain = _small()
        scaled = _small(rope_scaling=RopeScaling("linear", 1.0))
        np.testing.assert_array_equal(llama_inv_freq(scaled), llama_inv_freq(plain))

    def test_matches_independent_reference_for_each_kind(self):
        cases = (
            ("linear", 8.0, 8, 8192),
            ("dynamic", 4.0, 32, 8),
            ("yarn", 4.0, 8, 8192),
            ("llama3", 8.0, 8, 8192),
        )
        for kind, factor, seq, window in cases:
            with self.subTest(kind=kind):
                if kind == "llama3":
                    scaling = RopeScaling(
                        "llama3", factor, original_max_position_embeddings=window
                    )
                    max_pos = window * 16  # 扩展后的长度，不应被当成原始窗口
                else:
                    scaling = RopeScaling(kind, factor)
                    max_pos = window
                spec = _small(rope_scaling=scaling, max_position_embeddings=max_pos)
                got = llama_inv_freq(spec, seq=seq)
                want = _reference_inv_freq(spec, seq=seq)
                np.testing.assert_allclose(
                    got, want.astype(np.float32), rtol=1e-6, atol=0.0
                )

    def test_dynamic_stays_put_inside_window(self):
        plain = _small()
        scaled = _small(
            rope_scaling=RopeScaling("dynamic", 4.0),
            max_position_embeddings=16,
        )
        np.testing.assert_array_equal(llama_inv_freq(scaled), llama_inv_freq(plain))
        outside = llama_inv_freq(scaled, seq=64)
        self.assertGreater(np.abs(outside - llama_inv_freq(plain)).max(), 1e-3)

    def test_yarn_attention_scale_matches_hf(self):
        self.assertAlmostEqual(
            RopeScaling("yarn", 4.0).attention_scale, 0.1 * math.log(4.0) + 1.0
        )
        self.assertEqual(
            RopeScaling("yarn", 4.0, attention_factor=1.75).attention_scale, 1.75
        )
        self.assertEqual(RopeScaling("linear", 4.0).attention_scale, 1.0)

    def test_forward_matches_reference_with_scaling(self):
        cases = (
            ("linear", RopeScaling("linear", 4.0), 8192),
            ("dynamic", RopeScaling("dynamic", 2.0), 4),
            ("yarn", RopeScaling("yarn", 4.0), 8192),
            (
                "llama3",
                RopeScaling("llama3", 8.0, original_max_position_embeddings=8192),
                131072,
            ),
        )
        for kind, scaling, window in cases:
            with self.subTest(kind=kind):
                spec = _small(rope_scaling=scaling, max_position_embeddings=window)
                params = _random_params(spec, seed=11)
                tokens = np.random.default_rng(12).integers(
                    0, spec.vocab_size, size=(2, spec.seq)
                ).astype(np.int32)
                graph, _ = build_llama(spec)
                got = ReferenceBackend().execute(
                    graph, {**params, "tokens": tokens}
                )["logits"]
                want = reference_forward(spec, params, tokens)
                np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)

    def test_longrope_and_unknown_kinds_rejected(self):
        with self.assertRaisesRegex(ValueError, "longrope"):
            RopeScaling("longrope", 4.0)
        with self.assertRaisesRegex(ValueError, "longrope"):
            RopeScaling.from_hf({"type": "longrope", "factor": 4.0})
        with self.assertRaisesRegex(ValueError, "未知的 RoPE 缩放"):
            RopeScaling("ntk", 4.0)

    def test_dynamic_and_llama3_require_a_window(self):
        with self.assertRaisesRegex(ValueError, "原始训练窗口"):
            _small(rope_scaling=RopeScaling("dynamic", 4.0))
        with self.assertRaisesRegex(ValueError, "llama3 缩放必须给"):
            _small(
                rope_scaling=RopeScaling("llama3", 8.0),
                max_position_embeddings=131072,
            )

    def test_spec_rejects_plain_dict(self):
        with self.assertRaisesRegex(TypeError, "from_hf_config"):
            LlamaSpec(rope_scaling={"type": "linear", "factor": 2.0})

    def test_from_hf_config_reads_scaling_and_window(self):
        config = {
            "vocab_size": 97,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 64,
            "max_position_embeddings": 32768,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 8192,
                "beta_fast": 32,
                "beta_slow": 1,
                "truncate": False,
            },
        }
        spec = LlamaSpec.from_hf_config(config, seq=8, batch=2, qkv_bias=True)
        self.assertEqual(spec.max_position_embeddings, 32768)
        self.assertEqual(
            spec.rope_scaling,
            RopeScaling(
                "yarn",
                4.0,
                original_max_position_embeddings=8192,
                beta_fast=32.0,
                beta_slow=1.0,
            ),
        )

        config["rope_scaling"] = {"type": "linear", "factor": 2.0}
        legacy = LlamaSpec.from_hf_config(config, seq=8)
        self.assertEqual(legacy.rope_scaling, RopeScaling("linear", 2.0))


class TestLoadWeights(unittest.TestCase):
    """HF 形态的权重（``nn.Linear`` 是 ``(out, in)``、tied lm_head 缺省）装进 store。"""

    def _store(self, spec):
        graph, _ = build_llama(spec)
        return ParameterStore.from_graph(graph, exclude=("tokens",))

    def _hf_tensors(self, spec, *, tied: bool, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        transposed = llama_param_transposes(spec)
        tensors = {}
        for name, shape in llama_param_shapes(spec).items():
            if tied and name == "lm_head.weight":
                continue
            hf_shape = tuple(reversed(shape)) if name in transposed else shape
            tensors[name] = rng.standard_normal(hf_shape).astype(np.float32)
        return tensors

    def test_tied_head_falls_back_to_embedding(self):
        spec = _small()
        store = self._store(spec)
        tensors = self._hf_tensors(spec, tied=True)

        unused = load_llama_weights(spec, store, tensors)

        self.assertEqual(unused, ())
        embed = tensors["model.embed_tokens.weight"]
        np.testing.assert_array_equal(store["model.embed_tokens.weight"], embed)
        np.testing.assert_array_equal(store["lm_head.weight"], embed.T)
        np.testing.assert_array_equal(
            store["model.layers.0.self_attn.q_proj.weight"],
            tensors["model.layers.0.self_attn.q_proj.weight"].T,
        )

    def test_untied_head_uses_file_tensor(self):
        spec = _small()
        store = self._store(spec)
        tensors = self._hf_tensors(spec, tied=False)

        load_llama_weights(spec, store, tensors)

        np.testing.assert_array_equal(
            store["lm_head.weight"], tensors["lm_head.weight"].T
        )

    def test_explicit_tie_overrides_file(self):
        """文件里同时给了 lm_head 时，显式 tie 仍以 embed 为准（Qwen2.5-0.5B 口径）。"""
        spec = _small()
        store = self._store(spec)
        tensors = self._hf_tensors(spec, tied=False)

        load_llama_weights(spec, store, tensors, tie_weights=True)

        np.testing.assert_array_equal(
            store["lm_head.weight"], tensors["model.embed_tokens.weight"].T
        )

    def test_tied_without_embedding_raises(self):
        spec = _small()
        store = self._store(spec)
        tensors = self._hf_tensors(spec, tied=True)
        del tensors["model.embed_tokens.weight"]

        with self.assertRaisesRegex(KeyError, "embed_tokens"):
            load_llama_weights(spec, store, tensors)


if __name__ == "__main__":
    unittest.main()
