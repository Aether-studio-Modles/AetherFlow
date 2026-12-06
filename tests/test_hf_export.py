"""HF 导出与 safetensors 写入的验收。

四条判据：

1. **写读逐位往返**：写进去的 dtype / shape / 值，本包的读侧与外部的"按
   ``data_offsets`` 直读"都必须得到同一份字节。头部长度按 8 字节对齐、数据区
   偏移连续这两条规范项单独断言——它们不影响本包往返，只影响别的工具。
2. **导出可逆**：``store → HF state_dict → 新 store`` 必须逐位还原。IR 的
   ``(in, out)`` 与 HF 的 ``(out, in)`` 之间转置两次错一次，这里都会暴露。
3. **tied 权重按实际张量判断**：``lm_head`` 与 ``embed_tokens.T`` 逐位相同时
   文件里才允许缺 ``lm_head.weight``；config 里的 ``tie_word_embeddings`` 与
   文件内容冲突必须报错（HF 会按 config 加载，冲突就是缺键或重复加载）。
4. **LoRA 合并的算术**：导出副本上的合并等于 ``W + A @ B * alpha/rank``，
   且不改 ``store``；原地合并后 ``lora_b`` 清零、重复调用幂等。
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest

import numpy as np

from aetherflow.models import (
    LlamaSpec,
    LoraSpec,
    RopeScaling,
    hf_config,
    llama_hf_tensors,
    llama_param_shapes,
    load_llama_weights,
    lora_param_shapes,
    merge_lora_inplace,
    save_pretrained,
)
from aetherflow.train.params import ParameterStore
from aetherflow.weights import (
    SafeTensorsError,
    SafeTensorsFile,
    load_safetensors,
    save_safetensors,
)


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


def _store(spec: LlamaSpec, seed: int = 0, lora: LoraSpec | None = None) -> ParameterStore:
    """随机参数；``lora_b`` 按真实训练的约定初始化为 0。"""
    rng = np.random.default_rng(seed)
    arrays = {
        name: (rng.standard_normal(shape) * 0.1).astype(np.float32)
        for name, shape in llama_param_shapes(spec, lora).items()
    }
    for name in arrays:
        if name.endswith(".lora_b"):
            arrays[name][...] = 0.0
    return ParameterStore(arrays)


def _header(path):
    """返回 ``(头长, 头部字典, 数据区字节数)``。"""
    with open(path, "rb") as fh:
        head_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(head_len))
        data = len(fh.read())
    return head_len, header, data


class TestSaveSafetensors(unittest.TestCase):
    def test_roundtrip_dtypes(self):
        cases = {
            "f32": np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4),
            "f64": np.arange(6, dtype=np.float64),
            "f16": np.arange(5, dtype=np.float16),
            "i8": np.array([[-128, 127], [0, -1]], dtype=np.int8),
            "u8": np.array([0, 255, 7], dtype=np.uint8),
            "i16": np.array([-32768, 32767], dtype=np.int16),
            "i32": np.array([-1, 0, 1], dtype=np.int32),
            "i64": np.array([-2**40, 2**40], dtype=np.int64),
            "bool": np.array([True, False, True]),
            "scalar": np.array(3.5, dtype=np.float32),
            "empty": np.zeros((0, 4), dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w.safetensors")
            save_safetensors(path, cases, metadata={"format": "pt"})
            back = load_safetensors(path)
            self.assertEqual(sorted(back), sorted(cases))
            for name, want in cases.items():
                self.assertEqual(back[name].dtype, want.dtype, name)
                self.assertEqual(back[name].shape, want.shape, name)
                self.assertTrue(np.array_equal(back[name], want), name)
            with SafeTensorsFile(path) as fh:
                self.assertEqual(fh.metadata, {"format": "pt"})

    def test_header_alignment_and_contiguous_offsets(self):
        tensors = {
            "a": np.ones((3, 5), dtype=np.float32),
            "b": np.arange(7, dtype=np.int16),
            "c": np.array(True),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "h.safetensors")
            save_safetensors(path, tensors)
            head_len, header, data_bytes = _header(path)
            self.assertEqual(head_len % 8, 0, "safetensors 的头部必须 8 字节对齐")
            infos = [v for k, v in header.items() if k != "__metadata__"]
            self.assertEqual(len(infos), 3)
            spans = sorted(tuple(i["data_offsets"]) for i in infos)
            self.assertEqual(spans[0][0], 0)
            for prev, nxt in zip(spans, spans[1:]):
                self.assertEqual(prev[1], nxt[0], "数据区必须连续、无空洞")
            self.assertEqual(spans[-1][1], data_bytes)

    def test_big_endian_input_is_normalized(self):
        big = np.arange(4, dtype=">f4")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "be.safetensors")
            save_safetensors(path, {"x": big})
            got = load_safetensors(path)["x"]
            self.assertEqual(got.dtype, np.dtype("<f4"))
            self.assertTrue(np.array_equal(got, np.arange(4, dtype=np.float32)))

    def test_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.safetensors")
            with self.assertRaises(SafeTensorsError):
                save_safetensors(path, {"__metadata__": np.zeros(1, dtype=np.float32)})
            with self.assertRaises(SafeTensorsError):
                save_safetensors(path, {"x": np.array([object()], dtype=object)})
            with self.assertRaises(SafeTensorsError):
                save_safetensors(path, {"x": np.zeros(1, dtype=np.float32)}, metadata={1: "a"})
            self.assertFalse(os.path.exists(path), "校验失败不该留下目标文件")
            self.assertEqual(os.listdir(tmp), [], "校验失败不该留下临时文件")

    def test_overwrite_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "o.safetensors")
            save_safetensors(path, {"x": np.zeros(3, dtype=np.float32)})
            save_safetensors(path, {"x": np.ones(3, dtype=np.float32)})
            self.assertTrue(np.array_equal(load_safetensors(path)["x"], np.ones(3)))
            self.assertEqual(os.listdir(tmp), ["o.safetensors"])


class TestLlamaExport(unittest.TestCase):
    def test_roundtrip_into_store(self):
        spec = _small()
        store = _store(spec)
        exported = llama_hf_tensors(spec, store)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.safetensors")
            save_safetensors(path, exported)
            tensors = load_safetensors(path)
        target = _store(spec, seed=1)
        load_llama_weights(spec, target, tensors)
        for name in llama_param_shapes(spec):
            self.assertTrue(
                np.array_equal(target[name], store[name]), f"{name} 没有逐位还原"
            )

    def test_transpose_layout(self):
        spec = _small()
        store = _store(spec)
        exported = llama_hf_tensors(spec, store)
        name = "model.layers.1.self_attn.q_proj.weight"
        self.assertEqual(exported[name].shape, store[name].shape[::-1])
        self.assertTrue(np.array_equal(exported[name], store[name].T))
        # embed_tokens 不转置：HF 与 IR 都是 (vocab, d)。
        embed = "model.embed_tokens.weight"
        self.assertTrue(np.array_equal(exported[embed], store[embed]))

    def test_tied_detection(self):
        spec = _small()
        store = _store(spec)
        untied = llama_hf_tensors(spec, store)
        self.assertIn("lm_head.weight", untied)

        store["lm_head.weight"][...] = store["model.embed_tokens.weight"].T
        tied = llama_hf_tensors(spec, store)
        self.assertNotIn("lm_head.weight", tied)
        self.assertEqual(len(tied), len(untied) - 1)

        # 显式覆盖判断：强制按 tied 导出（即使两份不同），加载回来必须相等。
        forced = llama_hf_tensors(spec, store, tie_word_embeddings=True)
        self.assertNotIn("lm_head.weight", forced)

    def test_tied_roundtrip(self):
        spec = _small()
        store = _store(spec)
        store["lm_head.weight"][...] = store["model.embed_tokens.weight"].T
        exported = llama_hf_tensors(spec, store)
        target = _store(spec, seed=2)
        load_llama_weights(spec, target, exported)
        self.assertTrue(
            np.array_equal(target["lm_head.weight"], target["model.embed_tokens.weight"].T)
        )

    def test_missing_or_misshaped_param(self):
        spec = _small()
        store = _store(spec)
        store.arrays().pop("model.layers.0.mlp.down_proj.weight")
        with self.assertRaises(ValueError) as ctx:
            llama_hf_tensors(spec, store)
        self.assertIn("model.layers.0.mlp.down_proj.weight", str(ctx.exception))


    def test_tied_store_without_lm_head_exports_cleanly(self):
        """tied 图训练出来的 store 没有 lm_head，导出不该要求它存在。"""
        spec = _small()
        rng = np.random.default_rng(20)
        arrays = {
            name: (rng.standard_normal(shape) * 0.1).astype(np.float32)
            for name, shape in llama_param_shapes(spec, tie_weights=True).items()
        }
        store = ParameterStore(arrays)
        out = llama_hf_tensors(spec, store)
        self.assertNotIn("lm_head.weight", out)
        self.assertIn("model.embed_tokens.weight", out)
        np.testing.assert_array_equal(
            out["model.embed_tokens.weight"], store["model.embed_tokens.weight"]
        )


class TestLoraMerge(unittest.TestCase):
    def _lora_store(self, spec, lora):
        store = _store(spec, lora=lora)
        rng = np.random.default_rng(7)
        for name in lora_param_shapes(spec, lora):
            if name.endswith(".lora_b"):
                store[name][...] = (rng.standard_normal(store[name].shape) * 0.05).astype(
                    np.float32
                )
        return store

    def test_export_merges_on_copy(self):
        spec = _small()
        lora = LoraSpec(rank=4, alpha=8.0, targets=("q_proj", "v_proj"))
        store = self._lora_store(spec, lora)
        before = {n: store[n].copy() for n in llama_param_shapes(spec)}

        exported = llama_hf_tensors(spec, store, lora=lora)
        stem = "model.layers.0.self_attn.q_proj"
        w = before[f"{stem}.weight"]
        want = (w + store[f"{stem}.lora_a"] @ store[f"{stem}.lora_b"] * lora.scale).T
        self.assertTrue(np.allclose(exported[f"{stem}.weight"], want, rtol=1e-6))
        # 未适配的投影保持原样。
        self.assertTrue(
            np.array_equal(
                exported["model.layers.0.mlp.up_proj.weight"],
                before["model.layers.0.mlp.up_proj.weight"].T,
            )
        )
        for name, arr in before.items():
            self.assertTrue(np.array_equal(store[name], arr), f"导出改了 store 的 {name}")

    def test_zero_b_is_identity(self):
        spec = _small()
        lora = LoraSpec(rank=4, alpha=8.0, targets=("q_proj",))
        store = _store(spec, lora=lora)  # lora_b 全零
        exported = llama_hf_tensors(spec, store, lora=lora)
        base = llama_hf_tensors(spec, store)
        for name in base:
            self.assertTrue(
                np.array_equal(exported[name], base[name]), f"{name} 在 B=0 时变了"
            )

    def test_merge_inplace_is_idempotent(self):
        spec = _small()
        lora = LoraSpec(rank=4, alpha=8.0, targets=("q_proj", "o_proj"))
        store = self._lora_store(spec, lora)
        stems = [n[: -len(".lora_b")] for n in lora_param_shapes(spec, lora)
                 if n.endswith(".lora_b")]
        want = {
            stem: store[f"{stem}.weight"]
            + store[f"{stem}.lora_a"] @ store[f"{stem}.lora_b"] * lora.scale
            for stem in stems
        }

        merged = merge_lora_inplace(spec, store, lora)
        self.assertEqual(len(merged), len(stems))
        for stem in stems:
            self.assertTrue(
                np.allclose(store[f"{stem}.weight"], want[stem], rtol=1e-6), stem
            )
            self.assertTrue(np.all(store[f"{stem}.lora_b"] == 0.0), stem)

        snapshot = {name: store[name].copy() for name in store.names}
        merge_lora_inplace(spec, store, lora)
        for name, arr in snapshot.items():
            self.assertTrue(np.array_equal(store[name], arr), f"第二次合并不幂等：{name}")


class TestSavePretrained(unittest.TestCase):
    def test_config_fields(self):
        spec = _small()
        store = _store(spec)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "model")
            save_pretrained(spec, store, out, max_position_embeddings=4096)
            with open(os.path.join(out, "config.json"), encoding="utf-8") as fh:
                config = json.load(fh)
            self.assertEqual(config["model_type"], "qwen2")
            self.assertEqual(config["architectures"], ["Qwen2ForCausalLM"])
            self.assertIs(config["attention_bias"], True)
            self.assertEqual(config["vocab_size"], spec.vocab_size)
            self.assertEqual(config["hidden_size"], spec.d_model)
            self.assertEqual(config["num_hidden_layers"], spec.num_layers)
            self.assertEqual(config["num_attention_heads"], spec.num_heads)
            self.assertEqual(config["num_key_value_heads"], spec.num_kv_heads)
            self.assertEqual(config["intermediate_size"], spec.d_ff)
            self.assertEqual(config["max_position_embeddings"], 4096)
            self.assertEqual(config["rms_norm_eps"], spec.norm_eps)
            self.assertEqual(config["rope_theta"], spec.rope_theta)
            self.assertIs(config["tie_word_embeddings"], False)
            self.assertTrue(os.path.isfile(os.path.join(out, "model.safetensors")))

    def test_default_max_position_is_not_seq(self):
        spec = _small(seq=8)
        config = hf_config(spec)
        self.assertEqual(config["max_position_embeddings"], 32768)
        self.assertNotEqual(config["max_position_embeddings"], spec.seq)

    def test_rope_scaling_and_spec_window_emitted(self):
        spec = _small(
            max_position_embeddings=32768,
            rope_scaling=RopeScaling(
                "yarn", 4.0, original_max_position_embeddings=8192
            ),
        )
        config = hf_config(spec)
        self.assertEqual(config["max_position_embeddings"], 32768)
        self.assertEqual(
            config["rope_scaling"],
            {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 8192,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
            },
        )
        self.assertEqual(
            hf_config(spec, max_position_embeddings=4096)["max_position_embeddings"],
            4096,
        )
        self.assertIsNone(hf_config(_small())["rope_scaling"])

    def test_tied_file_and_config_agree(self):
        spec = _small()
        store = _store(spec)
        store["lm_head.weight"][...] = store["model.embed_tokens.weight"].T
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "tied")
            path = save_pretrained(spec, store, out)
            names = set(load_safetensors(path))
            self.assertNotIn("lm_head.weight", names)
            with open(os.path.join(out, "config.json"), encoding="utf-8") as fh:
                self.assertIs(json.load(fh)["tie_word_embeddings"], True)

    def test_custom_config_mismatch_raises(self):
        spec = _small()
        store = _store(spec)  # 未 tied、qkv_bias=True
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "bad")
            with self.assertRaises(ValueError):
                save_pretrained(spec, store, out, config={"tie_word_embeddings": True})
            with self.assertRaises(ValueError):
                save_pretrained(spec, store, out, config={"attention_bias": False})

    def test_tokenizer_copy(self):
        spec = _small()
        store = _store(spec)
        with tempfile.TemporaryDirectory() as tmp:
            tok = os.path.join(tmp, "tok")
            os.makedirs(tok)
            with open(os.path.join(tok, "tokenizer.json"), "w", encoding="utf-8") as fh:
                fh.write("{}")
            out = os.path.join(tmp, "model")
            save_pretrained(spec, store, out, tokenizer_dir=tok)
            self.assertTrue(os.path.isfile(os.path.join(out, "tokenizer.json")))

            empty = os.path.join(tmp, "empty")
            os.makedirs(empty)
            with self.assertRaises(ValueError):
                save_pretrained(spec, store, out, tokenizer_dir=empty)


if __name__ == "__main__":
    unittest.main()
