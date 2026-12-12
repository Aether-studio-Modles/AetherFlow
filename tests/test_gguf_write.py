"""GGUF 写入的验收测试。

判据：

1. F32 / F16 写出去再读回来**逐位一致**（容器层没有精度损失）；
2. 元数据的常见类型往返一致；
3. Q8_0 / Q4_0 的量化误差落在各自步长的半个码点内；
4. alignment 与多维形状的往返；
5. 非法类型 / 维度 / 块大小 / 重复名 / 坏 alignment 的拒绝面。
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from aetherflow.gguf import GGUFWriter, read_gguf, write_gguf


class TestWrite(unittest.TestCase):
    def _roundtrip(self, tensors, metadata=None, **kwargs):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.gguf")
            write_gguf(path, tensors, metadata, **kwargs)
            with read_gguf(path) as handle:
                return {
                    "metadata": dict(handle.metadata),
                    "tensors": {
                        name: handle.tensor(name) for name in handle.tensors
                    },
                }

    def test_f32_and_f16_roundtrip_bitwise(self):
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        b = (np.arange(8, dtype=np.float16) * 0.5).reshape(8)
        out = self._roundtrip({"a": a, "b": b})
        np.testing.assert_array_equal(out["tensors"]["a"], a)
        np.testing.assert_array_equal(out["tensors"]["b"], b.astype(np.float32))
        self.assertEqual(out["tensors"]["a"].shape, (3, 4))

    def test_metadata_roundtrip(self):
        out = self._roundtrip(
            {},
            {
                "general.architecture": "llama",
                "general.alignment": 64,
                "n": 7,
                "neg": -3,
                "f": 1.5,
                "tags": ["a", "b"],
            },
            alignment=64,
        )
        meta = out["metadata"]
        self.assertEqual(meta["general.architecture"], "llama")
        self.assertEqual(meta["general.alignment"], 64)
        self.assertEqual(meta["n"], 7)
        self.assertEqual(meta["neg"], -3)
        self.assertAlmostEqual(meta["f"], 1.5, places=6)
        self.assertEqual(list(meta["tags"]), ["a", "b"])

    def test_q8_0_error_bound(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(64).astype(np.float32).reshape(2, 32)
        got = self._roundtrip({"w": (x, "Q8_0")})["tensors"]["w"]
        self.assertEqual(got.shape, x.shape)
        d = np.max(np.abs(x.reshape(-1, 32)), axis=1, keepdims=True) / 127.0
        self.assertLessEqual(
            float(np.max(np.abs(got - x))), float(np.max(d)) * 0.55 + 1e-6
        )

    def test_q4_0_error_bound(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal(64).astype(np.float32)
        got = self._roundtrip({"w": (x, "Q4_0")})["tensors"]["w"]
        d = np.max(np.abs(x.reshape(-1, 32)), axis=1) / 7.0
        self.assertLessEqual(
            float(np.max(np.abs(got - x))), float(np.max(d)) * 0.55 + 1e-6
        )

    def test_q6_k_error_bound(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal(256).astype(np.float32).reshape(16, 16)
        got = self._roundtrip({"w": (x, "Q6_K")})["tensors"]["w"]
        self.assertEqual(got.shape, x.shape)
        blocks = x.reshape(1, 256)
        sub_amax = np.max(np.abs(blocks.reshape(1, 16, 16)), axis=2)
        scales = sub_amax / 31.0
        d = (np.max(scales, axis=1) / 127.0).astype(np.float16).astype(np.float32)
        sc = np.clip(np.round(scales / d[:, None]), 1, 127)
        step = float(d[0] * np.max(sc))
        self.assertLessEqual(
            float(np.max(np.abs(got - x))), step * 0.55 + 1e-6
        )

    def test_q6_k_zero_block(self):
        x = np.zeros(256, dtype=np.float32)
        got = self._roundtrip({"w": (x, "Q6_K")})["tensors"]["w"]
        np.testing.assert_array_equal(got, np.zeros(256, dtype=np.float32))

    def test_q4_k_error_bound(self):
        rng = np.random.default_rng(3)
        x = (rng.standard_normal(256).astype(np.float32) * 2.0).reshape(16, 16)
        got = self._roundtrip({"w": (x, "Q4_K")})["tensors"]["w"]
        self.assertEqual(got.shape, x.shape)
        sub = x.reshape(1, 8, 32)
        amax = np.max(sub, axis=2)
        amin = np.min(sub, axis=2)
        neg = np.maximum(-amin, 0.0)
        span = amax + neg
        d = np.max(span / (15.0 * 63.0), axis=1).astype(np.float16).astype(np.float32)
        safe = np.where(d > 0.0, d, 1.0)
        sc = np.clip(np.round(span / (safe[:, None] * 15.0)), 1, 63)
        step = float(np.max(sc * safe))
        self.assertLessEqual(
            float(np.max(np.abs(got - x))), step * 0.55 + 1e-6
        )

    def test_q4_k_zero_block(self):
        x = np.zeros(256, dtype=np.float32)
        got = self._roundtrip({"w": (x, "Q4_K")})["tensors"]["w"]
        np.testing.assert_array_equal(got, np.zeros(256, dtype=np.float32))

    def test_q5_k_error_bound(self):
        rng = np.random.default_rng(4)
        x = (rng.standard_normal(256).astype(np.float32) * 3.0).reshape(16, 16)
        got = self._roundtrip({"w": (x, "Q5_K")})["tensors"]["w"]
        self.assertEqual(got.shape, x.shape)
        sub = x.reshape(1, 8, 32)
        amax = np.max(sub, axis=2)
        amin = np.min(sub, axis=2)
        neg = np.maximum(-amin, 0.0)
        span = amax + neg
        d = np.max(span / (31.0 * 63.0), axis=1).astype(np.float16).astype(np.float32)
        safe = np.where(d > 0.0, d, 1.0)
        sc = np.clip(np.round(span / (safe[:, None] * 31.0)), 1, 63)
        step = float(np.max(sc * safe))
        self.assertLessEqual(float(np.max(np.abs(got - x))), step * 0.55 + 1e-6)

    def test_q5_k_zero_block(self):
        x = np.zeros(256, dtype=np.float32)
        got = self._roundtrip({"w": (x, "Q5_K")})["tensors"]["w"]
        np.testing.assert_array_equal(got, np.zeros(256, dtype=np.float32))

    def test_q2_k_error_bound(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal(256).astype(np.float32) * 2.0
        got = self._roundtrip({"w": (x, "Q2_K")})["tensors"]["w"]
        limit = float(np.max(np.abs(x))) * 0.4 + 1e-6
        self.assertLessEqual(float(np.max(np.abs(got - x))), limit)

    def test_q3_k_error_bound(self):
        rng = np.random.default_rng(6)
        x = rng.standard_normal(256).astype(np.float32) * 2.0
        got = self._roundtrip({"w": (x, "Q3_K")})["tensors"]["w"]
        limit = float(np.max(np.abs(x))) * 0.2 + 1e-6
        self.assertLessEqual(float(np.max(np.abs(got - x))), limit)

    def test_q2_q3_zero_block(self):
        for name in ("Q2_K", "Q3_K"):
            x = np.zeros(256, dtype=np.float32)
            got = self._roundtrip({"w": (x, name)})["tensors"]["w"]
            np.testing.assert_array_equal(got, np.zeros(256, dtype=np.float32))

    def test_tq2_0_error_bound(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal(256).astype(np.float32) * 2.0
        got = self._roundtrip({"w": (x, "TQ2_0")})["tensors"]["w"]
        d = float(np.max(np.abs(x)))
        self.assertLessEqual(float(np.max(np.abs(got - x))), d * 0.55 + 1e-6)

    def test_tq1_0_error_bound(self):
        rng = np.random.default_rng(8)
        x = rng.standard_normal(256).astype(np.float32) * 2.0
        got = self._roundtrip({"w": (x, "TQ1_0")})["tensors"]["w"]
        d = float(np.max(np.abs(x)))
        self.assertLessEqual(float(np.max(np.abs(got - x))), d * 0.55 + 1e-6)

    def test_tq_zero_block(self):
        for name in ("TQ1_0", "TQ2_0"):
            x = np.zeros(256, dtype=np.float32)
            got = self._roundtrip({"w": (x, name)})["tensors"]["w"]
            np.testing.assert_array_equal(got, np.zeros(256, dtype=np.float32))

    def test_iq4_nl_error_bound(self):
        rng = np.random.default_rng(9)
        x = rng.standard_normal(64).astype(np.float32) * 2.0
        got = self._roundtrip({"w": (x, "IQ4_NL")})["tensors"]["w"]
        limit = float(np.max(np.abs(x))) * 0.2 + 1e-6
        self.assertLessEqual(float(np.max(np.abs(got - x))), limit)

    def test_iq4_nl_zero_block(self):
        x = np.zeros(32, dtype=np.float32)
        got = self._roundtrip({"w": (x, "IQ4_NL")})["tensors"]["w"]
        np.testing.assert_array_equal(got, np.zeros(32, dtype=np.float32))

    def test_q5_0_error_bound(self):
        rng = np.random.default_rng(10)
        x = rng.standard_normal(64).astype(np.float32) * 2.0
        got = self._roundtrip({"w": (x, "Q5_0")})["tensors"]["w"]
        d = float(np.max(np.abs(x))) / 16.0
        self.assertLessEqual(float(np.max(np.abs(got - x))), d * 0.55 + 1e-6)

    def test_q5_1_error_bound(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal(64).astype(np.float32) * 2.0 + 5.0
        got = self._roundtrip({"w": (x, "Q5_1")})["tensors"]["w"]
        d = float(np.max(x) - np.min(x)) / 31.0
        self.assertLessEqual(float(np.max(np.abs(got - x))), d * 0.55 + 1e-6)

    def test_q8_1_error_bound(self):
        rng = np.random.default_rng(12)
        x = rng.standard_normal(64).astype(np.float32) * 2.0
        got = self._roundtrip({"w": (x, "Q8_1")})["tensors"]["w"]
        d = float(np.max(np.abs(x))) / 127.0
        self.assertLessEqual(float(np.max(np.abs(got - x))), d * 0.55 + 1e-6)

    def test_q5_q8_zero_block(self):
        for name in ("Q5_0", "Q5_1", "Q8_1"):
            x = np.zeros(32, dtype=np.float32)
            got = self._roundtrip({"w": (x, name)})["tensors"]["w"]
            np.testing.assert_array_equal(got, np.zeros(32, dtype=np.float32))

    def test_q8_k_error_bound(self):
        rng = np.random.default_rng(13)
        x = rng.standard_normal(256).astype(np.float32) * 2.0
        got = self._roundtrip({"w": (x, "Q8_K")})["tensors"]["w"]
        d = float(np.max(np.abs(x))) / 127.0
        self.assertLessEqual(float(np.max(np.abs(got - x))), d * 0.55 + 1e-6)

    def test_q8_k_zero_block(self):
        x = np.zeros(256, dtype=np.float32)
        got = self._roundtrip({"w": (x, "Q8_K")})["tensors"]["w"]
        np.testing.assert_array_equal(got, np.zeros(256, dtype=np.float32))

    def test_quantized_tensor_shape(self):
        x = np.arange(96, dtype=np.float32).reshape(4, 24)
        # 4x24 = 96 个元素，是 32 的整数倍，但 24 不是：量化按整体元素数切块
        got = self._roundtrip({"w": (x, "Q8_0")})["tensors"]["w"]
        self.assertEqual(got.shape, x.shape)

    def test_alignment_64(self):
        a = np.arange(33, dtype=np.float32)
        out = self._roundtrip({"a": a}, alignment=64)
        np.testing.assert_array_equal(out["tensors"]["a"], a)

    def test_writer_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            GGUFWriter(alignment=24)
        with self.assertRaises(ValueError):
            GGUFWriter(version=1)
        writer = GGUFWriter()
        writer.add_tensor("a", np.zeros(32, np.float32))
        with self.assertRaises(KeyError):
            writer.add_tensor("a", np.zeros(32, np.float32))
        with self.assertRaises(ValueError):
            writer.add_tensor("b", np.zeros(30, np.float32), quantize="Q8_0")
        with self.assertRaises(ValueError):
            writer.add_tensor("c", np.zeros(32, np.float32), quantize="Q6_K")
        with self.assertRaises(ValueError):
            writer.add_tensor("d", np.zeros((0,), np.float32))
        with self.assertRaises(TypeError):
            writer.add_tensor("e", np.zeros(4, np.int32))

    def test_quantize_rejects_non_multiple(self):
        writer = GGUFWriter()
        with self.assertRaises(ValueError):
            writer.add_tensor("w", np.zeros(10, np.float32), quantize="Q4_0")


if __name__ == "__main__":
    unittest.main()
