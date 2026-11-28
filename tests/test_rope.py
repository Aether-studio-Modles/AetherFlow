"""``rope`` 融合算子的验收。

四条判据，分别对应一处可能写错的地方：

1. **语义**：参考后端的结果等于 numpy 里独立重写的
   ``x*cos + rotate_half(x)*sin``，且 ``rotate_half`` 是前后两半配对。
2. **梯度**：与"展开成 slice/concat/neg/mul/add 的同一张图"的梯度一致。
   融合最容易错的就是转置——旋转的转置是它的负数（``rot^T = -rot``），
   写成 ``rot`` 会得到正负号的差值而不是形状错误，只有对拍才抓得到。
3. **收敛条件**：奇数 head_dim、表形状与 x 的最后两维不符，都必须构图时拒绝。
4. **内核**：L2 描述打印出的源码与手写模板去空白后逐字符相等。
"""

from __future__ import annotations

import re
import unittest

import numpy as np

from aetherflow import backward
from aetherflow.backends.cuda import codegen as cuda_codegen
from aetherflow.backends.cuda.dialect import CUDA_DIALECT
from aetherflow.backends.hip import codegen as hip_codegen
from aetherflow.backends.hip.dialect import HIP_DIALECT
from aetherflow.backends.reference_backend import ReferenceBackend
from aetherflow.ir.graph import Graph
from aetherflow.ir.types import DType, f32
from aetherflow.lower import emit, rope_apply

B, H, T, D = 2, 3, 5, 8


def _rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _squash(text):
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"\s+", "", text)


class TestRopeReference(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = rng.standard_normal((B, H, T, D)).astype(np.float32)
        self.cos = rng.standard_normal((T, D)).astype(np.float32)
        self.sin = rng.standard_normal((T, D)).astype(np.float32)
        self.backend = ReferenceBackend()

    def _graph(self):
        g = Graph("rope")
        x = g.input("x", f32[B, H, T, D])
        cos = g.input("cos", f32[T, D])
        sin = g.input("sin", f32[T, D])
        g.output(g.rope(x, cos, sin), "y")
        return g

    def test_matches_numpy(self):
        out = self.backend.execute(
            self._graph(), {"x": self.x, "cos": self.cos, "sin": self.sin}
        )["y"]
        want = self.x * self.cos + _rotate_half(self.x) * self.sin
        np.testing.assert_allclose(out, want, rtol=1e-6, atol=1e-6)

    def test_odd_head_dim_is_rejected(self):
        g = Graph("bad")
        x = g.input("x", f32[B, H, T, D + 1])
        cos = g.input("cos", f32[T, D + 1])
        sin = g.input("sin", f32[T, D + 1])
        with self.assertRaises(ValueError):
            g.rope(x, cos, sin)

    def test_table_must_cover_last_two_dims(self):
        # 逐 head 不同的频率表、按 batch 变的表都不收：语义上能广播，
        # 但内核里要多一层索引，而真实模型不会这样用。
        g = Graph("bad")
        x = g.input("x", f32[B, H, T, D])
        cos = g.input("cos", f32[1, T, D])
        sin = g.input("sin", f32[1, T, D])
        with self.assertRaises(TypeError):
            g.rope(x, cos, sin)

    def test_cos_and_sin_must_agree(self):
        g = Graph("bad")
        x = g.input("x", f32[B, H, T, D])
        cos = g.input("cos", f32[T, D])
        sin = g.input("sin", f32[T, D // 2])
        with self.assertRaises(TypeError):
            g.rope(x, cos, sin)


class TestRopeGrad(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.x = rng.standard_normal((B, H, T, D)).astype(np.float32)
        self.cos = rng.standard_normal((T, D)).astype(np.float32)
        self.sin = rng.standard_normal((T, D)).astype(np.float32)
        self.dy = rng.standard_normal((B, H, T, D)).astype(np.float32)
        self.backend = ReferenceBackend()

    @staticmethod
    def _expanded(g, x, cos, sin):
        half = D // 2
        first = g.slice(x, dim=-1, start=0, stop=half)
        second = g.slice(x, dim=-1, start=half, stop=D)
        rotated = g.concat(g.neg(second), first, axis=-1)
        return g.add(g.mul(x, cos), g.mul(rotated, sin))

    def _grads(self, fused):
        g = Graph("g")
        x = g.input("x", f32[B, H, T, D])
        cos = g.input("cos", f32[T, D])
        sin = g.input("sin", f32[T, D])
        y = g.rope(x, cos, sin) if fused else self._expanded(g, x, cos, sin)
        g.output(y, "y")
        bwd = backward(g, wrt=[x, cos, sin], active=["y"])
        feed = {"x": self.x, "cos": self.cos, "sin": self.sin, "dy": self.dy}
        return self.backend.execute(bwd, feed)

    def test_gradients_match_expanded_primitives(self):
        got, want = self._grads(True), self._grads(False)
        for key in ("dx", "dcos", "dsin"):
            np.testing.assert_allclose(
                got[key], want[key], rtol=1e-6, atol=1e-6, err_msg=key
            )


class TestRopeKernel(unittest.TestCase):
    def _compare(self, codegen, dialect):
        rendered = emit(codegen.rope_source(), dialect, DType.F32)
        expected = codegen.render(codegen.rope_template(), np.dtype("float32"))
        self.assertEqual(_squash(rendered), _squash(expected))

    def test_cuda_source_matches_template(self):
        self._compare(cuda_codegen, CUDA_DIALECT)

    def test_hip_source_matches_template(self):
        self._compare(hip_codegen, HIP_DIALECT)

    def test_kernel_derives_coordinates_from_flat_index(self):
        """T、D 不同（且 D > T）时，``i / D``、``i % D`` 仍是唯一坐标来源。"""
        src = emit(rope_apply(), CUDA_DIALECT, DType.F32)
        self.assertIn("i / D", src)
        self.assertIn("i % D", src)
        self.assertIn("long long n", src)


if __name__ == "__main__":
    unittest.main()
