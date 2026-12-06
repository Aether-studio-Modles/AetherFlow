"""``jvp``：前向模式自动微分。

判据是「解析切向量 == 中心差分」：jvp 的产物是一张普通图，跑它得到的数值
必须与对输入沿切方向做差分的结果一致。
"""

from __future__ import annotations

import unittest

import numpy as np

from aetherflow import Graph, ReferenceBackend, f64
from aetherflow.ir.jvp import JvpError, jvp


BACKEND = ReferenceBackend()


def _run(graph, feed):
    return BACKEND.execute(graph, feed)


def _numeric(graph, feed, name, tangent, eps=1e-6):
    plus = {**feed, name: feed[name] + eps * tangent}
    minus = {**feed, name: feed[name] - eps * tangent}
    a = _run(graph, plus)
    b = _run(graph, minus)
    return {k: (a[k] - b[k]) / (2.0 * eps) for k in a}


class TestJvp(unittest.TestCase):
    def test_exp(self):
        g = Graph("exp")
        x = g.input("x", f64[4])
        g.output(g.exp(x), "y")
        jg = jvp(g, {"x": "vx"})

        rng = np.random.default_rng(0)
        xv = rng.standard_normal(4)
        vv = rng.standard_normal(4)
        got = _run(jg, {"x": xv, "vx": vv})["dy"]
        want = _numeric(g, {"x": xv}, "x", vv)["y"]
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)

    def test_matmul_with_both_inputs(self):
        g = Graph("mm")
        a = g.input("a", f64[2, 3])
        b = g.input("b", f64[3, 2])
        g.output(g.matmul(a, b), "y")
        jg = jvp(g, {"a": "va", "b": "vb"})

        rng = np.random.default_rng(1)
        av = rng.standard_normal((2, 3))
        bv = rng.standard_normal((3, 2))
        vav = rng.standard_normal((2, 3))
        vbv = rng.standard_normal((3, 2))
        got = _run(jg, {"a": av, "b": bv, "va": vav, "vb": vbv})["dy"]
        feed = {"a": av, "b": bv}
        want = _numeric(g, feed, "a", vav)["y"] + _numeric(g, feed, "b", vbv)["y"]
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)

    def test_mul_and_div(self):
        g = Graph("mul")
        a = g.input("a", f64[3])
        b = g.input("b", f64[3])
        g.output(g.mul(a, b), "y")
        jg = jvp(g, {"a": "va", "b": "vb"})

        rng = np.random.default_rng(2)
        av = rng.standard_normal(3)
        bv = rng.standard_normal(3) + 2.0
        vav = rng.standard_normal(3)
        vbv = rng.standard_normal(3)
        got = _run(jg, {"a": av, "b": bv, "va": vav, "vb": vbv})["dy"]
        feed = {"a": av, "b": bv}
        want = _numeric(g, feed, "a", vav)["y"] + _numeric(g, feed, "b", vbv)["y"]
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)

    def test_relu(self):
        g = Graph("relu")
        x = g.input("x", f64[4])
        g.output(g.relu(x), "y")
        jg = jvp(g, {"x": "vx"})

        rng = np.random.default_rng(3)
        xv = rng.standard_normal(4) + np.array([2.0, -2.0, 2.0, -2.0])
        vv = rng.standard_normal(4)
        got = _run(jg, {"x": xv, "vx": vv})["dy"]
        want = _numeric(g, {"x": xv}, "x", vv)["y"]
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)

    def test_reduce_sum(self):
        g = Graph("sum")
        x = g.input("x", f64[2, 3])
        g.output(g.reduce_sum(x, axis=-1), "y")
        jg = jvp(g, {"x": "vx"})

        rng = np.random.default_rng(4)
        xv = rng.standard_normal((2, 3))
        vv = rng.standard_normal((2, 3))
        got = _run(jg, {"x": xv, "vx": vv})["dy"]
        want = _numeric(g, {"x": xv}, "x", vv)["y"]
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)

    def test_softmax(self):
        g = Graph("sm")
        x = g.input("x", f64[2, 4])
        g.output(g.softmax(x, axis=-1), "y")
        jg = jvp(g, {"x": "vx"})

        rng = np.random.default_rng(5)
        xv = rng.standard_normal((2, 4))
        vv = rng.standard_normal((2, 4))
        got = _run(jg, {"x": xv, "vx": vv})["dy"]
        want = _numeric(g, {"x": xv}, "x", vv)["y"]
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)

    def test_transpose_is_linear(self):
        g = Graph("tr")
        x = g.input("x", f64[2, 3])
        g.output(g.transpose(x, perm=(1, 0)), "y")
        jg = jvp(g, {"x": "vx"})

        rng = np.random.default_rng(6)
        xv = rng.standard_normal((2, 3))
        vv = rng.standard_normal((2, 3))
        got = _run(jg, {"x": xv, "vx": vv})["dy"]
        want = _numeric(g, {"x": xv}, "x", vv)["y"]
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)

    def test_output_without_tangent_has_no_derivative(self):
        g = Graph("two")
        x = g.input("x", f64[4])
        c = g.input("c", f64[4])
        g.output(g.relu(x), "y")
        g.output(c, "z")
        jg = jvp(g, {"x": "vx"})

        rng = np.random.default_rng(7)
        outs = _run(jg, {"x": rng.standard_normal(4), "vx": rng.standard_normal(4), "c": rng.standard_normal(4)})
        self.assertIn("dy", outs)
        self.assertNotIn("dz", outs)


class TestJvpRejections(unittest.TestCase):
    def test_unsupported_operator_is_rejected(self):
        g = Graph("drop")
        x = g.input("x", f64[4])
        g.output(g.add_node("dropout_mask", [x], {"p": 0.1}), "y")
        with self.assertRaises(JvpError):
            jvp(g, {"x": "vx"})

    def test_unknown_tangent_name(self):
        g = Graph("t")
        x = g.input("x", f64[4])
        g.output(g.relu(x), "y")
        with self.assertRaises(KeyError):
            jvp(g, {"nope": "v"})
