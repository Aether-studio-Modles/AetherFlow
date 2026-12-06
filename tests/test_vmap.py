"""``vmap``：图级批量变换。

判据只有一条：**批量图的结果等于逐切片跑单样本图的 stack**。不比较"图长得
对不对"——vmap 的产物本身还是一张普通图，能不能算对由后端说了算。

IR 是静态图，所以 batch 大小必须显式传给 :func:`vmap`（不是从输入第一维推），
这也是「运行期换 batch 要另建一张图」的直接后果。
"""

from __future__ import annotations

import unittest

import numpy as np

from aetherflow import Graph, ReferenceBackend, backward, f32, i32
from aetherflow.ir.vmap import VmapError, vmap


BACKEND = ReferenceBackend()


def _run(graph, feed):
    return BACKEND.execute(graph, feed)


def _stack_singletons(graph, feed, batch_name, batch_size):
    """对 batch 维逐切片跑单样本图，再 stack。"""
    outs = [
        _run(graph, {**feed, batch_name: feed[batch_name][i]})
        for i in range(batch_size)
    ]
    return {k: np.stack([o[k] for o in outs]) for k in outs[0]}


class TestVmapForward(unittest.TestCase):
    def test_elementwise_and_matmul(self):
        g = Graph("mlp")
        x = g.input("x", f32[2, 4])
        w = g.input("w", f32[4, 3])
        g.output(g.relu(g.matmul(x, w)), "y")

        rng = np.random.default_rng(0)
        xs = rng.standard_normal((5, 2, 4)).astype(np.float32)
        wv = rng.standard_normal((4, 3)).astype(np.float32)

        batched = _run(vmap(g, in_axes=(0, None), batch=5), {"x": xs, "w": wv})["y"]
        single = _stack_singletons(g, {"x": xs, "w": wv}, "x", 5)["y"]
        self.assertEqual(batched.shape, (5, 2, 3))
        np.testing.assert_allclose(batched, single, rtol=1e-6, atol=1e-6)

    def test_rmsnorm_keeps_negative_axis(self):
        g = Graph("norm")
        x = g.input("x", f32[4])
        gamma = g.input("gamma", f32[4])
        g.output(g.rmsnorm(x, gamma, axes=(-1,), eps=1e-6), "y")

        rng = np.random.default_rng(1)
        xs = rng.standard_normal((3, 4)).astype(np.float32)
        gv = rng.standard_normal(4).astype(np.float32)

        batched = _run(
            vmap(g, in_axes=(0, None), batch=3), {"x": xs, "gamma": gv}
        )["y"]
        single = _stack_singletons(g, {"x": xs, "gamma": gv}, "x", 3)["y"]
        np.testing.assert_allclose(batched, single, rtol=1e-6, atol=1e-6)

    def test_transpose_shifts_perm(self):
        g = Graph("tr")
        x = g.input("x", f32[2, 3])
        g.output(g.transpose(x, perm=(1, 0)), "y")

        rng = np.random.default_rng(2)
        xs = rng.standard_normal((4, 2, 3)).astype(np.float32)
        batched = _run(vmap(g, batch=4), {"x": xs})["y"]
        np.testing.assert_allclose(batched, np.transpose(xs, (0, 2, 1)))

    def test_concat_shifts_positive_axis(self):
        g = Graph("cat")
        a = g.input("a", f32[2, 3])
        b = g.input("b", f32[2, 3])
        g.output(g.concat(a, b, axis=0), "y")

        rng = np.random.default_rng(3)
        av = rng.standard_normal((4, 2, 3)).astype(np.float32)
        bv = rng.standard_normal((4, 2, 3)).astype(np.float32)
        batched = _run(vmap(g, batch=4), {"a": av, "b": bv})["y"]
        np.testing.assert_allclose(batched, np.concatenate([av, bv], axis=1))

    def test_reshape_prepends_batch(self):
        g = Graph("flat")
        x = g.input("x", f32[2, 3])
        g.output(g.reshape(x, shape=(6,)), "y")

        rng = np.random.default_rng(4)
        xs = rng.standard_normal((4, 2, 3)).astype(np.float32)
        batched = _run(vmap(g, batch=4), {"x": xs})["y"]
        self.assertEqual(batched.shape, (4, 6))
        np.testing.assert_allclose(batched, xs.reshape(4, 6))

    def test_embedding_and_reduce(self):
        g = Graph("emb")
        table = g.input("table", f32[10, 4])
        ids = g.input("ids", i32[3])
        g.output(g.reduce_sum(g.embedding(table, ids), axis=-1), "y")

        rng = np.random.default_rng(6)
        tv = rng.standard_normal((10, 4)).astype(np.float32)
        iv = rng.integers(0, 10, size=(5, 3)).astype(np.int32)
        batched = _run(vmap(g, in_axes=(None, 0), batch=5), {"table": tv, "ids": iv})["y"]
        single = _stack_singletons(g, {"table": tv, "ids": iv}, "ids", 5)["y"]
        np.testing.assert_allclose(batched, single, rtol=1e-6, atol=1e-6)

    def test_vmap_of_backward_gives_per_sample_gradients(self):
        """vmap 的核心用例：先 backward 建梯度图，再 vmap 它，得到逐样本梯度。"""
        g = Graph("lin")
        x = g.input("x", f32[2, 4])
        w = g.input("w", f32[4, 3])
        y = g.matmul(x, w)
        g.output(g.reduce_sum(y, axis=(0, 1)), "loss")

        bwd = backward(g, wrt=[g.find("w")])
        self.assertIn("dloss", [v.name for v in bwd.inputs])

        rng = np.random.default_rng(7)
        xs = rng.standard_normal((5, 2, 4)).astype(np.float32)
        wv = rng.standard_normal((4, 3)).astype(np.float32)
        seeds = np.ones(5, dtype=np.float32)

        got = _run(
            vmap(bwd, in_axes=(0, None, 0), batch=5),
            {"x": xs, "w": wv, "dloss": seeds},
        )["dw"]
        want = np.stack(
            [
                _run(bwd, {"x": xs[i], "w": wv, "dloss": np.float32(1.0)})["dw"]
                for i in range(5)
            ]
        )
        self.assertEqual(got.shape, (5, 4, 3))
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


class TestVmapRejections(unittest.TestCase):
    def test_unsupported_operator_is_rejected(self):
        g = Graph("drop")
        x = g.input("x", f32[4])
        g.output(g.add_node("dropout_mask", [x], {"p": 0.1}), "y")
        with self.assertRaises(VmapError):
            vmap(g, batch=5)

    def test_output_without_batch_is_rejected(self):
        g = Graph("const")
        g.input("x", f32[4])
        c = g.input("c", f32[4])
        g.output(c, "y")
        with self.assertRaises(VmapError):
            vmap(g, in_axes=(0, None), batch=4)

    def test_axes_length_mismatch(self):
        g = Graph("t")
        x = g.input("x", f32[4])
        g.output(g.relu(x), "y")
        with self.assertRaises(VmapError):
            vmap(g, in_axes=(0, 0), batch=4)

    def test_non_positive_batch_is_rejected(self):
        g = Graph("t")
        x = g.input("x", f32[4])
        g.output(g.relu(x), "y")
        with self.assertRaises(VmapError):
            vmap(g, batch=0)

    def test_nonzero_in_axes_is_rejected(self):
        g = Graph("t")
        x = g.input("x", f32[4])
        g.output(g.relu(x), "y")
        with self.assertRaises(VmapError):
            vmap(g, in_axes=1, batch=4)
