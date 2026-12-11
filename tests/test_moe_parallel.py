"""``ParallelMoE`` 的验收测试。

判据只有一条主线：**主机侧的专家并行训练模块必须与 IR 稠密 MoE 逐位对齐**。
前向对拍 ``build_moe`` 图的输出，反向对拍该图自动微分出来的每个参数梯度；
再加一条训练闭环判据（SGD 若干步后损失下降），以及多 rank / 坏输入的拒绝面。
"""

from __future__ import annotations

import threading
import unittest

import numpy as np

from aetherflow import Graph, ReferenceBackend, backward
from aetherflow.models import MoESpec, build_moe
from aetherflow.train import (
    ExpertParallelSpec,
    HostCollective,
    HostRelay,
    ParallelMoE,
    ParameterStore,
    SGD,
)


def _parallel(funcs):
    errors = []

    def target(index):
        try:
            funcs[index]()
        except BaseException as exc:  # noqa: BLE001
            errors.append((index, exc))

    threads = [threading.Thread(target=target, args=(i,)) for i in range(len(funcs))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0][1]


def _params_full(spec, seed):
    rng = np.random.default_rng(seed)
    router = rng.standard_normal((spec.d_model, spec.experts)).astype(np.float32)
    experts = {}
    for expert in range(spec.experts):
        experts[expert] = (
            rng.standard_normal((spec.d_model, spec.d_ff)).astype(np.float32),
            rng.standard_normal((spec.d_ff,)).astype(np.float32),
            rng.standard_normal((spec.d_ff, spec.d_model)).astype(np.float32),
            rng.standard_normal((spec.d_model,)).astype(np.float32),
        )
    return router, experts


def _store(router, experts, which):
    arrays = {"w_router": router}
    for expert in which:
        w1, b1, w2, b2 = experts[expert]
        arrays[f"w1_{expert}"] = w1
        arrays[f"b1_{expert}"] = b1
        arrays[f"w2_{expert}"] = w2
        arrays[f"b2_{expert}"] = b2
    return ParameterStore(arrays)


def _ep_spec() -> ExpertParallelSpec:
    return ExpertParallelSpec(
        d_model=3, d_ff=4, experts=3, top_k=2, activation="gelu"
    )


def _moe_spec() -> MoESpec:
    return MoESpec(
        d_model=3, d_ff=4, experts=3, top_k=2, batch=5, activation="gelu"
    )


def _ir_graph(spec: MoESpec):
    graph = Graph("moe")
    inputs, y, _aux = build_moe(graph, spec)
    graph.output(y, "y")
    return graph, inputs


def _feed(inputs, seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        name: (rng.standard_normal(tuple(int(d) for d in value.type.shape)) * 0.5)
        .astype(np.float32)
        for name, value in inputs.items()
    }


def _store_from(feed, exclude="x") -> ParameterStore:
    return ParameterStore({k: v for k, v in feed.items() if k != exclude})


class TestAgainstIR(unittest.TestCase):
    def test_forward_matches_dense_graph(self):
        graph, inputs = _ir_graph(_moe_spec())
        feed = _feed(inputs, seed=1)
        moe = ParallelMoE(_store_from(feed), _ep_spec())
        got = moe.forward(feed["x"])
        want = ReferenceBackend().execute(graph, feed)["y"]
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        self.assertEqual(got.dtype, np.float32)

    def test_backward_matches_ir_gradients(self):
        graph, inputs = _ir_graph(_moe_spec())
        feed = _feed(inputs, seed=2)
        store = _store_from(feed)
        moe = ParallelMoE(store, _ep_spec())
        batch, width = feed["x"].shape
        dy = np.ones((batch, width), dtype=np.float32)
        got = moe.forward(feed["x"])
        self.assertEqual(got.shape, (batch, width))
        grads = moe.backward(dy)

        wrt = [value for name, value in inputs.items() if name != "x"]
        bwd = backward(graph, wrt=wrt)
        res = ReferenceBackend().execute(bwd, {**feed, "dy": dy})
        for name in store.names:
            np.testing.assert_allclose(
                grads[name], res["d" + name], rtol=1e-5, atol=1e-5, err_msg=name
            )

    def test_forward_rejects_bad_tokens(self):
        graph, inputs = _ir_graph(_moe_spec())
        feed = _feed(inputs, seed=3)
        moe = ParallelMoE(_store_from(feed), _ep_spec())
        with self.assertRaises(ValueError):
            moe.forward(feed["x"][:, 0])
        with self.assertRaises(ValueError):
            moe.forward(np.zeros((2, 4), dtype=np.float32))
        with self.assertRaises(TypeError):
            moe.forward(np.zeros((2, 3), dtype=np.int32))

    def test_backward_requires_forward_first(self):
        graph, inputs = _ir_graph(_moe_spec())
        feed = _feed(inputs, seed=4)
        moe = ParallelMoE(_store_from(feed), _ep_spec())
        with self.assertRaises(RuntimeError):
            moe.backward(np.ones((5, 3), dtype=np.float32))
        moe.forward(feed["x"])
        with self.assertRaises(ValueError):
            moe.backward(np.ones((4, 3), dtype=np.float32))


class TestTraining(unittest.TestCase):
    def test_sgd_reduces_loss(self):
        graph, inputs = _ir_graph(_moe_spec())
        feed = _feed(inputs, seed=5)
        store = _store_from(feed)
        moe = ParallelMoE(store, _ep_spec())
        opt = SGD(store.arrays(), lr=0.1)
        target = np.zeros((5, 3), dtype=np.float32)
        losses = []
        for _ in range(30):
            y = moe.forward(feed["x"])
            loss = float(np.mean((y - target) ** 2))
            losses.append(loss)
            grads = moe.backward((2.0 / y.size) * (y - target))
            opt.step(grads)
        self.assertLess(losses[-1], losses[0] * 0.5)
        self.assertTrue(
            all(bool(np.all(np.isfinite(v))) for v in store.arrays().values())
        )


class TestMultiRankBackward(unittest.TestCase):
    def test_two_rank_backward_matches_full_model(self):
        spec = ExpertParallelSpec(
            d_model=3, d_ff=4, experts=4, top_k=2, activation="gelu"
        )
        router, experts = _params_full(spec, seed=20)
        rng = np.random.default_rng(20)
        tokens = [rng.standard_normal((3, 3)).astype(np.float32) for _ in range(2)]
        dy = [rng.standard_normal((3, 3)).astype(np.float32) for _ in range(2)]

        # 单进程全模型、全批量：作为判据
        full = ParallelMoE(_store(router, experts, range(4)), spec)
        full.forward(np.concatenate(tokens, axis=0))
        grads_full = full.backward(np.concatenate(dy, axis=0))

        relay = HostRelay(2)
        relay.serve()
        clients = []
        moes = []
        grads = [None, None]
        try:
            clients = [
                HostCollective(rank, 2, host=relay.host, port=relay.port, timeout=10.0)
                for rank in range(2)
            ]
            moes = [
                ParallelMoE(
                    _store(router, experts, range(rank * 2, rank * 2 + 2)),
                    spec,
                    world_size=2,
                    rank=rank,
                    collective=clients[rank],
                )
                for rank in range(2)
            ]

            def run(rank):
                moes[rank].forward(tokens[rank])
                grads[rank] = moes[rank].backward(dy[rank])

            _parallel([lambda rank=rank: run(rank) for rank in range(2)])
        finally:
            for client in clients:
                client.close()
            relay.close()

        for expert in range(4):
            rank = expert // 2
            for stem in ("w1", "b1", "w2", "b2"):
                name = f"{stem}_{expert}"
                np.testing.assert_allclose(
                    grads[rank][name], grads_full[name], rtol=1e-5, atol=1e-6,
                    err_msg=name,
                )
        # router 每 rank 一份，全批量梯度等于两 rank 之和
        np.testing.assert_allclose(
            grads[0]["w_router"] + grads[1]["w_router"],
            grads_full["w_router"],
            rtol=1e-5,
            atol=1e-5,
        )


class TestRejects(unittest.TestCase):
    def _valid_store(self) -> ParameterStore:
        graph, inputs = _ir_graph(_moe_spec())
        feed = _feed(inputs, seed=6)
        return _store_from(feed)

    def test_missing_parameter(self):
        store = self._valid_store()
        arrays = dict(store.arrays())
        arrays.pop("w1_1")
        with self.assertRaises(KeyError):
            ParallelMoE(ParameterStore(arrays), _ep_spec())

    def test_bad_parameter_shape(self):
        store = self._valid_store()
        arrays = dict(store.arrays())
        arrays["w1_0"] = arrays["w1_0"][:, :2]
        with self.assertRaises(ValueError):
            ParallelMoE(ParameterStore(arrays), _ep_spec())

    def test_multi_rank_needs_collective(self):
        store = self._valid_store()
        spec = ExpertParallelSpec(d_model=3, d_ff=4, experts=4, top_k=2)
        with self.assertRaises(ValueError):
            ParallelMoE(store, spec, world_size=2, rank=0)


if __name__ == "__main__":
    unittest.main()
