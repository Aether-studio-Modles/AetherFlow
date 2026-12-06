"""专家并行 dispatch/combine 的验收测试。

判据：

1. **数值等价**：跨进程的 "路由 → all_to_all → 本地专家 → all_to_all → 累加"
   必须与单进程稠密 MoE（所有 token 过所有专家再按门控加权）一致。
2. **布局正确**：专家按 id 连续均分，rank 只拿到自己的专家；收件箱里的
   段号与槽位能把结果原路送回。
3. **拒绝面**：专家数不整除、缺/多本地专家、权重形状不对、未知激活。
"""

import threading
import unittest

import numpy as np

from aetherflow.train import (
    ExpertParallelSpec,
    HostCollective,
    HostRelay,
    dense_moe,
    dispatch_combine,
    route,
)


def _parallel(funcs):
    """让若干 rank 并发执行各自的闭包（all_to_all 会互相等待）。"""
    errors = []

    def target(index):
        try:
            funcs[index]()
        except BaseException as exc:  # noqa: BLE001
            errors.append((index, exc))

    threads = [
        threading.Thread(target=target, args=(index,)) for index in range(len(funcs))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0][1]


def _params(spec, seed=0):
    """同一份 router + 全部专家权重；各 rank 只取自己的子集。"""
    rng = np.random.default_rng(seed)
    router = (rng.standard_normal((spec.d_model, spec.experts)) * 0.5).astype(
        np.float32
    )
    experts = {}
    for expert in range(spec.experts):
        experts[expert] = (
            (rng.standard_normal((spec.d_model, spec.d_ff)) * 0.2).astype(np.float32),
            (rng.standard_normal((spec.d_ff,)) * 0.1).astype(np.float32),
            (rng.standard_normal((spec.d_ff, spec.d_model)) * 0.2).astype(np.float32),
            (rng.standard_normal((spec.d_model,)) * 0.1).astype(np.float32),
        )
    return router, experts


def _local(experts, spec, world_size, rank):
    per_rank = spec.experts // world_size
    low, high = rank * per_rank, (rank + 1) * per_rank
    return {expert: experts[expert] for expert in range(low, high)}


class _Passthrough:
    """world_size=1 的恒等 all_to_all：只用于接口拒绝面的构造。"""

    def all_to_all(self, array):
        return np.array(array, copy=True)


class TestRoute(unittest.TestCase):
    def test_stable_topk_and_normalized_gates(self):
        router = np.eye(3, 4, dtype=np.float32)
        tokens = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        ids, gates = route(tokens, router, top_k=2)
        self.assertEqual(ids.shape, (2, 2))
        self.assertEqual(gates.shape, (2, 2))
        np.testing.assert_allclose(
            gates.sum(axis=1), np.ones(2), rtol=1e-6, atol=1e-7
        )
        self.assertEqual(int(ids[0, 0]), 0)
        self.assertEqual(int(ids[1, 0]), 1)

    def test_rejects_bad_input(self):
        router = np.ones((3, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            route(np.ones((2,), dtype=np.float32), router, top_k=1)
        with self.assertRaises(TypeError):
            route(np.ones((2, 3), dtype=np.int32), router, top_k=1)
        with self.assertRaises(ValueError):
            route(
                np.ones((2, 3), dtype=np.float32),
                np.ones((4, 4), dtype=np.float32),
                top_k=1,
            )
        with self.assertRaises(ValueError):
            route(np.ones((2, 3), dtype=np.float32), router, top_k=0)
        with self.assertRaises(ValueError):
            route(np.ones((2, 3), dtype=np.float32), router, top_k=5)


class TestSingleRank(unittest.TestCase):
    """world_size=1 的专家并行必须与稠密参考一致。"""

    def test_matches_dense(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=2, activation="relu"
        )
        router, experts = _params(spec, seed=1)
        tokens = np.random.default_rng(1).standard_normal((5, 4)).astype(np.float32)
        relay = HostRelay(1)
        relay.serve()
        client = HostCollective(
            0, 1, host=relay.host, port=relay.port, timeout=10.0
        )
        try:
            got = dispatch_combine(
                tokens,
                router,
                _local(experts, spec, 1, 0),
                spec,
                world_size=1,
                rank=0,
                collective=client,
            )
        finally:
            client.close()
            relay.close()
        want = dense_moe(tokens, router, experts, spec)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        self.assertEqual(got.shape, tokens.shape)
        self.assertEqual(got.dtype, np.float32)


class TestTwoRankOverTcp(unittest.TestCase):
    """两个 rank 各持一半专家，真 TCP 上跑 dispatch/combine。"""

    def test_matches_dense_over_tcp(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=2, activation="relu"
        )
        router, experts = _params(spec, seed=2)
        rng = np.random.default_rng(2)
        tokens = [
            rng.standard_normal((3, 4)).astype(np.float32) for _ in range(2)
        ]
        relay = HostRelay(2)
        relay.serve()
        clients = []
        got = [None, None]
        try:
            clients = [
                HostCollective(
                    rank, 2, host=relay.host, port=relay.port, timeout=10.0
                )
                for rank in range(2)
            ]

            def run(rank):
                got[rank] = dispatch_combine(
                    tokens[rank],
                    router,
                    _local(experts, spec, 2, rank),
                    spec,
                    world_size=2,
                    rank=rank,
                    collective=clients[rank],
                )

            _parallel([lambda rank=rank: run(rank) for rank in range(2)])
            self.assertIsNone(relay.error)
        finally:
            for client in clients:
                client.close()
            relay.close()
        for rank in range(2):
            want = dense_moe(tokens[rank], router, experts, spec)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)


class TestRejects(unittest.TestCase):
    def _args(self, spec, seed=3):
        router, experts = _params(spec, seed=seed)
        tokens = np.random.default_rng(seed).standard_normal(
            (2, spec.d_model)
        ).astype(np.float32)
        return tokens, router, experts

    def test_spec_rejects_bad_config(self):
        with self.assertRaises(ValueError):
            ExpertParallelSpec(experts=2, top_k=3)
        with self.assertRaises(ValueError):
            ExpertParallelSpec(activation="nope")
        with self.assertRaises(TypeError):
            ExpertParallelSpec(d_model=0.5)

    def test_experts_not_divisible(self):
        spec = ExpertParallelSpec(experts=4)
        tokens, router, experts = self._args(spec)
        with self.assertRaises(ValueError):
            dispatch_combine(
                tokens,
                router,
                {expert: experts[expert] for expert in range(2)},
                spec,
                world_size=3,
                rank=0,
                collective=_Passthrough(),
            )

    def test_missing_local_expert(self):
        spec = ExpertParallelSpec(experts=4)
        tokens, router, experts = self._args(spec)
        with self.assertRaises(ValueError):
            dispatch_combine(
                tokens,
                router,
                {0: experts[0]},
                spec,
                world_size=2,
                rank=0,
                collective=_Passthrough(),
            )

    def test_extra_local_expert(self):
        spec = ExpertParallelSpec(experts=4)
        tokens, router, experts = self._args(spec)
        local = {0: experts[0], 1: experts[1], 2: experts[2]}
        with self.assertRaises(ValueError):
            dispatch_combine(
                tokens,
                router,
                local,
                spec,
                world_size=2,
                rank=0,
                collective=_Passthrough(),
            )

    def test_bad_weight_shape(self):
        spec = ExpertParallelSpec(experts=4)
        tokens, router, experts = self._args(spec)
        w1, b1, w2, b2 = experts[0]
        local = {0: (w1[:, :1], b1, w2, b2), 1: experts[1]}
        with self.assertRaises(ValueError):
            dispatch_combine(
                tokens,
                router,
                local,
                spec,
                world_size=2,
                rank=0,
                collective=_Passthrough(),
            )

    def test_rank_out_of_range(self):
        spec = ExpertParallelSpec(experts=4)
        tokens, router, experts = self._args(spec)
        with self.assertRaises(ValueError):
            dispatch_combine(
                tokens,
                router,
                _local(experts, spec, 2, 0),
                spec,
                world_size=2,
                rank=2,
                collective=_Passthrough(),
            )


if __name__ == "__main__":
    unittest.main()
