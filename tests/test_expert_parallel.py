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
    DispatchStats,
    ExpertParallelSpec,
    HostCollective,
    HostRelay,
    dense_moe,
    dispatch_combine,
    expert_capacity,
    gather_expert_counts,
    load_balance_aux,
    migrate_experts,
    migrate_replicated,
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
    if spec.replicas is not None:
        owners = spec.replicas
    elif spec.placement is not None:
        owners = tuple((owner,) for owner in spec.placement)
    else:
        per_rank = spec.experts // world_size
        owners = tuple((expert // per_rank,) for expert in range(spec.experts))
    return {
        expert: experts[expert]
        for expert in range(spec.experts)
        if rank in owners[expert]
    }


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


def _softmax_rows(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class TestCapacity(unittest.TestCase):
    """容量因子与 token 丢弃。"""

    def _args(self, spec, batch=5, seed=5):
        router, experts = _params(spec, seed=seed)
        tokens = np.random.default_rng(seed).standard_normal(
            (batch, spec.d_model)
        ).astype(np.float32)
        return tokens, router, experts

    def _run(self, spec, tokens, router, experts, **kwargs):
        return dispatch_combine(
            tokens,
            router,
            _local(experts, spec, 1, 0),
            spec,
            world_size=1,
            rank=0,
            collective=_Passthrough(),
            **kwargs,
        )

    def test_explicit_unlimited_matches_dense(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=2, activation="relu"
        )
        tokens, router, experts = self._args(spec)
        got = self._run(spec, tokens, router, experts, capacity_factor=0.0)
        want = dense_moe(tokens, router, experts, spec)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)

    def test_large_factor_drops_nothing(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=2, activation="relu"
        )
        tokens, router, experts = self._args(spec)
        out, stats = self._run(
            spec, tokens, router, experts, capacity_factor=100.0, return_stats=True
        )
        want = dense_moe(tokens, router, experts, spec)
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-6)
        self.assertIsInstance(stats, DispatchStats)
        # 容量被放大到上界以上，等于不裁剪
        self.assertGreater(stats.capacity, 5 * 2)
        self.assertEqual(stats.dropped, 0)
        self.assertEqual(stats.kept, 5 * 2)

    def test_small_factor_drops_and_keeps_zero_contribution(self):
        # top_k=1 且所有 token 都被第 0 个专家吸走：容量 1，只留第一个。
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=1, activation="relu"
        )
        router = np.full((4, 4), -10.0, dtype=np.float32)
        router[:, 0] = 10.0
        _, _, experts = self._args(spec, batch=4, seed=5)
        # 全正 token 保证 Σx > 0，第 0 列的 logit 恒为最大。
        tokens = (
            np.abs(np.random.default_rng(6).standard_normal((4, 4))) + 0.1
        ).astype(np.float32)
        out, stats = self._run(
            spec, tokens, router, experts, capacity_factor=0.1, return_stats=True
        )
        self.assertEqual(stats.capacity, 1)
        self.assertEqual(stats.kept, 1)
        self.assertEqual(stats.dropped, 3)
        self.assertEqual(stats.assigned, (1, 0, 0, 0))
        # 第一个到达的 token 得到单个专家的完整输出（门控为 1），其余被丢为 0。
        w1, b1, w2, b2 = experts[0]
        hidden = np.maximum(tokens[0] @ w1 + b1, 0.0)
        np.testing.assert_allclose(out[0], hidden @ w2 + b2, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(out[1:], 0.0, atol=1e-6)

    def test_dropped_pair_does_not_renormalize_gate(self):
        # top_k=2：专家 0 与专家 3 都被选中。容量 1 时专家 3 的那一路被丢，
        # 输出只等于专家 0 的 gate * MLP，**不**把 gate 重新放大到 1。
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=2, activation="relu"
        )
        router = np.full((4, 4), -50.0, dtype=np.float32)
        router[:, 0] = 50.0
        router[:, 3] = 40.0
        _, _, experts = self._args(spec, batch=2, seed=5)
        tokens = (
            np.abs(np.random.default_rng(7).standard_normal((2, 4))) + 0.1
        ).astype(np.float32)
        ids, gates = route(tokens, router, top_k=2)
        self.assertEqual(int(ids[0, 0]), 0)
        self.assertEqual(int(ids[0, 1]), 3)
        self.assertEqual(int(ids[1, 0]), 0)
        self.assertEqual(int(ids[1, 1]), 3)
        out, stats = self._run(
            spec, tokens, router, experts, capacity_factor=0.1, return_stats=True
        )
        self.assertEqual(stats.capacity, 1)  # ceil(2 * 2 / 4 * 0.1) = 1
        self.assertEqual(stats.dropped, 2)  # 专家 3 的两个对全丢
        w1, b1, w2, b2 = experts[0]
        only0 = float(gates[0, 0]) * (np.maximum(tokens[0] @ w1 + b1, 0.0) @ w2 + b2)
        np.testing.assert_allclose(out[0], only0, rtol=1e-5, atol=1e-6)

    def test_expert_capacity_endpoint(self):
        self.assertEqual(expert_capacity(4, 1, 4, 0.0), 4)
        self.assertEqual(expert_capacity(4, 1, 4, 0.1), 1)
        self.assertEqual(expert_capacity(5, 2, 4, 1.0), 3)  # ceil(10/4)
        self.assertEqual(expert_capacity(1, 1, 8, 0.1), 1)  # 至少 1

    def test_capacity_rejects_bad_input(self):
        spec = ExpertParallelSpec(experts=4)
        tokens, router, experts = self._args(spec)
        with self.assertRaises(ValueError):
            self._run(spec, tokens, router, experts, capacity_factor=-1.0)
        with self.assertRaises(ValueError):
            self._run(spec, tokens, router, experts, capacity_factor=float("nan"))
        with self.assertRaises(TypeError):
            self._run(spec, tokens, router, experts, capacity_factor=True)
        with self.assertRaises(TypeError):
            expert_capacity(4.0, 1, 4)
        with self.assertRaises(ValueError):
            expert_capacity(4, 1, 4, -0.5)


class TestLoadBalance(unittest.TestCase):
    """负载均衡辅助损失与 IR 公式一致。"""

    def test_matches_ir_graph_formula(self):
        spec = ExpertParallelSpec(d_model=4, d_ff=6, experts=4, top_k=2)
        router, _ = _params(spec, seed=8)
        tokens = np.random.default_rng(8).standard_normal((6, 4)).astype(np.float32)
        probs = _softmax_rows(tokens @ router)
        order = np.argsort(-probs, axis=1, kind="stable")[:, : spec.top_k]
        mask = np.zeros_like(probs)
        np.put_along_axis(mask, order, 1.0, axis=1)
        counts = mask.sum(axis=0)
        # IR 里的写法：f_e = mean(mask_e) / k，P_e = mean(probs_e)
        want = float(spec.experts) * 0.01 * float(
            np.sum((mask.mean(axis=0) / spec.top_k) * probs.mean(axis=0))
        )
        got = load_balance_aux(probs, counts, experts=4, weight=0.01)
        self.assertAlmostEqual(got, want, places=6)

    def test_counts_shift_and_drop(self):
        # 路由概率偏向专家 0（P = [0.7, 0.3, 0, 0]）：全部落在专家 0 时
        # Σ f_e P_e = 0.7；均分到两个专家时退化为 0.5，两者可区分。
        probs = np.tile(np.asarray([0.7, 0.3, 0.0, 0.0], dtype=np.float32), (4, 1))
        got = load_balance_aux(probs, np.asarray([8, 0, 0, 0]), experts=4, weight=0.5)
        self.assertAlmostEqual(got, 4 * 0.5 * 0.7, places=6)
        # 丢弃后 counts 变小，比例随之改变：2/4 落入专家 0。
        got = load_balance_aux(probs, np.asarray([2, 2, 0, 0]), experts=4, weight=0.5)
        self.assertAlmostEqual(got, 4 * 0.5 * 0.5, places=6)

    def test_rejects_bad_input(self):
        probs = np.full((3, 4), 0.25, dtype=np.float32)
        with self.assertRaises(ValueError):
            load_balance_aux(np.zeros((3, 3)), np.ones(4), experts=4)
        with self.assertRaises(ValueError):
            load_balance_aux(probs, np.ones(3), experts=4)
        with self.assertRaises(ValueError):
            load_balance_aux(probs, np.asarray([1.0, -1.0, 0.0, 0.0]), experts=4)
        with self.assertRaises(ValueError):
            load_balance_aux(probs, np.zeros(4), experts=4)
        with self.assertRaises(ValueError):
            load_balance_aux(probs, np.ones(4), experts=4, weight=-1.0)

    def test_gather_single_rank_is_copy(self):
        counts = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        got = gather_expert_counts(_Passthrough(), counts, world_size=1)
        np.testing.assert_array_equal(got, counts)
        got[0] = 99.0
        self.assertEqual(float(counts[0]), 1.0)


class TestTwoRankCapacity(unittest.TestCase):
    """两 rank 上容量因子与全局计数汇总。"""

    def test_two_rank_with_large_factor_matches_dense(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=2, activation="relu"
        )
        router, experts = _params(spec, seed=9)
        rng = np.random.default_rng(9)
        tokens = [rng.standard_normal((3, 4)).astype(np.float32) for _ in range(2)]
        relay = HostRelay(2)
        relay.serve()
        clients = []
        got = [None, None]
        stats = [None, None]
        try:
            clients = [
                HostCollective(rank, 2, host=relay.host, port=relay.port, timeout=10.0)
                for rank in range(2)
            ]

            def run(rank):
                got[rank], stats[rank] = dispatch_combine(
                    tokens[rank],
                    router,
                    _local(experts, spec, 2, rank),
                    spec,
                    world_size=2,
                    rank=rank,
                    collective=clients[rank],
                    capacity_factor=100.0,
                    return_stats=True,
                )

            _parallel([lambda rank=rank: run(rank) for rank in range(2)])
        finally:
            for client in clients:
                client.close()
            relay.close()
        for rank in range(2):
            want = dense_moe(tokens[rank], router, experts, spec)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)
            self.assertEqual(stats[rank].dropped, 0)

    def test_gather_counts_over_tcp(self):
        spec = ExpertParallelSpec(d_model=4, d_ff=6, experts=4, top_k=2)
        router, experts = _params(spec, seed=10)
        tokens = np.random.default_rng(10).standard_normal((6, 4)).astype(np.float32)
        # 单进程先算出全局每专家计数（不丢弃）
        probs = _softmax_rows(tokens @ router)
        order = np.argsort(-probs, axis=1, kind="stable")[:, : spec.top_k]
        mask = np.zeros_like(probs)
        np.put_along_axis(mask, order, 1.0, axis=1)
        want = mask.sum(axis=0)

        half = 3
        relay = HostRelay(2)
        relay.serve()
        clients = []
        gathered = [None, None]
        try:
            clients = [
                HostCollective(rank, 2, host=relay.host, port=relay.port, timeout=10.0)
                for rank in range(2)
            ]

            def run(rank):
                # 用与单进程相同的路由，把全局计数切成本地视角再汇总。
                full = mask[rank * half : (rank + 1) * half].sum(axis=0)
                gathered[rank] = gather_expert_counts(
                    clients[rank], full, world_size=2
                )

            _parallel([lambda rank=rank: run(rank) for rank in range(2)])
        finally:
            for client in clients:
                client.close()
            relay.close()
        np.testing.assert_allclose(gathered[0], want, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(gathered[1], want, rtol=1e-6, atol=1e-6)


class _Recorder:
    """包一层 collective，记录每次 ``all_to_all`` 的输入形状。"""

    def __init__(self, inner):
        self.inner = inner
        self.shapes = []

    def all_to_all(self, array):
        value = np.asarray(array)
        self.shapes.append(tuple(value.shape))
        return self.inner.all_to_all(value)


def _run_ranks(spec, tokens, router, experts, world_size, **kwargs):
    """起 ``world_size`` 个 rank 并发跑 dispatch_combine，返回各自输出。"""
    relay = HostRelay(world_size)
    relay.serve()
    clients = []
    got = [None] * world_size
    try:
        clients = [
            HostCollective(rank, world_size, host=relay.host, port=relay.port, timeout=10.0)
            for rank in range(world_size)
        ]

        def run(rank):
            got[rank] = dispatch_combine(
                tokens[rank],
                router,
                _local(experts, spec, world_size, rank),
                spec,
                world_size=world_size,
                rank=rank,
                collective=clients[rank],
                **kwargs,
            )

        _parallel([lambda rank=rank: run(rank) for rank in range(world_size)])
    finally:
        for client in clients:
            client.close()
        relay.close()
    return got


class TestVariableBuffer(unittest.TestCase):
    """变长缓冲：先换 counts，再按实际行数分配。"""

    def _uniform_router(self):
        # 每个 token 的 top-2 固定为专家 0（rank0）与专家 2（rank1），
        # 于是两 rank 各发送 3 行，段长 3，远小于上界 6。
        return np.tile(
            np.asarray([10.0, -10.0, 9.0, -10.0], dtype=np.float32), (4, 1)
        )

    def test_payload_shrinks_and_matches_dense(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=2, activation="relu"
        )
        router = self._uniform_router()
        eye = np.eye(4, dtype=np.float32)
        tokens = [eye[:3], eye[1:4]]
        _, experts = _params(spec, seed=11)

        relay = HostRelay(2)
        relay.serve()
        clients = []
        recorders = []
        got = [None, None]
        try:
            clients = [
                HostCollective(rank, 2, host=relay.host, port=relay.port, timeout=10.0)
                for rank in range(2)
            ]
            recorders = [_Recorder(client) for client in clients]

            def run(rank):
                got[rank] = dispatch_combine(
                    tokens[rank],
                    router,
                    _local(experts, spec, 2, rank),
                    spec,
                    world_size=2,
                    rank=rank,
                    collective=recorders[rank],
                )

            _parallel([lambda rank=rank: run(rank) for rank in range(2)])
        finally:
            for client in clients:
                client.close()
            relay.close()
        for rank in range(2):
            want = dense_moe(tokens[rank], router, experts, spec)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)
        for rec in recorders:
            # counts 交换 -> dispatch -> combine
            self.assertEqual(len(rec.shapes), 3)
            self.assertEqual(rec.shapes[0], (2, 2))
            self.assertEqual(rec.shapes[1][0], 2 * 3)  # W * seg，seg = 3
            self.assertEqual(rec.shapes[2][0], 2 * 3)
            # 上界是 W * batch * top_k = 12，这里实际只发了 6 行

    def test_fixed_buffer_still_matches_dense(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=2, activation="relu"
        )
        router, experts = _params(spec, seed=13)
        rng = np.random.default_rng(13)
        tokens = [rng.standard_normal((3, 4)).astype(np.float32) for _ in range(2)]
        got = _run_ranks(spec, tokens, router, experts, 2, fixed_buffer=True)
        for rank in range(2):
            want = dense_moe(tokens[rank], router, experts, spec)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)

    def test_variable_and_fixed_agree(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=4, top_k=2, activation="relu"
        )
        router, experts = _params(spec, seed=14)
        rng = np.random.default_rng(14)
        tokens = [rng.standard_normal((4, 4)).astype(np.float32) for _ in range(2)]
        variable = _run_ranks(spec, tokens, router, experts, 2)
        fixed = _run_ranks(spec, tokens, router, experts, 2, fixed_buffer=True)
        for rank in range(2):
            np.testing.assert_allclose(variable[rank], fixed[rank], rtol=1e-6, atol=1e-7)

    def test_three_rank_matches_dense(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=6, top_k=2, activation="relu"
        )
        router, experts = _params(spec, seed=15)
        rng = np.random.default_rng(15)
        tokens = [rng.standard_normal((3, 4)).astype(np.float32) for _ in range(3)]
        got = _run_ranks(spec, tokens, router, experts, 3)
        for rank in range(3):
            want = dense_moe(tokens[rank], router, experts, spec)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)


class TestPlacement(unittest.TestCase):
    """不均匀专家放置：``placement[e]`` 指定持有专家 e 的 rank。"""

    def test_uneven_placement_matches_dense(self):
        spec = ExpertParallelSpec(
            d_model=4,
            d_ff=6,
            experts=5,
            top_k=2,
            activation="relu",
            placement=(0, 0, 1, 1, 1),
        )
        router, experts = _params(spec, seed=30)
        rng = np.random.default_rng(30)
        tokens = [rng.standard_normal((3, 4)).astype(np.float32) for _ in range(2)]
        got = _run_ranks(spec, tokens, router, experts, 2)
        for rank in range(2):
            want = dense_moe(tokens[rank], router, experts, spec)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)

    def test_placement_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            ExpertParallelSpec(experts=4, placement=(0, 0, 1))
        with self.assertRaises(ValueError):
            ExpertParallelSpec(experts=4, placement=(0, 0, -1, 1))
        with self.assertRaises(TypeError):
            ExpertParallelSpec(experts=4, placement=(0, 0, 1.5, 1))

    def test_out_of_range_rank_is_refused(self):
        spec = ExpertParallelSpec(experts=4, placement=(0, 0, 2, 1))
        router, experts = _params(spec, seed=31)
        tokens = np.random.default_rng(31).standard_normal(
            (2, spec.d_model)
        ).astype(np.float32)
        with self.assertRaises(ValueError):
            dispatch_combine(
                tokens,
                router,
                {0: experts[0], 1: experts[1], 3: experts[3]},
                spec,
                world_size=2,
                rank=0,
                collective=_Passthrough(),
            )


class TestReplication(unittest.TestCase):
    """专家复制：同一专家在多个 rank 上各持一份，token 按本地下标轮询选副本。"""

    def test_replicated_matches_dense(self):
        spec = ExpertParallelSpec(
            d_model=4,
            d_ff=6,
            experts=2,
            top_k=2,
            activation="relu",
            replicas=((0, 1), (0, 1)),
        )
        router, experts = _params(spec, seed=40)
        rng = np.random.default_rng(40)
        tokens = [rng.standard_normal((3, 4)).astype(np.float32) for _ in range(2)]
        got = _run_ranks(spec, tokens, router, experts, 2)
        for rank in range(2):
            want = dense_moe(tokens[rank], router, experts, spec)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)

    def test_uneven_replication(self):
        # 专家 0 复制到两个 rank，专家 1 只在 rank 0
        spec = ExpertParallelSpec(
            d_model=4,
            d_ff=6,
            experts=2,
            top_k=2,
            activation="relu",
            replicas=((0, 1), (0,)),
        )
        router, experts = _params(spec, seed=41)
        rng = np.random.default_rng(41)
        tokens = [rng.standard_normal((3, 4)).astype(np.float32) for _ in range(2)]
        got = _run_ranks(spec, tokens, router, experts, 2)
        for rank in range(2):
            want = dense_moe(tokens[rank], router, experts, spec)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)

    def test_replicas_reject_bad_config(self):
        with self.assertRaises(ValueError):
            ExpertParallelSpec(experts=2, replicas=((0,),))
        with self.assertRaises(ValueError):
            ExpertParallelSpec(experts=2, replicas=((0, 0), (1,)))
        with self.assertRaises(ValueError):
            ExpertParallelSpec(experts=2, replicas=((0,), ()))
        with self.assertRaises(ValueError):
            ExpertParallelSpec(experts=2, replicas=((0,), (-1,)))
        with self.assertRaises(ValueError):
            ExpertParallelSpec(
                experts=2, placement=(0, 1), replicas=((0,), (1,))
            )
        with self.assertRaises(TypeError):
            ExpertParallelSpec(experts=2, replicas=((0,), (1, 1.5)))
        with self.assertRaises(ValueError):
            # 副本 rank 越界在 dispatch 入口拒绝
            spec = ExpertParallelSpec(experts=2, replicas=((0,), (2,)))
            router, experts = _params(spec, seed=42)
            tokens = np.random.default_rng(42).standard_normal(
                (2, spec.d_model)
            ).astype(np.float32)
            dispatch_combine(
                tokens,
                router,
                {0: experts[0]},
                spec,
                world_size=2,
                rank=0,
                collective=_Passthrough(),
            )


class TestMigration(unittest.TestCase):
    """专家权重的跨 rank 迁移。"""

    def test_migrate_expert_to_other_rank(self):
        spec = ExpertParallelSpec(
            d_model=4, d_ff=6, experts=2, top_k=2, activation="relu"
        )
        router, experts = _params(spec, seed=50)
        old_local = [_local(experts, spec, 2, rank) for rank in range(2)]
        spec2 = ExpertParallelSpec(
            d_model=4,
            d_ff=6,
            experts=2,
            top_k=2,
            activation="relu",
            placement=(1, 1),
        )
        rng = np.random.default_rng(50)
        tokens = [rng.standard_normal((3, 4)).astype(np.float32) for _ in range(2)]
        relay = HostRelay(2)
        relay.serve()
        clients = []
        new_local = [None, None]
        got = [None, None]
        try:
            clients = [
                HostCollective(rank, 2, host=relay.host, port=relay.port, timeout=10.0)
                for rank in range(2)
            ]

            def migrate(rank):
                new_local[rank] = migrate_experts(
                    clients[rank], old_local[rank], spec, (1, 1),
                    rank=rank, world_size=2,
                )

            _parallel([lambda rank=rank: migrate(rank) for rank in range(2)])

            def forward(rank):
                got[rank] = dispatch_combine(
                    tokens[rank],
                    router,
                    new_local[rank],
                    spec2,
                    world_size=2,
                    rank=rank,
                    collective=clients[rank],
                )

            _parallel([lambda rank=rank: forward(rank) for rank in range(2)])
        finally:
            for client in clients:
                client.close()
            relay.close()

        self.assertEqual(set(new_local[0]), set())
        self.assertEqual(set(new_local[1]), {0, 1})
        for expert in range(2):
            for piece, want in zip(new_local[1][expert], experts[expert]):
                np.testing.assert_array_equal(piece, want)
        for rank in range(2):
            want = dense_moe(tokens[rank], router, experts, spec2)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)

    def test_replicated_migration_adds_and_moves_copies(self):
        spec = ExpertParallelSpec(
            d_model=4,
            d_ff=6,
            experts=2,
            top_k=2,
            activation="relu",
            replicas=((0,), (1,)),
        )
        router, experts = _params(spec, seed=51)
        old_local = [_local(experts, spec, 2, rank) for rank in range(2)]
        new_replicas = ((0, 1), (0,))
        spec2 = ExpertParallelSpec(
            d_model=4,
            d_ff=6,
            experts=2,
            top_k=2,
            activation="relu",
            replicas=new_replicas,
        )
        rng = np.random.default_rng(51)
        tokens = [rng.standard_normal((3, 4)).astype(np.float32) for _ in range(2)]
        relay = HostRelay(2)
        relay.serve()
        clients = []
        new_local = [None, None]
        got = [None, None]
        try:
            clients = [
                HostCollective(rank, 2, host=relay.host, port=relay.port, timeout=10.0)
                for rank in range(2)
            ]

            def migrate(rank):
                new_local[rank] = migrate_replicated(
                    clients[rank],
                    old_local[rank],
                    spec,
                    new_replicas,
                    rank=rank,
                    world_size=2,
                )

            _parallel([lambda rank=rank: migrate(rank) for rank in range(2)])

            def forward(rank):
                got[rank] = dispatch_combine(
                    tokens[rank],
                    router,
                    new_local[rank],
                    spec2,
                    world_size=2,
                    rank=rank,
                    collective=clients[rank],
                )

            _parallel([lambda rank=rank: forward(rank) for rank in range(2)])
        finally:
            for client in clients:
                client.close()
            relay.close()

        self.assertEqual(set(new_local[0]), {0, 1})
        self.assertEqual(set(new_local[1]), {0})
        for expert in range(2):
            for piece, want in zip(new_local[0][expert], experts[expert]):
                np.testing.assert_array_equal(piece, want)
        for rank in range(2):
            want = dense_moe(tokens[rank], router, experts, spec2)
            np.testing.assert_allclose(got[rank], want, rtol=1e-5, atol=1e-6)

    def test_replicated_layout_is_refused(self):
        spec = ExpertParallelSpec(experts=2, replicas=((0,), (1,)))
        with self.assertRaises(NotImplementedError):
            migrate_experts(
                _Passthrough(), {}, spec, (1, 1), rank=0, world_size=2
            )


if __name__ == "__main__":
    unittest.main()
