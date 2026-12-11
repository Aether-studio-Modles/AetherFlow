"""``MoEParallelTrainer`` 的验收测试。

判据：单 rank 能在合成回归任务上收敛；``grad_hook`` 返回 ``None`` 时参数不动；
``schedule`` 在更新前写 ``lr``；两 rank 训练后 router 副本保持同步（``all_reduce``
生效），且 loss 仍在下降。
"""

from __future__ import annotations

import threading
import unittest

import numpy as np

from aetherflow.train import (
    ExpertParallelSpec,
    HostCollective,
    HostRelay,
    MoEParallelTrainer,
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


def _params(spec, seed):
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


def _store(router, experts, which):
    arrays = {"w_router": np.array(router, copy=True)}
    for expert in which:
        w1, b1, w2, b2 = experts[expert]
        arrays[f"w1_{expert}"] = np.array(w1, copy=True)
        arrays[f"b1_{expert}"] = np.array(b1, copy=True)
        arrays[f"w2_{expert}"] = np.array(w2, copy=True)
        arrays[f"b2_{expert}"] = np.array(b2, copy=True)
    return ParameterStore(arrays)


def _batches(spec, seed, count=6):
    rng = np.random.default_rng(seed)
    return [
        (
            rng.standard_normal((4, spec.d_model)).astype(np.float32),
            np.zeros((4, spec.d_model), dtype=np.float32),
        )
        for _ in range(count)
    ]


class _FixedSchedule:
    def __init__(self, lr):
        self.value = lr
        self.seen = []

    def lr_at(self, step):
        self.seen.append(step)
        return self.value


class _AllToAllOnly:
    """只有 all_to_all 的 collective，用于验证多 rank 训练需要 all_reduce。"""

    def all_to_all(self, array):
        return np.array(array, copy=True)


class TestSingleRank(unittest.TestCase):
    def _trainer(self, spec, seed, **kwargs):
        router, experts = _params(spec, seed)
        store = _store(router, experts, range(spec.experts))
        moe = ParallelMoE(store, spec)
        opt = SGD(store.arrays(), lr=0.1)
        return store, opt, MoEParallelTrainer(moe, opt, **kwargs)

    def test_converges(self):
        spec = ExpertParallelSpec(
            d_model=3, d_ff=4, experts=3, top_k=2, activation="gelu"
        )
        _, _, trainer = self._trainer(spec, seed=1)
        # 固定一个 batch 反复训，验证"损失随更新下降"而不是数据更换带来的波动
        losses = trainer.run(_batches(spec, 1, count=1), epochs=40)
        self.assertGreater(len(losses), 0)
        self.assertLess(losses[-1], losses[0] * 0.5)

    def test_grad_hook_can_skip_update(self):
        spec = ExpertParallelSpec(
            d_model=3, d_ff=4, experts=3, top_k=2, activation="gelu"
        )
        store, opt, trainer = self._trainer(spec, seed=2, grad_hook=lambda g: None)
        before = {name: np.array(arr, copy=True) for name, arr in store.arrays().items()}
        tokens, targets = _batches(spec, 2, count=1)[0]
        trainer.step(tokens, targets)
        self.assertEqual(opt.step_count, 0)
        for name, arr in store.arrays().items():
            np.testing.assert_array_equal(arr, before[name])

    def test_schedule_sets_lr_before_update(self):
        spec = ExpertParallelSpec(
            d_model=3, d_ff=4, experts=3, top_k=2, activation="gelu"
        )
        schedule = _FixedSchedule(0.25)
        _, opt, trainer = self._trainer(spec, seed=3, schedule=schedule)
        tokens, targets = _batches(spec, 3, count=1)[0]
        trainer.step(tokens, targets)
        self.assertEqual(opt.lr, 0.25)
        self.assertEqual(schedule.seen, [0])


class TestMultiRank(unittest.TestCase):
    def test_router_stays_synchronized(self):
        spec = ExpertParallelSpec(
            d_model=3, d_ff=4, experts=4, top_k=2, activation="gelu"
        )
        router, experts = _params(spec, seed=4)
        relay = HostRelay(2)
        relay.serve()
        clients = []
        stores = []
        trainers = []
        losses = [[], []]
        data = [
            _batches(spec, seed=40 + rank, count=4) for rank in range(2)
        ]
        try:
            clients = [
                HostCollective(rank, 2, host=relay.host, port=relay.port, timeout=10.0)
                for rank in range(2)
            ]
            for rank in range(2):
                store = _store(router, experts, range(rank * 2, rank * 2 + 2))
                stores.append(store)
                moe = ParallelMoE(
                    store,
                    spec,
                    world_size=2,
                    rank=rank,
                    collective=clients[rank],
                )
                trainers.append(MoEParallelTrainer(moe, SGD(store.arrays(), lr=0.1)))

            def run(rank):
                for tokens, targets in data[rank]:
                    losses[rank].append(trainers[rank].step(tokens, targets))

            _parallel([lambda rank=rank: run(rank) for rank in range(2)])
        finally:
            for client in clients:
                client.close()
            relay.close()

        np.testing.assert_allclose(
            stores[0]["w_router"], stores[1]["w_router"], rtol=1e-6, atol=1e-6
        )
        self.assertLess(losses[0][-1], losses[0][0])
        self.assertLess(losses[1][-1], losses[1][0])


class TestReplication(unittest.TestCase):
    def test_replica_gradients_are_averaged(self):
        spec = ExpertParallelSpec(
            d_model=3,
            d_ff=4,
            experts=2,
            top_k=2,
            activation="gelu",
            replicas=((0, 1), (0, 1)),
        )
        router, experts = _params(spec, seed=50)
        relay = HostRelay(2)
        relay.serve()
        clients = []
        stores = []
        trainers = []
        data = [_batches(spec, seed=50 + rank, count=2) for rank in range(2)]
        try:
            clients = [
                HostCollective(rank, 2, host=relay.host, port=relay.port, timeout=10.0)
                for rank in range(2)
            ]
            for rank in range(2):
                store = _store(router, experts, range(2))
                stores.append(store)
                moe = ParallelMoE(
                    store,
                    spec,
                    world_size=2,
                    rank=rank,
                    collective=clients[rank],
                )
                trainers.append(
                    MoEParallelTrainer(moe, SGD(store.arrays(), lr=0.1))
                )

            def run(rank):
                for tokens, targets in data[rank]:
                    trainers[rank].step(tokens, targets)

            _parallel([lambda rank=rank: run(rank) for rank in range(2)])
        finally:
            for client in clients:
                client.close()
            relay.close()

        # 两 rank 都持全部专家（副本），同步后参数应逐位一致
        for name in stores[0].names:
            np.testing.assert_allclose(
                stores[0][name], stores[1][name], rtol=1e-6, atol=1e-6, err_msg=name
            )


class TestRejects(unittest.TestCase):
    def _store_and_spec(self):
        spec = ExpertParallelSpec(d_model=3, d_ff=4, experts=3, top_k=2)
        router, experts = _params(spec, seed=5)
        return _store(router, experts, range(3)), spec

    def test_optimizer_must_match_parameters(self):
        store, spec = self._store_and_spec()
        moe = ParallelMoE(store, spec)
        wrong = SGD({"w_router": store["w_router"]}, lr=0.1)
        with self.assertRaises(ValueError):
            MoEParallelTrainer(moe, wrong)

    def test_schedule_must_have_lr_at(self):
        store, spec = self._store_and_spec()
        moe = ParallelMoE(store, spec)
        with self.assertRaises(TypeError):
            MoEParallelTrainer(moe, SGD(store.arrays(), 0.1), schedule=object())

    def test_multi_rank_needs_all_reduce(self):
        spec = ExpertParallelSpec(d_model=3, d_ff=4, experts=4, top_k=2)
        router, experts = _params(spec, seed=5)
        store = _store(router, experts, range(2))
        moe = ParallelMoE(
            store, spec, world_size=2, rank=0, collective=_AllToAllOnly()
        )
        with self.assertRaises(ValueError):
            MoEParallelTrainer(moe, SGD(store.arrays(), 0.1))

    def test_bad_batch_shape(self):
        store, spec = self._store_and_spec()
        moe = ParallelMoE(store, spec)
        trainer = MoEParallelTrainer(moe, SGD(store.arrays(), 0.1))
        with self.assertRaises(TypeError):
            trainer.run([123])
        with self.assertRaises(KeyError):
            trainer.run([{"x": np.zeros((2, 3), np.float32)}])


if __name__ == "__main__":
    unittest.main()
