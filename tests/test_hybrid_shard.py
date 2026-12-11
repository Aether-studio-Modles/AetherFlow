"""``GroupCollective`` 与 ``HybridShardRank`` 的验收测试。

判据：

1. 组视图的 ``all_gather`` / ``reduce_scatter`` 只在自己组的成员之间取数，
   与手算的全局平均口径一致；
2. HSDP 四 rank（2 副本 × 2 分片）在"四份不同梯度"下更新后的完整参数，等于
   ``params - lr * mean(grads)``；
3. 同 ``shard_id`` 的两个副本更新后逐位相同；
4. 非法 world / shard 组合、越界 rank、缺方法都有显式拒绝。
"""

from __future__ import annotations

import threading
import unittest

import numpy as np

from aetherflow.train import (
    GroupCollective,
    HybridShardRank,
    LoopbackWorld,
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


def _params():
    rng = np.random.default_rng(0)
    return {
        "w": rng.standard_normal((3, 4)).astype(np.float32),
        "b": rng.standard_normal(4).astype(np.float32),
    }


class TestGroupCollective(unittest.TestCase):
    def test_all_gather_takes_only_group_members(self):
        world = LoopbackWorld(4)
        out = [None] * 4

        def run(rank):
            members = [0, 2] if rank % 2 == 0 else [1, 3]
            group = GroupCollective(world.collective(rank), members, rank)
            recv = np.empty(2, dtype=np.int64)
            group.all_gather(np.asarray([rank + 1], dtype=np.int64), recv)
            out[rank] = recv.copy()

        _parallel([lambda rank=rank: run(rank) for rank in range(4)])
        np.testing.assert_array_equal(out[0], [1, 3])
        np.testing.assert_array_equal(out[2], [1, 3])
        np.testing.assert_array_equal(out[1], [2, 4])
        np.testing.assert_array_equal(out[3], [2, 4])

    def test_reduce_scatter_uses_global_average(self):
        world = LoopbackWorld(4)
        out = [None] * 4

        def run(rank):
            members = [0, 2] if rank % 2 == 0 else [1, 3]
            group = GroupCollective(world.collective(rank), members, rank)
            send = np.asarray([rank, rank + 100], dtype=np.float32)
            recv = np.empty(1, dtype=np.float32)
            group.reduce_scatter(send, recv)
            out[rank] = recv.copy()

        _parallel([lambda rank=rank: run(rank) for rank in range(4)])
        # 段 0 的全局和是 0+1+2+3=6，段 1 是 100+101+102+103=406；
        # 组视图口径是"全局和 × 组大小/全局大小" = ×0.5。
        # 组 [0,2]：rank 0 取段 0 → 3.0；rank 2 取段 1 → 203.0
        self.assertAlmostEqual(float(out[0][0]), 3.0, places=6)
        self.assertAlmostEqual(float(out[2][0]), 203.0, places=6)

    def test_rejects_bad_arguments(self):
        world = LoopbackWorld(4)
        base = world.collective(0)
        with self.assertRaises(ValueError):
            GroupCollective(base, [1, 2], 0)
        with self.assertRaises(ValueError):
            GroupCollective(base, [0, 4], 0)
        with self.assertRaises(ValueError):
            GroupCollective(base, [], 0)
        with self.assertRaises(TypeError):
            GroupCollective(object(), [0], 0)


class TestHybridShard(unittest.TestCase):
    def test_materialize_restores_full_params(self):
        world = LoopbackWorld(4)
        params = _params()
        results = [None] * 4

        def run(rank):
            shard = HybridShardRank(
                params,
                lambda table: SGD(table, lr=0.1),
                rank=rank,
                world_size=4,
                shard_size=2,
                collective=world.collective(rank),
            )
            results[rank] = {k: v.copy() for k, v in shard.materialize().items()}

        _parallel([lambda rank=rank: run(rank) for rank in range(4)])
        for rank in range(4):
            np.testing.assert_array_equal(results[rank]["w"], params["w"])
            np.testing.assert_array_equal(results[rank]["b"], params["b"])

    def test_step_matches_global_mean_gradient(self):
        world = LoopbackWorld(4)
        params = _params()
        grads = [
            {
                "w": np.full((3, 4), float(rank + 1), dtype=np.float32),
                "b": np.full(4, float(rank + 1), dtype=np.float32),
            }
            for rank in range(4)
        ]
        lr = 0.1
        results = [None] * 4

        def run(rank):
            shard = HybridShardRank(
                params,
                lambda table: SGD(table, lr=lr),
                rank=rank,
                world_size=4,
                shard_size=2,
                collective=world.collective(rank),
            )
            shard.step(grads[rank])
            results[rank] = {k: v.copy() for k, v in shard.materialize().items()}

        _parallel([lambda rank=rank: run(rank) for rank in range(4)])
        mean_w = np.mean([g["w"] for g in grads], axis=0)
        mean_b = np.mean([g["b"] for g in grads], axis=0)
        expected_w = params["w"] - lr * mean_w
        expected_b = params["b"] - lr * mean_b
        for rank in range(4):
            np.testing.assert_allclose(results[rank]["w"], expected_w, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(results[rank]["b"], expected_b, rtol=1e-6, atol=1e-7)
        # 同 shard_id 的两个副本逐位相同
        np.testing.assert_array_equal(results[0]["w"], results[2]["w"])
        np.testing.assert_array_equal(results[1]["w"], results[3]["w"])

    def test_rejects_bad_layout(self):
        world = LoopbackWorld(4)
        params = _params()
        base = world.collective(0)
        with self.assertRaises(ValueError):
            HybridShardRank(
                params,
                lambda table: SGD(table, lr=0.1),
                rank=0,
                world_size=4,
                shard_size=3,
                collective=base,
            )
        with self.assertRaises(ValueError):
            HybridShardRank(
                params,
                lambda table: SGD(table, lr=0.1),
                rank=4,
                world_size=4,
                shard_size=2,
                collective=base,
            )
        with self.assertRaises(TypeError):
            HybridShardRank(
                params,
                lambda table: SGD(table, lr=0.1),
                rank=0,
                world_size=4,
                shard_size=2.0,
                collective=base,
            )


if __name__ == "__main__":
    unittest.main()
