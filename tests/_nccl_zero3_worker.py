"""子进程 worker：一个 rank 用真实 NCCL 跑 ``Zero3Rank`` / ``HybridShardRank`` 的一步。

- ``AF_ZERO3_DEVICE=1``：参数放显存（cupy），走设备常驻路径；
- ``AF_ZERO3_HSDP=1``：用 ``HybridShardRank``（shard_size = world，等价一组）；
- ``AF_ZERO3_RANKS4=1``：world=4、每卡 2 进程（``device=rank % 2``），
  ``HybridShardRank(shard_size=2)`` 验证 2+2 分组与组间同步。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aetherflow.train import SGD  # noqa: E402
from aetherflow.train._arrays import to_host  # noqa: E402
from aetherflow.train.zero import NcclDeviceCollective  # noqa: E402
from aetherflow.train.zero3 import Zero3Rank  # noqa: E402


def main() -> None:
    env_rank = int(os.environ["AF_RANK"])
    ranks4 = os.environ.get("AF_ZERO3_RANKS4") == "1"
    coll = NcclDeviceCollective.from_env(
        device=env_rank % 2 if ranks4 else None
    )
    rank, world = coll.rank, coll.world_size
    if os.environ.get("AF_ZERO3_DEVICE") == "1":
        import cupy as cp

        cp.cuda.Device(coll.device).use()
        xp = cp
    else:
        xp = np

    base = xp.arange(16, dtype=xp.float32).reshape(4, 4)
    factory = lambda table: SGD(table, lr=0.1)  # noqa: E731
    hsdp = os.environ.get("AF_ZERO3_HSDP") == "1" or ranks4
    if hsdp:
        from aetherflow.train.hybrid_shard import HybridShardRank

        zero = HybridShardRank(
            {"w": base},
            factory,
            rank=rank,
            world_size=world,
            shard_size=2 if ranks4 else world,
            collective=coll,
        )
    else:
        zero = Zero3Rank(
            {"w": base},
            factory,
            rank=rank,
            world_size=world,
            collective=coll,
        )

    np.testing.assert_array_equal(
        to_host(zero.materialize()["w"]), np.arange(16, dtype=np.float32).reshape(4, 4)
    )

    if os.environ.get("AF_ZERO3_RESUME") == "1":
        saved = zero.shard_state()
        zero.step({"w": xp.full((4, 4), float(rank + 1), dtype=xp.float32)})
        zero.load_state(saved)
        np.testing.assert_array_equal(
            to_host(zero.materialize()["w"]),
            np.arange(16, dtype=np.float32).reshape(4, 4),
        )
        print("OK", flush=True)
        return

    zero.step({"w": xp.full((4, 4), float(rank + 1), dtype=xp.float32)})
    # 全局平均梯度 = 所有 rank 的 (rank+1) 平均
    mean_grad = sum(rank + 1 for rank in range(world)) / world
    want = np.arange(16, dtype=np.float32).reshape(4, 4) - 0.1 * np.full(
        (4, 4), mean_grad, dtype=np.float32
    )
    np.testing.assert_allclose(
        to_host(zero.materialize()["w"]), want, rtol=1e-5, atol=1e-6
    )
    print("OK", flush=True)


if __name__ == "__main__":
    main()
