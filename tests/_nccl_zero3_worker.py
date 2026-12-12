"""子进程 worker：一个 rank 用真实 NCCL 跑 ``Zero3Rank`` 的一步。"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aetherflow.train import SGD  # noqa: E402
from aetherflow.train.zero import NcclDeviceCollective  # noqa: E402
from aetherflow.train.zero3 import Zero3Rank  # noqa: E402


def main() -> None:
    coll = NcclDeviceCollective.from_env()
    rank, world = coll.rank, coll.world_size
    base = np.arange(16, dtype=np.float32).reshape(4, 4)

    zero = Zero3Rank(
        {"w": base},
        lambda table: SGD(table, lr=0.1),
        rank=rank,
        world_size=world,
        collective=coll,
    )
    np.testing.assert_array_equal(zero.materialize()["w"], base)

    zero.step({"w": np.full((4, 4), float(rank + 1), dtype=np.float32)})
    want = base - 0.1 * np.full((4, 4), (world + 1) / 2, dtype=np.float32)
    np.testing.assert_allclose(
        zero.materialize()["w"], want, rtol=1e-5, atol=1e-6
    )
    print("OK", flush=True)


if __name__ == "__main__":
    main()
