"""子进程 worker：主机态 DDP + 真实 NCCL 的一步（含分桶反向重叠）。"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aetherflow.backends.cuda import CudaBackend  # noqa: E402
from aetherflow.train import DistributedDataParallel, SGD, Trainer  # noqa: E402
from aetherflow.train import distributed, nccl  # noqa: E402
from aetherflow.train.zero import NcclHostCollective  # noqa: E402
from tests.test_ddp import _linear_batch, _linear_graph, _linear_store  # noqa: E402


def main() -> None:
    rank = int(os.environ["AF_RANK"])
    world = int(os.environ["AF_WORLD_SIZE"])
    host = os.environ["AF_MASTER_ADDR"]
    port = int(os.environ["AF_MASTER_PORT"])

    import cupy as cp

    cp.cuda.Device(rank).use()
    if rank == 0:
        uid = nccl.unique_id()
        server = distributed.UniqueIdServer(world, host=host, port=port, timeout=60)
        server.serve(uid.to_bytes())
        comm = nccl.init_rank(uid, rank, world)
    else:
        payload = distributed.fetch_unique_id(host, port, rank, timeout=60)
        comm = nccl.init_rank(nccl.NcclUniqueId.from_bytes(payload), rank, world)

    collective = NcclHostCollective(comm)
    store = _linear_store()
    trainer = Trainer(
        _linear_graph(4),
        store,
        SGD(store.arrays(), lr=0.1),
        backend=CudaBackend(),
        device_state=False,
        rng_rank=rank,
        rng_world_size=world,
    )
    ddp = DistributedDataParallel(
        trainer, collective, bucket_bytes=128, threads=1, overlap=True
    )
    batch = _linear_batch(8)
    for _ in range(2):
        ddp.step(batch)

    out = os.path.join(os.environ["AF_OUT"], f"rank{rank}.npy")
    np.save(out, np.asarray(store["w"]).ravel())
    print("OK", flush=True)


if __name__ == "__main__":
    main()
