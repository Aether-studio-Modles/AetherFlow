"""NCCL 集合通信与 P2P 带宽基准（两进程各占一卡）。

用法（在有两张 NVIDIA 卡、装好 cupy 与 NCCL 的机器上）::

    AF_MASTER_ADDR=127.0.0.1 AF_MASTER_PORT=29500 AF_WORLD_SIZE=2 \\
        python3 benchmarks/nccl_bench.py

输出每个 rank 的 ``all_reduce`` / ``all_gather`` / ``reduce_scatter`` / P2P
``send+recv`` 的时延与有效带宽。带宽按"搬运字节数 / 时间"计：``all_reduce``
算 2 倍（发送 + 广播），``all_gather``/``reduce_scatter`` 按总字节，P2P 按
发送字节。数字只反映本机链路（PCIe 还是 NVLink 看 ``nvidia-smi topo -m``）。
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aetherflow.train.zero import NcclDeviceCollective  # noqa: E402

SIZES_MB = (4, 16, 64)
ITERS = 20
WARMUP = 3


def _bench(label: str, call, moved_bytes: int) -> float:
    for _ in range(WARMUP):
        call()
    start = time.perf_counter()
    for _ in range(ITERS):
        call()
    elapsed = (time.perf_counter() - start) / ITERS
    print(
        f"{label:<28} {elapsed * 1e3:8.3f} ms  "
        f"{moved_bytes / elapsed / 1e9:7.1f} GB/s",
        flush=True,
    )
    return elapsed


def main() -> None:
    coll = NcclDeviceCollective.from_env()
    import cupy as cp

    cp.cuda.Device(coll.device).use()
    rank, world = coll.rank, coll.world_size
    print(f"rank {rank}/{world} device {coll.device}", flush=True)

    for mb in SIZES_MB:
        n = mb * 1024 * 1024 // 4  # float32 元素数
        base = cp.zeros(n, dtype=cp.float32)
        coll.all_reduce(base)  # 触发 NCCL 建连
        coll.synchronize()
        print(f"--- {mb} MB / rank", flush=True)

        _bench("all_reduce", lambda: coll.all_reduce(base), 2 * base.nbytes)
        full = cp.empty(n * world, dtype=cp.float32)
        _bench(
            "all_gather", lambda: coll.all_gather(base, full), full.nbytes
        )
        scaled = cp.empty(n // world, dtype=cp.float32)
        _bench(
            "reduce_scatter",
            lambda: coll.reduce_scatter(base, scaled),
            base.nbytes,
        )
        if world > 1:
            peer = 1 - rank
            recv = cp.empty_like(base)

            def exchange() -> None:
                with coll.comm.group():
                    coll.send(base, dst=peer)
                    coll.recv(recv, src=peer, sync=False)
                coll.synchronize()

            _bench("p2p send+recv", exchange, base.nbytes)


if __name__ == "__main__":
    main()
