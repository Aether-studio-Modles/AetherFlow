"""主机态 DDP + 真实 NCCL 的端到端测试（需要 NCCL 与至少两张卡）。

两 rank 各跑两步，参数应完全一致（归约后同步）。反向分桶重叠
（``overlap=True``）也在这条路径上验证。没有 NCCL / 卡数不够时整组跳过。
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from aetherflow.train import nccl


def _gpu_count() -> int:
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount())
    except Exception:  # noqa: BLE001
        return 0


_GUARD = nccl.available() and _gpu_count() >= 2


@unittest.skipUnless(_GUARD, "需要 NCCL 与至少两张卡")
class TestHostDdpOverNccl(unittest.TestCase):
    def test_two_ranks_agree(self):
        worker = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_ddp_nccl_worker.py"
        )
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ)
            env.update(
                {
                    "AF_MASTER_ADDR": "127.0.0.1",
                    "AF_MASTER_PORT": str(port),
                    "AF_WORLD_SIZE": "2",
                    "AF_OUT": folder,
                }
            )
            procs = []
            try:
                for rank in range(2):
                    child = dict(env)
                    child["AF_RANK"] = str(rank)
                    procs.append(
                        subprocess.Popen(
                            [sys.executable, worker],
                            env=child,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                        )
                    )
                codes = [proc.wait(timeout=180) for proc in procs]
                outputs = [
                    proc.stdout.read().decode() + proc.stderr.read().decode()
                    for proc in procs
                ]
            finally:
                for proc in procs:
                    if proc.poll() is None:
                        proc.kill()
                    for pipe in (proc.stdout, proc.stderr):
                        if pipe is not None:
                            pipe.close()
            self.assertEqual(codes, [0, 0], outputs)
            values = [
                np.load(os.path.join(folder, f"rank{rank}.npy"))
                for rank in range(2)
            ]
            np.testing.assert_array_equal(values[0], values[1])


if __name__ == "__main__":
    unittest.main()
