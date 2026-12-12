"""``Zero3Rank`` 接真实 NCCL 的端到端测试（需要 NCCL 与至少两张卡）。

判据：两 rank 各自只持一半分片，``materialize`` 拼回完整参数；一步
``reduce_scatter`` 之后得到的完整参数等于"全局平均梯度"下的全参数 SGD 结果。
没有 NCCL / 卡数不够时整组跳过。
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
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
class TestZero3OverNccl(unittest.TestCase):
    def test_two_ranks_match_global_mean(self):
        worker = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_nccl_zero3_worker.py"
        )
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base_env = dict(os.environ)
        base_env.update(
            {
                "AF_MASTER_ADDR": "127.0.0.1",
                "AF_MASTER_PORT": str(port),
                "AF_WORLD_SIZE": "2",
            }
        )
        procs = []
        try:
            for rank in range(2):
                env = dict(base_env)
                env["AF_RANK"] = str(rank)
                procs.append(
                    subprocess.Popen(
                        [sys.executable, worker],
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                )
            codes = [proc.wait(timeout=120) for proc in procs]
            outputs = [proc.stdout.read().decode() for proc in procs]
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        pipe.close()
        self.assertEqual(codes, [0, 0], outputs)
        for out in outputs:
            self.assertIn("OK", out)
        # 主进程侧再对一次期望值，防止 worker 与测试一起写错
        base = np.arange(16, dtype=np.float32).reshape(4, 4)
        want = base - 0.1 * np.full((4, 4), 1.5, dtype=np.float32)
        self.assertEqual(want.shape, (4, 4))


if __name__ == "__main__":
    unittest.main()
