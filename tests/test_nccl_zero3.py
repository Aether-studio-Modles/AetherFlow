"""``Zero3Rank`` 接真实 NCCL 的端到端测试（需要 NCCL 与至少两张卡）。

判据：两 rank 各自只持一半分片，``materialize`` 拼回完整参数；一步
``reduce_scatter`` 之后得到的完整参数等于"全局平均梯度"下的全参数 SGD 结果。
``AF_ZERO3_DEVICE=1`` 的用例把参数放显存，验证设备常驻路径。
没有 NCCL / 卡数不够时整组跳过。
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import unittest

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
    def _run_workers(self, extra_env, world_size=2):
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
                "AF_WORLD_SIZE": str(world_size),
            }
        )
        base_env.update(extra_env)
        procs = []
        try:
            for rank in range(world_size):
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
        self.assertEqual(codes, [0] * world_size, outputs)
        for out in outputs:
            self.assertIn("OK", out)
        return outputs

    def test_two_ranks_match_global_mean(self):
        self._run_workers({})

    def test_device_resident(self):
        self._run_workers({"AF_ZERO3_DEVICE": "1"})

    def test_hsdp_device(self):
        self._run_workers({"AF_ZERO3_DEVICE": "1", "AF_ZERO3_HSDP": "1"})

    def test_device_save_load(self):
        self._run_workers({"AF_ZERO3_DEVICE": "1", "AF_ZERO3_RESUME": "1"})

    def test_hsdp_four_ranks(self):
        """world=4、每卡 2 进程：两个 2-rank 分片组 + 组间梯度同步。

        NCCL 2.32 默认禁止多个 rank 共用同一张卡，必须显式打开
        ``NCCL_MULTI_RANK_GPU_ENABLE``。
        """
        self._run_workers(
            {
                "AF_ZERO3_DEVICE": "1",
                "AF_ZERO3_RANKS4": "1",
                "NCCL_MULTI_RANK_GPU_ENABLE": "1",
            },
            world_size=4,
        )


if __name__ == "__main__":
    unittest.main()
