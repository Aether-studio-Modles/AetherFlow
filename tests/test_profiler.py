"""``SamplingProfiler`` 的验收测试。

判据：忙循环期间能采到样本、叶子函数出现在报告里、占比合计为 1；过滤器能把
不匹配的路径全部滤掉；重复 start / 未 start 就 stop 有明确拒绝面。
"""

from __future__ import annotations

import time
import unittest

from aetherflow.runtime import SamplingProfiler


def _busy(seconds: float) -> int:
    end = time.monotonic() + seconds
    total = 0
    while time.monotonic() < end:
        total += 1
    return total


class TestSamplingProfiler(unittest.TestCase):
    def test_catches_busy_function(self):
        profiler = SamplingProfiler(interval=0.001)
        profiler.start()
        _busy(0.2)
        elapsed = profiler.stop()
        self.assertGreater(elapsed, 0.1)
        self.assertGreater(profiler.samples, 0)
        report = profiler.report()
        self.assertTrue(
            any("_busy" in name for name, _, _ in report), report
        )
        total_ratio = sum(ratio for _, _, ratio in report)
        self.assertAlmostEqual(total_ratio, 1.0, places=6)

    def test_stacks_keep_full_chain(self):
        profiler = SamplingProfiler(interval=0.001)
        profiler.start()
        _busy(0.05)
        profiler.stop()
        stacks = profiler.stacks(top=5)
        self.assertTrue(any("_busy" in name for name, _, _ in stacks), stacks)

    def test_filter_excludes_everything(self):
        profiler = SamplingProfiler(
            interval=0.001, filter_prefix=("definitely-not-in-any-path",)
        )
        profiler.start()
        _busy(0.05)
        profiler.stop()
        self.assertEqual(profiler.report(), [])
        self.assertEqual(profiler.samples, 0)

    def test_restart_and_double_start(self):
        profiler = SamplingProfiler(interval=0.01)
        with self.assertRaises(RuntimeError):
            profiler.stop()
        profiler.start()
        with self.assertRaises(RuntimeError):
            profiler.start()
        profiler.stop()
        profiler.start()
        profiler.stop()

    def test_context_manager(self):
        with SamplingProfiler(interval=0.001) as profiler:
            _busy(0.05)
        self.assertGreater(profiler.samples, 0)

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            SamplingProfiler(interval=0.0)
        with self.assertRaises(ValueError):
            SamplingProfiler(interval=2.0)
        with self.assertRaises(ValueError):
            SamplingProfiler(max_depth=0)
        profiler = SamplingProfiler(interval=0.01)
        with self.assertRaises(ValueError):
            profiler.report(top=0)


if __name__ == "__main__":
    unittest.main()
