"""采样 profiler：隔一段时间抓一次主线程调用栈，统计热点函数。

仓库已有的遥测（``runtime/telemetry.py``）是**事后**的：一次执行结束后给出
整图 wall、逐节点派发耗时。它回答"哪一步慢"，但回答不了"慢的那一步内部卡在
哪个函数"。这里补的是**运行中**的视角：后台线程每 ``interval`` 秒用
``sys._current_frames()`` 抓一次目标线程的栈，按叶子帧累计样本，最后给出
"哪个函数占了多少样本"。

    with SamplingProfiler(interval=0.001) as prof:
        train_one_epoch()
    for name, count, ratio in prof.report(top=15):
        print(f"{ratio:6.2%}  {count:5d}  {name}")

**为什么是采样而不是插桩。** 插桩（``sys.settrace``）要逐行回调，开销通常是
数量的；对"训练一轮要几秒"的场景，采样 1 ms 一次的开销可以忽略，而且不会
改变被测代码的执行路径（不触发额外的 ``__getattribute__``、不干扰生成器）。
代价是只能看到"栈上恰好出现了什么"，短命函数可能整轮都采不到——这是采样
profiler 的固有边界，不是缺陷。

**线程安全。** 采样在后台线程里写 ``Counter``，主线程在 ``stop()`` 之后读；
``stop`` 会 ``join``，所以读的时候写者已经退出，不需要额外的锁。``start``
之后、``stop`` 之前读 ``report`` 只保证"看到了当时的近似值"。

**边界。**
- 只抓**一个线程**（``start`` 调用者的线程）。主机态训练是单线程执行器，
  抓主线程就够；多线程数据加载要分别抓。
- 不是火焰图：``report`` 按叶子帧聚合，``stacks`` 属性保留完整栈样本，
  要画火焰图可以自己按 ``" <- "`` 拆分。
- 采样期间 ``sys._current_frames()`` 本身有开销，``interval`` 不要低于 0.5 ms。
"""

from __future__ import annotations

import sys
import threading
import time
from collections import Counter
from typing import Iterable, List, Optional, Tuple

__all__ = ["SamplingProfiler"]


def _shorten(path: str) -> str:
    """把绝对路径压成"最后两段"，报告里可读即可。"""
    parts = path.replace("\\", "/").split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 else path


class SamplingProfiler:
    """周期性抓栈的采样 profiler。

    ``filter_prefix`` 给出时只统计"栈里至少有一帧的路径包含任一前缀"的样本
    （例如只看 ``aetherflow/`` 下的代码，把 numpy / 标准库的噪声滤掉）。
    ``max_depth`` 限制每个样本记录的栈深，避免长回调链把内存撑大。
    """

    def __init__(
        self,
        interval: float = 0.005,
        *,
        filter_prefix: Iterable[str] = (),
        max_depth: int = 12,
    ) -> None:
        if not 0.0 < float(interval) <= 1.0:
            raise ValueError(f"interval 必须落在 (0, 1] 秒内，得到 {interval!r}")
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
            raise ValueError(f"max_depth 必须是正整数，得到 {max_depth!r}")
        self.interval = float(interval)
        self.max_depth = max_depth
        self._filter: Tuple[str, ...] = tuple(filter_prefix)
        self._leaves: Counter = Counter()
        self._stacks: Counter = Counter()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._target: Optional[int] = None
        self._started_at: Optional[float] = None
        self._stopped_at: Optional[float] = None
        self._samples = 0

    # -- 生命周期 -----------------------------------------------------

    def start(self) -> "SamplingProfiler":
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("profiler 已经在运行；先 stop() 再 start()")
        self._leaves.clear()
        self._stacks.clear()
        self._samples = 0
        self._target = threading.get_ident()
        self._started_at = time.monotonic()
        self._stopped_at = None
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="aetherflow-sampling-profiler", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> float:
        """停止采样并返回运行时长（秒）。"""
        if self._thread is None:
            raise RuntimeError("profiler 尚未 start()")
        if self._thread.is_alive():
            self._stop.set()
            self._thread.join()
        self._thread = None
        self._stopped_at = time.monotonic()
        if self._started_at is None:
            return 0.0
        return self._stopped_at - self._started_at

    def __enter__(self) -> "SamplingProfiler":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # -- 采样循环 -----------------------------------------------------

    def _loop(self) -> None:
        assert self._target is not None
        while not self._stop.wait(self.interval):
            frame = sys._current_frames().get(self._target)
            if frame is None:
                continue
            stack: List[Tuple[str, str, int]] = []
            depth = 0
            while frame is not None and depth < self.max_depth:
                code = frame.f_code
                stack.append((code.co_filename, code.co_name, frame.f_lineno))
                frame = frame.f_back
                depth += 1
            if not stack:
                continue
            stack.reverse()
            if self._filter and not any(
                prefix in frame[0] for frame in stack for prefix in self._filter
            ):
                continue
            filename, function, lineno = stack[-1]
            self._leaves[f"{function} ({_shorten(filename)}:{lineno})"] += 1
            self._stacks[" <- ".join(frame[1] for frame in stack)] += 1
            self._samples += 1

    # -- 报告 ---------------------------------------------------------

    @property
    def samples(self) -> int:
        return self._samples

    @property
    def elapsed(self) -> float:
        if self._started_at is None:
            return 0.0
        end = self._stopped_at if self._stopped_at is not None else time.monotonic()
        return end - self._started_at

    def report(self, top: int = 20) -> List[Tuple[str, int, float]]:
        """返回 ``[(名字, 样本数, 占比)]``，按样本数降序。"""
        if isinstance(top, bool) or not isinstance(top, int) or top < 1:
            raise ValueError(f"top 必须是正整数，得到 {top!r}")
        total = max(self._samples, 1)
        return [
            (name, count, count / total)
            for name, count in self._leaves.most_common(top)
        ]

    def stacks(self, top: int = 10) -> List[Tuple[str, int, float]]:
        """返回完整调用栈的样本分布（``"a <- b <- c"`` 形式）。"""
        total = max(self._samples, 1)
        return [
            (name, count, count / total)
            for name, count in self._stacks.most_common(top)
        ]
