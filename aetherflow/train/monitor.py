"""训练日志回调：平滑损失、吞吐、剩余时间与 JSONL 落盘。

``Trainer.run(..., on_step=monitor)`` 每步会回调 ``(step, loss)``。这一层的
职责只有"把这一步的观测变成一条可读的日志与一行可机读的记录"，不碰训练状态：

- **EMA 平滑**：单步损失抖动大（尤其是换批边界），看单个点会误判。默认
  ``beta=0.9`` 的指数滑动平均保留趋势、抹掉抖动。
- **吞吐**：只有调用方知道一步吃了多少 token（``tokens_per_step``）；
  不知道就不打印吞吐，不用"按 batch_size 猜"——猜出来的数字比没有更糟。
- **ETA**：按本次运行的平均每步耗时推算，只在给了 ``total_steps`` 时输出。
  用墙钟而不是 CPU 时间：这里关心的是"还要等多久"。
- **JSONL**：每条日志同时是一行 JSON，便于事后画曲线。写文件用追加 +
  逐条 flush，进程被 kill 时最多丢掉最后一条。

``clock`` 可注入：测试里用一个自增的假时钟，不必真的等待。
"""

from __future__ import annotations

import json
import sys
import time
from typing import Callable, Dict, List, Optional, TextIO

__all__ = ["TrainingMonitor"]


def _fmt_seconds(value: Optional[float]) -> str:
    if value is None:
        return "-"
    if value < 60:
        return f"{value:.1f}s"
    minutes, seconds = divmod(value, 60)
    if minutes < 60:
        return f"{int(minutes)}m{seconds:04.1f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h{minutes:02d}m"


def _fmt_rate(value: Optional[float]) -> str:
    if value is None:
        return "-"
    if value < 1e3:
        return f"{value:.1f}"
    if value < 1e6:
        return f"{value / 1e3:.1f}k"
    return f"{value / 1e6:.1f}M"


class TrainingMonitor:
    """可调用对象：``monitor(step, loss)``，与 ``Trainer.run`` 的回调用法一致。

    参数：

    - ``tokens_per_step``：一步训练的 token 数；``None`` 表示不统计吞吐。
    - ``total_steps``：整次训练的总步数；给出时才输出 ETA。
    - ``log_every``：每多少步打一条日志（至少 1）。
    - ``beta``：损失 EMA 的保留系数，``0`` 表示不平滑（等于原始损失）。
    - ``path``：JSONL 输出路径；``None`` 只打印。
    - ``stream``：打印目标，默认 ``sys.stdout``。
    - ``clock``：单调时钟，默认 ``time.perf_counter``；测试注入假时钟。

    ``step`` 按 ``Trainer.run`` 的约定是 **0 起**的全局步号；日志里打印的
    "step" 是同一个编号加 1（人读的进度从 1 开始），JSONL 里两者都有。
    """

    def __init__(
        self,
        *,
        tokens_per_step: Optional[int] = None,
        total_steps: Optional[int] = None,
        log_every: int = 10,
        beta: float = 0.9,
        path=None,
        stream: Optional[TextIO] = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if log_every < 1:
            raise ValueError(f"log_every 必须为正，得到 {log_every}")
        if not 0.0 <= float(beta) < 1.0:
            raise ValueError(f"beta 必须落在 [0, 1)，得到 {beta}")
        if tokens_per_step is not None and int(tokens_per_step) <= 0:
            raise ValueError(f"tokens_per_step 必须为正，得到 {tokens_per_step}")
        if total_steps is not None and int(total_steps) < 1:
            raise ValueError(f"total_steps 至少为 1，得到 {total_steps}")

        self.tokens_per_step = None if tokens_per_step is None else int(tokens_per_step)
        self.total_steps = None if total_steps is None else int(total_steps)
        self.log_every = int(log_every)
        self.beta = float(beta)
        self.path = path
        self.stream = stream
        self.clock = clock

        self.records: List[Dict[str, object]] = []
        self._steps = 0
        self._ema: Optional[float] = None
        self._last: Optional[float] = None
        self._best = float("inf")
        self._start: Optional[float] = None
        self._interval_start: Optional[float] = None
        self._interval_tokens = 0
        self._total_tokens = 0

    # -- 回调 ---------------------------------------------------------

    def __call__(self, step: int, loss: float) -> None:
        loss = float(loss)
        now = float(self.clock())
        if self._start is None:
            self._start = now
            self._interval_start = now
        self._steps += 1
        self._last = loss
        self._best = min(self._best, loss)
        self._ema = loss if self._ema is None else self.beta * self._ema + (1 - self.beta) * loss
        if self.tokens_per_step is not None:
            self._interval_tokens += self.tokens_per_step
            self._total_tokens += self.tokens_per_step

        done = int(step) + 1
        due = done % self.log_every == 0 or (
            self.total_steps is not None and done >= self.total_steps
        )
        if not due:
            return

        elapsed = now - float(self._start)
        interval = max(now - float(self._interval_start), 0.0)
        # 区间为 0 时不给吞吐：除以 1e-12 会打印出 1e13 tok/s 这种噪声，
        # 宁可不显示也不要一个假数字。
        rate = None
        if self.tokens_per_step is not None and interval > 0.0:
            rate = self._interval_tokens / interval
        avg_rate = None
        if self.tokens_per_step is not None and elapsed > 0.0:
            avg_rate = self._total_tokens / elapsed
        eta = None
        if self.total_steps is not None:
            eta = max(0.0, (self.total_steps - done) * elapsed / max(self._steps, 1))
        record: Dict[str, object] = {
            "step": done,
            "step_index": int(step),
            "loss": loss,
            "ema": float(self._ema),
            "best": float(self._best),
            "elapsed_s": elapsed,
            "eta_s": eta,
            "tokens": self._total_tokens if self.tokens_per_step is not None else None,
            "tokens_per_sec": rate,
            "avg_tokens_per_sec": avg_rate,
        }
        self.records.append(record)
        self._emit(record)
        self._interval_start = now
        self._interval_tokens = 0

    # -- 输出 ---------------------------------------------------------

    def _emit(self, record: Dict[str, object]) -> None:
        target = self.stream if self.stream is not None else sys.stdout
        parts = [
            f"step {record['step']}",
            f"loss {record['loss']:.4f}",
            f"ema {record['ema']:.4f}",
        ]
        if record["tokens_per_sec"] is not None:
            parts.append(
                f"{_fmt_rate(record['tokens_per_sec'])} tok/s "
                f"(avg {_fmt_rate(record['avg_tokens_per_sec'])})"
            )
        parts.append(f"elapsed {_fmt_seconds(record['elapsed_s'])}")
        if record["eta_s"] is not None:
            parts.append(f"eta {_fmt_seconds(record['eta_s'])}")
        target.write("  ".join(parts) + "\n")
        target.flush()

        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()

    # -- 汇总 ---------------------------------------------------------

    def summary(self) -> Dict[str, object]:
        """整次运行到目前为止的汇总（不触发日志）。"""
        elapsed = 0.0
        if self._start is not None:
            elapsed = float(self.clock()) - float(self._start)
        return {
            "steps": self._steps,
            "last_loss": self._last,
            "ema_loss": self._ema,
            "best_loss": None if self._steps == 0 else float(self._best),
            "tokens": self._total_tokens if self.tokens_per_step is not None else None,
            "elapsed_s": elapsed,
            "tokens_per_sec": (
                None
                if self.tokens_per_step is None or elapsed <= 0.0
                else self._total_tokens / elapsed
            ),
        }

    def __repr__(self) -> str:
        return (
            f"TrainingMonitor(steps={self._steps}, ema={self._ema}, "
            f"log_every={self.log_every}, path={self.path!r})"
        )
