"""学习率调度：只回答"第几步该用多大学习率"，不碰参数、不持有优化器。

为什么做成无状态的纯函数 ``lr_at(step)``，而不是 PyTorch 那种
``scheduler.step()`` 自增计数：

1. **续训不走样。** 唯一需要存档的步数是 ``optimizer.step_count``（5.27 已经存了）。
   调度器自己再维护一份计数，就多了一份可能与优化器分叉的状态；分叉时学习率
   会悄悄偏移，而损失曲线看起来只是"没那么好"。
2. **梯度累积时定义清楚。** 累积窗口内走了 N 次反向但只更新一次参数，
   "第几步"必须指优化器真实更新的次数，不能是微批次数。纯函数让调用方
   明确地传 ``optimizer.step_count``。
3. **可组合。** warmup 是"前 K 步换一条曲线"，用组合器表达比给每个调度器
   都加一个 ``warmup_steps`` 参数更不容易写错。

所有调度器都保证 ``lr_at`` 单调不增（warmup 与 OneCycle 除外：它们显式
声明先升后降），且返回值不低于 0。越界步数不报错：``step >= total_steps``
时停在下界，因为"训练跑长了"不该让训练崩掉。
"""

from __future__ import annotations

import math

from .optim import Optimizer

__all__ = [
    "CosineDecay",
    "StepDecay",
    "ExponentialDecay",
    "OneCycle",
    "Plateau",
    "Warmup",
    "apply_lr",
]


class CosineDecay:
    """余弦退火：从 ``base_lr`` 平滑降到 ``min_lr``，在 ``total_steps`` 处到底。

    余弦而不是线性：末端斜率趋近于零，最后一段学习率变化很慢，相当于在
    最优点附近多停留了一会儿；线性衰减的末端仍是恒定斜率，会直接冲过谷底。
    """

    def __init__(self, base_lr: float, total_steps: int, min_lr: float = 0.0) -> None:
        if base_lr <= 0.0:
            raise ValueError(f"base_lr 必须为正，得到 {base_lr}")
        if int(total_steps) < 1:
            raise ValueError(f"total_steps 必须 >= 1，得到 {total_steps}")
        if not 0.0 <= min_lr <= base_lr:
            raise ValueError(f"min_lr 必须落在 [0, base_lr]，得到 {min_lr}")
        self.base_lr = float(base_lr)
        self.total_steps = int(total_steps)
        self.min_lr = float(min_lr)

    def lr_at(self, step: int) -> float:
        if step <= 0:
            return self.base_lr
        if step >= self.total_steps:
            return self.min_lr
        progress = step / self.total_steps
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))

    def hyperparams(self) -> dict:
        """配置凭证：续训时据此判断"还是不是同一个调度器"。"""
        return {
            "base_lr": self.base_lr,
            "total_steps": self.total_steps,
            "min_lr": self.min_lr,
        }

    def __repr__(self) -> str:
        return (
            f"CosineDecay(base_lr={self.base_lr:g}, total_steps={self.total_steps}, "
            f"min_lr={self.min_lr:g})"
        )


class StepDecay:
    """阶梯衰减：每 ``step_size`` 步乘一次 ``gamma``，不低于 ``min_lr``。"""

    def __init__(
        self,
        base_lr: float,
        step_size: int,
        gamma: float = 0.1,
        min_lr: float = 0.0,
    ) -> None:
        if base_lr <= 0.0:
            raise ValueError(f"base_lr 必须为正，得到 {base_lr}")
        if int(step_size) < 1:
            raise ValueError(f"step_size 必须 >= 1，得到 {step_size}")
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma 必须落在 (0, 1)，得到 {gamma}")
        if not 0.0 <= min_lr <= base_lr:
            raise ValueError(f"min_lr 必须落在 [0, base_lr]，得到 {min_lr}")
        self.base_lr = float(base_lr)
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        self.min_lr = float(min_lr)

    def lr_at(self, step: int) -> float:
        if step <= 0:
            return self.base_lr
        return max(self.base_lr * self.gamma ** (step // self.step_size), self.min_lr)

    def hyperparams(self) -> dict:
        """配置凭证：续训时据此判断"还是不是同一个调度器"。"""
        return {
            "base_lr": self.base_lr,
            "step_size": self.step_size,
            "gamma": self.gamma,
            "min_lr": self.min_lr,
        }

    def __repr__(self) -> str:
        return (
            f"StepDecay(base_lr={self.base_lr:g}, step_size={self.step_size}, "
            f"gamma={self.gamma:g}, min_lr={self.min_lr:g})"
        )


class ExponentialDecay:
    """每步乘 ``gamma`` 的指数衰减，不低于 ``min_lr``。"""

    def __init__(self, base_lr: float, gamma: float, min_lr: float = 0.0) -> None:
        if base_lr <= 0.0:
            raise ValueError(f"base_lr 必须为正，得到 {base_lr}")
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma 必须落在 (0, 1)，得到 {gamma}")
        if not 0.0 <= min_lr <= base_lr:
            raise ValueError(f"min_lr 必须落在 [0, base_lr]，得到 {min_lr}")
        self.base_lr = float(base_lr)
        self.gamma = float(gamma)
        self.min_lr = float(min_lr)

    def lr_at(self, step: int) -> float:
        if step <= 0:
            return self.base_lr
        return max(self.base_lr * self.gamma ** step, self.min_lr)

    def hyperparams(self) -> dict:
        """配置凭证：续训时据此判断"还是不是同一个调度器"。"""
        return {
            "base_lr": self.base_lr,
            "gamma": self.gamma,
            "min_lr": self.min_lr,
        }

    def __repr__(self) -> str:
        return (
            f"ExponentialDecay(base_lr={self.base_lr:g}, gamma={self.gamma:g}, "
            f"min_lr={self.min_lr:g})"
        )


class Warmup:
    """在前 ``steps`` 步内从 ``start_lr`` 线性升到内层调度器的起点。

    ``start_lr`` 故意没有默认值：取 0 会让第一步参数完全不动，取多少是训练策略，
    不该由框架猜。常用做法是 ``base_lr / 100`` 或 ``base_lr / 1000``。

    warmup 之后完全委托给内层，且内层按**绝对步数**计算——所以
    ``Warmup(CosineDecay(lr, 1000), 100)`` 的余弦会在第 100 步从余弦曲线上
    第 100 步的位置继续，而不是从头开始。这让"总步数"只需在一处定义。
    """

    def __init__(self, schedule, steps: int, start_lr: float) -> None:
        if int(steps) < 1:
            raise ValueError(f"warmup 步数必须 >= 1，得到 {steps}")
        if start_lr < 0.0:
            raise ValueError(f"start_lr 不能为负，得到 {start_lr}")
        self.schedule = schedule
        self.steps = int(steps)
        self.start_lr = float(start_lr)
        self.target_lr = float(schedule.lr_at(self.steps))
        if self.target_lr < self.start_lr:
            raise ValueError(
                f"warmup 的终点 {self.target_lr:g} 低于起点 {self.start_lr:g}；"
                "warmup 必须是升的，请检查内层调度器与 start_lr"
            )

    def lr_at(self, step: int) -> float:
        if step >= self.steps:
            return self.schedule.lr_at(step)
        if step <= 0:
            return self.start_lr
        frac = step / self.steps
        return self.start_lr + (self.target_lr - self.start_lr) * frac

    def hyperparams(self) -> dict:
        """配置凭证：内层递归进来，否则"换了内层、warmup 参数不变"会被放过。"""
        inner = getattr(self.schedule, "hyperparams", None)
        return {
            "steps": self.steps,
            "start_lr": self.start_lr,
            "inner": {
                "kind": type(self.schedule).__name__,
                "hyperparams": inner() if callable(inner) else None,
            },
        }

    def __repr__(self) -> str:
        return f"Warmup({self.schedule!r}, steps={self.steps}, start_lr={self.start_lr:g})"


def apply_lr(optimizer: Optimizer, schedule) -> float:
    """把调度器在"当前步"的值写进优化器，返回写入的学习率。

    步数取 ``optimizer.step_count``，即真实更新次数；梯度累积窗口内的多次反向
    不计入，因此不会让 warmup 提前结束。
    """
    lr = float(schedule.lr_at(optimizer.step_count))
    optimizer.lr = lr
    return lr


class OneCycle:
    """单周期学习率：先升到 ``max_lr``，再退到 ``max_lr / div / final_div``。

    这是"短训练跑出好结果"的常用策略（super-convergence）：

    1. **升段**：从 ``max_lr / div_factor`` 线性升到 ``max_lr``，占
       ``pct_start`` 的比例。这一段让参数先走到一个较平的区域。
    2. **降段**：余弦（或线性）退火到 ``max_lr / (div_factor * final_div_factor)``。
       余弦末端斜率趋零，最后一段多停留一会儿。

    与 PyTorch ``OneCycleLR`` 的口径对齐，但没有"每 batch 一步 / 三阶段"的
    细分：本框架的"一步"就是一次优化器更新，总步数由调用方给出。
    """

    def __init__(
        self,
        max_lr: float,
        total_steps: int,
        pct_start: float = 0.3,
        div_factor: float = 25.0,
        final_div_factor: float = 1e4,
        anneal_strategy: str = "cos",
    ) -> None:
        if max_lr <= 0.0:
            raise ValueError(f"max_lr 必须为正，得到 {max_lr}")
        if int(total_steps) < 1:
            raise ValueError(f"total_steps 必须 >= 1，得到 {total_steps}")
        if not 0.0 < pct_start < 1.0:
            raise ValueError(f"pct_start 必须落在 (0, 1)，得到 {pct_start}")
        if div_factor <= 1.0:
            raise ValueError(f"div_factor 必须 > 1，得到 {div_factor}")
        if final_div_factor <= 0.0:
            raise ValueError(f"final_div_factor 必须为正，得到 {final_div_factor}")
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError(
                f"anneal_strategy 只能是 'cos' 或 'linear'，得到 {anneal_strategy!r}"
            )
        self.max_lr = float(max_lr)
        self.total_steps = int(total_steps)
        self.pct_start = float(pct_start)
        self.div_factor = float(div_factor)
        self.final_div_factor = float(final_div_factor)
        self.anneal_strategy = anneal_strategy
        self.initial_lr = self.max_lr / self.div_factor
        self.final_lr = self.initial_lr / self.final_div_factor
        peak = int(round(self.total_steps * self.pct_start))
        # 升段至少 1 步、且不能吃掉整段（否则没有降段可观察）。
        if self.total_steps > 1:
            self.peak_steps = max(1, min(peak, self.total_steps - 1))
        else:
            self.peak_steps = 1

    def lr_at(self, step: int) -> float:
        if step <= 0:
            return self.initial_lr
        if step >= self.total_steps:
            return self.final_lr
        if step < self.peak_steps:
            frac = step / self.peak_steps
            return self.initial_lr + (self.max_lr - self.initial_lr) * frac
        frac = (step - self.peak_steps) / (self.total_steps - self.peak_steps)
        if self.anneal_strategy == "cos":
            return self.final_lr + 0.5 * (self.max_lr - self.final_lr) * (
                1.0 + math.cos(math.pi * frac)
            )
        return self.max_lr + (self.final_lr - self.max_lr) * frac

    def hyperparams(self) -> dict:
        return {
            "max_lr": self.max_lr,
            "total_steps": self.total_steps,
            "pct_start": self.pct_start,
            "div_factor": self.div_factor,
            "final_div_factor": self.final_div_factor,
            "anneal_strategy": self.anneal_strategy,
        }

    def __repr__(self) -> str:
        return (
            f"OneCycle(max_lr={self.max_lr:g}, total_steps={self.total_steps}, "
            f"pct_start={self.pct_start:g}, {self.anneal_strategy})"
        )


class Plateau:
    """指标平台期衰减：连续 ``patience`` 次没有改善就把学习率乘 ``factor``。

    **为什么它不是 ``lr_at(step)``**：平台期取决于验证指标的轨迹，而不是走了
    多少步——同一个步数在"一路下降"和"早就卡住"两种训练里应该有不同的学习率。
    纯函数契约表达不了这件事，所以这里是显式状态机：

    .. code-block:: python

        plateau = Plateau(optimizer.lr, patience=5)
        trainer.run_loader(loader, on_step=...)
        for epoch in range(epochs):
            val = evaluate()
            if plateau.update(val):
                optimizer.lr = plateau.lr

    ``update`` 返回是否发生了衰减。它与 Trainer 的 ``schedule`` 参数**不能**
    同时使用（那里要求纯 ``lr_at``）；续训时把 ``state_dict()`` 与训练存档一起
    保存，否则"已经等了几次"的计数会丢失，衰减时机会整体后移。

    判据与 PyTorch 一致：最小化时 ``metric < best - threshold`` 算改善，最大化
    反之；``threshold`` 用来忽略噪声级抖动。
    """

    def __init__(
        self,
        base_lr: float,
        factor: float = 0.1,
        patience: int = 10,
        threshold: float = 1e-4,
        min_lr: float = 0.0,
        mode: str = "min",
    ) -> None:
        if base_lr <= 0.0:
            raise ValueError(f"base_lr 必须为正，得到 {base_lr}")
        if not 0.0 < factor < 1.0:
            raise ValueError(f"factor 必须落在 (0, 1)，得到 {factor}")
        if int(patience) < 0:
            raise ValueError(f"patience 不能为负，得到 {patience}")
        if threshold < 0.0:
            raise ValueError(f"threshold 不能为负，得到 {threshold}")
        if not 0.0 <= min_lr < base_lr:
            raise ValueError(f"min_lr 必须落在 [0, base_lr)，得到 {min_lr}")
        if mode not in ("min", "max"):
            raise ValueError(f"mode 只能是 'min' 或 'max'，得到 {mode!r}")
        self.base_lr = float(base_lr)
        self.lr = float(base_lr)
        self.factor = float(factor)
        self.patience = int(patience)
        self.threshold = float(threshold)
        self.min_lr = float(min_lr)
        self.mode = mode
        self.best = math.inf if mode == "min" else -math.inf
        self.num_bad = 0

    def update(self, metric: float) -> bool:
        """喂一次指标；发生衰减返回 True。返回的 ``lr`` 是衰减后的当前值。"""
        metric = float(metric)
        if not math.isfinite(metric):
            # 指标是 NaN/Inf 时"是否改善"没有定义；按未改善处理会静默衰减，
            # 按改善处理会永久污染 best。直接报错，让调用方先修数据。
            raise ValueError(f"Plateau 收到的指标不是有限数：{metric}")
        if self.mode == "min":
            improved = metric < self.best - self.threshold
        else:
            improved = metric > self.best + self.threshold
        if improved:
            self.best = metric
            self.num_bad = 0
            return False
        self.num_bad += 1
        if self.num_bad > self.patience:
            self.lr = max(self.lr * self.factor, self.min_lr)
            self.num_bad = 0
            return True
        return False

    def state_dict(self) -> dict:
        return {"lr": self.lr, "best": self.best, "num_bad": self.num_bad}

    def load_state_dict(self, state: dict) -> None:
        required = {"lr", "best", "num_bad"}
        missing = required - set(state)
        if missing:
            raise ValueError(f"Plateau 存档缺字段：{sorted(missing)}")
        lr = float(state["lr"])
        if lr <= 0.0:
            raise ValueError(f"Plateau 存档的 lr 必须为正，得到 {lr}")
        self.lr = lr
        self.best = float(state["best"])
        self.num_bad = int(state["num_bad"])

    def hyperparams(self) -> dict:
        return {
            "base_lr": self.base_lr,
            "factor": self.factor,
            "patience": self.patience,
            "threshold": self.threshold,
            "min_lr": self.min_lr,
            "mode": self.mode,
        }

    def __repr__(self) -> str:
        return (
            f"Plateau(lr={self.lr:g}, factor={self.factor:g}, "
            f"patience={self.patience}, mode={self.mode!r})"
        )
