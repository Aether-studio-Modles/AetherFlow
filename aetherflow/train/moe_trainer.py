"""专家并行的训练循环：把 ``ParallelMoE`` 的解析往返编排成 ``step``。

``Trainer`` 只吃静态图，而专家并行的 dispatch / combine 是主机侧数据通路，
进不了 IR 的自动微分。``ParallelMoE`` 补了前向与反向，这里再接上"优化器 +
学习率调度 + 梯度钩子"这一层，得到一个不改 ``Trainer`` 核心、又能真正训练的
最小循环：

    moe = ParallelMoE(store, spec, world_size=W, rank=r, collective=collective)
    trainer = MoEParallelTrainer(moe, SGD(store.arrays(), 0.1))
    losses = trainer.run(batches, epochs=10)

**多 rank 的 router。** router 每个 rank 一份副本（它很小，且每个 token 都要
用它）；反向只返回本 rank 的 batch 对 router 的梯度，所以多 rank 时必须把
``d_w_router`` 归约一次，否则各 rank 的副本会悄悄分叉。默认按"全局 batch 平均"
（``all_reduce(sum) / world_size``）；专家梯度按 rank 本地，不做归约。

**边界。**
- 只支持 ``ParallelMoE``；专家的容量 / 丢弃策略在 ``dispatch_combine`` 内部，
  本循环不额外暴露开关。
- 多 rank 的 ``collective`` 必须提供 ``all_reduce``（主机中转的
  :class:`~aetherflow.train.host_collective.HostCollective` 有）。
- 不与 ``Trainer`` 的激活重算、设备态、ZeRO、AMP 组合；那些是静态图路径的
  能力，主机侧模块暂时不接。
- 每个 rank 的 batch 大小必须一致（all_to_all 的段长按全局最大分配，不一致
  也能跑，但梯度归约的 ``world_size`` 口径会偏；训练循环要求一致更清楚）。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from .expert_parallel import _owners
from .moe_parallel import ParallelMoE
from .optim import Optimizer

__all__ = ["MoEParallelTrainer", "mse_loss_and_grad"]

#: ``loss_fn(y, target) -> (loss, dy)``，其中 ``dy`` 是 ``dL/dy``。
LossFn = Callable[[np.ndarray, np.ndarray], Tuple[float, np.ndarray]]


def mse_loss_and_grad(
    y: np.ndarray, target: np.ndarray
) -> Tuple[float, np.ndarray]:
    """均方误差及其对 ``y`` 的梯度；``dy = 2 * (y - target) / N``。"""
    diff = np.asarray(y, dtype=np.float32) - np.asarray(target, dtype=np.float32)
    loss = float(np.mean(diff * diff))
    dy = (2.0 / diff.size) * diff
    return loss, dy.astype(np.float32)


class MoEParallelTrainer:
    """专家并行的最小训练循环。

    ``optimizer`` 必须正好持有 ``moe.parameters()``（多 rank 时即"本 rank 的
    专家 + router"）；``schedule`` 提供 ``lr_at(step)``；``grad_hook`` 收到
    梯度字典，返回 ``None`` 表示这一步跳过更新（与 ``Trainer`` 同语义）。
    ``sync_router=False`` 只用于单 rank 或调用方自己同步。

    ``sync_experts=True``（默认）在 ``spec.replicas`` 存在时同步副本梯度：
    同一专家的多个副本各算一部分 token 的梯度，更新前按副本数取平均；没有复制
    时它什么都不做。同步用一次全局 ``all_reduce``、只在持有者上写回，所有 rank
    按专家 id 顺序参与，不需要协商。
    """

    def __init__(
        self,
        moe: ParallelMoE,
        optimizer: Optimizer,
        *,
        loss_fn: Optional[LossFn] = None,
        schedule: Optional[Any] = None,
        grad_hook: Optional[Callable[[Mapping[str, np.ndarray]], Optional[Mapping[str, np.ndarray]]]] = None,
        sync_router: bool = True,
        sync_experts: bool = True,
    ) -> None:
        if not isinstance(moe, ParallelMoE):
            raise TypeError(f"moe 必须是 ParallelMoE，得到 {type(moe).__name__}")
        if not isinstance(optimizer, Optimizer):
            raise TypeError(
                f"optimizer 必须是 Optimizer，得到 {type(optimizer).__name__}"
            )
        params = moe.parameters()
        if set(optimizer.params) != set(params):
            raise ValueError(
                "optimizer 的参数表必须与 moe.parameters() 一致："
                f"多 {sorted(set(optimizer.params) - set(params))}，"
                f"少 {sorted(set(params) - set(optimizer.params))}"
            )
        if schedule is not None and not callable(getattr(schedule, "lr_at", None)):
            raise TypeError(
                f"schedule 必须有 lr_at(step)，得到 {type(schedule).__name__}"
            )
        self.moe = moe
        self.optimizer = optimizer
        self.loss_fn: LossFn = loss_fn or mse_loss_and_grad
        self.schedule = schedule
        self.grad_hook = grad_hook
        self.sync_router = bool(sync_router)
        self.sync_experts = bool(sync_experts)
        if self.moe.world_size > 1 and (self.sync_router or self.sync_experts):
            if not callable(getattr(self.moe.collective, "all_reduce", None)):
                raise ValueError(
                    "多 rank 训练需要 collective 提供 all_reduce（同步 router / 副本梯度）"
                )

    # -- 单步 ---------------------------------------------------------

    def step(self, tokens: Any, targets: Any) -> float:
        """前向 → 损失 → 反向 →（router 归约）→ 优化器更新，返回损失。"""
        y = self.moe.forward(tokens)
        loss, dy = self.loss_fn(y, np.asarray(targets))
        grads = self.moe.backward(dy)
        world = self.moe.world_size
        if world > 1 and self.sync_router:
            total = np.asarray(
                self.moe.collective.all_reduce(grads["w_router"]), dtype=np.float32
            )
            grads["w_router"] = total / float(world)
        if world > 1 and self.sync_experts:
            self._sync_expert_replicas(grads)
        if self.grad_hook is not None:
            hooked = self.grad_hook(grads)
            if hooked is None:
                return float(loss)
            grads = dict(hooked)
        if self.schedule is not None:
            self.optimizer.lr = float(self.schedule.lr_at(self.optimizer.step_count))
        self.optimizer.step(grads)
        return float(loss)

    # -- 副本同步 -----------------------------------------------------

    def _sync_expert_replicas(self, grads: Dict[str, np.ndarray]) -> None:
        """同一专家的多个副本：全局求和后按副本数取平均，只在持有者上写回。

        所有 rank 都按专家 id 顺序参与 ``all_reduce``（非持有者用零填充），
        所以不需要额外协商；没有复制时直接返回。
        """
        spec = self.moe.spec
        if spec.replicas is None:
            return
        owners = _owners(spec, self.moe.world_size)
        shapes = {
            "w1": (spec.d_model, spec.d_ff),
            "b1": (spec.d_ff,),
            "w2": (spec.d_ff, spec.d_model),
            "b2": (spec.d_model,),
        }
        for expert in range(spec.experts):
            holders = owners[expert]
            if len(holders) <= 1:
                continue
            scale = 1.0 / float(len(holders))
            for stem, shape in shapes.items():
                name = f"{stem}_{expert}"
                local = grads.get(name)
                if local is None:
                    local = np.zeros(shape, dtype=np.float32)
                total = np.asarray(
                    self.moe.collective.all_reduce(local), dtype=np.float32
                )
                if name in grads:
                    grads[name] = total * scale

    # -- 多步 ---------------------------------------------------------

    def run(self, batches: Iterable[Any], epochs: int = 1) -> List[float]:
        """按 ``(tokens, targets)`` 或 ``{"x": ..., "y": ...}`` 迭代训练。"""
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 0:
            raise ValueError(f"epochs 必须是非负整数，得到 {epochs!r}")
        losses: List[float] = []
        for _ in range(epochs):
            for batch in batches:
                tokens, targets = self._unpack(batch)
                losses.append(self.step(tokens, targets))
        return losses

    @staticmethod
    def _unpack(batch: Any) -> Tuple[Any, Any]:
        if isinstance(batch, Mapping):
            if "x" not in batch or "y" not in batch:
                raise KeyError("batch 字典必须有 'x' 与 'y' 两键")
            return batch["x"], batch["y"]
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            return batch[0], batch[1]
        raise TypeError(
            "batch 必须是 (tokens, targets) 或含 'x' / 'y' 的字典，"
            f"得到 {type(batch).__name__}"
        )


class MoEHostModule:
    """把 ``ParallelMoE`` 适配成 ``Trainer(host_module=...)`` 的协议。

    单 rank（或调用方自己完成 router / 副本同步）时，用它把专家并行接进统一
    ``Trainer``，共享累积 / ``grad_hook`` / 调度 / 优化器语义；多 rank 需要
    router 或副本同步时用 :class:`MoEParallelTrainer`（它额外管这些）。

    ``batch`` 接受 ``{"x": tokens, "y": targets}`` 或 ``(tokens, targets)``，
    损失默认 MSE。
    """

    def __init__(self, moe: ParallelMoE, *, loss_fn: Optional[LossFn] = None) -> None:
        if not isinstance(moe, ParallelMoE):
            raise TypeError(f"moe 必须是 ParallelMoE，得到 {type(moe).__name__}")
        self.moe = moe
        self.loss_fn: LossFn = loss_fn or mse_loss_and_grad

    def parameters(self) -> Mapping[str, np.ndarray]:
        return self.moe.parameters()

    def train_step(self, batch: Any) -> Tuple[float, Dict[str, np.ndarray]]:
        tokens, targets = MoEParallelTrainer._unpack(batch)
        y = self.moe.forward(tokens)
        loss, dy = self.loss_fn(y, np.asarray(targets))
        return loss, self.moe.backward(dy)

    def __repr__(self) -> str:
        return f"MoEHostModule(spec={self.moe.spec!r})"

