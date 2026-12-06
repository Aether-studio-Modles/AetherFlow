"""专家并行参考实现：用 ``all_to_all`` 把 token 送到专家所在 rank。

``models/moe.py`` 只有单设备稠密语义：所有 token 都流经所有专家，再按门控
加权求和。它数值上正确，但通信拓扑是"单卡"，无法验证真正的专家并行。
主机中转在 6e 轮里补出了 ``all_to_all`` 与点对点收发，这里就在它之上把
dispatch / combine 走一遍，给出一个**可离线对拍**的跨进程参考。

**布局。** 专家按 id 连续均分到 ``world_size`` 个 rank：rank ``r`` 持有
``[r * per_rank, (r + 1) * per_rank)`` 的专家权重。router 在每 rank 复制
一份（它很小，且每个 token 都要用它算门控）；专家权重不复制。

**一步的形状。** 设本地 batch 为 ``B``、token 宽 ``D``、top-k 为 ``k``：

    dispatch:  (W * B * k, D + 3)  → all_to_all →  同形
    combine:   (W * B * k, D)      → all_to_all →  同形

每行前 ``D`` 列是 token，后三列是 ``gate / expert_id / 本地 token 下标``。
发送侧把第 ``j`` 段留给目的地 rank ``j``，段内每条 (token, expert) 对占一个
槽位；接收侧按段号知道来源、按行号知道槽位，所以回传时把结果放回同一行，
源 rank 就能按槽位还原到原 token。

**容量。** 每段容量取最坏上界 ``B * k``（一个 rank 的全部对都发给同一个
目的地也装得下），因此**不丢弃任何 token**，与稠密参考逐位等价。生产实现
会按通信预算裁容量并丢弃溢出，那是另一条策略；参考实现刻意不做，先保证
"语义对不对"可以被判据验证。

**数值。** 每个 token 的结果是 ``Σ_{e ∈ topk} gate_e · MLP_e(x)``。稠密参考
对未选中的专家算 ``gate = 0`` 的贡献，结果相同；两者的差别只在算力与通信，
不在数学。测试用稠密路径当判据。

**边界。**
- 只支持专家数被 ``world_size`` 整除的等分布局；不均匀专家放置需要额外的
  映射表，不在这里。
- 三列元数据塞进 float32：token 下标必须小于 2^24 才能精确表示；更大的
  batch 应改用整数侧信道，本参考不处理。
- 这是训练/推理都要用的**数据通路**，不含优化器、梯度同步与负载均衡损失；
  它只回答"token 该去哪、结果怎么回来"。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Tuple

import numpy as np

__all__ = [
    "ExpertWeights",
    "ExpertParallelSpec",
    "route",
    "dense_moe",
    "dispatch_combine",
]

#: 一个专家的 ``(w1, b1, w2, b2)``，布局与 :mod:`aetherflow.models.moe` 一致。
ExpertWeights = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]

_ACTIVATIONS = ("relu", "silu", "gelu", "tanh")


@dataclass(frozen=True)
class ExpertParallelSpec:
    """专家并行的静态形状；``experts`` 必须能被 ``world_size`` 整除。"""

    d_model: int = 8
    d_ff: int = 16
    experts: int = 4
    top_k: int = 2
    activation: str = "gelu"

    def __post_init__(self) -> None:
        for name in ("d_model", "d_ff", "experts", "top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"ExpertParallelSpec.{name} 必须是整数，得到 {value!r}")
            if value <= 0:
                raise ValueError(f"ExpertParallelSpec.{name} 必须为正，得到 {value}")
        if self.top_k > self.experts:
            raise ValueError(
                f"top_k={self.top_k} 不能超过专家数 {self.experts}"
            )
        if self.activation not in _ACTIVATIONS:
            raise ValueError(
                f"未知专家激活 {self.activation!r}；"
                f"可用: {', '.join(_ACTIVATIONS)}"
            )


def _float_matrix(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(f"{name} 必须是二维 (batch, d_model)，收到形状 {array.shape}")
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"{name} 必须是浮点数组，收到 {array.dtype}")
    return array


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _activate(value: np.ndarray, name: str) -> np.ndarray:
    if name == "relu":
        return np.maximum(value, 0.0)
    if name == "silu":
        return value / (1.0 + np.exp(-value))
    if name == "gelu":
        scale = math.sqrt(2.0 / math.pi)
        return 0.5 * value * (
            1.0 + np.tanh(scale * (value + 0.044715 * value**3))
        )
    if name == "tanh":
        return np.tanh(value)
    raise ValueError(f"未知专家激活 {name!r}")


def _mlp(
    tokens: np.ndarray, weights: ExpertWeights, activation: str
) -> np.ndarray:
    w1, b1, w2, b2 = weights
    hidden = _activate(tokens @ w1 + b1, activation)
    return hidden @ w2 + b2


def route(
    tokens: Any, w_router: Any, *, top_k: int
) -> Tuple[np.ndarray, np.ndarray]:
    """本地路由：返回 ``(expert_ids (B, k), gates (B, k))``。

    与 IR 的 ``topk_mask`` 同一条约定：稳定排序、同值按下标小者优先；门控是
    被选中概率按行重新归一化后的条件概率。
    """
    value = _float_matrix(tokens, "tokens")
    router = np.asarray(w_router)
    if router.ndim != 2 or router.shape[0] != value.shape[1]:
        raise ValueError(
            f"w_router 形状应为 ({value.shape[1]}, experts)，收到 {router.shape}"
        )
    if not np.issubdtype(router.dtype, np.floating):
        raise TypeError(f"w_router 必须是浮点数组，收到 {router.dtype}")
    experts = router.shape[1]
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError(f"top_k 必须是 int，收到 {top_k!r}")
    if not 1 <= top_k <= experts:
        raise ValueError(f"top_k={top_k} 必须在 [1, {experts}] 内")

    probs = _softmax(value @ router)
    order = np.argsort(-probs, axis=1, kind="stable")[:, :top_k]
    picked = np.take_along_axis(probs, order, axis=1)
    gates = picked / picked.sum(axis=1, keepdims=True)
    return order.astype(np.int64), gates.astype(np.float32)


def _check_local_experts(
    local_experts: Mapping[int, ExpertWeights],
    spec: ExpertParallelSpec,
    per_rank: int,
    rank: int,
) -> None:
    low, high = rank * per_rank, (rank + 1) * per_rank
    expected = {
        "w1": (spec.d_model, spec.d_ff),
        "b1": (spec.d_ff,),
        "w2": (spec.d_ff, spec.d_model),
        "b2": (spec.d_model,),
    }
    for expert in range(low, high):
        if expert not in local_experts:
            raise ValueError(
                f"rank {rank} 缺少专家 {expert} 的权重；本 rank 应持有 "
                f"[{low}, {high})"
            )
        weights = local_experts[expert]
        if len(weights) != 4:
            raise ValueError(
                f"专家 {expert} 的权重必须是 (w1, b1, w2, b2)，收到 {len(weights)} 项"
            )
        for part, name in zip(weights, ("w1", "b1", "w2", "b2")):
            array = np.asarray(part)
            if array.shape != expected[name]:
                raise ValueError(
                    f"专家 {expert} 的 {name} 形状应为 {expected[name]}，"
                    f"收到 {array.shape}"
                )
            if not np.issubdtype(array.dtype, np.floating):
                raise TypeError(
                    f"专家 {expert} 的 {name} 必须是浮点数组，收到 {array.dtype}"
                )
    for expert in local_experts:
        if not low <= int(expert) < high:
            raise ValueError(
                f"rank {rank} 拿到了不属于自己的专家 {expert}；"
                f"本 rank 只应持有 [{low}, {high})"
            )


def dense_moe(
    tokens: Any,
    w_router: Any,
    expert_params: Mapping[int, ExpertWeights],
    spec: ExpertParallelSpec,
) -> np.ndarray:
    """稠密参考：所有 token 过所有专家，再按门控加权求和。

    它的结果与 :func:`dispatch_combine` 的专家并行路径相同，只差算力与通信；
    测试拿它当判据。未选中的专家门控为 0，对结果的贡献也是 0。
    """
    value = _float_matrix(tokens, "tokens")
    router = np.asarray(w_router)
    probs = _softmax(value @ router)
    order = np.argsort(-probs, axis=1, kind="stable")[:, : spec.top_k]
    mask = np.zeros_like(probs)
    np.put_along_axis(mask, order, 1.0, axis=1)
    selected = probs * mask
    gates = selected / selected.sum(axis=1, keepdims=True)

    out = np.zeros_like(value, dtype=np.float32)
    for expert in range(spec.experts):
        contribution = _mlp(value, expert_params[expert], spec.activation)
        out += contribution.astype(np.float32) * gates[:, expert : expert + 1]
    return out


def dispatch_combine(
    tokens: Any,
    w_router: Any,
    local_experts: Mapping[int, ExpertWeights],
    spec: ExpertParallelSpec,
    *,
    world_size: int,
    rank: int,
    collective: Any,
) -> np.ndarray:
    """专家并行的 dispatch → 本地专家计算 → combine，返回本 rank 的输出。

    ``collective`` 只需提供 ``all_to_all(array)``；主机中转
    :class:`~aetherflow.train.host_collective.HostCollective` 与设备侧实现都
    可以直接传进来。``local_experts`` 只放本 rank 持有的专家。
    """
    value = _float_matrix(tokens, "tokens")
    if value.shape[1] != spec.d_model:
        raise ValueError(
            f"tokens 的宽度是 {value.shape[1]}，与 d_model={spec.d_model} 不一致"
        )
    if isinstance(world_size, bool) or not isinstance(world_size, int):
        raise TypeError(f"world_size 必须是 int，收到 {world_size!r}")
    if world_size < 1:
        raise ValueError(f"world_size 必须为正，得到 {world_size}")
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise TypeError(f"rank 必须是 int，收到 {rank!r}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank={rank} 越界：world_size={world_size}")
    if spec.experts % world_size != 0:
        raise ValueError(
            f"专家数 {spec.experts} 不能被 world_size={world_size} 整除；"
            "专家并行只支持等分布局"
        )
    per_rank = spec.experts // world_size
    _check_local_experts(local_experts, spec, per_rank, rank)

    batch = value.shape[0]
    width = spec.d_model
    capacity = batch * spec.top_k
    # 每行 = [token (D) | gate | expert_id | 本地 token 下标]
    payload = np.zeros((world_size * capacity, width + 3), dtype=np.float32)
    payload[:, width + 2] = -1.0  # 空槽：token 下标为 -1

    ids, gates = route(value, w_router, top_k=spec.top_k)
    counters = np.zeros(world_size, dtype=np.int64)
    for token in range(batch):
        for choice in range(spec.top_k):
            expert = int(ids[token, choice])
            target = expert // per_rank
            slot = int(counters[target])
            counters[target] += 1
            row = target * capacity + slot
            payload[row, :width] = value[token]
            payload[row, width] = gates[token, choice]
            payload[row, width + 1] = expert
            payload[row, width + 2] = token

    received = np.asarray(collective.all_to_all(payload), dtype=np.float32)
    if received.shape != payload.shape:
        raise RuntimeError(
            f"dispatch 的回包形状 {received.shape} 与发送的 {payload.shape} 不一致"
        )

    low, high = rank * per_rank, (rank + 1) * per_rank
    back = np.zeros((world_size * capacity, width), dtype=np.float32)
    for row in range(received.shape[0]):
        token = int(received[row, width + 2])
        if token < 0:
            continue
        expert = int(received[row, width + 1])
        if not low <= expert < high:
            raise RuntimeError(
                f"rank {rank} 收到专家 {expert} 的 token，"
                f"但它不属于本 rank 的 [{low}, {high})"
            )
        out = _mlp(received[row, :width], local_experts[expert], spec.activation)
        back[row] = received[row, width] * out.astype(np.float32)

    combined = np.asarray(collective.all_to_all(back), dtype=np.float32)
    if combined.shape != back.shape:
        raise RuntimeError(
            f"combine 的回包形状 {combined.shape} 与发送的 {back.shape} 不一致"
        )

    out = np.zeros((batch, width), dtype=np.float32)
    for target in range(world_size):
        for slot in range(capacity):
            row = target * capacity + slot
            token = int(payload[row, width + 2])
            if token < 0:
                continue
            out[token] += combined[row]
    return out
