"""专家并行参考实现：用 ``all_to_all`` 把 token 送到专家所在 rank。

``models/moe.py`` 只有单设备稠密语义：所有 token 都流经所有专家，再按门控
加权求和。它数值上正确，但通信拓扑是"单卡"，无法验证真正的专家并行。
主机中转在 6e 轮里补出了 ``all_to_all`` 与点对点收发，这里就在它之上把
dispatch / combine 走一遍，给出一个**可离线对拍**的跨进程参考。

**布局。** 默认专家按 id 连续均分到 ``world_size`` 个 rank：rank ``r`` 持有
``[r * per_rank, (r + 1) * per_rank)`` 的专家权重。``placement`` 可显式指定
每个专家的单个持有者（允许不均匀），``replicas`` 可让一个专家被多个 rank 持有
（token 按本地 token 下标轮询选副本，副本参数由调用方跨副本同步）。router 在
每 rank 复制一份（它很小，且每个 token 都要用它算门控）。

**一步的形状。** 设本地 batch 为 ``B``、token 宽 ``D``、top-k 为 ``k``：

    dispatch:  (W * B * k, D + 3)  → all_to_all →  同形
    combine:   (W * B * k, D)      → all_to_all →  同形

每行前 ``D`` 列是 token，后三列是 ``gate / expert_id / 本地 token 下标``。
发送侧把第 ``j`` 段留给目的地 rank ``j``，段内每条 (token, expert) 对占一个
槽位；接收侧按段号知道来源、按行号知道槽位，所以回传时把结果放回同一行，
源 rank 就能按槽位还原到原 token。

**容量与丢弃。** 每专家容量由 ``capacity_factor`` 决定：``<= 0`` 时不裁剪，
正值按 ``ceil(B * k / E * factor)`` 计算，溢出者在接收端按"源 rank 升序、
段内槽位升序"的到达顺序丢弃。被丢的 ``(token, choice)`` 对结果贡献为 0，且
**不重新归一化**剩余门控——这与主流 MoE 实现一致：门控权重仍表示"该专家被
选中的条件概率"，丢弃是通信预算的结果，不是路由的改变。

**变长缓冲。** 交换前先跑一趟 ``all_to_all`` 交换"每 rank 发往每个目标的行数"
（``_exchange_send_counts``），得到全局一致的段长 ``seg = max(行数)``；随后
两趟数据交换都按 ``W * seg`` 行分配，而不是最坏上界 ``W * B * k``。均匀路由
下 ``seg ≈ B * k / W``，跨 rank 通信量随之降到约 ``1 / W``。段内仍然是"先
到先排"，所以 combine 能按行号原路把结果送回。``fixed_buffer=True`` 保留旧的
上界缓冲，用于对照与极端情况。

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
from typing import Any, Mapping, Optional, Tuple

import numpy as np

__all__ = [
    "DispatchStats",
    "ExpertWeights",
    "ExpertParallelSpec",
    "dense_moe",
    "dispatch_combine",
    "expert_capacity",
    "gather_expert_counts",
    "load_balance_aux",
    "route",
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
    #: ``placement[e]`` 是持有专家 ``e`` 的 rank；``None`` 表示按 id 连续均分。
    placement: Optional[Tuple[int, ...]] = None
    #: ``replicas[e]`` 是持有专家 ``e`` 副本的 rank 元组（至少一个）；与
    #: ``placement`` 互斥。token 按本地下标轮询选副本，副本参数需调用方跨副本同步。
    replicas: Optional[Tuple[Tuple[int, ...], ...]] = None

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
        if self.placement is not None:
            try:
                placement = tuple(self.placement)
            except TypeError as exc:
                raise TypeError(
                    f"placement 必须是整数序列，得到 {self.placement!r}"
                ) from exc
            if len(placement) != self.experts:
                raise ValueError(
                    f"placement 的长度必须等于专家数 {self.experts}，"
                    f"得到 {len(placement)}"
                )
            for rank_id in placement:
                if isinstance(rank_id, bool) or not isinstance(rank_id, int):
                    raise TypeError(
                        f"placement 里的 rank 必须是整数，得到 {rank_id!r}"
                    )
                if rank_id < 0:
                    raise ValueError(
                        f"placement 里的 rank 不能为负，得到 {rank_id}"
                    )
            object.__setattr__(self, "placement", placement)
        if self.replicas is not None:
            if self.placement is not None:
                raise ValueError("placement 与 replicas 只能给一个：前者是单副本，后者是复制")
            try:
                replicas = tuple(tuple(item) for item in self.replicas)
            except TypeError as exc:
                raise TypeError(
                    f"replicas 必须是\"每专家一个 rank 元组\"的序列，"
                    f"得到 {self.replicas!r}"
                ) from exc
            if len(replicas) != self.experts:
                raise ValueError(
                    f"replicas 的长度必须等于专家数 {self.experts}，"
                    f"得到 {len(replicas)}"
                )
            for expert, owners in enumerate(replicas):
                if not owners:
                    raise ValueError(f"专家 {expert} 的副本列表不能为空")
                if len(set(owners)) != len(owners):
                    raise ValueError(f"专家 {expert} 的副本列表有重复 rank：{owners}")
                for rank_id in owners:
                    if isinstance(rank_id, bool) or not isinstance(rank_id, int):
                        raise TypeError(
                            f"replicas[{expert}] 里的 rank 必须是整数，得到 {rank_id!r}"
                        )
                    if rank_id < 0:
                        raise ValueError(
                            f"replicas[{expert}] 里的 rank 不能为负，得到 {rank_id}"
                        )
            object.__setattr__(self, "replicas", replicas)


@dataclass(frozen=True)
class DispatchStats:
    """一次 dispatch/combine 的容量与丢弃统计（**本 rank 视角**）。

    ``assigned`` 按本 rank 持有的专家 id 升序排列；``kept`` 是这些专家实际
    保留的 ``(token, choice)`` 对数，``dropped`` 是因容量溢出被丢弃的对数。
    跨 rank 的全局计数用 :func:`gather_expert_counts` 汇总——丢弃发生在
    接收端，单个 rank 看到的只是"发给自己的那部分"。
    """

    capacity: int
    kept: int
    dropped: int
    assigned: Tuple[int, ...]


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


def _check_count(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 必须是 int，收到 {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} 必须{'非负' if allow_zero else '为正'}，得到 {value}")
    return value


def expert_capacity(
    batch: int,
    top_k: int,
    experts: int,
    capacity_factor: float = 0.0,
) -> int:
    """每专家能接收的 ``(token, choice)`` 对数上限。

    ``capacity_factor <= 0`` 表示不裁剪，直接返回最坏上界 ``batch * top_k``：
    一个专家最多被所有 token 的 top-k 之一命中，所以这是**一定装得下**的
    容量。正值按 ``ceil(batch * top_k / experts * factor)`` 计算，与主流实现
    的专家容量定义一致；因子小于 1 时开始丢弃溢出的 token。

    返回值至少为 1，避免容量因子极小时把某个专家整体裁掉。
    """
    _check_count(batch, "batch")
    _check_count(top_k, "top_k")
    _check_count(experts, "experts")
    if isinstance(capacity_factor, bool) or not isinstance(
        capacity_factor, (int, float)
    ):
        raise TypeError(f"capacity_factor 必须是数值，收到 {capacity_factor!r}")
    factor = float(capacity_factor)
    if not math.isfinite(factor) or factor < 0.0:
        raise ValueError(f"capacity_factor 必须是非负有限数，得到 {capacity_factor}")
    upper = batch * top_k
    if factor == 0.0:
        return upper
    return max(1, math.ceil(upper / experts * factor))


def _exchange_send_counts(
    collective: Any, sends: np.ndarray, world_size: int
) -> np.ndarray:
    """交换"每 rank 发往每个目标的行数"，返回全局 ``(W, W)`` 矩阵。

    ``matrix[src, dst]`` 是源 ``src`` 发给 ``dst`` 的行数。每个 rank 把自己的
    ``sends`` 复制成 ``world_size`` 段；接收方按源排成行，因此**每个 rank 都
    拿到同一份完整矩阵**，``max()`` 全局一致——变长缓冲因此不需要再引入
    all_reduce 之类的原语。
    """
    packed = np.tile(np.asarray(sends, dtype=np.float32), world_size).reshape(
        world_size, world_size
    )
    got = np.asarray(collective.all_to_all(packed), dtype=np.float32)
    if got.shape != packed.shape:
        raise RuntimeError(
            f"交换发送计数的回包形状 {got.shape} 与发送的 {packed.shape} 不一致"
        )
    return got.reshape(world_size, world_size)


def gather_expert_counts(
    collective: Any, counts: Any, *, world_size: int
) -> np.ndarray:
    """汇总各 rank 的每专家接收数，得到全局 ``(experts,)`` 计数。

    只依赖 ``all_to_all``，不需要额外原语：每个 rank 把本地计数（非本 rank
    的专家填 0）复制成 ``world_size`` 段发出去，接收后按源求和。这是负载
    均衡损失需要"全局 f_e"而参考集合通信只有 all_to_all 时的最小代价做法。
    """
    value = np.asarray(counts, dtype=np.float32)
    if value.ndim != 1:
        raise ValueError(f"counts 必须是一维 (experts,)，收到形状 {value.shape}")
    if isinstance(world_size, bool) or not isinstance(world_size, int):
        raise TypeError(f"world_size 必须是 int，收到 {world_size!r}")
    if world_size < 1:
        raise ValueError(f"world_size 必须为正，得到 {world_size}")
    if world_size == 1:
        return np.array(value, copy=True)
    packed = np.tile(value, world_size).reshape(world_size, value.size)
    got = np.asarray(collective.all_to_all(packed), dtype=np.float32)
    if got.shape != packed.shape:
        raise RuntimeError(
            f"汇总专家计数的回包形状 {got.shape} 与发送的 {packed.shape} 不一致"
        )
    return got.reshape(world_size, value.size).sum(axis=0)


def load_balance_aux(
    probs: Any,
    counts: Any,
    *,
    experts: int,
    weight: float = 1.0,
) -> float:
    """负载均衡辅助损失 ``E * weight * Σ_e f_e * P_e``。

    与 :mod:`aetherflow.models.moe` 的 IR 公式相同，只是把可微的 ``mask/k``
    换成**实际分配比例**：``f_e = counts_e / Σ counts``（丢弃之后），
    ``P_e`` 是路由概率的批均值。无丢弃时两者逐位一致（测试拿 IR 图对拍）。
    """
    value = np.asarray(probs)
    if value.ndim != 2 or value.shape[1] != experts:
        raise ValueError(
            f"probs 形状应为 (batch, {experts})，收到 {value.shape}"
        )
    if not np.issubdtype(value.dtype, np.floating):
        raise TypeError(f"probs 必须是浮点数组，收到 {value.dtype}")
    assigned = np.asarray(counts, dtype=np.float64)
    if assigned.shape != (experts,):
        raise ValueError(f"counts 形状应为 ({experts},)，收到 {assigned.shape}")
    if np.any(assigned < 0.0):
        raise ValueError("counts 不能为负")
    total = float(assigned.sum())
    if total <= 0.0:
        raise ValueError("counts 全为 0，无法定义负载均衡比例")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError(f"weight 必须是数值，收到 {weight!r}")
    ratio = float(weight)
    if not math.isfinite(ratio) or ratio < 0.0:
        raise ValueError(f"weight 必须是非负有限数，得到 {weight}")
    p_mean = value.astype(np.float64).mean(axis=0)
    return float(experts) * ratio * float(np.sum((assigned / total) * p_mean))


def _owners(
    spec: ExpertParallelSpec, world_size: int
) -> Tuple[Tuple[int, ...], ...]:
    """专家 → 持有它的 rank 元组（单副本时长度为 1，复制时多个）。

    优先级：``replicas`` > ``placement`` > 按 id 连续均分。``placement`` 给出时
    允许不均匀、允许某个 rank 多拿几个；两者都没给时要求
    ``experts % world_size == 0``。
    """
    if spec.replicas is not None:
        for expert, holders in enumerate(spec.replicas):
            for rank_id in holders:
                if rank_id >= world_size:
                    raise ValueError(
                        f"replicas[{expert}] 里的 rank {rank_id} 越界："
                        f"world_size={world_size}"
                    )
        return spec.replicas
    if spec.placement is not None:
        for rank_id in spec.placement:
            if rank_id >= world_size:
                raise ValueError(
                    f"placement 里的 rank {rank_id} 越界：world_size={world_size}"
                )
        return tuple((rank_id,) for rank_id in spec.placement)
    if spec.experts % world_size != 0:
        raise ValueError(
            f"专家数 {spec.experts} 不能被 world_size={world_size} 整除；"
            "默认等分布局要求整除，或显式给出 spec.placement / spec.replicas"
        )
    per_rank = spec.experts // world_size
    return tuple((expert // per_rank,) for expert in range(spec.experts))


def _owner_for(
    owners: Tuple[Tuple[int, ...], ...], expert: int, token: int
) -> int:
    """给 ``(token, expert)`` 选一个持有者：按本地 token 下标轮询副本。

    轮询是确定性的（同一份输入永远选同一个副本），测试因此可以手算期望；
    跨 rank 不需要协商——每个 rank 只路由自己的本地 token。
    """
    candidates = owners[expert]
    return candidates[token % len(candidates)]


def _check_local_experts(
    local_experts: Mapping[int, ExpertWeights],
    spec: ExpertParallelSpec,
    world_size: int,
    rank: int,
) -> None:
    owners = _owners(spec, world_size)
    owned = {expert for expert, holders in enumerate(owners) if rank in holders}
    expected = {
        "w1": (spec.d_model, spec.d_ff),
        "b1": (spec.d_ff,),
        "w2": (spec.d_ff, spec.d_model),
        "b2": (spec.d_model,),
    }
    for expert in sorted(owned):
        if expert not in local_experts:
            raise ValueError(
                f"rank {rank} 缺少专家 {expert} 的权重；按 placement / replicas "
                f"本 rank 应持有 "
                f"{sorted(owned)}"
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
        if int(expert) not in owned:
            raise ValueError(
                f"rank {rank} 拿到了不属于自己的专家 {expert}；"
                f"按 placement / replicas 本 rank 只应持有 {sorted(owned)}"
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
    capacity_factor: float = 0.0,
    fixed_buffer: bool = False,
    return_stats: bool = False,
) -> Any:
    """专家并行的 dispatch → 本地专家计算 → combine，返回本 rank 的输出。

    ``collective`` 只需提供 ``all_to_all(array)``；主机中转
    :class:`~aetherflow.train.host_collective.HostCollective` 与设备侧实现都
    可以直接传进来。``local_experts`` 只放本 rank 持有的专家。

    ``capacity_factor`` 控制每专家容量：``<= 0`` 不裁剪（与稠密参考等价），
    正值按 :func:`expert_capacity` 计算，溢出者在接收端按到达顺序丢弃。
    ``fixed_buffer=True`` 回退到按上界 ``W * B * k`` 分配缓冲（旧行为，用于
    对照）；默认按交换到的实际行数分配。
    ``return_stats=True`` 时返回 ``(输出, DispatchStats)``，统计是**本 rank
    作为接收方**看到的保留/丢弃数。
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
    owners = _owners(spec, world_size)
    _check_local_experts(local_experts, spec, world_size, rank)

    batch = value.shape[0]
    width = spec.d_model
    capacity = expert_capacity(batch, spec.top_k, spec.experts, capacity_factor)

    ids, gates = route(value, w_router, top_k=spec.top_k)
    sends = np.zeros(world_size, dtype=np.int64)
    for token in range(batch):
        for choice in range(spec.top_k):
            sends[_owner_for(owners, int(ids[token, choice]), token)] += 1
    if fixed_buffer:
        seg = batch * spec.top_k
    elif world_size == 1:
        seg = int(sends[0])
    else:
        # 变长：先换 counts，取全局最大作为段长（所有 rank 算出的矩阵相同）。
        seg = int(_exchange_send_counts(collective, sends, world_size).max())
    if seg < 1:
        raise RuntimeError(f"交换后段长为 {seg}，至少需要 1 行")

    # 每行 = [token (D) | gate | expert_id | 本地 token 下标]
    payload = np.zeros((world_size * seg, width + 3), dtype=np.float32)
    payload[:, width + 2] = -1.0  # 空槽：token 下标为 -1

    counters = np.zeros(world_size, dtype=np.int64)
    for token in range(batch):
        for choice in range(spec.top_k):
            expert = int(ids[token, choice])
            target = _owner_for(owners, expert, token)
            slot = int(counters[target])
            counters[target] += 1
            row = target * seg + slot
            payload[row, :width] = value[token]
            payload[row, width] = gates[token, choice]
            payload[row, width + 1] = expert
            payload[row, width + 2] = token

    received = np.asarray(collective.all_to_all(payload), dtype=np.float32)
    if received.shape != payload.shape:
        raise RuntimeError(
            f"dispatch 的回包形状 {received.shape} 与发送的 {payload.shape} 不一致"
        )

    owned = [expert for expert in range(spec.experts) if rank in owners[expert]]
    back = np.zeros((world_size * seg, width), dtype=np.float32)
    assigned = {expert: 0 for expert in owned}
    dropped = 0
    for row in range(received.shape[0]):
        token = int(received[row, width + 2])
        if token < 0:
            continue
        expert = int(received[row, width + 1])
        if rank not in owners[expert]:
            raise RuntimeError(
                f"rank {rank} 收到专家 {expert} 的 token，"
                f"但持有它的是 {owners[expert]}"
            )
        # 容量按接收顺序裁剪：溢出者不计算，combine 回包保持 0（贡献为 0）。
        if assigned[expert] >= capacity:
            dropped += 1
            continue
        assigned[expert] += 1
        out = _mlp(received[row, :width], local_experts[expert], spec.activation)
        back[row] = received[row, width] * out.astype(np.float32)

    combined = np.asarray(collective.all_to_all(back), dtype=np.float32)
    if combined.shape != back.shape:
        raise RuntimeError(
            f"combine 的回包形状 {combined.shape} 与发送的 {back.shape} 不一致"
        )

    out = np.zeros((batch, width), dtype=np.float32)
    for target in range(world_size):
        for slot in range(seg):
            row = target * seg + slot
            token = int(payload[row, width + 2])
            if token < 0:
                continue
            out[token] += combined[row]
    if not return_stats:
        return out
    return out, DispatchStats(
        capacity=capacity,
        kept=sum(assigned.values()),
        dropped=dropped,
        assigned=tuple(assigned[expert] for expert in owned),
    )
