"""专家权重的跨 rank 迁移：把专家从旧持有者搬到新持有者。

``placement`` / ``replicas`` 决定"哪个 rank 持有哪些专家"，但训练中途换布局时
权重不会自己长腿——这里补搬迁这一步：对每个持有者发生变化的专家跑一次
``all_to_all``，源 rank 把权重放进"发往目标 rank"的段，目标 rank 收到后拼回
四件套。所有 rank 按专家 id 顺序参与（不参与迁移的专家直接跳过），所以每个
rank 的调用序列一致，不需要额外协商。

    new_local = migrate_experts(collective, local, spec, (1, 1), rank=rank, world_size=2)
    spec = dataclasses.replace(spec, placement=(1, 1))

**边界。**
- 只支持单副本布局（``placement`` 语义）：``spec.replicas`` 非空时显式拒绝——
  复制场景的迁移要决定"哪个副本留下、哪个搬走"，是另一条策略。
- 一次迁移只搬一个维度的布局变化；目标布局由调用方构造新 ``spec`` 并自行
  保证与返回的权重一致（函数只搬权重，不改 ``spec``）。
- 迁移本身不校验"目标布局是否合法"（例如某个 rank 拿空）；``dispatch_combine``
  在入口会按新 ``spec`` 校验本地专家。
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import numpy as np

from .expert_parallel import (
    ExpertParallelSpec,
    ExpertWeights,
    _check_local_experts,
    _owners,
)

__all__ = ["migrate_experts", "migrate_replicated"]


def _expert_elements(spec: ExpertParallelSpec) -> int:
    """一个专家四件套的元素总数。"""
    return (
        spec.d_model * spec.d_ff
        + spec.d_ff
        + spec.d_ff * spec.d_model
        + spec.d_model
    )


def _flatten(weights: ExpertWeights) -> np.ndarray:
    w1, b1, w2, b2 = weights
    return np.concatenate(
        [
            np.asarray(w1, dtype=np.float32).ravel(),
            np.asarray(b1, dtype=np.float32).ravel(),
            np.asarray(w2, dtype=np.float32).ravel(),
            np.asarray(b2, dtype=np.float32).ravel(),
        ]
    )


def _unflatten(flat: np.ndarray, spec: ExpertParallelSpec) -> ExpertWeights:
    offset = 0
    w1 = flat[offset : offset + spec.d_model * spec.d_ff].reshape(
        spec.d_model, spec.d_ff
    )
    offset += spec.d_model * spec.d_ff
    b1 = flat[offset : offset + spec.d_ff].copy()
    offset += spec.d_ff
    w2 = flat[offset : offset + spec.d_ff * spec.d_model].reshape(
        spec.d_ff, spec.d_model
    )
    offset += spec.d_ff * spec.d_model
    b2 = flat[offset : offset + spec.d_model].copy()
    return (
        w1.copy(),
        b1,
        w2.copy(),
        b2,
    )


def migrate_experts(
    collective: Any,
    local_experts: Mapping[int, ExpertWeights],
    spec: ExpertParallelSpec,
    placement: Tuple[int, ...],
    *,
    rank: int,
    world_size: int,
) -> Dict[int, ExpertWeights]:
    """把本地专家迁到 ``placement`` 指定的新持有者，返回本 rank 的新权重表。"""
    if spec.replicas is not None:
        raise NotImplementedError(
            "复制布局的专家迁移需要决定「哪个副本留下」的策略；"
            "migrate_experts 只支持单副本（placement）布局"
        )
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise TypeError(f"rank 必须是 int，收到 {rank!r}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank={rank} 越界：world_size={world_size}")
    try:
        target_placement = tuple(int(owner) for owner in placement)
    except TypeError as exc:
        raise TypeError(f"placement 必须是整数序列，得到 {placement!r}") from exc
    if len(target_placement) != spec.experts:
        raise ValueError(
            f"placement 的长度必须等于专家数 {spec.experts}，"
            f"得到 {len(target_placement)}"
        )
    for owner in target_placement:
        if not 0 <= owner < world_size:
            raise ValueError(f"placement 里的 rank {owner} 越界：world_size={world_size}")

    _check_local_experts(local_experts, spec, world_size, rank)
    current = _owners(spec, world_size)
    width = _expert_elements(spec)
    result: Dict[int, ExpertWeights] = {}
    for expert in range(spec.experts):
        source = current[expert][0]
        target = target_placement[expert]
        if source == target:
            if rank == source:
                result[expert] = local_experts[expert]
            continue
        payload = np.zeros(world_size * width, dtype=np.float32)
        if rank == source:
            payload[target * width : (target + 1) * width] = _flatten(
                local_experts[expert]
            )
        received = np.asarray(collective.all_to_all(payload), dtype=np.float32)
        if received.shape != payload.shape:
            raise RuntimeError(
                f"迁移专家 {expert} 的回包形状 {received.shape} 与发送的 "
                f"{payload.shape} 不一致"
            )
        if rank == target:
            result[expert] = _unflatten(
                received[source * width : (source + 1) * width], spec
            )
    return result


def migrate_replicated(
    collective: Any,
    local_experts: Mapping[int, ExpertWeights],
    spec: ExpertParallelSpec,
    replicas: Tuple[Tuple[int, ...], ...],
    *,
    rank: int,
    world_size: int,
) -> Dict[int, ExpertWeights]:
    """把本地专家迁到 ``replicas`` 指定的新持有者集合，允许增删副本。

    对每个专家：旧持有者集合与新集合相同就保留；否则取旧集合里最小的 rank 做
    源，把权重播到新集合的每一段（``all_to_all`` 一次），新集合里的 rank 从
    源段取回。源也落在新集合里时会把同一份权重覆盖写一遍，值不变。

    所有 rank 按专家 id 顺序参与，不迁移的专家跳过；``replicas`` 的合法性
    （长度、每项非空、rank 范围、无重复）在入口校验。
    """
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise TypeError(f"rank 必须是 int，收到 {rank!r}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank={rank} 越界：world_size={world_size}")
    try:
        target = tuple(tuple(int(owner) for owner in item) for item in replicas)
    except TypeError as exc:
        raise TypeError(
            f"replicas 必须是「每专家一个 rank 元组」的序列，收到 {replicas!r}"
        ) from exc
    if len(target) != spec.experts:
        raise ValueError(
            f"replicas 的长度必须等于专家数 {spec.experts}，得到 {len(target)}"
        )
    for expert, owners in enumerate(target):
        if not owners:
            raise ValueError(f"专家 {expert} 的副本列表不能为空")
        if len(set(owners)) != len(owners):
            raise ValueError(f"专家 {expert} 的副本列表有重复 rank：{owners}")
        for owner in owners:
            if not 0 <= owner < world_size:
                raise ValueError(
                    f"replicas[{expert}] 里的 rank {owner} 越界："
                    f"world_size={world_size}"
                )

    _check_local_experts(local_experts, spec, world_size, rank)
    current = _owners(spec, world_size)
    width = _expert_elements(spec)
    result: Dict[int, ExpertWeights] = {}
    for expert in range(spec.experts):
        old_members = current[expert]
        new_members = target[expert]
        if set(old_members) == set(new_members):
            if rank in old_members:
                result[expert] = local_experts[expert]
            continue
        source = min(old_members)
        payload = np.zeros(world_size * width, dtype=np.float32)
        if rank == source:
            flat = _flatten(local_experts[expert])
            for owner in new_members:
                payload[owner * width : (owner + 1) * width] = flat
        received = np.asarray(collective.all_to_all(payload), dtype=np.float32)
        if received.shape != payload.shape:
            raise RuntimeError(
                f"迁移专家 {expert} 的回包形状 {received.shape} 与发送的 "
                f"{payload.shape} 不一致"
            )
        if rank in new_members:
            result[expert] = _unflatten(
                received[source * width : (source + 1) * width], spec
            )
    return result
