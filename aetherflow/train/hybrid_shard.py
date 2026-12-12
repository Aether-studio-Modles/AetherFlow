"""HSDP 参考实现：组内 ZeRO-3 参数分片 + 组间数据并行副本。

FSDP 的混合分片（HSDP）把 world 切成 ``replica_size`` 个复制组，每组
``shard_size`` 个 rank 共同持有一份完整参数的分片。``Zero3Rank`` 已经是
"组内分片"的完整实现（分片、AllGather、ReduceScatter、存档），这里只补两件事：

1. 一张 :class:`~aetherflow.train.group_collective.GroupCollective` 组视图，让
   ``Zero3Rank`` 以为自己在跑 ``shard_size`` 的 world；
2. 对外的 rank 记账（``shard_id`` / ``replica_id``）与全局平均口径。

**梯度口径。** 每个 rank 用完整参数算出完整梯度；组视图的
``reduce_scatter`` 先把四组梯度求和成全局平均、再取本 rank 在组内的那一段。
所以一次更新后，同 ``shard_id`` 的所有副本逐位相同——这正是 HSDP 想要的：
组内分片省显存，组间副本是数据并行。

**边界。**
- 通信量按全局 ``world_size``（组视图用全局 all_gather / all_reduce 实现），
  不是按组大小省下来的。正确性优先，带宽优化留给"传输层认识组"的那一步。
- 存档仍用 ``Zero3Rank.save_shard``：每个 rank 一个文件，``save_shard`` 的 meta
  里 rank 是**组内** ``shard_id``。同 ``shard_id`` 的副本内容相同，文件名由
  调用方带上 ``replica_id`` 即可；跨 world 迁移仍走 ``shard_io``。
- 不做"组间参数校验"：副本由同一次更新保持同步，额外比对会掩盖真正的 bug。
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, MutableMapping, Optional, Sequence

import numpy as np

from .group_collective import GroupCollective
from .optim import Optimizer
from .zero3 import Zero3Rank

__all__ = ["HybridShardRank"]


class HybridShardRank:
    """一个 rank 上的 HSDP 状态：组内分片 + 组间副本。

    ``rank`` 是全局 rank，``world_size = replica_size * shard_size``；分片按
    ``rank % shard_size``（组内位置）切，复制组按 ``rank // shard_size`` 分。
    """

    def __init__(
        self,
        params: MutableMapping[str, np.ndarray],
        factory: Callable[[MutableMapping[str, np.ndarray]], Optimizer],
        *,
        rank: int,
        world_size: int,
        shard_size: int,
        collective: Any,
    ) -> None:
        if isinstance(shard_size, bool) or not isinstance(shard_size, int):
            raise TypeError(f"shard_size 必须是 int，收到 {shard_size!r}")
        if shard_size < 1:
            raise ValueError(f"shard_size 必须 >= 1，得到 {shard_size}")
        if isinstance(world_size, bool) or not isinstance(world_size, int):
            raise TypeError(f"world_size 必须是 int，收到 {world_size!r}")
        if world_size % shard_size != 0:
            raise ValueError(
                f"world_size={world_size} 不能被 shard_size={shard_size} 整除；"
                "HSDP 要求 world 切成整数个复制组"
            )
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError(f"rank 必须是 int，收到 {rank!r}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank={rank} 越界：world_size={world_size}")

        self._rank = rank
        self._world_size = world_size
        self._shard_size = shard_size
        self._replica_size = world_size // shard_size
        self._shard_id = rank % shard_size
        self._replica_id = rank // shard_size
        self._global = collective
        # 支持 split 的传输层（NcclDeviceCollective）直接拆出组内子通信子，
        # 带宽按组大小；否则退回"全局集合 + 取段"的参考实现（带宽按全局）。
        self._uses_split = callable(getattr(collective, "split", None))
        if self._uses_split:
            self._group = collective.split(
                color=self._replica_id, key=self._shard_id
            )
        else:
            members = [
                self._replica_id * shard_size + index
                for index in range(shard_size)
            ]
            self._group = GroupCollective(collective, members, rank)
        self._zero = Zero3Rank(
            params,
            factory,
            rank=self._shard_id,
            world_size=shard_size,
            collective=self._group,
        )

    # -- 记账 ---------------------------------------------------------

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def shard_size(self) -> int:
        return self._shard_size

    @property
    def replica_size(self) -> int:
        return self._replica_size

    @property
    def shard_id(self) -> int:
        return self._shard_id

    @property
    def replica_id(self) -> int:
        return self._replica_id

    @property
    def shards(self) -> Mapping[str, np.ndarray]:
        return self._zero.shards

    @property
    def optimizer(self) -> Optimizer:
        return self._zero.optimizer

    # -- 前向 / 更新 ---------------------------------------------------

    def materialize(
        self, names: Optional[Sequence[str]] = None
    ) -> Mapping[str, np.ndarray]:
        """组内 AllGather 拼回完整参数（副本），``release`` 之前复用缓存。"""
        return self._zero.materialize(names)

    def release(self, names: Optional[Sequence[str]] = None) -> None:
        self._zero.release(names)

    def step(
        self, grads: Mapping[str, np.ndarray], *, reduction: str = "mean"
    ) -> None:
        """组内 reduce_scatter 出分片梯度，组间 all_reduce 后按全局平均更新。"""
        hook = self._sync_replicas if self._uses_split else None
        self._zero.step(grads, reduction=reduction, before_update=hook)

    def _sync_replicas(self, local: Mapping[str, Any]) -> Mapping[str, Any]:
        """跨复制组把各分片梯度求和再取全局平均；``replica_size == 1`` 时原样返回。

        全局 ``all_reduce`` 会把**每个复制组里的每一份**都加起来：组内
        ReduceScatter 已经得到组内平均，全局和等于 ``replica_size × Σ组``，
        再除以全局 world（``replica_size × shard_size``）才是全局平均。
        """
        if self._replica_size <= 1:
            return local
        scaled: dict = {}
        for name, piece in local.items():
            self._global.all_reduce(piece, op="sum")
            scaled[name] = piece / float(self._world_size)
        return scaled

    # -- 存档 ---------------------------------------------------------

    def shard_state(self) -> dict:
        state = dict(self._zero.shard_state())
        state["hybrid"] = {
            "global_rank": self._rank,
            "world_size": self._world_size,
            "shard_size": self._shard_size,
            "replica_size": self._replica_size,
            "shard_id": self._shard_id,
            "replica_id": self._replica_id,
        }
        return state

    def save_shard(self, path: Any) -> str:
        """转发 ``Zero3Rank.save_shard``；文件名请由调用方带上 ``replica_id``。"""
        return self._zero.save_shard(path)

    def load_shard(self, path: Any) -> None:
        self._zero.load_shard(path)

    def load_state(self, state: Mapping[str, Any]) -> None:
        hybrid = state.get("hybrid")
        if hybrid is not None:
            if int(hybrid.get("shard_size", -1)) != self._shard_size:
                raise ValueError(
                    f"存档的 shard_size {hybrid.get('shard_size')} 与当前的 "
                    f"{self._shard_size} 不一致"
                )
            if int(hybrid.get("world_size", -1)) != self._world_size:
                raise ValueError(
                    f"存档的 world_size {hybrid.get('world_size')} 与当前的 "
                    f"{self._world_size} 不一致"
                )
        self._zero.load_state(state)

    def __repr__(self) -> str:
        return (
            f"HybridShardRank(rank={self._rank}, world_size={self._world_size}, "
            f"shard={self._shard_id}/{self._shard_size}, "
            f"replica={self._replica_id}/{self._replica_size})"
        )
