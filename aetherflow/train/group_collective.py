"""子组集合通信：在一张全局 collective 上取"只属于我这一组"的视图。

FSDP 的 HSDP 把 world 切成"组内分片 + 组间复制"：组内 rank 共享同一份完整
参数的分片，组与组之间是数据并行副本。``Zero3Rank`` 只认全局 ``world_size``，
所以需要一层组视图——它对外暴露组内 ``rank`` / ``world_size``，让
``Zero3Rank`` 以为自己在跑一个更小的 world。

**不引入新原语。** 组内 ``all_gather`` 用全局 ``all_gather`` 后只取组成员的段；
组内 ``reduce_scatter`` 用全局 ``all_reduce`` 求和后取本 rank 在组内的那一段。
代价是**带宽按全局 world_size**，不是组大小——这是正确性优先的参考实现；
要省这层带宽，得让传输层认识"组"，那是另一件事。

**reduce_scatter 的口径。** 返回的是"全局平均的完整梯度"里本 rank 的那一段，
再乘 ``group_size / global_world``。乘这个系数的原因是 ``Zero3Rank.step`` 在
``reduction="mean"`` 时会再除一次 ``world_size``（它以为 world_size 是组大小）；
先乘后除，最终得到的正是全局平均。测试按这个口径手算期望。

**依赖。** ``base`` 需要 ``all_gather`` 与 ``all_reduce``（``LoopbackWorld`` 的
collective、``NcclHostCollective`` 都有；主机中转的 ``HostCollective`` 只有
``all_reduce`` / ``all_to_all``，不能直接当 base）。
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from ._arrays import array_module

__all__ = ["GroupCollective"]


class GroupCollective:
    """``members`` 是组内全局 rank 列表（升序）；``rank`` 是调用者的全局 rank。"""

    def __init__(
        self, base: Any, members: Iterable[int], rank: int
    ) -> None:
        for name in ("all_gather", "all_reduce"):
            if not callable(getattr(base, name, None)):
                raise TypeError(
                    f"GroupCollective 的 base 需要 {name}()，"
                    f"{type(base).__name__} 没有"
                )
        self.base = base
        self.members = tuple(int(member) for member in members)
        if not self.members:
            raise ValueError("members 不能为空")
        self.global_rank = int(rank)
        if self.global_rank not in self.members:
            raise ValueError(
                f"rank {self.global_rank} 不在 members {self.members} 里"
            )
        self.rank = self.members.index(self.global_rank)
        self.world_size = len(self.members)
        self.global_world = int(getattr(base, "world_size", 0))
        if self.global_world <= 0:
            raise TypeError(
                f"base 必须暴露正的 world_size，得到 {self.global_world!r}"
            )
        for member in self.members:
            if not 0 <= member < self.global_world:
                raise ValueError(
                    f"members 里的 rank {member} 越界：world_size={self.global_world}"
                )

    def all_gather(self, send: Any, recv: Any) -> np.ndarray:
        """组内 all_gather：全局收齐后只取组成员的段，按成员顺序写入 ``recv``。"""
        xp = array_module(send)
        if array_module(recv) is not xp:
            raise TypeError(
                "all_gather 的发送与接收缓冲必须在同一个数组模块上"
                "（都主机或都设备）"
            )
        source = xp.asarray(send)
        chunk = int(source.size)
        target = xp.asarray(recv)
        expected = chunk * self.world_size
        if int(target.size) != expected:
            raise ValueError(
                f"all_gather 的接收缓冲需要 {expected} 个元素"
                f"（{chunk} × 组内 {self.world_size}），得到 {int(target.size)}"
            )
        full = xp.empty(self.global_world * chunk, dtype=source.dtype)
        self.base.all_gather(source, full)
        for index, member in enumerate(self.members):
            target[index * chunk : (index + 1) * chunk] = full[
                member * chunk : (member + 1) * chunk
            ]
        return recv

    def reduce_scatter(
        self, send: Any, recv: Any, *, op: str = "sum"
    ) -> np.ndarray:
        """组内 reduce_scatter，口径是"全局平均梯度里本组本段"。"""
        if op not in ("sum", "mean"):
            raise ValueError(f"op 必须是 sum / mean，收到 {op!r}")
        xp = array_module(send)
        if array_module(recv) is not xp:
            raise TypeError(
                "reduce_scatter 的发送与接收缓冲必须在同一个数组模块上"
                "（都主机或都设备）"
            )
        source = xp.asarray(send)
        target = xp.asarray(recv)
        segment = int(target.size)
        expected = segment * self.world_size
        if int(source.size) != expected:
            raise ValueError(
                f"reduce_scatter 的发送缓冲需要 {expected} 个元素"
                f"（每段 {segment} × 组内 {self.world_size}），得到 {int(source.size)}"
            )
        total = xp.asarray(self.base.all_reduce(source, op="sum"))
        if total.size != source.size:
            raise ValueError(
                f"all_reduce 返回的长度 {total.size} 与发送的 {source.size} 不一致"
            )
        scaled = total * (self.world_size / float(self.global_world))
        target[...] = scaled[self.rank * segment : (self.rank + 1) * segment]
        if op == "mean":
            target[...] = target / float(self.world_size)
        return recv

    def all_reduce(self, array: Any, *, op: str = "sum") -> np.ndarray:
        """组视图上的 all_reduce 仍是全局的：HSDP 的组间平均要的就是这个。"""
        return self.base.all_reduce(array, op=op)

    def __repr__(self) -> str:
        return (
            f"GroupCollective(members={self.members}, "
            f"rank={self.global_rank}, global_world={self.global_world})"
        )
