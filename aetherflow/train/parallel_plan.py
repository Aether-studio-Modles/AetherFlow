"""三维并行的 rank 布局与通信组划分：DP × TP × PP。

数据并行、张量并行、流水并行各自都有实现，但它们此前是**互斥**的：一个
进程要么跑 ``DataParallelTrainer``（单进程切多卡），要么跑
``TensorParallelBlock``（一层内切参数），要么跑 ``PipelineTrainer``（按段
切卡）。真训大模型时三者要同时开着，第一件事就是回答"我是谁、我要和谁
通信"——本模块只做这件事：**纯函数**的 rank 映射与组划分，不建通信子、
不发消息。

**rank 布局（本模块唯一的约定）。** 让流水段在单机内相邻、张量并行的
rank 紧挨着，数据并行的副本排在最外层：

    rank = dp_rank * (tp * pp) + tp_rank * pp + pp_rank

即 ``pp`` 变化最快（相邻 rank 是前后两段，段间 P2P 走最短路径），``tp``
次之（AllReduce 的组在拓扑上尽量集中），``dp`` 最慢（副本之间的一次
AllReduce 数量最少但跨机概率最高）。这不是唯一正确的排法，但一旦选定就
必须全局一致：反过来的话，"rank i 的上一段是 rank i-1"不成立，段间
握手会对不上。

**三个组。** 对任意 rank，三个坐标各自固定两个、放开一个：

- ``tp`` 组：固定 ``dp_rank`` / ``pp_rank``，放开 ``tp_rank``。组内做
  激活的 AllReduce 与反向的部分和归约。
- ``pp`` 组：固定 ``dp_rank`` / ``tp_rank``，放开 ``pp_rank``。组成员在
  本布局下是**连续的 rank**，段间只传一个激活张量（P2P）。
- ``dp`` 组：固定 ``tp_rank`` / ``pp_rank``，放开 ``dp_rank``。组内做
  梯度的 AllReduce。

**怎么接到现有实现。** 本模块给出每个组的成员列表与"我在组内排第几"，
通信子仍由 ``nccl.init_rank`` / ``NcclComm`` 建：

    plan = ParallelPlan(dp=2, tp=4, pp=8)
    group = plan.group("tp", rank)
    comm = NcclComm(group.position, group.size, tp_uid)

每个组要各自一份 ``ncclUniqueId``：``tp`` / ``dp`` 组内用它跑 AllReduce，
``pp`` 组内用它跑相邻段之间的点对点。uid 只能由组内 rank 0 生成，跨机
分发走 ``train/distributed.py`` 的 ``UniqueIdServer`` / ``fetch_unique_id``
（按组各起一个服务，端口不同）。单进程多卡的 ``DataParallelTrainer``
用的是一组 ``ncclCommInitAll`` 的通信子，与本模块的"每进程一卡"布局
不是同一套，不能混用。

**为什么单独成一个模块。** 组划分错了不会报错，只会让两段之间少一次
归约或多算一份梯度，症状是"训练能跑但收敛不对"。因此这里把映射写成
可单测的纯函数，并把所有越界 / 非法组合挡在构造期。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

__all__ = ["ParallelGroup", "ParallelPlan"]


def _check_dim(value: object, name: str) -> int:
    """维度必须是 >= 1 的 int；bool 是 int 的子类，单独拒绝。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 必须是 int，收到 {type(value).__name__}: {value!r}")
    if value < 1:
        raise ValueError(f"{name} 必须 >= 1，收到 {value}")
    return value


@dataclass(frozen=True)
class ParallelGroup:
    """一个通信组：成员（全局 rank）、本 rank 在组内的位置、组大小。"""

    name: str
    members: Tuple[int, ...]
    position: int

    @property
    def size(self) -> int:
        return len(self.members)

    def __post_init__(self) -> None:
        if self.name not in ("dp", "tp", "pp"):
            raise ValueError(f"组名必须是 dp / tp / pp，收到 {self.name!r}")
        if not self.members:
            raise ValueError("组成员不能为空")
        if len(set(self.members)) != len(self.members):
            raise ValueError(f"{self.name} 组里有重复 rank: {self.members}")
        if not 0 <= self.position < len(self.members):
            raise ValueError(
                f"position={self.position} 越界：{self.name} 组只有 "
                f"{len(self.members)} 个成员"
            )


class ParallelPlan:
    """``dp × tp × pp`` 的 rank 布局；构造完即可反复查询。

    三个维度都可以取 1，``ParallelPlan(1, 1, 1)`` 是单进程退化情形。
    """

    def __init__(self, dp: int = 1, tp: int = 1, pp: int = 1) -> None:
        self.dp = _check_dim(dp, "dp")
        self.tp = _check_dim(tp, "tp")
        self.pp = _check_dim(pp, "pp")
        self.world_size = self.dp * self.tp * self.pp

    # -- rank ↔ 坐标 ---------------------------------------------------

    def rank_of(self, dp_rank: int, tp_rank: int, pp_rank: int) -> int:
        """三个坐标 → 全局 rank。任一坐标越界都在这里报错。"""
        self._check_coord(dp_rank, "dp_rank", self.dp)
        self._check_coord(tp_rank, "tp_rank", self.tp)
        self._check_coord(pp_rank, "pp_rank", self.pp)
        return dp_rank * (self.tp * self.pp) + tp_rank * self.pp + pp_rank

    def decompose(self, rank: int) -> Tuple[int, int, int]:
        """全局 rank → ``(dp_rank, tp_rank, pp_rank)``。"""
        self._check_rank(rank)
        span = self.tp * self.pp
        dp_rank, rest = divmod(rank, span)
        tp_rank, pp_rank = divmod(rest, self.pp)
        return dp_rank, tp_rank, pp_rank

    # -- 三个组 --------------------------------------------------------

    def dp_group(self, rank: int) -> Tuple[int, ...]:
        """同一份模型副本（同 tp / pp 坐标）的全部 rank。"""
        _, tp_rank, pp_rank = self.decompose(rank)
        return tuple(self.rank_of(d, tp_rank, pp_rank) for d in range(self.dp))

    def tp_group(self, rank: int) -> Tuple[int, ...]:
        """同一段、同一副本内做张量并行的全部 rank。"""
        dp_rank, _, pp_rank = self.decompose(rank)
        return tuple(self.rank_of(dp_rank, t, pp_rank) for t in range(self.tp))

    def pp_group(self, rank: int) -> Tuple[int, ...]:
        """同一副本、同一张量并行位置上、按段排列的全部 rank。"""
        dp_rank, tp_rank, _ = self.decompose(rank)
        return tuple(self.rank_of(dp_rank, tp_rank, p) for p in range(self.pp))

    def group(self, name: str, rank: int) -> ParallelGroup:
        """按组名取 ``ParallelGroup``（含组内位置）。"""
        if name == "dp":
            members = self.dp_group(rank)
        elif name == "tp":
            members = self.tp_group(rank)
        elif name == "pp":
            members = self.pp_group(rank)
        else:
            raise ValueError(f"组名必须是 dp / tp / pp，收到 {name!r}")
        return ParallelGroup(name=name, members=members, position=members.index(rank))

    def groups(self, rank: int) -> Dict[str, ParallelGroup]:
        """一次取齐三个组，键顺序固定为 ``dp`` / ``tp`` / ``pp``。"""
        return {name: self.group(name, rank) for name in ("dp", "tp", "pp")}

    # -- 校验 ----------------------------------------------------------

    @staticmethod
    def _check_coord(value: object, name: str, size: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{name} 必须是 int，收到 {type(value).__name__}: {value!r}"
            )
        if not 0 <= value < size:
            raise ValueError(f"{name}={value} 越界：该维大小是 {size}")

    def _check_rank(self, rank: object) -> None:
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError(
                f"rank 必须是 int，收到 {type(rank).__name__}: {rank!r}"
            )
        if not 0 <= rank < self.world_size:
            raise ValueError(
                f"rank={rank} 越界：world_size={self.world_size} "
                f"(dp={self.dp}, tp={self.tp}, pp={self.pp})"
            )

    def __repr__(self) -> str:
        return (
            f"ParallelPlan(dp={self.dp}, tp={self.tp}, pp={self.pp}, "
            f"world_size={self.world_size})"
        )
