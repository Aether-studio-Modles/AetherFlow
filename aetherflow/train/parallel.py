"""多卡：跨卡拷贝与数据并行的最小闭环。

这一层**不新增执行机制**，也不新增内核。它只回答两个此前空缺的问题：

1. **一块卡上的数组怎么到另一块卡上。** 后端契约（``DeviceManagerContract``）
   只有枚举、查询与切换，没有拷贝——5.169 明确把"跨卡复用"留给调用方。
   这里给出唯一的入口 :func:`copy_across_devices`：默认经主机中转
   （D2H → H2D），对 CUDA / HIP 的语义完全一致；不提供隐式的 peer-to-peer，
   因为那要求两块卡可互访、且失败时的回退会掩盖"哪一步降级了"。
2. **一次前向反向怎么摊到多块卡上。** :class:`DataParallelTrainer` 把一批
   数据按第 0 维切成 ``world_size`` 份，每块卡上放一份**独立的参数副本**，
   各跑一次前向与反向，梯度回到主机做求和 / 平均，再由优化器更新主机侧的
   ``ParameterStore``，最后把新参数写回每块卡的副本。

**这不是性能并行。** 同一个进程里依次切卡执行，收益只有"这批数据能用上多块
卡的显存与算力总量"，没有并发重叠；真正的并行需要多进程 / 多流，属于后续
工作。之所以先做串行闭环，是因为它把"多卡训练是否正确"与"通信是否高效"
拆开了：数值对了，再谈重叠。

**集合通信到哪一级，写在声明里。** :func:`collective_support` 返回
``CollectiveSupport``：5.331 起判据是"NCCL / RCCL 能不能加载"——能就声明
``device_allreduce=True``，数据并行默认走设备侧；加载不到才经主机中转。
``overlap`` 声明的是"设备态集合调用能否与反向计算交错"，它仍恒为 False：
设备态的反向是整图 capture / replay，没有"某个桶就绪"的时刻。主机态的桶间
并发是另一个开关（``DistributedDataParallel(overlap=True)``，5.302），不进
这份声明。单进程多卡的设备侧归约由
``nccl_device_collective(backend, devices)`` 提供（``ncclCommInitAll`` +
每卡原地 AllReduce），``DataParallelTrainer(collective="auto")`` 在库可用时
自动调用它，不再要求注入。库缺失却显式要 ``collective="device"`` 时抛
``DeviceCollectiveUnavailable`` 并带上"为什么不行"——不静默降级回主机路径，
否则调用方会以为通信留在设备上。provider 契约见 ``DeviceAllReduce``：
归约留在设备上，只把结果拉回主机一次，D2H 的字节数从"每卡一份整梯度"降到
"一份整梯度"。每 rank 一个进程的 DDP 由 ``NcclDeviceCollective.from_env``
自建 ``ncclCommInitRank``（``world_size == 1`` 走直通对象），不能用
``ncclCommInitAll`` 的那组 communicator。

**代价如实写在接口上。** ``set_device`` 是丢弃而不是迁移旧卡缓存（5.169），
所以每切一次卡，旧卡上的编译产物与捕获计划都会作废。这个循环因此不适合
小模型；它适合"一步的计算量远大于重新编译 / 重新上传"的规模。参数副本也
是每步整份重传，不做原地增量写——正确性优先，等真机数据再谈优化。

**损失必须是按样本求均值。** 数据并行在主机侧只做"逐卡损失取平均"与
"逐卡梯度取平均"，这两步与"合并 batch 跑一次"逐位等价的前提是：每块卡拿到
的样本数相同，且图内损失对 batch 求的是均值（``mse`` / ``softmax_cross_entropy``
都是）。batch 不能被 ``world_size`` 整除时显式报错，不丢尾样本。

**图按每卡 batch 构图。** 执行器只认静态形状，所以 ``graph`` 的第 0 维是
"分片后的大小"，总 batch 才是 ``world_size`` 倍。例如两块卡、图声明
``x[B, K]`` 时，``step`` 要收到 ``2B`` 条样本；分片后正好 ``B`` 条，与图的
静态形状对上。写成"图声明总 batch、运行期再切"不可能：静态图不允许执行期
改形状。
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import queue
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..backends.contracts import DeviceManagerContract
from ..ir.grad import backward
from ..ir.graph import Graph
from .loop import Trainer
from .optim import Optimizer
from .params import ParameterStore
from .sharded import ShardedOptimizer

__all__ = [
    "copy_across_devices",
    "allreduce",
    "allreduce_grads",
    "collective_support",
    "CollectiveSupport",
    "DeviceAllReduce",
    "DeviceCollectiveUnavailable",
    "DataParallelTrainer",
    "DistributedDataParallel",
    "DEFAULT_BUCKET_BYTES",
]

_REDUCTIONS = ("mean", "sum")

#: 梯度桶上限（字节）。与 PyTorch DDP 同量级：桶越大，集合调用次数越少，
#: 但拼接临时量与"等最慢的桶"的尾部也越大。25 MB 在 100G 网卡上是几十微秒
#: 的传输，足够把每次调用的固定开销摊薄。
DEFAULT_BUCKET_BYTES = 25 << 20


#: 设备侧归约契约：``provider(per_device, target_device, reduction=...)``。
#: ``per_device`` 是"设备号 → {参数名: **留在设备上的**数组}"；返回值必须
#: 恰好覆盖同一组名字，且每个数组都落在 ``target_device`` 上。调用方只把
#: 归约结果拉回主机一次（而不是每卡各拉一次），通信量的差额就在这里。
DeviceAllReduce = Callable[..., Mapping[str, Any]]


class DeviceCollectiveUnavailable(NotImplementedError):
    """请求了设备侧集合通信，但当前进程没有可用实现。

    刻意继承 ``NotImplementedError``：缺的是**能力**，不是参数写错。调用方
    该做的是退回主机路径（显式改成 ``collective="host"``）或接入 NCCL / RCCL，
    而不是去改参数重试。
    """


class _BucketReducer:
    """后台单线程：按"桶就绪"的顺序逐个归约，与后续反向计算重叠。

    为什么是单线程而不是线程池：集合调用必须**各 rank 同序**。桶的提交顺序
    由反向图的执行顺序决定，各 rank 图相同，所以顺序一致；并发提交会让
    发送顺序取决于调度，一侧先发 A 后发 B、另一侧反过来就会死锁。单线程
    FIFO 把顺序钉死，同时仍然让"归约在网络上跑"与"主线程算下一个桶"重叠。

    异常不吞：``finish()`` 重新抛出第一个失败；后台线程继续把已排队的桶
    处理完，避免留下等不到对端的 rank（能做的只有继续按序调用）。
    """

    def __init__(self, reduce_bucket: Callable[..., Mapping[str, Any]]) -> None:
        self._reduce_bucket = reduce_bucket
        self._queue: "queue.Queue[Any]" = queue.Queue()
        self._futures: List[Future] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(
        self, names: Sequence[str], arrays: Mapping[str, Any]
    ) -> None:
        future: Future = Future()
        self._futures.append(future)
        self._queue.put((future, names, arrays))

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            future, names, arrays = item
            try:
                future.set_result(self._reduce_bucket(names, arrays))
            except BaseException as exc:  # 交给 finish() 重新抛出
                future.set_exception(exc)

    def finish(self) -> Dict[str, np.ndarray]:
        """等全部桶归约完，按提交顺序合并成一个字典。"""
        self._queue.put(None)
        self._thread.join()
        merged: Dict[str, np.ndarray] = {}
        for future in self._futures:
            merged.update(future.result())
        self._futures = []
        return merged

    def abort(self) -> None:
        """异常路径：把已排队的桶做完，丢掉结果（避免下一轮错位）。"""
        self._queue.put(None)
        self._thread.join()
        self._futures = []


@dataclass(frozen=True)
class CollectiveSupport:
    """后端在集合通信上的能力声明。

    ``device_allreduce`` 为 False 时，多卡路径只能走主机中转归约。``overlap``
    声明的是"**设备态**集合调用能否与反向计算交错"，目前恒为 False：设备态反向
    是整图 capture / replay，没有"某个桶就绪"的时刻。主机态的桶间并发是独立
    开关（``DistributedDataParallel(overlap=True)``，5.302），不进这份声明，
    所以 False 不等于"完全没有重叠"。``reason`` 是给人读的"为什么不行"，
    空字符串只出现在全部能力都具备时。
    """

    device_allreduce: bool
    overlap: bool
    provider: Optional[str]
    reason: str


def collective_support(
    backend: Any, *, provider: Optional[DeviceAllReduce] = None
) -> CollectiveSupport:
    """查询后端能提供到哪一级集合通信。

    5.331 起设备侧归约是数据并行的**默认路径**：本机加载得到 NCCL / RCCL 时
    声明 ``device_allreduce=True``（单进程多卡由
    :func:`nccl_device_collective` 自建 ``ncclCommInitAll``，每进程一卡由
    :meth:`NcclDeviceCollective.from_env` 自建 ``ncclCommInitRank``）。库缺失
    才退回主机中转，并在这里如实说明。注入 ``provider`` 时声明随之变化——
    这条路径由调用方保证实现，本层只负责把契约校验住。
    """
    _check_multi_device_backend(backend)
    if provider is not None:
        if not callable(provider):
            raise TypeError(
                f"provider 必须是可调用对象，得到 {type(provider).__name__}"
            )
        name = getattr(provider, "name", type(provider).__name__)
        return CollectiveSupport(
            device_allreduce=True,
            overlap=False,
            provider=str(name),
            reason=(
                "设备侧归约由注入的 provider 提供；设备态与反向的重叠仍未实现："
                "反向是整图 capture / replay，没有「桶就绪」的时刻"
                "（主机态桶间并发见 DistributedDataParallel(overlap=True)）"
            ),
        )
    available, reason = _device_collective_reason()
    return CollectiveSupport(
        device_allreduce=available,
        overlap=False,
        provider="nccl" if available else None,
        reason=reason,
    )


def _device_collective_reason() -> Tuple[bool, str]:
    """说清本机能不能走设备侧归约，并把真实情况带出来。

    5.228 起 ``train/nccl.py`` 已经能加载 NCCL，5.244 起同一份绑定也认 RCCL；
    5.331 起数据并行默认接它（单进程多卡 ``ncclCommInitAll``、每进程一卡
    ``ncclCommInitRank``）。所以判据只剩"库能不能加载"：能 ⇒ 设备侧可用；
    不能 ⇒ 才经主机中转。理由里区分这两种情况，因为该做的事不同（装库 vs
    什么都不用做）。
    """
    from . import nccl

    try:
        label = "RCCL" if nccl.vendor() == "hip" else "NCCL"
        version = nccl.version_string()
    except nccl.NcclUnavailable:
        return (
            False,
            "设备侧集合通信（NCCL / RCCL）未接入：本机也加载不到这两套库；"
            "跨卡归约一律经主机中转（D2H → 主机求和 → H2D）；"
            "设备态与反向的重叠也未实现（主机态桶间并发见 5.302）",
        )
    return (
        True,
        f"{label} {version} 已接入数据并行默认路径：单进程多卡用 "
        "ncclCommInitAll（collective='device' 自动建），每进程一卡用 "
        "NcclDeviceCollective.from_env()（rank 0 分发 uid）；"
        "设备态与反向的重叠仍未实现（主机态桶间并发见 5.302）",
    )


class NcclDeviceAllReduce:
    """单进程多卡的设备侧 AllReduce：``ncclCommInitAll`` + 每卡一次原地归约。

    契约与注入式 provider 相同：``(per_device, target, *, reduction)`` 返回
    ``target`` 卡上的归约结果（名字 → 设备数组）。归约**原地**改写每张卡上
    的梯度，主机侧只付 ``DataParallelTrainer`` 统一取回的那一次 D2H——相比
    ``HostCollective`` 的"每卡 D2H → 主机求和 → 每卡 H2D"省掉两趟往返。

    ``reduction="mean"`` 在设备上补一次原地除法（``array /= world_size``），
    不复用 ``ncclAvg``：绑定刻意只登记 sum / prod / max / min，平均由调用方
    决定在哪一侧除。

    **适用范围**：一个进程切多张卡（``DataParallelTrainer``）。每个 rank 一个
    进程的多进程 DDP 仍用 ``ncclCommInitRank``，不能共享这组 communicator。
    """

    name = "nccl"

    def __init__(self, backend: Any, devices: Any) -> None:
        from . import nccl

        self.backend = backend
        self.devices = tuple(int(device) for device in devices)
        if not self.devices:
            raise ValueError("devices 不能为空")
        self.world_size = len(self.devices)
        self._comms = nccl.init_all(self.devices)

    def close(self) -> None:
        for comm in self._comms:
            comm.destroy()
        self._comms = []

    def __enter__(self) -> "NcclDeviceAllReduce":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __call__(
        self,
        per_device: Any,
        target: Any,
        *,
        reduction: str = "mean",
    ) -> Any:
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction 必须是 mean / sum，收到 {reduction!r}")
        names = tuple(sorted(per_device[target]))
        origin = self.backend.current_device()
        try:
            for name in names:
                for index, device in enumerate(self.devices):
                    self.backend.set_device(device)
                    self._comms[index].all_reduce(
                        per_device[device][name], op="sum", stream=0
                    )
            # 集合调用是异步的，但都排在默认流（stream=0）上；调用方随后的
            # 取回也是同步拷贝，按流序就能看到结果，不需要额外的设备同步。
            if reduction == "mean" and self.world_size > 1:
                for device in self.devices:
                    self.backend.set_device(device)
                    for name in names:
                        per_device[device][name] /= self.world_size
        finally:
            self.backend.set_device(origin)
        return {name: per_device[target][name] for name in names}


def nccl_device_collective(backend: Any, devices: Any) -> NcclDeviceAllReduce:
    """给 ``collective="device"`` 用的内置 provider（NCCL / RCCL）。

    没有可加载的库时抛 ``NcclUnavailable``（与 ``train.nccl`` 同一套判定），
    调用方据此退回 ``collective="host"``——这是能力缺失，不是参数错误。
    """
    return NcclDeviceAllReduce(backend, devices)


def _check_multi_device_backend(backend: Any) -> None:
    """多卡路径要求后端实现设备管理契约与三个数组方法。

    分开检查而不是只靠 ``isinstance``：契约只查方法存在性，缺 ``to_array``
    的实现在这里才会以 ``AttributeError`` 的形式炸在循环深处。
    """
    if not isinstance(backend, DeviceManagerContract):
        raise TypeError(
            "多卡路径需要实现 DeviceManagerContract 的后端"
            "（enumerate_devices / current_device / set_device），"
            f"{type(backend).__name__} 没有提供"
        )
    for name in ("execute", "to_array", "to_host"):
        if not callable(getattr(backend, name, None)):
            raise TypeError(
                f"多卡路径需要后端提供 {name}()，{type(backend).__name__} 没有"
            )


def _check_device_index(backend: Any, index: Any, *, label: str) -> int:
    """校验设备索引：必须是 int、不越界，且当场报错。"""
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError(f"{label} 必须是 int，收到 {index!r}")
    count = len(backend.enumerate_devices())
    if not 0 <= index < count:
        raise ValueError(
            f"{label} {index} 越界：进程可见 {count} 块设备（0..{count - 1}）"
        )
    return index


def copy_across_devices(
    backend: Any,
    value: Any,
    dst_device: int,
    *,
    src_device: Any = None,
) -> Any:
    """把设备数组拷到另一块卡，返回目标卡上的新数组。

    ``src_device`` 缺省取 ``backend.current_device()``；显式给出时，拷贝前会
    先切到那块卡再读。为什么要这个参数：HIP 的 ``DeviceArray`` 不记录自己
    属于哪块卡，而 D2H 走的是"当前设备"的上下文——不显式切过去，读到的
    可能是另一块卡的地址。CUDA 的 cupy 数组自带 device id，但两条路径用
    同一份显式语义，测试才有可比性。

    中转经主机（D2H → H2D）：跨厂商通用，不要求两块卡可互访。代价是一次
    主机往返；大张量的跨卡拷贝因此不适合高频调用——这正是"默认不做隐式
    peer-to-peer"的原因。目标卡与源卡相同时原样返回，不做无意义的往返。
    """
    _check_multi_device_backend(backend)
    dst = _check_device_index(backend, dst_device, label="目标设备索引")
    source = (
        backend.current_device()
        if src_device is None
        else _check_device_index(backend, src_device, label="源设备索引")
    )
    if source == dst:
        return value

    origin = backend.current_device()
    try:
        if source != origin:
            backend.set_device(source)
        host = backend.to_host(value)
        backend.set_device(dst)
        return backend.to_array(host)
    finally:
        backend.set_device(origin)


def allreduce(
    values: Sequence[Any],
    *,
    reduction: str = "mean",
) -> np.ndarray:
    """主机侧归约：把各卡的同一个数组求和或取平均。

    只接受浮点数组，且要求形状与 dtype 完全一致。不做隐式类型提升——两张
    卡的梯度精度不同本身就是配置错误，静默升成 f64 只会让"某块卡走了别的
    路径"更难被发现。返回的是新数组，不改动传入值。
    """
    if reduction not in _REDUCTIONS:
        raise ValueError(
            f"reduction 必须是 {_REDUCTIONS} 之一，收到 {reduction!r}"
        )
    arrays = [np.asarray(value) for value in values]
    if not arrays:
        raise ValueError("allreduce 至少需要一个数组")
    reference = arrays[0]
    if not np.issubdtype(reference.dtype, np.floating):
        raise TypeError(
            f"allreduce 只接受浮点数组，收到 {reference.dtype}"
            "（整数取平均会被静默截断）"
        )
    for index, array in enumerate(arrays[1:], 1):
        if array.shape != reference.shape:
            raise ValueError(
                f"第 {index} 个数组的形状是 {array.shape}，"
                f"与第 0 个的 {reference.shape} 不一致"
            )
        if array.dtype != reference.dtype:
            raise TypeError(
                f"第 {index} 个数组的 dtype 是 {array.dtype}，"
                f"与第 0 个的 {reference.dtype} 不一致"
            )
    total = np.array(reference, copy=True)
    for array in arrays[1:]:
        total += array
    if reduction == "mean":
        total /= len(arrays)
    return total


def allreduce_grads(
    per_device: Mapping[int, Mapping[str, Any]],
    *,
    reduction: str = "mean",
) -> Dict[str, np.ndarray]:
    """按名字归约各卡梯度。

    每块卡必须给出**同一组**名字：少一个说明某张卡的反向图没跑全，多一个
    说明参数表已经分叉，两种都不能靠"取交集"掩盖过去。返回顺序沿用第一个
    设备给出的键顺序（与 ``store.names`` 一致），优化器不必再排序。
    """
    if not isinstance(per_device, Mapping) or not per_device:
        raise ValueError("per_device 不能为空：至少需要一块设备的梯度")
    items = list(per_device.items())
    for device, grads in items:
        if isinstance(device, bool) or not isinstance(device, int):
            raise TypeError(f"设备索引必须是 int，收到 {device!r}")
        if not isinstance(grads, Mapping):
            raise TypeError(
                f"设备 {device} 的梯度必须是名字到数组的映射，"
                f"得到 {type(grads).__name__}"
            )
    order = list(items[0][1])
    expected = set(order)
    for device, grads in items[1:]:
        if set(grads) != expected:
            raise KeyError(
                f"设备 {device} 的梯度名字与设备 {items[0][0]} 不一致："
                f"多 {sorted(set(grads) - expected)}，"
                f"少 {sorted(expected - set(grads))}"
            )
    return {
        name: allreduce([grads[name] for _, grads in items], reduction=reduction)
        for name in order
    }


class DataParallelTrainer:
    """数据并行的最小闭环：一份主机参数 + 每卡一份副本 + 主机侧梯度归约。

    ``devices`` 是参与计算的设备索引序列（不能重复，不能越界）。每步执行：

        for 每块卡: 切卡 → 上传本卡的数据切片 → 前向 → 反向 → 梯度回主机
        主机侧 allreduce（默认逐卡取平均）
        optimizer.step(grads)           # 原地更新 store 里的主机参数
        把新参数写回每块卡的副本

    与 ``Trainer`` 的关系：后者负责单卡的主机态 / 设备态细节（捕获、分段重算、
    混合精度、梯度累积），本类只负责"把一步摊到多卡"。两者不叠加——需要
    设备态或混合精度时，仍应先用 ``Trainer`` 把单卡语义跑稳。
    """

    def __init__(
        self,
        graph: Graph,
        store: ParameterStore,
        optimizer: Optimizer,
        *,
        backend: Any,
        devices: Sequence[int],
        output: Optional[str] = None,
        reduction: str = "mean",
        collective: str = "auto",
        device_collective: Optional[DeviceAllReduce] = None,
    ) -> None:
        if not isinstance(graph, Graph):
            raise TypeError(f"graph 必须是 Graph，得到 {type(graph).__name__}")
        if not isinstance(store, ParameterStore):
            raise TypeError(f"store 必须是 ParameterStore，得到 {type(store).__name__}")
        if not isinstance(optimizer, (Optimizer, ShardedOptimizer)):
            raise TypeError(
                f"optimizer 必须是 Optimizer 或 ShardedOptimizer，"
                f"得到 {type(optimizer).__name__}"
            )
        _check_multi_device_backend(backend)
        if reduction not in _REDUCTIONS:
            raise ValueError(
                f"reduction 必须是 {_REDUCTIONS} 之一，收到 {reduction!r}"
            )
        if collective not in ("host", "device", "auto"):
            raise ValueError(
                f"collective 必须是 'host' / 'device' / 'auto'，收到 {collective!r}"
            )
        if device_collective is not None and not callable(device_collective):
            raise TypeError(
                f"device_collective 必须是可调用对象，"
                f"得到 {type(device_collective).__name__}"
            )
        if collective == "auto":
            # 默认往设备侧走：能建 communicator 就不该把梯度搬回主机。
            # 注入 provider 说明调用方已经准备好设备侧实现，直接用它。
            if device_collective is not None:
                collective = "device"
            else:
                collective = (
                    "device" if collective_support(backend).device_allreduce
                    else "host"
                )
        if collective == "host" and device_collective is not None:
            raise ValueError(
                "注入了 device_collective 却选了 collective='host'："
                "两种归约路径只能选一条，不猜"
            )

        if isinstance(devices, (str, bytes)) or not isinstance(devices, Sequence):
            raise TypeError(f"devices 必须是设备索引序列，得到 {type(devices).__name__}")
        picked: List[int] = []
        for index in devices:
            value = _check_device_index(backend, index, label="设备索引")
            if value in picked:
                raise ValueError(f"devices 里有重复的设备索引 {value}")
            picked.append(value)
        if not picked:
            raise ValueError("devices 不能为空：数据并行至少需要一块设备")

        if collective == "device" and device_collective is None:
            support = collective_support(backend)
            if not support.device_allreduce:
                raise DeviceCollectiveUnavailable(
                    f"collective='device' 需要设备侧归约实现，当前没有："
                    f"{support.reason}；请显式改用 collective='host'（经主机中转）"
                )
            # 5.331：不再要求调用方注入 provider。NCCL / RCCL 可用时这里直接
            # 建 ncclCommInitAll，删掉"设备侧能力存在但入口要自己拼"的门槛。
            device_collective = nccl_device_collective(backend, picked)

        symbolic = [v.name for v in graph.inputs if not v.type.is_static]
        if symbolic:
            raise ValueError(
                f"训练图必须用静态形状，这些输入含符号维: {symbolic}"
            )
        inputs = {value.name for value in graph.inputs}
        missing = [name for name in store.names if name not in inputs]
        if missing:
            raise ValueError(f"这些参数不是图的输入: {missing}")

        outputs = list(graph.output_names)
        if not outputs:
            raise ValueError("图没有输出，无法定义训练目标")
        chosen = outputs[0] if output is None else output
        if chosen not in outputs:
            raise ValueError(f"输出 {output!r} 不在图输出里: {outputs}")
        target = graph.outputs[outputs.index(chosen)]
        if tuple(target.type.shape) != ():
            raise ValueError(
                f"训练目标必须是标量，输出 {chosen!r} 的形状是 {target.type.shape}"
            )

        self.graph = graph
        self.store = store
        self.optimizer = optimizer
        self.backend = backend
        self.devices = tuple(picked)
        self.reduction = reduction
        self.collective = collective
        self.device_collective = device_collective
        self.output = chosen
        self.steps = 0

        self._loss_value = target
        self._seed_name = "d" + chosen
        self._loss_dtype = target.type.dtype.np_dtype
        self._param_names = frozenset(store.names)
        self._data_names = frozenset(inputs - self._param_names)
        # 每个数据输入的静态形状：分片后的第 0 维必须与它相等，否则执行期
        # 报的是"静态维不匹配"，看不出"图应该按每卡 batch 构图"这条前提。
        self._declared = {
            value.name: tuple(int(d) for d in value.type.shape)
            for value in graph.inputs
            if value.name in self._data_names
        }
        self._params = [graph.find(name) for name in store.names]
        # 只对损失求导：其余输出不参与反向，避免喂零种子污染梯度。
        self._bwd: Graph = backward(graph, wrt=self._params, active=[chosen])
        # 每块卡一份参数副本；首次 step 时建立，之后每步末尾整份刷新。
        self._params_on: Dict[int, Dict[str, Any]] = {}

    # -- 内部 ---------------------------------------------------------

    def _replicate(self) -> None:
        """把主机参数整份写到每块卡（丢弃旧副本）。"""
        for device in self.devices:
            self.backend.set_device(device)
            self._params_on[device] = {
                name: self.backend.to_array(self.store[name])
                for name in self.store.names
            }

    def _split(self, batch: Dict[str, np.ndarray]) -> int:
        """校验数据输入并返回每块卡的样本数。

        名字要严格对齐：少传、多传、或把参数名当数据传都当场报错——它们
        都会让"某块卡少喂了一路输入"延后到执行期才暴露。
        """
        missing = sorted(self._data_names - set(batch))
        if missing:
            raise KeyError(f"这些图输入没有提供数据: {missing}")
        unknown = sorted(set(batch) - self._data_names)
        if unknown:
            raise KeyError(f"这些名字不是数据输入: {unknown}")
        sizes = {}
        for name, value in batch.items():
            array = np.asarray(value)
            if array.ndim == 0:
                raise ValueError(f"数据输入 {name!r} 至少要有 1 维（按第 0 维切片）")
            sizes[name] = int(array.shape[0])
        if len(set(sizes.values())) != 1:
            raise ValueError(f"数据输入的第 0 维必须一致，得到 {sizes}")
        total = next(iter(sizes.values()))
        world = len(self.devices)
        if total % world:
            raise ValueError(
                f"batch {total} 不能被设备数 {world} 整除；"
                "数据并行不丢弃尾样本，请补齐或换 batch（DataLoader(drop_last=True)）"
            )
        chunk = total // world
        # 图是按**每卡** batch 构的（执行器只认静态形状），分片大小必须正好
        # 等于那个值。不提前说清楚的话，报错会是一句"静态维不匹配"。
        for name, declared in self._declared.items():
            if int(declared[0]) != chunk:
                raise ValueError(
                    f"数据输入 {name!r} 分片后的第 0 维是 {chunk}，"
                    f"但图的静态形状是 {declared}；"
                    "数据并行的图要按每卡 batch 构图"
                    "（总 batch = 设备数 × 图的静态 batch）"
                )
        return chunk

    # -- 单步 ---------------------------------------------------------

    def _host_grads(self, reduced: Any) -> Dict[str, np.ndarray]:
        """校验设备侧归约结果并转成主机数组。

        provider 的返回值是**外部输入**：名字少一个、多一个、形状或 dtype
        变了，都必须当场报错。否则"某块卡悄悄少归约了一个参数"要等到几十步
        之后才以"损失不降"的形式暴露。
        """
        if not isinstance(reduced, Mapping):
            raise TypeError(
                f"device_collective 必须返回名字到设备数组的映射，"
                f"得到 {type(reduced).__name__}"
            )
        missing = [name for name in self.store.names if name not in reduced]
        unknown = [name for name in reduced if name not in self._param_names]
        if missing or unknown:
            raise KeyError(
                f"device_collective 返回的名字与参数表不一致："
                f"多 {sorted(unknown)}，少 {sorted(missing)}"
            )
        host: Dict[str, np.ndarray] = {}
        for name in self.store.names:
            array = np.asarray(self.backend.to_host(reduced[name]))
            expected = tuple(self.store[name].shape)
            if array.shape != expected:
                raise ValueError(
                    f"device_collective 返回的 {name} 形状是 {array.shape}，"
                    f"参数形状是 {expected}"
                )
            if array.dtype != self.store[name].dtype:
                raise TypeError(
                    f"device_collective 返回的 {name} dtype 是 {array.dtype}，"
                    f"参数 dtype 是 {self.store[name].dtype}"
                )
            host[name] = array
        return host

    def step(self, batch: Mapping[str, Any]) -> float:
        """跑一步数据并行，返回各卡损失的均值。"""
        if not isinstance(batch, Mapping):
            raise TypeError(f"batch 必须是名字到数组的映射，得到 {type(batch).__name__}")
        data = {name: np.asarray(value) for name, value in batch.items()}
        chunk = self._split(data)
        # 先记下调用前的设备，再去做任何切卡（首次 step 的副本上传也会切卡）。
        origin = self.backend.current_device()
        if not self._params_on:
            self._replicate()

        losses: List[float] = []
        # 名字固定为 "设备号 → 名字 → 梯度"：主机路径存主机数组，设备路径存
        # 设备数组。两种路径的**采样与反向完全相同**，只在归约这一步分叉。
        grads_on: Dict[int, Dict[str, Any]] = {}
        try:
            for rank, device in enumerate(self.devices):
                self.backend.set_device(device)
                feed: Dict[str, Any] = dict(self._params_on[device])
                for name, array in data.items():
                    start = rank * chunk
                    feed[name] = self.backend.to_array(array[start : start + chunk])
                out = self.backend.execute(self.graph, feed)[self.output]
                losses.append(float(self.backend.to_host(out)))
                seed = np.asarray(1.0, dtype=self._loss_dtype)
                result = self.backend.execute(self._bwd, {**feed, self._seed_name: seed})
                if self.collective == "device":
                    grads_on[device] = {
                        name: result["d" + name] for name in self.store.names
                    }
                else:
                    grads_on[device] = {
                        name: self.backend.to_host(result["d" + name])
                        for name in self.store.names
                    }
            if self.collective == "device":
                # 归约留在设备侧，只把结果拉回主机一次——主机路径是每卡各拉
                # 一份整梯度再在主机上求和，D2H 的字节数是这里的 world_size 倍。
                self.backend.set_device(self.devices[0])
                reduced = self.device_collective(
                    grads_on, self.devices[0], reduction=self.reduction
                )
                self.optimizer.step(self._host_grads(reduced))
            else:
                self.optimizer.step(allreduce_grads(grads_on, reduction=self.reduction))
            # 优化器改的是主机参数；各卡副本必须整份跟上，否则下一步读的是旧权重。
            self._replicate()
        finally:
            self.backend.set_device(origin)

        self.steps += 1
        return float(np.mean(losses))

    def __repr__(self) -> str:
        return (
            f"DataParallelTrainer(devices={self.devices}, "
            f"params={len(self.store)}, reduction={self.reduction!r}, "
            f"collective={self.collective!r})"
        )


class DistributedDataParallel:
    """把 ``Trainer`` 的一步摊到多个**进程**上：各跑本片，梯度跨 rank 归约。

    与 :class:`DataParallelTrainer` 的区别只在"进程数"与"通信"两处：

    - 前者在一个进程里依次切卡，参数副本在显存里，梯度用主机侧求和；
    - 本类每个 rank 一个进程、各自持有一份完整参数（主机态），梯度在
      ``grad_hook`` 里经 :class:`HostCollective`（或任何同契约的集合通信）
      归约后再交给优化器。

    两者**数值上必须等价**：同样的总 batch、同样的初始参数、同样的 lr，
    N 步之后的参数与损失要一致到浮点容差。这正是测试的判据。

    **为什么挂在 ``grad_hook`` 上而不是另写一个训练循环。** ``Trainer.step``
    已经把"前向 → 反向 → 反缩放 → 钩子 → 调度 → 优化器"的顺序固定下来；
    归约的唯一正确位置是"反向算完、优化器更新之前"。用钩子接入，累积窗口
    （``accumulate_steps``）、学习率调度、自定义裁剪 / EMA 都原样生效，也
    不需要把那些逻辑复制一遍。用户原有的钩子会被保存下来，在归约**之后**
    调用——它看到的必须是全局梯度，否则裁剪阈值在各 rank 上都不一样。

    **支持设备态，但必须显式声明。** 主机态下梯度是主机数组，归约经
    ``HostCollective``；设备态下梯度常驻显存，只有注入 ``device_side = True``
    的 collective（如 :class:`NcclDeviceCollective`）才允许构造——归约直接把
    设备缓冲交给 NCCL，不再经主机中转。缺少这个声明时**构造期就拒绝**，
    不静默退回主机路径。设备态不支持主机侧拼桶（没有通用的设备拼接），
    也不允许并发提交（同一个 NCCL communicator 不能被多线程同时调用），
    因此要求 ``bucket_bytes=0`` 且 ``threads=1``。
    ``GradScaler`` 仍不行：某个 rank 溢出就跳过更新，其余 rank 却在集合调用
    上等它，直接挂死。ZeRO-3 自带 ReduceScatter，再接一层归约等于把梯度算
    两遍。

    **每卡 batch 仍按图构图。** 与 ``DataParallelTrainer`` 同一条前提：
    ``graph`` 的第 0 维是分片后的大小，``step`` 收到的是 ``world_size`` 倍。

    **``overlap=True``：反向按桶拆开，桶就绪即发。** 默认关。开启后
    ``Trainer`` 为每个桶单独建一张反向图，桶算完立刻把这一桶交给后台线程
    归约，主线程继续算下一个桶——通信与后续反向重叠。集合调用必须各 rank
    同序，所以后台只有一个线程、按提交顺序发送，``threads`` 必须为 1。
    代价是每桶反向都要重算从损失到该桶的共同链式路径：桶越多越慢，只有
    "桶很少、通信占比高"时才划算。权重更新仍在 ``grad_hook`` 里等全部桶
    归约完才发生，数值与整图反向 + 一次归约逐位相同。
    """

    def __init__(
        self,
        trainer: Trainer,
        collective: Any,
        *,
        reduction: str = "mean",
        bucket_bytes: int = DEFAULT_BUCKET_BYTES,
        threads: int = 2,
        overlap: bool = False,
    ) -> None:
        if not isinstance(trainer, Trainer):
            raise TypeError(f"trainer 必须是 Trainer，得到 {type(trainer).__name__}")
        all_reduce = getattr(collective, "all_reduce", None)
        if not callable(all_reduce):
            raise TypeError(
                "collective 必须提供 all_reduce(array, op='sum')，"
                f"{type(collective).__name__} 没有"
            )
        rank = getattr(collective, "rank", None)
        world = getattr(collective, "world_size", None)
        for label, value in (("rank", rank), ("world_size", world)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"collective.{label} 必须是 int，收到 {value!r}"
                )
        if world < 1:
            raise ValueError(f"collective.world_size 必须 >= 1，收到 {world}")
        if not 0 <= rank < world:
            raise ValueError(f"collective.rank {rank} 越界：world_size={world}")
        if reduction not in _REDUCTIONS:
            raise ValueError(
                f"reduction 必须是 {_REDUCTIONS} 之一，收到 {reduction!r}"
            )
        for label, value, low in (
            ("bucket_bytes", bucket_bytes, 0),
            ("threads", threads, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{label} 必须是 int，收到 {value!r}")
            if value < low:
                raise ValueError(f"{label} 必须 >= {low}，收到 {value}")
        if trainer.rng_rank != rank or trainer.rng_world_size != world:
            raise ValueError(
                f"Trainer 的随机流是 rng_rank={trainer.rng_rank}/"
                f"rng_world_size={trainer.rng_world_size}，与集合通信的 "
                f"{rank}/{world} 不一致；构造 Trainer 时要传 rng_rank=rank、"
                "rng_world_size=world，否则各 rank 的 dropout 掩码会重合"
            )
        device_side = bool(getattr(collective, "device_side", False))
        if trainer.device_state and not device_side:
            raise ValueError(
                "设备态 Trainer 的梯度常驻显存，DistributedDataParallel 只有"
                "注入 device_side = True 的 collective（如 NcclDeviceCollective）"
                "才能直接归约；"
                f"{type(collective).__name__} 没有这个声明。要么换成主机态 "
                "Trainer，要么接入 NCCL / RCCL"
            )
        if trainer.device_state and bucket_bytes and not overlap:
            raise ValueError(
                "设备态下不支持主机侧拼桶（没有通用的设备拼接），"
                f"请传 bucket_bytes=0，收到 {bucket_bytes}；"
                "开 overlap 时 bucket_bytes 只用于分桶计划，不拼缓冲"
            )
        if trainer.device_state and threads != 1:
            raise ValueError(
                "设备态的集合调用必须串行：同一个 NCCL communicator 不能被"
                f"多线程同时调用，请传 threads=1，收到 {threads}"
            )
        if trainer.scaler is not None:
            raise ValueError(
                "DistributedDataParallel 不接受 GradScaler：某个 rank 溢出跳过"
                "更新、其余 rank 却在集合调用上等它，会直接挂死；"
                "要么关掉 AMP，要么先在单进程里把它跑稳"
            )
        if getattr(trainer, "_zero3", None) is not None:
            raise ValueError(
                "DistributedDataParallel 不能叠加 ZeRO-3：后者每步自己做 "
                "ReduceScatter，再经过本层会把梯度归约两次"
            )
        if overlap:
            if threads != 1:
                raise ValueError(
                    "overlap 用单线程按桶序提交（集合调用必须各 rank 同序），"
                    f"请传 threads=1，收到 {threads}"
                )
            if not bucket_bytes and not trainer.device_state:
                raise ValueError(
                    "overlap 需要合并成少量大桶才有收益：分桶反向会按桶数"
                    "重算共同前缀，bucket_bytes=0（逐参数一桶）会把计算量放大"
                    "到参数个数倍"
                )

        self.trainer = trainer
        self.collective = collective
        self.reduction = reduction
        # 0 表示不拼桶（逐参数归约，5.269 之前的行为）。
        self.bucket_bytes = bucket_bytes
        self.threads = threads
        self.overlap = bool(overlap)
        self.steps = 0
        self._device_state = bool(trainer.device_state)
        self._shapes = trainer.data_input_shapes()
        self._user_hook = trainer.grad_hook
        self._pipeline: Optional[_BucketReducer] = None
        # 组合而不是覆盖：归约必须在用户钩子之前，裁剪 / 加噪才看到全局梯度。
        trainer.grad_hook = self._reduce_grads
        if self.overlap:
            buckets = self._bucket_plan(trainer.store.arrays())
            trainer.enable_bucket_overlap(buckets, self._on_bucket_ready)

    # -- 构造 ---------------------------------------------------------

    @classmethod
    def from_env(
        cls,
        trainer: Trainer,
        *,
        collective: Optional[Any] = None,
        device: Optional[bool] = None,
        reduction: str = "mean",
        bucket_bytes: Optional[int] = None,
        threads: Optional[int] = None,
        overlap: bool = False,
    ) -> "DistributedDataParallel":
        """从 ``AF_RANK`` / ``AF_WORLD_SIZE`` 读 rank 与规模，默认把归约留在设备上。

        环境变量与 :func:`train.distributed.spawn` /
        :func:`train.host_collective.launch` 同源：启动器负责注入，训练脚本只读。

        ``device`` 决定归约发生在哪一侧，缺省跟随 ``trainer.device_state``：
        设备态的梯度本来就在显存里，搬回主机求和再传回去才是异常的那一侧，
        所以 5.331 起默认走设备侧。``device=True`` 时由
        :meth:`NcclDeviceCollective.from_env` 自建 communicator（rank 0 生成
        uid，经 ``AF_MASTER_ADDR`` / ``AF_MASTER_PORT`` 分发，其余 rank 取回后
        ``ncclCommInitRank``），**不再要求调用方先建好 ``comm``**。库缺失时抛
        ``DeviceCollectiveUnavailable``，不静默采纳主机中转。

        ``device=False`` 仍走 :class:`HostCollective`（socket 中转）：跨机且没有
        NCCL 时唯一可用的路。

        ``bucket_bytes`` / ``threads`` 缺省也随形态走：设备态 0 / 1（设备态不
        拼桶，NCCL 调用必须各 rank 同序），主机态 ``DEFAULT_BUCKET_BYTES`` / 2。
        """
        from .distributed import env_rank, env_world_size
        from .host_collective import HostCollective

        rank = env_rank()
        world = env_world_size()
        use_device = bool(trainer.device_state) if device is None else bool(device)
        if collective is None:
            if use_device:
                from .nccl import NcclUnavailable
                from .zero import NcclDeviceCollective

                try:
                    collective = NcclDeviceCollective.from_env(
                        rank=rank, world_size=world
                    )
                except NcclUnavailable as exc:
                    raise DeviceCollectiveUnavailable(
                        f"设备态训练默认走设备侧归约，但当前不可用：{exc}；"
                        "装好 NCCL / RCCL，或显式传 device=False 走主机中转"
                    ) from exc
            else:
                collective = HostCollective.from_env(rank=rank, world_size=world)
        if bucket_bytes is None:
            bucket_bytes = 0 if use_device else DEFAULT_BUCKET_BYTES
        if threads is None:
            threads = 1 if use_device else 2
        return cls(
            trainer,
            collective,
            reduction=reduction,
            bucket_bytes=bucket_bytes,
            threads=threads,
            overlap=overlap,
        )

    # -- 只读面 -------------------------------------------------------

    @property
    def rank(self) -> int:
        return int(self.collective.rank)

    @property
    def world_size(self) -> int:
        return int(self.collective.world_size)

    def _reduce_grads(
        self, grads: Mapping[str, Any]
    ) -> Optional[Mapping[str, Any]]:
        """把各 rank 的梯度求和 / 取平均，再交给用户钩子。

        返回 ``None`` 的语义由用户钩子决定；但**各 rank 必须在同一步一起
        返回 ``None``**，否则一方更新、另一方不更新，下一步的参数就分叉了。

        **拼桶**：逐个张量调用集合通信时，每次的固定开销（建消息、握手、
        排队）与张量大小无关；几百个参数的模型光这一项就是几毫秒。这里把
        相邻张量按 ``bucket_bytes`` 拼成一整块，调用次数从"参数个数"降到
        "桶数"。每个元素仍只参与一次求和，数值与逐参数归约逐位相同。

        **并发提交**：桶与桶之间没有依赖，交给线程池并发提交——拼下一个桶
        的主机时间与上一桶的传输重叠。前提是集合通信在等待网络时释放 GIL
        （socket / MPI 都是），否则线程只会轮流跑，不会更快。

        设备态的梯度是设备数组：不拼桶、不转主机，逐个交给 ``device_side``
        collective 原地归约。
        """
        if self._device_state:
            if self.overlap:
                # 桶回调里已经对设备数组原地归约过（sum）；这里只补平均，
                # 不再走第二遍集合调用。
                if self.reduction == "mean":
                    world = float(self.world_size)
                    for name in grads:
                        grads[name][...] = grads[name] / world
                return (
                    self._user_hook(grads) if self._user_hook is not None else grads
                )
            return self._reduce_device_grads(grads)
        if self._pipeline is not None:
            return self._finish_overlap(grads)
        arrays: Dict[str, np.ndarray] = {}
        for name, value in grads.items():
            array = np.asarray(value)
            if not np.issubdtype(array.dtype, np.floating):
                raise TypeError(
                    f"梯度 {name!r} 的 dtype 是 {array.dtype}，"
                    "集合通信只接受浮点"
                )
            arrays[name] = array

        plans = self._bucket_plan(arrays)
        if self.threads <= 1 or len(plans) <= 1:
            parts = [self._reduce_bucket(names, arrays) for names in plans]
        else:
            workers = min(self.threads, len(plans))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(self._reduce_bucket, names, arrays)
                    for names in plans
                ]
                parts = [future.result() for future in futures]

        merged: Dict[str, np.ndarray] = {}
        for part in parts:
            merged.update(part)
        reduced: Dict[str, np.ndarray] = {}
        for name, array in arrays.items():
            total = merged[name]
            if self.reduction == "mean":
                # 显式 astype：`f4 / int` 在 NEP 50 下仍是 f4，但别依赖版本行为。
                total = (total / self.world_size).astype(array.dtype, copy=False)
            reduced[name] = total
        if self._user_hook is None:
            return reduced
        return self._user_hook(reduced)

    def _on_bucket_ready(
        self, names: Sequence[str], arrays: Mapping[str, Any]
    ) -> None:
        """Trainer 的桶完成回调：把这一桶立刻交给后台归约。"""
        if self._device_state:
            # 设备态：NCCL 原地归约（异步提交在通信流上），下一桶的 replay
            # 与这次传输重叠；结果由 ``_reduce_grads`` 统一取平均。
            for value in arrays.values():
                self.collective.all_reduce(value)
            return
        if self._pipeline is None:
            raise RuntimeError(
                "桶回调发生在 step 之外：pipeline 已关闭（是不是直接调用了 "
                "trainer.step 而不是 ddp.step？）"
            )
        self._pipeline.submit(
            names, {name: np.asarray(value) for name, value in arrays.items()}
        )

    def _finish_overlap(
        self, grads: Mapping[str, Any]
    ) -> Optional[Mapping[str, Any]]:
        """等后台把全部桶归约完，再按与主机路径相同的规则取平均。"""
        pipeline, self._pipeline = self._pipeline, None
        merged = pipeline.finish()
        reduced: Dict[str, np.ndarray] = {}
        for name, value in grads.items():
            array = np.asarray(value)
            if not np.issubdtype(array.dtype, np.floating):
                raise TypeError(
                    f"梯度 {name!r} 的 dtype 是 {array.dtype}，"
                    "集合通信只接受浮点"
                )
            total = merged[name]
            if self.reduction == "mean":
                total = (total / self.world_size).astype(
                    array.dtype, copy=False
                )
            reduced[name] = total
        if self._user_hook is None:
            return reduced
        return self._user_hook(reduced)

    def _reduce_device_grads(
        self, grads: Mapping[str, Any]
    ) -> Optional[Mapping[str, Any]]:
        """设备态：逐个张量交给设备侧 collective 原地归约。

        不做 ``np.asarray``——那会把显存里的梯度整份拉回主机，正是 B1 要
        消除的往返。形状 / dtype 直接读数组元数据；``op`` 用 ``reduction``
        本身（``sum`` / ``mean``），设备侧适配器负责在设备上补除法。

        为什么不拼桶：拼接需要后端的 ``concatenate``，各厂商数组类型不同，
        本层拿不到通用实现；``bucket_bytes`` 在构造期已被强制为 0。
        """
        device_side = bool(getattr(self.collective, "device_side", False))
        if not device_side:
            raise RuntimeError(
                "设备态归约需要一个 device_side = True 的 collective；"
                "构造期本应拒绝，说明 collective 的声明在构造后被改过"
            )
        reduced: Dict[str, Any] = {}
        for name, value in grads.items():
            shape = tuple(getattr(value, "shape", ()))
            dtype = getattr(value, "dtype", None)
            if dtype is None:
                raise TypeError(
                    f"梯度 {name!r} 没有 dtype 属性，不是设备数组"
                )
            try:
                numpy_dtype = np.dtype(dtype)
            except TypeError:
                raise TypeError(
                    f"梯度 {name!r} 的 dtype {dtype!r} 无法识别"
                ) from None
            if not np.issubdtype(numpy_dtype, np.floating):
                raise TypeError(
                    f"梯度 {name!r} 的 dtype 是 {numpy_dtype}，"
                    "集合通信只接受浮点（bf16 以 uint16 位模式存放时请先转 f32）"
                )
            total = self.collective.all_reduce(value, op=self.reduction)
            if tuple(getattr(total, "shape", ())) != shape:
                raise ValueError(
                    f"归约后的 {name!r} 形状是 "
                    f"{tuple(getattr(total, 'shape', ()))}，"
                    f"本 rank 的梯度是 {shape}"
                )
            if np.dtype(getattr(total, "dtype", numpy_dtype)) != numpy_dtype:
                raise TypeError(
                    f"归约后的 {name!r} dtype 是 {getattr(total, 'dtype', None)}，"
                    f"本 rank 的梯度是 {numpy_dtype}"
                )
            reduced[name] = total
        if self._user_hook is None:
            return reduced
        return self._user_hook(reduced)

    def _bucket_plan(self, arrays: Mapping[str, np.ndarray]) -> List[List[str]]:
        """按 ``bucket_bytes`` 与 dtype 切桶，顺序沿用 ``grads`` 的顺序。

        超过上限的单张量自己独占一桶——它拼不进任何别的桶，切块归约会把
        一次传输变成多次，反而多付启动开销。
        """
        if not self.bucket_bytes:
            return [[name] for name in arrays]
        plans: List[List[str]] = []
        current: List[str] = []
        size = 0
        dtype = None
        for name, array in arrays.items():
            nbytes = int(array.nbytes)
            if current and (
                array.dtype != dtype or size + nbytes > self.bucket_bytes
            ):
                plans.append(current)
                current, size = [], 0
            current.append(name)
            dtype = array.dtype
            size += nbytes
            if nbytes >= self.bucket_bytes:
                plans.append(current)
                current, size, dtype = [], 0, None
        if current:
            plans.append(current)
        return plans

    def _reduce_bucket(
        self, names: Sequence[str], arrays: Mapping[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """归约一个桶：单张量原样传，多张量拼成一块只传一次。"""
        if len(names) == 1:
            name = names[0]
            array = arrays[name]
            total = np.asarray(self.collective.all_reduce(array, op="sum"))
            if total.shape != array.shape:
                raise ValueError(
                    f"归约后的 {name!r} 形状是 {total.shape}，"
                    f"本 rank 的梯度是 {array.shape}"
                )
            if total.dtype != array.dtype:
                raise TypeError(
                    f"归约后的 {name!r} dtype 是 {total.dtype}，"
                    f"本 rank 的梯度是 {array.dtype}"
                )
            return {name: total}

        flat = np.concatenate([arrays[name].ravel() for name in names])
        total = np.asarray(self.collective.all_reduce(flat, op="sum"))
        if total.shape != flat.shape:
            raise ValueError(
                f"归约后的桶形状是 {total.shape}，本 rank 的桶是 {flat.shape}"
            )
        if total.dtype != flat.dtype:
            raise TypeError(
                f"归约后的桶 dtype 是 {total.dtype}，本 rank 的桶是 {flat.dtype}"
            )
        out: Dict[str, np.ndarray] = {}
        offset = 0
        for name in names:
            array = arrays[name]
            out[name] = total[offset:offset + array.size].reshape(array.shape)
            offset += array.size
        return out

    def step(
        self,
        batch: Mapping[str, Any],
        *,
        weight: Optional[float] = None,
    ) -> float:
        """跑一步：切本片 → ``Trainer.step`` → 损失跨 rank 取均值。

        切分校验与 ``DataParallelTrainer`` 同源（不丢尾样本、图的静态 batch
        必须等于分片大小）。``weight`` 只影响梯度累积的份量，**各 rank 必须
        传同一个值**——这里按等分样本切，不同权重没有意义。
        """
        if not isinstance(batch, Mapping):
            raise TypeError(
                f"batch 必须是名字到数组的映射，得到 {type(batch).__name__}"
            )
        data = {name: np.asarray(value) for name, value in batch.items()}
        missing = sorted(set(self._shapes) - set(data))
        if missing:
            raise KeyError(f"这些图输入没有提供数据: {missing}")
        unknown = sorted(set(data) - set(self._shapes))
        if unknown:
            raise KeyError(f"这些名字不是数据输入: {unknown}")
        sizes = {}
        for name, array in data.items():
            if array.ndim == 0:
                raise ValueError(
                    f"数据输入 {name!r} 至少要有 1 维（按第 0 维切片）"
                )
            sizes[name] = int(array.shape[0])
        if len(set(sizes.values())) != 1:
            raise ValueError(f"数据输入的第 0 维必须一致，得到 {sizes}")
        total = next(iter(sizes.values()))
        if total % self.world_size:
            raise ValueError(
                f"batch {total} 不能被 world_size {self.world_size} 整除；"
                "数据并行不丢弃尾样本，请补齐或换 batch（DataLoader(drop_last=True)）"
            )
        chunk = total // self.world_size
        # 执行器只认静态形状：图按每卡 batch 构，分片大小必须正好等于它。
        for name, declared in self._shapes.items():
            if int(declared[0]) != chunk:
                raise ValueError(
                    f"数据输入 {name!r} 分片后的第 0 维是 {chunk}，"
                    f"但图的静态形状是 {declared}；"
                    "数据并行的图要按每卡 batch 构图"
                    "（总 batch = world_size × 图的静态 batch）"
                )
        start = self.rank * chunk
        local = {
            name: array[start : start + chunk] for name, array in data.items()
        }
        if self.overlap:
            self._pipeline = _BucketReducer(self._reduce_bucket)
            try:
                loss = float(self.trainer.step(local, weight=weight))
            finally:
                pipeline, self._pipeline = self._pipeline, None
                if pipeline is not None:
                    # 没走到 grad_hook（前向 / 反向抛错）：排空后台，别让
                    # 已提交的桶在下一轮 step 里串到新的 pipeline 上。
                    pipeline.abort()
        else:
            loss = float(self.trainer.step(local, weight=weight))
        # 各 rank 的损失是"本片均值"，等分样本下全局均值就是跨 rank 取平均。
        bucket = np.asarray([loss], dtype=np.float64)
        total_loss = np.asarray(self.collective.all_reduce(bucket, op="sum"))
        self.steps += 1
        return float(total_loss[0]) / self.world_size

    def __repr__(self) -> str:
        return (
            f"DistributedDataParallel(rank={self.rank}, "
            f"world_size={self.world_size}, reduction={self.reduction!r}, "
            f"params={len(self.trainer.store)})"
        )
