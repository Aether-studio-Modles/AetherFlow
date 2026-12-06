"""GPipe 式流水：把一张图按层切成若干段，每段常驻一块卡。

数据并行（5.190）解决"一批数据摊到多块卡"，解决不了"**模型本身**一块卡放
不下"。这一层把整图按用户给的切点拆成有序的段：

    x --[段 0]--> h0 --[段 1]--> h1 ... --[段 n-1]--> loss

每段是一张独立的 ``Graph``（用户自己切、自己给名字），段间只通过一个激活
张量相连；每段的参数常驻该段所在的卡。训练一步是：

    每个 micro-batch:
        前向：段 0 → 段 n-1，段间激活跨卡（主机中转）
        反向：段 n-1 → 段 0，``backward`` 的自定义种子把 dout 传回上一段
    主机侧把各 micro-batch 的梯度按权重相加 → optimizer.step
    每段参数写回本段所在卡

**重叠的边界。** 默认路径是单进程串行切卡（5.190 的边界），所以"前向的
micro-batch 1 与反向的 micro-batch 0 并发"做不到；这条路径给的是 **GPipe /
1F1B 的调度骨架**：收益是**容量**（每段只占一块卡的显存/参数），不是吞吐。
调度之外，本层把**拷贝的重叠**做实：

- 损失的 D2H 在最后一段前向结束时发起，直到本份反向结束才取值——反向的
  种子是常量，不读损失值，所以这次传输可以和后向的 execute 排在一起；
- 每段参数梯度的 D2H 在段反向 execute 之后立即发起，与更早段的反向计算
  重叠，等本份所有段都排完再逐块累加。

没有异步 D2H 的后端（numpy / 普通页内存）上这两个动作退化为同步拷贝，
语义与数值都不变；写法仍然是"发起 → 继续排计算 → 最后取值"，只是等不到
重叠。这里刻意只动**拷贝的时机**，不动段间 `dout` 的传输：它必须等主机
拿到上一段的结果才能开始下一段的 execute，没有可重叠的空间。

**段级并发（``concurrent=True``）。** 把每段交给一个常驻工作线程后，
**不同段**的 execute 可以真正重叠（段 1 算 micro-batch 1 的前向时，段 0
可以在算 micro-batch 0 的反向）。调度仍按三种顺序在**每段内部**展开：
段 i 的第 k 个动作与串行路径完全同序，梯度也按 micro-batch 顺序累加，
所以数值与串行逐位一致；区别只在"段间什么时候等"。代价与前提写清楚：

- 后端必须把"当前设备"存成**线程局部**，且多线程同时 execute 不同设备
  时，共享的编译 / 捕获缓存要能按设备重入。**目前只有参考后端验证过**：
  本项目的 CUDA / HIP 后端把当前设备存成**进程级**一份，``set_device``
  还会 ``_tiered.close()`` 丢弃绑在旧卡上的分层池与设备缓存；多个段共用一个
  后端对象时，两个线程切卡会互相踩掉对方的缓存，**不安全**。真机要用这条
  路径，得按段各建一个后端实例（设备号固定、互不切卡），或把后端改成线程
  局部的设备态——这两种改法都**未实测**。做不到就留在默认串行路径；
- Python 有 GIL：收益只在 ``execute`` 释放 GIL（设备后端、numpy 的
  C 例程）时出现；在纯 Python 后端上并发只用于验证顺序与异常传播。

段间激活仍走主机中转（产生段 ``to_host``、消费段 ``to_array``），不使用
``copy_across_devices``：后者要在同一个调用里切两次设备，两个线程同时
调用会把"当前设备"搅在一起。异常从工作线程原样抛回 ``step``；任一动作
失败会沿依赖链唤醒等待者，不会留下阻塞的段。

**数值上不要求逐位相同。** 整批一次算与 micro-batch 分别算再相加，矩阵乘
内部的归约顺序不同，浮点结果会有 1e-7 量级的差异。判据因此是"与单卡整图
在 f32 容差内一致"，而 ZeRO 分片那条"逐位一致"的强判据在这里不成立。

**损失必须是按样本求均值**（与 5.190 同一条约定），且 micro-batch 只做**等分**：
``batch % micro_batches == 0``。只有等分时"各 micro-batch 梯度求和再除以份数"
才等于"整批均值"；不等分要先按样本数加权，那套权重在静态图里表达不了
（每份的样本数是运行期才知道的）。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..ir.grad import backward
from ..ir.graph import Graph
from ..runtime.executor import _HostCopy
from .optim import Optimizer
from .parallel import (
    _REDUCTIONS,
    _check_device_index,
    _check_multi_device_backend,
    copy_across_devices,
)
from .params import ParameterStore

__all__ = ["PipelineStage", "PipelineTrainer"]

#: 三种调度。``sequential`` 是既有行为：一份走完前向与反向，再下一份；
#: ``gpipe`` 是经典批式：全部份前向完再全部反向（驻留 = 份数）；``1f1b``
#: 预热"段数-1"份后交替"反向一份、前向下一份"（驻留 = 段数-1）。
#: 三者数值等价，差别只在"有几份段间激活同时活着"。
_SCHEDULES = ("sequential", "gpipe", "1f1b")


def _host_async(backend: Any, value: Any) -> _HostCopy:
    """发起一次 D2H 并返回句柄；后端没有异步面时退回同步拷贝。

    ``to_host_async`` 不是后端契约的一部分（5.271）：第三方后端只要给出
    ``to_host`` 就能训练，异步只是本家设备后端的优化，不实现也不会错。
    """
    fn = getattr(backend, "to_host_async", None)
    if fn is None:
        return _HostCopy(backend.to_host(value))
    return fn(value)


@dataclass(frozen=True)
class PipelineStage:
    """流水的一段：一张图 + 它独占的参数 + 它与上一段的连接。

    - ``params``：本段参数名（必须是本段图的输入）。各段的参数名不能重叠，
      并集必须覆盖 ``ParameterStore`` 的全部名字。
    - ``inputs``：段间激活在本段图里的输入名。第 0 段必须为空；其余段必须
      恰好一个，且等于上一段的 ``output``。
    - ``output``：本段输出名（图输出别名）。最后一段的输出是标量损失。
    """

    graph: Graph
    params: Tuple[str, ...]
    inputs: Tuple[str, ...] = ()
    output: Optional[str] = None


class PipelineTrainer:
    """把一段流水跑起来：每段一块卡，micro-batch 顺序流过。

    与 ``Trainer`` / ``DataParallelTrainer`` 的关系：三者不叠加。本类不做
    设备态捕获、混合精度与梯度累积，只用后端最基本的 ``execute`` /
    ``to_array`` / ``to_host`` / ``set_device``。
    """

    def __init__(
        self,
        stages: Sequence[PipelineStage],
        store: ParameterStore,
        optimizer: Optimizer,
        *,
        backend: Any,
        devices: Sequence[int],
        reduction: str = "mean",
        schedule: str = "sequential",
        concurrent: bool = False,
    ) -> None:
        if not isinstance(store, ParameterStore):
            raise TypeError(f"store 必须是 ParameterStore，得到 {type(store).__name__}")
        if not isinstance(optimizer, Optimizer):
            raise TypeError(
                f"optimizer 必须是 Optimizer，得到 {type(optimizer).__name__}"
            )
        _check_multi_device_backend(backend)
        if reduction not in _REDUCTIONS:
            raise ValueError(f"reduction 必须是 {_REDUCTIONS} 之一，收到 {reduction!r}")
        if schedule not in _SCHEDULES:
            raise ValueError(
                f"schedule 必须是 {_SCHEDULES} 之一，收到 {schedule!r}；"
                "sequential 逐份走完全部段再逆序反向，gpipe 先全部前向后全部反向，"
                "1f1b 在稳态里交替反向与下一份前向"
            )
        if not isinstance(concurrent, bool):
            raise TypeError(
                f"concurrent 必须是 bool，收到 {type(concurrent).__name__}"
            )
        if isinstance(stages, (str, bytes)) or not isinstance(stages, Sequence):
            raise TypeError(f"stages 必须是 PipelineStage 序列，得到 {type(stages).__name__}")
        if not stages:
            raise ValueError("stages 不能为空：流水至少需要一段")
        for index, stage in enumerate(stages):
            if not isinstance(stage, PipelineStage):
                raise TypeError(
                    f"第 {index} 段的类型是 {type(stage).__name__}，不是 PipelineStage"
                )
            if not isinstance(stage.graph, Graph):
                raise TypeError(f"第 {index} 段的 graph 不是 Graph")
            if not stage.params:
                raise ValueError(f"第 {index} 段没有参数：空段没有存在意义")

        if isinstance(devices, (str, bytes)) or not isinstance(devices, Sequence):
            raise TypeError(f"devices 必须是设备索引序列，得到 {type(devices).__name__}")
        picked: List[int] = []
        for index in devices:
            value = _check_device_index(backend, index, label="设备索引")
            if value in picked:
                raise ValueError(f"devices 里有重复的设备索引 {value}")
            picked.append(value)
        if len(picked) != len(stages):
            raise ValueError(
                f"设备数 {len(picked)} 与段数 {len(stages)} 不一致；"
                "每段必须独占一块卡（一段多卡不在这一层的表达范围内）"
            )

        self._stages = tuple(stages)
        self.store = store
        self.optimizer = optimizer
        self.backend = backend
        self.devices = tuple(picked)
        self.reduction = reduction
        self.schedule = schedule
        self.concurrent = concurrent
        self.name = f"pipeline_{len(stages)}"
        self.steps = 0
        # 最近一步里"前向已完成、反向还没做"的 micro-batch 峰值数。这是
        # 1F1B 相对 GPipe 唯一的结构性收益：段间激活不随 micro-batch 数线性堆积。
        self.last_resident_peak = 0

        self._check_stages()
        self._build_backward()
        self._params_on: Dict[int, Dict[str, Any]] = {}

    # -- 校验 ---------------------------------------------------------

    def _check_stages(self) -> None:
        """段间接口、参数归属、静态形状三件事一次查完。"""
        seen: Dict[str, int] = {}
        previous: Optional[PipelineStage] = None
        for index, stage in enumerate(self._stages):
            graph = stage.graph
            inputs = {v.name: v for v in graph.inputs}

            for name in stage.params:
                if name not in inputs:
                    raise ValueError(
                        f"第 {index} 段的参数 {name!r} 不是该图的输入"
                    )
                if name in seen:
                    raise ValueError(
                        f"参数 {name!r} 同时出现在第 {seen[name]} 段与第 {index} 段；"
                        "流水各段的参数不能重叠"
                    )
                seen[name] = index
                if not inputs[name].type.is_static:
                    raise ValueError(
                        f"第 {index} 段的参数 {name!r} 含符号维 {inputs[name].type.shape}；"
                        "训练图必须是静态形状"
                    )

            if previous is None:
                if stage.inputs:
                    raise ValueError(
                        f"第 0 段不能有段间输入，得到 {stage.inputs}；"
                        "流水的入口只有数据"
                    )
            else:
                if len(stage.inputs) != 1:
                    raise ValueError(
                        f"第 {index} 段必须恰好有一个段间输入，得到 {stage.inputs}"
                    )
                incoming = stage.inputs[0]
                if incoming not in inputs:
                    raise ValueError(
                        f"第 {index} 段的段间输入 {incoming!r} 不是该图的输入"
                    )
                if previous.output is None or incoming != previous.output:
                    raise ValueError(
                        f"第 {index} 段的段间输入 {incoming!r} 与第 {index - 1} 段的"
                        f"输出 {previous.output!r} 不一致；段间靠同名张量相连"
                    )
                expected = previous.graph.outputs[
                    previous.graph.output_names.index(previous.output)
                ].type
                actual = inputs[incoming].type
                if expected != actual:
                    raise ValueError(
                        f"第 {index} 段的输入 {incoming!r} 类型是 {actual}，"
                        f"但第 {index - 1} 段的同名输出是 {expected}"
                    )

            if stage.output is None:
                raise ValueError(f"第 {index} 段没有指定 output")
            if stage.output not in graph.output_names:
                raise ValueError(
                    f"第 {index} 段的输出 {stage.output!r} 不在图输出里: "
                    f"{list(graph.output_names)}"
                )
            previous = stage

        last = self._stages[-1]
        target = last.graph.outputs[last.graph.output_names.index(last.output)]
        if tuple(target.type.shape) != ():
            raise ValueError(
                f"最后一段的输出 {last.output!r} 必须是标量损失，"
                f"得到形状 {target.type.shape}"
            )
        self._loss_dtype = target.type.dtype.np_dtype

        covered = {name for stage in self._stages for name in stage.params}
        missing = sorted(set(self.store.names) - covered)
        unknown = sorted(covered - set(self.store.names))
        if missing or unknown:
            raise ValueError(
                "流水的参数与 ParameterStore 不一致："
                f"store 里多 {missing}，流水里多 {unknown}"
            )

        # 数据输入：段图里既不是参数、也不是段间输入的输入。标签通常直接喂给
        # 最后一段，所以数据输入允许出现在任意段，但**同名张量在各段的形状
        # 必须一致**（否则同一个 batch 切出来的块喂不进去）。
        data: Dict[str, Tuple[int, ...]] = {}
        stage_data: List[set] = []
        for index, stage in enumerate(self._stages):
            declared = {v.name: v for v in stage.graph.inputs}
            names = set(declared) - set(stage.params) - set(stage.inputs)
            stage_data.append(names)
            for name in names:
                shape = tuple(int(d) for d in declared[name].type.shape)
                if name in data and data[name] != shape:
                    raise ValueError(
                        f"数据输入 {name!r} 在第 {index} 段的形状是 {shape}，"
                        f"与前面的 {data[name]} 不一致"
                    )
                data[name] = shape
        if not data:
            raise ValueError("流水没有任何数据输入：训练必须从某个 batch 开始")
        self._data = data
        self._stage_data = stage_data

        # 每段的图输入必须**恰好**是"参数 + 段间输入 + 数据输入"。
        # 多一个输入在构图时看不出来，执行时才会炸成"缺输入"，所以在这里查。
        for index, stage in enumerate(self._stages):
            declared = {v.name for v in stage.graph.inputs}
            expected = set(stage.params) | set(stage.inputs) | stage_data[index]
            if declared != expected:
                raise ValueError(
                    f"第 {index} 段的图输入是 {sorted(declared)}，但流水的接口只"
                    f"允许 {sorted(expected)}；段图里不能有额外的输入"
                )

    def _build_backward(self) -> None:
        """每段一张反向图：参数梯度 + 段间输入梯度。"""
        self._bwd: List[Graph] = []
        self._input_name: List[Optional[str]] = []
        for stage in self._stages:
            wrt = [stage.graph.find(n) for n in stage.params]
            if stage.inputs:
                wrt.append(stage.graph.find(stage.inputs[0]))
            self._bwd.append(
                backward(stage.graph, wrt=wrt, active=[stage.output])
            )
            self._input_name.append(stage.inputs[0] if stage.inputs else None)

    # -- 内部 ---------------------------------------------------------

    def _replicate(self) -> None:
        for index, stage in enumerate(self._stages):
            self.backend.set_device(self.devices[index])
            self._params_on[index] = {
                name: self.backend.to_array(self.store[name]) for name in stage.params
            }

    def _split(self, batch: Mapping[str, Any], micro_batches: int) -> int:
        if isinstance(micro_batches, bool) or not isinstance(micro_batches, int):
            raise TypeError(f"micro_batches 必须是 int，收到 {micro_batches!r}")
        if micro_batches < 1:
            raise ValueError(f"micro_batches 必须 >= 1，收到 {micro_batches}")
        if not isinstance(batch, Mapping):
            raise TypeError(f"batch 必须是名字到数组的映射，得到 {type(batch).__name__}")

        data = {name: np.asarray(value) for name, value in batch.items()}
        missing = sorted(set(self._data) - set(data))
        if missing:
            raise KeyError(f"这些图输入没有提供数据: {missing}")
        unknown = sorted(set(data) - set(self._data))
        if unknown:
            raise KeyError(f"这些名字不是数据输入: {unknown}")
        for name, value in data.items():
            if value.ndim == 0:
                raise ValueError(f"数据输入 {name!r} 至少要有 1 维（按第 0 维切分）")
            if value.shape[1:] != self._data[name][1:]:
                raise ValueError(
                    f"数据输入 {name!r} 的形状 {value.shape[1:]} 与图声明的 "
                    f"{self._data[name][1:]} 不一致"
                )
        sizes = {name: int(value.shape[0]) for name, value in data.items()}
        if len(set(sizes.values())) != 1:
            raise ValueError(f"数据输入的第 0 维必须一致，得到 {sizes}")
        total = next(iter(sizes.values()))
        if total % micro_batches:
            raise ValueError(
                f"batch {total} 不能被 micro_batches {micro_batches} 整除；"
                "本层只支持等分（不等分需要按样本数加权，静态图表达不了）"
            )
        chunk = total // micro_batches
        for name, declared in self._data.items():
            if declared[0] != chunk:
                raise ValueError(
                    f"数据输入 {name!r} 每个 micro-batch 的第 0 维是 {chunk}，"
                    f"但图的静态形状是 {declared}；流水图要按 micro-batch 构图"
                )
        return chunk

    # -- 单步 ---------------------------------------------------------

    def step(self, batch: Mapping[str, Any], micro_batches: int = 1) -> float:
        """跑一步流水，返回各 micro-batch 损失的均值。"""
        chunk = self._split(batch, micro_batches)
        data = {name: np.asarray(value) for name, value in batch.items()}
        origin = self.backend.current_device()
        if not self._params_on:
            self._replicate()
        if self.concurrent:
            return self._step_concurrent(chunk, data, micro_batches, origin)

        totals: Dict[str, np.ndarray] = {
            name: np.zeros_like(self.store[name]) for name in self.store.names
        }
        losses: List[float] = []
        # 种子权重：把"每份样本均值"的梯度换成"整批均值 / 整批和"的梯度。
        # micro-batch 是等分的，所以均值口径下每份的权重就是 1 / 份数。
        seed = (
            1.0 / micro_batches if self.reduction == "mean" else float(chunk)
        )
        resident = _ResidentTracker()
        try:
            if self.schedule == "sequential":
                for mb in range(micro_batches):
                    state = self._forward_micro(mb, chunk, data, resident)
                    losses.append(self._backward_micro(state, totals, seed, resident))
            elif self.schedule == "gpipe":
                states = [
                    self._forward_micro(mb, chunk, data, resident)
                    for mb in range(micro_batches)
                ]
                for state in states:
                    losses.append(self._backward_micro(state, totals, seed, resident))
            else:
                losses.extend(
                    self._run_1f1b(chunk, data, micro_batches, totals, seed, resident)
                )
            # 种子已经带上了权重，这里不再做第二次缩放。
            self.optimizer.step(totals)
            self._replicate()
        finally:
            self.backend.set_device(origin)

        self.last_resident_peak = resident.peak
        self.steps += 1
        return float(np.mean(losses))

    def _run_1f1b(
        self,
        chunk: int,
        data: Mapping[str, np.ndarray],
        micro_batches: int,
        totals: Dict[str, np.ndarray],
        seed: float,
        resident: "_ResidentTracker",
    ) -> List[float]:
        """1F1B：预热 ``min(段数-1, 份数)`` 份，之后每反向一份就前向下一份。

        单进程串行切卡，"前向的 micro-batch 1 与反向的 micro-batch 0 **真正
        并发**"做不到——这里交换的是**顺序**，不是线程。收益是可验证的两条：

        - 数值与 GPipe 在同一容差内一致（顺序不改变归约结果，只是改变了
          "哪一份的中间值还在内存里"）；
        - 同时驻留的段间激活从"份数"降到 ``min(段数-1, 份数)``，
          用 ``last_resident_peak`` 记账，不靠估算。
        """
        stages = len(self._stages)
        losses: List[float] = []
        if stages == 1:
            # 只有一段时没有段间交替，1F1B 退化成逐份前向 + 反向
            for mb in range(micro_batches):
                state = self._forward_micro(mb, chunk, data, resident)
                losses.append(self._backward_micro(state, totals, seed, resident))
            return losses
        warmup = min(stages - 1, micro_batches)
        waiting: Dict[int, dict] = {}
        for mb in range(warmup):
            waiting[mb] = self._forward_micro(mb, chunk, data, resident)

        for mb in range(micro_batches):
            state = waiting.pop(mb)
            losses.append(self._backward_micro(state, totals, seed, resident))
            nxt = mb + warmup
            if nxt < micro_batches:
                waiting[nxt] = self._forward_micro(nxt, chunk, data, resident)
        return losses

    def _forward_micro(
        self,
        index: int,
        chunk: int,
        data: Mapping[str, np.ndarray],
        resident: "_ResidentTracker",
    ) -> dict:
        """一个 micro-batch 走完全部段的前向，返回留给反向的状态。

        段间激活留在**产生它的那张卡**上，反向到该段时直接用，不再从主机
        重新上传——否则每段要两头往返一趟，而这段激活本来就是这张卡算出来的。

        最后一段的损失只发起 D2H、不等待：反向的种子是常量，不读损失值，
        取值推迟到 :meth:`_backward_micro` 返回时。
        """
        start = index * chunk
        piece = {
            name: self.backend.to_array(value[start : start + chunk])
            for name, value in data.items()
        }
        count = len(self._stages)
        activations: List[Any] = [None] * count
        loss = 0.0
        for stage_index, stage in enumerate(self._stages):
            self.backend.set_device(self.devices[stage_index])
            if stage_index == 0:
                feed = dict(self._params_on[0])
            else:
                feed = dict(self._params_on[stage_index])
                feed[stage.inputs[0]] = copy_across_devices(
                    self.backend,
                    activations[stage_index - 1],
                    self.devices[stage_index],
                    src_device=self.devices[stage_index - 1],
                )
            feed.update({name: piece[name] for name in self._stage_data[stage_index]})
            out = self.backend.execute(stage.graph, feed)[stage.output]
            if stage_index == count - 1:
                # 只发起，不等：这次 D2H 与后面的反向 execute 重叠。
                loss = _host_async(self.backend, out)
            else:
                activations[stage_index] = out
        state = {"index": index, "piece": piece, "activations": activations, "loss": loss}
        resident.add(state)
        return state

    def _backward_micro(
        self,
        state: dict,
        totals: Dict[str, np.ndarray],
        seed: float,
        resident: "_ResidentTracker",
    ) -> float:
        """逆序反向，dout 沿段间边界传回去；结束后立刻释放该份的激活。

        每段的参数梯度只发起 D2H，不在这里等：更早段的反向 execute 可以
        先排上去。设备数组由 ``pending`` 的第三项持有，避免异步拷贝还没
        完成、arena 就把这块内存回收。
        """
        activations = state["activations"]
        piece = state["piece"]
        count = len(self._stages)
        dout: Any = None
        pending: List[Tuple[str, _HostCopy, Any]] = []
        for stage_index in reversed(range(count)):
            stage = self._stages[stage_index]
            self.backend.set_device(self.devices[stage_index])
            feed = dict(self._params_on[stage_index])
            if stage_index:
                feed[stage.inputs[0]] = activations[stage_index - 1]
            feed.update({name: piece[name] for name in self._stage_data[stage_index]})
            if stage_index == count - 1:
                # 标量损失的种子：等分权重直接写进种子，后面不再缩放梯度。
                feed["d" + stage.output] = np.asarray(
                    seed, dtype=self._loss_dtype
                )
            else:
                feed["d" + stage.output] = copy_across_devices(
                    self.backend,
                    dout,
                    self.devices[stage_index],
                    src_device=self.devices[stage_index + 1],
                )
            result = self.backend.execute(self._bwd[stage_index], feed)
            for name in stage.params:
                value = result["d" + name]
                pending.append((name, _host_async(self.backend, value), value))
            if stage_index > 0:
                dout = result["d" + stage.inputs[0]]
        # 全部段的反向都排完了，这时才逐块等拷贝结束并累加。
        for name, handle, _keep in pending:
            totals[name] += handle.value()
        # 这一份的段间激活到这里就没人再读了：马上放掉，峰值才有意义。
        state["activations"] = []
        resident.remove(state)
        return float(state["loss"])

    # -- 段级并发 -------------------------------------------------------

    def _concurrent_order(self, micro_batches: int) -> List[Tuple[str, int]]:
        """每段内部的动作顺序，与串行路径逐个动作同序。

        "同序"是数值逐位一致的前提：同一段对同一参数的梯度按 micro-batch
        升序累加，浮点加法顺序不变。跨段的先后由依赖自然决定，不在这里写死。
        """
        stages = len(self._stages)
        if self.schedule == "sequential":
            return [
                action
                for mb in range(micro_batches)
                for action in (("fwd", mb), ("bwd", mb))
            ]
        if self.schedule == "gpipe":
            return [("fwd", mb) for mb in range(micro_batches)] + [
                ("bwd", mb) for mb in range(micro_batches)
            ]
        if stages == 1:
            # 1F1B 只有一段时没有可交替的对象，退化成逐份前向 + 反向。
            return [
                action
                for mb in range(micro_batches)
                for action in (("fwd", mb), ("bwd", mb))
            ]
        warmup = min(stages - 1, micro_batches)
        order: List[Tuple[str, int]] = [("fwd", mb) for mb in range(warmup)]
        for mb in range(micro_batches):
            order.append(("bwd", mb))
            if mb + warmup < micro_batches:
                order.append(("fwd", mb + warmup))
        return order

    def _step_concurrent(
        self,
        chunk: int,
        data: Mapping[str, np.ndarray],
        micro_batches: int,
        origin: int,
    ) -> float:
        """每段一个工作线程，段间只交换主机数组。

        产生段做完 D2H 才 ``put``，消费段在自己的设备上 H2D；任何线程都只
        切自己的设备，不共享"当前设备"。异常经 :class:`_Slot` 沿依赖链
        传播：某个动作失败会把**自己的输出槽**置为错误，等待者醒来后重新
        抛出，因此不会留下永远阻塞的工作线程。
        """
        stage_count = len(self._stages)
        order = self._concurrent_order(micro_batches)

        totals: Dict[str, np.ndarray] = {
            name: np.zeros_like(self.store[name]) for name in self.store.names
        }
        stage_totals: Dict[int, Dict[str, np.ndarray]] = {
            index: {name: np.zeros_like(self.store[name]) for name in stage.params}
            for index, stage in enumerate(self._stages)
        }
        fwd_slots = {
            (index, mb): _Slot()
            for index in range(stage_count)
            for mb in range(micro_batches)
        }
        bwd_slots = {
            (index, mb): _Slot()
            for index in range(stage_count)
            for mb in range(micro_batches)
        }
        # 段间激活也用槽：前向失败时槽里带的是错误，而不是让下游读到一个
        # 缺失的 key（那样会把真正的失败原因盖成 KeyError）。
        activations = {
            (index, mb): _Slot()
            for index in range(stage_count)
            for mb in range(micro_batches)
        }
        pieces: Dict[Tuple[int, int], Dict[str, Any]] = {}
        live = [0]
        peak = [0]
        counter = threading.Lock()
        seed = 1.0 / micro_batches if self.reduction == "mean" else float(chunk)

        def piece_at(index: int, mb: int) -> Dict[str, Any]:
            """本段本份的数据：首次用时上传，反向结束后由 ``backward`` 释放。"""
            key = (index, mb)
            cached = pieces.get(key)
            if cached is None:
                start = mb * chunk
                cached = {
                    name: self.backend.to_array(data[name][start : start + chunk])
                    for name in self._stage_data[index]
                }
                pieces[key] = cached
            return cached

        def forward(index: int, mb: int) -> None:
            self.backend.set_device(self.devices[index])
            stage = self._stages[index]
            params = self._params_on[self.devices[index]]
            if index == 0:
                feed = dict(params)
            else:
                upstream = fwd_slots[(index - 1, mb)].get()
                feed = dict(params)
                feed[stage.inputs[0]] = self.backend.to_array(upstream)
            feed.update(piece_at(index, mb))
            out = self.backend.execute(stage.graph, feed)[stage.output]
            if index < stage_count - 1:
                # 留给**下一段**的反向；先入槽再交主机结果。
                activations[(index, mb)].put(out)
            fwd_slots[(index, mb)].put(self.backend.to_host(out))
            if index == stage_count - 1:
                with counter:
                    live[0] += 1
                    peak[0] = max(peak[0], live[0])

        def backward(index: int, mb: int) -> None:
            self.backend.set_device(self.devices[index])
            stage = self._stages[index]
            feed = dict(self._params_on[self.devices[index]])
            if index:
                feed[stage.inputs[0]] = activations.pop((index - 1, mb)).get()
            feed.update(piece_at(index, mb))
            if index == stage_count - 1:
                feed["d" + stage.output] = np.asarray(
                    seed, dtype=self._loss_dtype
                )
            else:
                dout = bwd_slots[(index + 1, mb)].get()
                feed["d" + stage.output] = self.backend.to_array(dout)
            result = self.backend.execute(self._bwd[index], feed)
            for name in stage.params:
                stage_totals[index][name] += self.backend.to_host(result["d" + name])
            if index:
                bwd_slots[(index, mb)].put(
                    self.backend.to_host(result["d" + stage.inputs[0]])
                )
            else:
                bwd_slots[(index, mb)].put(None)
                with counter:
                    live[0] -= 1
            pieces.pop((index, mb), None)

        def guarded(action: Any, owners: Tuple[_Slot, ...], *args: Any) -> None:
            """把动作的失败写进它自己的全部输出槽，让依赖者能醒来重抛。"""
            try:
                action(*args)
            except BaseException as exc:
                for owner in owners:
                    owner.fail(exc)
                raise

        executors = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"af-pipe-{index}")
            for index in range(stage_count)
        ]
        try:
            futures = []
            for index in range(stage_count):
                executor = executors[index]
                for kind, mb in order:
                    if kind == "fwd":
                        owners = (
                            fwd_slots[(index, mb)],
                            activations[(index, mb)],
                        )
                        futures.append(
                            executor.submit(guarded, forward, owners, index, mb)
                        )
                    else:
                        owners = (bwd_slots[(index, mb)],)
                        futures.append(
                            executor.submit(guarded, backward, owners, index, mb)
                        )
            error: Optional[BaseException] = None
            for future in futures:
                try:
                    future.result()
                except BaseException as exc:  # 先等全部结束，再抛第一个失败
                    if error is None:
                        error = exc
            if error is not None:
                raise error

            for index in range(stage_count):
                totals.update(stage_totals[index])
            self.optimizer.step(totals)
            self._replicate()
        finally:
            for executor in executors:
                executor.shutdown(wait=True)
            self.backend.set_device(origin)

        losses = [
            float(fwd_slots[(stage_count - 1, mb)].get())
            for mb in range(micro_batches)
        ]
        self.last_resident_peak = peak[0]
        self.steps += 1
        return float(np.mean(losses))

    def __repr__(self) -> str:
        return (
            f"PipelineTrainer(stages={len(self._stages)}, devices={self.devices}, "
            f"params={len(self.store)}, reduction={self.reduction!r}, "
            f"schedule={self.schedule!r}, concurrent={self.concurrent!r})"
        )


class _ResidentTracker:
    """记"前向已完成、反向还没做"的 micro-batch 数。

    不是显存字节数：同一段激活的形状由图的静态形状决定，而**有几份同时
    活着**才是调度决定的量。GPipe 的峰值等于份数，1F1B 的上限是段数减一。
    """

    __slots__ = ("live", "peak")

    def __init__(self) -> None:
        self.live = 0
        self.peak = 0

    def add(self, state: dict) -> None:
        self.live += 1
        if self.live > self.peak:
            self.peak = self.live

    def remove(self, state: dict) -> None:
        self.live -= 1


class _Slot:
    """一次跨线程交接：要么一个值，要么一个异常，谁先到算谁。

    不能用 ``Future``：消费者可能先于生产者的 ``submit`` 执行（依赖链上的
    任务由协调者按段依次提交），而 ``Future`` 只能在提交时拿到。槽对象在
    派发前就建好，生产者 ``put`` / ``fail``，消费者 ``get`` 阻塞等待。
    """

    __slots__ = ("_event", "_value", "_error")

    def __init__(self) -> None:
        self._event = threading.Event()
        self._value: Any = None
        self._error: Optional[BaseException] = None

    def put(self, value: Any) -> None:
        self._value = value
        self._event.set()

    def fail(self, exc: BaseException) -> None:
        self._error = exc
        self._event.set()

    def get(self) -> Any:
        self._event.wait()
        if self._error is not None:
            raise self._error
        return self._value
