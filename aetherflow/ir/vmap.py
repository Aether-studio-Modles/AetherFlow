"""图级 ``vmap``：把「单样本图」变成「批量图」。

JAX 的 ``vmap`` 是一个变换：函数体只写单样本逻辑，变换把 batch 维插到指定
输入的前面，逐算子推出批量版本。这里做的是同一件事的 IR 版本——**不引入新的
执行机制**，只把原图重建成一张「被映射的中间值都多一个前导维」的普通图，仍然
交给任何后端执行。

为什么大多数算子不需要逐条写「批量规则」
----------------------------------------
前插维在**最前面**，于是：

- 逐元素 / 广播（``add`` / ``relu`` / ``where`` / ``cast`` …）：广播规则天然
  保留前导维，直接复用 ``op.infer``；
- ``matmul``：已经是批量语义（``(..., M, K) x (..., K, N)``），
  ``_broadcast_shape`` 会把 ``(B,)`` 并进 batch 维；
- ``embedding``：输出形状是 ``ids.shape + table.shape[1:]``，多一层前导维自动
  成立；
- 归约 / softmax / layernorm / rmsnorm：默认的 ``axis=-1`` 不会因为前插而改变
  含义——负轴是「从右数」，前插在最左边。

真正需要改写的只有两类：

1. **显式正轴**（``axis=0`` / ``dim=2`` / ``axes=(0,)``）：前插一维后同一根轴
   的位置加一，负轴不动；
2. **位置列表与绝对形状**（``transpose`` 的 ``perm``、``reshape`` /
   ``broadcast_to`` 的 ``shape``）：``perm`` 前插 0 并把其余位置加一；
   ``shape`` 前插 batch 维。

规则因此按 **attrs 的键名**（``axis`` / ``axes`` / ``dim`` / ``perm`` /
``shape``）而不是算子名维护：新增一个用 ``axis`` 的算子不需要回来改这里。

不支持的算子
------------
注意力、``rope``、``scan_linear``、``lif_seq``、``fused_*``、卷积这类算子的
语义是「整张张量的某个特定维」（时间维、头维、窗口），前插一维之后含义会变
而不是多一层循环。它们在 ``_UNSUPPORTED`` 里显式拒绝并指明节点——不做「看起来
能跑」的近似。

输出
----
``out_axes=0`` 要求每个输出都真的依赖被映射的输入（否则它没有 batch 维可前
插）；不满足时显式报错，而不是把常量悄悄广播成 ``(B, ...)``。

与 ``backward`` 的组合
----------------------
``vmap`` 只处理前向图。要拿 per-sample 梯度，先 ``backward`` 建梯度图、再
``vmap`` 它，并把种子输入也标成 ``in_axes=0``——梯度图只是普通图，不特殊。
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

from .graph import Graph
from .types import TensorType

__all__ = ["vmap", "VmapError"]


class VmapError(ValueError):
    """``vmap`` 无法变换这张图（不支持的算子 / 轴组合 / 非静态 batch）。"""


#: v1 明确不支持的算子：语义按「整张张量的某个特定维」定义（时间维、头维、
#: 窗口），前插 batch 维会改变含义，而不是简单地多一层循环。
_UNSUPPORTED = frozenset(
    {
        "attention",
        "rope",
        "scan_linear",
        "scan_linear_backward",
        "fused_selective_scan",
        "fused_selective_scan_backward",
        "lif_seq",
        "lif_seq_backward",
        "dropout_mask",
        "conv1d",
        "conv2d",
        "conv3d",
    }
)

#: 形状属性需要前插 batch 维的算子（其余算子的 ``shape`` 是输出形状之类的
#: 元信息，不该动）。
_SHAPE_OPS = frozenset({"reshape", "broadcast_to"})

#: 位置列表属性：前插 0 之后其余位置整体加一。
_PERM_OPS = frozenset({"transpose"})


def _axis_list(axes, n: int, what: str) -> Tuple[Optional[int], ...]:
    if isinstance(axes, int) and not isinstance(axes, bool):
        axes = (axes,) * n
    try:
        axes = tuple(axes)
    except TypeError as exc:  # noqa: BLE001
        raise VmapError(f"{what} 必须是 int 或序列，得到 {axes!r}") from exc
    if len(axes) != n:
        raise VmapError(f"{what} 有 {len(axes)} 项，但图有 {n} 个输入")
    for axis in axes:
        if axis is None:
            continue
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise VmapError(f"{what} 的每项必须是 0 或 None，得到 {axis!r}")
        if axis != 0:
            raise VmapError(
                f"{what}={axis} 暂不支持：v1 只做「前插 batch 维」（0）或「不映射」（None）"
            )
    return axes


def _shift_axis(value):
    """把非负轴加一；负轴（含负元组）保持不变。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value + 1 if value >= 0 else value
    if isinstance(value, (list, tuple)):
        return type(value)(
            v + 1 if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else v
            for v in value
        )
    return value


def _shift_attrs(op_name: str, attrs: dict, batched: Sequence[bool], batch: int) -> None:
    """按 attrs 的键名把「同一根轴 / 同一个位置」平移到前插维之后。"""
    if not any(batched):
        return
    if op_name in _PERM_OPS and "perm" in attrs:
        attrs["perm"] = (0,) + tuple(int(p) + 1 for p in attrs["perm"])
    if op_name in _SHAPE_OPS and "shape" in attrs and batched[0]:
        attrs["shape"] = (batch,) + tuple(attrs["shape"])
    for key in ("axis", "axes", "dim"):
        if key in attrs:
            attrs[key] = _shift_axis(attrs[key])


def vmap(
    graph: Graph,
    in_axes=0,
    out_axes: int = 0,
    *,
    batch: int,
    name: Optional[str] = None,
) -> Graph:
    """把单样本图 ``graph`` 重建成批量图，返回新图（原图不动）。

    ``batch`` 是静态 batch 大小：IR 是静态图，批量维必须在构图期就确定（运行期
    换 batch 请另建一张图）。``in_axes`` 可以是 ``0``（所有输入都带 batch）或与
    输入等长的序列，元素取 ``0``（该输入带 batch）或 ``None``（该输入整体广播，
    例如权重）。

    ``out_axes=0``：每个输出都在最前面多一维 batch。输出若完全不依赖被映射的
    输入，直接报 :class:`VmapError`——它没有 batch 维可前插。
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"vmap 需要 Graph，得到 {type(graph).__name__}")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise VmapError(f"batch 必须是正整数，得到 {batch!r}")
    inputs = graph.inputs
    axes = _axis_list(in_axes, len(inputs), "in_axes")
    if out_axes not in (0, None):
        raise VmapError(f"out_axes={out_axes} 暂不支持：v1 只做前插（0）")
    if all(axis is None for axis in axes):
        raise VmapError("至少需要一个输入带 in_axes=0（全部 None 时没有 batch 可插）")

    new = Graph(name or f"{graph.name}_vmap")
    mapping = {}
    for value, axis in zip(inputs, axes):
        if axis is None:
            nv = new.input(value.name, value.type)
        else:
            nv = new.input(
                value.name, TensorType(value.type.dtype, (batch,) + value.type.shape)
            )
        mapping[value] = nv

    for node in graph.nodes:
        if node.op.name in _UNSUPPORTED:
            raise VmapError(
                f"vmap 不支持算子 {node.op.name!r}（节点 {node.output.name!r}）："
                "它的语义按整张张量的特定维定义，前插 batch 维会改变含义；"
                "请把这段留给调用方循环"
            )
        new_args = [mapping[arg] for arg in node.inputs]
        batched = [
            nv.type.rank == old.type.rank + 1
            for nv, old in zip(new_args, node.inputs)
        ]
        attrs = dict(node.attrs)
        _shift_attrs(node.op.name, attrs, batched, batch)
        try:
            node.op.infer(tuple(a.type for a in new_args), attrs)
        except Exception as exc:  # noqa: BLE001
            raise VmapError(
                f"vmap 在节点 {node.output.name!r}（{node.op.name}）上无法推导批量类型："
                f"{exc}"
            ) from exc
        mapping[node.output] = new.add_node(
            node.op.name, new_args, attrs, name=node.output.name
        )

    for value, alias in zip(graph.outputs, graph.output_names):
        nv = mapping[value]
        if out_axes == 0 and nv.type.rank == value.type.rank:
            raise VmapError(
                f"输出 {alias!r} 不依赖任何被映射的输入，没有 batch 维可前插"
            )
        new.output(nv, alias)
    return new
