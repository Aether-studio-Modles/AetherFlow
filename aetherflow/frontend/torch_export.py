"""torch.export -> AetherFlow IR。

只做"翻译"，不做任何优化；优化属于中层 IR 的职责。

设计约束：
1. torch 只在模块内延迟导入，缺 torch 时本模块导入不报错，调用时报明确错误。
2. 只翻译已知的 aten 算子。未知算子抛 ``UnsupportedOperatorError``，
   绝不静默跳过或用近似算子代替——那会让"对齐失败"变成不可解释的问题。
3. 参数一律降级为图输入，运行时由 ``ImportedModel.feed`` 组装；``torch.export``
   提升出来的常量张量（``lifted_tensor`` / ``get_attr``）落成 IR 的 ``constant``
   节点，不混进用户输入——否则调用方会被要求喂一个本该写在图里的值（5.224）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ..ir.graph import Graph, Value
from ..ir.types import DType, TensorType, bf16, boolean, f16, f32, f64, i32
from .compat import TorchCompatibility, check_torch

try:  # 可选依赖：没有 torch 的机器上内核仍可用
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


class UnsupportedOperatorError(NotImplementedError):
    """目标算子在当前 adapter 里没有对应降级规则。"""


_TORCH_DTYPE = {
    "float32": f32,
    "float64": f64,
    "float16": f16,
    "bfloat16": bf16,
    # 整数只有 i32 一种载体（IR 没有 i64）：int32 无损，int64 收窄。
    # 收窄不是"静默截断"——执行器入口的 ``_check_input_dtype`` 会先验范围，
    # 越界值在入口就报错（见 5.181）。
    "int32": i32,
    "int64": i32,
    # bool 是掩码载体：比较 / logical_* / where / masked_fill 的条件，不参与
    # 算术；显式 cast（``to(dtype=torch.bool)`` / ``x.bool()`` / ``type_as``）
    # 可以双向进出，落成 IR 的 ``cast``（见 5.340）。
    "bool": boolean,
}

#: 导入时允许落成 ``constant`` 节点的最大元素数。与常量折叠的上限同量级：
#: 再大的"常量"往 attrs 里塞，序列化体积和反序列化开销都会失控，应该改成
#: 参数或显式输入。
MAX_IMPORTED_CONSTANT_ELEMENTS = 65536

#: IR dtype -> torch dtype 名。用于把常量构造（zeros/full/arange）落成张量；
#: i32 的载体在 torch 里用 int32（IR 没有 i64）。
_IR_TO_TORCH = {
    "f16": "float16",
    "bf16": "bfloat16",
    "f32": "float32",
    "f64": "float64",
    "i32": "int32",
    "bool": "bool",
}


@dataclass
class ImportedModel:
    """一次导入的产物：一张 IR 图 + 参数取值 + 组装 feed 的方法。"""

    graph: Graph
    parameters: Dict[str, np.ndarray] = field(default_factory=dict)
    user_inputs: List[str] = field(default_factory=list)

    def feed(self, **user_values: np.ndarray) -> Dict[str, np.ndarray]:
        for name in user_values:
            if name not in self.user_inputs:
                raise KeyError(f"{name} 不是该模型的用户输入，可选: {self.user_inputs}")
        missing = [n for n in self.user_inputs if n not in user_values]
        if missing:
            raise KeyError(f"缺少用户输入: {missing}")
        merged = dict(self.parameters)
        merged.update({k: np.asarray(v) for k, v in user_values.items()})
        return merged

    def describe(self) -> str:
        lines = [f"图 {self.graph.name}: {len(self.graph.nodes)} 个节点"]
        lines.append(f"  参数 {len(self.parameters)} 个，用户输入 {self.user_inputs}")
        for name, arr in self.parameters.items():
            lines.append(f"    {name:24s} {tuple(arr.shape)} {arr.dtype}")
        return "\n".join(lines)


def _require_torch() -> TorchCompatibility:
    """确认 torch 可用**且**在兼容矩阵内，返回对应的矩阵行。

    版本不在矩阵里时抛 ``UnsupportedTorchVersion``（见 :mod:`.compat`）：
    ``torch.export`` 的 IR 细节会随版本变，没验证过的版本不该被当成能用。
    """
    if not _TORCH_AVAILABLE:
        raise ImportError("需要 torch 才能导入 torch.export 的模型；torch 是可选依赖")
    return check_torch(torch)


def _to_dtype(dtype: Any, row: Optional[TorchCompatibility] = None) -> DType:
    key = str(dtype).replace("torch.", "")
    if key not in _TORCH_DTYPE:
        supported = "、".join(sorted(_TORCH_DTYPE))
        raise UnsupportedOperatorError(
            f"不支持的 dtype: {dtype}；矩阵内的 dtype 是 {supported}"
            "（int64 会按 i32 承载，越界值在入口拒绝）"
        )
    if row is not None and not row.accepts_dtype(key):
        raise UnsupportedOperatorError(
            f"dtype {key} 不在 torch 兼容矩阵的 {row.span} 行里"
            f"（该行声明 {list(row.dtypes)}）；声明与入口共用同一份事实来源"
        )
    return _TORCH_DTYPE[key]


def _constant_node(
    g: Graph, value: Any, source: str, row: Optional[TorchCompatibility] = None
) -> Value:
    """把 torch 常量张量落成 IR 的 ``constant`` 节点。

    常量写进 attrs（``data``），所以图仍然自包含、可序列化。超过上限就显式
    拒绝：再大的值应该改成参数或显式输入，而不是塞进图属性里。
    """
    if not hasattr(value, "detach"):
        raise UnsupportedOperatorError(
            f"{source} 不是常量张量（{type(value).__name__}），无法落成 constant 节点"
        )
    tensor = value.detach().cpu()
    dtype = _to_dtype(tensor.dtype, row)
    # numpy 没有 bfloat16：先转 float32 取位；执行器在节点边界按 bf16 量化。
    if str(tensor.dtype) == "torch.bfloat16":
        tensor = tensor.float()
    arr = tensor.numpy()
    if arr.size > MAX_IMPORTED_CONSTANT_ELEMENTS:
        raise UnsupportedOperatorError(
            f"{source} 有 {arr.size} 个元素，超过导入上限 "
            f"{MAX_IMPORTED_CONSTANT_ELEMENTS}；请改成显式输入或参数"
        )
    if dtype is i32 and arr.size and (
        int(arr.min()) < -(2 ** 31) or int(arr.max()) > 2 ** 31 - 1
    ):
        # 直接落成 constant 会绕过执行器入口的范围检查：在这里拒绝，
        # 而不是让 numpy 构造时溢出或静默截断。
        raise UnsupportedOperatorError(
            f"{source} 的整数值超出 i32 范围（IR 只有 i32 载体）；"
            "请改成显式输入，让执行器入口报出具体越界值"
        )
    attrs = {
        "dtype": dtype,
        "shape": tuple(int(dim) for dim in arr.shape),
        "data": arr.tolist(),
    }
    return g.add_node("constant", [], attrs)


def _shape_of(value: Any) -> tuple:
    shape = getattr(value, "shape", None)
    if shape is None:
        raise UnsupportedOperatorError(f"无法从 {value!r} 取得形状")
    dims = []
    for dim in shape:
        # 静态导出里 shape 的元素是 int；torch 的动态维是 SymInt，直接 int()
        # 会触发一次 guard 把它具体化成一个"碰巧这次成立"的数字，导出的图
        # 却不再对别的形状成立。这里显式拒绝，让调用方先固定该维。
        if not isinstance(dim, int):
            raise UnsupportedOperatorError(
                f"torch 导入只接受静态形状，遇到动态维 {dim!r}（{type(dim).__name__}）；"
                "请先用 torch._dynamo.mark_static 固定该维，或按具体输入尺寸导出"
            )
        dims.append(int(dim))
    return tuple(dims)


def _norm_dim(dim: int, rank: int) -> int:
    return dim + rank if dim < 0 else dim


def _int_pair(value: Any, name: str) -> Optional[tuple]:
    """把 aten 的 ``int[2]`` 属性规范成二元组；空列表表示"用默认值"。"""
    if value is None:
        return None
    if isinstance(value, bool):
        raise UnsupportedOperatorError(f"{name} 不能是 bool")
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        if len(value) == 1:
            return (int(value[0]), int(value[0]))
        if len(value) == 2:
            return (int(value[0]), int(value[1]))
    raise UnsupportedOperatorError(f"{name} 必须是 int 或长度 2 的序列，收到 {value!r}")


def _int_spatial(value: Any, rank: int, name: str) -> Optional[tuple]:
    """把 aten 的空间属性规范成 ``rank`` 元组；空列表表示"用默认值"。

    conv1d/conv3d 的 stride/padding/dilation 在 ATen 里分别是一元/三元列表，
    但模型导出成标量或单元素列表也很常见，三种写法都要认。
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise UnsupportedOperatorError(f"{name} 不能是 bool")
    if isinstance(value, int):
        return (value,) * rank
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        if len(value) == 1:
            return (int(value[0]),) * rank
        if len(value) == rank:
            return tuple(int(v) for v in value)
    raise UnsupportedOperatorError(
        f"{name} 必须是 int 或长度 {rank} 的序列，收到 {value!r}"
    )


def _nonconstant_pad_axis(
    g: Graph, x: Value, dim: int, before: int, after: int, mode: str, node_name: str
) -> Value:
    """把 reflect / replicate / circular 的单维填充展开成 slice / flip / concat。

    IR 的 ``pad`` 只补零；这三种模式的语义是"取输入自身的边界元素"，用已有
    重排原语拼出来即可，不需要新的设备内核。逐维独立填充与 torch 的定义一致
    （每维的下标映射互不影响），所以外层对 pad 列表逐对处理。

    上限与 torch 对齐：reflect 要求填充量 < 维长（不含边缘元素），circular
    要求 <= 维长（最多绕一圈）；replicate 无上限。超出时显式拒绝，而不是让
    slice 的空区间在类型推导里变成另一个错误。
    """
    size = x.type.shape[dim]
    if not isinstance(size, int):
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 pad mode={mode!r} 落在符号维 {size!r} 上；"
            "非 constant 填充要读取边界元素，请先固定该维"
        )
    if size <= 0:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 pad mode={mode!r} 作用在长度为 0 的第 {dim} 维"
        )
    if mode == "reflect" and (before >= size or after >= size):
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 pad mode='reflect' 在长度为 {size} 的第 {dim} 维上"
            f"要求 (before, after)=({before}, {after})，必须小于该维长度"
        )
    if mode == "circular" and (before > size or after > size):
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 pad mode='circular' 在长度为 {size} 的第 {dim} 维上"
            f"要求 (before, after)=({before}, {after})，最多绕一圈（<= {size}）"
        )

    parts: List[Value] = []
    if before:
        if mode == "reflect":
            # 左填充是 x[before], ..., x[1]：取 [1, before+1) 再反转。
            head = g.flip(g.slice(x, dim=dim, start=1, stop=before + 1), axis=dim)
        elif mode == "replicate":
            edge = g.slice(x, dim=dim, start=0, stop=1)
            shape = list(edge.type.shape)
            shape[dim] = before
            head = g.broadcast_to(edge, shape=tuple(shape))
        else:  # circular：从尾部跨到头部
            head = g.slice(x, dim=dim, start=size - before, stop=size)
        parts.append(head)
    parts.append(x)
    if after:
        if mode == "reflect":
            # 右填充是 x[size-2], ..., x[size-1-after]：取 [size-1-after, size-1) 再反转。
            tail = g.flip(
                g.slice(x, dim=dim, start=size - 1 - after, stop=size - 1), axis=dim
            )
        elif mode == "replicate":
            edge = g.slice(x, dim=dim, start=size - 1, stop=size)
            shape = list(edge.type.shape)
            shape[dim] = after
            tail = g.broadcast_to(edge, shape=tuple(shape))
        else:  # circular：从头部绕到尾部
            tail = g.slice(x, dim=dim, start=0, stop=after)
        parts.append(tail)
    return g.concat(*parts, axis=dim)


def _constant_pad_axis(
    g: Graph, x: Value, dim: int, before: int, after: int, fill: Value, node_name: str
) -> Value:
    """constant 模式且 value != 0：把标量常量广播成两端块再拼接。

    等价于"先补零、再把新增区域换成 value"，但不需要 mask / where 这类中间
    张量：新增区域在每一维都是两个连续块，形状由 ``x`` 的静态维直接给出。
    逐维处理与 torch 的定义一致（每维的下标映射互不影响）。
    """
    if not isinstance(x.type.shape[dim], int):
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 constant pad 落在符号维 {x.type.shape[dim]!r} 上；"
            "concat 需要拼接维是静态量，请先固定该维"
        )
    shape = list(x.type.shape)
    parts: List[Value] = []
    if before:
        head_shape = list(shape)
        head_shape[dim] = before
        parts.append(g.broadcast_to(fill, shape=tuple(head_shape)))
    parts.append(x)
    if after:
        tail_shape = list(shape)
        tail_shape[dim] = after
        parts.append(g.broadcast_to(fill, shape=tuple(tail_shape)))
    return g.concat(*parts, axis=dim)


def _constant_fill_value(dtype: DType, value: Any, node_name: str) -> float:
    """把 pad 的 value 规范成 ``constant`` 节点可承载的标量。

    ``constant`` 的 ``value`` 属性按 float 存储，再由参考语义转换为目标 dtype；
    对整型 / bool 做一次显式校验，避免 1.5 被 numpy 静默截断成 1 这种"看起来
    能跑、语义却和 torch 不同"的情况。
    """
    raw = float(value)
    if dtype is boolean:
        return 1.0 if raw != 0.0 else 0.0
    if dtype is i32:
        if raw != int(raw):
            raise UnsupportedOperatorError(
                f"节点 {node_name} 的 pad value={value} 不是整数，"
                f"但输入 dtype 是 {dtype.value}；torch 在这里会报错"
            )
        return float(int(raw))
    return raw


def import_exported(
    exported_program: Any, name: str = "imported", param_prefix: str = "p_"
) -> ImportedModel:
    """把 ``torch.export.ExportedProgram`` 翻译成 IR 图。"""
    row = _require_torch()

    gm = exported_program.graph_module
    sig = exported_program.graph_signature
    state = {k: v.detach().cpu().numpy() for k, v in exported_program.state_dict.items()}
    param_by_input: Dict[str, str] = dict(getattr(sig, "inputs_to_parameters", {}) or {})
    # buffers（如 BN 的 running_mean / running_var）同样是图输入，但它们不是
    # 可训练参数，只出现在 inputs_to_buffers 里。两者都要从 state_dict 取。
    buffer_by_input: Dict[str, str] = dict(getattr(sig, "inputs_to_buffers", {}) or {})
    state_by_input = {**param_by_input, **buffer_by_input}
    # ``torch.export`` 会把 forward 里的字面量张量提升成 placeholder（名字常见
    # ``c_lifted_tensor_0``）。它们既不是参数也不是缓冲，但同样**不是**用户输入：
    # 按原样走会要求调用方喂一个本该写在图里的常量。这里只认图签名明确登记的
    # 提升常量，其余 placeholder 仍按用户输入处理（不靠名字猜）。
    const_by_input: Dict[str, str] = dict(
        getattr(sig, "inputs_to_lifted_tensor_constants", {}) or {}
    )
    lifted_constants = getattr(exported_program, "tensor_constants", None)
    if lifted_constants is None:
        lifted_constants = getattr(exported_program, "constants", {}) or {}

    g = Graph(name)
    env: Dict[str, Any] = {}
    parameters: Dict[str, np.ndarray] = {}
    user_inputs: List[str] = []

    # torch.export 会把所有 buffer 提升为 placeholder，包括与推理无关的
    # ``num_batches_tracked``（int64 标量）。它们不进 IR 的 dtype 体系，
    # 也不该变成用户必须喂的输入——先算出真正被引用的 placeholder。
    #
    # 训练态 BatchNorm 还会在 SSA 图里留下 ``add_(num_batches_tracked, 1)``：
    # 输出 0 使用者，唯一可观测的效果是改那个 buffer。IR 的值不可变、也没有
    # "图外状态"，这类节点只能跳过（running stats 由训练循环维护，5.26 /
    # 5.208）。只放行"目标确实是 buffer"的节点：写到用户输入或参数上的原地
    # 写仍然交给翻译器明确拒绝，而不是悄悄丢掉。
    #
    # ``ep.run_decompositions()`` 之后还会多出取 save_mean / save_invstd 的
    # ``getitem``：同样是 0 使用者。它们没有可观测效果，跳过即可，否则会在
    # "只保留第 0 个输出"的约定上报错。
    no_op_mutations: set = set()
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.users or not node.args:
            continue
        if getattr(node.target, "__name__", "") == "getitem":
            no_op_mutations.add(node.name)
            continue
        first = node.args[0]
        if getattr(first, "name", None) in buffer_by_input:
            no_op_mutations.add(node.name)

    # 图输出也分两类：用户输出，以及 torch.export 附带的 buffer 更新 / save
    # 中间量（训练态 BN 的 num_batches_tracked、save_mean / save_invstd）。
    # 后者不属于张量语义——它们甚至可能是 IR 不支持的 int64——连同只服务它们
    # 的那部分子图一起不翻译。用户输出的可达闭包用来决定哪些 placeholder
    # 真正需要、哪些节点要翻译。
    def _closure(roots):
        seen: Dict[str, Any] = {}
        stack = list(roots)
        while stack:
            v = stack.pop()
            if v.name in seen:
                continue
            seen[v.name] = v
            stack.extend(getattr(v, "all_input_nodes", ()))
        return seen

    user_outs = set(getattr(sig, "user_outputs", ()) or ())
    output_node = next(n for n in gm.graph.nodes if n.op == "output")
    slots = list(output_node.args[0])
    if user_outs:
        kept_slots = [v for v in slots if v.name in user_outs]
        dropped_slots = [v for v in slots if v.name not in user_outs]
    else:
        kept_slots, dropped_slots = slots, []
    live = _closure(kept_slots)
    dead = {k: v for k, v in _closure(dropped_slots).items() if k not in live}

    used: set = set(live)

    for node in gm.graph.nodes:
        if node.name in dead:
            continue
        if node.op == "placeholder":
            if node.name not in used:
                continue
            if node.name in const_by_input:
                key = const_by_input[node.name]
                if key not in lifted_constants:
                    raise KeyError(
                        f"提升常量 {key!r}（节点 {node.name}）不在导出的常量表里"
                    )
                env[node.name] = _constant_node(
                    g, lifted_constants[key], f"常量 {key!r}", row
                )
                continue
            val = node.meta["val"]
            t = TensorType(_to_dtype(val.dtype, row), _shape_of(val))
            env[node.name] = g.input(node.name, t)
            if node.name in state_by_input:
                key = state_by_input[node.name]
                if key not in state:
                    raise KeyError(f"参数 {key} 不在 state_dict 中")
                parameters[node.name] = state[key]
            else:
                user_inputs.append(node.name)
        elif node.op == "call_function":
            if node.name in no_op_mutations:
                continue  # buffer 的原地自增/写回：图外语义，见上面的说明
            env[node.name] = _translate(g, node, env)
        elif node.op == "get_attr":
            # 有些导出形态把常量留在 GraphModule 的属性上，而不是提升成
            # placeholder。值与 placeholder 常量同源，落成同一个 constant 节点。
            raw = getattr(gm, str(node.target), None)
            if raw is None:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 引用的属性 {node.target!r} 不在 GraphModule 上"
                )
            env[node.name] = _constant_node(g, raw, f"属性 {node.target!r}", row)
        elif node.op == "output":
            names = list(getattr(sig, "user_outputs", ()) or ())
            for i, v in enumerate(kept_slots):
                out_name = names[i] if i < len(names) else f"out{i}"
                g.output(env[v.name], out_name)
        else:
            raise UnsupportedOperatorError(f"未知节点类型 {node.op}（{node.name}）")

    return ImportedModel(graph=g, parameters=parameters, user_inputs=user_inputs)


def _conv2d(g: Graph, node: Any, args: List[Any], a, n) -> Value:
    """``aten.conv1d/2d/3d`` / ``aten.convolution`` -> IR 的 ``convNd``。

    三者的参数表相同，只有空间维数不同（输入秩 3/4/5）。``convolution`` 在
    dilation 之后还带 ``transposed`` / ``output_padding``，且 groups 在最后。
    转置卷积不引入第二套卷积语义，直接落到 ``conv2d_input_grad``
    （见 ``_conv_transpose2d``）；转置只支持 2D。

    按输入秩选择 IR 算子，而不是按 target：同一个 ``convolution`` 节点可以
    是一维、二维或三维，target 里看不出来。
    """
    x = a(0)
    rank = x.type.rank
    if rank not in (3, 4, 5):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的卷积输入是秩 {rank}；只支持 1D/2D/3D（秩 3/4/5）"
        )
    spatial = rank - 2

    if str(node.target) == "aten.convolution.default":
        transposed = bool(n(6))
        output_padding = _int_pair(n(7), "output_padding") if len(args) > 7 else None
        stride, padding, dilation, groups = n(3), n(4), n(5), int(n(8))
        if transposed:
            if rank != 4:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的转置卷积是秩 {rank}；转置卷积目前只支持 2D"
                )
            return _conv_transpose2d(
                g, node, args, a, stride, padding, dilation,
                output_padding or (0, 0), groups,
            )
        if output_padding is not None and any(output_padding):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 output_padding={output_padding} 只对转置卷积有意义"
            )
    else:
        stride = n(3) if len(args) > 3 else None
        padding = n(4) if len(args) > 4 else None
        dilation = n(5) if len(args) > 5 else None
        groups = int(n(6)) if len(args) > 6 else 1

    w = a(1)
    attrs: Dict[str, Any] = {"groups": groups}
    for key, value in (
        ("stride", _int_spatial(stride, spatial, "stride")),
        ("padding", _int_spatial(padding, spatial, "padding")),
        ("dilation", _int_spatial(dilation, spatial, "dilation")),
    ):
        if value is not None:
            attrs[key] = value

    inputs = [x, w]
    if len(args) > 2 and args[2] is not None:
        inputs.append(a(2))
    return g.add_node({3: "conv1d", 4: "conv2d", 5: "conv3d"}[rank], inputs, attrs)


def _einsum(
    g: Graph, node: Any, args: List[Any], kwargs: Dict[str, Any], env: Dict[str, Any]
) -> Value:
    """``aten.einsum`` -> IR 的 ``einsum``。

    ATen 的参数顺序是 ``(equation, operands)``：equation 是字符串字面量，
    operands 是 FX 节点组成的列表——不是位置化的张量参数，所以不能用 ``a``
    逐个取。两种写成关键字的形态也一并接受。
    """
    equation = _aten_arg(args, kwargs, 0, "equation", None)
    operands = _aten_arg(args, kwargs, 1, "operands", None)
    if not isinstance(equation, str):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 einsum 缺少方程字符串，得到 {equation!r}"
        )
    if not isinstance(operands, (list, tuple)) or not operands:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 einsum 需要至少 1 个操作数，得到 {operands!r}"
        )
    values = []
    for item in operands:
        value = env.get(getattr(item, "name", ""))
        if not isinstance(value, Value):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 einsum 操作数 {item!r} 不是图内的值"
            )
        values.append(value)
    return g.add_node("einsum", values, {"equation": equation})


def _conv_transpose2d(
    g: Graph, node: Any, args: List[Any], a, stride, padding, dilation,
    output_padding: tuple, groups: int,
) -> Value:
    """``aten.convolution``（transposed=True）-> ``conv2d_input_grad`` + bias。

    转置卷积与"conv2d 对输入的梯度"是同一条散射关系：``y[n,co,oh,ow]`` 收到
    ``x[n,ci,ih,iw]`` 的贡献当且仅当 ``oh = ih*sh - ph + k*dh``。IR 里已经有
    这个语义（``conv2d_input_grad``），所以这里只做布局换算，不新增算子、
    也不引入第二套卷积定义。

    两个细节：

    - ``output_padding`` 只改变输出尺寸（多出的行/列没有输入贡献，恒为 0），
      因此它体现在 ``input_shape`` 上。CUDA 内核按 ``dy`` 形状反推输入尺寸，
      要求 ``output_padding < stride``；更宽的情形显式拒绝，不做近似。
    - ``weight`` 是 ``(C_in, C_out/groups, kH, kW)``，正好等于
      ``conv2d_input_grad`` 期望的 ``(O, C/groups, kH, kW)``——转置卷积的
      "输出梯度通道"就是它的输入通道，不需要转置。
    """
    x, w = a(0), a(1)
    if x.type.rank != 4 or w.type.rank != 4:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的转置卷积要求 x/weight 都是 NCHW 秩 4，"
            f"得到 {x.type.rank} 与 {w.type.rank}"
        )
    sh, sw = _int_pair(stride, "stride") or (1, 1)
    ph, pw = _int_pair(padding, "padding") or (0, 0)
    dh, dw = _int_pair(dilation, "dilation") or (1, 1)
    oph, opw = output_padding
    if oph >= sh or opw >= sw:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 output_padding={(oph, opw)} 不小于 stride={(sh, sw)}；"
            "CUDA 的 conv2d_input_grad 按 dy 形状反推输入尺寸，这种情形会算错"
        )

    n_ = x.type.shape[0]
    cout, kh, kw = w.type.shape[1], w.type.shape[2], w.type.shape[3]
    hin, win = x.type.shape[2], x.type.shape[3]
    for name, value in (("H_in", hin), ("W_in", win), ("kH", kh), ("kW", kw),
                        ("C_out/groups", cout)):
        if not isinstance(value, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的转置卷积需要静态 {name}，收到 {value!r}"
            )
    hout = (hin - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1
    wout = (win - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1
    if hout <= 0 or wout <= 0:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的转置卷积输出尺寸非法: {(hout, wout)}"
        )

    attrs: Dict[str, Any] = {
        "input_shape": (n_, cout * groups, hout, wout),
        "stride": (sh, sw),
        "padding": (ph, pw),
        "dilation": (dh, dw),
        "groups": groups,
    }
    y = g.add_node("conv2d_input_grad", [x, w], attrs)
    if len(args) > 2 and args[2] is not None:
        y = g.add(y, _channel_reshape(g, a(2), 4))
    return y


def _max_pool2d(g: Graph, node: Any, args: List[Any], a, n, with_indices: bool):
    """``aten.max_pool2d`` -> IR 的 ``maxpool2d``。

    ``_with_indices`` 变体会返回 ``(values, indices)``：values 正常降级，
    indices 槽位放 ``None``，下游一旦真去用就会得到明确的报错，
    而不是一个看起来正常、实际错位的张量。

    ``ceil_mode`` 直接进属性（5.154）。此前这里把输入右边界复制几列/行，
    用 floor 模式凑出同样的输出尺寸——对 max 数值上恰好等价，但会改写图结构
    （多两个 concat），也让"用户写的是什么"在 IR 里看不出来。现在 IR 的
    ``maxpool2d`` 与 ``avgpool2d`` 都自己算 ceil 几何，前端只做搬运。
    """
    def opt(i: int, default=None):
        return args[i] if len(args) > i else default

    kernel = _int_pair(opt(1), "kernel")
    if kernel is None:
        raise UnsupportedOperatorError(f"节点 {node.name} 的 maxpool2d 缺少 kernel")
    stride = _int_pair(opt(2), "stride")
    padding = _int_pair(opt(3), "padding") or (0, 0)
    dilation = _int_pair(opt(4), "dilation") or (1, 1)
    ceil_mode = bool(opt(5, False))
    if dilation != (1, 1):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 dilation={dilation}，IR 的 maxpool2d 暂不支持膨胀"
        )

    attrs: Dict[str, Any] = {"kernel": kernel, "padding": padding}
    if stride is not None:
        attrs["stride"] = stride
    if ceil_mode:
        attrs["ceil_mode"] = True
    values = g.add_node("maxpool2d", [a(0)], attrs)
    return (values, None) if with_indices else values


def _adaptive_avg_pool2d(
    g: Graph, node: Any, args: List[Any], a, n, kwargs: dict
) -> Value:
    """``aten.adaptive_avg_pool2d`` -> IR 的 ``adaptive_avg_pool2d``。

    ``output_size`` 可能是 int 或长度 1/2 的序列，IR 统一存成 ``[OH, OW]``；
    ``output_size=(1, 1)`` 就是全局平均池化。
    """
    raw = args[1] if len(args) > 1 else kwargs.get("output_size")
    if isinstance(raw, int) and not isinstance(raw, bool):
        size = [int(raw), int(raw)]
    elif isinstance(raw, (list, tuple)) and len(raw) in (1, 2):
        size = [int(raw[0]), int(raw[-1])]
    else:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 adaptive_avg_pool2d 的 output_size 无法解析：{raw!r}"
        )
    return g.add_node("adaptive_avg_pool2d", [a(0)], {"output_size": size})


def _scalar(g: Graph, value: float, dtype: DType) -> Value:
    """标量常量节点；形状为空，按 numpy 广播规则参与任意秩的运算。"""
    return g.constant(float(value), dtype=dtype, shape=())


def _mul_alpha(g: Graph, y: Value, alpha, node: Any) -> Value:
    """``add`` / ``sub`` 的 ``alpha``：``x ± alpha*y`` 里的那一次缩放。

    ``alpha`` 是 ATen 的 Python 标量，不是图里的值，所以可以直接折成常量；
    ``alpha == 1``（默认值）时不加节点，保持导出图与手写图一致。
    """
    if isinstance(alpha, (int, float, np.integer, np.floating)):
        value = float(alpha)
        if value == 1.0:
            return y
        return g.mul(y, _scalar(g, value, y.type.dtype))
    raise UnsupportedOperatorError(
        f"节点 {node.name} 的 alpha={alpha!r} 不是 Python 标量，无法在构图期折叠"
    )


def _channel_reshape(g: Graph, value: Value, rank: int) -> Value:
    """把 ``(C,)`` 的通道参数 reshape 成 ``(1, C, 1, ...)``。

    不能直接依赖广播：``(N,C,H,W) * (C,)`` 会被 numpy 对齐到最后一维 W，
    这不是 BatchNorm 想要的通道维。必须先把通道参数放到第 1 维。
    """
    channels = value.type.shape[0]
    if not isinstance(channels, int):
        raise UnsupportedOperatorError(f"通道参数形状含符号维: {value.type.shape}")
    shape = [1] * rank
    shape[1] = channels
    return g.reshape(value, shape=tuple(shape))


def _batch_norm_inference(
    g: Graph, node: Any, args: List[Any], a, n, eps_index: int = 6
) -> Value:
    """推理态 BN -> 用已有原语展开的仿射变换。

    ``aten._native_batch_norm_legit_no_training``（eps 在第 6 个参数）与
    ``aten.batch_norm``（training=False，eps 在第 7 个参数）语义相同，只是
    schema 多一个 ``training`` 与 ``cudnn_enabled``，所以用 ``eps_index`` 区分。

    IR 的 ``batch_norm`` 是训练态（用当前 batch 的统计量），而推理图必须用
    权重里冻结的 ``running_mean`` / ``running_var``。这两者语义不同，不能
    直接复用；但推理态是仿射变换：

        scale = weight / sqrt(var + eps)
        shift = bias - mean * scale
        y     = x * scale + shift

    全部由 ``sqrt`` / ``div`` / ``mul`` / ``sub`` / ``add`` 与常量组成，
    不需要新增算子。返回单元素 tuple，保持与 aten 多输出节点一致的槽位约定。
    """
    x, weight, bias, mean, var = a(0), a(1), a(2), a(3), a(4)
    eps = (
        float(n(eps_index))
        if len(args) > eps_index and args[eps_index] is not None
        else 1e-5
    )
    if x.type.rank < 2:
        raise UnsupportedOperatorError(f"节点 {node.name} 的 BN 输入秩必须 >= 2")
    dtype = x.type.dtype
    channels = x.type.shape[1]
    if not isinstance(channels, int):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 BN 通道维含符号 {channels!r}，无法静态 reshape"
        )
    for name, value in (("weight", weight), ("bias", bias), ("mean", mean), ("var", var)):
        if value.type.rank != 1 or value.type.shape[0] != channels:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 BN {name} 形状应为 ({channels},)，得到 {value.type.shape}"
            )
    inv = g.div(_scalar(g, 1.0, dtype), g.sqrt(g.add(var, _scalar(g, eps, dtype))))
    scale = _channel_reshape(g, g.mul(weight, inv), x.type.rank)
    shift = _channel_reshape(g, g.sub(bias, g.mul(mean, g.mul(weight, inv))), x.type.rank)
    return (g.add(g.mul(x, scale), shift),)


def _batch_norm_training(g: Graph, node: Any, args: List[Any], a, n) -> Value:
    """训练态 BN -> IR 的 ``batch_norm``（用当前 batch 的统计量，axis=1）。

    ``momentum`` 与 ``running_mean`` / ``running_var`` 不进图：IR 没有"图外
    状态"，BN 的 running stats 由训练循环用 ``batch_norm_stats`` 自己维护
    （5.26 的边界，5.208 把导入口打开）。这不是静默降级——训练态 BN 的输出
    只依赖 batch 统计量、``weight``、``bias``、``eps``，这四样都在图里；
    导出图里本来就没有 stats 更新那一步。

    导入后的图交给 ``Trainer`` 时，``bn_momentum`` 会扫描这些 ``batch_norm``
    节点、每步执行一张统计子图并按 EMA 维护 running mean/var
    （``train/bn.py``），训练完可以用 ``Trainer.bn_running_stats()`` 取出来
    喂给推理图（``models/cnn.py:bn_infer``）。也就是说"训练输出对齐"与
    "训练后 eval 状态对齐"现在是同一套闭环。

    ``torch.export`` 会在图里留下 ``add_(num_batches_tracked, 1)`` 这类对
    buffer 的原地写，由 :func:`import_exported` 统一跳过（0 使用者且目标
    是 buffer），不经过这里。
    """
    x, weight, bias = a(0), a(1), a(2)
    eps = float(n(7)) if len(args) > 7 and args[7] is not None else 1e-5
    if x.type.rank < 2:
        raise UnsupportedOperatorError(f"节点 {node.name} 的 BN 输入秩必须 >= 2")
    channels = x.type.shape[1]
    if not isinstance(channels, int):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 BN 通道维含符号 {channels!r}，"
            "IR 的 batch_norm 只接受静态通道维"
        )
    for label, value in (("weight", weight), ("bias", bias)):
        if value.type.rank != 1 or value.type.shape[0] != channels:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 BN {label} 形状应为 ({channels},)，"
                f"得到 {value.type.shape}"
            )
    return g.add_node("batch_norm", [x, weight, bias], {"axis": 1, "eps": eps})


def _clamp(g: Graph, x: Value, lo: Optional[float], hi: Optional[float]) -> Value:
    """``clamp(x, lo, hi) = lo + relu(x-lo) - relu(x-hi)``。

    只有 ``relu`` 没有 ``min`` / ``max``，但这个恒等式是精确的（没有近似），
    且三段区间逐一可验证。``None`` 表示该侧不设限。
    """
    if lo is None and hi is None:
        return x
    dtype = x.type.dtype
    if lo is not None and hi is not None:
        low = _scalar(g, lo, dtype)
        return g.sub(g.add(low, g.relu(g.sub(x, low))), g.relu(g.sub(x, _scalar(g, hi, dtype))))
    if lo is not None:
        low = _scalar(g, lo, dtype)
        return g.add(low, g.relu(g.sub(x, low)))
    high = _scalar(g, hi, dtype)
    return g.sub(high, g.relu(g.sub(high, x)))


def _clamp_by_values(
    g: Graph, x: Value, lo: Any, hi: Any, node: Any
) -> Value:
    """边界是图内张量的 clamp：``min(max(x, lo), hi)``。

    IR 的 ``clamp`` 边界写在属性里，只收常量；图内边界展开成等价的
    「广播比较 + ``where``」。比较与 ``where`` 都是三方广播，所以边界可以是
    标量张量，也可以与 ``x`` 同形。NaN 语义与 torch 一致：比较为 False，
    ``where`` 保留原值（NaN 原样透传）。
    """
    for name, bound, op in (("min", lo, "lt"), ("max", hi, "gt")):
        if bound is None:
            continue
        if not isinstance(bound, Value):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 clamp {name} 边界是 {bound!r}，"
                "既不是常量也不是张量"
            )
        if bound.type.dtype != x.type.dtype:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 clamp {name} 边界 dtype 是 "
                f"{bound.type.dtype.value}，与输入的 {x.type.dtype.value} 不同；"
                "请先显式 cast 到同一 dtype"
            )
        x = g.where(g.add_node(op, [x, bound], {}), bound, x)
    return x


def _const_like(g: Graph, x: Value, value: Any, node: Any, what: str) -> Value:
    """把一个 Python 标量折成与 ``x`` 同 dtype 的常量节点。

    IR 的逐元素算子只按 numpy 广播规则组合张量，没有"标量操作数"这种
    第二种输入形态；标量必须先变成形状 ``()`` 的常量。整型张量遇到非整数
    标量时拒绝——``int(3.5)`` 的静默截断会把语义改掉。
    """
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 {what}={value!r} 不是 Python 标量，无法在构图期折叠"
        )
    dtype = x.type.dtype
    if not dtype.is_float and float(value) != int(value):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 {what}={value!r} 不是整数，但输入 dtype 是 {dtype.value}；"
            "整数张量上的小数标量没有无损表示"
        )
    return _scalar(g, float(value) if dtype.is_float else int(value), dtype)


def _pow_scalar(g: Graph, x: Value, exponent: Any, node: Any) -> Value:
    """``x ** exponent``（指数是 Python 标量）用已有原语精确展开。

    IR 没有通用 ``pow``：浮点指数只能通过 ``exp(y*log(x))`` 实现，而那条路
    在 ``x <= 0`` 时不是原式（定义域不同），不能当成"等价降级"。因此只接
    可精确展开的指数：0 / 0.5 / 整数 / -1，其余显式拒绝。
    """
    if isinstance(exponent, bool) or not isinstance(
        exponent, (int, float, np.integer, np.floating)
    ):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 pow 指数不是 Python 标量（{exponent!r}）；"
            "运行期指数在 IR 里没有对应算子"
        )
    value = float(exponent)
    dtype = x.type.dtype
    one = _const_like(g, x, 1.0, node, "pow 的常量")

    def _int_pow(n: int) -> Value:
        # 平方求幂：层数与乘法次数都只取决于静态指数
        result: Optional[Value] = None
        base = x
        while n:
            if n & 1:
                result = base if result is None else g.mul(result, base)
            n >>= 1
            if n:
                base = g.mul(base, base)
        assert result is not None
        return result

    if value == 0.0:
        if not all(isinstance(d, int) for d in x.type.shape):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 pow(0) 需要把标量 1 广播成静态形状"
            )
        return g.broadcast_to(one, shape=x.type.shape)
    if value == 0.5:
        return g.sqrt(x)
    if value == 1.0:
        return x
    if value == 2.0:
        return g.mul(x, x)
    if value == -1.0:
        return g.div(one, x)
    if value == int(value) and abs(int(value)) <= 16:
        n = int(value)
        if not dtype.is_float and n < 0:
            # 负整数指数在整数张量上是真分数，IR 没有这种语义
            raise UnsupportedOperatorError(
                f"节点 {node.name} 在 {dtype.value} 张量上使用了负指数 {n}"
            )
        return _int_pow(n) if n > 0 else g.div(one, _int_pow(-n))
    raise UnsupportedOperatorError(
        f"节点 {node.name} 的 pow 指数是 {exponent!r}，无法用已有算子精确展开；"
        "IR 没有通用 pow（exp/log 在非正输入上不等价）。请把该运算改写为 "
        "sqrt / 整数次幂，或在建模侧用 exp(y*log(x)) 并自行处理定义域"
    )


def _softplus(g: Graph, x: Value, beta: float, threshold: float, node: Any) -> Value:
    """``softplus(x) = (1/beta) * log(1 + exp(beta*x))`` 的稳定恒等式展开。

    用 ``max(z,0) + log(1 + exp(-|z|))``：指数项恒 ``<= 1``，不会溢出，
    且对任意 ``z`` 都是精确等式（不是近似）。torch 的 ``threshold`` 只是
    溢出保护：超过阈值时直接返回 ``x``，与精确值相差 ``exp(-threshold)``。
    非默认阈值会改变 torch 的输出，因此显式拒绝而不是忽略。
    """
    if beta <= 0:
        raise UnsupportedOperatorError(f"节点 {node.name} 的 softplus beta 必须为正，得到 {beta}")
    if threshold != 20.0:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 softplus threshold={threshold} 不是默认值 20；"
            "该参数决定 torch 在哪一段直接返回 x，换值会改变输出"
        )
    dtype = x.type.dtype
    if not dtype.is_float:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 softplus 需要浮点 dtype，得到 {dtype.value}"
        )
    z = x if beta == 1.0 else g.mul(x, _const_like(g, x, beta, node, "beta"))
    absz = g.add(g.relu(z), g.relu(g.neg(z)))
    body = g.log(g.add(_scalar(g, 1.0, dtype), g.exp(g.neg(absz))))
    out = g.add(g.relu(z), body)
    return out if beta == 1.0 else g.div(out, _const_like(g, x, beta, node, "beta"))


def _mean_dim(g: Graph, x: Value, dims, keepdim: bool) -> Value:
    """``mean`` 沿若干维 -> ``reduce_sum`` 再除以元素数（标量，可广播）。"""
    if not isinstance(dims, (list, tuple)):
        dims = [dims]
    rank = x.type.rank
    axes = tuple(_norm_dim(int(d), rank) for d in dims)
    count = 1
    for axis in axes:
        size = x.type.shape[axis]
        if not isinstance(size, int):
            raise UnsupportedOperatorError(
                f"mean 的归约维含符号 {size!r}，除数无法静态确定"
            )
        count *= size
    reduced = g.reduce_sum(x, axis=axes, keepdims=keepdim)
    return g.div(reduced, _scalar(g, float(count), x.type.dtype))


def _minkowski_lastdim(
    g: Graph, x: Value, p: float, node: Any, what: str, keepdim: bool = False
) -> Value:
    """沿最后一维求 p 范数（``x`` 必须已取绝对值）。

    只展开 p=1 / p=2 / p=inf 三种：IR 没有通用的标量幂算子，其它 p 需要新
    内核，显式拒绝而不是用近似公式代替。
    """
    if x.type.rank < 1:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 {what} 输入没有最后一维"
        )
    axis = (x.type.rank - 1,)
    if p == 1.0:
        return g.reduce_sum(x, axis=axis, keepdims=keepdim)
    if p == 2.0:
        return g.sqrt(g.reduce_sum(g.mul(x, x), axis=axis, keepdims=keepdim))
    if p == float("inf"):
        return g.reduce_max(x, axis=axis, keepdims=keepdim)
    raise UnsupportedOperatorError(
        f"节点 {node.name} 的 {what} p={p}；只支持 1、2 与 inf"
    )


def _diagonal_view(
    g: Graph, x: Value, offset: int, dim1: int, dim2: int, node_name: str
) -> Value:
    """``torch.diagonal``：把两个维摊平后用一条常量下标 gather 出对角线。

    IR 没有"逐行取对角"的算子，但摊平后它就是一条静态下标序列：第 ``i`` 个
    元素位于 ``(i + row0, i + col0)``，线性下标 ``(i+row0)*cols + (i+col0)``。
    下标用 ``i32`` 常量承载、按 batch 维广播后一次 gather 取出。两个维的长度
    都必须是静态量——下标序列在构图期就要算出来。
    """
    rank = x.type.rank
    if rank < 2:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 diagonal 需要秩 >= 2，得到 {rank}"
        )
    d1, d2 = _norm_dim(dim1, rank), _norm_dim(dim2, rank)
    if d1 == d2:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 diagonal 两个维相同（{d1}）"
        )
    rows, cols = x.type.shape[d1], x.type.shape[d2]
    if not isinstance(rows, int) or not isinstance(cols, int):
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 diagonal 落在符号维上（{rows!r}, {cols!r}）；"
            "对角线长度在构图期必须是常量"
        )
    length = min(rows + min(offset, 0), cols - max(offset, 0))
    if length <= 0:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 diagonal offset={offset} 在 {rows}x{cols} 上"
            "得到空对角线；IR 的常量下标不支持零长度"
        )
    rest = [i for i in range(rank) if i not in (d1, d2)]
    perm = tuple(rest + [d1, d2])
    shifted = x if perm == tuple(range(rank)) else g.transpose(x, perm=perm)
    batch = tuple(x.type.shape[i] for i in rest)
    flat = g.reshape(shifted, shape=batch + (rows * cols,))
    row0, col0 = max(-offset, 0), max(offset, 0)
    data = [(i + row0) * cols + (i + col0) for i in range(length)]
    idx = g.constant(data=data, dtype=i32, shape=(1,) * len(batch) + (length,))
    if batch:
        idx = g.broadcast_to(idx, shape=batch + (length,))
    return g.gather(flat, idx, dim=len(batch))


def _diag_embed(g: Graph, x: Value, offset: int, node_name: str) -> Value:
    """``torch.diag_embed``：常量对角掩码 + ``where`` 铺成方阵。

    比"乘一个单位阵"稳：``where`` 不读未选中位置的值，输入含 NaN 时非对角
    仍然是 0（乘法会把 ``0 * NaN`` 变成 NaN）。偏移用"值整体平移、掩码跟着
    平移"实现，两种符号分别沿行 / 列广播，不引入额外的索引算子。
    """
    rank = x.type.rank
    if rank < 1:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 diag_embed 需要至少 1 维输入"
        )
    inner = x.type.shape[-1]
    if not isinstance(inner, int):
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 diag_embed 最后维是符号 {inner!r}；"
            "对角掩码要静态构造"
        )
    side = inner + abs(offset)
    if side <= 0:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 diag_embed 在长度 {inner}、offset={offset} 上是空矩阵"
        )
    mask_data = [
        [
            (col - row == offset and min(row, col) < inner)
            for col in range(side)
        ]
        for row in range(side)
    ]
    batch = tuple(x.type.shape[:-1])
    mask = g.constant(data=mask_data, dtype=boolean, shape=(side, side))
    mask = g.broadcast_to(mask, shape=batch + (side, side))
    if offset >= 0:
        # 值在第 row 行，列方向复制；底部补 offset 行零。
        value = g.reshape(x, shape=batch + (inner, 1))
        value = g.broadcast_to(value, shape=batch + (inner, side))
        if offset:
            value = g.pad(value, dim=rank - 1, after=offset)
    else:
        # 值在第 col 列，行方向复制；右侧补 |offset| 列零。
        value = g.reshape(x, shape=batch + (1, inner))
        value = g.broadcast_to(value, shape=batch + (side, inner))
        value = g.pad(value, dim=rank, after=-offset)
    return g.where(mask, value, _scalar(g, 0.0, x.type.dtype))


def _unfold_dim(
    g: Graph, x: Value, dim: int, size: int, step: int, node_name: str
) -> Value:
    """``Tensor.unfold``：把目标维转置到最后，逐窗口 slice 后拼回。

    每个窗口是连续切片，拼起来是一条 ``windows * size`` 的连续轴，再
    reshape 成 ``(windows, size)``、转置回原维位置即可。这样只需要已有的
    ``slice`` / ``concat`` / ``reshape`` / ``transpose``，不引入新算子。
    """
    rank = x.type.rank
    if rank < 1:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 unfold 输入没有可展开的维"
        )
    d = _norm_dim(dim, rank)
    length = x.type.shape[d]
    if not isinstance(length, int):
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 unfold 落在符号维 {length!r} 上；窗口数需要静态量"
        )
    if size <= 0 or step <= 0:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 unfold size={size} / step={step} 必须为正"
        )
    if size > length:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 unfold size={size} 超过第 {d} 维长度 {length}"
        )
    windows = (length - size) // step + 1
    order = [i for i in range(rank) if i != d] + [d]
    shifted = x if order == list(range(rank)) else g.transpose(x, perm=tuple(order))
    last = rank - 1
    parts = [
        g.slice(shifted, dim=last, start=i * step, stop=i * step + size)
        for i in range(windows)
    ]
    joined = parts[0] if len(parts) == 1 else g.concat(*parts, axis=last)
    base = tuple(x.type.shape[i] for i in range(rank) if i != d)
    stacked = g.reshape(joined, shape=base + (windows, size))
    # torch 的输出把 dim 维替换成窗口数，并把 size 维追加到最后：
    #   (*shape[:d], windows, *shape[d+1:], size)
    # stacked 的轴序是 base + (windows, size)，其中 base 的前 d 个轴就是
    # shape[:d]，后 rank-1-d 个轴是 shape[d+1:]，最后两轴是 windows / size。
    perm_out = (
        list(range(d))
        + [rank - 1]
        + [i for i in range(d, rank - 1)]
        + [rank]
    )
    if perm_out == list(range(rank + 1)):
        return stacked
    return g.transpose(stacked, perm=tuple(perm_out))


def _loss_reduction(g: Graph, value: Value, reduction, node, what: str) -> Value:
    """损失函数的 reduction：0=none、1=mean、2=sum（ATen 的枚举）。

    前向语义在 IR 里就是已有算子的组合：``reduction='mean'`` 是
    ``reduce_mean``，不是"损失专用内核"。这样 mse / BCE 与任何自写损失走
    同一条归约路径，数值与 ``torch.mean`` 一致。
    """
    reduction = 1 if reduction is None else int(reduction)
    if reduction == 0:
        return value
    axes = tuple(range(value.type.rank))
    if not axes:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 {what} 对标量做 reduction"
        )
    if reduction == 1:
        return g.reduce_mean(value, axis=axes, keepdims=False)
    if reduction == 2:
        return g.reduce_sum(value, axis=axes, keepdims=False)
    raise UnsupportedOperatorError(
        f"节点 {node.name} 的 {what} reduction={reduction} 不是 none/mean/sum"
    )


def _var_std(g: Graph, x: Value, axes, correction: float, keepdim: bool) -> Value:
    """``var`` 的 two-pass 形式：``sum((x-mean)²)/(n-correction)``。

    归约轴的长度必须静态：分母 ``n - correction`` 是构图期的常量，符号维
    算不出来。``keepdim=True`` 的中间结果用于广播，最后按需 reshape 去掉
    归约维（而不是"先归约再补维"，那需要插入一次额外的 reshape）。
    """
    count = 1
    for axis in axes:
        size = x.type.shape[axis]
        if not isinstance(size, int):
            raise UnsupportedOperatorError(
                f"var/std 的归约维含符号 {size!r}，分母 n-correction 无法静态确定"
            )
        count *= size
    denom = count - correction
    if denom <= 0:
        raise UnsupportedOperatorError(
            f"var/std 的 n - correction = {count} - {correction} 不为正"
        )
    mean_keep = g.reduce_mean(x, axis=axes, keepdims=True)
    diff = g.sub(x, mean_keep)
    sq = g.mul(diff, diff)
    total = g.reduce_sum(sq, axis=axes, keepdims=True)
    var_keep = g.div(total, _scalar(g, float(denom), x.type.dtype))
    if keepdim:
        return var_keep
    shape = tuple(d for i, d in enumerate(x.type.shape) if i not in axes)
    return g.reshape(var_keep, shape=shape)


def _machine_eps(dtype: DType, node_name: str) -> float:
    """``rms_norm`` 的 eps=None 在 torch 里取该 dtype 的机器 epsilon。"""
    if dtype is DType.BF16:
        return 2.0 ** -8
    table = {DType.F16: np.float16, DType.F32: np.float32, DType.F64: np.float64}
    np_dtype = table.get(dtype)
    if np_dtype is None:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 rms_norm 在 {dtype.value} 上没有机器 epsilon"
        )
    return float(np.finfo(np_dtype).eps)


#: 有限最大值。``isinf`` 用 ``abs(x) > max_finite`` 判定：常量里写 ``+inf``
#: 会让 IR 的 JSON 序列化出现非标准字面量，跨语言读入不可靠。
_MAX_FINITE = {
    DType.F16: 65504.0,
    DType.BF16: 3.3895313892515355e38,
    DType.F32: 3.4028234663852886e38,
    DType.F64: 1.7976931348623157e308,
}


def _vector_norm(
    g: Graph, x: Value, p: Any, axes: tuple, keepdim: bool, node: Any
) -> Value:
    """``linalg_vector_norm`` 的降级：只展开 1 / 2 / inf 三种常用范数。

    其他 p 需要 ``|x|^p`` 的泛化幂，而 IR 的 ``pow`` 只在前端按整数指数展开；
    与其在这里用 ``exp(p·log|x|)`` 近似（-0 与 0 附近会偏），不如显式拒绝。
    """
    if p is None:
        p = 2
    if isinstance(p, str):
        if p != "fro":
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 vector_norm ord={p!r} 暂不支持"
            )
        p = 2
    if not isinstance(p, (int, float)):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 vector_norm ord={p!r} 不是数值"
        )
    if p == 2:
        squared = g.mul(x, x)
        return g.sqrt(g.reduce_sum(squared, axis=axes, keepdims=keepdim))
    if p == 1:
        return g.reduce_sum(g.abs(x), axis=axes, keepdims=keepdim)
    if p == float("inf"):
        return g.reduce_max(g.abs(x), axis=axes, keepdims=keepdim)
    raise UnsupportedOperatorError(
        f"节点 {node.name} 的 vector_norm ord={p} 暂不支持；"
        "当前只展开 1 / 2 / inf（含 'fro'）"
    )


def _searchsorted(
    g: Graph, sorted_seq: Value, values: Value, right: bool, node: Any
) -> Value:
    """``searchsorted`` / ``bucketize`` 的组合式：对 ``seq < v`` / ``seq <= v`` 计数。

    只承接秩 1 的边界。torch 的 N-D 边界是"沿最后一维逐行查表"，导出里更常见的
    是 1D；遇到其它形态显式拒绝，而不是猜一个轴去近似。
    """
    if sorted_seq.type.rank != 1:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 searchsorted/bucketize 只承接秩 1 的 boundaries，"
            f"得到 {sorted_seq.type.shape}"
        )
    n = sorted_seq.type.shape[0]
    if not isinstance(n, int):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 searchsorted/bucketize 需要静态长度的 boundaries，"
            f"得到 {sorted_seq.type.shape}"
        )
    if n > 2 ** 24:
        # 计数先落 f32 再转 i32：f32 只能精确表示 2^24 以内的整数，再大的边界
        # 表会静默丢精度，宁可拒绝。
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 boundaries 长度 {n} 超过 f32 精确计数上限 2^24"
        )
    v_shape = tuple(values.type.shape)
    # values (..., 1) 与 seq (1, ..., n) 广播成 (..., n)，沿最后一维数满足
    # 条件的边界个数就是插入位置。
    v = g.reshape(values, shape=v_shape + (1,))
    seq = g.reshape(sorted_seq, shape=(1,) * len(v_shape) + (n,))
    # left（right=False）是"第一个 >= v"的位置，等价于数 seq < v 的个数；
    # right 是"第一个 > v"，等价于数 seq <= v 的个数。
    cond = g.le(seq, v) if right else g.lt(seq, v)
    counts = g.cast(cond, dtype=f32)
    total = g.reduce_sum(counts, axis=len(v_shape), keepdims=False)
    return g.cast(total, dtype=i32)


def _take_static_index(
    g: Graph, x: Value, axis: int, index: int, keepdim: bool, node_name: str
) -> Value:
    """沿 ``axis`` 取单个静态下标；``keepdim=False`` 时把该维压掉。

    IR 的 ``slice`` 保留维数，压维要再接一个 ``reshape``；两者都要求该维静态。
    """
    size = x.type.shape[axis]
    if not isinstance(size, int):
        raise UnsupportedOperatorError(
            f"节点 {node_name} 需要在第 {axis} 维取静态下标，但该维是符号维 {size!r}"
        )
    if not 0 <= index < size:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的下标 {index} 越界（第 {axis} 维长度 {size}）"
        )
    picked = g.slice(x, dim=axis, start=index, stop=index + 1)
    if keepdim:
        return picked
    shape = list(x.type.shape)
    shape.pop(axis)
    return g.reshape(picked, shape=tuple(shape))


def _median_along(
    g: Graph, x: Value, axis: int, keepdim: bool, node_name: str
) -> tuple:
    """沿单轴取**较小**中位数，返回 ``(values, indices)``，含 NaN 时按 torch 传播。

    torch 的 median 在偶数长度取较小的那个（升序下标 ``(n-1)//2``）。任何 NaN
    都让值变成 NaN，且 indices 指向**第一个** NaN。IR 的 sort 把 NaN 排在末尾，
    直接取中间下标在含 NaN 时会选中普通值，所以用掩码覆盖。
    """
    size = x.type.shape[axis]
    if not isinstance(size, int):
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 median 需要静态的第 {axis} 维，得到 {size!r}"
        )
    if size <= 0:
        raise UnsupportedOperatorError(
            f"节点 {node_name} 的 median 不接受长度为 0 的第 {axis} 维"
        )
    mid = (size - 1) // 2
    values = _take_static_index(
        g, g.sort(x, axis=axis, descending=False), axis, mid, keepdim, node_name
    )
    indices = _take_static_index(
        g, g.argsort(x, axis=axis, descending=False), axis, mid, keepdim, node_name
    )
    if x.type.dtype.is_float:
        nan_mask = g.ne(x, x)
        # bool 不能直接归约：先 cast 到 f32 再取 max（> 0 即存在 NaN）。
        has_nan = g.gt(
            g.reduce_max(g.cast(nan_mask, dtype=f32), axis=axis, keepdims=keepdim),
            _scalar(g, 0.0, f32),
        )
        values = g.where(has_nan, _scalar(g, float("nan"), x.type.dtype), values)
        first_nan = g.argmax(
            g.cast(nan_mask, dtype=f32), axis=axis, keepdims=keepdim
        )
        indices = g.where(has_nan, first_nan, indices)
    return values, indices


def _logaddexp(g: Graph, a0: Value, a1: Value) -> Value:
    """``max + log1p(exp(-|a-b|))``。

    两个输入相等（含同为 ±inf）时 |a-b| 是 NaN，先按相等折成 0：
    ``logaddexp(inf, inf)`` 应得 inf 而不是 NaN。
    """
    dtype = a0.type.dtype
    diff = g.abs(g.sub(a0, a1))
    zero = _scalar(g, 0.0, dtype)
    safe_diff = g.where(g.eq(a0, a1), zero, diff)
    bigger = g.where(g.gt(a0, a1), a0, a1)
    return g.add(bigger, g.log1p(g.exp(g.neg(safe_diff))))


def _trunc(g: Graph, x: Value) -> Value:
    """朝零截断：非负取 floor、负取 ceil（IR 没有独立的 trunc 算子）。"""
    zero = _scalar(g, 0.0, x.type.dtype)
    return g.where(g.ge(x, zero), g.floor(x), g.ceil(x))


def _logaddexp2(g: Graph, a0: Value, a1: Value) -> Value:
    """``max + log2(1 + 2^(-|a-b|))``；相等时（含同为 ±inf）差值折成 0。

    ``log2(z) = log(z) / ln2``，``2^(-d) = exp(-d·ln2)``，都只用已有原语。
    """
    dtype = a0.type.dtype
    diff = g.abs(g.sub(a0, a1))
    zero = _scalar(g, 0.0, dtype)
    safe_diff = g.where(g.eq(a0, a1), zero, diff)
    bigger = g.where(g.gt(a0, a1), a0, a1)
    ln2 = _scalar(g, math.log(2.0), dtype)
    tail = g.div(g.log1p(g.exp(g.mul(g.neg(safe_diff), ln2))), ln2)
    return g.add(bigger, tail)


def _hypot(g: Graph, a0: Value, a1: Value) -> Value:
    """稳定形式 ``m·sqrt(1 + (n/m)²)``，m 为较大绝对值。

    直接 ``sqrt(a²+b²)`` 在 1e20 这类可表示输入上会先让平方溢出成 inf；
    这里先提出 m，比值不超过 1。m = n 时比值取 1（覆盖 0/0 与 inf/inf）。
    """
    one = _scalar(g, 1.0, a0.type.dtype)
    abs0, abs1 = g.abs(a0), g.abs(a1)
    first_bigger = g.gt(abs0, abs1)
    m = g.where(first_bigger, abs0, abs1)
    n = g.where(first_bigger, abs1, abs0)
    ratio = g.where(g.eq(n, m), one, g.div(n, m))
    return g.mul(m, g.sqrt(g.add(one, g.mul(ratio, ratio))))


def _atleast(g: Graph, x: Value, needed: int) -> Value:
    """``atleast_{1,2,3}d`` 的单张量实现：只在不够秩的方向补 1。

    补维规则与 torch 一致：2d 在左侧补、3d 对一维输入在右侧再补一维。
    """
    rank = x.type.rank
    shape = tuple(x.type.shape)
    if needed == 1:
        return x if rank >= 1 else g.reshape(x, shape=(1,))
    if needed == 2:
        if rank == 0:
            return g.reshape(x, shape=(1, 1))
        if rank == 1:
            return g.reshape(x, shape=(1,) + shape)
        return x
    if rank == 0:
        return g.reshape(x, shape=(1, 1, 1))
    if rank == 1:
        return g.reshape(x, shape=(1,) + shape + (1,))
    if rank == 2:
        return g.reshape(x, shape=shape + (1,))
    return x


def _roll_along(g: Graph, x: Value, shift: int, dim: int) -> Value:
    """沿单个静态维滚动：把尾部 ``shift`` 个元素接到前面。

    ``shift`` 先按维长取模（torch 允许任意整数、负数为反向滚动），
    为 0 时直接返回原张量，避免产生恒等的 concat 节点。
    """
    size = x.type.shape[dim]
    if not isinstance(size, int):
        raise UnsupportedOperatorError(
            f"roll 落在符号维 {x.type.shape[dim]!r} 上，需要静态长度"
        )
    if size == 0:
        return x
    shift %= size
    if shift == 0:
        return x
    return g.concat(
        g.slice(x, dim=dim, start=size - shift, stop=size),
        g.slice(x, dim=dim, start=0, stop=size - shift),
        axis=dim,
    )


def _static_broadcast_shape(shapes, node_name: str) -> tuple:
    """把多个静态形状按 numpy 规则合并成一个广播形状。

    torch.export 在 ``mse_loss`` 等降级路径上会插入 ``aten.broadcast_tensors``：
    它一次返回多个张量，而 IR 的节点是单输出。这里只算公共形状，调用方再逐个
    展开成 ``broadcast_to``。符号维无法在构图期确定公共形状，显式拒绝。
    """
    for shape in shapes:
        if not all(isinstance(d, int) for d in shape):
            raise UnsupportedOperatorError(
                f"节点 {node_name} 的 broadcast_tensors 含符号维；"
                f"请先固定形状（得到 {shapes}）"
            )
    rank = max((len(shape) for shape in shapes), default=0)
    out: List[int] = []
    for offset in range(1, rank + 1):
        dims = [shape[-offset] if len(shape) >= offset else 1 for shape in shapes]
        non_one = [d for d in dims if d != 1]
        if not non_one:
            out.append(1)
        elif any(d != non_one[0] for d in non_one):
            raise UnsupportedOperatorError(
                f"节点 {node_name} 的输入形状 {list(shapes)} 无法广播"
            )
        else:
            out.append(non_one[0])
    return tuple(reversed(out))


def _aten_arg(args: List[Any], kwargs: Dict[str, Any], index: int, key: str, default):
    """按 ATen schema 取一个参数：先看关键字，再看位置，最后才用默认值。

    kw-only 参数（``add`` 的 ``alpha``、SDPA 的 ``scale`` / ``enable_gqa``）在
    FX 节点里只会出现在 ``kwargs``，按位置下标去读永远读不到——会把用户显式
    传的值静默换成默认值。这里两端都看，避免依赖"export 一定按哪个顺序填"。
    """
    if key in kwargs and kwargs[key] is not None:
        return kwargs[key]
    if len(args) > index and args[index] is not None:
        return args[index]
    return default


def _reject_unknown_kwargs(node: Any, kwargs: Dict[str, Any], known) -> None:
    """出现了降级规则不认识的参数就报错，而不是当它不存在。

    静默忽略一个关键字，等于在"接受 import"的同时改变语义；这里的策略与
    未支持的算子一致：能解释的显式降级，不能解释的明确失败。
    """
    extra = sorted(set(kwargs) - set(known))
    if extra:
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 {node.target} 带有未处理的参数 {extra}；"
            "请在降级规则里消费它，或明确拒绝"
        )


def _translate(g: Graph, node: Any, env: Dict[str, Any]) -> Any:
    target_op = node.target
    target = str(target_op)
    args = list(node.args)
    kwargs = dict(node.kwargs)

    def a(i: int) -> Value:
        value = env[args[i].name]
        if value is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的第 {i} 个输入来自未支持的多输出槽位（None）"
            )
        if not isinstance(value, Value):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的第 {i} 个参数是拆分结果，需要先 getitem"
            )
        return value

    def n(i: int):
        return args[i]

    def t(i: int, key: str):
        """张量参数：位置或关键字都接受，缺省返回 None。

        位置参数里的张量由 ``a`` 查；写成关键字的（合成 FX 图会这么写）要从
        ``kwargs`` 拿到节点名再查 ``env``——只按位置查会把它当成"没传"。
        """
        if key in kwargs and kwargs[key] is not None:
            raw = kwargs[key]
            value = env.get(getattr(raw, "name", ""))
            if not isinstance(value, Value):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 {key} 不是图内的值"
                )
            return value
        if len(args) > i and args[i] is not None:
            return a(i)
        return None

    if getattr(target_op, "__name__", "") == "getitem":
        container = env[args[0].name]
        if not isinstance(container, tuple):
            raise UnsupportedOperatorError(
                f"getitem 只支持拆分结果，节点 {node.name} 收到 {type(container).__name__}"
            )
        index = int(args[1])
        try:
            return container[index]
        except IndexError:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 取了多输出 {args[0].name} 的第 {index} 个槽位；"
                "本适配器只保留第 0 个输出（其余是 running stats 更新，不属于张量语义）"
            ) from None

    if target == "aten.broadcast_tensors.default":
        # 多输出：每个输入各自展开成广播后的形状。已经是目标形状的直接复用，
        # 避免为"无需广播"的输入白插一个恒等节点。参数是 Tensor[]，args[0]
        # 就是一串 FX 节点（不是逐个位置参数）。
        items = args[0]
        if not isinstance(items, (list, tuple)) or not items:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 broadcast_tensors 输入不是非空序列"
            )
        values: List[Value] = []
        for item in items:
            value = env.get(getattr(item, "name", None))
            if not isinstance(value, Value):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 broadcast_tensors 含非张量输入 {item!r}"
                )
            values.append(value)
        out_shape = _static_broadcast_shape(
            [v.type.shape for v in values], node.name
        )
        parts: List[Value] = []
        for value in values:
            if tuple(value.type.shape) == out_shape:
                parts.append(value)
            else:
                parts.append(g.broadcast_to(value, shape=out_shape))
        return tuple(parts)

    if target == "aten.split.Tensor":
        # chunk / split 都会落到这里：沿 dim 按 split_size 切块
        x = a(0)
        split_size = int(n(1))
        dim = _norm_dim(int(n(2)) if len(args) > 2 else 0, x.type.rank)
        total = x.type.shape[dim]
        if not isinstance(total, int):
            raise UnsupportedOperatorError(f"split 需要静态维度，收到 {total!r}")
        parts = []
        start = 0
        while start < total:
            stop = min(start + split_size, total)
            parts.append(g.slice(x, dim=dim, start=start, stop=stop))
            start = stop
        return tuple(parts)

    if target == "aten.chunk.default":
        # 新版 torch.export 会保留 chunk（旧版直接降解为 split.Tensor）。
        # torch 的切法：split_size = ceil(size / chunks)，因此实际块数可能少于 chunks。
        x = a(0)
        chunks = int(n(1))
        dim = _norm_dim(int(n(2)) if len(args) > 2 else 0, x.type.rank)
        total = x.type.shape[dim]
        if not isinstance(total, int):
            raise UnsupportedOperatorError(f"chunk 需要静态维度，收到 {total!r}")
        if chunks <= 0:
            raise UnsupportedOperatorError(f"chunk 的 chunks 必须为正，收到 {chunks}")
        if total == 0:
            raise UnsupportedOperatorError("chunk 不支持长度为 0 的维")
        step = -(-total // chunks)  # ceil
        parts: list = []
        start = 0
        while start < total:
            stop = min(start + step, total)
            parts.append(g.slice(x, dim=dim, start=start, stop=stop))
            start = stop
        # FX 节点固定输出 chunks 个位置，未产生的槽位保持 None（与真实语义一致）
        parts.extend([None] * (chunks - len(parts)))
        return tuple(parts)

    if target in (
        "aten.clone.default",
        "aten.alias.default",
        "aten.detach.default",
        # ``detach_`` / ``lift_fresh*`` 是 torch.export 给提升常量套的包装：
        # 输出与输入同值。IR 是 SSA、值不可变，这些包装在语义上就是恒等。
        "aten.detach_.default",
        "aten.lift_fresh.default",
        "aten.lift_fresh_copy.default",
    ):
        # IR 是 SSA、值不可变，clone/alias/detach 在语义上就是恒等
        return a(0)

    if target == "aten.index.Tensor":
        # ``table[ids]``（单个整数索引张量）正是 IR 的 embedding 语义。
        # 多索引 / 带 None 的通用高级索引没有对应的 IR 算子：只取第一个索引
        # 会把语义悄悄改掉，必须显式拒绝。
        raw = args[1] if len(args) > 1 else None
        if not isinstance(raw, (list, tuple)) or len(raw) != 1 or raw[0] is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 只支持单个整数索引张量（table[ids]）；"
                f"收到索引 {raw!r}，其余高级索引形态没有 IR 语义"
            )
        table = a(0)
        ids = env.get(getattr(raw[0], "name", ""))
        if not isinstance(ids, Value):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的索引不是图内的值"
            )
        return g.add_node("embedding", [table, ids])

    if target == "aten.embedding.default":
        # (weight, indices, padding_idx=None, scale_grad_by_freq=False, sparse=False)
        padding_idx = _aten_arg(args, kwargs, 2, "padding_idx", None)
        if isinstance(padding_idx, Value):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 padding_idx 是图内值；只支持静态缺省（None / -1）"
            )
        if padding_idx is not None and int(padding_idx) >= 0:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 带 padding_idx={padding_idx}：IR 的 embedding 是"
                "普通查表，没有“该行梯度恒为零”的语义；显式拒绝而不是算成普通查表"
            )
        if _aten_arg(args, kwargs, 3, "scale_grad_by_freq", False):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 scale_grad_by_freq=True 没有 IR 语义"
            )
        if _aten_arg(args, kwargs, 4, "sparse", False):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 sparse=True 没有 IR 语义"
            )
        return g.add_node("embedding", [a(0), a(1)])

    if target == "aten._native_batch_norm_legit_no_training.default":
        return _batch_norm_inference(g, node, args, a, n)

    if target == "aten._native_batch_norm_legit_functional.default":
        # ``ep.run_decompositions()`` 之后的形态：返回 (out, save_mean,
        # save_invstd)，我们只保留第 0 槽；后两者是 running stats 的中间量，
        # 不属于张量语义（取它们的 getitem 若真是死节点已在入口跳过）。
        training = bool(n(5)) if len(args) > 5 and args[5] is not None else False
        if training:
            return (_batch_norm_training(g, node, args, a, n),)
        return _batch_norm_inference(g, node, args, a, n, eps_index=7)

    if target == "aten.batch_norm.default":
        # 新版 torch.export 对 eval 态的 BatchNorm 直接保留 aten.batch_norm：
        # (input, weight, bias, running_mean, running_var, training, momentum,
        #  eps, cudnn_enabled)。推理态必须用冻结的 running stats，走下面的
        # 仿射展开；训练态用当前 batch 的统计量，与 IR 的 batch_norm 语义一致，
        # 直接映射（running stats 的维护不在张量语义里，见 5.26 / 5.208）。
        training = bool(n(5)) if len(args) > 5 and args[5] is not None else False
        if training:
            return _batch_norm_training(g, node, args, a, n)
        return _batch_norm_inference(g, node, args, a, n, eps_index=7)[0]

    if target == "aten.avg_pool2d.default":
        x = a(0)
        kernel = _int_pair(n(1), "avg_pool2d 的 kernel")
        stride = _int_pair(n(2), "avg_pool2d 的 stride") if len(args) > 2 else None
        padding = _int_pair(n(3), "avg_pool2d 的 padding") if len(args) > 3 else None
        ceil_mode = bool(n(4)) if len(args) > 4 and args[4] is not None else False
        count_include_pad = bool(n(5)) if len(args) > 5 and args[5] is not None else True
        divisor = n(6) if len(args) > 6 else None
        if kernel is None:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 avg_pool2d 缺少 kernel")
        if divisor is not None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 avg_pool2d 使用了 divisor_override，"
                "IR 的分母只有 kernel 面积与有效点数两种"
            )
        attrs: Dict[str, Any] = {"kernel": kernel, "padding": padding or (0, 0)}
        if stride is not None:
            attrs["stride"] = stride
        if ceil_mode:
            attrs["ceil_mode"] = True
        if not count_include_pad:
            attrs["count_include_pad"] = False
        return g.add_node("avgpool2d", [x], attrs)

    if target == "aten.cat.default":
        items = args[0]
        if not isinstance(items, (list, tuple)):
            raise UnsupportedOperatorError(f"节点 {node.name} 的 cat 输入不是序列")
        values: List[Value] = []
        for item in items:
            value = env.get(getattr(item, "name", None))
            if not isinstance(value, Value):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 cat 含非张量输入 {item!r}"
                )
            values.append(value)
        if not values:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 cat 没有输入")
        if len(values) == 1:
            return values[0]
        axis = int(n(1)) if len(args) > 1 else 0
        return g.concat(*values, axis=axis)

    if target == "aten.dropout.default":
        train = bool(n(2)) if len(args) > 2 else False
        if train:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 dropout 处于训练态；导入要求确定性，"
                "随机掩码请用 dropout_mask 显式构图"
            )
        return a(0)

    # ------------------------------------------------------------------
    # 恒等包装与 dtype 转换
    # ------------------------------------------------------------------
    if target == "aten._assert_tensor_metadata.default":
        # torch.export 在 to()/layout 之后插入的元数据断言：没有张量语义。
        return a(0)

    if target == "aten.contiguous.default":
        # IR 的张量没有步长概念，连续性不是语义的一部分。
        return a(0)

    if target in ("aten.to.dtype", "aten._to_copy.default", "aten.type_as.default"):
        x = a(0)
        if target == "aten.type_as.default":
            target_dtype = a(1).type.dtype
        else:
            raw = kwargs.get("dtype")
            if raw is None and len(args) > 1:
                raw = args[1]
            if raw is None:
                # 纯 device / layout 拷贝：IR 没有设备与步长语义，值不变。
                return x
            target_dtype = _to_dtype(raw)
        return g.cast(x, dtype=target_dtype) if target_dtype != x.type.dtype else x

    if target == "aten.copy.default":
        # 非原地 copy：结果是 src 按 self 的 dtype 落盘。原地 `copy_` 不在此列
        # （它要求"写回旧值"，IR 没有图外状态）。
        src = a(1)
        dtype = a(0).type.dtype
        return g.cast(src, dtype=dtype) if src.type.dtype != dtype else src

    if target.startswith("aten.copy_."):
        raise UnsupportedOperatorError(
            f"节点 {node.name} 是原地 copy_；IR 的值不可变，也没有图外状态，"
            "无法表达「写回后旧读者仍看到旧值」的语义"
        )

    # ------------------------------------------------------------------
    # 一元数学族
    # ------------------------------------------------------------------
    if target in ("aten.tanh.default", "aten.exp.default", "aten.log.default",
                  "aten.neg.default", "aten.neg_.default", "aten.sqrt.default",
                  "aten.erf.default", "aten.sign.default", "aten.round.default",
                  "aten.floor.default", "aten.ceil.default",
                  "aten.log1p.default", "aten.log2.default", "aten.log10.default"):
        return g.add_node(target.split(".")[1].rstrip("_"), [a(0)])

    if target == "aten.sgn.default":
        # IR 只有实数；实数的 sgn 就是 sign（复数不支持，导入层也不承接复数）。
        return g.sign(a(0))

    if target == "aten.atan2.default":
        _reject_unknown_kwargs(node, kwargs, set())
        # aten.atan2(input, other)：input 是 y、other 是 x，与 IR 的参数顺序一致。
        return g.atan2(a(0), a(1))

    if target in ("aten.isneginf.default", "aten.isposinf.default"):
        x = a(0)
        neg = target.startswith("aten.isneginf")
        if not x.type.dtype.is_float:
            name = "isneginf" if neg else "isposinf"
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 {name} 需要浮点输入，得到 {x.type.dtype.value}"
            )
        return g.eq(x, _scalar(g, -math.inf if neg else math.inf, x.type.dtype))

    if target in ("aten.abs.default", "aten.abs_.default"):
        # abs(x) = relu(x) + relu(-x)：两段互补，合起来精确等于 |x|
        x = a(0)
        return g.add(g.relu(x), g.relu(g.neg(x)))

    if target == "aten.rsqrt.default":
        x = a(0)
        return g.div(_scalar(g, 1.0, x.type.dtype), g.sqrt(x))

    if target == "aten.reciprocal.default":
        x = a(0)
        return g.div(_scalar(g, 1.0, x.type.dtype), x)

    if target == "aten.square.default":
        x = a(0)
        return g.mul(x, x)

    if target == "aten.expm1.default":
        x = a(0)
        return g.sub(g.exp(x), _const_like(g, x, 1.0, node, "expm1 的常量"))

    # ------------------------------------------------------------------
    # 激活函数：用已有原语逐段展开，每一段都能独立验证
    # ------------------------------------------------------------------
    if target in ("aten.leaky_relu.default", "aten.leaky_relu_.default"):
        slope = float(_aten_arg(args, kwargs, 1, "negative_slope", 0.01))
        x = a(0)
        # leaky_relu(x) = relu(x) - slope*relu(-x)：负半轴要回退 slope*x，
        # 符号必须相减（relu(-x) 是正的 "距离"，不是 x 本身）。
        return g.sub(
            g.relu(x),
            g.mul(_const_like(g, x, slope, node, "negative_slope"), g.relu(g.neg(x))),
        )

    if target in ("aten.elu.default", "aten.elu_.default"):
        alpha = float(_aten_arg(args, kwargs, 1, "alpha", 1.0))
        scale = float(_aten_arg(args, kwargs, 2, "scale", 1.0))
        input_scale = float(_aten_arg(args, kwargs, 3, "input_scale", 1.0))
        x = a(0)
        z = x if input_scale == 1.0 else g.mul(
            x, _const_like(g, x, input_scale, node, "input_scale")
        )
        # elu(z) = relu(z) + alpha*(exp(-relu(-z)) - 1)：正段是 z，负段是
        # alpha*(exp(z)-1)，两段在 z=0 处都取 0。
        negative = g.relu(g.neg(z))
        body = g.add(
            g.relu(z),
            g.mul(
                _const_like(g, x, alpha, node, "alpha"),
                g.sub(g.exp(g.neg(negative)), _scalar(g, 1.0, x.type.dtype)),
            ),
        )
        return body if scale == 1.0 else g.mul(
            body, _const_like(g, x, scale, node, "scale")
        )

    if target in ("aten.hardsigmoid.default", "aten.hardsigmoid_.default"):
        x = a(0)
        shifted = g.add(x, _const_like(g, x, 3.0, node, "hardsigmoid 的常量"))
        return g.div(_clamp(g, shifted, 0.0, 6.0), _const_like(g, x, 6.0, node, "hardsigmoid 的常量"))

    if target in ("aten.hardswish.default", "aten.hardswish_.default"):
        x = a(0)
        shifted = g.add(x, _const_like(g, x, 3.0, node, "hardswish 的常量"))
        gate = g.div(_clamp(g, shifted, 0.0, 6.0), _const_like(g, x, 6.0, node, "hardswish 的常量"))
        return g.mul(x, gate)

    if target == "aten.softplus.default":
        beta = float(_aten_arg(args, kwargs, 1, "beta", 1.0))
        threshold = float(_aten_arg(args, kwargs, 2, "threshold", 20.0))
        return _softplus(g, a(0), beta, threshold, node)

    if target == "aten.mish.default":
        x = a(0)
        if not x.type.dtype.is_float:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 mish 需要浮点 dtype，得到 {x.type.dtype.value}"
            )
        # mish(x) = x * tanh(softplus(x))，softplus 复用已有的稳定展开。
        return g.mul(x, g.tanh(_softplus(g, x, 1.0, 20.0, node)))

    if target == "aten.selu.default":
        x = a(0)
        if not x.type.dtype.is_float:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 selu 需要浮点 dtype，得到 {x.type.dtype.value}"
            )
        # torch 的两个常数按定义值写死：alpha=1.6732632423543772、
        # scale=1.0507009873554805。负半轴用 exp(x)-1（与 aten 的 expm1 同源）。
        alpha = 1.6732632423543772848170429916717
        scale = 1.0507009873554804934193349852946
        dtype = x.type.dtype
        negative = g.mul(
            g.sub(g.exp(x), _scalar(g, 1.0, dtype)), _scalar(g, alpha * scale, dtype)
        )
        positive = g.mul(x, _scalar(g, scale, dtype))
        return g.where(g.gt(x, _scalar(g, 0.0, dtype)), positive, negative)

    if target == "aten.log_sigmoid.default":
        x = a(0)
        if not x.type.dtype.is_float:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 log_sigmoid 需要浮点 dtype，"
                f"得到 {x.type.dtype.value}"
            )
        # log(sigmoid(x)) = -softplus(-x)：softplus 的 threshold 分支让大负数
        # 直接返回 x，正是 torch 的稳定写法。
        return g.neg(_softplus(g, g.neg(x), 1.0, 20.0, node))

    if target == "aten.logit.default":
        _reject_unknown_kwargs(node, kwargs, {"eps"})
        x = a(0)
        if not x.type.dtype.is_float:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 logit 需要浮点 dtype，得到 {x.type.dtype.value}"
            )
        eps = _aten_arg(args, kwargs, 1, "eps", None)
        if eps is not None:
            eps = float(eps)
            x = _clamp(g, x, eps, 1.0 - eps)
        # log(x/(1-x)) = log(x) - log1p(-x)；log1p 在 x 接近 1 时保持精度。
        return g.sub(g.log(x), g.log1p(g.neg(x)))

    if target == "aten.log_softmax.int":
        dim = int(_aten_arg(args, kwargs, 1, "dim", -1))
        return g.log(g.softmax(a(0), axis=dim))

    # ------------------------------------------------------------------
    # 截断与标量二元运算
    # ------------------------------------------------------------------
    if target in ("aten.clamp.default", "aten.clamp_min.default",
                  "aten.clamp_max.default", "aten.relu6.default"):
        x = a(0)
        if target == "aten.relu6.default":
            return _clamp(g, x, 0.0, 6.0)
        if target == "aten.clamp_min.default":
            lo, hi = _aten_arg(args, kwargs, 1, "min", None), None
        elif target == "aten.clamp_max.default":
            lo, hi = None, _aten_arg(args, kwargs, 1, "max", None)
        else:
            lo = _aten_arg(args, kwargs, 1, "min", None)
            hi = _aten_arg(args, kwargs, 2, "max", None)
        for name, value in (("min", lo), ("max", hi)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 clamp {name}={value!r} 不是常量；"
                    "标量边界的 clamp 只收常量，图内边界请改用张量形式"
                    "（aten.clamp.Tensor，落成广播比较 + where）"
                )
        return _clamp(
            g, x,
            None if lo is None else float(lo),
            None if hi is None else float(hi),
        )

    if target in ("aten.clamp.Tensor", "aten.clamp_min.Tensor",
                  "aten.clamp_max.Tensor"):
        if target == "aten.clamp_min.Tensor":
            lo, hi = t(1, "min"), None
        elif target == "aten.clamp_max.Tensor":
            lo, hi = None, t(1, "max")
        else:
            lo, hi = t(1, "min"), t(2, "max")
        return _clamp_by_values(g, a(0), lo, hi, node)

    if target in ("aten.add.Scalar", "aten.sub.Scalar", "aten.mul.Scalar",
                  "aten.div.Scalar", "aten.rsub.Scalar"):
        x = a(0)
        other = _aten_arg(args, kwargs, 1, "other", None)
        if target == "aten.mul.Scalar":
            return g.mul(x, _const_like(g, x, other, node, "乘数"))
        if target == "aten.div.Scalar":
            return g.div(x, _const_like(g, x, other, node, "除数"))
        alpha = _aten_arg(args, kwargs, 2, "alpha", 1.0)
        scaled = _const_like(g, x, float(other) * float(alpha), node, "other*alpha")
        if target == "aten.rsub.Scalar":
            return g.sub(scaled, x)
        if target == "aten.sub.Scalar":
            return g.sub(x, scaled)
        return g.add(x, scaled)

    if target in ("aten.pow.Tensor_Scalar", "aten.pow.Scalar"):
        x = a(0)
        return _pow_scalar(g, x, _aten_arg(args, kwargs, 1, "exponent", None), node)

    if target in ("aten.lerp.Scalar", "aten.lerp.Tensor"):
        start, end = a(0), a(1)
        raw_weight = args[2] if len(args) > 2 else kwargs.get("weight")
        if isinstance(raw_weight, (int, float)):
            weight = _scalar(g, float(raw_weight), start.type.dtype)
        elif raw_weight is None:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 lerp 缺少 weight")
        else:
            weight = t(2, "weight")
        return g.add(start, g.mul(weight, g.sub(end, start)))

    if target in ("aten.addcmul.default", "aten.addcmul.Scalar"):
        self_v, t1, t2 = a(0), a(1), a(2)
        raw_value = _aten_arg(args, kwargs, 3, "value", 1.0)
        if isinstance(raw_value, (int, float)):
            scale = _scalar(g, float(raw_value), self_v.type.dtype)
        else:
            scale = t(3, "value")
        return g.add(self_v, g.mul(scale, g.mul(t1, t2)))

    if target == "aten.logaddexp.default":
        return _logaddexp(g, a(0), a(1))

    if target == "aten.hypot.default":
        return _hypot(g, a(0), a(1))

    if target == "aten.trunc.default":
        return _trunc(g, a(0))

    if target == "aten.fix.default":
        # torch.fix 是 trunc 的别名（不是 round）。
        return _trunc(g, a(0))

    if target == "aten.frac.default":
        # x - trunc(x)；inf - inf = NaN，与 torch 一致。
        x = a(0)
        return g.sub(x, _trunc(g, x))

    if target == "aten.exp2.default":
        x = a(0)
        ln2 = _scalar(g, math.log(2.0), x.type.dtype)
        return g.exp(g.mul(x, ln2))

    if target in ("aten.erfc.default", "aten.special_erfc.default"):
        x = a(0)
        # 互补误差函数直接用已有的 erf：1 - erf(x)（两者都在 [0,2] 量级，
        # 不会出现大数相消）。
        return g.sub(_scalar(g, 1.0, x.type.dtype), g.erf(x))

    if target == "aten.floor_divide.default":
        x, y = a(0), a(1)
        return g.floor(g.div(x, y))

    if target == "aten.threshold.default":
        x = a(0)
        thr = _aten_arg(args, kwargs, 1, "threshold", None)
        value = _aten_arg(args, kwargs, 2, "value", None)
        if thr is None or value is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 threshold 缺少 threshold / value 参数"
            )
        # torch 语义：x <= threshold 时换成 value（严格大于才保留 x）。
        keep = g.gt(x, _scalar(g, float(thr), x.type.dtype))
        return g.where(keep, x, _scalar(g, float(value), x.type.dtype))

    if target == "aten.celu.default":
        x = a(0)
        alpha = float(_aten_arg(args, kwargs, 1, "alpha", 1.0))
        dtype = x.type.dtype
        a_scalar = _scalar(g, alpha, dtype)
        zero = _scalar(g, 0.0, dtype)
        # max(0,x) + min(0, alpha*(exp(x/alpha)-1))。IR 没有 expm1，接近 0 时
        # exp(y)-1 有少量抵消误差（f32 下 ~1e-7，远小于测试容差）。
        negative = g.mul(
            a_scalar, g.sub(g.exp(g.div(x, a_scalar)), _scalar(g, 1.0, dtype))
        )
        return g.where(g.gt(x, zero), x, negative)

    if target == "aten.heaviside.default":
        x, values = a(0), a(1)
        dtype = x.type.dtype
        zero = _scalar(g, 0.0, dtype)
        one = _scalar(g, 1.0, dtype)
        # x > 0 → 1；x < 0 → 0；x == 0（含 -0）→ values。
        return g.where(
            g.gt(x, zero), one, g.where(g.lt(x, zero), zero, values)
        )

    if target in ("aten.xlogy.Tensor", "aten.xlogy.Scalar_Other"):
        x, y = a(0), a(1)
        zero = _scalar(g, 0.0, x.type.dtype)
        # torch 定义：x == 0 时返回 0（与 y 的取值无关，含 y <= 0 与 NaN）。
        return g.where(g.eq(x, zero), zero, g.mul(x, g.log(y)))

    if target == "aten.logaddexp2.default":
        return _logaddexp2(g, a(0), a(1))

    if target == "aten.nanmean.default":
        x = a(0)
        dim = _aten_arg(args, kwargs, 1, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        dtype_arg = _aten_arg(args, kwargs, 3, "dtype", None)
        if dtype_arg is not None:
            x = g.cast(x, dtype=_to_dtype(dtype_arg))
        rank = x.type.rank
        if dim is None:
            axes = tuple(range(rank))
        elif isinstance(dim, int):
            axes = (_norm_dim(dim, rank),)
        else:
            axes = tuple(_norm_dim(int(d), rank) for d in dim)
        if not axes:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 nanmean 传入了空 dim；IR 没有“零轴归约”语义"
            )
        dtype = x.type.dtype
        nan_mask = g.ne(x, x)
        zero = _scalar(g, 0.0, dtype)
        # 忽略 NaN 求均值：NaN 位置先换 0 求和，再除以非 NaN 元素个数。
        # 全 NaN 时 0/0 = NaN，与 torch 一致。
        total = g.reduce_sum(
            g.where(nan_mask, zero, x), axis=axes, keepdims=keepdim
        )
        count = g.reduce_sum(
            g.cast(g.logical_not(nan_mask), dtype=dtype), axis=axes, keepdims=keepdim
        )
        return g.div(total, count)

    if target == "aten.nansum.default":
        x = a(0)
        dim = _aten_arg(args, kwargs, 1, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        dtype_arg = _aten_arg(args, kwargs, 3, "dtype", None)
        if dtype_arg is not None:
            x = g.cast(x, dtype=_to_dtype(dtype_arg))
        elif x.type.dtype is boolean:
            # torch 的 bool 求和落 int64；IR 只有 i32 载体（与全局口径一致）。
            x = g.cast(x, dtype=i32)
        rank = x.type.rank
        if dim is None:
            axes = tuple(range(rank))
        elif isinstance(dim, int):
            axes = (_norm_dim(dim, rank),)
        else:
            axes = tuple(_norm_dim(int(d), rank) for d in dim)
        if not axes:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 nansum 传入了空 dim；IR 没有“零轴归约”语义"
            )
        nan_mask = g.ne(x, x)
        zero = _scalar(g, 0.0, x.type.dtype)
        # NaN 位置换成 0 再求和；没有 NaN 时与普通 sum 逐位相同。
        return g.reduce_sum(
            g.where(nan_mask, zero, x), axis=axes, keepdims=keepdim
        )

    if target in ("aten.remainder.Tensor", "aten.remainder.Scalar"):
        x = a(0)
        raw = args[1] if len(args) > 1 else kwargs.get("other")
        if isinstance(raw, (int, float)):
            y = _scalar(g, float(raw), x.type.dtype)
        else:
            y = t(1, "other")
        return g.sub(x, g.mul(g.floor(g.div(x, y)), y))

    if target == "aten.fmod.Tensor":
        # fmod 是"向零截断"的余数：x - trunc(x/y) * y。与 remainder（floor）
        # 的差别只在异号时的符号。y=±inf 时 x/y=0、0*inf=NaN，组合式会污染
        # 结果，但 torch 对有限 x 返回 x，所以用 isinf 掩码回填。
        x = t(0, "self")
        y = t(1, "other")
        if x is None or y is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 fmod 需要两个张量输入"
            )
        if x.type.dtype != y.type.dtype:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 fmod 两侧 dtype 不同（{x.type.dtype.value} / "
                f"{y.type.dtype.value}）；IR 不做隐式提升，请先显式 cast"
            )
        if not x.type.dtype.is_float:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 fmod 只承接浮点输入，得到 {x.type.dtype.value}"
            )
        raw = g.sub(x, g.mul(_trunc(g, g.div(x, y)), y))
        inf = _scalar(g, float("inf"), x.type.dtype)
        # 只有"有限 x、无穷 y"才回填 x；x 自身是 ±inf 时 torch 仍给 NaN。
        keep = g.logical_and(
            g.eq(g.abs(y), inf), g.logical_not(g.eq(g.abs(x), inf))
        )
        return g.where(keep, x, raw)

    if target == "aten.sinc.default":
        x = a(0)
        pi = _scalar(g, math.pi, x.type.dtype)
        z = g.mul(x, pi)
        return g.where(
            g.eq(x, _scalar(g, 0.0, x.type.dtype)),
            _scalar(g, 1.0, x.type.dtype),
            g.div(g.sin(z), z),
        )

    if target == "aten.glu.default":
        _reject_unknown_kwargs(node, kwargs, {"dim"})
        x = a(0)
        dim = _norm_dim(int(_aten_arg(args, kwargs, 1, "dim", -1)), x.type.rank)
        size = x.type.shape[dim]
        if not isinstance(size, int) or size % 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 glu 需要第 {dim} 维为偶数静态长度，得到 {size!r}"
            )
        half = size // 2
        left = g.slice(x, dim=dim, start=0, stop=half)
        right = g.slice(x, dim=dim, start=half, stop=size)
        # glu 就是前半段乘以后半段的 sigmoid，不需要独立内核。
        return g.mul(left, g.sigmoid(right))

    if target == "aten.cosine_similarity.default":
        _reject_unknown_kwargs(node, kwargs, {"dim", "eps"})
        x1, x2 = a(0), a(1)
        dim = _norm_dim(int(_aten_arg(args, kwargs, 2, "dim", 1)), x1.type.rank)
        eps = float(_aten_arg(args, kwargs, 3, "eps", 1e-8))
        if not x1.type.dtype.is_float:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cosine_similarity 需要浮点 dtype，"
                f"得到 {x1.type.dtype.value}"
            )
        dot = g.reduce_sum(g.mul(x1, x2), axis=dim, keepdims=False)
        norm1 = _clamp(
            g,
            g.sqrt(g.reduce_sum(g.mul(x1, x1), axis=dim, keepdims=False)),
            eps,
            None,
        )
        norm2 = _clamp(
            g,
            g.sqrt(g.reduce_sum(g.mul(x2, x2), axis=dim, keepdims=False)),
            eps,
            None,
        )
        return g.div(dot, g.mul(norm1, norm2))

    if target == "aten.isclose.default":
        _reject_unknown_kwargs(node, kwargs, {"rtol", "atol", "equal_nan"})
        x, other = a(0), a(1)
        rtol = float(_aten_arg(args, kwargs, 2, "rtol", 1e-5))
        atol = float(_aten_arg(args, kwargs, 3, "atol", 1e-8))
        equal_nan = bool(_aten_arg(args, kwargs, 4, "equal_nan", False))
        dtype = x.type.dtype
        diff = g.abs(g.sub(x, other))
        tol = g.add(
            _scalar(g, atol, dtype),
            g.mul(_scalar(g, rtol, dtype), g.abs(other)),
        )
        close = g.le(diff, tol)
        if equal_nan:
            # NaN 不满足 le，需要单独按"两侧都是 NaN"认作接近。
            both_nan = g.logical_and(g.ne(x, x), g.ne(other, other))
            close = g.logical_or(close, both_nan)
        return close

    if target in ("aten.isnan.default", "aten.isinf.default", "aten.isfinite.default"):
        x = a(0)
        nan = g.ne(x, x)
        max_finite = _MAX_FINITE.get(x.type.dtype)
        if max_finite is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 在 {x.type.dtype.value} 上没有有限最大值定义"
            )
        inf = g.gt(g.abs(x), _scalar(g, max_finite, x.type.dtype))
        if target == "aten.isnan.default":
            return nan
        if target == "aten.isinf.default":
            return inf
        return g.logical_not(g.logical_or(nan, inf))

    if target == "aten.nan_to_num.default":
        _reject_unknown_kwargs(node, kwargs, {"nan", "posinf", "neginf"})
        x = a(0)
        max_finite = _MAX_FINITE.get(x.type.dtype)
        if max_finite is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 在 {x.type.dtype.value} 上没有有限最大值定义"
            )
        nan_val = float(_aten_arg(args, kwargs, 1, "nan", 0.0))
        pos_arg = _aten_arg(args, kwargs, 2, "posinf", None)
        neg_arg = _aten_arg(args, kwargs, 3, "neginf", None)
        pos_val = max_finite if pos_arg is None else float(pos_arg)
        neg_val = -max_finite if neg_arg is None else float(neg_arg)
        dtype = x.type.dtype
        # 先替换 ±inf，再替换 NaN：NaN 不满足 gt/lt，放在最后才不会被漏掉。
        out = g.where(
            g.gt(x, _scalar(g, max_finite, dtype)), _scalar(g, pos_val, dtype), x
        )
        out = g.where(
            g.lt(x, _scalar(g, -max_finite, dtype)), _scalar(g, neg_val, dtype), out
        )
        return g.where(g.ne(x, x), _scalar(g, nan_val, dtype), out)

    if target == "aten.one_hot.default":
        _reject_unknown_kwargs(node, kwargs, {"num_classes"})
        x = a(0)
        raw_classes = _aten_arg(args, kwargs, 1, "num_classes", None)
        if raw_classes is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 one_hot 缺少 num_classes"
            )
        num_classes = int(raw_classes)
        if num_classes <= 0:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 one_hot num_classes={num_classes}；"
                "负数需要读数据最大值，静态 IR 无法表达"
            )
        # 直接落到 IR 的 one_hot：与 constant+eq+cast 的展开相比，它是一条
        # 语义明确的算子（越界检查、i32 输出都在算子层），也少两个中间节点。
        if x.type.dtype is not DType.I32:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 one_hot 下标是 {x.type.dtype.value}；"
                "IR 的 one_hot 只接受 i32 下标（torch 导入时 int64 会被收窄）"
            )
        return g.add_node("one_hot", [x], {"num_classes": num_classes})

    if target == "aten.index_select.default":
        _reject_unknown_kwargs(node, kwargs, {"dim"})
        x = a(0)
        raw_dim = _aten_arg(args, kwargs, 1, "dim", None)
        if raw_dim is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 index_select 缺少 dim"
            )
        dim = _norm_dim(int(raw_dim), x.type.rank)
        index = t(2, "index")
        if index.type.rank != 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 index_select 要求 index 是 1 维，"
                f"得到 {index.type.shape}"
            )
        picked = index.type.shape[0]
        if not isinstance(picked, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 index_select 选中数必须静态，"
                f"得到 {picked!r}"
            )
        # gather 要求除 dim 外每一维与 x 相同：先把 1 维 index 铺成
        # (1,...,k,...,1) 再广播到目标形状。
        target_shape = list(x.type.shape)
        target_shape[dim] = picked
        idx_shape = [1] * x.type.rank
        idx_shape[dim] = picked
        idx = g.broadcast_to(
            g.reshape(index, shape=tuple(idx_shape)), shape=tuple(target_shape)
        )
        return g.gather(x, idx, dim=dim)

    if target == "aten.gather.default":
        _reject_unknown_kwargs(node, kwargs, {"dim", "sparse_grad"})
        if kwargs.get("sparse_grad"):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 gather 使用了 sparse_grad；IR 只有稠密反向"
            )
        x = a(0)
        raw_dim = _aten_arg(args, kwargs, 1, "dim", None)
        if raw_dim is None:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 gather 缺少 dim")
        dim = _norm_dim(int(raw_dim), x.type.rank)
        index = t(2, "index")
        if index.type.rank != x.type.rank:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 gather 要求 index 与 input 同秩，"
                f"得到 input {x.type.shape}、index {index.type.shape}"
            )
        # IR 的 gather 比 torch 更严：除 dim 外每一维必须与 x 相等，输出形状
        # 等于 index。torch 允许 index 在这些维上更小（输出形状 = index 形状），
        # 所以先把 x 沿这些维切到 index 的长度，gather 的输出自然与 torch 一致。
        x_shape = x.type.shape
        idx_shape = index.type.shape
        for d in range(x.type.rank):
            if d == dim:
                continue
            extent = x_shape[d]
            wanted = idx_shape[d]
            if not isinstance(extent, int) or not isinstance(wanted, int):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 gather 需要第 {d} 维静态，"
                    f"得到 input {extent!r}、index {wanted!r}"
                )
            if wanted > extent:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 gather 在第 {d} 维上 index 长度 {wanted} "
                    f"超过 input 的 {extent}"
                )
            if wanted != extent:
                x = g.slice(x, dim=d, start=0, stop=wanted)
        return g.gather(x, index, dim=dim)

    if target == "aten.hardtanh.default":
        lo = n(1) if len(args) > 1 else -1.0
        hi = n(2) if len(args) > 2 else 1.0
        return _clamp(
            g,
            a(0),
            None if lo is None else float(lo),
            None if hi is None else float(hi),
        )

    # ------------------------------------------------------------------
    # 归约
    # ------------------------------------------------------------------
    if target == "aten.linalg_vector_norm.default":
        _reject_unknown_kwargs(node, kwargs, {"ord", "dim", "keepdim", "dtype"})
        x = a(0)
        dtype_arg = _aten_arg(args, kwargs, 4, "dtype", None)
        if dtype_arg is not None:
            x = g.cast(x, dtype=_to_dtype(dtype_arg))
        p = _aten_arg(args, kwargs, 1, "ord", 2)
        dim = _aten_arg(args, kwargs, 2, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 3, "keepdim", False))
        if dim is None:
            axes = tuple(range(x.type.rank))
        else:
            dims = dim if isinstance(dim, (list, tuple)) else (dim,)
            axes = tuple(_norm_dim(int(d), x.type.rank) for d in dims)
        if not axes:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 vector_norm 归约轴为空"
            )
        return _vector_norm(g, x, p, axes, keepdim, node)

    if target in ("aten.linalg_norm.default", "aten.linalg_norm.ord_str"):
        # linalg.norm 同时覆盖向量与矩阵两种语义：dim 是长度 2 的序列（或
        # dim=None 且输入是 2D、ord 非 None）时是矩阵范数，ord=1/2/inf 分别是
        # 列和 / 谱范数 / 行和，需要奇异值或逐列归约，IR 没有对应算子；只有
        # Frobenius（ord=None / "fro"）能落成"展平后的 2 范数"。
        _reject_unknown_kwargs(node, kwargs, {"ord", "dim", "keepdim", "dtype"})
        x = a(0)
        dtype_arg = _aten_arg(args, kwargs, 4, "dtype", None)
        if dtype_arg is not None:
            x = g.cast(x, dtype=_to_dtype(dtype_arg))
        p = _aten_arg(args, kwargs, 1, "ord", None)
        dim = _aten_arg(args, kwargs, 2, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 3, "keepdim", False))
        rank = x.type.rank
        if dim is None:
            if p is not None and rank == 2:
                # 2D + 显式 ord 是矩阵范数，不能当成向量范数。
                if p != "fro":
                    raise UnsupportedOperatorError(
                        f"节点 {node.name} 的 linalg_norm 在 2D 输入上 ord={p!r} "
                        "是矩阵范数，需要奇异值/行和/列和语义，IR 没有对应算子；"
                        "只有 ord=None / 'fro' 可降级"
                    )
                axes = (0, 1)
            elif p is not None and rank != 1:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 linalg_norm 在 dim=None、ord={p!r} 时"
                    f"要求 1D 输入，得到秩 {rank}"
                )
            else:
                axes = tuple(range(rank))
        else:
            dims = tuple(dim if isinstance(dim, (list, tuple)) else (dim,))
            if len(dims) > 2:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 linalg_norm 只承接 1 个或 2 个归约轴，"
                    f"得到 {list(dim)!r}"
                )
            axes = tuple(_norm_dim(int(d), rank) for d in dims)
            if len(axes) == 2:
                if p is not None and p != "fro":
                    raise UnsupportedOperatorError(
                        f"节点 {node.name} 的 linalg_norm 在 dim={list(dim)!r} 上是"
                        f"矩阵范数，ord={p!r} 需要奇异值/行和/列和语义；"
                        "只有 ord=None / 'fro' 可降级"
                    )
                return _vector_norm(g, x, 2, axes, keepdim, node)
        if not axes:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 linalg_norm 归约轴为空"
            )
        return _vector_norm(g, x, p, axes, keepdim, node)

    if target == "aten.mean.default":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dtype"})
        dtype_arg = _aten_arg(args, kwargs, 1, "dtype", None)
        if dtype_arg is not None:
            x = g.cast(x, dtype=_to_dtype(dtype_arg))
        axes = tuple(range(x.type.rank))
        if not axes:
            raise UnsupportedOperatorError(f"节点 {node.name} 对秩 0 张量做 mean")
        return g.reduce_mean(x, axis=axes, keepdims=False)

    if target == "aten.sum.default":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dtype"})
        dtype_arg = _aten_arg(args, kwargs, 1, "dtype", None)
        if dtype_arg is not None:
            x = g.cast(x, dtype=_to_dtype(dtype_arg))
        axes = tuple(range(x.type.rank))
        if not axes:
            raise UnsupportedOperatorError(f"节点 {node.name} 对秩 0 张量做 sum")
        return g.reduce_sum(x, axis=axes, keepdims=False)

    if target == "aten.sum.dim_IntList":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "keepdim", "dtype"})
        dim = _aten_arg(args, kwargs, 1, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        dtype_arg = _aten_arg(args, kwargs, 3, "dtype", None)
        if dtype_arg is not None:
            x = g.cast(x, dtype=_to_dtype(dtype_arg))
        if dim is None or (isinstance(dim, (list, tuple)) and not dim):
            axes = tuple(range(x.type.rank))
        else:
            axes = tuple(
                _norm_dim(int(d), x.type.rank)
                for d in (dim if isinstance(dim, (list, tuple)) else (dim,))
            )
        return g.reduce_sum(x, axis=axes, keepdims=keepdim)

    if target == "aten.mse_loss.default":
        _reject_unknown_kwargs(node, kwargs, {"reduction"})
        x, tgt = a(0), a(1)
        diff = g.sub(x, tgt)
        squared = g.mul(diff, diff)
        return _loss_reduction(
            g, squared, _aten_arg(args, kwargs, 2, "reduction", 1), node, "mse_loss"
        )

    if target == "aten.cross_entropy_loss.default":
        # IR 的 cross_entropy 只承接"整数 target + 无权重 + 无平滑"的形态。
        # ignore_index=-100 时 IR 不会跳过该标签：数据里真出现 -100 会在执行器
        # 入口按越界报错（显式失败），而不是静默给出与 torch 不同的值。
        _reject_unknown_kwargs(
            node, kwargs, {"weight", "reduction", "ignore_index", "label_smoothing"}
        )
        if _aten_arg(args, kwargs, 2, "weight", None) is not None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cross_entropy_loss 带 weight；"
                "IR 的 cross_entropy 原子算子没有逐类权重"
            )
        ignore_index = _aten_arg(args, kwargs, 4, "ignore_index", -100)
        if int(ignore_index) != -100:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cross_entropy_loss 使用 ignore_index={ignore_index}；"
                "IR 的 cross_entropy 不跳过任何标签"
            )
        if float(_aten_arg(args, kwargs, 5, "label_smoothing", 0.0)) != 0.0:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cross_entropy_loss 带 label_smoothing；"
                "IR 的 cross_entropy 未包含平滑项"
            )
        x, tgt = a(0), a(1)
        if x.type.rank > 2:
            # torch 把类别维放在 dim=1（(N, C, d1, ...)），IR 的 cross_entropy
            # 把它放在最后一维。置换一下，语义就对齐了。
            rank = x.type.rank
            x = g.transpose(x, perm=(0,) + tuple(range(2, rank)) + (1,))
        return _loss_reduction(
            g,
            g.cross_entropy(x, tgt),
            _aten_arg(args, kwargs, 3, "reduction", 1),
            node,
            "cross_entropy_loss",
        )

    if target == "aten.binary_cross_entropy.default":
        _reject_unknown_kwargs(node, kwargs, {"weight", "reduction"})
        if _aten_arg(args, kwargs, 2, "weight", None) is not None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 binary_cross_entropy 带 weight；"
                "逐样本权重需要与 reduction 的归一化分母一起改，暂不支持"
            )
        x, tgt = a(0), a(1)
        one = _scalar(g, 1.0, x.type.dtype)
        # -(t·log(x) + (1-t)·log1p(-x))，与 torch 的实现同为 log1p(-x)，
        # x 接近 1 时不丢精度；x=0 时 log 出 -inf，与 torch 一致。
        positive = g.mul(tgt, g.log(x))
        negative = g.mul(g.sub(one, tgt), g.log1p(g.neg(x)))
        loss = g.neg(g.add(positive, negative))
        return _loss_reduction(
            g,
            loss,
            _aten_arg(args, kwargs, 3, "reduction", 1),
            node,
            "binary_cross_entropy",
        )

    if target == "aten.binary_cross_entropy_with_logits.default":
        _reject_unknown_kwargs(node, kwargs, {"weight", "pos_weight", "reduction"})
        x, tgt = a(0), a(1)
        weight = t(2, "weight")
        pos_weight = t(3, "pos_weight")
        dtype = x.type.dtype
        one = _scalar(g, 1.0, dtype)
        # (1-t)·x + log_w·softplus(-x)，softplus 用 log1p(exp(-|x|)) + relu(-x)
        # 稳定展开；pos_weight 只改正类系数 log_w = 1 + (pos_weight-1)·t。
        soft = g.add(g.log1p(g.exp(g.neg(g.abs(x)))), g.relu(g.neg(x)))
        if pos_weight is None:
            log_w = one
        else:
            log_w = g.add(one, g.mul(g.sub(pos_weight, one), tgt))
        loss = g.add(g.mul(g.sub(one, tgt), x), g.mul(log_w, soft))
        if weight is not None:
            loss = g.mul(loss, weight)
        return _loss_reduction(
            g,
            loss,
            _aten_arg(args, kwargs, 4, "reduction", 1),
            node,
            "binary_cross_entropy_with_logits",
        )

    if target == "aten.div.Tensor_mode":
        _reject_unknown_kwargs(node, kwargs, {"rounding_mode"})
        x, y = a(0), a(1)
        mode = _aten_arg(args, kwargs, 2, "rounding_mode", None)
        quotient = g.div(x, y)
        if mode is None or mode == "none":
            return quotient
        if mode == "floor":
            return g.floor(quotient)
        if mode == "trunc":
            # trunc 向零取整：正数 floor、负数 ceil；NaN 两边都原样透传。
            zero = _scalar(g, 0.0, quotient.type.dtype)
            return g.where(g.ge(quotient, zero), g.floor(quotient), g.ceil(quotient))
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 div rounding_mode={mode!r}；只支持 none/floor/trunc"
        )

    if target == "aten.prelu.default":
        x, weight = a(0), a(1)
        if not x.type.dtype.is_float:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 prelu 需要浮点输入，得到 {x.type.dtype.value}"
            )
        if weight.type.rank != 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 prelu 权重必须是 1 维，得到秩 {weight.type.rank}"
            )
        width = weight.type.shape[0]
        if not isinstance(width, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 prelu 权重长度是符号维 {width!r}"
            )
        if width == 1:
            scale = weight
        elif x.type.rank >= 2 and x.type.shape[1] == width:
            # 按通道：权重形状 (1, C, 1, ...) 与 x 的后置维广播。
            scale = g.reshape(weight, shape=(1, width) + (1,) * (x.type.rank - 2))
        else:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 prelu 权重长度 {width} 既不是 1，"
                f"也不等于输入的通道维 {x.type.shape[1] if x.type.rank >= 2 else '无'}"
            )
        return g.where(
            g.lt(x, _scalar(g, 0.0, x.type.dtype)), g.mul(x, scale), x
        )

    if target == "aten.rrelu.default":
        _reject_unknown_kwargs(node, kwargs, {"lower", "upper", "training"})
        x = a(0)
        lower = float(_aten_arg(args, kwargs, 1, "lower", 0.125))
        upper = float(_aten_arg(args, kwargs, 2, "upper", 1.0 / 3.0))
        if bool(_aten_arg(args, kwargs, 3, "training", False)):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 rrelu training=True 需要随机斜率；"
                "IR 没有可重放的 RNG 语义，请先在建模侧固定为 eval 模式"
            )
        if not x.type.dtype.is_float:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 rrelu 需要浮点输入，得到 {x.type.dtype.value}"
            )
        slope = (lower + upper) / 2.0
        return g.where(
            g.lt(x, _scalar(g, 0.0, x.type.dtype)),
            g.mul(x, _scalar(g, slope, x.type.dtype)),
            x,
        )

    if target == "aten.hardshrink.default":
        _reject_unknown_kwargs(node, kwargs, {"lambd"})
        x = a(0)
        lambd = float(_aten_arg(args, kwargs, 1, "lambd", 0.5))
        dtype = x.type.dtype
        return g.where(
            g.gt(g.abs(x), _scalar(g, lambd, dtype)), x, _scalar(g, 0.0, dtype)
        )

    if target == "aten.softshrink.default":
        _reject_unknown_kwargs(node, kwargs, {"lambd"})
        x = a(0)
        lambd = float(_aten_arg(args, kwargs, 1, "lambd", 0.5))
        dtype = x.type.dtype
        lam = _scalar(g, lambd, dtype)
        zero = _scalar(g, 0.0, dtype)
        return g.where(
            g.gt(x, lam),
            g.sub(x, lam),
            g.where(g.lt(x, g.neg(lam)), g.add(x, lam), zero),
        )

    if target == "aten.special_xlog1py.default":
        x, y = a(0), a(1)
        zero = _scalar(g, 0.0, x.type.dtype)
        # torch 定义 x=0 时恒为 0（即使 y=-1 让 log1p 出 -inf）。
        return g.where(g.eq(x, zero), zero, g.mul(x, g.log1p(y)))

    if target == "aten.hinge_embedding_loss.default":
        _reject_unknown_kwargs(node, kwargs, {"reduction", "margin"})
        x, tgt = a(0), a(1)
        # schema 是 (self, target, margin, reduction)：margin 在位置 2。
        margin = float(_aten_arg(args, kwargs, 2, "margin", 1.0))
        dtype = x.type.dtype
        # torch 定义：target == 1 时 loss = x；其余（含 -1）loss = relu(margin - x)。
        loss = g.where(
            g.eq(tgt, _scalar(g, 1.0, dtype)),
            x,
            g.relu(g.sub(_scalar(g, margin, dtype), x)),
        )
        return _loss_reduction(
            g,
            loss,
            _aten_arg(args, kwargs, 3, "reduction", 1),
            node,
            "hinge_embedding_loss",
        )

    if target == "aten.cosine_embedding_loss.default":
        _reject_unknown_kwargs(node, kwargs, {"margin", "reduction"})
        x1, x2, tgt = a(0), a(1), a(2)
        if x1.type.rank != 2 or x2.type.rank != 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cosine_embedding_loss 要求两个二维输入，"
                f"得到秩 {x1.type.rank} 与 {x2.type.rank}"
            )
        if tuple(x1.type.shape) != tuple(x2.type.shape):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的两个输入形状不同："
                f"{tuple(x1.type.shape)} 与 {tuple(x2.type.shape)}"
            )
        margin = float(_aten_arg(args, kwargs, 3, "margin", 0.0))
        dtype = x1.type.dtype
        dot = g.reduce_sum(g.mul(x1, x2), axis=(1,), keepdims=False)
        n1 = g.sqrt(g.reduce_sum(g.mul(x1, x1), axis=(1,), keepdims=False))
        n2 = g.sqrt(g.reduce_sum(g.mul(x2, x2), axis=(1,), keepdims=False))
        # 与 torch 一致：分母各分量 clamp_min(1e-8)。
        cos = g.div(dot, g.mul(_clamp(g, n1, 1e-8, None), _clamp(g, n2, 1e-8, None)))
        positive = g.sub(_scalar(g, 1.0, dtype), cos)
        negative = g.relu(g.sub(cos, _scalar(g, margin, dtype)))
        loss = g.where(g.eq(tgt, _scalar(g, 1.0, dtype)), positive, negative)
        return _loss_reduction(
            g,
            loss,
            _aten_arg(args, kwargs, 4, "reduction", 1),
            node,
            "cosine_embedding_loss",
        )

    if target == "aten.margin_ranking_loss.default":
        _reject_unknown_kwargs(node, kwargs, {"margin", "reduction"})
        x1, x2, tgt = a(0), a(1), a(2)
        margin = float(_aten_arg(args, kwargs, 3, "margin", 0.0))
        dtype = x1.type.dtype
        z = g.add(g.neg(g.mul(tgt, g.sub(x1, x2))), _scalar(g, margin, dtype))
        return _loss_reduction(
            g,
            g.relu(z),
            _aten_arg(args, kwargs, 4, "reduction", 1),
            node,
            "margin_ranking_loss",
        )

    if target == "aten.multi_margin_loss.default":
        _reject_unknown_kwargs(node, kwargs, {"p", "margin", "weight", "reduction"})
        x, tgt = a(0), a(1)
        if x.type.rank != 2 or tgt.type.rank != 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 multi_margin_loss 要求 (N,C) 输入与 1 维目标，"
                f"得到秩 {x.type.rank} 与 {tgt.type.rank}"
            )
        rows, classes = x.type.shape
        if not isinstance(rows, int) or not isinstance(classes, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 multi_margin_loss 含符号维，掩码需要静态量"
            )
        if tgt.type.shape[0] != rows:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 multi_margin_loss 目标长度 "
                f"{tgt.type.shape[0]} 与样本数 {rows} 不一致"
            )
        p = int(_aten_arg(args, kwargs, 2, "p", 1))
        margin = float(_aten_arg(args, kwargs, 3, "margin", 1.0))
        weight = t(4, "weight")
        dtype = x.type.dtype
        picked = g.gather(x, g.reshape(tgt, shape=(rows, 1)), dim=1)
        z = g.add(g.sub(x, picked), _scalar(g, margin, dtype))
        if p == 1:
            lifted = g.relu(z)
        elif p == 2:
            lifted = g.mul(g.relu(z), g.relu(z))
        else:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 multi_margin_loss p={p}；只支持 1 与 2"
            )
        class_ids = g.add_node(
            "constant",
            [],
            {
                "dtype": DType.I32,
                "shape": (classes,),
                "data": list(range(classes)),
            },
        )
        keep = g.logical_not(g.eq(g.reshape(tgt, shape=(rows, 1)), class_ids))
        masked = g.where(keep, lifted, _scalar(g, 0.0, dtype))
        per_sample = g.reduce_sum(masked, axis=(1,), keepdims=False)
        if weight is not None:
            if weight.type.rank != 1 or weight.type.shape[0] != classes:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 multi_margin_loss weight 形状 "
                    f"{tuple(weight.type.shape)} 与类别数 {classes} 不匹配"
                )
            per_sample = g.mul(per_sample, g.gather(weight, tgt, dim=0))
        per_sample = g.div(per_sample, _scalar(g, float(classes), dtype))
        return _loss_reduction(
            g,
            per_sample,
            _aten_arg(args, kwargs, 5, "reduction", 1),
            node,
            "multi_margin_loss",
        )

    if target == "aten.huber_loss.default":
        _reject_unknown_kwargs(node, kwargs, {"reduction", "delta"})
        x, tgt = a(0), a(1)
        delta = float(_aten_arg(args, kwargs, 3, "delta", 1.0))
        dtype = x.type.dtype
        diff = g.sub(x, tgt)
        adiff = g.abs(diff)
        quad = g.mul(_scalar(g, 0.5, dtype), g.mul(diff, diff))
        linear = g.mul(
            _scalar(g, delta, dtype), g.sub(adiff, _scalar(g, 0.5 * delta, dtype))
        )
        loss = g.where(g.le(adiff, _scalar(g, delta, dtype)), quad, linear)
        return _loss_reduction(
            g,
            loss,
            _aten_arg(args, kwargs, 2, "reduction", 1),
            node,
            "huber_loss",
        )

    if target == "aten.poisson_nll_loss.default":
        _reject_unknown_kwargs(node, kwargs, {"log_input", "full", "eps", "reduction"})
        x, tgt = a(0), a(1)
        log_input = bool(_aten_arg(args, kwargs, 2, "log_input", True))
        full = bool(_aten_arg(args, kwargs, 3, "full", False))
        eps = float(_aten_arg(args, kwargs, 4, "eps", 1e-8))
        dtype = x.type.dtype
        if log_input:
            if full:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 poisson_nll_loss full=True 只支持 "
                    "log_input=False（torch 本身也拒绝这一组合）"
                )
            loss = g.sub(g.exp(x), g.mul(tgt, x))
        else:
            loss = g.sub(x, g.mul(tgt, g.log(g.add(x, _scalar(g, eps, dtype)))))
            if full:
                one = _scalar(g, 1.0, dtype)
                # target·(log(target)-1) + 0.5·log(2π·target)；target=0 处与
                # torch 一样会出 -inf（full 要求 target > 0）。torch 的参考
                # 实现还会把 target <= 1 的 Stirling 项整体置 0，必须照做，
                # 否则小 target 上会多出 0.1~0.4 的偏差。
                xlogy = g.where(
                    g.eq(tgt, _scalar(g, 0.0, dtype)),
                    _scalar(g, 0.0, dtype),
                    g.mul(tgt, g.log(tgt)),
                )
                stirling = g.add(g.sub(xlogy, tgt), g.mul(
                    _scalar(g, 0.5, dtype),
                    g.log(g.mul(tgt, _scalar(g, 2.0 * math.pi, dtype))),
                ))
                stirling = g.where(
                    g.gt(tgt, one), stirling, _scalar(g, 0.0, dtype)
                )
                loss = g.add(loss, stirling)
        return _loss_reduction(
            g,
            loss,
            _aten_arg(args, kwargs, 5, "reduction", 1),
            node,
            "poisson_nll_loss",
        )

    if target == "aten.addcdiv.default":
        base, t1, t2 = a(0), a(1), a(2)
        value = float(_aten_arg(args, kwargs, 3, "value", 1.0))
        quotient = g.div(t1, t2)
        if value != 1.0:
            quotient = g.mul(
                quotient, _const_like(g, quotient, value, node, "value")
            )
        return g.add(base, quotient)

    if target == "aten.addr.default":
        base, v1, v2 = a(0), a(1), a(2)
        if v1.type.rank != 1 or v2.type.rank != 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 addr 要求两个一维向量，"
                f"得到秩 {v1.type.rank} 与 {v2.type.rank}"
            )
        n, m = v1.type.shape[0], v2.type.shape[0]
        if not isinstance(n, int) or not isinstance(m, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 addr 含符号维，外积需要静态长度"
            )
        beta = float(_aten_arg(args, kwargs, 3, "beta", 1.0))
        alpha = float(_aten_arg(args, kwargs, 4, "alpha", 1.0))
        product = g.mul(
            g.reshape(v1, shape=(n, 1)), g.reshape(v2, shape=(1, m))
        )
        if alpha != 1.0:
            product = g.mul(product, _const_like(g, product, alpha, node, "alpha"))
        if beta == 0.0:
            # beta=0 时 torch 不读 base（即使其中是 NaN）。
            return product
        if beta != 1.0:
            base = g.mul(base, _const_like(g, base, beta, node, "beta"))
        return g.add(base, product)

    if target == "aten.kl_div.default":
        _reject_unknown_kwargs(node, kwargs, {"reduction", "log_target"})
        log_target = bool(_aten_arg(args, kwargs, 3, "log_target", False))
        if log_target:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 kl_div log_target=True 需要另一种展开，暂不支持"
            )
        x, tgt = a(0), a(1)
        dtype = x.type.dtype
        zero = _scalar(g, 0.0, dtype)
        # target·(log(target) - input)；target == 0 时按定义贡献 0，
        # 直接算会得到 0·(-inf) = NaN。
        xlogy = g.where(g.eq(tgt, zero), zero, g.mul(tgt, g.log(tgt)))
        loss = g.sub(xlogy, g.mul(tgt, x))
        reduction = int(_aten_arg(args, kwargs, 2, "reduction", 1))
        if reduction == 3:  # batchmean：总量除以 batch 维，而不是元素总数
            batch = x.type.shape[0]
            if not isinstance(batch, int):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 kl_div batchmean 落在符号 batch 维上"
                )
            total = g.reduce_sum(
                loss, axis=tuple(range(loss.type.rank)), keepdims=False
            )
            return g.div(total, _scalar(g, float(batch), dtype))
        return _loss_reduction(g, loss, reduction, node, "kl_div")

    if target == "aten.soft_margin_loss.default":
        x, tgt = a(0), a(1)
        # log(1 + exp(-y·x))，用软加号展开避免 exp 溢出。
        loss = _softplus(g, g.neg(g.mul(x, tgt)), 1.0, 20.0, node)
        return _loss_reduction(
            g,
            loss,
            _aten_arg(args, kwargs, 2, "reduction", 1),
            node,
            "soft_margin_loss",
        )

    if target == "aten.l1_loss.default":
        x, tgt = a(0), a(1)
        return _loss_reduction(
            g,
            g.abs(g.sub(x, tgt)),
            _aten_arg(args, kwargs, 2, "reduction", 1),
            node,
            "l1_loss",
        )

    if target == "aten.cdist.default":
        _reject_unknown_kwargs(node, kwargs, {"p", "compute_mode"})
        x1, x2 = a(0), a(1)
        p = float(_aten_arg(args, kwargs, 2, "p", 2.0))
        compute_mode = _aten_arg(args, kwargs, 3, "compute_mode", None)
        if compute_mode is not None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cdist compute_mode={compute_mode}；只支持默认的精确展开"
            )
        if x1.type.rank != x2.type.rank or x1.type.rank < 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cdist 要求两侧同秩且 >= 2，"
                f"得到 {x1.type.rank} 与 {x2.type.rank}"
            )
        if x1.type.shape[:-2] != x2.type.shape[:-2]:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cdist batch 前缀不一致："
                f"{x1.type.shape} 与 {x2.type.shape}"
            )
        shape1, shape2 = x1.type.shape, x2.type.shape
        n, d = shape1[-2], shape1[-1]
        m = shape2[-2]
        if not all(isinstance(v, int) for v in (n, m, d)):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cdist 含符号维，成对展开需要静态长度"
            )
        if shape2[-1] != d:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cdist 最后一维不一致：{d} 与 {shape2[-1]}"
            )
        # (..., P, 1, D) - (..., 1, R, D) 广播出所有点对，再沿最后一维求范数。
        left = g.reshape(x1, shape=tuple(shape1[:-1]) + (1, d))
        right = g.reshape(x2, shape=tuple(shape2[:-2]) + (1, m, d))
        return _minkowski_lastdim(g, g.abs(g.sub(left, right)), p, node, "cdist")

    if target == "aten.pairwise_distance.default":
        _reject_unknown_kwargs(node, kwargs, {"p", "eps", "keepdim"})
        x1, x2 = a(0), a(1)
        p = float(_aten_arg(args, kwargs, 2, "p", 2.0))
        eps = float(_aten_arg(args, kwargs, 3, "eps", 1e-6))
        keepdim = bool(_aten_arg(args, kwargs, 4, "keepdim", False))
        # torch 的定义是 ||x1 - x2 + eps||_p（eps 加在每个差值上）。
        diff = g.add(g.sub(x1, x2), _scalar(g, eps, x1.type.dtype))
        return _minkowski_lastdim(
            g, g.abs(diff), p, node, "pairwise_distance", keepdim
        )

    if target == "aten.triplet_margin_loss.default":
        _reject_unknown_kwargs(
            node, kwargs, {"margin", "p", "eps", "swap", "reduction"}
        )
        anchor, positive, negative = a(0), a(1), a(2)
        margin = float(_aten_arg(args, kwargs, 3, "margin", 1.0))
        p = float(_aten_arg(args, kwargs, 4, "p", 2.0))
        eps = float(_aten_arg(args, kwargs, 5, "eps", 1e-6))
        if bool(_aten_arg(args, kwargs, 6, "swap", False)):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 triplet_margin_loss swap=True "
                "需要额外的最小值分支，暂不支持"
            )
        dtype = anchor.type.dtype
        shift = _scalar(g, eps, dtype)
        d_ap = _minkowski_lastdim(
            g, g.abs(g.add(g.sub(anchor, positive), shift)), p, node, "triplet_margin_loss"
        )
        d_an = _minkowski_lastdim(
            g, g.abs(g.add(g.sub(anchor, negative), shift)), p, node, "triplet_margin_loss"
        )
        loss = g.relu(
            g.add(g.sub(d_ap, d_an), _scalar(g, margin, dtype))
        )
        return _loss_reduction(
            g,
            loss,
            _aten_arg(args, kwargs, 7, "reduction", 1),
            node,
            "triplet_margin_loss",
        )

    if target == "aten.kron.default":
        x, y = a(0), a(1)
        sx, sy = x.type.shape, y.type.shape
        rank = max(len(sx), len(sy))
        if rank == 0:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 kron 至少需要一个非零维"
            )
        # 左侧补 1 对齐秩，再交错成 (a0,1,a1,1,...) × (1,b0,1,b1,...)。
        sx = (1,) * (rank - len(sx)) + sx
        sy = (1,) * (rank - len(sy)) + sy
        if not all(isinstance(d, int) for d in sx + sy):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 kron 含符号维，交错 reshape 需要静态长度"
            )
        left: List[int] = []
        right: List[int] = []
        out: List[int] = []
        for dx, dy in zip(sx, sy):
            left.extend((dx, 1))
            right.extend((1, dy))
            out.append(dx * dy)
        product = g.mul(
            g.reshape(x, shape=tuple(left)), g.reshape(y, shape=tuple(right))
        )
        return g.reshape(product, shape=tuple(out))

    if target == "aten.cartesian_prod.default":
        items = args[0] if args else kwargs.get("tensors")
        if items is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cartesian_prod 缺少输入列表"
            )
        values = []
        for item in items:
            value = env.get(getattr(item, "name", None))
            if value is None:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 cartesian_prod 输入不是 IR 值"
                )
            if value.type.rank != 1:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 cartesian_prod 只支持一维输入，"
                    f"得到秩 {value.type.rank}"
                )
            values.append(value)
        if len(values) < 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cartesian_prod 需要至少两个输入"
            )
        total = values[0].type.shape[0]
        if not isinstance(total, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 cartesian_prod 含符号维，展平需要静态长度"
            )
        # torch.cartesian_prod 的输出是 (组合数, 输入个数)：逐个输入把结果
        # 扩展成 (total, size, width)，再把新输入当最后一列拼上去。
        result = g.reshape(values[0], shape=(total, 1))
        width = 1
        for value in values[1:]:
            size = value.type.shape[0]
            if not isinstance(size, int):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 cartesian_prod 含符号维，展平需要静态长度"
                )
            expanded = g.broadcast_to(
                g.reshape(result, shape=(total, 1, width)),
                shape=(total, size, width),
            )
            column = g.broadcast_to(
                g.reshape(value, shape=(1, size, 1)), shape=(total, size, 1)
            )
            merged = g.concat(expanded, column, axis=2)
            result = g.reshape(
                merged, shape=(total * size, width + 1)
            )
            total *= size
            width += 1
        return result

    if target == "aten.smooth_l1_loss.default":
        _reject_unknown_kwargs(node, kwargs, {"reduction", "beta"})
        x, tgt = a(0), a(1)
        beta = float(_aten_arg(args, kwargs, 3, "beta", 1.0))
        diff = g.sub(x, tgt)
        absd = g.abs(diff)
        dtype = x.type.dtype
        if beta == 0.0:
            # torch 约定 beta=0 时退化为 L1。
            loss = absd
        else:
            quad = g.mul(diff, diff)
            quad = g.mul(quad, _scalar(g, 0.5 / beta, dtype))
            lin = g.sub(absd, _scalar(g, 0.5 * beta, dtype))
            loss = g.where(g.lt(absd, _scalar(g, beta, dtype)), quad, lin)
        return _loss_reduction(
            g,
            loss,
            _aten_arg(args, kwargs, 2, "reduction", 1),
            node,
            "smooth_l1_loss",
        )

    if target in ("aten.nll_loss.default", "aten.nll_loss_nd.default"):
        # 导出的输入已经是 log_softmax 的结果（torch 把 log_softmax 拆成单独
        # 节点），这里只做 -gather 与归约。
        _reject_unknown_kwargs(node, kwargs, {"weight", "reduction", "ignore_index"})
        if _aten_arg(args, kwargs, 2, "weight", None) is not None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 nll_loss 带 class weight；暂不支持"
            )
        ignore_index = _aten_arg(args, kwargs, 4, "ignore_index", -100)
        if int(ignore_index) != -100:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 nll_loss ignore_index={ignore_index}；"
                "非默认值会改变 reduction 的分母，暂不支持"
            )
        logp, tgt = a(0), a(1)
        if logp.type.rank < 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 nll_loss 输入秩 {logp.type.rank} 小于 2"
            )
        if tgt.type.dtype not in (DType.I32, DType.I8):
            tgt = g.cast(tgt, dtype=DType.I32)
        idx_shape = list(logp.type.shape)
        idx_shape[1] = 1
        idx = g.reshape(tgt, shape=tuple(idx_shape))
        picked = g.gather(logp, idx, dim=1)
        out_shape = tuple(d for i, d in enumerate(logp.type.shape) if i != 1)
        loss = g.neg(g.reshape(picked, shape=out_shape))
        return _loss_reduction(
            g, loss, _aten_arg(args, kwargs, 3, "reduction", 1), node, "nll_loss"
        )

    if target in (
        "aten.var.dim",
        "aten.var.correction",
        "aten.std.dim",
        "aten.std.correction",
    ):
        _reject_unknown_kwargs(node, kwargs, {"dim", "unbiased", "correction", "keepdim"})
        x = a(0)
        dim = _aten_arg(args, kwargs, 1, "dim", None)
        if target.endswith(".correction"):
            correction = _aten_arg(args, kwargs, 2, "correction", None)
            correction = 1.0 if correction is None else float(correction)
        else:
            unbiased = _aten_arg(args, kwargs, 2, "unbiased", True)
            correction = 0.0 if unbiased is not None and not bool(unbiased) else 1.0
        keepdim = bool(_aten_arg(args, kwargs, 3, "keepdim", False))
        if dim is None:
            axes = tuple(range(x.type.rank))
        else:
            dims = dim if isinstance(dim, (list, tuple)) else (dim,)
            axes = tuple(_norm_dim(int(d), x.type.rank) for d in dims)
        if not axes:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 var/std 没有归约维"
            )
        result = _var_std(g, x, axes, correction, keepdim)
        return g.sqrt(result) if target.startswith("aten.std") else result

    if target == "aten.amax.default":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "keepdim"})
        dim = _aten_arg(args, kwargs, 1, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        if dim is None or (isinstance(dim, (list, tuple)) and not dim):
            axes = tuple(range(x.type.rank))
        else:
            axes = tuple(
                _norm_dim(int(d), x.type.rank)
                for d in (dim if isinstance(dim, (list, tuple)) else (dim,))
            )
        return g.reduce_max(x, axis=axes, keepdims=keepdim)

    if target == "aten.amin.default":
        # IR 没有 reduce_min：min(x) = -max(-x)。np.max 与 torch.amin 都在
        # 遇到 NaN 时把 NaN 透传，取负不改变这一点。
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "keepdim"})
        dim = _aten_arg(args, kwargs, 1, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        if dim is None or (isinstance(dim, (list, tuple)) and not dim):
            axes = tuple(range(x.type.rank))
        else:
            axes = tuple(
                _norm_dim(int(d), x.type.rank)
                for d in (dim if isinstance(dim, (list, tuple)) else (dim,))
            )
        return g.neg(g.reduce_max(g.neg(x), axis=axes, keepdims=keepdim))

    if target == "aten.logsumexp.default":
        # IR 的 logsumexp 只承接单轴；多轴请先 reshape 再调用。
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "keepdim"})
        dim = _aten_arg(args, kwargs, 1, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        if isinstance(dim, (list, tuple)):
            if len(dim) != 1:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 logsumexp 只承接单个轴，得到 {dim!r}"
                )
            dim = dim[0]
        if dim is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 logsumexp 需要显式轴"
            )
        return g.logsumexp(x, axis=_norm_dim(int(dim), x.type.rank), keepdims=keepdim)

    if target == "aten.max.dim":
        # (values, indices)：两个槽位都用 IR 已有算子精确给出，而不是把 indices
        # 填 None——那样下游一取下标就变成"未支持的多输出槽位"。
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "keepdim"})
        dim = _norm_dim(int(_aten_arg(args, kwargs, 1, "dim", 0)), x.type.rank)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        values = g.reduce_max(x, axis=(dim,), keepdims=keepdim)
        indices = g.argmax(x, axis=dim, keepdims=keepdim)
        return (values, indices)

    if target == "aten.topk.default":
        # (values, indices) 拆成两个 IR 节点：IR 的节点是单输出，一个算子
        # 只返回一个张量；拆开之后两者都能被 DCE 单独剪掉（只取 values 的
        # 模型不会白算一遍下标）。
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"k", "dim", "largest", "sorted"})
        k = _aten_arg(args, kwargs, 1, "k", None)
        if isinstance(k, bool) or not isinstance(k, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 topk 需要静态整数 k，得到 {k!r}；"
                "动态 k 会让输出形状随输入变化，IR 的形状推断无法表达"
            )
        dim = _norm_dim(int(_aten_arg(args, kwargs, 2, "dim", -1)), x.type.rank)
        if not bool(_aten_arg(args, kwargs, 3, "largest", True)):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 topk 只支持 largest=True；"
                "取最小的 k 个请先 neg、跑完 topk 再 neg 回来"
            )
        # sorted=False 只是允许"顺序不保证"，返回有序结果是合法子集，
        # 所以照常落到稳定降序的实现上。
        attrs = {"k": int(k), "axis": dim}
        return (
            g.topk_values(x, **attrs),
            g.topk_indices(x, **attrs),
        )

    if target == "aten.argmax.default":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "keepdim"})
        dim = _aten_arg(args, kwargs, 1, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        if dim is None:
            # 全归约下标：IR 的 argmax 只接受单轴，先摊平到秩 1
            if not all(isinstance(d, int) for d in x.type.shape):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的全局 argmax 需要静态形状，得到 {x.type.shape}"
                )
            flat = g.reshape(x, shape=(x.type.numel(),))
            return g.argmax(flat, axis=0, keepdims=False)
        return g.argmax(x, axis=_norm_dim(int(dim), x.type.rank), keepdims=keepdim)

    if target == "aten.argmin.default":
        # 与 argmax 同构；IR 的 argmin 同样只接受单轴，全归约时先摊平。
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "keepdim"})
        dim = _aten_arg(args, kwargs, 1, "dim", None)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        if dim is None:
            if not all(isinstance(d, int) for d in x.type.shape):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的全局 argmin 需要静态形状，得到 {x.type.shape}"
                )
            flat = g.reshape(x, shape=(x.type.numel(),))
            return g.argmin(flat, axis=0, keepdims=False)
        return g.argmin(x, axis=_norm_dim(int(dim), x.type.rank), keepdims=keepdim)

    if target in ("aten.sort.default", "aten.sort.stable"):
        # (values, indices)：两个槽位都用 IR 已有算子给出。IR 的 sort / argsort
        # 都是稳定排序：stable=True 时与 torch 完全一致；stable=False 时 torch
        # 不保证并列元素的次序，稳定次序是其中合法的一种（值完全相同）。
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "descending", "stable"})
        dim = _norm_dim(int(_aten_arg(args, kwargs, 1, "dim", -1)), x.type.rank)
        desc = bool(_aten_arg(args, kwargs, 2, "descending", False))
        return (
            g.sort(x, axis=dim, descending=desc),
            g.argsort(x, axis=dim, descending=desc),
        )

    if target in ("aten.argsort.default", "aten.argsort.stable"):
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "descending", "stable"})
        dim = _norm_dim(int(_aten_arg(args, kwargs, 1, "dim", -1)), x.type.rank)
        desc = bool(_aten_arg(args, kwargs, 2, "descending", False))
        return g.argsort(x, axis=dim, descending=desc)

    if target == "aten.kthvalue.default":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"k", "dim", "keepdim"})
        k = _aten_arg(args, kwargs, 1, "k", None)
        dim = _norm_dim(int(_aten_arg(args, kwargs, 2, "dim", -1)), x.type.rank)
        keepdim = bool(_aten_arg(args, kwargs, 3, "keepdim", False))
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 kthvalue 需要正整数 k，得到 {k!r}"
            )
        size = x.type.shape[dim]
        if isinstance(size, int) and k > size:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 kthvalue k={k} 超过第 {dim} 维长度 {size}"
            )
        # 升序排序后第 k 个即下标 k-1；稳定 argsort 的并列次序与 torch CPU 一致
        # （第一个出现的并列元素）。
        return (
            _take_static_index(
                g, g.sort(x, axis=dim, descending=False), dim, k - 1, keepdim, node.name
            ),
            _take_static_index(
                g, g.argsort(x, axis=dim, descending=False), dim, k - 1, keepdim, node.name
            ),
        )

    if target in ("aten.median.dim", "aten.median.default"):
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "keepdim"})
        if target == "aten.median.default":
            # 全局 median：先展平成 1D，结果形状为 ()（与 torch 一致）。
            if not x.type.is_static:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的全局 median 需要静态形状，得到 {x.type.shape}"
                )
            flat = g.reshape(x, shape=(x.type.numel(),))
            values, _ = _median_along(g, flat, 0, False, node.name)
            return values
        dim = _norm_dim(int(_aten_arg(args, kwargs, 1, "dim", -1)), x.type.rank)
        keepdim = bool(_aten_arg(args, kwargs, 2, "keepdim", False))
        return _median_along(g, x, dim, keepdim, node.name)

    if target == "aten.searchsorted.Tensor":
        # searchsorted(sorted_sequence, values)：边界在前、待查值在后。
        # bucketize(input, boundaries) 的顺序正好相反，所以两者分开处理。
        _reject_unknown_kwargs(node, kwargs, {"right", "out_int32"})
        boundaries = a(0)
        values = a(1)
        right = bool(_aten_arg(args, kwargs, 2, "right", False))
        return _searchsorted(g, boundaries, values, right, node)

    if target == "aten.bucketize.Tensor":
        _reject_unknown_kwargs(node, kwargs, {"right", "out_int32"})
        values = a(0)
        boundaries = a(1)
        right = bool(_aten_arg(args, kwargs, 2, "right", False))
        return _searchsorted(g, boundaries, values, right, node)

    # ------------------------------------------------------------------
    # 掩码、前缀和与补齐
    # ------------------------------------------------------------------
    if target == "aten.tril.default":
        x = a(0)
        diagonal = int(_aten_arg(args, kwargs, 1, "diagonal", 0))
        return g.tril(x, diagonal=diagonal)

    if target == "aten.triu.default":
        # triu(x, k) = tril(x^T, -k)^T：转置把上下三角互换，不新增算子。
        x = a(0)
        diagonal = int(_aten_arg(args, kwargs, 1, "diagonal", 0))
        rank = x.type.rank
        if rank < 2:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 triu 需要秩 >= 2")
        perm = list(range(rank))
        perm[-1], perm[-2] = perm[-2], perm[-1]
        flipped = g.transpose(x, perm=tuple(perm))
        return g.transpose(g.tril(flipped, diagonal=-diagonal), perm=tuple(perm))

    if target == "aten.cumsum.default":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "dtype"})
        dim = _norm_dim(int(_aten_arg(args, kwargs, 1, "dim", 0)), x.type.rank)
        dtype_arg = _aten_arg(args, kwargs, 2, "dtype", None)
        if dtype_arg is not None:
            x = g.cast(x, dtype=_to_dtype(dtype_arg))
        return g.cumsum(x, axis=dim)

    if target == "aten.cumprod.default":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"dim", "dtype"})
        dim = _norm_dim(int(_aten_arg(args, kwargs, 1, "dim", 0)), x.type.rank)
        dtype_arg = _aten_arg(args, kwargs, 2, "dtype", None)
        if dtype_arg is not None:
            x = g.cast(x, dtype=_to_dtype(dtype_arg))
        return g.cumprod(x, axis=dim)

    if target == "aten.roll.default":
        _reject_unknown_kwargs(node, kwargs, {"shifts", "dims"})
        x = a(0)
        shifts = _aten_arg(args, kwargs, 1, "shifts", None)
        dims = _aten_arg(args, kwargs, 2, "dims", None)
        if shifts is None:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 roll 缺少 shifts")
        shifts = shifts if isinstance(shifts, (list, tuple)) else (shifts,)
        if dims is None:
            # dims=None：先展平成一维滚动，再恢复原形状。两条路径都要求静态形状。
            shape = tuple(x.type.shape)
            if any(not isinstance(d, int) for d in shape):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 roll(dims=None) 含符号维，需要静态形状"
                )
            flat = g.reshape(x, shape=(int(np.prod(shape, dtype=np.int64)),))
            rolled = _roll_along(g, flat, int(shifts[0]), 0)
            return g.reshape(rolled, shape=shape)
        dims = dims if isinstance(dims, (list, tuple)) else (dims,)
        if len(dims) != len(shifts):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 roll 中 shifts 与 dims 长度不一致："
                f"{shifts} 与 {dims}"
            )
        for shift, dim in zip(shifts, dims):
            x = _roll_along(g, x, int(shift), _norm_dim(int(dim), x.type.rank))
        return x

    if target == "aten.pad.default":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"pad", "mode", "value"})
        pad = _aten_arg(args, kwargs, 1, "pad", None)
        mode = str(_aten_arg(args, kwargs, 2, "mode", "constant"))
        value = _aten_arg(args, kwargs, 3, "value", None)
        if not isinstance(pad, (list, tuple)) or len(pad) % 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 pad 参数必须是成对的整数列表，得到 {pad!r}"
            )
        if mode not in ("constant", "reflect", "replicate", "circular"):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 pad mode={mode!r}；"
                "支持 constant / reflect / replicate / circular"
            )
        pairs = [(int(pad[2 * i]), int(pad[2 * i + 1])) for i in range(len(pad) // 2)]
        nonzero_value = mode == "constant" and value is not None and float(value) != 0.0
        fill = None
        if nonzero_value and any(before or after for before, after in pairs):
            # value=0（或全零 pad）仍走 ``pad`` 节点；非零时用标量常量块拼两端，
            # 因为 IR 的 pad 只补零。
            fill = g.constant(
                _constant_fill_value(x.type.dtype, value, node.name),
                dtype=x.type.dtype,
            )
        y = x
        for pair_index, (before, after) in enumerate(pairs):
            if before < 0 or after < 0:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的负 pad（裁剪）={(before, after)}；"
                    "请改用 slice 显式表达裁剪"
                )
            if before == 0 and after == 0:
                continue
            dim = y.type.rank - 1 - pair_index
            if dim < 0:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 pad 指定了比输入秩更多的维度"
                )
            if mode == "constant":
                if fill is None:
                    y = g.pad(y, dim=dim, before=before, after=after)
                else:
                    y = _constant_pad_axis(g, y, dim, before, after, fill, node.name)
            else:
                y = _nonconstant_pad_axis(g, y, dim, before, after, mode, node.name)
        return y

    # ------------------------------------------------------------------
    # 形状与拼接
    # ------------------------------------------------------------------
    if target == "aten.expand_as.default":
        x = a(0)
        other = a(1)
        if not all(isinstance(d, int) for d in other.type.shape):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 expand_as 目标形状含符号维 {other.type.shape}"
            )
        return g.broadcast_to(x, shape=other.type.shape)

    if target == "aten.stack.default":
        items = args[0]
        if not isinstance(items, (list, tuple)) or not items:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 stack 输入不是非空序列")
        values: List[Value] = []
        for item in items:
            value = env.get(getattr(item, "name", None))
            if not isinstance(value, Value):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 stack 含非张量输入 {item!r}"
                )
            values.append(value)
        dim = int(_aten_arg(args, kwargs, 1, "dim", 0))
        rank = values[0].type.rank + 1
        dim = _norm_dim(dim, rank)
        lifted = []
        for value in values:
            shape = list(value.type.shape)
            shape.insert(dim, 1)
            lifted.append(g.reshape(value, shape=tuple(shape)))
        return g.concat(*lifted, axis=dim)

    if target in ("aten.tile.default", "aten.repeat.default"):
        x = a(0)
        reps = _aten_arg(args, kwargs, 1, "dims", None)
        if reps is None:
            reps = _aten_arg(args, kwargs, 1, "repeats", None)
        if not isinstance(reps, (list, tuple)) or not reps:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 需要非空的重复次数序列，得到 {reps!r}"
            )
        reps = tuple(int(r) for r in reps)
        shape = list(x.type.shape)
        if any(not isinstance(d, int) for d in shape):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的输入含符号维 {x.type.shape}，"
                "tile / repeat 需要静态形状"
            )
        if any(r <= 0 for r in reps):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的重复次数必须为正，得到 {reps}"
            )
        # 对齐到相同秩：短的重复序列左侧补 1，短的形状左侧补 1。
        if len(reps) < len(shape):
            reps = (1,) * (len(shape) - len(reps)) + reps
        else:
            shape = [1] * (len(reps) - len(shape)) + shape
        # 先把每维拆成 (1, size)，广播成 (repeat, size)，再合并回去：
        # 广播只在新增的 repeat 轴上复制，展平后正是 tile 的重复语义。
        base = g.reshape(x, shape=tuple(v for s in shape for v in (1, s)))
        expanded = g.broadcast_to(
            base, shape=tuple(v for r, s in zip(reps, shape) for v in (r, s))
        )
        return g.reshape(
            expanded, shape=tuple(r * s for r, s in zip(reps, shape))
        )

    if target in (
        "aten.atleast_1d.default",
        "aten.atleast_2d.default",
        "aten.atleast_3d.default",
    ):
        needed = {
            "aten.atleast_1d.default": 1,
            "aten.atleast_2d.default": 2,
            "aten.atleast_3d.default": 3,
        }[target]
        raw = args[0] if args else kwargs.get("tensors")
        if isinstance(raw, (list, tuple)):
            out = []
            for item in raw:
                value = env.get(getattr(item, "name", None))
                if not isinstance(value, Value):
                    raise UnsupportedOperatorError(
                        f"节点 {node.name} 含非张量输入 {item!r}"
                    )
                out.append(_atleast(g, value, needed))
            return tuple(out)
        return _atleast(g, a(0), needed)

    if target == "aten.hstack.default":
        items = args[0] if args else kwargs.get("tensors")
        if not isinstance(items, (list, tuple)) or not items:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 hstack 输入不是非空序列")
        values: List[Value] = []
        for item in items:
            value = env.get(getattr(item, "name", None))
            if not isinstance(value, Value):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 hstack 含非张量输入 {item!r}"
                )
            values.append(value)
        rank = values[0].type.rank
        if any(v.type.rank != rank for v in values):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 hstack 输入秩不一致："
                f"{[v.type.rank for v in values]}"
            )
        if rank == 0:
            # torch 把 0 维输入当作长度 1 的一维张量。
            values = [g.reshape(v, shape=(1,)) for v in values]
            rank = 1
        return g.concat(*values, axis=0 if rank == 1 else 1)

    if target in ("aten.pixel_shuffle.default", "aten.pixel_unshuffle.default"):
        x = a(0)
        factor = _aten_arg(args, kwargs, 1, "upscale_factor", None)
        if factor is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 缺少 upscale_factor"
            )
        factor = int(factor)
        shape = list(x.type.shape)
        if factor <= 0 or any(not isinstance(d, int) for d in shape):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 需要正的 upscale_factor 与静态形状，"
                f"得到 factor={factor}、shape={x.type.shape}"
            )
        rank = len(shape)
        if rank < 3:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 需要至少 (C, H, W) 三维输入，"
                f"得到 {x.type.shape}"
            )
        lead = rank - 3
        spatial = shape[-2:]
        if target == "aten.pixel_shuffle.default":
            if shape[-3] % (factor * factor):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的通道维 {shape[-3]} 不能被 "
                    f"{factor}² 整除（输入形状 {x.type.shape}）"
                )
            channels = shape[-3] // (factor * factor)
            # (..., C·r², H, W) -> (..., C, r, r, H, W)
            base = shape[:-3] + [channels, factor, factor] + spatial
            perm = (
                tuple(range(lead))
                + (lead, lead + 3, lead + 1, lead + 4, lead + 2)
            )
            out_shape = shape[:-3] + [channels, spatial[0] * factor, spatial[1] * factor]
        else:
            if shape[-2] % factor or shape[-1] % factor:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的空间维 {spatial} 不能被 {factor} 整除"
                )
            channels = shape[-3]
            # (..., C, H, W) -> (..., C, H/r, r, W/r, r)
            base = shape[:-3] + [
                channels,
                spatial[0] // factor,
                factor,
                spatial[1] // factor,
                factor,
            ]
            # 基张量维度：..., C, h, r1, w, r2；展开回通道须按 (C, r1, r2) 顺序。
            perm = tuple(range(lead)) + (
                lead,
                lead + 2,
                lead + 4,
                lead + 1,
                lead + 3,
            )
            out_shape = shape[:-3] + [
                channels * factor * factor,
                spatial[0] // factor,
                spatial[1] // factor,
            ]
        return g.reshape(
            g.transpose(g.reshape(x, shape=tuple(base)), perm=perm),
            shape=tuple(out_shape),
        )

    if target == "aten.channel_shuffle.default":
        x = a(0)
        groups = _aten_arg(args, kwargs, 1, "groups", None)
        if groups is None:
            raise UnsupportedOperatorError(f"节点 {node.name} 缺少 groups")
        groups = int(groups)
        shape = list(x.type.shape)
        if groups <= 0 or len(shape) < 2 or any(not isinstance(d, int) for d in shape):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 需要正的 groups 与静态形状，"
                f"得到 groups={groups}、shape={x.type.shape}"
            )
        channels = shape[1]
        if channels % groups:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的通道维 {channels} 不能被 groups={groups} 整除"
            )
        base = [shape[0], groups, channels // groups] + shape[2:]
        perm = (0, 2, 1) + tuple(range(3, len(base)))
        return g.reshape(
            g.transpose(g.reshape(x, shape=tuple(base)), perm=perm),
            shape=tuple(shape),
        )

    if target == "aten.split_with_sizes.default":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"split_sizes", "dim"})
        sizes = _aten_arg(args, kwargs, 1, "split_sizes", None)
        dim = _norm_dim(int(_aten_arg(args, kwargs, 2, "dim", 0)), x.type.rank)
        if not isinstance(sizes, (list, tuple)) or not sizes:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 split_with_sizes 需要非空的尺寸序列，得到 {sizes!r}"
            )
        total = x.type.shape[dim]
        if not isinstance(total, int):
            raise UnsupportedOperatorError(f"节点 {node.name} 的切分维含符号 {total!r}")
        if sum(int(s) for s in sizes) != total:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 split_with_sizes 尺寸之和 "
                f"{sum(int(s) for s in sizes)} 与第 {dim} 维长度 {total} 不符"
            )
        parts: list = []
        start = 0
        for size in sizes:
            stop = start + int(size)
            parts.append(g.slice(x, dim=dim, start=start, stop=stop))
            start = stop
        return tuple(parts)

    if target == "aten.narrow.default":
        x = a(0)
        dim = _norm_dim(int(n(1)), x.type.rank)
        start = int(n(2))
        length = int(n(3))
        total = x.type.shape[dim]
        if not isinstance(total, int):
            raise UnsupportedOperatorError(f"节点 {node.name} 的 narrow 需要静态维")
        if start < 0:
            start += total
        if start < 0 or length < 0 or start + length > total:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 narrow 区间 [{start}, {start + length}) "
                f"越界（该维长度 {total}）"
            )
        return g.slice(x, dim=dim, start=start, stop=start + length)

    if target == "aten.unbind.int":
        x = a(0)
        dim = _norm_dim(int(_aten_arg(args, kwargs, 1, "dim", 0)), x.type.rank)
        total = x.type.shape[dim]
        if not isinstance(total, int):
            raise UnsupportedOperatorError(f"节点 {node.name} 的 unbind 需要静态维")
        shape = list(x.type.shape)
        shape.pop(dim)
        parts = []
        for index in range(total):
            one = g.slice(x, dim=dim, start=index, stop=index + 1)
            parts.append(g.reshape(one, shape=tuple(shape)))
        return tuple(parts)

    if target == "aten.squeeze.default":
        x = a(0)
        shape = tuple(d for d in x.type.shape if d != 1)
        return g.reshape(x, shape=shape)

    if target == "aten.flatten.default":
        x = a(0)
        start = _norm_dim(int(_aten_arg(args, kwargs, 1, "start_dim", 0)), x.type.rank)
        end = _norm_dim(int(_aten_arg(args, kwargs, 2, "end_dim", -1)), x.type.rank)
        shape = list(x.type.shape)
        merged = 1
        for d in shape[start : end + 1]:
            if not isinstance(d, int):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 flatten 区间含符号维 {d!r}"
                )
            merged *= d
        return g.reshape(x, shape=tuple(shape[:start]) + (merged,) + tuple(shape[end + 1 :]))

    if target == "aten.t.default":
        x = a(0)
        if x.type.rank != 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 t() 要求秩 2，得到秩 {x.type.rank}"
            )
        return g.transpose(x, perm=(1, 0))

    if target == "aten.mm.default":
        return g.matmul(a(0), a(1))

    if target == "aten.mv.default":
        # IR 的 matmul 只接受秩 >= 2：把向量补成 (K,1)，乘完再去掉尾维。
        x, v = a(0), a(1)
        if x.type.rank != 2 or v.type.rank != 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 mv 要求 (M,K) 与 (K,)，"
                f"得到秩 {x.type.rank} 与 {v.type.rank}"
            )
        k = v.type.shape[0]
        column = g.reshape(v, shape=(k, 1))
        return g.reshape(g.matmul(x, column), shape=(x.type.shape[0],))

    if target == "aten.dot.default":
        x, y = a(0), a(1)
        if x.type.rank != 1 or y.type.rank != 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 dot 要求两个秩 1 张量，得到秩 {x.type.rank} 与 {y.type.rank}"
            )
        return g.reduce_sum(g.mul(x, y), axis=(0,), keepdims=False)

    if target == "aten.addmm.default":
        bias, x, y = a(0), a(1), a(2)
        beta = float(_aten_arg(args, kwargs, 3, "beta", 1.0))
        alpha = float(_aten_arg(args, kwargs, 4, "alpha", 1.0))
        product = g.matmul(x, y)
        if alpha != 1.0:
            product = g.mul(product, _const_like(g, product, alpha, node, "alpha"))
        scaled_bias = bias
        if beta != 1.0:
            scaled_bias = g.mul(bias, _const_like(g, bias, beta, node, "beta"))
        return g.add(scaled_bias, product)

    if target in ("aten.addmv.default", "aten.addbmm.default", "aten.baddbmm.default"):
        bias = a(0)
        # 三者的 beta / alpha 位置一致（索引 3、4），差别只在乘积的形状：
        # - addmv:   (N,M) @ (M,)  → (N,)
        # - baddbmm: (B,N,M) @ (B,M,P) 批量 → (B,N,P)
        # - addbmm:  同 baddbmm 但沿 batch 求和 → (N,P)
        if target == "aten.addmv.default":
            mat, vec = a(1), a(2)
            if mat.type.rank != 2 or vec.type.rank != 1:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 addmv 要求 (N,M) 与 (M,)，"
                    f"得到秩 {mat.type.rank} 与 {vec.type.rank}"
                )
            m, n = mat.type.shape[1], mat.type.shape[0]
            if not isinstance(m, int) or not isinstance(n, int):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 addmv 含符号维，reshape 需要静态长度"
                )
            # IR 的 matmul 只接受秩 >= 2：把向量补成 (M,1)，乘完再去掉尾维。
            product = g.reshape(
                g.matmul(mat, g.reshape(vec, shape=(m, 1))), shape=(n,)
            )
        else:
            product = g.matmul(a(1), a(2))
            if target == "aten.addbmm.default":
                product = g.reduce_sum(product, axis=(0,), keepdims=False)
        beta = float(_aten_arg(args, kwargs, 3, "beta", 1.0))
        alpha = float(_aten_arg(args, kwargs, 4, "alpha", 1.0))
        if alpha != 1.0:
            product = g.mul(product, _const_like(g, product, alpha, node, "alpha"))
        if beta == 0.0:
            # beta=0 时 torch 不读 bias（即使其中是 NaN），乘法做不到这一点。
            return product
        if beta != 1.0:
            bias = g.mul(bias, _const_like(g, bias, beta, node, "beta"))
        return g.add(bias, product)

    if target == "aten.outer.default":
        x, y = a(0), a(1)
        if x.type.rank != 1 or y.type.rank != 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 outer 需要两个一维输入，"
                f"得到 {x.type.shape} 与 {y.type.shape}"
            )
        if not isinstance(x.type.shape[0], int) or not isinstance(
            y.type.shape[0], int
        ):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 outer 含符号维，reshape 需要静态长度"
            )
        # 外积就是 (n,1) 与 (1,m) 的广播乘法，不依赖任何新内核。
        return g.mul(
            g.reshape(x, shape=(x.type.shape[0], 1)),
            g.reshape(y, shape=(1, y.type.shape[0])),
        )

    # ------------------------------------------------------------------
    # 常量构造：尺寸与取值都是静态的，落成 ``constant`` 节点（有元素上限）
    # ------------------------------------------------------------------
    if target in ("aten.zeros.default", "aten.ones.default", "aten.full.default"):
        size = n(0)
        if not isinstance(size, (list, tuple)):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 size 不是静态序列：{size!r}"
            )
        shape = tuple(int(d) for d in size)
        dtype_arg = kwargs.get("dtype")
        dtype = _to_dtype(dtype_arg) if dtype_arg is not None else f32
        fill: Any = 0.0 if target == "aten.zeros.default" else 1.0
        if target == "aten.full.default":
            fill = _aten_arg(args, kwargs, 1, "fill_value", None)
            if hasattr(fill, "op") and hasattr(fill, "name"):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 fill_value 是图内值；IR 的常量填充要求静态取值"
                )
        return _constant_node(
            g,
            torch.full(shape, fill, dtype=getattr(torch, _IR_TO_TORCH[dtype.value])),
            f"节点 {node.name} 的常量",
        )

    if target in ("aten.zeros_like.default", "aten.ones_like.default",
                  "aten.full_like.default"):
        x = a(0)
        dtype_arg = kwargs.get("dtype")
        dtype = _to_dtype(dtype_arg) if dtype_arg is not None else x.type.dtype
        fill: Any = 0.0 if target == "aten.zeros_like.default" else 1.0
        if target == "aten.full_like.default":
            fill = _aten_arg(args, kwargs, 1, "fill_value", None)
            if hasattr(fill, "op") and hasattr(fill, "name"):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 fill_value 是图内值；IR 的常量填充要求静态取值"
                )
        if not all(isinstance(d, int) for d in x.type.shape):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的形状含符号维 {x.type.shape}"
            )
        return _constant_node(
            g,
            torch.full(x.type.shape, fill, dtype=getattr(torch, _IR_TO_TORCH[dtype.value])),
            f"节点 {node.name} 的常量",
        )

    if target in ("aten.arange.default", "aten.arange.start", "aten.arange.start_step"):
        if target == "aten.arange.default":
            start, end, step = 0, n(0), 1
        elif target == "aten.arange.start":
            start, end, step = n(0), n(1), 1
        else:
            start, end, step = n(0), n(1), n(2)
        if any(hasattr(v, "name") for v in (start, end, step)):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 arange 边界是图内值；IR 的常量构造要求静态取值"
            )
        if float(step) == 0.0:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 arange step 为 0")
        dtype_arg = kwargs.get("dtype")
        if dtype_arg is None:
            dtype = f32 if any(isinstance(v, float) for v in (start, end, step)) else i32
        else:
            dtype = _to_dtype(dtype_arg)
        return _constant_node(
            g,
            torch.arange(
                start, end, step, dtype=getattr(torch, _IR_TO_TORCH[dtype.value])
            ),
            f"节点 {node.name} 的常量",
        )

    if target == "aten.linspace.default":
        start, end, steps = n(0), n(1), n(2)
        if any(hasattr(v, "name") for v in (start, end, steps)):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 linspace 边界是图内值；IR 的常量构造要求静态取值"
            )
        steps = int(steps)
        if steps < 0:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 linspace steps={steps} 不能为负"
            )
        dtype_arg = kwargs.get("dtype")
        dtype = _to_dtype(dtype_arg) if dtype_arg is not None else f32
        # 端点与步数都是 Python 标量，整条序列在构图期就能算出来，落成常量节点；
        # 这样不引入 arange 之外的任何新原语。
        return _constant_node(
            g,
            torch.linspace(
                start, end, steps, dtype=getattr(torch, _IR_TO_TORCH[dtype.value])
            ),
            f"节点 {node.name} 的常量",
        )

    if target == "aten.scalar_tensor.default":
        value = n(0)
        if hasattr(value, "name"):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 scalar_tensor 取值是图内值；IR 的常量构造要求静态取值"
            )
        dtype_arg = kwargs.get("dtype")
        dtype = _to_dtype(dtype_arg) if dtype_arg is not None else f32
        return _constant_node(
            g,
            torch.tensor(value, dtype=getattr(torch, _IR_TO_TORCH[dtype.value])),
            f"节点 {node.name} 的常量",
        )

    if target == "aten.mean.dim":
        dims = n(1)
        keepdim = bool(n(2)) if len(args) > 2 else False
        return _mean_dim(g, a(0), dims, keepdim)

    if target == "aten.sigmoid.default":
        return g.sigmoid(a(0))

    if target == "aten.gelu.default":
        approximate = kwargs.get("approximate")
        if approximate is None:
            approximate = n(1) if len(args) > 1 else "none"
        approximate = "none" if approximate is None else str(approximate)
        x = a(0)
        if approximate == "tanh":
            return g.gelu(x)
        if approximate != "none":
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 gelu approximate={approximate!r} 不是 tanh / none"
            )
        # 精确式 0.5x(1+erf(x/sqrt(2)))：erf 是 IR 的一元算子，与 tanh 近似
        # 是两条不同的定义，这里按导出属性走精确那条，不做静默替换。
        dtype = x.type.dtype
        half = _scalar(g, 0.5, dtype)
        one = _scalar(g, 1.0, dtype)
        inv_sqrt2 = _scalar(g, 1.0 / math.sqrt(2.0), dtype)
        inner = g.erf(g.mul(x, inv_sqrt2))
        return g.mul(g.mul(half, x), g.add(one, inner))

    if target == "aten.silu.default":
        return g.silu(a(0))

    if target in ("aten.relu.default", "aten.relu_.default"):
        # ``relu_`` 是 inplace 版本。export 出来的图是 SSA 的，后续读者拿到的是
        # 这次调用的返回值，原地写回对它们不可见，因此降级成同一个 ``relu`` 即可。
        return g.relu(a(0))

    def operand(i: int, ref: Value, what: str) -> Value:
        """取第 i 个操作数：图内值原样取，Python 标量折成与 ``ref`` 同 dtype 的常量。

        ``x + 1.5`` / ``x * 2`` 在 FX 图里是 ``aten.add.Tensor`` 的第二个
        参数为 float/int 字面量，而不是提升出来的常量张量——只按「参数一定是
        节点」读会直接 AttributeError。
        """
        raw = args[i] if len(args) > i else None
        if hasattr(raw, "name"):
            return a(i)
        return _const_like(g, ref, raw, node, what)

    def branch(raw, ref: Value, what: str) -> Value:
        """where 的某个分支：图内值原样取，Python 标量折成与另一分支同 dtype。

        与 ``operand`` 的差别是分支本身可能就是标量（``torch.where(c, x, 0.0)``），
        此时 dtype 参照物只能是另一个分支，而不是被选中的那个张量。
        """
        if hasattr(raw, "name"):
            return env[raw.name]
        return _const_like(g, ref, raw, node, what)

    compare_kind = {
        "aten.eq": "eq",
        "aten.ne": "ne",
        "aten.lt": "lt",
        "aten.le": "le",
        "aten.gt": "gt",
        "aten.ge": "ge",
    }.get(target.rsplit(".", 1)[0])

    if compare_kind is not None:
        _reject_unknown_kwargs(node, kwargs, set())
        x = a(0)
        y = operand(1, x, "比较的右操作数")
        if x.type.dtype is not y.type.dtype:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 {compare_kind} 两侧 dtype 不同"
                f"（{x.type.dtype.value} vs {y.type.dtype.value}）；"
                "IR 的比较要求同 dtype，请在模型里显式 cast"
            )
        return getattr(g, compare_kind)(x, y)

    # ------------------------------------------------------------------
    # 逻辑算子：IR 的 logical_* 只接受 bool（与比较算子的产出同一载体）。
    # ``&`` / ``|`` / ``~`` 在 FX 图里是 ``aten.__and__`` 等位运算重载，bool
    # 上的语义与 logical_* 相同；整数位运算 IR 没有对应算子，一并拒绝。
    # ------------------------------------------------------------------
    logical_kind = {
        "aten.logical_and": "logical_and",
        "aten.bitwise_and": "logical_and",
        "aten.__and__": "logical_and",
        "aten.logical_or": "logical_or",
        "aten.bitwise_or": "logical_or",
        "aten.__or__": "logical_or",
    }.get(target.rsplit(".", 1)[0])

    if logical_kind is not None:
        _reject_unknown_kwargs(node, kwargs, set())
        x = a(0)
        y = operand(1, x, "逻辑运算的右操作数")
        for value in (x, y):
            if value.type.dtype is not DType.BOOL:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 {target} 输入 dtype 是 "
                    f"{value.type.dtype.value}；IR 的逻辑 / 位运算只接受 bool"
                    "（浮点请先用 ne(x, 0) 落成 bool，整数位运算没有对应算子）"
                )
        return getattr(g, logical_kind)(x, y)

    if target.rsplit(".", 1)[0] in (
        "aten.logical_not",
        "aten.bitwise_not",
        "aten.__invert__",
    ):
        _reject_unknown_kwargs(node, kwargs, set())
        x = a(0)
        if x.type.dtype is not DType.BOOL:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 {target} 输入 dtype 是 "
                f"{x.type.dtype.value}；IR 的逻辑 / 位运算只接受 bool"
                "（浮点请先用 ne(x, 0) 落成 bool，整数位运算没有对应算子）"
            )
        return g.logical_not(x)

    if target.startswith("aten.where."):
        _reject_unknown_kwargs(node, kwargs, {"condition", "input", "other"})
        cond = t(0, "condition")
        if cond is None:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 where 缺少 condition")
        if cond.type.dtype is not DType.BOOL:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 where 条件 dtype 是 {cond.type.dtype.value}；"
                "IR 的 where 只接受 bool 条件（浮点条件请先显式比较）"
            )
        def raw_branch(index: int, key: str):
            if len(args) > index:
                return args[index]
            return kwargs.get(key)

        raw_x = raw_branch(1, "input")
        raw_y = raw_branch(2, "other")
        if raw_x is None or raw_y is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 where 缺少 input / other 分支"
            )
        # 标量分支的 dtype 参照物只能取另一个（张量）分支。
        if hasattr(raw_x, "name"):
            x = env[raw_x.name]
            y = branch(raw_y, x, "where 的 other 分支")
        else:
            if not hasattr(raw_y, "name"):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 where 两个分支都是 Python 标量，"
                    "推不出 dtype；请把其中一个写成张量"
                )
            y = env[raw_y.name]
            x = _const_like(g, y, raw_x, node, "where 的 input 分支")
        return g.where(cond, x, y)

    if target in (
        "aten.masked_fill.Scalar",
        "aten.masked_fill_.Scalar",
        "aten.masked_fill.Tensor",
        "aten.masked_fill_.Tensor",
    ):
        # masked_fill(x, mask, v) 的语义是"mask 为真的位置填 v"，即
        # where(mask, v, x)。没有独立的 masked_fill 内核：掩码选择本来就是
        # where 的本义，多一个算子只会多一套需要校验的形状规则。
        x = a(0)
        mask = a(1)
        if mask.type.dtype is not DType.BOOL:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 masked_fill 掩码 dtype 是 "
                f"{mask.type.dtype.value}；IR 只接受 bool 掩码"
            )
        value = branch(args[2], x, "masked_fill 的填充值")
        return g.where(mask, value, x)

    if target in ("aten.add.Tensor", "aten.add_.Tensor"):
        # ``add_`` 同理：export 的图是 SSA 的，残差的 ``out += identity`` 只需按
        # ``add`` 求值，原地写回不会漏到别的读者那里。
        _reject_unknown_kwargs(node, kwargs, {"alpha"})
        x = a(0)
        y = operand(1, x, "加数")
        alpha = _aten_arg(args, kwargs, 2, "alpha", 1.0)
        return g.add(x, _mul_alpha(g, y, alpha, node))

    if target == "aten.sub.Tensor":
        _reject_unknown_kwargs(node, kwargs, {"alpha"})
        x = a(0)
        y = operand(1, x, "减数")
        alpha = _aten_arg(args, kwargs, 2, "alpha", 1.0)
        return g.sub(x, _mul_alpha(g, y, alpha, node))

    if target == "aten.mul.Tensor":
        x = a(0)
        return g.mul(x, operand(1, x, "乘数"))

    if target == "aten.div.Tensor":
        x = a(0)
        return g.div(x, operand(1, x, "除数"))

    if target in ("aten.matmul.default", "aten.bmm.default"):
        return g.matmul(a(0), a(1))

    if target == "aten.linear.default":
        x, w = a(0), a(1)
        bias = a(2) if len(args) > 2 and args[2] is not None else None
        y = g.matmul(x, g.transpose(w, perm=(1, 0)))
        return g.add(y, bias) if bias is not None else y

    if target in (
        "aten.conv1d.default",
        "aten.conv2d.default",
        "aten.conv3d.default",
        "aten.convolution.default",
    ):
        return _conv2d(g, node, args, a, n)

    if target == "aten.einsum.default":
        return _einsum(g, node, args, kwargs, env)

    if target == "aten.conv_transpose2d.input":
        # 参数表与 convolution 不同：bias 之后是 stride/padding/output_padding，
        # groups 在 dilation 之前。
        return _conv_transpose2d(
            g, node, args, a,
            stride=n(3) if len(args) > 3 else None,
            padding=n(4) if len(args) > 4 else None,
            dilation=n(7) if len(args) > 7 else None,
            output_padding=(
                _int_pair(n(5), "output_padding")
                if len(args) > 5 and args[5] is not None else (0, 0)
            ),
            groups=int(n(6)) if len(args) > 6 else 1,
        )

    if target in ("aten.max_pool2d.default", "aten.max_pool2d_with_indices.default"):
        return _max_pool2d(g, node, args, a, n, with_indices="with_indices" in target)

    if target in ("aten.adaptive_avg_pool2d.default", "aten._adaptive_avg_pool2d.default"):
        return _adaptive_avg_pool2d(g, node, args, a, n, kwargs)

    if target in ("aten.upsample_nearest2d.vec", "aten.upsample_nearest2d.default"):
        # 只承接"纯最近邻放大"：IR 的 interpolate(mode="nearest") 与 torch 的
        # upsample_nearest2d 是同一口径（输出尺寸 floor(in*scale)，坐标取整）。
        x = a(0)
        size = _aten_arg(args, kwargs, 1, "output_size", None)
        scale = _aten_arg(args, kwargs, 2, "scale_factors", None)
        if (size is None) == (scale is None):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 upsample_nearest2d 必须且只能给 output_size "
                "或 scale_factor 之一"
            )
        if size is not None:
            for dim in size:
                if not isinstance(dim, int):
                    raise UnsupportedOperatorError(
                        f"节点 {node.name} 的 output_size 含非静态值 {dim!r}；"
                        "插值目标尺寸必须静态"
                    )
            return g.interpolate(
                x, size=tuple(int(d) for d in size), mode="nearest"
            )
        return g.interpolate(
            x,
            scale_factor=tuple(float(s) for s in scale),
            mode="nearest",
        )

    if target == "aten.instance_norm.default":
        # InstanceNorm = 每个 (N, C) 样本沿空间维自己做 BN。IR 的 batch_norm
        # 通道维固定为 axis=1，而这里统计的是 (N,C) 组；直接展开成
        # mean / var / 仿射比 reshape 成 (1, N*C, ...) 再拼 weight 更短，
        # 也不依赖 batch_norm 对通道数的静态约束。
        x = t(0, "input")
        weight = t(1, "weight")
        bias = t(2, "bias")
        running_mean = t(3, "running_mean")
        running_var = t(4, "running_var")
        if x is None:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 instance_norm 缺少 input")
        if running_mean is not None or running_var is not None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 instance_norm 带 running stats；IR 只承接"
                "按当前输入统计的 instance norm（use_input_stats=True 且无 running stats）"
            )
        if not bool(_aten_arg(args, kwargs, 5, "use_input_stats", True)):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 instance_norm use_input_stats=False 需要"
                "running stats，IR 不支持"
            )
        if (weight is None) != (bias is None):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 instance_norm 只给了一侧仿射参数；"
                "weight / bias 必须同时给或同时为空"
            )
        if x.type.rank < 3:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 instance_norm 需要至少 3 维（N, C, spatial...），"
                f"得到 {x.type.shape}"
            )
        if not x.type.dtype.is_float:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 instance_norm 需要浮点输入，"
                f"得到 {x.type.dtype.value}"
            )
        eps = float(_aten_arg(args, kwargs, 7, "eps", 1e-5))
        dtype = x.type.dtype
        axes = tuple(range(2, x.type.rank))
        mean = g.reduce_mean(x, axis=axes, keepdims=True)
        centered = g.sub(x, mean)
        var = g.reduce_mean(g.mul(centered, centered), axis=axes, keepdims=True)
        # torch 的 instance norm 用有偏方差（除以 N），与 IR 的 reduce_mean 一致。
        inv = g.div(
            _scalar(g, 1.0, dtype),
            g.sqrt(g.add(var, _scalar(g, eps, dtype))),
        )
        out = g.mul(centered, inv)
        if weight is not None and bias is not None:
            channels = x.type.shape[1]
            if (
                weight.type.rank != 1
                or weight.type.shape[0] != channels
                or bias.type.shape != weight.type.shape
            ):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 instance_norm 仿射参数应为 ({channels},)，"
                    f"得到 weight {weight.type.shape} / bias {bias.type.shape}"
                )
            out = g.add(
                g.mul(out, _channel_reshape(g, weight, x.type.rank)),
                _channel_reshape(g, bias, x.type.rank),
            )
        return out

    if target == "aten.layer_norm.default":
        # eps 是第 5 个**位置**参数（kw-only 只有 None）；只读 kwargs 会让
        # ``layer_norm(x, shape, w, b, 0.1)`` 静默退回 1e-5。
        _reject_unknown_kwargs(
            node, kwargs, {"normalized_shape", "eps", "cudnn_enabled"}
        )
        x = a(0)
        shape_arg = _aten_arg(args, kwargs, 1, "normalized_shape", None)
        if shape_arg is None:
            raise UnsupportedOperatorError(f"节点 {node.name} 的 layer_norm 缺少 normalized_shape")
        normalized_shape = tuple(int(d) for d in shape_arg)
        weight = a(2) if len(args) > 2 and args[2] is not None else None
        bias = a(3) if len(args) > 3 and args[3] is not None else None
        eps = float(_aten_arg(args, kwargs, 4, "eps", 1e-5))
        if weight is None or bias is None:
            raise UnsupportedOperatorError("layer_norm 缺少 weight/bias 的降级规则")
        if len(normalized_shape) != 1:
            raise UnsupportedOperatorError(
                f"暂只支持最后一维的 layer_norm，收到 normalized_shape={normalized_shape}"
            )
        return g.layernorm(x, weight, bias, axes=(-1,), eps=eps)

    if target == "aten.rms_norm.default":
        _reject_unknown_kwargs(node, kwargs, {"normalized_shape", "weight", "eps"})
        x = a(0)
        shape_arg = _aten_arg(args, kwargs, 1, "normalized_shape", None)
        if shape_arg is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 rms_norm 缺少 normalized_shape"
            )
        normalized = tuple(int(d) for d in shape_arg)
        if not normalized or len(normalized) > x.type.rank:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 rms_norm normalized_shape={normalized} "
                f"与输入秩 {x.type.rank} 不匹配"
            )
        axes = tuple(range(x.type.rank - len(normalized), x.type.rank))
        tail = tuple(x.type.shape[axis] for axis in axes)
        if tail != normalized:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 rms_norm normalized_shape={normalized} "
                f"不是输入尾部维 {tail}（符号维请先固定）"
            )
        weight = t(2, "weight")
        if weight is None:
            weight = _scalar(g, 1.0, x.type.dtype)
        eps_arg = _aten_arg(args, kwargs, 3, "eps", None)
        eps = (
            _machine_eps(x.type.dtype, node.name)
            if eps_arg is None
            else float(eps_arg)
        )
        return g.rmsnorm(x, weight, axes=axes, eps=eps)

    if target == "aten.group_norm.default":
        _reject_unknown_kwargs(
            node, kwargs, {"num_groups", "weight", "bias", "eps", "cudnn_enabled"}
        )
        x = a(0)
        if x.type.rank < 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 group_norm 输入至少要有 (N, C) 两维，"
                f"得到 {x.type.shape}"
            )
        channels = x.type.shape[1]
        num_groups = _aten_arg(args, kwargs, 1, "num_groups", None)
        if num_groups is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 group_norm 缺少 num_groups"
            )
        num_groups = int(num_groups)
        if not isinstance(channels, int) or not isinstance(num_groups, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 group_norm 通道维与分组数必须是静态整数，"
                f"得到 C={channels!r} groups={num_groups!r}"
            )
        if num_groups <= 0 or channels % num_groups:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 group_norm 要求 C={channels} 能被 "
                f"num_groups={num_groups} 整除"
            )
        spatial = 1
        for dim_size in x.type.shape[2:]:
            if not isinstance(dim_size, int):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 group_norm 空间维必须静态，"
                    f"得到 {x.type.shape}"
                )
            spatial *= dim_size
        inner = (channels // num_groups) * spatial
        grouped = g.reshape(
            x, shape=(x.type.shape[0], num_groups, inner)
        )
        # 组内 biased 方差（correction=0），与 torch 的 group_norm 一致。
        mean = g.reduce_mean(grouped, axis=2, keepdims=True)
        diff = g.sub(grouped, mean)
        var = g.reduce_mean(g.mul(diff, diff), axis=2, keepdims=True)
        eps = float(_aten_arg(args, kwargs, 4, "eps", 1e-5))
        denom = g.sqrt(g.add(var, _scalar(g, eps, x.type.dtype)))
        out = g.reshape(g.div(diff, denom), shape=tuple(x.type.shape))
        # 仿射参数是 (C,)：先 reshape 成 (1, C, 1, ...) 再与 NCHW 广播。
        for index, key in ((2, "weight"), (3, "bias")):
            param = t(index, key)
            if param is None:
                continue
            param_shape = [1] * x.type.rank
            param_shape[1] = channels
            shaped = g.reshape(param, shape=tuple(param_shape))
            out = g.mul(out, shaped) if key == "weight" else g.add(out, shaped)
        return out

    if target in ("aten.softmax.int", "aten._softmax.default"):
        dim = int(n(1))
        return g.softmax(a(0), axis=dim)

    if target in ("aten.view.default", "aten.reshape.default", "aten._unsafe_view.default"):
        # IR 的 reshape 不收 -1（见 ops.reshape 的约定）：构图期按输入元素数推断
        # 唯一一个未知维，与 torch 的 view/reshape 语义一致；推断不出来就显式拒绝。
        x = a(0)
        raw = args[1] if len(args) > 1 else kwargs.get("shape")
        dims = [int(raw)] if isinstance(raw, int) else [int(d) for d in raw]
        if dims.count(-1) > 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的目标形状 {dims} 含多个 -1；torch 也只允许一个"
            )
        if -1 in dims:
            if not x.type.is_static:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 -1 推断需要静态输入形状，得到 {x.type.shape}"
                )
            total = x.type.numel()
            known = 1
            for d in dims:
                if d != -1:
                    known *= d
            if known <= 0 or total % known:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 -1 推断失败：元素数 {total} 不能被已知维"
                    f"乘积 {known} 整除（目标 {dims}）"
                )
            dims[dims.index(-1)] = total // known
        return g.reshape(x, shape=tuple(dims))

    if target == "aten.repeat_interleave.self_int":
        x = a(0)
        _reject_unknown_kwargs(node, kwargs, {"repeats", "dim", "output_size"})
        repeats = _aten_arg(args, kwargs, 1, "repeats", None)
        if isinstance(repeats, bool) or not isinstance(repeats, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 repeat_interleave 只承接静态整数 repeats，"
                f"得到 {repeats!r}"
            )
        dim_arg = _aten_arg(args, kwargs, 2, "dim", None)
        if dim_arg is None:
            # torch 的 dim=None 是先展平成一维再重复；结果是一维张量。
            if not x.type.is_static:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 repeat_interleave(dim=None) 需要静态形状，"
                    f"得到 {x.type.shape}"
                )
            x = g.reshape(x, shape=(x.type.numel(),))
            return g.repeat_interleave(x, repeats=repeats, axis=0)
        dim = _norm_dim(int(dim_arg), x.type.rank)
        return g.repeat_interleave(x, repeats=repeats, axis=dim)

    if target == "aten.flatten.using_ints":
        # CNN 的展平：把 [start, end] 区间合并成一维。IR 的 reshape 需要静态形状，
        # 所以符号维落在这个区间里时明确拒绝，而不是猜一个。
        x = a(0)
        rank = x.type.rank
        start = _norm_dim(int(n(1)) if len(args) > 1 else 0, rank)
        end = _norm_dim(int(n(2)) if len(args) > 2 else -1, rank)
        shape = list(x.type.shape)
        merged = 1
        for d in shape[start : end + 1]:
            if not isinstance(d, int):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 flatten 区间含符号维 {d!r}，IR 的 reshape 需要静态形状"
                )
            merged *= d
        return g.reshape(x, shape=tuple(shape[:start]) + (merged,) + tuple(shape[end + 1 :]))

    if target == "aten.expand.default":
        x = a(0)
        target_shape = [int(d) for d in n(1)]
        src = list(x.type.shape)
        if len(target_shape) < len(src):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 expand 目标秩 {len(target_shape)} 小于输入秩 {len(src)}"
            )
        out: List[int] = []
        for i, dim in enumerate(target_shape):
            origin = i - (len(target_shape) - len(src))
            if dim == -1:
                if origin < 0:
                    raise UnsupportedOperatorError(
                        f"节点 {node.name} 的 expand 在新增维上使用 -1"
                    )
                size = src[origin]
                if not isinstance(size, int):
                    raise UnsupportedOperatorError(
                        f"节点 {node.name} 的 expand 对应维含符号 {size!r}"
                    )
                out.append(size)
            else:
                out.append(dim)
        return g.broadcast_to(x, shape=tuple(out))

    if target == "aten.unsqueeze.default":
        x = a(0)
        rank = x.type.rank + 1
        dim = _norm_dim(int(n(1)), rank)
        shape = list(x.type.shape)
        shape.insert(dim, 1)
        return g.reshape(x, shape=tuple(shape))

    if target == "aten.squeeze.dim":
        x = a(0)
        dim = _norm_dim(int(n(1)), x.type.rank)
        shape = list(x.type.shape)
        if shape[dim] == 1:
            shape.pop(dim)
        return g.reshape(x, shape=tuple(shape))

    if target == "aten.select.int":
        x = a(0)
        dim = _norm_dim(int(n(1)), x.type.rank)
        size = x.type.shape[dim]
        if not isinstance(size, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 select 需要静态维，第 {dim} 维为 {size!r}"
            )
        index = int(n(2))
        if index < 0:
            index += size
        if not 0 <= index < size:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 select 下标 {index} 越界（该维长度 {size}）"
            )
        one = g.slice(x, dim=dim, start=index, stop=index + 1)
        shape = list(x.type.shape)
        shape.pop(dim)
        return g.reshape(one, shape=tuple(shape))

    if target == "aten.slice.Tensor":
        x = a(0)
        dim = _norm_dim(int(n(1)), x.type.rank)
        size = x.type.shape[dim]
        if not isinstance(size, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 slice 需要静态维，第 {dim} 维为 {size!r}"
            )
        step = int(n(4)) if len(args) > 4 and args[4] is not None else 1
        if step != 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 slice step={step}，IR 的 slice 只支持 step=1"
            )
        start = int(n(2)) if len(args) > 2 and args[2] is not None else 0
        if start < 0:
            start += size
        start = max(0, min(start, size))
        end = n(3) if len(args) > 3 and args[3] is not None else size
        end = int(end)
        if end < 0:
            end += size
        end = max(0, min(end, size))
        if end <= start:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 slice 区间为空 [{start}, {end})，IR 不支持零长维"
            )
        return g.slice(x, dim=dim, start=start, stop=end)

    if target == "aten.scaled_dot_product_attention.default":
        # ``scale`` 与 ``enable_gqa`` 是 kw-only（schema 里在 ``*`` 之后），
        # 按 ``args[6]`` / ``args[7]`` 读永远读不到：用户显式传的 scale 会被
        # 静默换成 1/sqrt(D)，``enable_gqa=True`` 的拒绝分支也永远不会触发。
        _reject_unknown_kwargs(
            node,
            kwargs,
            {"attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"},
        )
        q, k, v = a(0), a(1), a(2)
        mask = t(3, "attn_mask")
        dropout = float(_aten_arg(args, kwargs, 4, "dropout_p", 0.0))
        is_causal = bool(_aten_arg(args, kwargs, 5, "is_causal", False))
        scale = _aten_arg(args, kwargs, 6, "scale", None)
        gqa = bool(_aten_arg(args, kwargs, 7, "enable_gqa", False))
        if gqa:
            raise UnsupportedOperatorError(f"节点 {node.name} 使用了 enable_gqa，IR 暂不支持")
        if dropout != 0.0:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 attention dropout={dropout}，导入要求确定性"
            )
        if is_causal:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 使用 is_causal=True；IR 需要显式 mask，"
                "请在建模侧物化 causal mask 后再导出"
            )
        if scale is None:
            head_dim = q.type.shape[-1]
            if not isinstance(head_dim, int):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 attention 头维含符号 {head_dim!r}"
                )
            scale = 1.0 / math.sqrt(head_dim)
        elif not isinstance(scale, (int, float, np.integer, np.floating)):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 attention scale={scale!r} 不是 Python 标量；"
                "运行期标量需要先变成 IR 输入"
            )
        inputs = [q, k, v] + ([mask] if mask is not None else [])
        return g.add_node(
            "attention", inputs, {"scale": float(scale), "dropout": 0.0, "seed": 0}
        )

    if target == "aten.permute.default":
        perm = tuple(int(d) for d in n(1))
        return g.transpose(a(0), perm=perm)

    if target == "aten.transpose.int":
        x = a(0)
        d0, d1 = int(n(1)), int(n(2))
        rank = x.type.rank
        d0, d1 = _norm_dim(d0, rank), _norm_dim(d1, rank)
        perm = list(range(rank))
        perm[d0], perm[d1] = perm[d1], perm[d0]
        return g.transpose(x, perm=tuple(perm))

    if target in ("aten.movedim.int", "aten.movedim.intlist", "aten.moveaxis.int"):
        x = a(0)
        source = _aten_arg(args, kwargs, 1, "source", None)
        destination = _aten_arg(args, kwargs, 2, "destination", None)
        if source is None or destination is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 movedim 缺少 source / destination"
            )
        source = source if isinstance(source, (list, tuple)) else (source,)
        destination = (
            destination if isinstance(destination, (list, tuple)) else (destination,)
        )
        if len(source) != len(destination):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 movedim 两侧维数不一致："
                f"{source} 与 {destination}"
            )
        rank = x.type.rank
        source = tuple(_norm_dim(int(d), rank) for d in source)
        destination = tuple(_norm_dim(int(d), rank) for d in destination)
        if len(set(source)) != len(source) or len(set(destination)) != len(destination):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 movedim 有重复维：{source} -> {destination}"
            )
        order = [d for d in range(rank) if d not in source]
        # 目标位置按升序插入：前面的移动不会改变后面目标位置的语义。
        for src, dst in sorted(zip(source, destination), key=lambda pair: pair[1]):
            order.insert(dst, src)
        return g.transpose(x, perm=tuple(order))

    if target == "aten.flip.default":
        # IR 的 flip 只翻转单个轴；aten.flip 接受 dims 列表，逐轴应用即可
        # （各轴翻转互不影响，重复轴翻两次等价于不翻）。
        x = a(0)
        dims = _aten_arg(args, kwargs, 1, "dims", None)
        if dims is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 flip 需要显式 dims"
            )
        order = dims if isinstance(dims, (list, tuple)) else (dims,)
        result = x
        for d in order:
            result = g.flip(result, axis=_norm_dim(int(d), x.type.rank))
        return result

    if target == "aten.fliplr.default":
        x = a(0)
        if x.type.rank < 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 fliplr 需要秩 >= 2，得到 {x.type.rank}"
            )
        return g.flip(x, axis=1)

    if target == "aten.flipud.default":
        x = a(0)
        if x.type.rank < 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 flipud 需要秩 >= 1"
            )
        return g.flip(x, axis=0)

    if target == "aten.rot90.default":
        x = a(0)
        rank = x.type.rank
        turns = int(_aten_arg(args, kwargs, 1, "k", 1)) % 4
        dims = _aten_arg(args, kwargs, 2, "dims", [0, 1])
        dims = tuple(int(d) for d in dims)
        if len(dims) != 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 rot90 dims={dims} 必须是两个维"
            )
        d1, d2 = _norm_dim(dims[0], rank), _norm_dim(dims[1], rank)
        if d1 == d2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 rot90 两个维相同（{d1}）"
            )
        if turns == 0:
            return x
        swapped = list(range(rank))
        swapped[d1], swapped[d2] = swapped[d2], swapped[d1]
        if turns == 2:
            return g.flip(g.flip(x, axis=d1), axis=d2)
        if turns == 1:
            # 逆时针 90°：先交换两维，再翻转第一个维。
            return g.flip(g.transpose(x, perm=tuple(swapped)), axis=d1)
        # turns == 3：先翻转第一个维，再交换两维。
        return g.transpose(g.flip(x, axis=d1), perm=tuple(swapped))

    if target == "aten.unfold.default":
        x = a(0)
        dim = int(_aten_arg(args, kwargs, 1, "dimension", 0))
        size = int(_aten_arg(args, kwargs, 2, "size", 1))
        step = int(_aten_arg(args, kwargs, 3, "step", 1))
        return _unfold_dim(g, x, dim, size, step, node.name)

    if target == "aten.diagonal.default":
        x = a(0)
        offset = int(_aten_arg(args, kwargs, 1, "offset", 0))
        dim1 = int(_aten_arg(args, kwargs, 2, "dim1", 0))
        dim2 = int(_aten_arg(args, kwargs, 3, "dim2", 1))
        return _diagonal_view(g, x, offset, dim1, dim2, node.name)

    if target == "aten.diag_embed.default":
        x = a(0)
        offset = int(_aten_arg(args, kwargs, 1, "offset", 0))
        dim1 = int(_aten_arg(args, kwargs, 2, "dim1", -2))
        dim2 = int(_aten_arg(args, kwargs, 3, "dim2", -1))
        out_rank = x.type.rank + 1
        if (_norm_dim(dim1, out_rank), _norm_dim(dim2, out_rank)) != (
            x.type.rank - 1,
            x.type.rank,
        ):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 diag_embed dim1={dim1} / dim2={dim2} "
                "不在输出最后两维；其余位置需要先转置，暂不支持"
            )
        return _diag_embed(g, x, offset, node.name)

    if target == "aten.diag.default":
        x = a(0)
        offset = int(_aten_arg(args, kwargs, 1, "diagonal", 0))
        if x.type.rank == 1:
            return _diag_embed(g, x, offset, node.name)
        if x.type.rank == 2:
            return _diagonal_view(g, x, offset, 0, 1, node.name)
        raise UnsupportedOperatorError(
            f"节点 {node.name} 的 diag 只接受 1 维或 2 维输入，得到 {x.type.rank} 维"
        )

    if target == "aten.trace.default":
        x = a(0)
        if x.type.rank != 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 trace 需要 2 维输入，得到 {x.type.rank} 维"
            )
        rows, cols = x.type.shape
        if rows != cols:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 trace 需要方阵，得到 {rows}x{cols}"
            )
        diagonal = _diagonal_view(g, x, 0, 0, 1, node.name)
        return g.reduce_sum(diagonal, axis=(0,), keepdims=False)

    if target == "aten.meshgrid.indexing":
        items = args[0] if args else None
        if items is None:
            items = kwargs.get("tensors")
        if not isinstance(items, (list, tuple)) or len(items) < 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 meshgrid 需要至少两个输入"
            )
        indexing = kwargs.get("indexing", "ij")
        if indexing not in ("ij", "xy"):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 meshgrid indexing={indexing!r} 只支持 ij / xy"
            )
        values = [env.get(getattr(item, "name", None)) for item in items]
        for value in values:
            if not isinstance(value, Value) or value.type.rank != 1:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 meshgrid 只接受一维张量输入"
                )
        sizes = tuple(v.type.shape[0] for v in values)
        if not all(isinstance(s, int) for s in sizes):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 meshgrid 输入长度 {sizes} 含符号维；"
                "输出形状需要静态量"
            )
        if indexing == "xy":
            out_shape = (sizes[1], sizes[0]) + sizes[2:]
        else:
            out_shape = sizes
        outs = []
        for i, value in enumerate(values):
            position = (1 - i) if (indexing == "xy" and i < 2) else i
            shape = [1] * len(values)
            shape[position] = sizes[i]
            outs.append(
                g.broadcast_to(g.reshape(value, shape=tuple(shape)), shape=out_shape)
            )
        return tuple(outs)

    if target == "aten.take_along_dim.default":
        x, indices = a(0), a(1)
        dim = _aten_arg(args, kwargs, 2, "dim", None)
        if dim is None:
            total = 1
            for size in x.type.shape:
                if not isinstance(size, int):
                    raise UnsupportedOperatorError(
                        f"节点 {node.name} 的 take_along_dim dim=None 落在符号维 "
                        f"{size!r} 上；展平长度需要静态量"
                    )
                total *= size
            count = 1
            for size in indices.type.shape:
                if not isinstance(size, int):
                    raise UnsupportedOperatorError(
                        f"节点 {node.name} 的 take_along_dim 下标落在符号维 "
                        f"{size!r} 上；展平长度需要静态量"
                    )
                count *= size
            return g.gather(
                g.reshape(x, shape=(total,)), g.reshape(indices, shape=(count,)), dim=0
            )
        d = _norm_dim(int(dim), x.type.rank)
        if x.type.rank != indices.type.rank:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 take_along_dim 两侧秩不同："
                f"{x.type.rank} 与 {indices.type.rank}"
            )
        # torch 要求 indices 在除 dim 以外的每一维与输入等长；不满足时 eager
        # 本身就会报错，这里保持一致而不是悄悄裁剪。
        for axis in range(x.type.rank):
            if axis == d:
                continue
            xs, isz = x.type.shape[axis], indices.type.shape[axis]
            if xs != isz:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 take_along_dim 在第 {axis} 维上 "
                    f"indices={isz} 与输入 {xs} 不等长"
                )
        return g.gather(x, indices, dim=d)

    if target == "aten.inner.default":
        left, right = a(0), a(1)
        if left.type.rank < 1 or right.type.rank < 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 inner 需要两侧都至少 1 维"
            )
        inner_size = left.type.shape[-1]
        if inner_size != right.type.shape[-1]:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 inner 最后一维不等长："
                f"{inner_size} 与 {right.type.shape[-1]}"
            )
        if not isinstance(inner_size, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 inner 最后一维是符号维；reshape 需要静态量"
            )
        left_shape = left.type.shape[:-1] + (1,) * (right.type.rank - 1) + (
            inner_size,
        )
        right_shape = (1,) * (left.type.rank - 1) + right.type.shape[:-1] + (
            inner_size,
        )
        product = g.mul(
            g.reshape(left, shape=left_shape),
            g.reshape(right, shape=right_shape),
        )
        return g.reduce_sum(product, axis=(len(left_shape) - 1,), keepdims=False)

    if target == "aten.vdot.default":
        left, right = a(0), a(1)
        sizes = []
        for value in (left, right):
            total = 1
            for size in value.type.shape:
                if not isinstance(size, int):
                    raise UnsupportedOperatorError(
                        f"节点 {node.name} 的 vdot 落在符号维 {size!r} 上；"
                        "展平长度需要静态量"
                    )
                total *= size
            sizes.append(total)
        if sizes[0] != sizes[1]:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 vdot 元素数不同：{sizes[0]} 与 {sizes[1]}"
            )
        return g.reduce_sum(
            g.mul(
                g.reshape(left, shape=(sizes[0],)),
                g.reshape(right, shape=(sizes[1],)),
            ),
            axis=(0,),
            keepdims=False,
        )

    if target == "aten.tensordot.default":
        left, right = a(0), a(1)
        dims_left = _aten_arg(args, kwargs, 2, "dims_a", None)
        dims_right = _aten_arg(args, kwargs, 3, "dims_b", None)
        if dims_left is None or dims_right is None:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 tensordot 缺少收缩维列表"
            )
        dims_left = list(dims_left)
        dims_right = list(dims_right)
        if len(dims_left) != len(dims_right):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 tensordot 两侧收缩维数量不同："
                f"{dims_left} 与 {dims_right}"
            )
        l_dims = [_norm_dim(int(d), left.type.rank) for d in dims_left]
        r_dims = [_norm_dim(int(d), right.type.rank) for d in dims_right]
        contraction = 1
        for l, r in zip(l_dims, r_dims):
            ls, rs = left.type.shape[l], right.type.shape[r]
            if ls != rs:
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 tensordot 收缩维长度不同：{ls} 与 {rs}"
                )
            if not isinstance(ls, int):
                raise UnsupportedOperatorError(
                    f"节点 {node.name} 的 tensordot 收缩维含符号维 {ls!r}；"
                    "reshape 需要静态量"
                )
            contraction *= ls
        l_perm = [i for i in range(left.type.rank) if i not in l_dims] + l_dims
        r_perm = r_dims + [i for i in range(right.type.rank) if i not in r_dims]
        l_shape = tuple(left.type.shape[i] for i in l_perm)
        r_shape = tuple(right.type.shape[i] for i in r_perm)
        outer = l_shape[: len(l_shape) - len(l_dims)]
        outer_right = r_shape[len(r_dims):]
        if not all(isinstance(s, int) for s in outer + outer_right):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 tensordot 外层维含符号维；reshape 需要静态量"
            )
        l_flat = g.reshape(
            left if l_perm == list(range(left.type.rank)) else g.transpose(left, perm=tuple(l_perm)),
            shape=(int(np.prod(outer)) if outer else 1, contraction),
        )
        r_flat = g.reshape(
            right if r_perm == list(range(right.type.rank)) else g.transpose(right, perm=tuple(r_perm)),
            shape=(contraction, int(np.prod(outer_right)) if outer_right else 1),
        )
        product = g.matmul(l_flat, r_flat)
        return g.reshape(product, shape=outer + outer_right)

    if target == "aten.dist.default":
        x = a(0)
        y = a(1)
        if tuple(x.type.shape) != tuple(y.type.shape):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 dist 要求两个输入同形状，"
                f"得到 {x.type.shape} 与 {y.type.shape}"
            )
        if x.type.rank < 1:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 dist 需要至少 1 维输入"
            )
        p = _aten_arg(args, kwargs, 2, "p", 2.0)
        return _vector_norm(
            g, g.sub(x, y), p, tuple(range(x.type.rank)), False, node
        )

    if target == "aten.pdist.default":
        x = a(0)
        p = _aten_arg(args, kwargs, 1, "p", 2.0)
        if x.type.rank != 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 pdist 需要 2 维输入，得到 {x.type.rank} 维"
            )
        count, width = x.type.shape
        if not isinstance(count, int) or not isinstance(width, int):
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 pdist 形状 {(count, width)} 含符号维；"
                "上三角下标要在构图期算出来"
            )
        if count < 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 pdist 只有 {count} 行；IR 的常量下标不支持零长度输出"
            )
        left = g.reshape(x, shape=(count, 1, width))
        right = g.reshape(x, shape=(1, count, width))
        distance = _minkowski_lastdim(
            g, g.abs(g.sub(left, right)), p, node, "pdist"
        )
        flat = g.reshape(distance, shape=(1, count * count))
        data = [
            i * count + j for i in range(count) for j in range(i + 1, count)
        ]
        picked = g.gather(
            flat,
            g.constant(data=data, dtype=i32, shape=(1, len(data))),
            dim=1,
        )
        return g.reshape(picked, shape=(len(data),))

    if target == "aten.renorm.default":
        x = a(0)
        p = _aten_arg(args, kwargs, 1, "p", 2)
        dim = int(_aten_arg(args, kwargs, 2, "dim", 0))
        maxnorm = float(_aten_arg(args, kwargs, 3, "maxnorm", 1.0))
        if x.type.rank < 2:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 renorm 需要秩 >= 2，得到 {x.type.rank}"
            )
        if maxnorm < 0:
            raise UnsupportedOperatorError(
                f"节点 {node.name} 的 renorm maxnorm={maxnorm} 不能为负"
            )
        d = _norm_dim(dim, x.type.rank)
        # 语义以 torch 的分解规则为准（aten::renorm 的 norm 沿**除 dim 以外**
        # 的所有维求，每个沿 dim 的纤维共用一个缩放因子），而不是文档里那句
        # 容易读反的 "sub-tensor along dim"。只有范数超过 maxnorm 时才收缩。
        axes = tuple(i for i in range(x.type.rank) if i != d)
        norm = _vector_norm(g, x, p, axes, True, node)
        upper = _scalar(g, maxnorm, x.type.dtype)
        factor = g.where(
            g.gt(norm, upper),
            g.div(upper, g.add(norm, _scalar(g, 1e-7, x.type.dtype))),
            _scalar(g, 1.0, x.type.dtype),
        )
        return g.mul(x, factor)

    raise UnsupportedOperatorError(
        f"未支持的 aten 算子: {target}（节点 {node.name}）。"
        "请在这里补降级规则，而不是让上层静默跳过。"
    )
