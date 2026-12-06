"""图级前向模式自动微分（``jvp``）。

与 ``backward`` 的关系
----------------------
``backward`` 是反向模式：一次反向拿到"所有输入对一个标量输出"的梯度，代价是
必须先把输出缩成标量。``jvp`` 是前向模式：给定输入切向量 ``v``，直接算出
``J·v``，对"输入少、输出多"或"要沿某个方向求导"的场景更自然，也是 JAX
``jvp`` 的对应物。

实现方式与 ``vmap`` 一致：**不新增执行机制**，只把原图重建成一张"同时输出
原值与切向量"的普通图。原图的每个节点原样重放（切向量要用到前向值），再按
算子规则追加切向量节点。图仍然是同一套 PORTABLE IR，任何后端都能执行。

规则为什么不能从 VJP 复用
-------------------------
逐元素一元算子的雅可比是对角阵，JVP 与 VJP 确实同形（都是 ``f'(x)·v``），
但二元的 JVP 是 ``∂f/∂a·va + ∂f/∂b·vb``，而 VJP 是 ``g·∂f/∂a``——把 ``g``
换成 ``v`` 会得到 ``v·∂f/∂a``，既不是 ``va`` 也不是两者之和。线性算子更直接：
JVP 是 ``A·v``、VJP 是 ``Aᵀ·g``。所以这里单独维护一张规则表，按算子类别写。

v1 支持面（显式，其余一律 ``JvpError``）
-----------------------------------------
- 线性：``reshape`` / ``transpose`` / ``slice`` / ``pad`` / ``flip`` /
  ``roll`` / ``tril`` / ``broadcast_to``（切向量过同一个算子）；
- ``cast``（切向量 cast 到同一目标 dtype）；
- ``embedding``（只对 table 线性，ids 是离散的）；
- ``matmul``（``va @ b + a @ vb``）；
- 一元：``exp`` / ``log`` / ``sqrt`` / ``tanh`` / ``sigmoid`` / ``relu`` /
  ``abs`` / ``neg``；
- 二元：``add`` / ``sub`` / ``mul`` / ``div``；
- ``reduce_sum`` / ``reduce_mean`` / ``softmax``；
- ``concat``（要求所有输入都带切向量；否则显式拒绝，而不是偷偷补零）。

``concat`` 补零需要"按输入形状造零"，那会引入一个前向图里不存在的常量；v1
选择拒绝，调用方可以显式给它一个零切向量。``softmax`` 的可选 scale 输入同理：
它带切向量时拒绝，而不是给出一个只对主输入成立的近似。

输出
----
返回的图同时输出每个原输出与切向量，切向量命名 ``d<别名>``；没有切向量的
输出（不依赖任何被求导的输入）只输出原值。
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

from .graph import Graph, Node, Value

__all__ = ["jvp", "JvpError"]


class JvpError(RuntimeError):
    """``jvp`` 无法变换这张图（不支持的算子 / 缺少切向量 / 不支持的形态）。"""


def _const(g: Graph, value: float, dtype) -> Value:
    return g.constant(value=float(value), dtype=dtype, shape=())


# --------------------------------------------------------------------------
# 规则
# --------------------------------------------------------------------------


def _linear(g: Graph, node: Node, primals, vts, out):
    """切向量过同一个算子（算子对输入线性）。"""
    vt = vts[0]
    if vt is None:
        return None
    return g.add_node(node.op.name, [vt], dict(node.attrs))


def _concat(g: Graph, node: Node, primals, vts, out):
    if any(vt is None for vt in vts):
        raise JvpError(
            "jvp 的 concat 要求每个输入都带切向量：缺的那一项需要"
            "「按输入形状造零」，而零张量是前向图里不存在的新常量"
        )
    return g.add_node("concat", list(vts), dict(node.attrs))


def _embedding(g: Graph, node: Node, primals, vts, out):
    table_vt = vts[0]
    if table_vt is None:
        return None
    ids = primals[node.inputs[1].id]
    return g.add_node("embedding", [table_vt, ids], dict(node.attrs))


def _matmul(g: Graph, node: Node, primals, vts, out):
    a = primals[node.inputs[0].id]
    b = primals[node.inputs[1].id]
    va, vb = vts
    parts = []
    if va is not None:
        parts.append(g.add_node("matmul", [va, b], {}))
    if vb is not None:
        parts.append(g.add_node("matmul", [a, vb], {}))
    if not parts:
        return None
    acc = parts[0]
    for term in parts[1:]:
        acc = g.add_node("add", [acc, term])
    return acc


def _binary_add(g, node, primals, vts, out):
    va, vb = vts
    if va is not None and vb is not None:
        return g.add_node("add", [va, vb])
    return va if va is not None else vb


def _binary_sub(g, node, primals, vts, out):
    va, vb = vts
    if va is not None and vb is not None:
        return g.add_node("sub", [va, vb])
    if va is not None:
        return va
    zero = _const(g, 0.0, vb.type.dtype)
    return g.add_node("sub", [zero, vb])


def _binary_mul(g, node, primals, vts, out):
    a = primals[node.inputs[0].id]
    b = primals[node.inputs[1].id]
    va, vb = vts
    parts = []
    if va is not None:
        parts.append(g.add_node("mul", [va, b]))
    if vb is not None:
        parts.append(g.add_node("mul", [a, vb]))
    if not parts:
        return None
    acc = parts[0]
    for term in parts[1:]:
        acc = g.add_node("add", [acc, term])
    return acc


def _binary_div(g, node, primals, vts, out):
    a = primals[node.inputs[0].id]
    b = primals[node.inputs[1].id]
    va, vb = vts
    parts = []
    if va is not None:
        parts.append(g.add_node("div", [va, b]))
    if vb is not None:
        num = g.add_node("mul", [a, vb])
        den = g.add_node("mul", [b, b])
        parts.append(g.add_node("sub", [_const(g, 0.0, a.type.dtype), g.add_node("div", [num, den])]))
    if not parts:
        return None
    acc = parts[0]
    for term in parts[1:]:
        acc = g.add_node("add", [acc, term])
    return acc


def _unary_rule(name: str):
    def rule(g, node, primals, vts, out):
        vt = vts[0]
        if vt is None:
            return None
        x = primals[node.inputs[0].id]
        dtype = x.type.dtype
        one = _const(g, 1.0, dtype)
        zero = _const(g, 0.0, dtype)
        if name == "exp":
            deriv = g.add_node("exp", [x])
        elif name == "log":
            deriv = g.add_node("div", [one, x])
        elif name == "sqrt":
            two = _const(g, 2.0, dtype)
            deriv = g.add_node("div", [one, g.add_node("mul", [two, g.add_node("sqrt", [x])])])
        elif name == "tanh":
            t = g.add_node("tanh", [x])
            deriv = g.add_node("sub", [one, g.add_node("mul", [t, t])])
        elif name == "sigmoid":
            s = g.add_node("sigmoid", [x])
            deriv = g.add_node("mul", [s, g.add_node("sub", [one, s])])
        elif name == "relu":
            deriv = g.where(g.gt(x, zero), one, zero)
        elif name == "abs":
            neg_one = g.add_node("sub", [zero, one])
            deriv = g.where(g.gt(x, zero), one, g.where(g.lt(x, zero), neg_one, zero))
        elif name == "neg":
            return g.add_node("sub", [zero, vt])
        else:  # pragma: no cover - 表与分支同步维护
            raise JvpError(f"jvp 没有 {name!r} 的导数规则")
        return g.add_node("mul", [vt, deriv])

    return rule


def _reduce(g, node, primals, vts, out):
    vt = vts[0]
    if vt is None:
        return None
    return g.add_node(node.op.name, [vt], dict(node.attrs))


def _softmax(g, node, primals, vts, out):
    vt = vts[0]
    if vt is None:
        return None
    if any(v is not None for v in vts[1:]):
        raise JvpError(
            "jvp 的 softmax 只支持对主输入求导：scale 输入带切向量时请先拆图"
        )
    axis = node.attrs.get("axis", -1)
    y = out
    inner = g.add_node(
        "reduce_sum", [g.add_node("mul", [y, vt])], {"axis": axis, "keepdims": True}
    )
    return g.add_node("mul", [y, g.add_node("sub", [vt, inner])])


_RULES = {
    "reshape": _linear,
    "transpose": _linear,
    "slice": _linear,
    "pad": _linear,
    "flip": _linear,
    "roll": _linear,
    "tril": _linear,
    "broadcast_to": _linear,
    "cast": _linear,
    "concat": _concat,
    "embedding": _embedding,
    "matmul": _matmul,
    "add": _binary_add,
    "sub": _binary_sub,
    "mul": _binary_mul,
    "div": _binary_div,
    "exp": _unary_rule("exp"),
    "log": _unary_rule("log"),
    "sqrt": _unary_rule("sqrt"),
    "tanh": _unary_rule("tanh"),
    "sigmoid": _unary_rule("sigmoid"),
    "relu": _unary_rule("relu"),
    "abs": _unary_rule("abs"),
    "neg": _unary_rule("neg"),
    "reduce_sum": _reduce,
    "reduce_mean": _reduce,
    "softmax": _softmax,
}


def jvp(
    graph: Graph,
    tangents: Optional[Mapping[str, str]] = None,
    *,
    name: Optional[str] = None,
) -> Graph:
    """返回 ``graph`` 的前向模式图（同时输出原值与切向量）。

    ``tangents``：输入名 -> 切向量输入名。没有列出的输入视为切向量为零
    （不参与求导）。切向量输入是**新图的输入**，执行时与原输入一起喂入，
    形状 / dtype 必须与原输入一致（由类型声明强制）。

    新图输出：每个原输出（别名不变）+ 对应切向量（别名 ``d<别名>``）；输出若
    不依赖任何带切向量的输入，则只有原值，没有 ``d`` 项。
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"jvp 需要 Graph，得到 {type(graph).__name__}")
    tangents = dict(tangents or {})
    names = {v.name for v in graph.inputs}
    unknown = set(tangents) - names
    if unknown:
        raise KeyError(f"tangents 里有图输入中不存在的名字: {sorted(unknown)}")

    new = Graph(name or f"{graph.name}_jvp")
    primals: Dict[int, Value] = {}
    tans: Dict[int, Optional[Value]] = {}
    for v in graph.inputs:
        primals[v.id] = new.input(v.name, v.type)
        tname = tangents.get(v.name)
        tans[v.id] = None if tname is None else new.input(tname, v.type)

    for node in graph.nodes:
        args = [primals[a.id] for a in node.inputs]
        out = new.add_node(node.op.name, args, dict(node.attrs), name=node.output.name)
        primals[node.output.id] = out
        vts = [tans[a.id] for a in node.inputs]
        if all(vt is None for vt in vts):
            tans[node.output.id] = None
            continue
        rule = _RULES.get(node.op.name)
        if rule is None:
            raise JvpError(
                f"jvp 不支持算子 {node.op.name!r}（节点 %{node.output.name}）："
                "v1 的支持面见 ir/jvp.py 的模块说明；其余算子显式拒绝而不是近似"
            )
        tans[node.output.id] = rule(new, node, primals, vts, out)

    for value, alias in zip(graph.outputs, graph.output_names):
        new.output(primals[value.id], alias)
        vt = tans[value.id]
        if vt is not None:
            new.output(vt, f"d{alias}")
    return new
