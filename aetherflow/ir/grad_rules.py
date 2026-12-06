"""每个算子的反向规则（VJP）。

约定的两点，写在这里免得每条规则重复解释：

1. **规则返回"已经归约到输入形状"的梯度。** 广播（``add(x, b)`` 里 b 是
   ``(D,)``）的反向必须把梯度沿被广播的轴求和回去，这件事由 ``sum_to`` 统一做，
   规则里不各写一份——否则漏一条就是"形状对不上"或更糟的"悄悄算错"。
2. **只用已有语义构图。** 反向节点全部是前向也能用的 PORTABLE 算子
   （``mul`` / ``reduce_sum`` / ``broadcast_to`` / ``sqrt`` …），因此反向图
   在任何一个能跑前向的后端上都能跑，不需要"反向专用内核"这一层。

唯一的例外是卷积与最大池化：它们的反向不是几个逐元素算子的组合能表达的
（``dx`` 要散射、``dw`` 要对 batch 归约），所以它们是**语义完整的 PORTABLE
算子**（``conv2d_input_grad`` / ``conv2d_weight_grad`` / ``maxpool2d_backward``），
有独立的参考实现，而不是"某个后端的反向内核"。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .ops import OPS, NoGradientError
from .types import DType

RULES: Dict[str, Any] = {}


def vjp(name: str):
    def deco(fn):
        RULES[name] = fn
        return fn

    return deco


# --------------------------------------------------------------------------
# 形状工具
# --------------------------------------------------------------------------


def _prod(xs) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n


def _static(value, what: str) -> Tuple[int, ...]:
    """取整张量的静态形状；含符号维时明确报错。

    留给"每一维都要写进图里"的规则（扫描/累积的时间维、embedding 的行数、
    gather 的输出形状等）。只需要某一轴长度的地方用 :func:`_static_axis`，
    不要把符号 batch 一起拦掉。
    """
    if not value.type.is_static:
        raise NoGradientError(
            f"{what} 的反向需要静态形状，但 %{value.name} 的类型是 {value.type}。"
            "含符号维的广播/归约反向需要运行期形状表达式，第一版不支持"
        )
    return tuple(int(d) for d in value.type.shape)


def _static_axis(value, axis: int, what: str) -> int:
    """取**单个**轴的长度；其余轴可以是符号维。

    反向里只有少数几处真的需要某个轴的具体长度（切分/拼接/补零的轴、
    归一化轴上的元素数）。要求整张量静态会把"符号 batch + 静态特征维"
    这类最常见的动态形状挡在门外，这里把约束收窄到真正用到的那个轴。
    """
    d = tuple(value.type.shape)[axis]
    if not isinstance(d, int):
        raise NoGradientError(
            f"{what} 的反向需要第 {axis} 维静态，但 %{value.name} 的类型是 "
            f"{value.type}；该维的长度要写进图里，符号维表达不了"
        )
    return int(d)


def _sum_axis_keep(b, g, axis: int):
    """沿 ``axis`` 求和并保留该维（长度变 1）。

    后端已经原生支持非末维归约（``_reduce_any_axis``），不必再"转置到最后
    -> 归约 -> 转置回来"：那两次 transpose 都是整张量的真拷贝，而在
    ``(B, seq, d)`` 的广播反向里每个参数都会走一遍。
    """
    return b.add_node("reduce_sum", [g], {"axis": axis, "keepdims": True})


def sum_axes(b, g, axes: Sequence[int]):
    """沿 ``axes`` 求和并**去掉**这些维。"""
    r = g.type.rank
    norm = tuple(sorted({int(a) % r for a in axes}))
    if not norm:
        return g
    if len(norm) == 1:
        # 单轴归约后端直接支持。旧写法为了"只沿末维归约"先转置再二维化，
        # 在 dW 的批量求和上等于一次整张量拷贝 + 两次 reshape 派发。
        return b.add_node(
            "reduce_sum", [g], {"axis": norm[0], "keepdims": False}
        )
    if not g.type.is_static:
        # 含符号维时不合并维（合并后的长度要运行期算，IR 里没有这种表达式），
        # 改成从大到小逐轴归约：先删高轴，低轴的下标就不会被前面的删除挪动。
        # 求和顺序与"转置 + 二维化 + 末维归约"不同，数值是末位级的等价。
        for axis in reversed(norm):
            g = b.add_node("reduce_sum", [g], {"axis": axis, "keepdims": False})
        return g
    shape = _static(g, "归约")
    keep = [i for i in range(r) if i not in norm]
    perm = keep + list(norm)
    if perm != list(range(r)):
        g = b.add_node("transpose", [g], {"perm": perm})
    keep_shape = tuple(shape[i] for i in keep)
    g = b.add_node(
        "reshape", [g], {"shape": [_prod(keep_shape), _prod(shape[i] for i in norm)]}
    )
    g = b.add_node("reduce_sum", [g], {"axis": -1, "keepdims": False})
    return b.add_node("reshape", [g], {"shape": list(keep_shape)})


def sum_to(b, g, target_shape: Sequence[int]):
    """把 ``g`` 归约到 ``target_shape``（广播的反向）。

    形状相同直接返回：这一步不需要任何具体数字，符号批维也走这里。

    需要真正求和时分成两条路。全是具体数字时保留原来的"合并前导维再一次
    归约"，数值与算子顺序都不变；含符号维时前导乘积无法在构图期算出来，
    改成"前导维转置到最后 -> ``reduce_sum``（``keepdims=True``）-> reshape
    去掉最后那个 1"。reshape 的目标只有保留维（本来就已定义），不引入新符号。
    """
    gs = tuple(g.type.shape)
    ts = tuple(target_shape)
    if len(ts) > len(gs):
        raise NoGradientError(f"梯度形状 {gs} 比目标形状 {ts} 秩更小，无法反向广播")
    if gs == ts:
        return g

    lead = len(gs) - len(ts)
    # 先处理对齐部分的内部广播维（这些是"形状里有 1、被广播成 n"的轴）
    for i, (gd, td) in enumerate(zip(gs[lead:], ts)):
        if td == 1 and gd != 1:
            g = _sum_axis_keep(b, g, lead + i)

    if not lead:
        return g

    if lead == 1:
        # 只多一个前导维（训练里的 batch 维）时直接沿 axis 0 求和。旧写法
        # 把它转置到最后再二维化，等于每个 dW 都多一次整张量拷贝。
        return b.add_node("reduce_sum", [g], {"axis": 0, "keepdims": False})

    if all(isinstance(d, int) for d in gs) and all(isinstance(d, int) for d in ts):
        # 多出来的前导维整体求和：转置到 (目标维..., 前导维...)，二维化后归约。
        r = len(gs)
        perm = list(range(lead, r)) + list(range(lead))
        g = b.add_node("transpose", [g], {"perm": perm})
        knum = _prod(ts)
        lnum = _prod(gs[:lead])
        if lnum != 1:
            g = b.add_node("reshape", [g], {"shape": [knum, lnum]})
            g = b.add_node("reduce_sum", [g], {"axis": -1, "keepdims": False})
        return b.add_node("reshape", [g], {"shape": list(ts)})

    r = len(gs)
    perm = list(range(lead, r)) + list(range(lead))
    g = b.add_node("transpose", [g], {"perm": perm})
    g = b.add_node("reduce_sum", [g], {"axis": -1, "keepdims": True})
    return b.add_node("reshape", [g], {"shape": list(ts)})


def _const(b, value: float, dtype):
    return b.constant(value, dtype=dtype)


def _expand_to(b, value, shape):
    """广播到目标形状；形状已相同就不插节点。"""
    if tuple(value.type.shape) == tuple(shape):
        return value
    return b.add_node("broadcast_to", [value], {"shape": list(shape)})


def _transpose_last_two(b, value):
    r = value.type.rank
    perm = tuple(range(r - 2)) + (r - 1, r - 2)
    return b.add_node("transpose", [value], {"perm": perm})


# --------------------------------------------------------------------------
# 逐元素
# --------------------------------------------------------------------------


@vjp("add")
def _add(ctx):
    b, g = ctx.b, ctx.g
    return (
        sum_to(b, g, ctx.input(0).type.shape),
        sum_to(b, g, ctx.input(1).type.shape),
    )


@vjp("sub")
def _sub(ctx):
    b, g = ctx.b, ctx.g
    return (
        sum_to(b, g, ctx.input(0).type.shape),
        sum_to(b, b.add_node("neg", [g]), ctx.input(1).type.shape),
    )


@vjp("where")
def _where(ctx):
    """d/dx = where(cond, g, 0)，d/dy = where(cond, 0, g)。

    广播由 where 自己负责：标量零与 (1,) 常量都能直接参与，不需要先
    expand。bool 的两侧本来不可导（掩码之间选择），返回 None 让自动微分
    给出"不在可导路径上"的明确结论。
    """
    b, g = ctx.b, ctx.g
    cond = ctx.input(0)
    x, y = ctx.input(1), ctx.input(2)
    dx = dy = None
    if x.type.dtype is not DType.BOOL:
        zero = _const(b, 0.0, x.type.dtype)
        dx = sum_to(b, b.add_node("where", [cond, g, zero]), x.type.shape)
        dy = sum_to(b, b.add_node("where", [cond, zero, g]), y.type.shape)
    return (None, dx, dy)


@vjp("mul")
def _mul(ctx):
    b, g = ctx.b, ctx.g
    x, y = ctx.input(0), ctx.input(1)
    return (
        sum_to(b, b.add_node("mul", [g, y]), x.type.shape),
        sum_to(b, b.add_node("mul", [g, x]), y.type.shape),
    )


@vjp("div")
def _div(ctx):
    b, g = ctx.b, ctx.g
    x, y = ctx.input(0), ctx.input(1)
    dx = sum_to(b, b.add_node("div", [g, y]), x.type.shape)
    # d(x/y)/dy = -x/y^2
    dy = b.add_node("div", [g, b.add_node("mul", [y, y])])
    dy = b.add_node("neg", [b.add_node("mul", [x, dy])])
    return (dx, sum_to(b, dy, y.type.shape))


@vjp("neg")
def _neg(ctx):
    return (ctx.b.add_node("neg", [ctx.g]),)


@vjp("clamp")
def _clamp(ctx):
    """区间门：``dx = g * [min <= x <= max]``。

    边界点按 PyTorch 的约定**保留**（闭区间导数），与 ``relu`` 在 0 点取 0
    的约定不同——两者各自的语义就是这么定义的，不要统一。门用
    ``1 - step(lo - x)`` 构造而不是 ``step(x - lo)``：后者在 ``x == lo``
    处返回 0，会把边界点错误地排除掉。
    """
    b, g = ctx.b, ctx.g
    x = ctx.input(0)
    dt = x.type.dtype
    one = _const(b, 1.0, dt)

    def ge(value, bound):
        # x >= bound  <=>  not (bound - x > 0)
        return b.add_node(
            "sub",
            [one, b.add_node("step", [b.add_node("sub", [bound, value])], {"threshold": 0.0})],
        )

    def le(value, bound):
        # x <= bound  <=>  not (x - bound > 0)
        return b.add_node(
            "sub",
            [one, b.add_node("step", [b.add_node("sub", [value, bound])], {"threshold": 0.0})],
        )

    lo, hi = ctx.attrs.get("min"), ctx.attrs.get("max")
    mask = None
    if lo is not None:
        mask = ge(x, _const(b, float(lo), dt))
    if hi is not None:
        part = le(x, _const(b, float(hi), dt))
        mask = part if mask is None else b.add_node("mul", [mask, part])
    return (b.add_node("mul", [g, mask]),)


@vjp("relu")
def _relu(ctx):
    # 0 点导数取 0（与 PyTorch 的约定一致），所以用严格大于的 step。
    return (ctx.b.add_node("mul", [ctx.g, ctx.b.add_node("step", [ctx.input(0)])]),)


@vjp("silu")
def _silu(ctx):
    # d/dx [x*s] = s * (1 + x*(1-s))，s = sigmoid(x)
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    s = b.add_node("sigmoid", [x])
    one = _const(b, 1.0, x.type.dtype)
    t = b.add_node("add", [one, b.add_node("mul", [x, b.add_node("sub", [one, s])])])
    dx = b.add_node("mul", [b.add_node("mul", [g, s]), t])
    if len(ctx.node.inputs) == 1:
        return (dx,)
    # 门控形态 y = silu(x) * gate：对 x 的梯度再乘 gate，对 gate 的梯度是 g*silu(x)。
    gate = ctx.input(1)
    return (b.add_node("mul", [dx, gate]), b.add_node("mul", [g, b.add_node("silu", [x])]))


def _rotate_half(b, v):
    """``cat(-v2, v1)``：把最后一维的前后两半配对旋转（与 HF 的 rotate_half 一致）。"""
    half = v.type.shape[-1] // 2
    lo = b.add_node("slice", [v], {"dim": -1, "start": 0, "stop": half})
    hi = b.add_node("slice", [v], {"dim": -1, "start": half, "stop": 2 * half})
    return b.add_node("concat", [b.add_node("neg", [hi]), lo], {"axis": -1})


@vjp("rope")
def _rope(ctx):
    """``y = x*cos + rot(x)*sin`` 的梯度。

    旋转是"置换 + 取负"，它正交且 ``rot∘rot = -I``，所以转置就是负的它自己：
    ``rot^T(y) = -rot(y)``。于是 ``dL/dx = g*cos + rot^T(g*sin)`` 只需要一次
    分片拼接，不必引入新的反向算子。cos/sin 的形状是 ``(T, D)``，梯度沿被
    广播的 (B, H) 求和回去——这里用 ``sum_to``，与 ``mul`` 的广播反向同一口径。
    """
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    cos, sin = ctx.input(1), ctx.input(2)
    gs = b.add_node("mul", [g, sin])
    # rot^T(gs) = -rot(gs)：先取负再旋转，与"旋转后取负"等价。
    dx = b.add_node(
        "add", [b.add_node("mul", [g, cos]), _rotate_half(b, b.add_node("neg", [gs]))]
    )
    rx = _rotate_half(b, x)
    dcos = sum_to(b, b.add_node("mul", [g, x]), cos.type.shape)
    dsin = sum_to(b, b.add_node("mul", [g, rx]), sin.type.shape)
    return (dx, dcos, dsin)


@vjp("gelu")
def _gelu(ctx):
    """tanh 近似的导数。

    逐个因子复算（而不缓存前向中间值）是反向图的既定做法：``GradCtx`` 只暴露
    输入、输出与 attrs，规则必须能只靠这些重建局部量。代价是重复计算，
    收益是反向图自包含、可单独序列化。
    """
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    dt = x.type.dtype
    c = _const(b, 0.7978845608028654, dt)
    k = _const(b, 0.044715, dt)
    one = _const(b, 1.0, dt)
    half = _const(b, 0.5, dt)

    x2 = b.add_node("mul", [x, x])
    inner = b.add_node(
        "mul",
        [c, b.add_node("add", [x, b.add_node("mul", [k, b.add_node("mul", [x2, x])])])],
    )
    t = b.add_node("tanh", [inner])

    # d/dx = 0.5(1+t) + 0.5x(1-t^2) * c(1+3k x^2)
    first = b.add_node("mul", [half, b.add_node("add", [one, t])])
    du = b.add_node(
        "mul",
        [c, b.add_node("add", [one, b.add_node("mul", [_const(b, 3.0 * 0.044715, dt), x2])])],
    )
    one_minus_t2 = b.add_node("sub", [one, b.add_node("mul", [t, t])])
    second = b.add_node(
        "mul", [half, b.add_node("mul", [x, b.add_node("mul", [one_minus_t2, du])])]
    )
    return (b.add_node("mul", [g, b.add_node("add", [first, second])]),)


@vjp("abs")
def _abs(ctx):
    """d/dx |x| = sign(x)：x = 0 处取 0（与 torch 一致），NaN 由 sign 透传。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    return (b.add_node("mul", [g, b.add_node("sign", [x])]),)


@vjp("exp")
def _exp(ctx):
    return (ctx.b.add_node("mul", [ctx.g, ctx.output]),)


@vjp("log")
def _log(ctx):
    return (ctx.b.add_node("div", [ctx.g, ctx.input(0)]),)


@vjp("log1p")
def _log1p(ctx):
    """d/dx log1p(x) = 1/(1+x)。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    one = _const(b, 1.0, ctx.output.type.dtype)
    return (b.add_node("div", [g, b.add_node("add", [one, x])]),)


@vjp("log2")
def _log2(ctx):
    """d/dx log2(x) = 1/(x·ln2)。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    ln2 = _const(b, 0.6931471805599453, ctx.output.type.dtype)
    return (b.add_node("div", [g, b.add_node("mul", [x, ln2])]),)


@vjp("log10")
def _log10(ctx):
    """d/dx log10(x) = 1/(x·ln10)。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    ln10 = _const(b, 2.302585092994046, ctx.output.type.dtype)
    return (b.add_node("div", [g, b.add_node("mul", [x, ln10])]),)


@vjp("sin")
def _sin(ctx):
    """d/dx sin(x) = cos(x)。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    return (b.add_node("mul", [g, b.add_node("cos", [x])]),)


@vjp("cos")
def _cos(ctx):
    """d/dx cos(x) = -sin(x)。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    return (b.add_node("mul", [g, b.add_node("neg", [b.add_node("sin", [x])])]),)


@vjp("sqrt")
def _sqrt(ctx):
    b = ctx.b
    two = _const(b, 2.0, ctx.output.type.dtype)
    return (b.add_node("div", [ctx.g, b.add_node("mul", [two, ctx.output])]),)


@vjp("square")
def _square(ctx):
    """d/dx x² = 2x。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    two = _const(b, 2.0, ctx.output.type.dtype)
    return (b.add_node("mul", [g, b.add_node("mul", [two, x])]),)


@vjp("reciprocal")
def _reciprocal(ctx):
    """d/dx (1/x) = -1/x²。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    denom = b.add_node("mul", [x, x])
    return (b.add_node("neg", [b.add_node("div", [g, denom])]),)


@vjp("rsqrt")
def _rsqrt(ctx):
    """d/dx x^-0.5 = -0.5·x^-1.5 = -0.5/(x·sqrt(x))。

    不写 ``x ** -1.5``：IR 没有 pow，且 ``x·sqrt(x)`` 在设备端是两次单指令，
    与 ``rsqrt`` 本身共用同一套 sqrt 语义（负数时两边都出 NaN）。
    """
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    half = _const(b, 0.5, ctx.output.type.dtype)
    denom = b.add_node("mul", [x, b.add_node("sqrt", [x])])
    scaled = b.add_node("mul", [half, b.add_node("div", [g, denom])])
    return (b.add_node("neg", [scaled]),)


@vjp("erf")
def _erf(ctx):
    """d/dx erf(x) = 2/sqrt(pi) * exp(-x^2)。"""
    b, g = ctx.b, ctx.g
    x = ctx.input(0)
    scale = _const(b, 1.1283791670955126, x.type.dtype)
    square = b.add_node("mul", [x, x])
    decay = b.add_node("exp", [b.add_node("neg", [square])])
    return (b.add_node("mul", [g, b.add_node("mul", [scale, decay])]),)


@vjp("tanh")
def _tanh(ctx):
    b, g = ctx.b, ctx.g
    one = _const(b, 1.0, ctx.output.type.dtype)
    return (
        b.add_node(
            "mul", [g, b.add_node("sub", [one, b.add_node("mul", [ctx.output, ctx.output])])]
        ),
    )


@vjp("sigmoid")
def _sigmoid(ctx):
    b, g = ctx.b, ctx.g
    one = _const(b, 1.0, ctx.output.type.dtype)
    return (
        b.add_node(
            "mul", [g, b.add_node("mul", [ctx.output, b.add_node("sub", [one, ctx.output])])]
        ),
    )


@vjp("leaky_relu")
def _leaky_relu(ctx):
    """dx = g·(x > 0 ? 1 : slope)，0 点取 slope（与 torch 一致）。

    用 ``slope + (1 - slope)·step(x)`` 表达，不必引入比较算子：``step(x)``
    在 x > 0 时为 1、x <= 0 时为 0，正好是两支的开关。
    """
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    dt = ctx.output.type.dtype
    slope = float(ctx.attrs.get("negative_slope", 0.01))
    one = _const(b, 1.0, dt)
    lo = _const(b, slope, dt)
    pos = b.add_node("step", [x], {"threshold": 0.0})
    factor = b.add_node(
        "add", [lo, b.add_node("mul", [b.add_node("sub", [one, lo]), pos])]
    )
    return (b.add_node("mul", [g, factor]),)


@vjp("elu")
def _elu(ctx):
    """dx = g·(x > 0 ? 1 : alpha·e^x)，负支复用输出：``alpha·e^x = y + alpha``。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    dt = ctx.output.type.dtype
    alpha = float(ctx.attrs.get("alpha", 1.0))
    one = _const(b, 1.0, dt)
    pos = b.add_node("step", [x], {"threshold": 0.0})
    neg = b.add_node("add", [ctx.output, _const(b, alpha, dt)])
    factor = b.add_node(
        "add", [pos, b.add_node("mul", [b.add_node("sub", [one, pos]), neg])]
    )
    return (b.add_node("mul", [g, factor]),)


@vjp("softplus")
def _softplus(ctx):
    """dx = g·sigmoid(beta·x)。阈值外 sigmoid 在 f32 下已经饱和为 1，
    与"超过 threshold 直接返回 x"的前向分支同值，不需要再插一个 where。"""
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    beta = float(ctx.attrs.get("beta", 1.0))
    z = b.add_node("mul", [x, _const(b, beta, ctx.output.type.dtype)])
    return (b.add_node("mul", [g, b.add_node("sigmoid", [z])]),)


@vjp("step")
def _step(ctx):
    # 阶跃函数几乎处处导数为 0；它出现在 relu 的反向里，本身不该被继续求导。
    return (None,)


@vjp("sign")
def _sign(ctx):
    # 几乎处处导数为 0（0 点不可导）。与 step 同口径：返回 None 表示该输入
    # 不接收梯度，而不是伪造一个零梯度节点。
    return (None,)


@vjp("round")
def _round(ctx):
    # 阶梯函数，几乎处处导数为 0；PyTorch 同样把梯度定义为 0。
    return (None,)


@vjp("floor")
def _floor(ctx):
    return (None,)


@vjp("ceil")
def _ceil(ctx):
    return (None,)


def _surrogate_weight(b, x, thr: float, alpha: float):
    """三角窗替代梯度的局部权重 ``w(x)``（未乘上游梯度）。

    前向是阶跃，真导数几乎处处为零——直接用会让 SNN 一点也学不到。这里用
    三角窗：峰值 ``1/alpha`` 落在阈值上，向两侧线性衰减，``|x-thr| >= alpha``
    时为 0。它是一条**定义**，不是对阶跃的近似（就像直通估计器定义了量化算子的
    梯度），所以前向数值与 ``step`` 完全一致，只改反向。

    为什么用 ``relu(d) + relu(neg(d))`` 而不是 ``sqrt(d*d)`` 表达 ``|d|``：
    后者在 ``d = 0``（恰好等于阈值）处反向是 ``g / (2*sqrt(0))``，会算出 NaN，
    而 x == thr 恰恰是 SNN 最常停留的位置。前者在 0 处取 0，不会污染梯度。

    ``spike`` 与 ``lif_seq`` 共用这一份定义：后者在反向里需要沿时间维对每个
    ``v_pre`` 求一次局部权重，两处若各写一份，改窗函数就会漏改一处。
    """
    dtype = x.type.dtype
    d = b.add_node("sub", [x, _const(b, thr, dtype)])
    absd = b.add_node(
        "add",
        [b.relu(d), b.relu(b.add_node("neg", [d]))],
    )
    q = b.add_node("mul", [absd, _const(b, 1.0 / alpha, dtype)])
    w = b.relu(b.add_node("sub", [_const(b, 1.0, dtype), q]))
    return b.add_node("mul", [w, _const(b, 1.0 / alpha, dtype)])


@vjp("spike")
def _spike(ctx):
    """替代梯度：``dx = g * w``，``w`` 由 :func:`_surrogate_weight` 给出。

    ``g`` 必须乘进来——VJP 规则返回的是"已经乘过上游 cotangent 的梯度"，
    与 ``add`` / ``mul`` 等规则一致。早先这里只返回局部权重 ``w``，在种子
    恰好为 1 的图上看起来没错（且只对 w/bias 求导时完全不受影响），但
    经过 ``mean_rate`` 的 1/T、softmax、或任意上游缩放后就会按比例算错；
    ``lif_seq`` 的反向与它必须同一口径，所以这里一并订正。
    """
    b = ctx.b
    x = ctx.input(0)
    thr = float(ctx.attrs.get("threshold", 1.0))
    alpha = float(ctx.attrs.get("alpha", 1.0))
    if alpha <= 0:
        raise ValueError(f"spike 的 alpha 必须为正，得到 {alpha}")
    w = _surrogate_weight(b, x, thr, alpha)
    return (b.add_node("mul", [ctx.g, w]),)


@vjp("lif_seq")
def _lif_seq(ctx):
    """LIF 整段递推的反向：一次融合算子算完 ``dx`` 与 ``dv0``。

    反向需要每一步的 ``v_pre``（替代梯度权重要看它），前向刻意不物化这些
    中间量，所以融合内核自己在反向里正扫重算一次并留在 ``vpbuf`` 里，再
    倒扫伴随：

        dpre_t = g_t*w_t + dv*(1 - thr*w_t)   # subtract
        dpre_t = g_t*w_t + dv                 # none
        dx_t   = dpre_t
        dv     = dpre_t*decay                 # 传给 t-1，最后一步即 dv0

    为什么不再展开成图：组合写法在 T=8 时要生成 200 多个 ``slice`` /
    ``reshape`` / ``spike`` / ``relu`` / ``sub`` / ``mul`` 节点，单层反向
    15 ms 里几乎全是逐节点的派遣固定开销，真正算数的时间可以忽略。

    单节点只能有一个输出，所以算子返回按 ``dx | dv0`` 打包的一维张量；
    这里按段 ``slice`` + ``reshape`` 拆回各自形状。
    """
    b, g = ctx.b, ctx.g
    x = ctx.input(0)
    v0 = ctx.input(1)
    shape = _static(x, "lif_seq")
    steps, tail = int(shape[0]), tuple(shape[1:])
    if steps < 1:
        raise NoGradientError(f"lif_seq 的时间维必须 >= 1，得到 {steps}")

    packed = b.add_node(
        "lif_seq_backward",
        [x, v0, g],
        {
            "decay": float(ctx.attrs.get("decay", 0.9)),
            "threshold": float(ctx.attrs.get("threshold", 1.0)),
            "alpha": float(ctx.attrs.get("alpha", 1.0)),
            "reset": ctx.attrs.get("reset", "subtract"),
        },
    )
    seg = _prod(shape)
    tail_n = _prod(tail) if tail else 1

    def take(offset: int, count: int, out_shape: Tuple[int, ...]):
        piece = b.add_node(
            "slice",
            [packed],
            {"dim": 0, "start": offset, "stop": offset + count},
        )
        return b.add_node("reshape", [piece], {"shape": list(out_shape)})

    dx = take(0, seg, shape)
    dv0 = take(seg, tail_n, tail)
    return (dx, dv0)


@vjp("scan_linear")
def _scan_linear(ctx):
    """线性递归的反向。

    前向：``h_t = a_t * h_{t-1} + b_t``。
    伴随：``dh_t = dy_t + a_{t+1} * dh_{t+1}``，它本身也是一次递归，因此委托给
    ``scan_linear_backward`` 这个语义算子，而不是展开成 T 个节点。

    拿到 ``dh`` 之后，三个输入的梯度都是**已有算子**的组合：

        db   = dh
        da_t = dh_t * h_{t-1}      # h_{-1} = h0，靠 pad + slice 平移得到
        dh0  = a_0 * dh_0          # h_0 = a_0 * h0 + b_0，别漏掉 a_0

    平移之所以用 ``pad + slice`` 而不是引入 concat：pad 与 slice 都是已交付、
    两个后端都承接的 PORTABLE 算子，反向图因此不需要新原语。
    """
    b, g = ctx.b, ctx.g
    a = ctx.input(0)
    h = ctx.output
    h0 = ctx.input(2)
    shape = _static(a, "scan_linear")
    steps, tail = int(shape[0]), tuple(shape[1:])
    if steps < 1:
        raise NoGradientError(f"scan_linear 的时间维必须 >= 1，得到 {steps}")

    dh = b.add_node("scan_linear_backward", [a, g])

    # h_prev = [h0, h_0, h_1, ..., h_{T-2}]
    shifted = b.add_node(
        "slice",
        [b.add_node("pad", [h], {"dim": 0, "before": 1, "after": 0})],
        {"dim": 0, "start": 0, "stop": steps},
    )
    init = b.add_node(
        "pad",
        [b.add_node("reshape", [h0], {"shape": [1, *tail]})],
        {"dim": 0, "before": 0, "after": steps - 1},
    )
    h_prev = b.add_node("add", [shifted, init])

    da = b.add_node("mul", [dh, h_prev])
    db = dh
    dh0 = b.add_node(
        "reshape",
        [
            b.add_node(
                "mul",
                [
                    b.add_node("slice", [dh], {"dim": 0, "start": 0, "stop": 1}),
                    b.add_node("slice", [a], {"dim": 0, "start": 0, "stop": 1}),
                ],
            )
        ],
        {"shape": list(tail)},
    )
    return (da, db, dh0)


@vjp("fused_selective_scan")
def _fused_selective_scan(ctx):
    """整段 selective scan 的反向：一次融合算子算完全部 7 项梯度。

    反向需要 ``h`` 与时序伴随 ``dh``，融合核心里都留在寄存器／线程内推进：
    正扫重算 ``h`` 落一份 ``hbuf``，倒扫按
    ``dh_t = dy_t·C_t + a_{t+1}·dh_{t+1}`` 递推，顺手算出
    ``dC`` / ``da`` / ``du`` / ``dx`` / ``ddt`` / ``dA`` / ``dD`` / ``dh0``。
    两次扫描都只有一个线程走一条 ``(row, d)`` 链，没有 ``(T, ..., d, n)``
    的中间张量落 HBM。

    单节点只能有一个输出，所以算子返回按
    ``dx | ddt | dA | dB | dC | dD | dh0`` 打包的一维张量；这里按段
    ``slice`` + ``reshape`` 拆回各自的形状。各段长度全部来自静态形状，
    与 ``_ref_fused_selective_scan_backward`` 的拼接顺序一一对应。
    """
    b, g = ctx.b, ctx.g
    x, dt, A, B, C, D_skip, h0 = (ctx.input(i) for i in range(7))
    xshape = _static(x, "fused_selective_scan")
    steps = int(xshape[0])
    lead = tuple(xshape[1:-1])
    d, n = (int(v) for v in _static(A, "fused_selective_scan"))
    if steps < 1:
        raise NoGradientError(f"fused_selective_scan 的时间维必须 >= 1，得到 {steps}")

    packed = b.add_node(
        "fused_selective_scan_backward", [x, dt, A, B, C, D_skip, h0, g]
    )
    elems = _prod(xshape) // steps
    rows = elems // d
    seg = elems * steps
    bc_shape = (*xshape[:-1], n)
    tail = (*lead, d, n)

    def take(offset: int, count: int, shape: Tuple[int, ...]):
        piece = b.add_node(
            "slice",
            [packed],
            {"dim": 0, "start": offset, "stop": offset + count},
        )
        return b.add_node("reshape", [piece], {"shape": list(shape)})

    dx = take(0, seg, xshape)
    ddt = take(seg, seg, xshape)
    dA = take(2 * seg, d * n, (d, n))
    dB = take(2 * seg + d * n, steps * rows * n, bc_shape)
    dC = take(2 * seg + d * n + steps * rows * n, steps * rows * n, bc_shape)
    dD = take(2 * seg + d * n + 2 * steps * rows * n, d, (d,))
    dh0 = take(2 * seg + d * n + 2 * steps * rows * n + d, rows * d * n, tail)
    return (dx, ddt, dA, dB, dC, dD, dh0)


@vjp("cumsum")
def _cumsum(ctx):
    """含端点前缀和的反向：``dx_i = Σ_{j >= i} g_j``（后缀和）。

    用恒等式 ``后缀和 = 总和 - 不含端点前缀和`` 拼出来：``exclusive =
    shift(cumsum(g))``，其中 shift 是 ``pad + slice``——与 ``scan_linear``
    反向里的平移同一个手段。``flip`` 在 5.349 之后已经可用（反转 -> 前缀和
    -> 反转同样能表达后缀和），但这里保留原写法：它不依赖新原语，反向图
    的形态也已被现有测试钉住。

    ``axis`` 的长度必须静态：pad 的补零宽度要写进输出类型。这与
    ``scan_linear`` 要求静态时间维是同一条约束，报错点也一致。
    """
    b, g = ctx.b, ctx.g
    raw = ctx.attrs.get("axis", -1)
    axis = int(raw[0] if isinstance(raw, (list, tuple)) else raw)
    shape = _static(g, "cumsum")
    axis %= len(shape)
    steps = shape[axis]
    total = b.add_node("reduce_sum", [g], {"axis": axis, "keepdims": True})
    inc = b.add_node("cumsum", [g], {"axis": axis})
    shifted = b.add_node("pad", [inc], {"dim": axis, "before": 1, "after": 0})
    excl = b.add_node(
        "slice", [shifted], {"dim": axis, "start": 0, "stop": steps}
    )
    full = b.add_node("broadcast_to", [total], {"shape": list(shape)})
    return (b.add_node("sub", [full, excl]),)


@vjp("cumprod")
def _cumprod(ctx):
    """含端点前缀积的反向：``dx_i = (∏_{s<i} x_s) · Σ_{t>=i} g_t ∏_{s=i+1..t} x_s``。

    前半是**不含端点**的前缀积（前面补一个 1 再 cumprod，切掉最后一个），
    后半正是线性递归的伴随 ``dh_t = g_t + x_{t+1}·dh_{t+1}``，直接复用
    ``scan_linear_backward``。刻意不写 ``y_t / x_i`` 那条闭式解：x 含零时它会
    变成 0/0，而伴随扫描只做乘加，含零也成立。

    ``scan_linear_backward`` 的时间维固定在 0 且要求秩 >= 2，所以先把目标轴
    转置到最前、一维情形补成 ``(T, 1)``；这两步都要求该轴长度静态，报错点与
    ``cumsum`` / ``scan_linear`` 一致。
    """
    b, g = ctx.b, ctx.g
    x = ctx.input(0)
    dtype = x.type.dtype
    shape = _static(x, "cumprod")
    r = len(shape)
    raw = ctx.attrs.get("axis", -1)
    axis = int(raw[0] if isinstance(raw, (list, tuple)) else raw) % r
    steps = shape[axis]

    perm = [axis] + [i for i in range(r) if i != axis]
    if perm != list(range(r)):
        x = b.add_node("transpose", [x], {"perm": perm})
        g = b.add_node("transpose", [g], {"perm": perm})
    if r == 1:
        x = b.add_node("reshape", [x], {"shape": [steps, 1]})
        g = b.add_node("reshape", [g], {"shape": [steps, 1]})
    inner = [int(d) for d in x.type.shape[1:]]

    ones = _expand_to(b, _const(b, 1.0, dtype), [1] + inner)
    ext = b.add_node("concat", [ones, x], {"axis": 0})
    excl = b.add_node(
        "slice",
        [b.add_node("cumprod", [ext], {"axis": 0})],
        {"dim": 0, "start": 0, "stop": steps},
    )
    adj = b.add_node("scan_linear_backward", [x, g])
    dx = b.add_node("mul", [excl, adj])

    if r == 1:
        return (b.add_node("reshape", [dx], {"shape": [steps]}),)
    if perm != list(range(r)):
        inv = [0] * r
        for pos, src in enumerate(perm):
            inv[src] = pos
        dx = b.add_node("transpose", [dx], {"perm": inv})
    return (dx,)


@vjp("flip")
def _flip(ctx):
    """反转是自伴的：把梯度沿同一轴再反转一次就回到输入的坐标系。"""
    return (ctx.b.add_node("flip", [ctx.g], {"axis": int(ctx.attrs.get("axis", -1))}),)


@vjp("roll")
def _roll(ctx):
    """移位是可逆的：``dx = roll(g, -shift)``，不需要重新分配任何缓冲。"""
    return (
        ctx.b.add_node(
            "roll",
            [ctx.g],
            {"shift": -int(ctx.attrs.get("shift", 0)), "axis": int(ctx.attrs.get("axis", -1))},
        ),
    )


@vjp("tril")
def _tril(ctx):
    """下三角是逐元素 0/1 掩码的乘法，掩码自伴：``dx = tril(g)``。"""
    return (ctx.b.add_node("tril", [ctx.g], {"diagonal": int(ctx.attrs.get("diagonal", 0))}),)


@vjp("constant")
def _constant(ctx):
    return ()


# --------------------------------------------------------------------------
# 矩阵 / 卷积 / 池化
# --------------------------------------------------------------------------


@vjp("matmul")
def _matmul(ctx):
    b, g = ctx.b, ctx.g
    a, w = ctx.input(0), ctx.input(1)
    da = b.add_node("matmul", [g, _transpose_last_two(b, w)])
    dw = b.add_node("matmul", [_transpose_last_two(b, a), g])
    return (sum_to(b, da, a.type.shape), sum_to(b, dw, w.type.shape))


@vjp("linear_i8")
def _linear_i8(ctx):
    """weight-only int8 线性层的反向：只对激活与 bias 求导。

    量化权重与 scale 是**推理期常量**：int8 上不存在"沿量化误差求导"的
    语义（那里没有连续变量），scale 若也可学就等价于重新训练量化参数，
    属于 QAT 范畴，不在这一版。返回 ``None`` 让反向图把它当作"不接收梯度"，
    而不是造一张零张量——后者会把"权重是冻结的"藏进图里。
    """
    b, g = ctx.b, ctx.g
    x = ctx.input(0)
    weight = b.add_node("dequantize_i8", [ctx.input(1), ctx.input(2)])
    dx = b.add_node("matmul", [g, _transpose_last_two(b, weight)])
    if len(ctx.node.inputs) < 4:
        return (sum_to(b, dx, x.type.shape), None, None)
    db = sum_axes(b, g, tuple(range(g.type.rank - 1)))
    return (sum_to(b, dx, x.type.shape), None, None, db)


@vjp("linear_i8a8")
def _linear_i8a8(ctx):
    """W8A8 线性层的反向：int8 码冻结，两路 scale 是连续量。

    前向是 ``(float)acc * x_scale * w_scale``，``acc`` 只由 i8 码决定。记
    ``xd = xq * x_scale``、``wd = wq * w_scale``，两个 scale 分别沿 K 与 N
    广播，因此：

    - ``dL/dx_scale = Σ_K (g @ wdᵀ) * xq``，按 x_scale 的原形状归约；
    - ``dL/dw_scale = Σ_K (xdᵀ @ g) * wq``，按 w_scale 的原形状归约。

    激活与权重的 i8 码仍然返回 ``None``：整数域没有连续变量，要与训练接上
    走 ``build_int8a8_linear_qat`` 的假量化（STE）路径，而不是往 int8 上传梯度。
    """
    b, g = ctx.b, ctx.g
    xq, xs, wq, ws = (ctx.input(i) for i in range(4))
    xf = b.add_node("cast", [xq], {"dtype": "f32"})
    wf = b.add_node("cast", [wq], {"dtype": "f32"})
    weight = b.add_node("mul", [wf, ws])
    act = b.add_node("mul", [xf, xs])
    dact = b.add_node("matmul", [g, _transpose_last_two(b, weight)])
    dweight = b.add_node("matmul", [_transpose_last_two(b, act), g])
    dxs = sum_to(b, b.add_node("mul", [dact, xf]), xs.type.shape)
    dws = sum_to(b, b.add_node("mul", [dweight, wf]), ws.type.shape)
    if len(ctx.node.inputs) < 5:
        return (None, dxs, None, dws)
    db = sum_axes(b, g, tuple(range(g.type.rank - 1)))
    return (None, dxs, None, dws, db)


@vjp("linear_i8_group")
def _linear_i8_group(ctx):
    """逐组 weight-only 的反向：与 ``linear_i8`` 同口径，只对激活与 bias 求导。

    梯度里的权重必须是**逐组反量化**的那一份；用 ``linear_i8`` 的逐通道
    反量化会把组内不同 scale 的贡献算错。
    """
    b, g = ctx.b, ctx.g
    x = ctx.input(0)
    weight = b.add_node("dequantize_i8_group", [ctx.input(1), ctx.input(2)])
    dx = b.add_node("matmul", [g, _transpose_last_two(b, weight)])
    if len(ctx.node.inputs) < 4:
        return (sum_to(b, dx, x.type.shape), None, None)
    db = sum_axes(b, g, tuple(range(g.type.rank - 1)))
    return (sum_to(b, dx, x.type.shape), None, None, db)


@vjp("linear_i8_zp")
def _linear_i8_zp(ctx):
    """非对称 weight-only 的反向：与 ``linear_i8`` 同口径，只对激活与 bias 求导。

    梯度里的权重必须是**带零点反量化**的那一份，而不是 ``q * scale``：
    零点非零时两者差一个常量偏置，dx 会整体偏移一个方向。
    """
    b, g = ctx.b, ctx.g
    x = ctx.input(0)
    weight = b.add_node(
        "dequantize_i8_zp", [ctx.input(1), ctx.input(2), ctx.input(3)]
    )
    dx = b.add_node("matmul", [g, _transpose_last_two(b, weight)])
    if len(ctx.node.inputs) < 5:
        return (sum_to(b, dx, x.type.shape), None, None, None)
    db = sum_axes(b, g, tuple(range(g.type.rank - 1)))
    return (sum_to(b, dx, x.type.shape), None, None, None, db)


@vjp("linear_i8a8_zp")
def _linear_i8a8_zp(ctx):
    """非对称 W8A8 的反向：激活、权重与两套量化参数都冻结，只有 bias 可导。"""
    b, g = ctx.b, ctx.g
    if len(ctx.node.inputs) < 7:
        return (None, None, None, None, None, None)
    db = sum_axes(b, g, tuple(range(g.type.rank - 1)))
    return (None, None, None, None, None, None, db)


@vjp("fake_quantize_i8")
def _fake_quantize_i8(ctx):
    """QAT 的直通估计器（STE）：梯度原样穿过假量化。

    前向把 x 舍到 int8 格点上，``rint`` 与 ``clip`` 的解析梯度几乎处处为零，
    照实写会让整条训练链学不到东西。QAT 的标准做法是**直通估计**：上游梯度
    直接当作对 x 的梯度，量化误差只体现在前向数值里。饱和区也不额外截断——
    这与 PyTorch ``fake_quantize_per_tensor_affine`` 的反向口径一致。

    scale 是量化参数而不是连续变量，与 ``linear_i8`` / ``linear_i8a8``
    同口径返回 ``None``；要学 scale 用 ``fake_quantize_i8_lsq``。
    """
    return (ctx.g, None)


@vjp("fake_quantize_i8_lsq")
def _fake_quantize_i8_lsq(ctx):
    """LSQ 的可学步长口径：前向同 STE 版，反向承认饱和区并给 scale 梯度。

    记 ``v = x / s``、``v̂ = clamp(round(v), -127, 127)``、``x̂ = v̂ * s``。
    LSQ（Esser et al. 2020）用两条与 STE 不同的规则：

    - ``dx = g * 1[-127 <= v <= 127]``：舍入处仍直通（解析梯度为零），但被夹到
      端点的元素不再接收梯度——它们的输入再怎么变也跨不出量化格点。
    - ``ds = sum(g * (v̂ - v))``：这是 ``∂x̂/∂s`` 的 LSQ 值。非饱和区把
      ``∂v̂/∂s`` 记为零，于是 ``v̂ - v`` 就是"量化误差把步长往哪边推"；
      饱和区 ``v̂`` 就是端点，同一式子仍然成立。

    ``scale`` 必须是图输入（可训练参数）。若接成 ``constant``，梯度会在常量
    节点处按"没有输入"被丢掉：前向仍是假量化，但训练不会更新它——这是
    LSQ 与 STE 版在接口上的唯一约束，写在这里免得被当成 bug。
    """
    b, g = ctx.b, ctx.g
    x, s = ctx.input(0), ctx.input(1)
    v = b.add_node("div", [x, s])
    bounds = {"min": -127.0, "max": 127.0}
    vr = b.add_node("round", [v])
    vq = b.add_node("clamp", [vr], bounds)
    # 非饱和判定用 ``v == clamp(v)``：闭区间内原样返回，越界才被改动。
    # 比 ``v̂ == round(v)`` 精确——后者在 (-127.5, -127) 这类半格点上会
    # 把已经饱和的元素误判成可导。
    inside = b.add_node("eq", [v, b.add_node("clamp", [v], bounds)])
    mask = b.add_node("cast", [inside], {"dtype": DType.F32.value})
    dx = sum_to(b, b.add_node("mul", [g, mask]), x.type.shape)
    ds_elem = b.add_node("mul", [g, b.add_node("sub", [vq, v])])
    return (dx, sum_to(b, ds_elem, s.type.shape))


#: fp8 的 kind → IR 类型标签。与 ``ops._FP8_KIND_DTYPE`` 同义；这里单独写一份
#: 是为了让 grad_rules 不依赖 ops 的私有名（两个模块都只依赖公开的 DType）。
_FP8_KIND_DTYPE = {"e4m3": DType.F8E4M3, "e5m2": DType.F8E5M2}


@vjp("fake_quantize_fp8")
def _fake_quantize_fp8(ctx):
    """fp8 QAT 的直通估计器：与 int8 版同口径，梯度原样穿过假量化。

    fp8 的格点是浮点的，但这不改变 STE 的语义：上游梯度决定 f32 权重与
    激活怎么走，量化误差只体现在前向数值里；饱和区同样不额外截断（与
    PyTorch 的 ``fake_quantize_per_tensor_affine`` 一致）。要承认饱和区并
    学 scale，用 ``fake_quantize_fp8_lsq``。
    """
    return (ctx.g, None)


@vjp("fake_quantize_fp8_lsq")
def _fake_quantize_fp8_lsq(ctx):
    """fp8 的 LSQ：前向同 STE 版，反向承认饱和区并给 scale 梯度。

    记 ``v = x / s``、``v̂ = round_fp8(clamp(v, ±max))``、``x̂ = v̂ * s``；
    两条规则与 int8 的 LSQ 完全同构（``dx = g`` 在非饱和区直通、
    ``ds = sum(g * (v̂ - v))``），区别只在 ``v̂`` 的落点：fp8 是浮点格点，
    用 ``cast`` 到对应 dtype 表达，而不是先 ``round`` 到整数——后者会把
    e4m3 的尾数当成整数个数量化，反向的 ``v̂ - v`` 也就全错了。

    ``scale`` 必须是图输入（可训练参数）。接成 ``constant`` 时梯度会在常量
    节点处被丢掉：前向仍是假量化，但训练不会更新它。
    """
    from ..runtime.fp8 import FP8_MAX

    b, g = ctx.b, ctx.g
    x, s = ctx.input(0), ctx.input(1)
    kind = ctx.node.attrs.get("kind", "e4m3")
    if kind not in _FP8_KIND_DTYPE:
        raise ValueError(
            f"fake_quantize_fp8_lsq 的 kind 只支持 {sorted(_FP8_KIND_DTYPE)}，"
            f"得到 {kind!r}"
        )
    limit = float(FP8_MAX[kind])
    bounds = {"min": -limit, "max": limit}
    v = b.add_node("div", [x, s])
    vc = b.add_node("clamp", [v], bounds)
    on_grid = b.add_node("cast", [vc], {"dtype": _FP8_KIND_DTYPE[kind].value})
    # fp8 节点在 IR 里是 f32 载体，但类型标签仍是 f8：后面的 sub / mul 只在
    # f32 上定义，所以显式转回 f32（值已经在格点上，这一步不改数值）。
    vq = b.add_node("cast", [on_grid], {"dtype": DType.F32.value})
    inside = b.add_node("eq", [v, vc])
    mask = b.add_node("cast", [inside], {"dtype": DType.F32.value})
    dx = sum_to(b, b.add_node("mul", [g, mask]), x.type.shape)
    ds_elem = b.add_node("mul", [g, b.add_node("sub", [vq, v])])
    return (dx, sum_to(b, ds_elem, s.type.shape))


def _conv_attrs(attrs: dict) -> dict:
    """把前向的几何参数透传给反向算子。

    ``layout`` 只在非默认（``nhwc``）时透传，NCHW 的图因此保持与旧版逐字
    相同的属性集合。反向算子自己按布局解释输入形状（REMIND 5.30）。
    """
    out = {k: attrs[k] for k in ("stride", "padding", "dilation", "groups") if k in attrs}
    layout = attrs.get("layout", "nchw")
    if layout != "nchw":
        out["layout"] = layout
    return out


@vjp("conv2d")
def _conv2d(ctx):
    b, g = ctx.b, ctx.g
    x, w = ctx.input(0), ctx.input(1)
    geo = _conv_attrs(ctx.attrs)
    # input_shape / weight_shape 允许带符号 batch：它们是属性，执行时会随符号
    # 绑定一起解析。
    dx = b.add_node(
        "conv2d_input_grad", [g, w], {"input_shape": list(x.type.shape), **geo}
    )
    dw = b.add_node(
        "conv2d_weight_grad", [x, g], {"weight_shape": list(w.type.shape), **geo}
    )
    if len(ctx.node.inputs) < 3:
        return (dx, dw)
    db = sum_axes(b, g, (0, 2, 3))
    return (dx, dw, db)


def _conv_nd_vjp(ctx, op_name: str, bias_axes: Sequence[int]):
    """conv1d / conv3d 共用的反向：几何参数原样透传，只有 bias 归约轴不同。"""
    b, g = ctx.b, ctx.g
    x, w = ctx.input(0), ctx.input(1)
    geo = _conv_attrs(ctx.attrs)
    dx = b.add_node(
        f"{op_name}_input_grad", [g, w], {"input_shape": list(x.type.shape), **geo}
    )
    dw = b.add_node(
        f"{op_name}_weight_grad", [x, g], {"weight_shape": list(w.type.shape), **geo}
    )
    if len(ctx.node.inputs) < 3:
        return (dx, dw)
    return (dx, dw, sum_axes(b, g, bias_axes))


@vjp("conv1d")
def _conv1d(ctx):
    return _conv_nd_vjp(ctx, "conv1d", (0, 2))


@vjp("conv3d")
def _conv3d(ctx):
    return _conv_nd_vjp(ctx, "conv3d", (0, 2, 3, 4))


def _einsum_labels(equation: str):
    lhs, out = equation.split("->")
    return lhs.split(","), out


def _einsum_expand_g(
    b, g, out_sub: str, missing: Sequence[str]
):
    """给 ``dout`` 末尾补上被求和掉的轴的 1 维。

    ``missing`` 里的下标既不在 ``dout``、也不在另一个操作数里——前向把它们
    求和了，所以梯度要沿这些轴广播回原形状。补 1 维后由外层
    ``broadcast_to`` 展开到真实长度；numpy 的 einsum 不会自动把输出里长度
    为 1 的轴放大。
    """
    if not missing:
        return g, out_sub
    shape = list(_static(g, "einsum"))
    expanded = b.add_node("reshape", [g], {"shape": shape + [1] * len(missing)})
    return expanded, out_sub + "".join(missing)


@vjp("einsum")
def _einsum(ctx):
    """显式下标的 einsum 反向，1–2 个操作数。

    对每个操作数，把"输出下标 + 其余操作数"再收缩一次就得到它的梯度；
    只在该操作数里出现、却没出现在输出里的下标会被前向求和掉，梯度沿这些
    轴是常数，先补 1 维再广播回原形状。

    要求操作数与输出都是静态形状：补维/广播的形状要写进图里。
    """
    if "..." in ctx.attrs["equation"]:
        raise NoGradientError(
            "einsum 的 VJP 暂不支持省略号：请把下标写全，"
            "或先把 batch 维 reshape / 拆开再求导"
        )
    if any(
        len(set(term)) != len(term)
        for term in ctx.attrs["equation"].split("->", 1)[0].split(",")
    ):
        raise NoGradientError(
            "einsum 的 VJP 暂不支持同一操作数内的重复下标（对角/迹）："
            "请先用 slice/reshape 抽出对角再求导，或显式写全下标"
        )
    b = ctx.b
    terms, out_sub = _einsum_labels(ctx.attrs["equation"])
    operands = [ctx.input(i) for i in range(len(ctx.node.inputs))]

    if len(operands) == 1:
        a = operands[0]
        target = _static(a, "einsum")
        labels = terms[0]
        missing = [lab for lab in labels if lab not in out_sub]
        grad, ext = _einsum_expand_g(b, ctx.g, out_sub, missing)
        perm = [ext.index(lab) for lab in labels]
        if perm != list(range(len(perm))):
            grad = b.add_node("transpose", [grad], {"perm": perm})
        if missing:
            grad = b.add_node("broadcast_to", [grad], {"shape": list(target)})
        return (grad,)

    if len(operands) != 2:
        raise NoGradientError(
            f"einsum 的 VJP 目前只支持 1–2 个操作数，得到 {len(operands)} 个"
        )

    a, c = operands
    a_sub, c_sub = terms
    shape_a = _static(a, "einsum")
    shape_c = _static(c, "einsum")

    missing_a = [lab for lab in a_sub if lab not in out_sub and lab not in c_sub]
    g_a, ext_a = _einsum_expand_g(b, ctx.g, out_sub, missing_a)
    grad_a = b.add_node(
        "einsum", [g_a, c], {"equation": f"{ext_a},{c_sub}->{a_sub}"}
    )
    if missing_a:
        grad_a = b.add_node("broadcast_to", [grad_a], {"shape": list(shape_a)})

    missing_c = [lab for lab in c_sub if lab not in out_sub and lab not in a_sub]
    g_c, ext_c = _einsum_expand_g(b, ctx.g, out_sub, missing_c)
    grad_c = b.add_node(
        "einsum", [g_c, a], {"equation": f"{ext_c},{a_sub}->{c_sub}"}
    )
    if missing_c:
        grad_c = b.add_node("broadcast_to", [grad_c], {"shape": list(shape_c)})

    return (grad_a, grad_c)


@vjp("one_hot")
def _one_hot(ctx):
    """下标是离散的，没有梯度；返回 None 让反向图跳过这条边。"""
    return (None,)


@vjp("maxpool2d")
def _maxpool2d(ctx):
    """反向节点继承前向的 ``layout``：NHWC 只换排列，窗口与平局语义不变。

    反向算子的参考实现与内核都按 ``layout`` 解释形状，因此这里只需把前向
    的布局原样传下去；``ceil_mode`` 也一并传，否则设备端会用默认 False
    重新算输出尺寸而与 ``dy`` 对不上。
    """
    attrs = {
        k: ctx.attrs[k]
        for k in ("kernel", "stride", "padding", "ceil_mode")
        if k in ctx.attrs
    }
    if ctx.attrs.get("layout", "nchw") != "nchw":
        attrs["layout"] = ctx.attrs["layout"]
    return (ctx.b.add_node("maxpool2d_backward", [ctx.input(0), ctx.g], attrs),)


@vjp("avgpool2d")
def _avgpool2d(ctx):
    """反向节点继承前向的 ``layout`` 与分母口径（``ceil_mode`` /
    ``count_include_pad``），否则设备端会按默认分母重新数格，与 ``dy`` 不匹配。"""
    x = ctx.input(0)
    attrs = {
        k: ctx.attrs[k]
        for k in ("kernel", "stride", "padding", "ceil_mode", "count_include_pad")
        if k in ctx.attrs
    }
    if ctx.attrs.get("layout", "nchw") != "nchw":
        attrs["layout"] = ctx.attrs["layout"]
    return (
        ctx.b.add_node(
            "avgpool2d_backward", [ctx.g], {"input_shape": list(x.type.shape), **attrs}
        ),
    )


@vjp("adaptive_avg_pool2d")
def _adaptive_avg_pool2d(ctx):
    x = ctx.input(0)
    attrs = {k: ctx.attrs[k] for k in ("output_size",) if k in ctx.attrs}
    return (
        ctx.b.add_node(
            "adaptive_avg_pool2d_backward",
            [ctx.g],
            {"input_shape": list(x.type.shape), **attrs},
        ),
    )


@vjp("interpolate")
def _interpolate(ctx):
    """dx 由 ``interpolate_backward`` 散射回来。

    ``input_shape`` 允许带符号 batch（与池化反向一致）：它只是属性，执行时随
    符号绑定一起解析。nearest 与 bilinear 共用同一条规则，模式与对齐口径原样
    透传，避免反向在别的模式下悄悄换成半像素坐标。
    """
    x = ctx.input(0)
    attrs = {
        k: ctx.attrs[k]
        for k in (
            "size",
            "scale_factor",
            "recompute_scale_factor",
            "mode",
            "align_corners",
            "antialias",
        )
        if k in ctx.attrs
    }
    return (
        ctx.b.add_node(
            "interpolate_backward", [ctx.g], {"input_shape": list(x.type.shape), **attrs}
        ),
    )


# conv / pool 的反向算子只有一阶规则。给它们留 None 会让"对反向图再求导"
# 变成静默的二阶零；这里不写 vjp（=缺规则），引擎会明确报 NoGradientError。


# --------------------------------------------------------------------------
# 归一化 / 归约
# --------------------------------------------------------------------------


@vjp("softmax")
def _softmax(ctx):
    b, g, y = ctx.b, ctx.g, ctx.output
    axis = ctx.attrs.get("axis", -1)
    s = b.add_node(
        "reduce_sum", [b.add_node("mul", [g, y])], {"axis": axis, "keepdims": True}
    )
    dx = b.add_node("mul", [y, b.add_node("sub", [g, s])])
    if len(ctx.node.inputs) > 1:
        # 第二输入是融合 pass 产生的标量缩放：d/dx 要多乘一次 scale。
        # 对 scale 本身不给梯度——它是常量属性被提升成输入的结果，
        # 训练时不应更新它（ADR-010 的融合只发生在推理图里）。
        return (b.add_node("mul", [dx, ctx.input(1)]), None)
    return (dx,)


@vjp("logsumexp")
def _logsumexp(ctx):
    """``dx = g ⊙ softmax(x, axis)``。

    ``d/dx_j log(Σ exp(x)) = exp(x_j) / Σ exp(x)``，也就是同轴 softmax；
    数值稳定性由 softmax 自己的减最大值负责，这里不需要再减一次。``keepdims``
    为假时 ``g`` 少一维，先 reshape 把那一维补回 1 再广播——不能直接
    ``broadcast_to``：目标形状中间多出的维度按右对齐规则对不上。
    """
    b, g = ctx.b, ctx.g
    x = ctx.input(0)
    axis = int(ctx.attrs.get("axis", -1)) % x.type.rank
    s = b.add_node("softmax", [x], {"axis": axis})
    if not ctx.attrs.get("keepdims", False):
        shape = list(g.type.shape)
        shape.insert(axis, 1)
        g = b.add_node("reshape", [g], {"shape": shape})
    g = b.add_node("broadcast_to", [g], {"shape": list(x.type.shape)})
    return (b.add_node("mul", [g, s]),)


def _sum_to_mask(b, ds, mask):
    """把加性偏置的梯度沿被广播的轴求和回 ``mask`` 的形状。

    ``mask`` 的语义是"加在分数上的偏置"，不是"结构性常量"：可学习的相对位置
    偏置就是这一路的正常用法，所以数学上必须给梯度。只有形状不可静态判定
    （``ds`` 含符号维、或需要增加维度）时才返回 None——那需要运行期形状表达式，
    与 conv 拒绝符号维是同一条理由；返回 None 而不是猜一个形状，是因为
    "这个输入不该训练"是调用者的角色判断，不该由数学算子替它决定。
    """
    shape = tuple(ds.type.shape)
    want = tuple(mask.type.shape)
    if len(shape) != len(want):
        return None
    axes = []
    for i, (d, w) in enumerate(zip(shape, want)):
        if w == d:
            continue
        if w == 1:
            axes.append(i)
            continue
        return None
    if not axes:
        return ds
    if not ds.type.is_static:
        return None
    for axis in axes:
        ds = _sum_axis_keep(b, ds, axis)
    return ds


ATTENTION_BACKWARD_CHUNK_ROWS = 128
"""反向重算时沿 query 序列维一次算多少行。

反向图是"复用已有算子重算中间量"，所以峰值不取决于总计算量，而取决于
**同时活着**的 ``(...,S,T)`` 缓冲数：整块重算时分数、概率、``dp``、``ds``
在一段区间里并存（5.117 量到 3.4 份）。按 query 行切块后，这些缓冲缩成
``(块行数, T)``，块贡献完就被 liveness 回收，峰值降到"每块一份"量级。

切块只影响乘法顺序，不改变语义：softmax 沿 key 维归一化，各行互相独立，
所以任意切分都逐位等价（同一后端上）。
"""


def _slice_rows(b, value, start: int, stop: int):
    """沿倒数第二维（序列维）切出一段行。"""
    return b.add_node("slice", [value], {"dim": -2, "start": start, "stop": stop})


def _repeat_kv_like(b, x, q):
    """GQA：把 ``(..., KV, T, D)`` 的 k/v 按组重复成 q 的头数。

    用 ``reshape`` + ``broadcast_to`` 表达，和参考实现的 ``np.repeat`` 完全
    等价：先在头后面插一个长度为 1 的组维，再广播到 ``group``，最后合成
    ``(..., KV*group, T, D)``。反向时对应的归约见 :func:`_reduce_kv_group`。
    """
    xs, qs = tuple(x.type.shape), tuple(q.type.shape)
    if xs[-3] == qs[-3]:
        # 头数相同（含普通 MHA / cross attention 的 S≠T）：不需要重复。
        return x
    kv, h = xs[-3], qs[-3]
    if not isinstance(kv, int) or not isinstance(h, int) or kv <= 0 or h % kv:
        raise NoGradientError(
            f"attention 的 GQA 反向需要静态头数，得到 {xs} 与 {qs}；"
            "请把 head 维写成具体数字"
        )
    group = h // kv
    base = list(xs[:-3])
    x = b.add_node("reshape", [x], {"shape": base + [kv, 1] + list(xs[-2:])})
    x = b.add_node(
        "broadcast_to", [x], {"shape": base + [kv, group] + list(xs[-2:])}
    )
    return b.add_node("reshape", [x], {"shape": list(qs)})


def _reduce_kv_group(b, grad, kv_shape):
    """把 ``(..., H, T, D)`` 的 dk/dv 按组归约回 ``(..., KV, T, D)``。

    与 :func:`_repeat_kv_like` 互为伴随：组内每个 q head 都对同一个 kv head
    有贡献，梯度沿组维求和。
    """
    gs, ks = tuple(grad.type.shape), tuple(kv_shape)
    if gs[-3] == ks[-3]:
        return grad
    h, kv = gs[-3], ks[-3]
    if not isinstance(h, int) or not isinstance(kv, int) or kv <= 0 or h % kv:
        raise NoGradientError(
            f"attention 的 GQA 反向需要静态头数，得到 {gs} 与 {ks}；"
            "请把 head 维写成具体数字"
        )
    group = h // kv
    shaped = b.add_node(
        "reshape", [grad], {"shape": list(gs[:-3]) + [kv, group] + list(gs[-2:])}
    )
    return b.add_node("reduce_sum", [shaped], {"axis": -3, "keepdims": False})


def _attention_causal_gate(b, scores, dtype, rows: int, row_offset: int, total_s: int, t_len: int):
    """把被因果掩掉的分数置成有限大负数，返回新的 scores。

    用 ``where`` 而不是加性偏置：``T < S`` 时前 ``S-T`` 行整行被禁，加性偏置
    会保留原分数、让 softmax 变成非均匀分布；置成同一个大负数才和参考实现
    与前向内核的语义一致。负数取该 dtype 的最小有限值：f16 表示不了 -1e9。
    """
    s_idx = np.arange(row_offset, row_offset + rows)
    blocked = np.arange(t_len)[None, :] > (s_idx[:, None] + (t_len - total_s))
    cond = b.constant(
        False, dtype=DType.BOOL, shape=(rows, t_len), data=blocked.tolist()
    )
    neg = b.constant(np.finfo(dtype.np_dtype).min / 4.0, dtype=dtype)
    return b.add_node("where", [cond, neg, scores])


def _attention_block(
    b, q, k, v, g, mask, scale, p, seed, dtype, kt, vt,
    causal=False, row_offset=0, total_s=0,
):
    """一个 query 行块上的反向重算。

    返回 ``(dq, dk, dv, dmask)``；``dmask`` 在 mask 不需要梯度时为 None。
    ``kt`` / ``vt`` 是 k、v 的转置，由调用方建一次共用——切块后若每块都
    再转置一次，同一份转置会被算 N 遍。``row_offset`` / ``total_s`` 只在
    ``causal`` 时用到：前者是这一块在整个序列里的起始行，后者是全局 S。
    """
    scores = b.add_node("matmul", [q, kt])
    scores = b.add_node("mul", [scores, _const(b, scale, dtype)])
    if mask is not None:
        scores = b.add_node("add", [scores, mask])
    if causal:
        if not isinstance(q.type.shape[-2], int) or not isinstance(k.type.shape[-2], int):
            raise NoGradientError(
                "attention 的 causal 反向需要静态序列长度；"
                f"得到 q={q.type.shape}、k={k.type.shape}"
            )
        scores = _attention_causal_gate(
            b,
            scores,
            dtype,
            int(q.type.shape[-2]),
            row_offset,
            total_s,
            int(k.type.shape[-2]),
        )
    probs = b.add_node("softmax", [scores], {"axis": -1})

    applied, keep = probs, None
    if p > 0.0:
        keep = b.add_node("dropout_mask", [probs], {"p": p, "seed": seed})
        applied = b.add_node("mul", [probs, keep])

    dv = b.add_node("matmul", [_transpose_last_two(b, applied), g])
    dp = b.add_node("matmul", [g, vt])
    if keep is not None:
        dp = b.add_node("mul", [dp, keep])

    # softmax 的 VJP：ds = p * (dp - sum(dp * p))
    total = b.add_node(
        "reduce_sum",
        [b.add_node("mul", [dp, probs])],
        {"axis": -1, "keepdims": True},
    )
    ds = b.add_node("mul", [probs, b.add_node("sub", [dp, total])])

    # 缩放是乘在分数上的常数，链式法则要再乘一次
    scaled = b.add_node("mul", [ds, _const(b, scale, dtype)])
    dq = b.add_node("matmul", [scaled, k])
    dk = b.add_node("matmul", [_transpose_last_two(b, scaled), q])
    dmask = _sum_to_mask(b, ds, mask) if mask is not None else None
    return dq, dk, dv, dmask


def _attention_chunk_rows(q) -> Optional[int]:
    """返回按行切块的行数；不该切块（或切不了）时返回 ``None``。

    切不了的情况只有符号序列维：``slice`` 的区间要静态整数，而运行期
    形状表达式 IR 还没有（与 conv 拒绝符号维同一条理由）。这类图退回整块
    重算，语义完全一致，只是峰值按 5.117 的口径。
    """
    shape = q.type.shape
    if not isinstance(shape[-2], int):
        return None
    if int(shape[-2]) <= ATTENTION_BACKWARD_CHUNK_ROWS:
        return None
    return ATTENTION_BACKWARD_CHUNK_ROWS


@vjp("attention")
def _attention(ctx):
    """融合注意力的反向：完全由已有 PORTABLE 算子组合出来。

    前向是 ``softmax(q k^T * scale [+ mask]) @ v``，中间量（分数、概率）在
    反向图里按同样步骤重算——这是"反向图自包含"的既定做法：代价是重复
    计算，收益是 attention 不需要反向专用内核，随便哪个能跑 ``matmul`` /
    ``softmax`` 的后端都能跑它的反向。

    链式展开四步：
    ``dv = p^T dy``、``dp = dy v^T``、``ds = p * (dp - sum(dp*p))``、
    ``dq = (ds*scale) k``、``dk = (ds*scale)^T q``。

    dropout 作用在概率上，反向要按同一 ``(p, seed)`` 重建掩码；
    ``dropout_mask`` 对输入没有梯度，被乘掉的那一份由乘法那条边负责。

    序列维够长时按行分块重算（见 ``ATTENTION_BACKWARD_CHUNK_ROWS``）：
    ``dq`` 与 mask 梯度沿行维 ``concat`` 回去，``dk`` / ``dv`` 沿块累加。
    行之间互不影响，所以分块与整块在同一后端上逐位等价。
    """
    b, g = ctx.b, ctx.g
    q, k, v = ctx.input(0), ctx.input(1), ctx.input(2)
    dtype = q.type.dtype
    scale = float(ctx.attrs.get("scale", 1.0))
    mask = ctx.input(3) if len(ctx.node.inputs) > 3 else None
    p = float(ctx.attrs.get("dropout", 0.0))
    seed = int(ctx.attrs.get("seed", 0))
    causal = bool(ctx.attrs.get("causal", False))

    # GQA：块内的 matmul 需要 k/v 与 q 头数一致，这里先做视图级重复；
    # dk/dv 在最后按组归约回原来的 kv 头数（重复的伴随）。
    k_rep = _repeat_kv_like(b, k, q)
    v_rep = _repeat_kv_like(b, v, q)
    kt = _transpose_last_two(b, k_rep)
    vt = _transpose_last_two(b, v_rep)
    total_s = int(q.type.shape[-2]) if isinstance(q.type.shape[-2], int) else -1

    size = _attention_chunk_rows(q)
    if p > 0.0:
        # dropout 掩码按"输入的形状 + seed"重建：切块后每块的掩码是另一组
        # 采样，与整块图不再给出同一结果。"同 seed 同结果"是 5.29 的约定，
        # 不能让一次显存优化悄悄换掉它——所以带 dropout 的反向退回整块。
        size = None
    rows = int(q.type.shape[-2]) if size is not None else 0
    mask_rows = None
    if size is not None and mask is not None:
        # mask 的序列维要么等于 S（逐行不同），要么是 1（广播）：前者按行切，
        # 后者整块复用；其余形状 _sum_to_mask 本来就给不出梯度，走整块路径
        # 让那条规则自己判断。
        if mask.type.is_static and int(mask.type.shape[-2]) in (1, rows):
            mask_rows = int(mask.type.shape[-2])
        else:
            size = None

    if size is None:
        dq, dk, dv, dmask = _attention_block(
            b, q, k_rep, v_rep, g, mask, scale, p, seed, dtype, kt, vt,
            causal=causal, row_offset=0, total_s=total_s,
        )
    else:
        dq_parts, dmask_parts = [], []
        dk = dv = None
        for start in range(0, rows, size):
            stop = min(start + size, rows)
            m_c = None
            if mask is not None:
                m_c = mask if mask_rows == 1 else _slice_rows(b, mask, start, stop)
            dq_c, dk_c, dv_c, dm_c = _attention_block(
                b,
                _slice_rows(b, q, start, stop),
                k_rep,
                v_rep,
                _slice_rows(b, g, start, stop),
                m_c,
                scale,
                p,
                seed,
                dtype,
                kt,
                vt,
                causal=causal,
                row_offset=start,
                total_s=total_s,
            )
            dq_parts.append(dq_c)
            dk = dk_c if dk is None else b.add_node("add", [dk, dk_c])
            dv = dv_c if dv is None else b.add_node("add", [dv, dv_c])
            if m_c is not None:
                dmask_parts.append(dm_c)
        if len(dq_parts) == 1:
            dq = dq_parts[0]
        else:
            dq = b.add_node("concat", dq_parts, {"axis": -2})
        if not dmask_parts:
            dmask = None
        elif any(part is None for part in dmask_parts):
            dmask = None
        elif mask_rows == rows and len(dmask_parts) > 1:
            dmask = b.add_node("concat", dmask_parts, {"axis": -2})
        else:
            # 广播 mask：每块贡献形状都是 (...,1,T)，按块相加
            dmask = dmask_parts[0]
            for part in dmask_parts[1:]:
                dmask = b.add_node("add", [dmask, part])

    # 头以外的批维在 attention 里不允许广播（见 _infer_attention），只有 GQA
    # 的 kv 头数可能比 q 少，梯度在组维上求和归约回去。
    grads = [
        dq,
        _reduce_kv_group(b, dk, k.type.shape),
        _reduce_kv_group(b, dv, v.type.shape),
    ]
    if mask is not None:
        grads.append(dmask)
    return tuple(grads)


@vjp("layernorm")
def _layernorm(ctx):
    b, g = ctx.b, ctx.g
    x0, gamma, beta = ctx.input(0), ctx.input(1), ctx.input(2)
    has_residual = len(ctx.node.inputs) == 4
    # 融合形态 layernorm(x, gamma, beta, residual) 的归一化对象是 x + residual；
    # 反向图里重算这一次加法，规则因此仍然只依赖输入（与 gelu 的"复算"同一条约定）。
    x = b.add_node("add", [x0, ctx.input(3)]) if has_residual else x0
    raw_axes = ctx.attrs.get("axes", (-1,))
    axes = (raw_axes,) if isinstance(raw_axes, int) else tuple(raw_axes)
    eps = float(ctx.attrs.get("eps", 1e-5))

    shape = tuple(x.type.shape)
    r = len(shape)
    norm = tuple(a % r for a in axes)
    # 只有归一化轴上的元素数要写进图里；batch / 序列维可以是符号，反向图里
    # 它们的长度不参与任何常量计算。
    if any(not isinstance(shape[a], int) for a in norm):
        raise NoGradientError(
            f"layernorm 的反向需要归一化轴静态（每行元素数要写进图里），"
            f"但 %{x.name} 的类型是 {x.type}"
        )
    count = _prod(shape[a] for a in norm)
    inv_n = _const(b, 1.0 / count, x.type.dtype)
    one = _const(b, 1.0, x.type.dtype)

    mean = b.add_node(
        "mul", [b.add_node("reduce_sum", [x], {"axis": list(norm), "keepdims": True}), inv_n]
    )
    xc = b.add_node("sub", [x, mean])
    var = b.add_node(
        "mul",
        [
            b.add_node(
                "reduce_sum",
                [b.add_node("mul", [xc, xc])],
                {"axis": list(norm), "keepdims": True},
            ),
            inv_n,
        ],
    )
    inv_std = b.add_node(
        "div", [one, b.add_node("sqrt", [b.add_node("add", [var, _const(b, eps, x.type.dtype)])])]
    )
    xhat = b.add_node("mul", [xc, inv_std])

    # gamma / beta 的形状是"归一化轴上的长度"，所以要对**其余所有轴**求和。
    # 参数本身可能被广播（标量 gamma/beta 也合法）：最后必须归约到它的
    # 实际形状，否则梯度是 (C,) 而参数是 ()，求和/更新会直接报形状不一致。
    rest = tuple(i for i in range(r) if i not in norm)
    dbeta = sum_to(b, sum_axes(b, g, rest), beta.type.shape)
    dgamma = sum_to(b, sum_axes(b, b.add_node("mul", [g, xhat]), rest), gamma.type.shape)

    dhat = b.add_node("mul", [g, gamma])
    m1 = b.add_node(
        "mul",
        [
            b.add_node("reduce_sum", [dhat], {"axis": list(norm), "keepdims": True}),
            inv_n,
        ],
    )
    m2 = b.add_node(
        "mul",
        [
            b.add_node(
                "reduce_sum",
                [b.add_node("mul", [dhat, xhat])],
                {"axis": list(norm), "keepdims": True},
            ),
            inv_n,
        ],
    )
    dx = b.add_node(
        "mul",
        [inv_std, b.add_node("sub", [b.add_node("sub", [dhat, m1]), b.add_node("mul", [xhat, m2])])],
    )
    if has_residual:
        # y = LayerNorm(x + r)：dL/dx 与 dL/dr 相同。
        return (dx, dgamma, dbeta, dx)
    return (dx, dgamma, dbeta)


@vjp("batch_norm")
def _batch_norm(ctx):
    """BN 的反向：统计量由输入重算，不缓存前向的 mean/var。

    与 gelu / layernorm 同一条约定：规则只依赖输入与 attrs，不依赖前向的
    运行期中间值，反向图因此是自包含、可序列化的。代价是再走两遍归约。

    所有归约都经 ``sum_axes``（transpose + 二维化 + 最后一维求和），
    这样 CUDA 的 ``reduce_sum`` 只需支持最后一维就能承接整张反向图。
    含符号维时会由 ``_static`` 明确报错——BN 的反向需要知道每通道的元素数。
    """
    b, g = ctx.b, ctx.g
    x, gamma = ctx.input(0), ctx.input(1)
    shape = _static(x, "batch_norm")
    r = len(shape)
    axis = int(ctx.attrs.get("axis", 1)) % r
    eps = float(ctx.attrs.get("eps", 1e-5))
    red = tuple(i for i in range(r) if i != axis)
    count = _prod(shape[i] for i in red)
    dtype = x.type.dtype
    inv_m = _const(b, 1.0 / count, dtype)
    one = _const(b, 1.0, dtype)
    keep_shape = [1 if i in red else d for i, d in enumerate(shape)]

    def red_keep(value):
        return b.add_node("reshape", [sum_axes(b, value, red)], {"shape": keep_shape})

    mean = b.add_node("mul", [red_keep(x), inv_m])
    xc = b.add_node("sub", [x, mean])
    var = b.add_node("mul", [red_keep(b.add_node("mul", [xc, xc])), inv_m])
    inv_std = b.add_node(
        "div", [one, b.add_node("sqrt", [b.add_node("add", [var, _const(b, eps, dtype)])])]
    )
    xhat = b.add_node("mul", [xc, inv_std])

    # gamma/beta 是 (C,)，先广播到通道轴；这与 CUDA 内核只接 (C,) 的约束一致
    gshape = [1] * r
    gshape[axis] = shape[axis]
    gamma_b = b.add_node("reshape", [gamma], {"shape": gshape})

    param_shape = list(gamma.type.shape)
    dbeta = b.add_node("reshape", [sum_axes(b, g, red)], {"shape": param_shape})
    dgamma = b.add_node(
        "reshape", [sum_axes(b, b.add_node("mul", [g, xhat]), red)], {"shape": param_shape}
    )

    dxhat = b.add_node("mul", [g, gamma_b])
    sum_dxhat = red_keep(dxhat)
    sum_dxhat_xhat = red_keep(b.add_node("mul", [dxhat, xhat]))
    t = b.add_node(
        "sub",
        [
            b.add_node("sub", [b.add_node("mul", [_const(b, float(count), dtype), dxhat]), sum_dxhat]),
            b.add_node("mul", [xhat, sum_dxhat_xhat]),
        ],
    )
    dx = b.add_node("mul", [t, b.add_node("mul", [inv_std, inv_m])])
    return (dx, dgamma, dbeta)


@vjp("rmsnorm")
def _rmsnorm(ctx):
    """RMSNorm 的导数。

    记 ``s = mean(x^2)``、``r = sqrt(s + eps)``、``n`` 为归一化轴上的元素数：

        dgamma_i = sum_{其余轴} g_i * x_i / r
        dx_i     = (g_i * gamma_i) / r
                   - x_i * (sum_j g_j gamma_j x_j) / (n * r^3)

    第二项来自 ``r`` 本身依赖全部 x：``d(1/r)/dx_j = -x_j / (n * r^3)``。
    少了它梯度形状仍然正确，但数值会偏——这类错误只有数值对拍能抓到。
    """
    b, g = ctx.b, ctx.g
    x, gamma = ctx.input(0), ctx.input(1)
    raw_axes = ctx.attrs.get("axes", (-1,))
    axes = (raw_axes,) if isinstance(raw_axes, int) else tuple(raw_axes)
    eps = float(ctx.attrs.get("eps", 1e-6))

    shape = tuple(x.type.shape)
    r = len(shape)
    norm = tuple(a % r for a in axes)
    if any(not isinstance(shape[a], int) for a in norm):
        raise NoGradientError(
            f"rmsnorm 的反向需要归一化轴静态（每行元素数要写进图里），"
            f"但 %{x.name} 的类型是 {x.type}"
        )
    count = _prod(shape[a] for a in norm)
    dt = x.type.dtype
    one = _const(b, 1.0, dt)

    ms = b.add_node(
        "mul",
        [
            b.add_node(
                "reduce_sum",
                [b.add_node("mul", [x, x])],
                {"axis": list(norm), "keepdims": True},
            ),
            _const(b, 1.0 / count, dt),
        ],
    )
    inv_r = b.add_node(
        "div", [one, b.add_node("sqrt", [b.add_node("add", [ms, _const(b, eps, dt)])])]
    )

    rest = tuple(i for i in range(r) if i not in norm)
    # 同 layernorm：gamma 可以被广播成标量，梯度要归约回它的实际形状。
    dgamma = sum_to(
        b,
        sum_axes(b, b.add_node("mul", [b.add_node("mul", [g, x]), inv_r]), rest),
        gamma.type.shape,
    )

    dgx = b.add_node("mul", [g, gamma])
    dx_first = b.add_node("mul", [inv_r, dgx])
    total = b.add_node(
        "reduce_sum",
        [b.add_node("mul", [dgx, x])],
        {"axis": list(norm), "keepdims": True},
    )
    denom = b.add_node(
        "mul",
        [_const(b, float(count), dt), b.add_node("add", [ms, _const(b, eps, dt)])],
    )
    coef = b.add_node("div", [inv_r, denom])
    dx = b.add_node(
        "sub", [dx_first, b.add_node("mul", [b.add_node("mul", [x, total]), coef])]
    )
    return (dx, dgamma)


@vjp("reduce_sum")
def _reduce_sum(ctx):
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    if x.type.dtype is DType.BOOL:
        # 构图期 ``_infer_reduce`` 已经拒绝 bool；这里兜反序列化进来的旧图。
        # 放行会让反向的"梯度广播回掩码形状"静默通过，而 bool 梯度本身
        # 没有定义——宁可显式失败。
        raise ValueError(
            "reduce_sum 的输入是 bool，没有梯度；判定请用 reduce_all / reduce_any，"
            "计数请先 cast 到 f32"
        )
    # 归约的反向只需要"把梯度广播回原形状"，逐维保持原样即可：静态维与符号维
    # 走同一条路。reshape 的目标可以含裸符号，broadcast_to 也已接受符号目标。
    shape = tuple(x.type.shape)
    raw_axes = ctx.attrs.get("axis", -1)
    axes = (raw_axes,) if isinstance(raw_axes, int) else tuple(raw_axes)
    norm = {a % len(shape) for a in axes}
    if not ctx.attrs.get("keepdims", False):
        mid = [1 if i in norm else d for i, d in enumerate(shape)]
        g = b.add_node("reshape", [g], {"shape": mid})
    return (_expand_to(b, g, shape),)


def _reduce_info(ctx):
    """归约类规则共用的 (输入形状, 归一化轴, keepdims)。形状允许含符号维。"""
    shape = tuple(ctx.input(0).type.shape)
    raw_axes = ctx.attrs.get("axis", -1)
    axes = (raw_axes,) if isinstance(raw_axes, int) else tuple(raw_axes)
    norm = tuple(sorted({a % len(shape) for a in axes}))
    return shape, norm, bool(ctx.attrs.get("keepdims", False))


def _keepdims_shape(shape, norm):
    return [1 if i in norm else d for i, d in enumerate(shape)]


@vjp("reduce_mean")
def _reduce_mean(ctx):
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    shape, norm, keepdims = _reduce_info(ctx)
    mid = _keepdims_shape(shape, norm)
    if not keepdims:
        g = b.add_node("reshape", [g], {"shape": mid})

    if all(isinstance(shape[a], int) for a in norm):
        count = 1
        for a in norm:
            count *= shape[a]
        scaled = b.add_node("mul", [g, _const(b, 1.0 / count, x.type.dtype)])
    else:
        # 归约轴含符号维：计数只能在执行期算。用"把标量 1 广播成 mid 形状再
        # 沿归约轴求和"得到与梯度同形的计数张量——它只取决于形状，与输入值
        # 无关（不能用 exp(x-x) 之类的技巧：x 含 inf 时会污染计数）。
        one = _const(b, 1.0, x.type.dtype)
        ones = b.add_node("broadcast_to", [one], {"shape": list(mid)})
        count = b.add_node(
            "reduce_sum", [ones], {"axis": list(norm), "keepdims": True}
        )
        scaled = b.add_node("div", [g, count])
    return (_expand_to(b, scaled, shape),)


@vjp("reduce_max")
def _reduce_max(ctx):
    b, g, x = ctx.b, ctx.g, ctx.input(0)
    shape, norm, keepdims = _reduce_info(ctx)
    if keepdims:
        m = ctx.output
    else:
        mid = _keepdims_shape(shape, norm)
        g = b.add_node("reshape", [g], {"shape": mid})
        m = b.add_node("reshape", [ctx.output], {"shape": mid})
    # max 的梯度是"均分给所有取到最大值的元素"（PyTorch 的约定）。
    # mask 由 ``1 - step(m - x)`` 得到：step 是严格大于，所以只有差为 0
    # 的位置留下 1，既不需要阈值，也不引入近似。
    one = _const(b, 1.0, x.type.dtype)
    mask = b.add_node(
        "sub", [one, b.add_node("step", [b.add_node("sub", [m, x])])]
    )
    count = b.add_node(
        "reduce_sum", [mask], {"axis": list(norm), "keepdims": True}
    )
    dx = b.add_node("mul", [b.add_node("div", [g, count]), mask])
    return (_expand_to(b, dx, shape),)


# --------------------------------------------------------------------------
# 形状 / 类型 / 索引
# --------------------------------------------------------------------------


@vjp("reshape")
def _reshape(ctx):
    target = list(ctx.input(0).type.shape)
    return (ctx.b.add_node("reshape", [ctx.g], {"shape": target}),)


@vjp("transpose")
def _transpose(ctx):
    perm = tuple(int(p) for p in ctx.attrs["perm"])
    inv = [0] * len(perm)
    for pos, src in enumerate(perm):
        inv[src] = pos
    return (ctx.b.add_node("transpose", [ctx.g], {"perm": inv}),)


@vjp("broadcast_to")
def _broadcast_to(ctx):
    return (sum_to(ctx.b, ctx.g, ctx.input(0).type.shape),)


@vjp("cast")
def _cast(ctx):
    target = ctx.input(0).type.dtype
    if target is DType.BOOL or ctx.g.type.dtype is DType.BOOL:
        # bool 是离散类型，两个方向都没有梯度：f32 -> bool 是"非零即真"，
        # 反向若把上游的 0/1 掩码当成梯度传回去，等于凭空造了一个梯度。
        raise ValueError(
            "cast 的源或目标是 bool，没有梯度；"
            "掩码不要进损失，或在 cast 之前就把这条支路从求导链上摘掉"
        )
    if ctx.g.type.dtype == target:
        # 上游梯度已经是输入的类型：这一步 cast 是恒等。建成节点只会在
        # 反向图里多一次 kernel launch（混精里成片出现），直接透传。
        return (ctx.g,)
    return (ctx.b.add_node("cast", [ctx.g], {"dtype": target.value}),)


@vjp("slice")
def _slice(ctx):
    b = ctx.b
    x = ctx.input(0)
    dim = int(ctx.attrs["dim"]) % x.type.rank
    dim_len = _static_axis(x, dim, "slice")
    start = int(ctx.attrs.get("start", 0))
    stop = ctx.attrs.get("stop")
    stop = dim_len if stop is None else int(stop)
    return (
        b.add_node(
            "pad",
            [ctx.g],
            {"dim": dim, "before": start, "after": dim_len - stop},
        ),
    )


@vjp("pad")
def _pad(ctx):
    b = ctx.b
    g = ctx.g
    dim = int(ctx.attrs["dim"]) % g.type.rank
    dim_len = _static_axis(g, dim, "pad")
    before = int(ctx.attrs.get("before", 0))
    after = int(ctx.attrs.get("after", 0))
    stop = dim_len - after
    return (
        b.add_node("slice", [g], {"dim": dim, "start": before, "stop": stop}),
    )


@vjp("concat")
def _concat(ctx):
    """按各段长度切片回去。

    不需要新的"split"算子：concat 的每一段长度在构图期已知（infer 强制拼接维
    静态），``slice`` 恰好是它的逆运算，两个方向都已经是 PORTABLE 语义。
    """
    b = ctx.b
    ax = int(ctx.attrs.get("axis", 0)) % ctx.output.type.rank
    grads = []
    start = 0
    for i in range(len(ctx.node.inputs)):
        size = _static_axis(ctx.input(i), ax, "concat")
        grads.append(
            b.add_node("slice", [ctx.g], {"dim": ax, "start": start, "stop": start + size})
        )
        start += size
    return tuple(grads)


@vjp("repeat_interleave")
def _repeat_interleave(ctx):
    """反向把相邻的 ``repeats`` 个梯度加起来。

    ``reshape`` 把重复轴拆成 ``(n, repeats)``，再沿新轴 ``reduce_sum``——
    两个算子都已是 PORTABLE 语义，不需要新增 scatter。被重复的轴必须静态，
    这由 ``repeat_interleave`` 的 infer 在构图期保证，所以这里直接按形状拆。
    """
    b = ctx.b
    x = ctx.input(0)
    axis = int(ctx.attrs.get("axis", -1)) % x.type.rank
    repeats = int(ctx.attrs["repeats"])
    axis_len = _static_axis(x, axis, "repeat_interleave")
    split = list(x.type.shape[:axis]) + [axis_len, repeats] + list(x.type.shape[axis + 1 :])
    grouped = b.add_node("reshape", [ctx.g], {"shape": split})
    return (
        b.add_node("reduce_sum", [grouped], {"axis": axis + 1, "keepdims": False}),
    )


@vjp("atan2")
def _atan2(ctx):
    """``atan2(a, b)``：``d/da = b/(a²+b²)``，``d/db = -a/(a²+b²)``。

    在 ``(0, 0)`` 处分母为 0，梯度是 nan——这是数学事实（该点方向未定义），
    与 torch / numpy 一致，不做保护性截断。
    """
    b = ctx.b
    a, other = ctx.input(0), ctx.input(1)
    g = ctx.g
    denom = b.add(b.mul(a, a), b.mul(other, other))
    return (
        b.div(b.mul(g, other), denom),
        b.neg(b.div(b.mul(g, a), denom)),
    )


@vjp("remainder")
def _remainder(ctx):
    """``d/da = 1``，``d/db = -floor(a/b)``（torch.remainder 的口径）。

    ``floor(a/b)`` 在 ``b == 0`` 处是 inf，梯度随之为 inf/nan；这与 PyTorch
    的行为一致，不做额外拦截。
    """
    b = ctx.b
    a, other = ctx.input(0), ctx.input(1)
    return (ctx.g, b.mul(ctx.g, b.neg(b.floor(b.div(a, other)))))


@vjp("embedding")
def _embedding(ctx):
    table = ctx.input(0)
    shape = _static(table, "embedding")
    return (
        ctx.b.add_node(
            "embedding_backward", [ctx.g, ctx.input(1)], {"table_shape": list(shape)}
        ),
        None,
    )


@vjp("gather")
def _gather(ctx):
    """``gather`` 只对 x 求导：下标是整型，梯度沿被选中的位置散射回去。

    ``x_shape`` 必须静态：反向节点的属性要把每一维写死（与 embedding 的
    ``table_shape`` 同一条理由），含符号维时直接报"没有定义梯度"，而不是
    在运行期拿绑定后的形状去拼一个与图不符的属性。
    """
    shape = _static(ctx.input(0), "gather")
    dim = int(ctx.attrs.get("dim", -1))
    if dim < 0:
        dim += len(shape)
    return (
        ctx.b.add_node(
            "gather_backward",
            [ctx.g, ctx.input(1)],
            {"x_shape": list(shape), "dim": dim},
        ),
        None,
    )


@vjp("gather_backward")
def _gather_backward(ctx):
    """散射累加对 ``dy`` 的梯度：按同一下标把 ``dout`` gather 回来。

    前向 ``out[x_shape][idx] += dy`` 对 ``dy`` 是线性的，VJP 就是
    ``gather(dout, idx, dim)``；它与 ``gather`` 的 VJP 互为转置，所以
    二阶导也自动闭合。``gather_backward`` 自身要求除 ``dim`` 外各维与
    ``x_shape`` 相等，因此 ``dout``（``x_shape`` 形状）与 ``idx`` 在这些
    维天然一致，直接 gather 即可。
    """
    shape = _static(ctx.g, "gather_backward")
    dim = int(ctx.attrs.get("dim", -1))
    if dim < 0:
        dim += len(shape)
    return (
        ctx.b.add_node("gather", [ctx.g, ctx.input(1)], {"dim": dim}),
        None,
    )


@vjp("cross_entropy")
def _cross_entropy(ctx):
    """交叉熵对 logits 的梯度是 ``(softmax - onehot) * dloss``。

    专门的反向算子而不是"softmax + 散射 + 逐元素"拼出来的图：拼法要么
    物化一份与 logits 同大的 softmax，要么走一次 gather_backward 的散射。
    融合实现两次扫过 logits，中间量只有每行的 max / sum。
    """
    return (
        ctx.b.add_node(
            "cross_entropy_backward", [ctx.input(0), ctx.input(1), ctx.g]
        ),
        None,
    )


@vjp("sparse_linear")
def _sparse_linear(ctx):
    """事件驱动稀疏线性：``weights`` 与 ``values`` 都有梯度。

    前向对 ``values`` 是线性的（``out[s] = Σ_e values[e] * W[idx[e]]``），所以

        dvalues[e] = dout[s(e), :] · W[idx[e], :]

    每个事件只出现一次，这条梯度是**逐事件独立**的，不需要 ``add.at`` 式的
    重复下标累加。它与权重梯度的方向正好相反：权重是"把事件散射回行"（会撞
    行、要原子加），这里是"把每行收回来"（不撞事件、直接写）。

    为什么不做成"散射进稠密 ``(S, K)`` 的 dspikes"：那需要 ``(S, K)`` 的缓冲与
    原子加，正好把前向省下来的稠密脉冲矩阵又在反向造回来。事件形态的梯度
    长度就是 ``E``，交给 ``spike`` 之类的上游算子按事件处理即可。

    ``indices`` / ``offsets`` 是整数索引，没有梯度。``rows`` 只能由属性带过来：
    反向图里没有 ``weights`` 这个输入，而散射内核必须知道行数才能检查越界。
    """
    shape = _static(ctx.input(0), "sparse_linear")
    dvalues = ctx.b.add_node(
        "sparse_linear_values_grad",
        [ctx.g, ctx.input(0), ctx.input(1), ctx.input(3)],
    )
    return (
        ctx.b.add_node(
            "sparse_linear_weight_grad",
            [ctx.g, ctx.input(1), ctx.input(2), ctx.input(3)],
            {"rows": int(shape[0])},
        ),
        None,
        dvalues,
        None,
    )


@vjp("spike_linear")
def _spike_linear(ctx):
    """融合的事件驱动脉冲线性：前向稀疏，反向对激活**不稀疏**。

    这是刻意的，也是它能与稠密 ``build_snn_network`` 对拍的原因：脉冲的
    ``surrogate`` 梯度在未发放位置同样非零（只要膜电位落在窗内），若为了
    "稀疏"把梯度只散回非零事件，那些位置的梯度就永久丢失——初始层一次都不
    发放时甚至完全学不动。因此 ``dspikes`` 走与 ``matmul`` 完全相同的构图，
    只有权重梯度保持事件散射（``spike_linear_weight_grad``）。
    """
    b = ctx.b
    spikes, weights, indices, offsets = (ctx.input(i) for i in range(4))
    dspikes = b.add_node("matmul", [ctx.g, _transpose_last_two(b, weights)])
    dweights = b.add_node(
        "spike_linear_weight_grad", [ctx.g, spikes, indices, offsets]
    )
    return (
        sum_to(b, dspikes, spikes.type.shape),
        dweights,
        None,
        None,
    )


@vjp("dropout_mask")
def _dropout_mask(ctx):
    """掩码只由 ``(seed, 扁平索引)`` 决定，与 x 的数值无关，所以 x 没有梯度。

    运行期 key 输入同理：它只参与随机源，不是被微分的量。

    返回 None 而不是零张量：``mul(x, mask)`` 里 x 的梯度已经由乘法那条边
    完整给出，这里再造一个零张量只会让反向图多一次分配，也让"DCE 之后
    什么都不剩"这种情形看不出来。
    """
    return (None,) * len(ctx.node.inputs)


@vjp("topk_mask")
def _topk_mask(ctx):
    """掩码是"选第几个"的离散结果，与输入数值之间没有可用的导数。

    返回 None 而不是零张量：``mul(prob, mask)`` 里 prob 的梯度已经由乘法
    那条边完整给出，这里再造零只会让反向图多一次分配（与 ``dropout_mask``
    同一条理由）。掩码本身有消费者时仍会得到它的梯度，不受这里影响。
    """
    return (None,) * len(ctx.node.inputs)


@vjp("topk_values")
def _topk_values(ctx):
    """``topk_values`` 对 x 求导：把 dy 散射回被选中的位置。

    下标是离散比较的结果，不能对 x 求导，但"哪个位置被选中"本身是常量，
    所以 values 这条路径上的梯度是良定义的——与 ``gather`` 同一个形状：
    ``gather_backward`` 用重复下标累加。反向重算一遍 ``topk_indices`` 而不是
    在前向保存下标，代价是排序算两次，换来的是反向图不依赖前向中间量。

    ``x`` 的形状必须静态（``x_shape`` 要写进反向节点的属性），与 ``gather``
    的 ``x_shape`` 同一条理由；含符号维时明确报"没有定义梯度"。
    """
    shape = _static(ctx.input(0), "topk_values")
    axis = int(ctx.attrs.get("axis", -1))
    if axis < 0:
        axis += len(shape)
    k = int(ctx.attrs["k"])
    idx = ctx.b.add_node("topk_indices", [ctx.input(0)], {"k": k, "axis": axis})
    return (
        ctx.b.add_node(
            "gather_backward", [ctx.g, idx], {"x_shape": list(shape), "dim": axis}
        ),
    )


@vjp("topk_indices")
def _topk_indices(ctx):
    """下标是离散结果，不可导；输出 i32，本来也不会进浮点反传。"""
    return (None,) * len(ctx.node.inputs)


# --------------------------------------------------------------------------
# 安装
# --------------------------------------------------------------------------


def install() -> None:
    """把规则挂到 ``OPS`` 上。

    ``Op`` 是 frozen dataclass，所以用 ``replace`` 生成新实例换进表里。
    没有反向规则的算子保持 ``vjp=None``：``backward`` 遇到它会明确报错，
    而不是把"忘了写"当成"梯度为零"。
    """
    for name, fn in RULES.items():
        op = OPS[name]
        OPS[name] = replace(op, vjp=fn)


install()
