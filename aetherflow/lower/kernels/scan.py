"""线性递推与前缀和：整段扫描、分块扫描及其反向。"""

from __future__ import annotations

from ..kernel import (
    ArrayDecl,
    Assign,
    AtomicAdd,
    Bin,
    Call,
    Cond,
    For,
    If,
    Index,
    Kernel,
    Let,
    Load,
    Num,
    Paren,
    Scalar,
    Store,
    Tensor,
    Var,
)
from ..indexing import Layout
from .common import _flat_loop, grid_stride


def scan_linear() -> Kernel:
    """线性递推 ``h_t = a_t * h_{t-1} + b_t``（``h_{-1} = h0``）。

    一个线程负责一个尾元素、沿时间轴顺序走。递推本身串行，并行度来自尾部
    （batch / channel / state），所以尾维被展平，秩 >= 2 都适用。
    """
    idx = _T_ELEMS.offset(("t", "i"), cast=None)
    return Kernel(
        name="scan_linear",
        params=(
            Tensor("a"),
            Tensor("b"),
            Tensor("h0"),
            Tensor("out", read_only=False),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
        ),
        body=_flat_loop(
            (
                Let("float", "h", Load("h0", Var("i"))),
                For(
                    "t",
                    Num("0"),
                    Var("steps"),
                    Num("1"),
                    (
                        Let("const long long", "idx", idx),
                        Assign(
                            Var("h"),
                            Bin(
                                "+",
                                Bin("*", Load("a", Var("idx")), Var("h")),
                                Load("b", Var("idx")),
                            ),
                        ),
                        Store("out", Var("idx"), Var("h")),
                    ),
                    incr="++",
                ),
            ),
            index="i",
            count="elems",
            stride="stride",
        ),
    )


def scan_linear_backward() -> Kernel:
    """线性递推的反向：``dh_t = dy_t + a_{t+1} * dh_{t+1}``，``dh_T = 0``。

    同样的"一个线程一个尾元素"，只是倒着走。``a[idx + elems]`` 是 ``a_{t+1}``；
    最后一步没有后继，进位被丢弃。
    """
    idx = _T_ELEMS.offset(("t", "i"), cast=None)
    return Kernel(
        name="scan_linear_backward",
        params=(
            Tensor("a"),
            Tensor("dy"),
            Tensor("out", read_only=False),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
        ),
        body=_flat_loop(
            (
                Let("float", "dh", Num("0.f")),
                For(
                    "t",
                    Bin("-", Var("steps"), Num("1")),
                    Num("0"),
                    Num("1"),
                    (
                        Let("const long long", "idx", idx),
                        Let(
                            "const float",
                            "carry",
                            Cond(
                                Paren(
                                    Bin(
                                        "<",
                                        Bin("+", Var("t"), Num("1")),
                                        Var("steps"),
                                    )
                                ),
                                Bin(
                                    "*",
                                    Load(
                                        "a",
                                        Bin("+", Var("idx"), Var("elems")),
                                    ),
                                    Var("dh"),
                                ),
                                Num("0.f"),
                            ),
                        ),
                        Assign(
                            Var("dh"),
                            Bin("+", Load("dy", Var("idx")), Var("carry")),
                        ),
                        Store("out", Var("idx"), Var("dh")),
                    ),
                    cmp=">=",
                    incr="--",
                ),
            ),
            index="i",
            count="elems",
            stride="stride",
        ),
    )


def lif_seq() -> Kernel:
    """LIF 神经元的整段时间递推：一个线程负责一个尾元素，沿时间轴走一遍。

    前向逐步与 ``lif_step`` 完全一致：``v_pre = decay*v + x_t``、``s = v_pre >
    threshold``、``v = v_pre - threshold*s``（``reset='subtract'``）或
    ``v = v_pre``（``reset='none'``）。把 T 步收进一个内核，SNN 在时间维上
    就只剩一次启动，而不是每步每层各一次。

    膜电位在 ``float`` 里推进（``Let("float", "v", ...)``）：f16 的逐项累加会在
    长序列上先失真，而每一个脉冲都是最终输出，没有"最后再 cast"的机会。
    输出脉冲仍按 x 的 dtype 存回（``Store`` 负责转换）。

    ``subtract`` 用 0/1 传进来、参与乘法而不是分支：整段只有这一处差异，
    写成 ``v - thr*s*subtract`` 与 ``reset='none'`` 的 ``v`` 完全相同，还省掉
    每个元素每步一次条件判断。
    """
    idx = _T_ELEMS.offset(("t", "i"), cast=None)
    return Kernel(
        name="lif_seq",
        params=(
            Tensor("x"),
            Tensor("v0"),
            Tensor("out", read_only=False),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
            Scalar("float", "decay"),
            Scalar("float", "threshold"),
            Scalar("int", "subtract"),
        ),
        body=_flat_loop(
            (
                Let("float", "v", Load("v0", Var("i"))),
                For(
                    "t",
                    Num("0"),
                    Var("steps"),
                    Num("1"),
                    (
                        Let("const long long", "idx", idx),
                        Let(
                            "const float",
                            "vp",
                            Bin(
                                "+",
                                Bin("*", Var("decay"), Var("v")),
                                Load("x", Var("idx")),
                            ),
                        ),
                        Let(
                            "const float",
                            "s",
                            Cond(
                                Paren(Bin(">", Var("vp"), Var("threshold"))),
                                Num("1.f"),
                                Num("0.f"),
                            ),
                        ),
                        Store("out", Var("idx"), Var("s")),
                        Assign(
                            Var("v"),
                            Bin(
                                "-",
                                Var("vp"),
                                Bin(
                                    "*",
                                    Bin("*", Var("threshold"), Var("s")),
                                    Var("subtract"),
                                ),
                            ),
                        ),
                    ),
                    incr="++",
                ),
            ),
            index="i",
            count="elems",
            stride="stride",
        ),
    )


def lif_seq_backward() -> Kernel:
    """LIF 整段递推的反向：正扫存 ``v_pre``，倒扫伴随，一次写回 ``dx`` / ``dv0``。

    线程铺法与前向一致：一个线程一条尾元素链。前向不落任何中间量，而反向
    的替代梯度权重 ``w_t`` 依赖 ``v_pre_t``，所以只能正扫时把 ``v_pre`` 写进
    ``vpbuf``（大小 ``steps*elems``）再倒扫读回来。这不是额外的语义，而是
    "前向刻意不物化 T 步中间量"的必然代价；与组合图相比，它只多一份
    ``vpbuf``，却省掉每步 ``slice`` / ``reshape`` / ``spike`` / ``relu`` /
    ``sub`` / ``mul`` 十余个节点的派发。

    倒扫递推（``subtract`` 时 ``local = 1 - thr*w``，``none`` 时 ``local = 1``）::

        dpre_t = g_t*w_t + dv*local
        dx_t   = dpre_t
        dv     = dpre_t*decay

    输出是打包的一维缓冲：``dx`` 占 ``[0, steps*elems)``，``dv0`` 占
    ``[dv0_off, dv0_off + elems)``；单节点只能有一个输出，拆包在 VJP 里做。
    """
    idx = _T_ELEMS.offset(("t", "i"), cast=None)
    return Kernel(
        name="lif_seq_backward",
        params=(
            Tensor("x"),
            Tensor("v0"),
            Tensor("g"),
            Tensor("vpbuf", read_only=False),
            Tensor("out", read_only=False),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
            Scalar("float", "decay"),
            Scalar("float", "threshold"),
            Scalar("float", "alpha"),
            Scalar("int", "subtract"),
            Scalar("long long", "dv0_off"),
        ),
        body=_flat_loop(
            (
                # ---- 阶段 1：正扫重算 v_pre，落 vpbuf ----
                Let("float", "v", Load("v0", Var("i"))),
                For(
                    "t",
                    Num("0"),
                    Var("steps"),
                    Num("1"),
                    (
                        Let("const long long", "idx", idx),
                        Let(
                            "const float",
                            "vp",
                            Bin(
                                "+",
                                Bin("*", Var("decay"), Var("v")),
                                Load("x", Var("idx")),
                            ),
                        ),
                        Store("vpbuf", Var("idx"), Var("vp")),
                        Let(
                            "const float",
                            "s",
                            Cond(
                                Paren(Bin(">", Var("vp"), Var("threshold"))),
                                Num("1.f"),
                                Num("0.f"),
                            ),
                        ),
                        Assign(
                            Var("v"),
                            Bin(
                                "-",
                                Var("vp"),
                                Bin(
                                    "*",
                                    Bin("*", Var("threshold"), Var("s")),
                                    Var("subtract"),
                                ),
                            ),
                        ),
                    ),
                    incr="++",
                ),
                # ---- 阶段 2：倒扫伴随 ----
                Let("float", "dv", Num("0.f")),
                For(
                    "t",
                    Bin("-", Var("steps"), Num("1")),
                    Num("0"),
                    Num("1"),
                    (
                        Let("const long long", "idx", idx),
                        Let(
                            "const float",
                            "vp",
                            Load("vpbuf", Var("idx")),
                        ),
                        # 三角窗权重 w = max(0, 1 - |vp-thr|/alpha) / alpha。
                        # |d| 用分支写而不是 sqrt(d*d)：d=0 处不会出现 0/0。
                        Let(
                            "const float",
                            "dd",
                            Bin("-", Var("vp"), Var("threshold")),
                        ),
                        Let(
                            "const float",
                            "ad",
                            Cond(
                                Paren(Bin(">", Var("dd"), Num("0.f"))),
                                Var("dd"),
                                Bin("-", Num("0.f"), Var("dd")),
                            ),
                        ),
                        Let(
                            "const float",
                            "wq",
                            Cond(
                                Paren(
                                    Bin(
                                        ">",
                                        Bin(
                                            "-",
                                            Num("1.f"),
                                            Bin("/", Var("ad"), Var("alpha")),
                                        ),
                                        Num("0.f"),
                                    )
                                ),
                                Bin(
                                    "-",
                                    Num("1.f"),
                                    Bin("/", Var("ad"), Var("alpha")),
                                ),
                                Num("0.f"),
                            ),
                        ),
                        Let(
                            "const float",
                            "w",
                            Bin("/", Var("wq"), Var("alpha")),
                        ),
                        Let(
                            "const float",
                            "local",
                            Bin(
                                "-",
                                Num("1.f"),
                                Bin(
                                    "*",
                                    Bin("*", Var("threshold"), Var("w")),
                                    Var("subtract"),
                                ),
                            ),
                        ),
                        Let(
                            "const float",
                            "dpre",
                            Bin(
                                "+",
                                Bin("*", Load("g", Var("idx")), Var("w")),
                                Bin("*", Var("dv"), Var("local")),
                            ),
                        ),
                        Store("out", Var("idx"), Var("dpre")),
                        Assign(
                            Var("dv"),
                            Bin("*", Var("dpre"), Var("decay")),
                        ),
                    ),
                    cmp=">=",
                    incr="--",
                ),
                Store("out", Bin("+", Var("dv0_off"), Var("i")), Var("dv")),
            ),
            index="i",
            count="elems",
            stride="stride",
        ),
    )


def cumsum() -> Kernel:
    """沿单个轴的前缀和：一个线程负责一个 ``(outer, inner)`` 位置。

    把张量看成 ``(outer, steps, inner)``，前缀和只沿 ``steps`` 走，所以并行度
    来自 ``outer * inner``（batch / 其余维），与 ``scan_linear`` 的铺法同构。
    累加用 ``float``：f16 逐项累加会在长序列上先溢出再失真，而前缀和每一步
    都是最终输出，没有"最后再 cast 一次"能补救。
    """
    return Kernel(
        name="cumsum",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "work"),
            Scalar("long long", "steps"),
            Scalar("long long", "inner"),
        ),
        body=_flat_loop(
            (
                Let("const long long", "o", Bin("/", Var("idx"), Var("inner"))),
                Let("const long long", "j", Bin("%", Var("idx"), Var("inner"))),
                Let(
                    "const long long",
                    "base",
                    Bin(
                        "+",
                        Bin(
                            "*",
                            Var("o"),
                            Bin("*", Var("steps"), Var("inner")),
                        ),
                        Var("j"),
                    ),
                ),
                Let("float", "acc", Num("0.f")),
                For(
                    "t",
                    Num("0"),
                    Var("steps"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "pos",
                            Bin(
                                "+",
                                Var("base"),
                                Bin("*", Var("t"), Var("inner")),
                            ),
                        ),
                        Assign(
                            Var("acc"),
                            Bin("+", Var("acc"), Load("x", Var("pos"))),
                        ),
                        Store("out", Var("pos"), Var("acc")),
                    ),
                    incr="++",
                ),
            ),
            index="idx",
            count="work",
            stride="step",
        ),
    )


def cumprod() -> Kernel:
    """沿单个轴的前缀积：与 ``cumsum`` 同构，初值 1、每步相乘。

    铺法与 ``cumsum`` 完全一致（``(outer, steps, inner)`` 三元切分，一个线程
    负责一条 ``(o, i)`` 链），只有累加器换成累乘。累乘同样在 ``float`` 里做：
    前缀积每一步都是最终输出，f16 逐项累乘会先溢出再失真。``x`` 含零或负值时
    结果不单调，但那是语义本身，内核不需要特判。
    """
    return Kernel(
        name="cumprod",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "work"),
            Scalar("long long", "steps"),
            Scalar("long long", "inner"),
        ),
        body=_flat_loop(
            (
                Let("const long long", "o", Bin("/", Var("idx"), Var("inner"))),
                Let("const long long", "j", Bin("%", Var("idx"), Var("inner"))),
                Let(
                    "const long long",
                    "base",
                    Bin(
                        "+",
                        Bin(
                            "*",
                            Var("o"),
                            Bin("*", Var("steps"), Var("inner")),
                        ),
                        Var("j"),
                    ),
                ),
                Let("float", "acc", Num("1.f")),
                For(
                    "t",
                    Num("0"),
                    Var("steps"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "pos",
                            Bin(
                                "+",
                                Var("base"),
                                Bin("*", Var("t"), Var("inner")),
                            ),
                        ),
                        Assign(
                            Var("acc"),
                            Bin("*", Var("acc"), Load("x", Var("pos"))),
                        ),
                        Store("out", Var("pos"), Var("acc")),
                    ),
                    incr="++",
                ),
            ),
            index="idx",
            count="work",
            stride="step",
        ),
    )


def _reorder_axis(name: str, extra_params: tuple, map_j) -> Kernel:
    """沿单个轴的元素搬运：``out[idx] = x[src(idx)]``，一个线程一个元素。

    输出线性下标拆成 ``(o, j, i)``，与 ``(outer, steps, inner)`` 对应；只有
    ``j`` 被 ``map_j`` 换掉。读和写都是连续路径上的同一位置，不需要 shared。
    改写后的 ``j`` 由调用方保证落在 ``[0, steps)``——越界会读出别的 ``o`` 段，
    所以 ``roll`` 的 ``shift`` 在 host 就归一化好再传进来。
    """
    def plane():
        # L2 打印二元表达式时不自动补括号（``cstyle._expr`` 按原样展开），
        # 而 ``/`` 与 ``*`` 同优先级左结合，``idx / steps * inner`` 会算成
        # ``(idx / steps) * inner``。这里必须显式 Paren。
        return Paren(Bin("*", Var("steps"), Var("inner")))

    return Kernel(
        name=name,
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "work"),
            Scalar("long long", "steps"),
            Scalar("long long", "inner"),
        )
        + extra_params,
        body=_flat_loop(
            (
                Let("const long long", "o", Bin("/", Var("idx"), plane())),
                Let("const long long", "rem", Bin("%", Var("idx"), plane())),
                Let("const long long", "j", Bin("/", Var("rem"), Var("inner"))),
                Let("const long long", "i", Bin("%", Var("rem"), Var("inner"))),
                Let(
                    "const long long",
                    "src",
                    Bin(
                        "+",
                        Bin(
                            "*",
                            # 同上：``o * steps + j`` 必须先成组再乘 ``inner``。
                            Paren(
                                Bin(
                                    "+",
                                    Bin("*", Var("o"), Var("steps")),
                                    map_j(Var("j")),
                                )
                            ),
                            Var("inner"),
                        ),
                        Var("i"),
                    ),
                ),
                Store("out", Var("idx"), Load("x", Var("src"))),
            ),
            index="idx",
            count="work",
            stride="step",
        ),
    )


def flip() -> Kernel:
    """沿单个轴反转：``j -> steps - 1 - j``。反转是自伴的，同一份内核也跑反向。"""
    return _reorder_axis(
        "flip_axis",
        (),
        lambda j: Bin("-", Bin("-", Var("steps"), Num("1")), j),
    )


def roll() -> Kernel:
    """沿单个轴循环右移：``j -> (j - shift) % steps``。

    方向与 ``np.roll`` 一致：它是**赋值**语义 ``out[j] = x[j - shift]``，不是把
    元素挪到 ``j + shift``。写成 ``j + shift`` 会让整条轴反向错位，而参考后端
    走 numpy，本地测试发现不了。

    ``shift`` 由 host 归一化到 ``[0, steps)``：C 的 ``%`` 对负数向零截断，直接
    算 ``j - shift`` 可能得到负下标并读到别的 ``o`` 段。这里先加一个 ``steps``
    把被减数抬到非负，``(j + steps - shift) % steps`` 与 ``(j - shift) % steps``
    同余。
    """
    return _reorder_axis(
        "roll_axis",
        (Scalar("long long", "shift"),),
        lambda j: Bin(
            "%",
            # ``(j + steps - shift) % steps``：``%`` 优先级高于 ``-`` 与 ``+``，
            # 不括起来会被打印成 ``j + steps - shift % steps``。
            Paren(Bin("-", Paren(Bin("+", j, Var("steps"))), Var("shift"))),
            Var("steps"),
        ),
    )


def repeat_interleave() -> Kernel:
    """沿单轴把每个元素连续重复 ``repeats`` 次。

    ``out[o, j, i] = x[o, j / repeats, i]``：输出的线性下标按
    ``(outer, steps * repeats, inner)`` 拆分，源下标只把输出轴的 ``j`` 换成
    ``j / repeats``，其余与 ``flip`` / ``roll`` 同一套扁平铺法。

    所有括号都是必需的：打印器不推断优先级，``steps * repeats * inner``
    不括起来会与 ``idx / (...)`` 结合错，``o * steps + j / repeats`` 也会被
    打印成 ``(o * steps) + (j / repeats)`` 之外的样子。
    """
    out_steps = Paren(Bin("*", Var("steps"), Var("repeats")))
    plane = Paren(Bin("*", out_steps, Var("inner")))
    return Kernel(
        name="repeat_interleave",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "work"),
            Scalar("long long", "steps"),
            Scalar("long long", "inner"),
            Scalar("long long", "repeats"),
        ),
        body=_flat_loop(
            (
                Let("const long long", "o", Bin("/", Var("idx"), plane)),
                Let("const long long", "rem", Bin("%", Var("idx"), plane)),
                Let("const long long", "j", Bin("/", Var("rem"), Var("inner"))),
                Let("const long long", "i", Bin("%", Var("rem"), Var("inner"))),
                Let(
                    "const long long",
                    "src",
                    Bin(
                        "+",
                        Bin(
                            "*",
                            # ``(o * steps + (j / repeats))`` 必须先成组再乘 inner。
                            Paren(
                                Bin(
                                    "+",
                                    Bin("*", Var("o"), Var("steps")),
                                    Paren(Bin("/", Var("j"), Var("repeats"))),
                                )
                            ),
                            Var("inner"),
                        ),
                        Var("i"),
                    ),
                ),
                Store("out", Var("idx"), Load("x", Var("src"))),
            ),
            index="idx",
            count="work",
            stride="step",
        ),
    )


def tril() -> Kernel:
    """最后两维的下三角掩码：一个线程一个元素。

    ``idx`` 是 C 布局的线性下标，所以 ``c = idx % cols``、
    ``r = (idx / cols) % rows``；前导维自然被 ``% rows`` 吃掉，不需要单独
    传 batch。条件外写 0 而不是跳过，输出才不会带着未初始化值。
    """
    return Kernel(
        name="tril",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "n"),
            Scalar("long long", "rows"),
            Scalar("long long", "cols"),
            Scalar("long long", "diagonal"),
        ),
        # grid_stride 是可变参数（``*body``）：这里必须平铺传入，
        # 包成一个 tuple 会被当成"一条语句"，渲染器不认识嵌套 tuple。
        body=grid_stride(
            Var("n"),
            Let("long long", "c", Bin("%", Var("i"), Var("cols"))),
            Let(
                "long long",
                "r",
                Bin(
                    "%",
                    Bin("/", Var("i"), Var("cols")),
                    Var("rows"),
                ),
            ),
            Store(
                "out",
                Var("i"),
                Cond(
                    Bin(
                        "<=",
                        Var("c"),
                        Bin("+", Var("r"), Var("diagonal")),
                    ),
                    Load("x", Var("i")),
                    Num("0.f"),
                ),
            ),
        ),
    )


def _chunk_coords() -> tuple:
    """把展平下标 ``j`` 拆成 ``(块号 k, 尾元素 i)``。

    分块扫描的两个趟都用 ``chunks * elems`` 个线程，块号在前的布局与
    ``prod`` / ``sum`` 的 ``(chunks, elems)`` 形状一致，所以下标就是
    ``k * elems + i``。
    """
    return (
        Let("const long long", "i", Bin("%", Var("j"), Var("elems"))),
        Let("const long long", "k", Bin("/", Var("j"), Var("elems"))),
    )


def _chunk_bounds(prefix: str = "t") -> tuple:
    """``t0 = k * chunk``、``t1 = min(t0 + chunk, steps)``（按时间轴方向）。"""
    start = Bin("*", Var("k"), Var("chunk"))
    end = Bin("+", start, Var("chunk"))
    return (
        Let("const long long", prefix + "0", start),
        Let(
            "const long long",
            prefix + "1",
            Cond(
                Paren(Bin("<", end, Var("steps"))),
                end,
                Var("steps"),
            ),
        ),
    )


def _chunk_prefix_scan() -> tuple:
    """读 ``prod`` / ``sum`` 求本块入口状态 ``h_in``。

    块 k 的入口是前 k 块递推的复合：``h <- prod_c * h + sum_c``。这是块间
    唯一的串行部分，长度是 ``chunks`` 而不是 ``steps``；每个线程各自重算
    一遍，省掉一趟 launch 与一份 scratch，块数远小于 T 时这比再写一趟便宜。

    ``prod`` / ``sum`` 固定用 float 存储（不随 dtype 变成 f16）：块内递推
    本来就在 float 里做，把聚合值降成 f16 会额外舍入两次，误差比串行版大
    一个数量级。
    """
    return (
        Let("float", "h", Load("h0", Var("i"))),
        For(
            "c",
            Num("0"),
            Var("k"),
            Num("1"),
            (
                Let(
                    "const long long",
                    "cidx",
                    _C_ELEMS.offset(("c", "i"), cast=None),
                ),
                Assign(
                    Var("h"),
                    Bin(
                        "+",
                        Bin(
                            "*",
                            Index("prod", Var("cidx")),
                            Var("h"),
                        ),
                        Index("sum", Var("cidx")),
                    ),
                ),
            ),
            incr="++",
        ),
    )


def scan_linear_chunk_sum() -> Kernel:
    """分块扫描第一趟：每块算复合 ``(prod, sum)``，即 ``h_out = prod*h_in + sum``。

    块内仍然逐 token 顺序递推（``s <- a*s + b``、``p <- a*p``），只是初值取
    中性元 ``s=0, p=1``，所以块和与块入口状态无关、可以完全并行。并行度从
    "尾元素数"变成"尾元素数 × 块数"——这正是分块扫描比串行版快的原因。
    """
    return Kernel(
        name="scan_linear_chunk_sum",
        params=(
            Tensor("a"),
            Tensor("b"),
            Tensor("prod", read_only=False, type_name="float"),
            Tensor("sum", read_only=False, type_name="float"),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
            Scalar("long long", "chunk"),
            Scalar("long long", "total"),
        ),
        body=_flat_loop(
            _chunk_coords()
            + _chunk_bounds()
            + (
                Let("float", "p", Num("1.f")),
                Let("float", "s", Num("0.f")),
                For(
                    "t",
                    Var("t0"),
                    Var("t1"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "idx",
                            _T_ELEMS.offset(("t", "i"), cast=None),
                        ),
                        Let("const float", "av", Load("a", Var("idx"))),
                        Assign(
                            Var("s"),
                            Bin(
                                "+",
                                Bin("*", Var("av"), Var("s")),
                                Load("b", Var("idx")),
                            ),
                        ),
                        Assign(Var("p"), Bin("*", Var("av"), Var("p"))),
                    ),
                    incr="++",
                ),
                Store("prod", Var("j"), Var("p"), raw=True),
                Store("sum", Var("j"), Var("s"), raw=True),
            ),
            index="j",
            count="total",
            stride="stride",
        ),
    )


def scan_linear_chunk() -> Kernel:
    """分块扫描第二趟：先求块前缀 ``h_in``，再块内顺序写出 ``out``。

    与 ``scan_linear`` 的区别只在**块间**：块内递推逐字相同，因此
    ``chunk >= steps`` 时两者逐位一致；只要跨了块，块入口就是"先乘再加"
    的复合，舍入路径不同，误差量级约 1e-7（f32）。
    """
    return Kernel(
        name="scan_linear_chunk",
        params=(
            Tensor("a"),
            Tensor("b"),
            Tensor("h0"),
            Tensor("prod", type_name="float"),
            Tensor("sum", type_name="float"),
            Tensor("out", read_only=False),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
            Scalar("long long", "chunk"),
            Scalar("long long", "total"),
        ),
        body=_flat_loop(
            _chunk_coords()
            + _chunk_bounds()
            + _chunk_prefix_scan()
            + (
                For(
                    "t",
                    Var("t0"),
                    Var("t1"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "idx",
                            _T_ELEMS.offset(("t", "i"), cast=None),
                        ),
                        Assign(
                            Var("h"),
                            Bin(
                                "+",
                                Bin("*", Load("a", Var("idx")), Var("h")),
                                Load("b", Var("idx")),
                            ),
                        ),
                        Store("out", Var("idx"), Var("h")),
                    ),
                    incr="++",
                ),
            ),
            index="j",
            count="total",
            stride="stride",
        ),
    )


def scan_linear_chunk_sum_backward() -> Kernel:
    """分块反向第一趟：沿倒序时间轴按块聚合。

    把反向递推 ``dh_t = dy_t + a_{t+1} * dh_{t+1}`` 看成正向扫描
    ``s <- A*s + B``，其中 ``A = a_{t+1}``（``t = steps-1`` 时为 0）、
    ``B = dy_t``。倒序的第 ``r`` 步对应 ``t = steps-1-r``，块也按 ``r`` 切。
    """
    return Kernel(
        name="scan_linear_chunk_sum_backward",
        params=(
            Tensor("a"),
            Tensor("dy"),
            Tensor("prod", read_only=False, type_name="float"),
            Tensor("sum", read_only=False, type_name="float"),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
            Scalar("long long", "chunk"),
            Scalar("long long", "total"),
        ),
        body=_flat_loop(
            _chunk_coords()
            + _chunk_bounds()
            + (
                Let("float", "p", Num("1.f")),
                Let("float", "s", Num("0.f")),
                For(
                    "r",
                    Var("t0"),
                    Var("t1"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "t",
                            Bin("-", Bin("-", Var("steps"), Num("1")), Var("r")),
                        ),
                        Let(
                            "const long long",
                            "idx",
                            _T_ELEMS.offset(("t", "i"), cast=None),
                        ),
                        Let(
                            "const float",
                            "av",
                            Cond(
                                Paren(
                                    Bin(
                                        "<",
                                        Bin("+", Var("t"), Num("1")),
                                        Var("steps"),
                                    )
                                ),
                                Load(
                                    "a",
                                    Bin("+", Var("idx"), Var("elems")),
                                ),
                                Num("0.f"),
                            ),
                        ),
                        Assign(
                            Var("s"),
                            Bin(
                                "+",
                                Bin("*", Var("av"), Var("s")),
                                Load("dy", Var("idx")),
                            ),
                        ),
                        Assign(Var("p"), Bin("*", Var("av"), Var("p"))),
                    ),
                    incr="++",
                ),
                Store("prod", Var("j"), Var("p"), raw=True),
                Store("sum", Var("j"), Var("s"), raw=True),
            ),
            index="j",
            count="total",
            stride="stride",
        ),
    )


def scan_linear_chunk_backward() -> Kernel:
    """分块反向第二趟：块前缀 + 块内倒序写出。"""
    return Kernel(
        name="scan_linear_chunk_backward",
        params=(
            Tensor("a"),
            Tensor("dy"),
            Tensor("prod", type_name="float"),
            Tensor("sum", type_name="float"),
            Tensor("out", read_only=False),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
            Scalar("long long", "chunk"),
            Scalar("long long", "total"),
        ),
        body=_flat_loop(
            _chunk_coords()
            + _chunk_bounds()
            + (
                # 反向的初值是 0（dh_T = 0），块前缀从 0 起扫。
                Let("float", "h", Num("0.f")),
                For(
                    "c",
                    Num("0"),
                    Var("k"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "cidx",
                            _C_ELEMS.offset(("c", "i"), cast=None),
                        ),
                        Assign(
                            Var("h"),
                            Bin(
                                "+",
                                Bin("*", Index("prod", Var("cidx")), Var("h")),
                                Index("sum", Var("cidx")),
                            ),
                        ),
                    ),
                    incr="++",
                ),
                For(
                    "r",
                    Var("t0"),
                    Var("t1"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "t",
                            Bin("-", Bin("-", Var("steps"), Num("1")), Var("r")),
                        ),
                        Let(
                            "const long long",
                            "idx",
                            _T_ELEMS.offset(("t", "i"), cast=None),
                        ),
                        Let(
                            "const float",
                            "av",
                            Cond(
                                Paren(
                                    Bin(
                                        "<",
                                        Bin("+", Var("t"), Num("1")),
                                        Var("steps"),
                                    )
                                ),
                                Load(
                                    "a",
                                    Bin("+", Var("idx"), Var("elems")),
                                ),
                                Num("0.f"),
                            ),
                        ),
                        Assign(
                            Var("h"),
                            Bin(
                                "+",
                                Load("dy", Var("idx")),
                                Bin("*", Var("av"), Var("h")),
                            ),
                        ),
                        Store("out", Var("idx"), Var("h")),
                    ),
                    incr="++",
                ),
            ),
            index="j",
            count="total",
            stride="stride",
        ),
    )


def scan_linear_last() -> Kernel:
    """只写末状态：一个线程一个尾元素，走完 T 步后只写一次。

    与 ``scan_linear`` 的计算完全相同，差别只在**写**：``T-1`` 次全局写与
    对应的 ``T-1`` 次读改写都被省掉。流式推理只需要 ``(tail...)`` 的末状态
    时（stateful 模型逐 token 推进），这是唯一被需要的输出。
    """
    return Kernel(
        name="scan_linear_last",
        params=(
            Tensor("a"),
            Tensor("b"),
            Tensor("h0"),
            Tensor("out", read_only=False),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
        ),
        body=_flat_loop(
            (
                Let("float", "h", Load("h0", Var("i"))),
                For(
                    "t",
                    Num("0"),
                    Var("steps"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "idx",
                            _T_ELEMS.offset(("t", "i"), cast=None),
                        ),
                        Assign(
                            Var("h"),
                            Bin(
                                "+",
                                Bin("*", Load("a", Var("idx")), Var("h")),
                                Load("b", Var("idx")),
                            ),
                        ),
                    ),
                    incr="++",
                ),
                Store("out", Var("i"), Var("h")),
            ),
            index="i",
            count="elems",
            stride="stride",
        ),
    )


def scan_linear_chunk_last() -> Kernel:
    """分块版的末状态：读块和一次性复合，O(chunks) 步写一个数。

    与 ``scan_linear_chunk_sum`` 配对使用：第一趟按块聚合，这一趟一个线程
    一个尾元素，沿块串行走 ``chunks`` 步。不需要再读 ``a`` / ``b``。
    """
    return Kernel(
        name="scan_linear_chunk_last",
        params=(
            Tensor("prod", type_name="float"),
            Tensor("sum", type_name="float"),
            Tensor("h0"),
            Tensor("out", read_only=False),
            Scalar("long long", "chunks"),
            Scalar("long long", "elems"),
        ),
        body=_flat_loop(
            (
                Let("float", "h", Load("h0", Var("i"))),
                For(
                    "c",
                    Num("0"),
                    Var("chunks"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "cidx",
                            _C_ELEMS.offset(("c", "i"), cast=None),
                        ),
                        Assign(
                            Var("h"),
                            Bin(
                                "+",
                                Bin("*", Index("prod", Var("cidx")), Var("h")),
                                Index("sum", Var("cidx")),
                            ),
                        ),
                    ),
                    incr="++",
                ),
                Store("out", Var("i"), Var("h")),
            ),
            index="i",
            count="elems",
            stride="stride",
        ),
    )


_T_ELEMS = Layout(("t", "i"), (None, "elems"))


_C_ELEMS = Layout(("c", "i"), (None, "elems"))


def fused_selective_scan(states: int) -> Kernel:
    """selective scan 的整段融合：离散化、输入项、递推与读出一次算完。

    前向语义与 ``build_selective_scan`` 的组合图逐项相同::

        a_t = exp(dt_t * A)
        b_t = dt_t * B_t * x_t
        h_t = a_t * h_{t-1} + b_t
        y_t = sum_n h_t[..., n] * C_t[..., n] + D[d] * x_t

    组合图的问题是 ``(T, ..., D, N)`` 的中间量全部落到 HBM：``exp(dt*A)``、
    ``dt*B*x``、``h`` 与 ``h*C`` 各是一份 4D 张量，T=1024 / B=4 / D=1024 /
    N=16 时每层前向写 1.55 GB，算力几乎为零。这里把 ``h`` 的 ``states`` 个
    分量留在**线程私有数组**里，沿 T 递推，只写最终的 ``(T, ..., D)``：
    访存从 ``O(T·D·N)`` 的三份中间量降到 ``O(T·D)``。

    铺法与 ``scan_linear`` 一致——一个线程负责一个 ``(row, d)``，沿时间串行，
    并行度来自 ``rows * D``。A 的 ``(D, N)`` 每步每线程都要读，但它只有
    ``D·N`` 个元素，L1/L2 会吸收重复访问。``states`` 必须是编译期常量
    （数组长度），因此内核按 N 分别生成、缓存键带上它。

    膜电位在 ``float`` 里推进：f16 存储下逐项累加会在长序列上失真，而输出
    每一步都是最终值，没有"最后一次 cast"的机会；``Store`` 负责写回 dtype。
    """
    if isinstance(states, bool) or not isinstance(states, int) or states <= 0:
        raise ValueError(f"fused_selective_scan 的 states 必须是正整数，得到 {states!r}")

    i = Var("i")
    # ``states`` 是模板参数：循环边界用字面量，编译器才能展开并把 ``h`` 提升
    # 进寄存器；运行期边界会让 ``h[n]`` 的动态索引退回 local memory。
    ns = Num(str(states))
    # 64 位除法/取模在 GPU 上很贵，且只依赖线程号：提到时间循环外算一次。
    d = Var("di")
    r = Var("row")
    # 每个 (t, row) 在 B / C 的 (T, rows, states) 里的起点。
    nb = Bin(
        "+",
        Paren(Bin("*", Var("t"), Paren(Bin("*", Var("rows"), ns)))),
        Paren(Bin("*", r, ns)),
    )
    # 每个 (t, i) 在 x / dt / out 的 (T, elems) 里的位置。
    xp = Bin("+", Paren(Bin("*", Var("t"), Var("elems"))), i)

    def b_at(j):
        return Load("B", Bin("+", Var("nb"), j))

    def c_at(j):
        return Load("C", Bin("+", Var("nb"), j))

    return Kernel(
        name="fused_selective_scan",
        params=(
            Tensor("x"),
            Tensor("dt"),
            Tensor("A"),
            Tensor("B"),
            Tensor("C"),
            Tensor("Dk"),
            Tensor("h0"),
            Tensor("out", read_only=False),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
            Scalar("long long", "rows"),
            Scalar("long long", "dims"),
            Scalar("long long", "states"),
        ),
        body=_flat_loop(
            (
                Let("const long long", "di", Bin("%", i, Var("dims"))),
                Let("const long long", "row", Bin("/", i, Var("dims"))),
                ArrayDecl("float", "h", states, None),
                For(
                    "n",
                    Num("0"),
                    ns,
                    Num("1"),
                    (
                        Assign(
                            Index("h", Var("n")),
                            Load(
                                "h0",
                                Bin(
                                    "+",
                                    Paren(Bin("*", i, ns)),
                                    Var("n"),
                                ),
                            ),
                        ),
                    ),
                    incr="++",
                ),
                For(
                    "t",
                    Num("0"),
                    Var("steps"),
                    Num("1"),
                    (
                        Let("const long long", "xp", xp),
                        Let("const float", "xv", Load("x", Var("xp"))),
                        Let("const float", "dtv", Load("dt", Var("xp"))),
                        Let("const long long", "nb", nb),
                        Let("float", "acc", Num("0.f")),
                        For(
                            "n",
                            Num("0"),
                            ns,
                            Num("1"),
                            (
                                Let(
                                    "const float",
                                    "av",
                                    Call(
                                        "expf",
                                        (
                                            Bin(
                                                "*",
                                                Var("dtv"),
                                                Load(
                                                    "A",
                                                    Bin(
                                                        "+",
                                                        Paren(
                                                            Bin(
                                                                "*",
                                                                d,
                                                                ns,
                                                            )
                                                        ),
                                                        Var("n"),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                                Let(
                                    "const float",
                                    "bv",
                                    Bin(
                                        "*",
                                        Paren(
                                            Bin(
                                                "*",
                                                Var("dtv"),
                                                b_at(Var("n")),
                                            )
                                        ),
                                        Var("xv"),
                                    ),
                                ),
                                Assign(
                                    Index("h", Var("n")),
                                    Bin(
                                        "+",
                                        Bin("*", Var("av"), Index("h", Var("n"))),
                                        Var("bv"),
                                    ),
                                ),
                                Assign(
                                    Var("acc"),
                                    Bin(
                                        "+",
                                        Var("acc"),
                                        Bin(
                                            "*",
                                            Index("h", Var("n")),
                                            c_at(Var("n")),
                                        ),
                                    ),
                                ),
                            ),
                            incr="++",
                        ),
                        Store(
                            "out",
                            Var("xp"),
                            Bin(
                                "+",
                                Var("acc"),
                                Bin("*", Load("Dk", d), Var("xv")),
                            ),
                        ),
                    ),
                    incr="++",
                ),
            ),
            index="i",
            count="elems",
            stride="stride",
        ),
    )


def fused_selective_scan_backward(states: int) -> Kernel:
    """selective scan 的融合反向：重算 h、倒扫伴随、一次写回全部梯度。

    线程铺法和前向一致——一个线程负责一条 ``(row, d)`` 链。整段分两阶段：

    1. **正扫重算 h**，把每一步的 ``states`` 个分量写进 ``hbuf``。前向不落
       ``(T, ..., D, N)`` 的中间量，反向要 ``h_{t-1}`` 就只能这样换一次显存。
    2. **倒扫伴随**，``dh_t = dy_t·C_t + a_{t+1}·dh_{t+1}``，随后逐项求
       ``da = dh_t·h_{t-1}``、``du = da·a_t``，直接写出 ``dx`` / ``ddt`` /
       ``dh0``，并把 ``du·dt``（dA）与 ``dy·x``（dD）累加在线程里，最后
       atomic 一次。``dC`` / ``dB`` 要沿 ``d`` 归约，交给
       :func:`fused_selective_scan_backward_reduce`。

    为什么要融合：组合图把 ``a`` / ``b`` / ``h`` / ``h_prev`` / ``da`` / ``du``
    各写一份 ``(T, ..., D, N)``，T=1024 / B=4 / D=1024 / N=16 时单层反向
    超过 1.6 GB 的中间量；融合后只有 ``hbuf``（正扫写、倒扫读）和 ``dhbuf``
    （倒扫写、归约读）两份，其余全在寄存器里。

    输出是一段打包缓冲（单节点只能有一个输出），各段偏移由调用方按下面的
    顺序给出 ``dA_off`` / ``dD_off`` / ``dh0_off``：``dx``（``elems*steps``）、
    ``ddt``（同）、``dA``（``d*states``）、``dB``（``steps*rows*states``）、
    ``dC``（同）、``dD``（``d``）、``dh0``（``rows*d*states``）。``dx`` / ``ddt``
    在这里直接写；``dA`` / ``dD`` 是 atomic 目标，调用方必须先清零。
    """
    if isinstance(states, bool) or not isinstance(states, int) or states <= 0:
        raise ValueError(
            f"fused_selective_scan_backward 的 states 必须是正整数，得到 {states!r}"
        )

    # ``states`` 是模板参数：内层循环边界写成字面量，编译器才能展开并把
    # ``h`` / ``anext`` / ``dAl`` 提升进寄存器。用运行期 Scalar 时动态索引会
    # 把这些线程私有数组打到 local memory，主内核会慢一个量级。
    ns = Num(str(states))

    i = Var("i")
    # 64 位除法在 GPU 上走软件路径、很贵；di / row 只依赖线程号，提到
    # 循环外算一次，两个阶段的内层循环直接复用。
    d = Var("di")
    r = Var("row")

    def xp_at(t):
        # (t, i) 在 (T, elems) 里的位置；t 可能是 t-1 这类复合式，先括起来
        return Bin("+", Paren(Bin("*", Paren(t), Var("elems"))), i)

    def hp_at(t):
        # (t, i) 在 (T, elems, states) 里的起点：x / dt / hbuf 三者同形
        return Paren(Bin("*", Paren(xp_at(t)), ns))

    def nb_at(t):
        # 每个 (t, row) 在 B / C 的 (T, rows, states) 里的起点
        return Bin(
            "+",
            Paren(
                Bin(
                    "*",
                    Paren(t),
                    Paren(Bin("*", Var("rows"), ns)),
                )
            ),
            Paren(Bin("*", r, ns)),
        )

    def a_at(n):
        return Load("A", Bin("+", Paren(Bin("*", Paren(d), ns)), n))

    def b_at(n):
        return Load("B", Bin("+", Var("nb"), n))

    def c_at(n):
        return Load("C", Bin("+", Var("nb"), n))

    def init_zero():
        return (
            Assign(Index("anext", Var("n")), Num("0.f")),
            Assign(Index("dAl", Var("n")), Num("0.f")),
        )

    return Kernel(
        name="fused_selective_scan_backward",
        params=(
            Tensor("x"),
            Tensor("dt"),
            Tensor("A"),
            Tensor("B"),
            Tensor("C"),
            Tensor("Dk"),
            Tensor("h0"),
            Tensor("dy"),
            Tensor("hbuf", read_only=False),
            Tensor("dhbuf", read_only=False),
            Tensor("out", read_only=False),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
            Scalar("long long", "seg"),
            Scalar("long long", "rows"),
            Scalar("long long", "dims"),
            Scalar("long long", "states"),
            Scalar("long long", "dA_off"),
            Scalar("long long", "dD_off"),
            Scalar("long long", "dh0_off"),
        ),
        body=_flat_loop(
            (
                Let("const long long", "di", Bin("%", i, Var("dims"))),
                Let("const long long", "row", Bin("/", i, Var("dims"))),
                # ---- 阶段 1：正扫重算 h，落 hbuf ----
                ArrayDecl("float", "h", states, None),
                For(
                    "n",
                    Num("0"),
                    ns,
                    Num("1"),
                    (
                        Assign(
                            Index("h", Var("n")),
                            Load(
                                "h0",
                                Bin(
                                    "+",
                                    Paren(Bin("*", i, ns)),
                                    Var("n"),
                                ),
                            ),
                        ),
                    ),
                    incr="++",
                ),
                For(
                    "t",
                    Num("0"),
                    Var("steps"),
                    Num("1"),
                    (
                        Let("const long long", "xp", xp_at(Var("t"))),
                        Let("const float", "xv", Load("x", Var("xp"))),
                        Let("const float", "dtv", Load("dt", Var("xp"))),
                        Let("const long long", "nb", nb_at(Var("t"))),
                        Let("const long long", "hp", hp_at(Var("t"))),
                        For(
                            "n",
                            Num("0"),
                            ns,
                            Num("1"),
                            (
                                Let(
                                    "const float",
                                    "av",
                                    Call(
                                        "expf",
                                        (
                                            Bin(
                                                "*",
                                                Var("dtv"),
                                                a_at(Var("n")),
                                            ),
                                        ),
                                    ),
                                ),
                                Assign(
                                    Index("h", Var("n")),
                                    Bin(
                                        "+",
                                        Bin(
                                            "*", Var("av"), Index("h", Var("n"))
                                        ),
                                        Bin(
                                            "*",
                                            Paren(
                                                Bin(
                                                    "*", Var("dtv"), b_at(Var("n"))
                                                )
                                            ),
                                            Var("xv"),
                                        ),
                                    ),
                                ),
                                Store(
                                    "hbuf",
                                    Bin("+", Var("hp"), Var("n")),
                                    Index("h", Var("n")),
                                ),
                            ),
                            incr="++",
                        ),
                    ),
                    incr="++",
                ),
                # ---- 阶段 2：倒扫伴随 ----
                ArrayDecl("float", "anext", states, None),
                ArrayDecl("float", "dAl", states, None),
                Let("float", "dDl", Num("0.f")),
                For(
                    "n",
                    Num("0"),
                    ns,
                    Num("1"),
                    init_zero(),
                    incr="++",
                ),
                For(
                    "t",
                    Bin("-", Var("steps"), Num("1")),
                    Num("0"),
                    Num("1"),
                    (
                        Let("const long long", "xp", xp_at(Var("t"))),
                        Let("const float", "xv", Load("x", Var("xp"))),
                        Let("const float", "dtv", Load("dt", Var("xp"))),
                        Let("const float", "dyv", Load("dy", Var("xp"))),
                        Let("const long long", "nb", nb_at(Var("t"))),
                        Let("const long long", "hp", hp_at(Var("t"))),
                        Let("float", "ddt_acc", Num("0.f")),
                        Let("float", "dx_acc", Num("0.f")),
                        For(
                            "n",
                            Num("0"),
                            ns,
                            Num("1"),
                            (
                                Let(
                                    "const float",
                                    "av",
                                    Call(
                                        "expf",
                                        (
                                            Bin(
                                                "*",
                                                Var("dtv"),
                                                a_at(Var("n")),
                                            ),
                                        ),
                                    ),
                                ),
                                # dh_t = dy·C + a_{t+1}·dh_{t+1}
                                # dh_{t+1} 直接取 dhbuf[t+1]，省掉寄存器数组
                                Let(
                                    "const float",
                                    "ndh",
                                    Bin(
                                        "+",
                                        Bin(
                                            "*", Var("dyv"), c_at(Var("n"))
                                        ),
                                        Bin(
                                            "*",
                                            Index("anext", Var("n")),
                                            Paren(
                                                Cond(
                                                    Paren(
                                                        Bin(
                                                            "<",
                                                            Var("t"),
                                                            Bin(
                                                                "-",
                                                                Var("steps"),
                                                                Num("1"),
                                                            ),
                                                        )
                                                    ),
                                                    Load(
                                                        "dhbuf",
                                                        Bin(
                                                            "+",
                                                            Bin(
                                                                "+",
                                                                Var("hp"),
                                                                Paren(
                                                                    Bin(
                                                                        "*",
                                                                        Var(
                                                                            "elems"
                                                                        ),
                                                                        Var(
                                                                            "states"
                                                                        ),
                                                                    )
                                                                ),
                                                            ),
                                                            Var("n"),
                                                        ),
                                                    ),
                                                    Num("0.f"),
                                                )
                                            ),
                                        ),
                                    ),
                                ),
                                # du = dh·h_{t-1}·a_t
                                Let(
                                    "const float",
                                    "du",
                                    Bin(
                                        "*",
                                        Bin(
                                            "*",
                                            Var("ndh"),
                                            Paren(
                                                Cond(
                                                    Paren(
                                                        Bin(
                                                            ">",
                                                            Var("t"),
                                                            Num("0"),
                                                        )
                                                    ),
                                                    Load(
                                                        "hbuf",
                                                        Bin(
                                                            "+",
                                                            Bin(
                                                                "-",
                                                                Var("hp"),
                                                                Paren(
                                                                    Bin(
                                                                        "*",
                                                                        Var(
                                                                            "elems"
                                                                        ),
                                                                        Var(
                                                                            "states"
                                                                        ),
                                                                    )
                                                                ),
                                                            ),
                                                            Var("n"),
                                                        ),
                                                    ),
                                                    Load(
                                                        "h0",
                                                        Bin(
                                                            "+",
                                                            Paren(
                                                                Bin(
                                                                    "*",
                                                                    i,
                                                                    ns,
                                                                )
                                                            ),
                                                            Var("n"),
                                                        ),
                                                    ),
                                                )
                                            ),
                                        ),
                                        Var("av"),
                                    ),
                                ),
                                Assign(
                                    Index("dAl", Var("n")),
                                    Bin(
                                        "+",
                                        Index("dAl", Var("n")),
                                        Bin("*", Var("du"), Var("dtv")),
                                    ),
                                ),
                                Assign(
                                    Var("ddt_acc"),
                                    Bin(
                                        "+",
                                        Var("ddt_acc"),
                                        Bin(
                                            "+",
                                            Bin(
                                                "*", Var("du"), a_at(Var("n"))
                                            ),
                                            Bin(
                                                "*",
                                                Bin(
                                                    "*",
                                                    Var("ndh"),
                                                    b_at(Var("n")),
                                                ),
                                                Var("xv"),
                                            ),
                                        ),
                                    ),
                                ),
                                Assign(
                                    Var("dx_acc"),
                                    Bin(
                                        "+",
                                        Var("dx_acc"),
                                        Bin(
                                            "*",
                                            Bin("*", Var("ndh"), Var("dtv")),
                                            b_at(Var("n")),
                                        ),
                                    ),
                                ),
                                Assign(
                                    Index("anext", Var("n")), Var("av")
                                ),
                                Store(
                                    "dhbuf",
                                    Bin("+", Var("hp"), Var("n")),
                                    Var("ndh"),
                                ),
                                # dh0 = a_0·dh_0，只有 t=0 这一步写
                                If(
                                    Paren(Bin("==", Var("t"), Num("0"))),
                                    (
                                        Store(
                                            "out",
                                            Bin(
                                                "+",
                                                Var("dh0_off"),
                                                Bin(
                                                    "+",
                                                    Paren(
                                                        Bin(
                                                            "*",
                                                            i,
                                                            ns,
                                                        )
                                                    ),
                                                    Var("n"),
                                                ),
                                            ),
                                            Bin("*", Var("av"), Var("ndh")),
                                        ),
                                    ),
                                ),
                            ),
                            incr="++",
                        ),
                        Assign(
                            Var("dx_acc"),
                            Bin(
                                "+",
                                Var("dx_acc"),
                                Bin("*", Var("dyv"), Load("Dk", d)),
                            ),
                        ),
                        Store("out", Var("xp"), Var("dx_acc")),
                        Store(
                            "out",
                            Bin("+", Var("seg"), Var("xp")),
                            Var("ddt_acc"),
                        ),
                        Assign(
                            Var("dDl"),
                            Bin("+", Var("dDl"), Bin("*", Var("dyv"), Var("xv"))),
                        ),
                    ),
                    cmp=">=",
                    incr="--",
                ),
                # dA / dD 是每个 (row, d) 线程只贡献一次，归约用 atomic 足够
                For(
                    "n",
                    Num("0"),
                    ns,
                    Num("1"),
                    (
                        AtomicAdd(
                            "out",
                            Bin(
                                "+",
                                Var("dA_off"),
                                Bin(
                                    "+",
                                    Paren(Bin("*", d, ns)),
                                    Var("n"),
                                ),
                            ),
                            Index("dAl", Var("n")),
                        ),
                    ),
                    incr="++",
                ),
                AtomicAdd(
                    "out",
                    Bin("+", Var("dD_off"), d),
                    Var("dDl"),
                ),
            ),
            index="i",
            count="elems",
            stride="stride",
        ),
    )


def fused_selective_scan_backward_reduce(states: int) -> Kernel:
    """``dC`` / ``dB`` 的沿 ``d`` 归约。

    这两项的形状是 ``(T, rows, n)``，每个元素是同一 ``(t, row)`` 上全部 ``d``
    的求和，倒扫线程（各自只负责一个 ``d``）没法在寄存器里完成。这里换一个
    铺法：一个线程负责 ``(t, row, lane)``，``lane`` 把 ``d`` 均分成 ``lanes``
    段，线程沿自己那段连续读 ``hbuf`` / ``dhbuf``，累加出 ``dc[N]`` /
    ``db[N]``，最后 atomic 到打包输出的 dB / dC 段。``dims % lanes == 0``
    由调用方保证（否则退化成 ``lanes = 1``）。

    ``hbuf`` / ``dhbuf`` 的读取是连续的：``(t, row, d)`` 的 ``N`` 个分量相邻，
    所以每次读一条 64B 的 cache line，而不是按 ``n`` 跨步读。
    """
    if isinstance(states, bool) or not isinstance(states, int) or states <= 0:
        raise ValueError(
            f"fused_selective_scan_backward_reduce 的 states 必须是正整数，"
            f"得到 {states!r}"
        )

    # ``states`` 是模板参数（编译期常量）：循环边界写成字面量，编译器才能把
    # ``dc`` / ``db`` 展开进寄存器。用 ``Var("states")`` 时边界是运行期的，
    # 内层循环不展开，动态索引把这两个数组打到 local memory，归约慢一个量级。
    ns = Num(str(states))

    idx = Var("idx")
    per_t = Paren(Bin("*", Var("rows"), Var("lanes")))
    t = Paren(Bin("/", idx, per_t))
    rem = Paren(Bin("%", idx, per_t))
    r = Paren(Bin("/", rem, Var("lanes")))
    lane = Paren(Bin("%", rem, Var("lanes")))
    chunk = Paren(Bin("/", Var("dims"), Var("lanes")))
    j0 = Paren(Bin("*", lane, chunk))

    return Kernel(
        name="fused_selective_scan_backward_reduce",
        params=(
            Tensor("hbuf"),
            Tensor("dhbuf"),
            Tensor("dy"),
            Tensor("dt"),
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "work"),
            Scalar("long long", "steps"),
            Scalar("long long", "elems"),
            Scalar("long long", "rows"),
            Scalar("long long", "dims"),
            Scalar("long long", "states"),
            Scalar("long long", "lanes"),
            Scalar("long long", "dB_off"),
            Scalar("long long", "dC_off"),
        ),
        body=_flat_loop(
            (
                Let("const long long", "t", t),
                Let("const long long", "rem", rem),
                Let("const long long", "r", r),
                Let("const long long", "lane", lane),
                Let("const long long", "j0", j0),
                Let(
                    "const long long",
                    "j1",
                    Bin("+", Var("j0"), chunk),
                ),
                Let(
                    "const long long",
                    "rowbase",
                    Paren(Bin("*", Var("r"), Var("dims"))),
                ),
                ArrayDecl("float", "dc", states, None),
                ArrayDecl("float", "db", states, None),
                For(
                    "n",
                    Num("0"),
                    ns,
                    Num("1"),
                    (
                        Assign(Index("dc", Var("n")), Num("0.f")),
                        Assign(Index("db", Var("n")), Num("0.f")),
                    ),
                    incr="++",
                ),
                For(
                    "j",
                    Var("j0"),
                    Var("j1"),
                    Num("1"),
                    (
                        Let(
                            "const long long",
                            "pos",
                            Bin(
                                "+",
                                Paren(
                                    Bin("*", Var("t"), Var("elems"))
                                ),
                                Bin("+", Var("rowbase"), Var("j")),
                            ),
                        ),
                        Let(
                            "const long long",
                            "hp",
                            Paren(Bin("*", Var("pos"), ns)),
                        ),
                        Let("const float", "dyv", Load("dy", Var("pos"))),
                        Let("const float", "dtv", Load("dt", Var("pos"))),
                        Let("const float", "xv", Load("x", Var("pos"))),
                        For(
                            "n",
                            Num("0"),
                            ns,
                            Num("1"),
                            (
                                Assign(
                                    Index("dc", Var("n")),
                                    Bin(
                                        "+",
                                        Index("dc", Var("n")),
                                        Bin(
                                            "*",
                                            Load(
                                                "hbuf",
                                                Bin(
                                                    "+", Var("hp"), Var("n")
                                                ),
                                            ),
                                            Var("dyv"),
                                        ),
                                    ),
                                ),
                                Assign(
                                    Index("db", Var("n")),
                                    Bin(
                                        "+",
                                        Index("db", Var("n")),
                                        Bin(
                                            "*",
                                            Bin(
                                                "*",
                                                Load(
                                                    "dhbuf",
                                                    Bin(
                                                        "+",
                                                        Var("hp"),
                                                        Var("n"),
                                                    ),
                                                ),
                                                Var("dtv"),
                                            ),
                                            Var("xv"),
                                        ),
                                    ),
                                ),
                            ),
                            incr="++",
                        ),
                    ),
                    incr="++",
                ),
                Let(
                    "const long long",
                    "nb",
                    Bin(
                        "+",
                        Paren(
                            Bin(
                                "*",
                                Var("t"),
                                Paren(Bin("*", Var("rows"), ns)),
                            )
                        ),
                        Paren(Bin("*", Var("r"), ns)),
                    ),
                ),
                For(
                    "n",
                    Num("0"),
                    ns,
                    Num("1"),
                    (
                        AtomicAdd(
                            "out",
                            Bin(
                                "+",
                                Var("dB_off"),
                                Bin("+", Var("nb"), Var("n")),
                            ),
                            Index("db", Var("n")),
                        ),
                        AtomicAdd(
                            "out",
                            Bin(
                                "+",
                                Var("dC_off"),
                                Bin("+", Var("nb"), Var("n")),
                            ),
                            Index("dc", Var("n")),
                        ),
                    ),
                    incr="++",
                ),
            ),
            index="idx",
            count="work",
            stride="step",
        ),
    )
