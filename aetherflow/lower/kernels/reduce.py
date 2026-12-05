"""归约与 softmax：末维归约、任意轴归约、argmax 与两段扫描。"""

from __future__ import annotations

from typing import Tuple
from ..kernel import (
    ArrayDecl,
    Assign,
    AtomicMin,
    AugAssign,
    Axis,
    Bin,
    Call,
    Cast,
    Cond,
    Expr,
    For,
    If,
    Index,
    Kernel,
    Let,
    Load,
    Num,
    Paren,
    Ptr,
    Return,
    Scalar,
    Shared,
    Stmt,
    Store,
    Sync,
    Tensor,
    Var,
)
from ..plan import REDUCE_SCRATCH


def _reduce_last(
    name: str,
    reduce_fn: str,
    *,
    mean: bool = False,
    init: str = "0.f",
    combine: str = "add",
    pred: str | None = None,
    post_scale: str | None = None,
) -> Kernel:
    """末维归约内核的骨架：一个 block 负责一行，块内归约。

    ``reduce_fn`` 是方言 prelude 提供的块归约（``block_reduce_sum`` /
    ``block_reduce_max``）；``mean`` 在归约后除以列数，``init`` 是累加/取最大
    的初值，``combine`` 决定逐元素那一步是求和还是取较大。四者是归约族之间
    唯一的差别，其余（网格步进、越界退出、共享内存声明、只让 0 号线程写回）
    逐字相同。

    ``pred`` 是 bool 归约的判定方式（``any`` / ``all``）：bool 存储在设备上是
    0/1 的 1 字节，求和后 ``any`` 看"是否非零"、``all`` 看"是否等于列数"。
    判定必须在块内归约**之后**做——逐元素阶段只有"和为 0"能确定全假，
    而"和等于列数"要等全部元素加完才成立。写回仍交给 ``af_st_q`` 归一成
    0/1，因此 ``result`` 这里给 float。

    ``post_scale`` 是归约后的标量 epilogue（``mul`` / ``div``）：写回前乘上
    或除以 ``scale`` 参数。顺序必须排在块归约（以及 ``mean`` 的除列数）
    **之后**，这样与"先物化归约结果、再乘/除"的浮点顺序完全一致，结果逐位
    相同；反过来把缩放挪到累加前会改变舍入。
    """
    load = Load("xr", Var("i"))
    if combine == "add":
        step: Tuple[Stmt, ...] = (AugAssign(Var("s"), "+", load),)
    elif combine == "max":
        step = (
            Let("float", "v", load),
            If(Bin(">", Var("v"), Var("s")), (Assign(Var("s"), Var("v")),)),
        )
    else:
        raise ValueError(f"未知归约方式: {combine}")
    result: Expr = Call(reduce_fn, (Var("s"), Var("smem")))
    if mean:
        result = Bin("/", result, Cast("float", Var("cols")))
    elif pred == "any":
        result = Cond(Bin("!=", result, Num("0.f")), Num("1.f"), Num("0.f"))
    elif pred == "all":
        result = Cond(
            Bin("==", result, Cast("float", Var("cols"))), Num("1.f"), Num("0.f")
        )
    elif pred is not None:
        raise ValueError(f"未知的 bool 归约判定 {pred!r}；已支持: any / all")
    if post_scale == "mul":
        result = Bin("*", result, Load("scale", Num("0")))
    elif post_scale == "div":
        result = Bin("/", result, Load("scale", Num("0")))
    elif post_scale is not None:
        raise ValueError(f"未知的归约后缩放 {post_scale!r}；已支持: mul / div")
    params = (
        Tensor("x"),
        Tensor("out", read_only=False),
        Scalar("long long", "rows"),
        Scalar("long long", "cols"),
    )
    if post_scale is not None:
        # 缩放值走**设备指针**（kernel 内取 ``scale[0]``）：常量在计划期已经
        # 上传到设备，若这里用主机 float 参数就得先 D2H 取值，既是一次同步，
        # 也会让整张图无法被 CUDA Graph 捕获（与 ``ew_binary`` 的约定一致）。
        params += (Tensor("scale"),)
    return Kernel(
        name=name,
        params=params,
        body=(
            Let("long long", "row", Axis("bid")),
            If(Bin(">=", Var("row"), Var("rows")), (Return(),)),
            Ptr("xr", "x", Bin("*", Var("row"), Var("cols"))),
            Shared("float", "smem", REDUCE_SCRATCH),
            Let("float", "s", Num(init)),
            For("i", Axis("tid"), Var("cols"), Axis("bdim"), step),
            Assign(Var("s"), result),
            If(
                Bin("==", Axis("tid"), Num("0")),
                (Store("out", Var("row"), Var("s")),),
            ),
        ),
    )


def reduce_sum_last() -> Kernel:
    """沿最后一维求和：一个 block 负责一行，块内归约。"""
    return _reduce_last("reduce_sum_last", "block_reduce_sum")


def reduce_sum_rows() -> Kernel:
    """沿末维求和：一个 block 打包多行，每行一个 warp 的宽度。

    ``cols`` 很窄（``d_state`` / ``n_scales`` / ``head_dim`` 这类 8～32）时，
    ``reduce_sum_last`` 的"一个 block 一行"会把 8/16 个线程配一个 block：
    行数上百万时就等于上百万次 block 调度，实测 29μs/次，而算术只有几十
    纳秒。这里把行打包进 block 的 y 维，``blockDim.x`` 仍等于
    ``plan_reduce(cols)``、每行的折半树与 ``block_reduce_sum`` 逐字相同，
    所以结果与旧内核**逐位一致**，差别只在网格形状（block 数少
    ``blockDim.y`` 倍）。

    越界的行（最后一块）折叠到最后一行做一次无用的归约，不写回——这样
    所有线程都参与 ``__syncthreads``，不会死锁。
    """

    def _row_ok() -> Expr:
        return Bin("<", Var("row"), Var("rows"))

    return Kernel(
        name="reduce_sum_rows",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "rows"),
            Scalar("long long", "cols"),
        ),
        body=(
            Let(
                "long long",
                "row",
                Bin(
                    "+",
                    Bin(
                        "*",
                        Cast("long long", Axis("bid")),
                        Cast("long long", Axis("bdim", "y")),
                    ),
                    Cast("long long", Axis("tid", "y")),
                ),
            ),
            Let(
                "long long",
                "r",
                Cond(_row_ok(), Var("row"), Bin("-", Var("rows"), Num("1"))),
            ),
            Ptr("xr", "x", Bin("*", Var("r"), Var("cols"))),
            Shared("float", "smem", REDUCE_SCRATCH),
            Let("float", "s", Num("0.f")),
            If(
                _row_ok(),
                (
                    For(
                        "i",
                        Axis("tid"),
                        Var("cols"),
                        Axis("bdim"),
                        (AugAssign(Var("s"), "+", Load("xr", Var("i"))),),
                        type_name="long long",
                    ),
                ),
            ),
            Assign(Var("s"), Call("block_reduce_sum_x", (Var("s"), Var("smem")))),
            If(
                _row_ok(),
                (
                    If(
                        Bin("==", Axis("tid"), Num("0")),
                        (Store("out", Var("row"), Var("s")),),
                    ),
                ),
            ),
        ),
    )


def _mul_y_off(o: Expr, r: Expr, i: Expr | None) -> Expr:
    """双输入归约里第二操作数的地址：``(o / y_odiv) * y_so + r * y_sr``。

    第一操作数（``x``）总是与 ``mul`` 的输出同形、连续，直接按线性下标读；
    第二操作数可能是广播出来的视图：``(B,T,1,N)`` 乘 ``(B,T,D,N)``、
    ``(B,H,T,1,hd)`` 乘 ``(B,H,T,W,hd)`` 都是只在一维上为 1。把该侧按
    ``(outer, reduce, inner)`` 三段写成上面的线性式，就能在归约循环里直接
    读出乘积项，不必先把 ``mul`` 的整块结果物化到全局内存再读回来。

    ``y_odiv`` 把 outer 段的展平下标除回第二操作数的层级（广播维只允许
    出现在 outer 段末尾，计划期已校验）；``i`` 为 ``None`` 表示归约轴在末维、
    没有 inner 段。
    """
    off = Bin(
        "+",
        Bin("*", Paren(Bin("/", o, Var("y_odiv"))), Var("y_so")),
        Bin("*", r, Var("y_sr")),
    )
    if i is not None:
        off = Bin("+", off, Bin("*", i, Var("y_si")))
    return off


#: 双输入归约第二操作数的额外参数（顺序与内核签名一致）。
_MUL_PARAMS = (
    Scalar("long long", "y_odiv"),
    Scalar("long long", "y_so"),
    Scalar("long long", "y_sr"),
)

#: 吸收前置转置时的行映射参数（见 :func:`_mul_x_row`）。
_MUL_SWAP_PARAMS = (
    Scalar("long long", "x_s0"),
    Scalar("long long", "x_s1"),
    Scalar("long long", "x_s2"),
)


def _mul_x_row(row: Expr, swap: bool) -> Expr:
    """第一操作数（与 ``mul`` 同形的那一侧）在源张量里的行号。

    ``swap=False`` 时它就是归约行号本身——源张量与 ``mul`` 输出同形、连续。
    ``swap=True`` 时源张量是 ``(A,B,D...)`` 而 ``mul`` 输出是转置后的
    ``(B,A,D...)``：调用方省掉了这次转置拷贝，由内核按
    ``(i0,i1,rest) -> (i1,i0,rest)`` 直接读源布局。

    输出行号 ``row = (i0*A + i1)*s2 + rest``，源侧是
    ``(i1*B + i0)*s2 + rest``（``A`` / ``B`` 分别是源的第 0 / 1 维，
    ``s2`` 是其余前导维之积）。只交换前导两维、归约轴（末维）不变，
    因此列内偏移对两种布局一致。
    """
    if not swap:
        return row
    q = Bin("/", row, Var("x_s2"))
    rest = Bin("%", row, Var("x_s2"))
    swapped = Bin(
        "+", Bin("*", Bin("%", q, Var("x_s0")), Var("x_s1")), Bin("/", q, Var("x_s0"))
    )
    # ``swapped * x_s2`` 必须显式加括号：``*`` 与 ``/`` 同级左结合，否则会渲染成
    # ``(q%x_s0)*x_s1 + (q/x_s0)*x_s2``，只有除项被乘上 s2。
    return Bin("+", Bin("*", Paren(swapped), Var("x_s2")), rest)


def _mul_reduce_last_kernel(name: str, swap: bool) -> Kernel:
    # ``x`` 侧用指针步进（与 ``_reduce_last`` 相同），``y`` 侧按广播映射取址。
    load = Bin("*", Load("xr", Var("i")), Load("y", _mul_y_off(Var("row"), Var("i"), None)))
    extra = _MUL_SWAP_PARAMS if swap else ()
    return Kernel(
        name=name,
        params=(
            Tensor("x"),
            Tensor("y"),
            Tensor("out", read_only=False),
            Scalar("long long", "rows"),
            Scalar("long long", "cols"),
            *_MUL_PARAMS,
            *extra,
        ),
        body=(
            Let("long long", "row", Axis("bid")),
            If(Bin(">=", Var("row"), Var("rows")), (Return(),)),
            Ptr(
                "xr",
                "x",
                Bin("*", Paren(_mul_x_row(Var("row"), swap)), Var("cols")),
            ),
            Shared("float", "smem", REDUCE_SCRATCH),
            Let("float", "s", Num("0.f")),
            For("i", Axis("tid"), Var("cols"), Axis("bdim"), (AugAssign(Var("s"), "+", load),)),
            Assign(Var("s"), Call("block_reduce_sum", (Var("s"), Var("smem")))),
            If(
                Bin("==", Axis("tid"), Num("0")),
                (Store("out", Var("row"), Var("s")),),
            ),
        ),
    )


def mul_reduce_sum_last(*, swap: bool = False) -> Kernel:
    """末维求和，乘法内联：``reduce_sum(x * y, -1)`` 只写回归约结果。

    与 ``reduce_sum_last`` 唯一的差别是每一步的加数改成两个输入之积。省掉的
    是 ``mul`` 的整块写回与随后的整块读入——``(B,T,D,N)`` 这类张量在整条
    链上的搬运量因此少一半。数值上 f32 逐位相同；f16 只在读入时展开成
    float，比"先舍入到 f16 再读回"少一次舍入（更接近参考实现）。

    ``swap=True`` 是给 SSM 的 ``reduce_sum(mul(cv, transpose(scan)))`` 用的：
    ``x`` 侧改成读转置前的 ``(T,B,D,N)``，于是那条转置不必物化。
    """
    return _mul_reduce_last_kernel(
        "mul_reduce_sum_last_swap" if swap else "mul_reduce_sum_last", swap
    )


def mul_reduce_sum_rows(*, swap: bool = False) -> Kernel:
    """窄末维的双输入求和：与 ``reduce_sum_rows`` 同骨架，加数为两输入之积。"""
    def _row_ok() -> Expr:
        return Bin("<", Var("row"), Var("rows"))

    load = Bin("*", Load("xr", Var("i")), Load("y", _mul_y_off(Var("r"), Var("i"), None)))
    extra = _MUL_SWAP_PARAMS if swap else ()
    return Kernel(
        name="mul_reduce_sum_rows_swap" if swap else "mul_reduce_sum_rows",
        params=(
            Tensor("x"),
            Tensor("y"),
            Tensor("out", read_only=False),
            Scalar("long long", "rows"),
            Scalar("long long", "cols"),
            *_MUL_PARAMS,
            *extra,
        ),
        body=(
            Let(
                "long long",
                "row",
                Bin(
                    "+",
                    Bin(
                        "*",
                        Cast("long long", Axis("bid")),
                        Cast("long long", Axis("bdim", "y")),
                    ),
                    Cast("long long", Axis("tid", "y")),
                ),
            ),
            Let(
                "long long",
                "r",
                Cond(_row_ok(), Var("row"), Bin("-", Var("rows"), Num("1"))),
            ),
            Ptr(
                "xr",
                "x",
                Bin("*", Paren(_mul_x_row(Var("r"), swap)), Var("cols")),
            ),
            Shared("float", "smem", REDUCE_SCRATCH),
            Let("float", "s", Num("0.f")),
            If(
                _row_ok(),
                (
                    For(
                        "i",
                        Axis("tid"),
                        Var("cols"),
                        Axis("bdim"),
                        (AugAssign(Var("s"), "+", load),),
                        type_name="long long",
                    ),
                ),
            ),
            Assign(Var("s"), Call("block_reduce_sum_x", (Var("s"), Var("smem")))),
            If(
                _row_ok(),
                (
                    If(
                        Bin("==", Axis("tid"), Num("0")),
                        (Store("out", Var("row"), Var("s")),),
                    ),
                ),
            ),
        ),
    )


def mul_reduce_sum_axis() -> Kernel:
    """非末维的双输入求和：一个线程一个输出，沿归约轴串行读两路。

    与 ``reduce_axis`` 相同的三段式 ``(outer, reduce, inner)``；第二操作数按
    ``_mul_y_off`` 的广播映射读。两条路径的乘积都在 float 里做。
    """
    x_addr = Bin(
        "+",
        Bin(
            "*",
            Paren(Bin("+", Bin("*", Var("o"), Var("reduce_len")), Var("r"))),
            Var("inner"),
        ),
        Var("i"),
    )
    load = Bin(
        "*",
        Load("x", x_addr),
        Load("y", _mul_y_off(Var("o"), Var("r"), Var("i"))),
    )
    return Kernel(
        name="mul_reduce_sum_axis",
        params=(
            Tensor("x"),
            Tensor("y"),
            Tensor("out", read_only=False),
            Scalar("long long", "total"),
            Scalar("long long", "reduce_len"),
            Scalar("long long", "inner"),
            *_MUL_PARAMS,
            Scalar("long long", "y_si"),
        ),
        body=(
            Let(
                "long long",
                "idx",
                Bin(
                    "+",
                    Bin("*", Cast("long long", Axis("bid")), Axis("bdim")),
                    Axis("tid"),
                ),
            ),
            If(Bin(">=", Var("idx"), Var("total")), (Return(),)),
            Let("long long", "o", Bin("/", Var("idx"), Var("inner"))),
            Let("long long", "i", Bin("%", Var("idx"), Var("inner"))),
            Let("float", "acc", Num("0.f")),
            For(
                "r",
                Num("0"),
                Var("reduce_len"),
                Num("1"),
                (Assign(Var("acc"), Bin("+", Var("acc"), load)),),
                type_name="long long",
            ),
            Store("out", Var("idx"), Var("acc")),
        ),
    )


def mul_reduce_sum_axis_tiled() -> Kernel:
    """非末维的双输入求和（两维铺法）：与 ``reduce_axis_tiled`` 同骨架。"""
    x_addr = Bin(
        "+",
        Bin("*", Paren(Bin("+", Var("row"), Var("r"))), Var("inner")),
        Var("i"),
    )
    load = Bin(
        "*",
        Load("x", x_addr),
        Load("y", _mul_y_off(Var("o"), Var("r"), Var("i"))),
    )
    return Kernel(
        name="mul_reduce_sum_axis_tiled",
        params=(
            Tensor("x"),
            Tensor("y"),
            Tensor("out", read_only=False),
            Scalar("long long", "reduce_len"),
            Scalar("long long", "inner"),
            *_MUL_PARAMS,
            Scalar("long long", "y_si"),
        ),
        body=(
            Let("long long", "o", Cast("long long", Axis("bid", "x"))),
            Let("long long", "nx", Cast("long long", Axis("bdim", "x"))),
            Let(
                "long long",
                "i",
                Bin(
                    "+",
                    Bin("*", Cast("long long", Axis("bid", "y")), Var("nx")),
                    Cast("long long", Axis("tid", "x")),
                ),
            ),
            Let("long long", "row", Bin("*", Var("o"), Var("reduce_len"))),
            Shared("float", "smem", REDUCE_SCRATCH),
            Let("float", "acc", Num("0.f")),
            If(
                Bin("<", Var("i"), Var("inner")),
                (
                    For(
                        "r",
                        Cast("long long", Axis("tid", "y")),
                        Var("reduce_len"),
                        Axis("bdim", "y"),
                        (Assign(Var("acc"), Bin("+", Var("acc"), load)),),
                        type_name="long long",
                    ),
                ),
            ),
            Assign(Var("acc"), Call("block_reduce_sum_y", (Var("acc"), Var("smem")))),
            If(
                Bin("==", Axis("tid", "y"), Num("0")),
                (
                    If(
                        Bin("<", Var("i"), Var("inner")),
                        (
                            Store(
                                "out",
                                Bin("+", Bin("*", Var("o"), Var("inner")), Var("i")),
                                Var("acc"),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def reduce_max_last() -> Kernel:
    """沿最后一维求最大值。"""
    return _reduce_last("reduce_max_last", "block_reduce_max", init="-3.4e38f", combine="max")


def reduce_mean_last() -> Kernel:
    """沿最后一维求均值：归约后除以列数。

    除法在 float 里做（f16 也先读成 float），只有写回时降回存储类型。
    """
    return _reduce_last("reduce_mean_last", "block_reduce_sum", mean=True)


def reduce_scale_last(*, mean: bool = False, divide: bool = False) -> Kernel:
    """``reduce_sum/mean(x, -1) * s``（或 ``/ s``）：归约与标量缩合成一次内核。

    省掉中间 ``(rows,)`` 结果的写回与再读入。缩放参数由调用方按运行期标量
    传入（``div`` 直接除，不先取倒数——否则与"先物化再除"的舍入不同）。
    """
    kind = "mean" if mean else "sum"
    op = "div" if divide else "mul"
    return _reduce_last(
        f"reduce_{kind}_{op}_last",
        "block_reduce_sum",
        mean=mean,
        post_scale=op,
    )


def reduce_any_last() -> Kernel:
    """沿最后一维求逻辑或：任一为真即真。

    bool 在设备上是 0/1 的 1 字节，求和等价于"数真值个数"；块内归约之后
    再看和是否非零。空轴（``cols == 0``）由调用侧按 numpy 语义返回 False。
    """
    return _reduce_last("reduce_any_last", "block_reduce_sum", pred="any")


def reduce_all_last() -> Kernel:
    """沿最后一维求逻辑与：全为真才真。

    "全真"等价于"和等于列数"——bool 元素只可能是 0 或 1，因此这个等式在
    浮点里是精确的（``cols`` 超过 2^24 时求和本身会丢精度，调用侧拒绝）。
    """
    return _reduce_last("reduce_all_last", "block_reduce_sum", pred="all")


_AXIS_REDUCE_INIT = {
    "sum": "0.f",
    "mean": "0.f",
    "max": "-3.4e38f",
    "min": "3.4e38f",
}


def reduce_axis(kind: str, pred: str | None = None) -> Kernel:
    """任意单轴归约：一个线程负责一个输出元素。

    末维归约走 ``reduce_*_last``（一个 block 一行、块内归约），快得多；非末维
    没有连续性可利用——同一行的元素跨了 ``inner`` 步，块内归约也拿不到合并
    访问。这里按 ``(outer, reduce, inner)`` 三段式直接步进：线程 ``idx`` 对应
    ``(o, i)``，沿 reduce 维串行读。它是"只支持最后一维"这条能力限制的兜底
    实现；``inner`` 窄到凑不满一个 warp、或输出平面本身填不满机器时，
    ``reduce_axis_tiled`` 会把 reduce 轴的并行度借过来。

    读入统一转 float 再累加，与末维内核一致：f16 只省存储，不省计算精度。
    """
    if kind not in _AXIS_REDUCE_INIT:
        raise ValueError(f"未知的归约类型 {kind!r}；已支持: {sorted(_AXIS_REDUCE_INIT)}")
    init = Num(_AXIS_REDUCE_INIT[kind])
    load = Cast(
        "float",
        Load(
            "x",
            Bin(
                "+",
                Bin(
                    "*",
                    Paren(
                        Bin(
                            "+",
                            Bin("*", Var("o"), Var("reduce_len")),
                            Var("r"),
                        )
                    ),
                    Var("inner"),
                ),
                Var("i"),
            ),
        ),
    )
    if kind in ("sum", "mean"):
        combine = Bin("+", Var("acc"), load)
    elif kind == "max":
        combine = Cond(Bin(">", load, Var("acc")), load, Var("acc"))
    else:
        combine = Cond(Bin("<", load, Var("acc")), load, Var("acc"))
    result = Var("acc")
    if kind == "mean":
        result = Bin("/", Var("acc"), Cast("float", Var("reduce_len")))
    elif pred == "any":
        result = Cond(Bin("!=", Var("acc"), Num("0.f")), Num("1.f"), Num("0.f"))
    elif pred == "all":
        result = Cond(
            Bin("==", Var("acc"), Cast("float", Var("reduce_len"))),
            Num("1.f"),
            Num("0.f"),
        )
    elif pred is not None:
        raise ValueError(f"未知的 bool 归约判定 {pred!r}；已支持: any / all")
    return Kernel(
        name=f"reduce_{kind}_axis",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "total"),
            Scalar("long long", "reduce_len"),
            Scalar("long long", "inner"),
        ),
        body=(
            Let(
                "long long",
                "idx",
                Bin(
                    "+",
                    Bin("*", Cast("long long", Axis("bid")), Axis("bdim")),
                    Axis("tid"),
                ),
            ),
            If(Bin(">=", Var("idx"), Var("total")), (Return(),)),
            Let("long long", "o", Bin("/", Var("idx"), Var("inner"))),
            Let("long long", "i", Bin("%", Var("idx"), Var("inner"))),
            Let("float", "acc", init),
            For(
                "r",
                Num("0"),
                Var("reduce_len"),
                Num("1"),
                (Assign(Var("acc"), combine),),
                type_name="long long",
            ),
            Store("out", Var("idx"), result),
        ),
    )


_AXIS_REDUCE_TILE_FN = {
    "sum": "block_reduce_sum_y",
    "mean": "block_reduce_sum_y",
    "max": "block_reduce_max_y",
    "min": "block_reduce_min_y",
}


def reduce_axis_tiled(kind: str, pred: str | None = None) -> Kernel:
    """非末维归约的两维铺法：x 沿 inner、y 切 reduce 轴。

    一维铺法（``reduce_axis``）的瓶颈不是访存合并，而是并行度：输出只有
    ``outer * inner`` 个元素，reduce 轴完全串行。这里把 block 摊成
    ``(blockDim.x = inner 方向, blockDim.y = reduce 方向)``：同一 warp 里
    ``threadIdx.x`` 连续的线程读连续 ``inner`` 元素，归约由 ``blockDim.y``
    个线程分摊，最后沿 y 做一次块内树归约（``block_reduce_*_y``）。两维的
    尺寸（``tx`` / ``ty``）由 ``lower/plan.py`` 按形状给。

    网格是 ``(outer, ceil(inner / blockDim.x))``；每块只写自己那一列，
    越界线程（``i >= inner``）照常参与树归约，只是带着累加单位元。
    """
    if kind not in _AXIS_REDUCE_INIT:
        raise ValueError(f"未知的归约类型 {kind!r}；已支持: {sorted(_AXIS_REDUCE_INIT)}")
    init = Num(_AXIS_REDUCE_INIT[kind])
    load = Cast(
        "float",
        Load(
            "x",
            Bin(
                "+",
                Bin("*", Paren(Bin("+", Var("row"), Var("r"))), Var("inner")),
                Var("i"),
            ),
        ),
    )
    if kind in ("sum", "mean"):
        combine = Bin("+", Var("acc"), load)
    elif kind == "max":
        combine = Cond(Bin(">", load, Var("acc")), load, Var("acc"))
    else:
        combine = Cond(Bin("<", load, Var("acc")), load, Var("acc"))
    result = Var("acc")
    if kind == "mean":
        result = Bin("/", Var("acc"), Cast("float", Var("reduce_len")))
    elif pred == "any":
        result = Cond(Bin("!=", Var("acc"), Num("0.f")), Num("1.f"), Num("0.f"))
    elif pred == "all":
        result = Cond(
            Bin("==", Var("acc"), Cast("float", Var("reduce_len"))),
            Num("1.f"),
            Num("0.f"),
        )
    elif pred is not None:
        raise ValueError(f"未知的 bool 归约判定 {pred!r}；已支持: any / all")
    return Kernel(
        name=f"reduce_{kind}_axis_tiled",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "reduce_len"),
            Scalar("long long", "inner"),
        ),
        body=(
            Let("long long", "o", Cast("long long", Axis("bid", "x"))),
            Let("long long", "nx", Cast("long long", Axis("bdim", "x"))),
            Let(
                "long long",
                "i",
                Bin(
                    "+",
                    Bin("*", Cast("long long", Axis("bid", "y")), Var("nx")),
                    Cast("long long", Axis("tid", "x")),
                ),
            ),
            Let("long long", "row", Bin("*", Var("o"), Var("reduce_len"))),
            Shared("float", "smem", REDUCE_SCRATCH),
            Let("float", "acc", init),
            If(
                Bin("<", Var("i"), Var("inner")),
                (
                    For(
                        "r",
                        Cast("long long", Axis("tid", "y")),
                        Var("reduce_len"),
                        Axis("bdim", "y"),
                        (Assign(Var("acc"), combine),),
                        type_name="long long",
                    ),
                ),
            ),
            Assign(
                Var("acc"),
                Call(_AXIS_REDUCE_TILE_FN[kind], (Var("acc"), Var("smem"))),
            ),
            If(
                Bin("==", Axis("tid", "y"), Num("0")),
                (
                    If(
                        Bin("<", Var("i"), Var("inner")),
                        (
                            Store(
                                "out",
                                Bin("+", Bin("*", Var("o"), Var("inner")), Var("i")),
                                result,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def softmax_axis() -> Kernel:
    """任意单轴 softmax：一个线程负责一行，三遍扫描。

    末维走 ``softmax_last``（一个 block 一行，块内两次归约）。非末维的行在
    内存里不连续，块内归约也换不来合并访问，因此这里一个线程串行扫一整行：
    先求最大值、再求 ``exp`` 之和、最后写回。``exp`` 因此要算两遍——换来的是
    不需要 shared、也不需要行内同步。

    与末维内核一致，读入与中间量都是 float，只有 ``out`` 按存储类型写出；
    ``scale`` 是融合 pass 塞进来的标量乘子（``softmax(x, scale)``）。
    """
    base = Bin(
        "+",
        Bin("*", Bin("*", Var("o"), Var("reduce_len")), Var("inner")),
        Var("i"),
    )

    def at(offset: Expr) -> Expr:
        return Bin("+", base, Bin("*", Var("r"), Var("inner")))

    def scaled(offset: Expr) -> Expr:
        return Bin("*", Load("x", at(offset)), Var("sc"))

    return Kernel(
        name="softmax_axis",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "total"),
            Scalar("long long", "reduce_len"),
            Scalar("long long", "inner"),
            Tensor("scale", type_name="float"),
        ),
        body=(
            Let(
                "long long",
                "idx",
                Bin(
                    "+",
                    Bin("*", Cast("long long", Axis("bid")), Axis("bdim")),
                    Axis("tid"),
                ),
            ),
            If(Bin(">=", Var("idx"), Var("total")), (Return(),)),
            Let("long long", "o", Bin("/", Var("idx"), Var("inner"))),
            Let("long long", "i", Bin("%", Var("idx"), Var("inner"))),
            Let("const float", "sc", Index("scale", Num("0"))),
            Let("float", "m", Num("-3.4e38f")),
            For(
                "r",
                Num("0"),
                Var("reduce_len"),
                Num("1"),
                (
                    Let("float", "v", scaled(Num("0"))),
                    Assign(
                        Var("m"),
                        Cond(Bin(">", Var("v"), Var("m")), Var("v"), Var("m")),
                    ),
                ),
                type_name="long long",
            ),
            Let("float", "s", Num("0.f")),
            For(
                "r",
                Num("0"),
                Var("reduce_len"),
                Num("1"),
                (
                    AugAssign(
                        Var("s"),
                        "+",
                        Call(
                            "expf",
                            (Bin("-", scaled(Num("0")), Var("m")),),
                        ),
                    ),
                ),
                type_name="long long",
            ),
            Let("const float", "inv", Bin("/", Num("1.f"), Var("s"))),
            For(
                "r",
                Num("0"),
                Var("reduce_len"),
                Num("1"),
                (
                    Store(
                        "out",
                        at(Num("0")),
                        Bin(
                            "*",
                            Call(
                                "expf",
                                (Bin("-", scaled(Num("0")), Var("m")),),
                            ),
                            Var("inv"),
                        ),
                    ),
                ),
                type_name="long long",
            ),
        ),
    )


def logsumexp_axis() -> Kernel:
    """任意单轴 ``logsumexp``：一个线程负责一行，两遍扫描后写一个标量。

    与 ``softmax_axis`` 同一套铺法（行在内存里不连续，一个线程串行扫完整行），
    但只写**每行一个**结果：``m + log(Σ exp(x - m))``。输出少一维，其展平下标
    正好是 ``o * inner + i``——也就是 ``softmax_axis`` 的行标识 ``idx``，所以
    不需要额外的坐标换算。两遍扫描都把读入提到 float，输出按存储类型写回。
    """
    base = Bin(
        "+",
        Bin("*", Bin("*", Var("o"), Var("reduce_len")), Var("inner")),
        Var("i"),
    )

    def at(offset: Expr) -> Expr:
        return Bin("+", base, Bin("*", Var("r"), Var("inner")))

    return Kernel(
        name="logsumexp_axis",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "total"),
            Scalar("long long", "reduce_len"),
            Scalar("long long", "inner"),
        ),
        body=(
            Let(
                "long long",
                "idx",
                Bin(
                    "+",
                    Bin("*", Cast("long long", Axis("bid")), Axis("bdim")),
                    Axis("tid"),
                ),
            ),
            If(Bin(">=", Var("idx"), Var("total")), (Return(),)),
            Let("long long", "o", Bin("/", Var("idx"), Var("inner"))),
            Let("long long", "i", Bin("%", Var("idx"), Var("inner"))),
            Let("float", "m", Num("-3.4e38f")),
            For(
                "r",
                Num("0"),
                Var("reduce_len"),
                Num("1"),
                (
                    Let("float", "v", Load("x", at(Num("0")))),
                    Assign(
                        Var("m"),
                        Cond(Bin(">", Var("v"), Var("m")), Var("v"), Var("m")),
                    ),
                ),
                type_name="long long",
            ),
            Let("float", "s", Num("0.f")),
            For(
                "r",
                Num("0"),
                Var("reduce_len"),
                Num("1"),
                (
                    AugAssign(
                        Var("s"),
                        "+",
                        Call(
                            "expf",
                            (Bin("-", Load("x", at(Num("0"))), Var("m")),),
                        ),
                    ),
                ),
                type_name="long long",
            ),
            Store("out", Var("idx"), Bin("+", Var("m"), Call("logf", (Var("s"),)))),
        ),
    )


def argmax_last() -> Kernel:
    """沿最后一维取最大值的下标（i32）。

    两段式：先做一次块内最大值归约，再让"自己的最大值等于全局最大值"的线程
    用 ``atomicMin`` 竞争最小下标。取最小下标是 numpy/PyTorch 的约定——并列
    最大值时返回**第一次出现**的位置。
    """
    return Kernel(
        name="argmax_last",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False, type_name="int"),
            Scalar("long long", "rows"),
            Scalar("long long", "cols"),
        ),
        body=(
            Let("long long", "row", Axis("bid")),
            If(Bin(">=", Var("row"), Var("rows")), (Return(),)),
            Ptr("xr", "x", Bin("*", Var("row"), Var("cols"))),
            Shared("float", "smem", REDUCE_SCRATCH),
            Shared("int", "ibuf", 1),
            Let("float", "best", Num("-3.4e38f")),
            Let("int", "best_i", Num("-1")),
            For(
                "i",
                Axis("tid"),
                Var("cols"),
                Axis("bdim"),
                (
                    Let("float", "v", Load("xr", Var("i"))),
                    If(
                        Bin(">", Var("v"), Var("best")),
                        (
                            Assign(Var("best"), Var("v")),
                            Assign(Var("best_i"), Cast("int", Var("i"))),
                        ),
                    ),
                ),
            ),
            Let(
                "float",
                "m",
                Call("block_reduce_max", (Var("best"), Var("smem"))),
            ),
            If(
                Bin("==", Axis("tid"), Num("0")),
                (Store("ibuf", Num("0"), Cast("int", Var("cols")), raw=True),),
            ),
            Sync(),
            If(
                Bin("==", Var("best"), Var("m")),
                (AtomicMin("ibuf", Num("0"), Var("best_i")),),
            ),
            Sync(),
            If(
                Bin("==", Axis("tid"), Num("0")),
                (Store("out", Var("row"), Index("ibuf", Num("0")), raw=True),),
            ),
        ),
    )


def argmin_last() -> Kernel:
    """沿最后一维取最小值的下标（i32），与 ``argmax_last`` 同一套两段式。

    预置里只有 ``block_reduce_max``，没有 min 版本：把每线程最小值取负再过
    最大值归约，得到的 ``-m`` 就是全局最小值——对 IEEE 浮点取负是精确的
    （含 ``±0``，因为 ``-0 == 0``），不需要为它新增一个块内归约实现。
    并列最小值同样交给 ``atomicMin`` 取**第一次出现**的下标。
    """
    return Kernel(
        name="argmin_last",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False, type_name="int"),
            Scalar("long long", "rows"),
            Scalar("long long", "cols"),
        ),
        body=(
            Let("long long", "row", Axis("bid")),
            If(Bin(">=", Var("row"), Var("rows")), (Return(),)),
            Ptr("xr", "x", Bin("*", Var("row"), Var("cols"))),
            Shared("float", "smem", REDUCE_SCRATCH),
            Shared("int", "ibuf", 1),
            Let("float", "best", Num("3.4e38f")),
            Let("int", "best_i", Num("-1")),
            For(
                "i",
                Axis("tid"),
                Var("cols"),
                Axis("bdim"),
                (
                    Let("float", "v", Load("xr", Var("i"))),
                    If(
                        Bin("<", Var("v"), Var("best")),
                        (
                            Assign(Var("best"), Var("v")),
                            Assign(Var("best_i"), Cast("int", Var("i"))),
                        ),
                    ),
                ),
            ),
            Let(
                "float",
                "m",
                Call(
                    "block_reduce_max",
                    (Bin("-", Num("0.f"), Var("best")), Var("smem")),
                ),
            ),
            If(
                Bin("==", Axis("tid"), Num("0")),
                (Store("ibuf", Num("0"), Cast("int", Var("cols")), raw=True),),
            ),
            Sync(),
            If(
                Bin("==", Var("best"), Bin("-", Num("0.f"), Var("m"))),
                (AtomicMin("ibuf", Num("0"), Var("best_i")),),
            ),
            Sync(),
            If(
                Bin("==", Axis("tid"), Num("0")),
                (Store("out", Var("row"), Index("ibuf", Num("0")), raw=True),),
            ),
        ),
    )


def softmax_last(cache: int = 0) -> Kernel:
    """沿最后一维的 softmax：一个 block 负责一行，两段归约 + 三段重扫。

    ``cache`` 非 0 时把每线程负责的 ``cols / block`` 个缩放值留在寄存器里，
    第二、三段不再重读显存（``exp`` 也只算一遍，结果存进另一个数组）。
    原生探针实测（32768×1024 f16、block=256）：0.510 → 0.321 ms，输出
    **逐位一致**（求和顺序不变，``expf`` 是纯函数）。
    """

    def _scan(body: tuple) -> For:
        return For("i", Axis("tid"), Var("cols"), Axis("bdim"), body)

    def _slot() -> Expr:
        """``tid + k * bdim``：cache 版里第 k 个元素的下标。"""
        return Bin("+", Axis("tid"), Bin("*", Var("k"), Axis("bdim")))

    def _cache_loop(body: tuple) -> For:
        return For(
            "k", Num(0), Num(cache), Num(1), body, incr="++", type_name="int"
        )

    def _scaled(i: Expr) -> Expr:
        """``%LD%(xr[i]) * sc``"""
        return Bin("*", Load("xr", i), Var("sc"))

    prologue = (
        Let("long long", "row", Axis("bid")),
        If(Bin(">=", Var("row"), Var("rows")), (Return(),)),
        Ptr("xr", "x", Bin("*", Var("row"), Var("cols"))),
        Ptr(
            "orow",
            "out",
            Bin("*", Var("row"), Var("cols")),
            const=False,
        ),
        Let("const float", "sc", Index("scale", Num("0"))),
        Shared("float", "smem", REDUCE_SCRATCH),
    )
    if cache:
        tail = (
            ArrayDecl("float", "xc", cache, None),
            Let("float", "m", Num("-3.4e38f")),
            _cache_loop(
                (
                    Let("float", "xv", _scaled(_slot())),
                    Store("xc", Var("k"), Var("xv"), raw=True),
                    Assign(
                        Var("m"),
                        Cond(
                            Bin(">", Var("xv"), Var("m")),
                            Var("xv"),
                            Var("m"),
                        ),
                    ),
                )
            ),
            Assign(Var("m"), Call("block_reduce_max", (Var("m"), Var("smem")))),
            ArrayDecl("float", "xe", cache, None),
            Let("float", "s", Num("0.f")),
            _cache_loop(
                (
                    Let(
                        "float",
                        "e",
                        Call(
                            "expf",
                            (Bin("-", Index("xc", Var("k")), Var("m")),),
                        ),
                    ),
                    Store("xe", Var("k"), Var("e"), raw=True),
                    AugAssign(Var("s"), "+", Var("e")),
                )
            ),
            Assign(Var("s"), Call("block_reduce_sum", (Var("s"), Var("smem")))),
            Let("float", "inv", Bin("/", Num("1.f"), Var("s"))),
            _cache_loop(
                (
                    Store(
                        "orow",
                        _slot(),
                        Bin("*", Index("xe", Var("k")), Var("inv")),
                    ),
                )
            ),
        )
    else:
        tail = (
            Let("float", "m", Num("-3.4e38f")),
            _scan(
                (
                    Let("float", "v", _scaled(Var("i"))),
                    Assign(
                        Var("m"),
                        Cond(
                            Bin(">", Var("v"), Var("m")),
                            Var("v"),
                            Var("m"),
                        ),
                    ),
                )
            ),
            Assign(Var("m"), Call("block_reduce_max", (Var("m"), Var("smem")))),
            Let("float", "s", Num("0.f")),
            _scan(
                (
                    AugAssign(
                        Var("s"),
                        "+",
                        Call(
                            "expf",
                            (Bin("-", _scaled(Var("i")), Var("m")),),
                        ),
                    ),
                )
            ),
            Assign(Var("s"), Call("block_reduce_sum", (Var("s"), Var("smem")))),
            Let("float", "inv", Bin("/", Num("1.f"), Var("s"))),
            _scan(
                (
                    Store(
                        "orow",
                        Var("i"),
                        Bin(
                            "*",
                            Call(
                                "expf",
                                (
                                    Bin(
                                        "-",
                                        _scaled(Var("i")),
                                        Var("m"),
                                    ),
                                ),
                            ),
                            Var("inv"),
                        ),
                    ),
                )
            ),
        )

    return Kernel(
        name="softmax_last",
        params=(
            Tensor("x"),
            Tensor("out", read_only=False),
            Scalar("long long", "rows"),
            Scalar("long long", "cols"),
            Tensor("scale", type_name="float"),
        ),
        body=prologue + tail,
    )
