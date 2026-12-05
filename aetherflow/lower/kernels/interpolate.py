"""二维空间插值：最近邻 / 双线性 / 双三次，前向与反向。

坐标口径与 ``ir/ops.py`` 的参考实现逐字对应（整数分子/分母，不是浮点
scale）：

- nearest：``ih = (long long)oh * H / OH``；
- bilinear / align_corners=False：``src = ((2*dst+1)*in - out) / (2*out)``，
  再截断到 ``[0, in-1]``；
- bilinear / align_corners=True：``src = dst * (in-1) / (out-1)``；
- bicubic：坐标公式同上，但**不截断**源坐标：``i0 = floor(src)``，四个
  采样下标 ``i0-1..i0+2`` 各自夹到 ``[0, in-1]``，权重是 Keys 核
  （``a=-0.75``）。边界格因此会重复取用边界像素，权重和仍为 1。

``align_corners`` 是构图期属性，因此在这里展开成两套语句，执行期不分支。

反向用原子加：多个输出格可能命中同一个输入格（最近邻的重复采样、双线性
在 in/out 不成比例时的重叠、双三次的 4x4 支撑与边界夹取），覆盖写会丢
梯度。
"""

from __future__ import annotations

from typing import Optional

from ..kernel import (
    Assign,
    AtomicAdd,
    AugAssign,
    Bin,
    Call,
    Cast,
    Cond,
    Expr,
    For,
    If,
    Kernel,
    Let,
    Load,
    Num,
    Paren,
    Ptr,
    Scalar,
    Store,
    Tensor,
    Var,
)
from ..indexing import Layout
from .common import _flat_loop
from .image import _image_slice, _split_output_index, _tap_at

# NCDHW 的展平顺序：通道后的三段是 D/H/W。5D 只用于 interpolate，
# 布局放在这里而不是 image.py，避免把二维图像寻址的约定继续外扩。
_FIVE_D_LAYOUT = Layout(("n", "c", "d", "h", "w"), (None, "C", "D", "H", "W"))


def _params(scale: bool = False) -> tuple:
    base = (
        Tensor("x"),
        Tensor("out", read_only=False),
        Scalar("int", "C"),
        Scalar("int", "H"),
        Scalar("int", "W"),
        Scalar("int", "OH"),
        Scalar("int", "OW"),
        Scalar("long long", "total"),
    )
    if scale:
        # SH/SW 是宿主侧算好的浮点缩放 s，落成 float：
        # - 非抗锯齿 scale 口径：1/scale_factor，与参考实现的 float32 坐标同路；
        # - 抗锯齿：1/scale_factor 或 size 口径的 in/out，参考用 float64 算，
        #   这里的 float32 误差远小于 conformance 容差。
        return base + (Scalar("float", "SH"), Scalar("float", "SW"))
    return base


def _backward_params(scale: bool = False) -> tuple:
    base = (
        Tensor("dy"),
        Tensor("dx", read_only=False),
        Scalar("int", "C"),
        Scalar("int", "H"),
        Scalar("int", "W"),
        Scalar("int", "OH"),
        Scalar("int", "OW"),
        Scalar("long long", "total"),
    )
    if scale:
        return base + (Scalar("float", "SH"), Scalar("float", "SW"))
    return base


def _index_expr(ih: Expr, iw: Expr) -> Expr:
    """``(long long)ih * W + iw``——与 :func:`_tap_at` 的偏移公式相同。"""
    return Bin("+", Bin("*", Cast("long long", ih), Var("W")), iw)


def _params_5d(scale: bool = False) -> tuple:
    """5D（NCDHW）参数：多一个 D / OD，scale 口径多一个 SD。"""
    base = (
        Tensor("x"),
        Tensor("out", read_only=False),
        Scalar("int", "C"),
        Scalar("int", "D"),
        Scalar("int", "H"),
        Scalar("int", "W"),
        Scalar("int", "OD"),
        Scalar("int", "OH"),
        Scalar("int", "OW"),
        Scalar("long long", "total"),
    )
    if scale:
        return base + (
            Scalar("float", "SD"),
            Scalar("float", "SH"),
            Scalar("float", "SW"),
        )
    return base


def _backward_params_5d(scale: bool = False) -> tuple:
    base = (
        Tensor("dy"),
        Tensor("dx", read_only=False),
        Scalar("int", "C"),
        Scalar("int", "D"),
        Scalar("int", "H"),
        Scalar("int", "W"),
        Scalar("int", "OD"),
        Scalar("int", "OH"),
        Scalar("int", "OW"),
        Scalar("long long", "total"),
    )
    if scale:
        return base + (
            Scalar("float", "SD"),
            Scalar("float", "SH"),
            Scalar("float", "SW"),
        )
    return base


def _split_output_index_5d() -> tuple:
    """展平下标 -> ``(n, c, od, oh, ow)``（按 ``(N, C, D, H, W)`` 行优先）。"""
    return _FIVE_D_LAYOUT.unravel_steps(
        Var("idx"), ("n", "c", "od", "oh", "ow")
    )


def _image_slice_5d(buf: str, name: str = "base", *, const: bool = True) -> Ptr:
    """``x + ((long long)n * C + c) * (long long)D * H * W``"""
    return Ptr(name, buf, _FIVE_D_LAYOUT.offset(("n", "c")), const=const)


def _flat_5d(id_: Expr, ih: Expr, iw: Expr) -> Expr:
    """``((long long)d * H + h) * W + w``：通道平面内的三段下标。"""
    return Bin(
        "+",
        Bin(
            "*",
            Paren(
                Bin(
                    "+",
                    Bin("*", Cast("long long", id_), Var("H")),
                    ih,
                )
            ),
            Var("W"),
        ),
        iw,
    )


def _nearest_index(prefix: str, out_var: str, in_dim: str, out_dim: str) -> Let:
    """``int <prefix> = (long long)<o> * <in> / <out>``（整数除法即下取整）。"""
    return Let(
        "int",
        prefix,
        Cast(
            "int",
            Paren(
                Bin(
                    "/",
                    Paren(Bin("*", Cast("long long", Var(out_var)), Var(in_dim))),
                    Var(out_dim),
                )
            ),
        ),
    )


def _bilinear_index(
    prefix: str,
    out_var: str,
    in_dim: str,
    out_dim: str,
    *,
    align_corners: bool,
) -> tuple:
    """一个轴的 ``num/den -> i0/rem/lam/i1`` 语句序列。

    分子分母都是整数：``src = num / den``，``i0 = num // den``，
    ``lam = (num - i0*den) / den``。这样参考实现（numpy 整数除法）与设备
    内核（``long long`` 除法）得到逐位相同的坐标，不受浮点 scale 的边界抖动
    影响。
    """
    if align_corners:
        num = Let(
            "long long",
            prefix + "num",
            Bin(
                "*",
                Cast("long long", Var(out_var)),
                Paren(Bin("-", Var(in_dim), Num("1"))),
            ),
        )
        den = Let(
            "int",
            prefix + "den",
            Cond(
                Bin(">", Var(out_dim), Num("1")),
                Bin("-", Var(out_dim), Num("1")),
                Num("1"),
            ),
        )
        clamps: tuple = ()
    else:
        num = Let(
            "long long",
            prefix + "num",
            Bin(
                "-",
                Bin(
                    "*",
                    Paren(
                        Bin(
                            "+",
                            Bin("*", Cast("long long", Var(out_var)), Num("2")),
                            Num("1"),
                        )
                    ),
                    Var(in_dim),
                ),
                Var(out_dim),
            ),
        )
        # 下界对应 torch 的 src<0 -> 0；上界是双线性插值的标准定义。H==1 时
        # 上界为 0，整轴退化成取唯一的像素。
        cap = Bin(
            "*",
            Cast(
                "long long",
                Paren(Bin("-", Var(in_dim), Num("1"))),
            ),
            Paren(Bin("*", Num("2"), Var(out_dim))),
        )
        clamps = (
            Let("long long", prefix + "cap", cap),
            If(
                Bin("<", Var(prefix + "num"), Num("0")),
                (Assign(Var(prefix + "num"), Num("0")),),
            ),
            If(
                Bin(">", Var(prefix + "num"), Var(prefix + "cap")),
                (Assign(Var(prefix + "num"), Var(prefix + "cap")),),
            ),
        )
        den = Let(
            "int", prefix + "den", Bin("*", Num("2"), Var(out_dim))
        )

    return (num,) + clamps + (
        den,
        Let(
            "int",
            prefix + "0",
            Cast(
                "int",
                Paren(
                    Bin("/", Var(prefix + "num"), Var(prefix + "den"))
                ),
            ),
        ),
        Let(
            "int",
            prefix + "rem",
            Cast(
                "int",
                Paren(
                    Bin(
                        "-",
                        Var(prefix + "num"),
                        Bin(
                            "*",
                            Cast("long long", Var(prefix + "0")),
                            Var(prefix + "den"),
                        ),
                    )
                ),
            ),
        ),
        Let(
            "float",
            prefix + "lam",
            Bin(
                "/",
                Cast("float", Var(prefix + "rem")),
                Cast("float", Var(prefix + "den")),
            ),
        ),
        Let(
            "int",
            prefix + "1",
            Bin(
                "+",
                Var(prefix + "0"),
                Paren(
                    Cond(
                        Bin(
                            "<",
                            Paren(Bin("+", Var(prefix + "0"), Num("1"))),
                            Var(in_dim),
                        ),
                        Num("1"),
                        Num("0"),
                    )
                ),
            ),
        ),
    )


def _floor_div(num: Expr, den: Expr) -> Expr:
    """``num / den`` 的 floor 形式（C 的 ``/`` 对负数是向零截断）。

    ``src`` 为负时双三次必须选它下面那一格：``floor(-0.25) = -1``，而
    ``(int)(-0.25) = 0`` 会让四 tap 整体右移一格，实测与 PyTorch 差一个
    像素。对负数用 ``(num - den + 1) / den`` 还原出 floor。
    """
    return Cond(
        Bin("<", num, Num("0")),
        Bin(
            "/",
            Paren(Bin("-", num, Paren(Bin("-", den, Num("1"))))),
            den,
        ),
        Bin("/", num, den),
    )


def _clamp_index(expr: Expr, cap: Expr) -> Expr:
    """把采样下标夹到 ``[0, cap]``（``cap`` 是 ``in_dim - 1``）。"""
    return Cond(
        Bin("<", expr, Num("0")),
        Num("0"),
        Cond(Bin(">", expr, cap), cap, expr),
    )


def _nearest_index_scale(
    prefix: str, out_var: str, in_dim: str, scale_var: str
) -> tuple:
    """``ih = (int)(SH * oh)``，再夹到 ``[0, H-1]``。

    PyTorch 的最近邻在给出 scale_factor 时用 ``scale * dst``（不是 in/out）；
    乘积非负，C 的 ``(int)`` 截断即 floor。
    """
    cap = Bin("-", Var(in_dim), Num("1"))
    raw = Cast(
        "int", Paren(Bin("*", Var(scale_var), Cast("float", Var(out_var))))
    )
    return (
        Let(
            "int",
            prefix,
            Cond(
                Bin(">", raw, cap),
                cap,
                Cond(Bin("<", raw, Num("0")), Num("0"), raw),
            ),
        ),
    )


def _bilinear_index_scale(
    prefix: str, out_var: str, in_dim: str, scale_var: str
) -> tuple:
    """``src = SH*(oh+0.5) - 0.5``，下界截到 0，再拆 ``i0 / lam / i1``。"""
    cap = Bin("-", Var(in_dim), Num("1"))
    src = Let(
        "float",
        prefix + "src",
        Bin(
            "-",
            Bin(
                "*",
                Var(scale_var),
                Paren(Bin("+", Cast("float", Var(out_var)), Num("0.5f"))),
            ),
            Num("0.5f"),
        ),
    )
    return (
        src,
        If(
            Bin("<", Var(prefix + "src"), Num("0.f")),
            (Assign(Var(prefix + "src"), Num("0.f")),),
        ),
        Let(
            "int",
            prefix + "0",
            _clamp_index(Cast("int", Paren(Var(prefix + "src"))), cap),
        ),
        Let(
            "float",
            prefix + "lam",
            Bin(
                "-",
                Var(prefix + "src"),
                Cast("float", Var(prefix + "0")),
            ),
        ),
        Let(
            "int",
            prefix + "1",
            Bin(
                "+",
                Var(prefix + "0"),
                Paren(
                    Cond(
                        Bin(
                            "<",
                            Paren(Bin("+", Var(prefix + "0"), Num("1"))),
                            Var(in_dim),
                        ),
                        Num("1"),
                        Num("0"),
                    )
                ),
            ),
        ),
    )


def _cubic_index_head(prefix: str, num: Let, den: Let) -> tuple:
    """``num/den -> i0 / rem / t``：双三次坐标的统一收尾。

    ``i0`` 用 floor（``_floor_div``）：``src`` 为负时 C 的向零截断会选错格。
    """
    return (
        num,
        den,
        Let(
            "int",
            prefix + "0",
            Cast(
                "int",
                Paren(_floor_div(Var(prefix + "num"), Var(prefix + "den"))),
            ),
        ),
        Let(
            "int",
            prefix + "rem",
            Cast(
                "int",
                Paren(
                    Bin(
                        "-",
                        Var(prefix + "num"),
                        Bin(
                            "*",
                            Cast("long long", Var(prefix + "0")),
                            Var(prefix + "den"),
                        ),
                    )
                ),
            ),
        ),
        Let(
            "float",
            prefix + "t",
            Bin(
                "/",
                Cast("float", Var(prefix + "rem")),
                Cast("float", Var(prefix + "den")),
            ),
        ),
    )


def _cubic_axis(
    prefix: str,
    out_var: str,
    in_dim: str,
    out_dim: str,
    *,
    align_corners: bool,
    scale: Optional[str] = None,
) -> tuple:
    """一个轴的 ``num/den -> t 与四个 tap / 权重`` 语句序列。

    坐标分子分母与双线性相同，但**不做双线性的截断**：``i0`` 用 floor，
    四个 tap ``i0-1..i0+2`` 各自夹取。权重是 Keys 核 ``a=-0.75``：

    ``w0 = a*t*u^2``、``w1 = ((a+2)t - (a+3))t^2 + 1``、
    ``w2`` 同 ``w1`` 换 ``u = 1-t``、``w3 = a*t^2*u``，其中
    ``u = 1-t``。四个权重恒和为 1。
    """
    if scale is not None:
        # scale_factor 口径：src = (oh + 0.5) / scale - 0.5（SH 已是 1/s）；
        # 双三次不截断负坐标，i0 用 floorf。
        head = (
            Let(
                "float",
                prefix + "src",
                Bin(
                    "-",
                    Bin(
                        "*",
                        Var(scale),
                        Paren(
                            Bin("+", Cast("float", Var(out_var)), Num("0.5f"))
                        ),
                    ),
                    Num("0.5f"),
                ),
            ),
            Let(
                "int",
                prefix + "0",
                Cast("int", Paren(Call("floorf", (Var(prefix + "src"),)))),
            ),
            Let(
                "float",
                prefix + "t",
                Bin(
                    "-",
                    Var(prefix + "src"),
                    Cast("float", Var(prefix + "0")),
                ),
            ),
        )
    elif align_corners:
        num = Let(
            "long long",
            prefix + "num",
            Bin(
                "*",
                Cast("long long", Var(out_var)),
                Paren(Bin("-", Var(in_dim), Num("1"))),
            ),
        )
        den = Let(
            "int",
            prefix + "den",
            Cond(
                Bin(">", Var(out_dim), Num("1")),
                Bin("-", Var(out_dim), Num("1")),
                Num("1"),
            ),
        )
        head = _cubic_index_head(prefix, num, den)
    else:
        num = Let(
            "long long",
            prefix + "num",
            Bin(
                "-",
                Bin(
                    "*",
                    Paren(
                        Bin(
                            "+",
                            Bin("*", Cast("long long", Var(out_var)), Num("2")),
                            Num("1"),
                        )
                    ),
                    Var(in_dim),
                ),
                Var(out_dim),
            ),
        )
        den = Let("int", prefix + "den", Bin("*", Num("2"), Var(out_dim)))
        head = _cubic_index_head(prefix, num, den)

    cap = Bin("-", Var(in_dim), Num("1"))
    t = Var(prefix + "t")
    u = Var(prefix + "u")
    return head + (
        Let("float", prefix + "u", Bin("-", Num("1.f"), t)),
        Let(
            "int",
            prefix + "t0",
            _clamp_index(Bin("-", Var(prefix + "0"), Num("1")), cap),
        ),
        Let("int", prefix + "t1", _clamp_index(Var(prefix + "0"), cap)),
        Let(
            "int",
            prefix + "t2",
            _clamp_index(Bin("+", Var(prefix + "0"), Num("1")), cap),
        ),
        Let(
            "int",
            prefix + "t3",
            _clamp_index(Bin("+", Var(prefix + "0"), Num("2")), cap),
        ),
        Let(
            "float",
            prefix + "w0",
            Bin(
                "*",
                Bin("*", Bin("*", Num("-0.75f"), t), u),
                u,
            ),
        ),
        Let(
            "float",
            prefix + "w1",
            Bin(
                "+",
                Bin(
                    "*",
                    Bin(
                        "*",
                        Paren(
                            Bin(
                                "-",
                                Bin("*", Num("1.25f"), t),
                                Num("2.25f"),
                            )
                        ),
                        t,
                    ),
                    t,
                ),
                Num("1.f"),
            ),
        ),
        Let(
            "float",
            prefix + "w2",
            Bin(
                "+",
                Bin(
                    "*",
                    Bin(
                        "*",
                        Paren(
                            Bin(
                                "-",
                                Bin("*", Num("1.25f"), u),
                                Num("2.25f"),
                            )
                        ),
                        u,
                    ),
                    u,
                ),
                Num("1.f"),
            ),
        ),
        Let(
            "float",
            prefix + "w3",
            Bin(
                "*",
                Bin("*", Bin("*", Num("-0.75f"), t), t),
                u,
            ),
        ),
    )


def _aa_weight(
    prefix: str,
    loop_var: str,
    src_var: str,
    k_var: str,
    lo_var: str,
    in_dim: str,
    mode: str,
) -> tuple:
    """循环体内一个 tap 的权重（越界为 0），对应 ``_aa_kernel`` / ``_aa_axis``。

    ``prefix`` 是循环体内的局部前缀，``src_var`` / ``k_var`` / ``lo_var`` 指向
    轴头已经算好的 ``src / k / ceil(src-radius)``。tap 下标是 ``lo + i``，
    距离 ``d = (idx - src) / k``；越界 tap 权重置 0，与参考实现"只保留落在
    ``[0, in)`` 的 tap"等价。
    """
    raw = Let(
        "int",
        prefix + "raw",
        Bin("+", Var(lo_var), Cast("int", Var(loop_var))),
    )
    # 越界 tap 的权重是 0，但下标仍会被用于读/原子加，必须夹到 [0, in-1]，
    # 否则会读到分配区之外。距离仍用未夹取的下标算（与参考实现一致：
    # 越界 tap 的权重反正会被置 0）。
    idx = Let(
        "int",
        prefix + "idx",
        Cond(
            Bin(">", Var(prefix + "raw"), Num("-1")),
            Cond(
                Bin("<", Var(prefix + "raw"), Var(in_dim)),
                Var(prefix + "raw"),
                Bin("-", Var(in_dim), Num("1")),
            ),
            Num("0"),
        ),
    )
    d = Let(
        "float",
        prefix + "d",
        Bin(
            "/",
            Paren(Bin("-", Cast("float", Var(prefix + "raw")), Var(src_var))),
            Var(k_var),
        ),
    )
    ad = Let("float", prefix + "ad", Call("fabsf", (Var(prefix + "d"),)))
    if mode == "bilinear":
        core = Bin("-", Num("1.f"), Var(prefix + "ad"))
        core = Cond(Bin(">", core, Num("0.f")), core, Num("0.f"))
    else:
        # Keys 核 a=-0.5：1<|d|<2 时为 a(|d|^3 - 5|d|^2 + 8|d| - 4)。
        ad2 = Bin("*", Var(prefix + "ad"), Var(prefix + "ad"))
        base = Bin(
            "-",
            Bin(
                "+",
                Bin(
                    "-",
                    Bin("*", ad2, Var(prefix + "ad")),
                    Bin("*", Num("5.f"), ad2),
                ),
                Bin("*", Num("8.f"), Var(prefix + "ad")),
            ),
            Num("4.f"),
        )
        core = Cond(
            Bin("<=", Var(prefix + "ad"), Num("1.f")),
            Bin(
                "+",
                Bin(
                    "*",
                    Bin(
                        "-",
                        Bin("*", Num("1.5f"), Var(prefix + "ad")),
                        Num("2.5f"),
                    ),
                    ad2,
                ),
                Num("1.f"),
            ),
            Cond(
                Bin("<", Var(prefix + "ad"), Num("2.f")),
                Bin("*", Num("-0.5f"), Paren(base)),
                Num("0.f"),
            ),
        )
    wc = Let("float", prefix + "wc", core)
    w = Let(
        "float",
        prefix + "w",
        Cond(
            Bin(">", Var(prefix + "raw"), Num("-1")),
            Cond(
                Bin("<", Var(prefix + "raw"), Var(in_dim)),
                Var(prefix + "wc"),
                Num("0.f"),
            ),
            Num("0.f"),
        ),
    )
    return raw, idx, d, ad, wc, w


def _aa_axis_head(
    prefix: str,
    out_var: str,
    in_dim: str,
    s_var: str,
    n_taps: int,
    *,
    mode: str,
) -> tuple:
    """一个轴的 ``k / radius / src / lo / 权重和``，循环变量名是 ``prefix+i``。

    ``s`` 由宿主传入：``1/scale_factor``（scale 口径）或 ``in/out``（size
    口径）。``k = max(s, 1)`` 让上采样不展宽核；``radius`` 对 bilinear 为
    ``k``、bicubic 为 ``2k``。tap 下标从 ``ceil(src-radius)`` 起共 ``n_taps``
    个（编译期常量），越界权重为 0。
    """
    bicubic = mode == "bicubic"
    stmts = [
        Let(
            "float",
            prefix + "k",
            Cond(Bin(">", Var(s_var), Num("1.f")), Var(s_var), Num("1.f")),
        ),
        Let(
            "float",
            prefix + "rad",
            Bin(
                "*",
                Num("2.f" if bicubic else "1.f"),
                Var(prefix + "k"),
            ),
        ),
        Let(
            "float",
            prefix + "src",
            Bin(
                "-",
                Bin(
                    "*",
                    Var(s_var),
                    Paren(Bin("+", Cast("float", Var(out_var)), Num("0.5f"))),
                ),
                Num("0.5f"),
            ),
        ),
    ]
    if not bicubic:
        stmts.append(
            If(
                Bin("<", Var(prefix + "src"), Num("0.f")),
                (Assign(Var(prefix + "src"), Num("0.f")),),
            )
        )
    loop = prefix + "i"
    stmts.extend(
        (
            Let(
                "int",
                prefix + "lo",
                Cast(
                    "int",
                    Paren(
                        Call(
                            "ceilf",
                            (
                                Bin(
                                    "-",
                                    Var(prefix + "src"),
                                    Var(prefix + "rad"),
                                ),
                            ),
                        )
                    ),
                ),
            ),
            Let("float", prefix + "sum", Num("0.f")),
            For(
                loop,
                Num("0"),
                Num(str(n_taps)),
                Num("1"),
                _aa_weight(
                    prefix + "a",
                    loop,
                    prefix + "src",
                    prefix + "k",
                    prefix + "lo",
                    in_dim,
                    mode,
                )
                + (AugAssign(Var(prefix + "sum"), "+", Var(prefix + "aw")),),
            ),
        )
    )
    return tuple(stmts)


def _aa_inner(
    prefix: str,
    loop_var: str,
    src: str,
    k: str,
    lo: str,
    n_taps: int,
    mode: str,
    build,
) -> For:
    """内层 tap 循环：逐 tap 计算权重，把 ``build`` 的语句放进循环体。"""
    return For(
        loop_var,
        Num("0"),
        Num(str(n_taps)),
        Num("1"),
        _aa_weight(prefix, loop_var, src, k, lo, "W", mode) + build,
    )


def interpolate_aa(*, mode: str, n_taps_h: int, n_taps_w: int) -> Kernel:
    """抗锯齿插值前向：一个线程一个输出格，按展宽核双循环累加。

    与固定四角/4x4 的内核不同，tap 数是构图期常量（``n_taps_h/w``，由
    ``_aa_tap_count`` 给出），核宽随 ``s = 1/scale`` 变化，因此权重必须在
    运行期按 ``(i - src)/k`` 算，最后除以两轴的权重和。
    """
    return Kernel(
        name="interpolate_aa",
        params=_params(scale=True),
        body=_flat_loop(
            _split_output_index("ow", "oh", "OW", "OH")
            + (_image_slice("x"),)
            + _aa_axis_head("h", "oh", "H", "SH", n_taps_h, mode=mode)
            + _aa_axis_head("w", "ow", "W", "SW", n_taps_w, mode=mode)
            + (
                Let("float", "acc", Num("0.f")),
                For(
                    "hi",
                    Num("0"),
                    Num(str(n_taps_h)),
                    Num("1"),
                    _aa_weight("hb", "hi", "hsrc", "hk", "hlo", "H", mode)
                    + (
                        _aa_inner(
                            "wb",
                            "wi",
                            "wsrc",
                            "wk",
                            "wlo",
                            n_taps_w,
                            mode,
                            (
                                AugAssign(
                                    Var("acc"),
                                    "+",
                                    Bin(
                                        "*",
                                        Bin("*", Var("hbw"), Var("wbw")),
                                        Load(
                                            "base",
                                            _tap_at(
                                                Var("hbidx"), Var("wbidx")
                                            ).index,
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                Store(
                    "out",
                    Var("idx"),
                    Bin(
                        "/",
                        Var("acc"),
                        Paren(Bin("*", Var("hsum"), Var("wsum"))),
                    ),
                ),
            )
        ),
    )


def interpolate_aa_backward(*, mode: str, n_taps_h: int, n_taps_w: int) -> Kernel:
    """抗锯齿插值反向：dy 按展宽核的二维权重散射回源格。

    每个 tap 的贡献是 ``dy / (sum_h * sum_w) * w_h * w_w``；多个输出格的
    展宽核会重叠，必须 atomicAdd。
    """
    return Kernel(
        name="interpolate_aa_backward",
        params=_backward_params(scale=True),
        body=_flat_loop(
            _split_output_index("ow", "oh", "OW", "OH")
            + (_image_slice("dx", const=False),)
            + _aa_axis_head("h", "oh", "H", "SH", n_taps_h, mode=mode)
            + _aa_axis_head("w", "ow", "W", "SW", n_taps_w, mode=mode)
            + (
                Let(
                    "float",
                    "g",
                    Bin(
                        "/",
                        Load("dy", Var("idx")),
                        Paren(Bin("*", Var("hsum"), Var("wsum"))),
                    ),
                ),
                For(
                    "hi",
                    Num("0"),
                    Num(str(n_taps_h)),
                    Num("1"),
                    _aa_weight("hb", "hi", "hsrc", "hk", "hlo", "H", mode)
                    + (
                        _aa_inner(
                            "wb",
                            "wi",
                            "wsrc",
                            "wk",
                            "wlo",
                            n_taps_w,
                            mode,
                            (
                                AtomicAdd(
                                    "base",
                                    _index_expr(
                                        Var("hbidx"), Var("wbidx")
                                    ),
                                    Bin(
                                        "*",
                                        Bin("*", Var("g"), Var("hbw")),
                                        Var("wbw"),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        ),
    )


def interpolate_nearest(*, scale: bool = False) -> Kernel:
    """一个线程一个输出格，取最近邻源点。"""
    ih = (
        _nearest_index_scale("ih", "oh", "H", "SH")
        if scale
        else (_nearest_index("ih", "oh", "H", "OH"),)
    )
    iw = (
        _nearest_index_scale("iw", "ow", "W", "SW")
        if scale
        else (_nearest_index("iw", "ow", "W", "OW"),)
    )
    return Kernel(
        name="interpolate_nearest",
        params=_params(scale),
        body=_flat_loop(
            _split_output_index("ow", "oh", "OW", "OH")
            + (_image_slice("x"),)
            + ih
            + iw
            + (
                Store(
                    "out",
                    Var("idx"),
                    Load("base", _tap_at(Var("ih"), Var("iw")).index),
                ),
            )
        ),
    )


def interpolate_bilinear(
    *, align_corners: bool, scale: bool = False
) -> Kernel:
    """一个线程一个输出格，四角加权。

    权重按 ``lh0*lw0, lh0*lw, lh*lw0, lh*lw`` 展开；``i1`` 已截断到
    ``in-1``，落点越界时对应权重为 0，不会读出界。
    """
    if scale:
        axis_h = _bilinear_index_scale("hi", "oh", "H", "SH")
        axis_w = _bilinear_index_scale("wi", "ow", "W", "SW")
    else:
        axis_h = _bilinear_index(
            "hi", "oh", "H", "OH", align_corners=align_corners
        )
        axis_w = _bilinear_index(
            "wi", "ow", "W", "OW", align_corners=align_corners
        )
    acc = Bin(
        "+",
        Bin(
            "+",
            Bin(
                "*",
                Var("wa"),
                Load("base", _tap_at(Var("hi0"), Var("wi0")).index),
            ),
            Bin(
                "*",
                Var("wb"),
                Load("base", _tap_at(Var("hi0"), Var("wi1")).index),
            ),
        ),
        Bin(
            "+",
            Bin(
                "*",
                Var("wc"),
                Load("base", _tap_at(Var("hi1"), Var("wi0")).index),
            ),
            Bin(
                "*",
                Var("wd"),
                Load("base", _tap_at(Var("hi1"), Var("wi1")).index),
            ),
        ),
    )
    return Kernel(
        name="interpolate_bilinear",
        params=_params(scale),
        body=_flat_loop(
            _split_output_index("ow", "oh", "OW", "OH")
            + (_image_slice("x"),)
            + axis_h
            + axis_w
            + (
                Let(
                    "float",
                    "lh0",
                    Bin("-", Num("1.f"), Var("hilam")),
                ),
                Let(
                    "float",
                    "lw0",
                    Bin("-", Num("1.f"), Var("wilam")),
                ),
                Let("float", "wa", Bin("*", Var("lh0"), Var("lw0"))),
                Let("float", "wb", Bin("*", Var("lh0"), Var("wilam"))),
                Let("float", "wc", Bin("*", Var("hilam"), Var("lw0"))),
                Let("float", "wd", Bin("*", Var("hilam"), Var("wilam"))),
                Store("out", Var("idx"), acc),
            )
        ),
    )


def interpolate_bicubic(
    *, align_corners: bool, scale: bool = False
) -> Kernel:
    """一个线程一个输出格，4x4 支撑加权。

    四个 tap 已夹在 ``[0, in-1]``，边界格会重复取同一个像素；权重仍按
    原始（可能为负的）源坐标计算，Keys 核权重和为 1，常量图保持不变。
    """
    sh = "SH" if scale else None
    sw = "SW" if scale else None
    axis_h = _cubic_axis(
        "hi", "oh", "H", "OH", align_corners=align_corners, scale=sh
    )
    axis_w = _cubic_axis(
        "wi", "ow", "W", "OW", align_corners=align_corners, scale=sw
    )
    rows = []
    for k in range(4):
        term = None
        for l in range(4):
            item = Bin(
                "*",
                Bin("*", Var(f"hiw{k}"), Var(f"wiw{l}")),
                Load("base", _tap_at(Var(f"hit{k}"), Var(f"wit{l}")).index),
            )
            term = item if term is None else Bin("+", term, item)
        rows.append(Let("float", f"row{k}", term))
    acc = Bin(
        "+",
        Bin("+", Bin("+", Var("row0"), Var("row1")), Var("row2")),
        Var("row3"),
    )
    return Kernel(
        name="interpolate_bicubic",
        params=_params(scale),
        body=_flat_loop(
            _split_output_index("ow", "oh", "OW", "OH")
            + (_image_slice("x"),)
            + axis_h
            + axis_w
            + tuple(rows)
            + (Store("out", Var("idx"), acc),)
        ),
    )


def interpolate_nearest_backward(*, scale: bool = False) -> Kernel:
    """把每个 dy 原子加回它的源点。"""
    ih = (
        _nearest_index_scale("ih", "oh", "H", "SH")
        if scale
        else (_nearest_index("ih", "oh", "H", "OH"),)
    )
    iw = (
        _nearest_index_scale("iw", "ow", "W", "SW")
        if scale
        else (_nearest_index("iw", "ow", "W", "OW"),)
    )
    return Kernel(
        name="interpolate_nearest_backward",
        params=_backward_params(scale),
        body=_flat_loop(
            _split_output_index("ow", "oh", "OW", "OH")
            + (_image_slice("dx", const=False),)
            + ih
            + iw
            + (
                AtomicAdd(
                    "base",
                    _index_expr(Var("ih"), Var("iw")),
                    Load("dy", Var("idx")),
                ),
            )
        ),
    )


def interpolate_bilinear_backward(
    *, align_corners: bool, scale: bool = False
) -> Kernel:
    """把 dy 按四角权重原子加回源点。"""
    if scale:
        axis_h = _bilinear_index_scale("hi", "oh", "H", "SH")
        axis_w = _bilinear_index_scale("wi", "ow", "W", "SW")
    else:
        axis_h = _bilinear_index(
            "hi", "oh", "H", "OH", align_corners=align_corners
        )
        axis_w = _bilinear_index(
            "wi", "ow", "W", "OW", align_corners=align_corners
        )
    return Kernel(
        name="interpolate_bilinear_backward",
        params=_backward_params(scale),
        body=_flat_loop(
            _split_output_index("ow", "oh", "OW", "OH")
            + (_image_slice("dx", const=False),)
            + axis_h
            + axis_w
            + (
                Let(
                    "float",
                    "lh0",
                    Bin("-", Num("1.f"), Var("hilam")),
                ),
                Let(
                    "float",
                    "lw0",
                    Bin("-", Num("1.f"), Var("wilam")),
                ),
                Let("float", "g", Load("dy", Var("idx"))),
                Let("float", "ga", Bin("*", Var("g"), Bin("*", Var("lh0"), Var("lw0")))),
                Let("float", "gb", Bin("*", Var("g"), Bin("*", Var("lh0"), Var("wilam")))),
                Let("float", "gc", Bin("*", Var("g"), Bin("*", Var("hilam"), Var("lw0")))),
                Let("float", "gd", Bin("*", Var("g"), Bin("*", Var("hilam"), Var("wilam")))),
                AtomicAdd("base", _index_expr(Var("hi0"), Var("wi0")), Var("ga")),
                AtomicAdd("base", _index_expr(Var("hi0"), Var("wi1")), Var("gb")),
                AtomicAdd("base", _index_expr(Var("hi1"), Var("wi0")), Var("gc")),
                AtomicAdd("base", _index_expr(Var("hi1"), Var("wi1")), Var("gd")),
            )
        ),
    )


def interpolate_bicubic_backward(
    *, align_corners: bool, scale: bool = False
) -> Kernel:
    """把 dy 按 4x4 权重原子加回源点。

    边界处多个 tap 会夹到同一个输入格，16 条原子加必须都在：合并成一条
    会丢掉重复命中项的累加。
    """
    sh = "SH" if scale else None
    sw = "SW" if scale else None
    axis_h = _cubic_axis(
        "hi", "oh", "H", "OH", align_corners=align_corners, scale=sh
    )
    axis_w = _cubic_axis(
        "wi", "ow", "W", "OW", align_corners=align_corners, scale=sw
    )
    adds = []
    for k in range(4):
        for l in range(4):
            adds.append(
                AtomicAdd(
                    "base",
                    _index_expr(Var(f"hit{k}"), Var(f"wit{l}")),
                    Bin(
                        "*",
                        Bin("*", Var("g"), Var(f"hiw{k}")),
                        Var(f"wiw{l}"),
                    ),
                )
            )
    return Kernel(
        name="interpolate_bicubic_backward",
        params=_backward_params(scale),
        body=_flat_loop(
            _split_output_index("ow", "oh", "OW", "OH")
            + (_image_slice("dx", const=False),)
            + axis_h
            + axis_w
            + (Let("float", "g", Load("dy", Var("idx"))),)
            + tuple(adds)
        ),
    )


def _trilinear_axes(
    *, align_corners: bool, scale: bool
) -> tuple:
    """三轴的 ``i0 / i1 / lam`` 语句序列，口径与 4D 双线性逐字一致。"""
    if scale:
        return (
            _bilinear_index_scale("di", "od", "D", "SD")
            + _bilinear_index_scale("hi", "oh", "H", "SH")
            + _bilinear_index_scale("wi", "ow", "W", "SW")
        )
    return (
        _bilinear_index("di", "od", "D", "OD", align_corners=align_corners)
        + _bilinear_index("hi", "oh", "H", "OH", align_corners=align_corners)
        + _bilinear_index("wi", "ow", "W", "OW", align_corners=align_corners)
    )


def _trilinear_weights() -> tuple:
    """三轴各两个权重 ``w?0 = 1-lam`` / ``w?1 = lam``。"""
    out = []
    for axis, lam in (("wd", "dilam"), ("wh", "hilam"), ("ww", "wilam")):
        out.append(Let("float", axis + "0", Bin("-", Num("1.f"), Var(lam))))
        out.append(Let("float", axis + "1", Var(lam)))
    return tuple(out)


def _trilinear_terms() -> list:
    """8 个角的下标与权重之积，按 (d, h, w) 的二进制顺序展开。"""
    terms = []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                terms.append(
                    (
                        Bin(
                            "*",
                            Bin(
                                "*",
                                Var(f"wd{a}"),
                                Var(f"wh{b}"),
                            ),
                            Var(f"ww{c}"),
                        ),
                        Var(f"di{a}"),
                        Var(f"hi{b}"),
                        Var(f"wi{c}"),
                    )
                )
    return terms


def interpolate_nearest3d(*, scale: bool = False) -> Kernel:
    """5D 最近邻：一个线程一个输出体素，三轴各自取源下标。

    与 4D 不同，5D nearest **没有** "out==in 原样拷贝" 特例（PyTorch 实测），
    所以 scale 口径下即使某轴 ``floor(in*scale) == in`` 也仍按 ``1/scale``
    取坐标；宿主侧 ``_interp_geometry3d`` 不把该轴的 ``R`` 改成 1。
    """
    axis_d = (
        _nearest_index_scale("id", "od", "D", "SD")
        if scale
        else (_nearest_index("id", "od", "D", "OD"),)
    )
    axis_h = (
        _nearest_index_scale("ih", "oh", "H", "SH")
        if scale
        else (_nearest_index("ih", "oh", "H", "OH"),)
    )
    axis_w = (
        _nearest_index_scale("iw", "ow", "W", "SW")
        if scale
        else (_nearest_index("iw", "ow", "W", "OW"),)
    )
    return Kernel(
        name="interpolate_nearest3d",
        params=_params_5d(scale),
        body=_flat_loop(
            _split_output_index_5d()
            + (_image_slice_5d("x"),)
            + axis_d
            + axis_h
            + axis_w
            + (
                Store(
                    "out",
                    Var("idx"),
                    Load("base", _flat_5d(Var("id"), Var("ih"), Var("iw"))),
                ),
            )
        ),
    )


def interpolate_trilinear(*, align_corners: bool, scale: bool = False) -> Kernel:
    """5D 三线性：三轴权重之积展开成 8 个角。"""
    acc = None
    for weight, id_, ih, iw in _trilinear_terms():
        term = Bin(
            "*",
            weight,
            Load("base", _flat_5d(id_, ih, iw)),
        )
        acc = term if acc is None else Bin("+", acc, term)
    return Kernel(
        name="interpolate_trilinear",
        params=_params_5d(scale),
        body=_flat_loop(
            _split_output_index_5d()
            + (_image_slice_5d("x"),)
            + _trilinear_axes(align_corners=align_corners, scale=scale)
            + _trilinear_weights()
            + (
                Let("float", "acc", acc),
                Store("out", Var("idx"), Var("acc")),
            )
        ),
    )


def interpolate_nearest3d_backward(*, scale: bool = False) -> Kernel:
    """5D 最近邻反向：dy 原子加回三轴定位的源体素。"""
    axis_d = (
        _nearest_index_scale("id", "od", "D", "SD")
        if scale
        else (_nearest_index("id", "od", "D", "OD"),)
    )
    axis_h = (
        _nearest_index_scale("ih", "oh", "H", "SH")
        if scale
        else (_nearest_index("ih", "oh", "H", "OH"),)
    )
    axis_w = (
        _nearest_index_scale("iw", "ow", "W", "SW")
        if scale
        else (_nearest_index("iw", "ow", "W", "OW"),)
    )
    return Kernel(
        name="interpolate_nearest3d_backward",
        params=_backward_params_5d(scale),
        body=_flat_loop(
            _split_output_index_5d()
            + (_image_slice_5d("dx", const=False),)
            + axis_d
            + axis_h
            + axis_w
            + (
                AtomicAdd(
                    "base",
                    _flat_5d(Var("id"), Var("ih"), Var("iw")),
                    Load("dy", Var("idx")),
                ),
            )
        ),
    )


def interpolate_trilinear_backward(
    *, align_corners: bool, scale: bool = False
) -> Kernel:
    """5D 三线性反向：8 个角各自原子加回 ``dy*wd*wh*ww``。"""
    adds = []
    for weight, id_, ih, iw in _trilinear_terms():
        adds.append(
            AtomicAdd(
                "base",
                _flat_5d(id_, ih, iw),
                Bin("*", Var("g"), weight),
            )
        )
    return Kernel(
        name="interpolate_trilinear_backward",
        params=_backward_params_5d(scale),
        body=_flat_loop(
            _split_output_index_5d()
            + (_image_slice_5d("dx", const=False),)
            + _trilinear_axes(align_corners=align_corners, scale=scale)
            + _trilinear_weights()
            + (Let("float", "g", Load("dy", Var("idx"))),)
            + tuple(adds)
        ),
    )
