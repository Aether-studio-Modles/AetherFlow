"""池化：最大 / 平均 / 自适应平均，含反向与取值位置。"""

from __future__ import annotations

import math

from .base import BackendCapabilityError
import numpy as np
from .device_shared import _pair, _pool_flags, _pool_out_dim


def _interp_scale(attrs, where: str):
    """``scale_factor`` -> ``(SH, SW)``；未给出返回 None。

    与 ``ir/ops.py`` 的解析逐字一致：正有限标量或长度 1/2 的序列。
    """
    if "scale_factor" not in attrs:
        return None
    raw = attrs["scale_factor"]
    if isinstance(raw, bool):
        raise BackendCapabilityError(
            f"{where} 的 scale_factor 必须是正数，收到 {raw!r}"
        )
    if isinstance(raw, (int, float)):
        sh = sw = float(raw)
    elif isinstance(raw, (tuple, list)) and len(raw) in (1, 2):
        sh = float(raw[0])
        sw = float(raw[-1])
    else:
        raise BackendCapabilityError(
            f"{where} 的 scale_factor 必须是数值或长度 1/2 的序列，收到 {raw!r}"
        )
    for s in (sh, sw):
        if not math.isfinite(s) or s <= 0.0:
            raise BackendCapabilityError(
                f"{where} 的 scale_factor 必须是正有限数，收到 {(sh, sw)}"
            )
    return sh, sw


def _interp_recompute(attrs, where: str) -> bool:
    """``recompute_scale_factor``：None/False 默认口径，True 换算成 size 口径。"""
    raw = attrs.get("recompute_scale_factor")
    if raw is None:
        return False
    if not isinstance(raw, bool):
        raise BackendCapabilityError(
            f"{where} 的 recompute_scale_factor 必须是 bool 或 None，收到 {raw!r}"
        )
    return raw


def _interp_antialias(attrs, mode: str, align: bool, where: str) -> bool:
    """``antialias``：只允许 bilinear / bicubic，且不支持角对齐。

    与 ``ir/ops.py`` 的 ``_interp_antialias`` 同口径：nearest 没有可展宽的
    滤波核；``align_corners=True`` 的语义 PyTorch 未定义，直接拒绝。
    """
    raw = attrs.get("antialias", False)
    if not isinstance(raw, bool):
        raise BackendCapabilityError(
            f"{where} 的 antialias 必须是 bool，收到 {raw!r}"
        )
    if not raw:
        return False
    if mode == "nearest":
        raise BackendCapabilityError(
            f"{where} 的 nearest 模式不接受 antialias=True"
        )
    if align:
        raise BackendCapabilityError(
            f"{where} 的 antialias=True 只支持 align_corners=False"
        )
    return True


def _interp_aa_taps(mode: str, s: float) -> int:
    """抗锯齿的定长 tap 数，与 ``ir/ops.py`` 的 ``_aa_tap_count`` 同公式。"""
    radius = (2.0 if mode == "bicubic" else 1.0) * max(s, 1.0)
    return int(math.ceil(2.0 * radius)) + 2


def _interp_geometry(attrs, where: str, in_h: int, in_w: int) -> tuple:
    """``(mode, align_corners, OH, OW, RH, RW, antialias)``；与 ``ir/ops.py`` 一致。

    ``size`` 与 ``scale_factor`` 互斥（PyTorch 同样拒绝同时给出）。只有
    ``scale_factor`` 时按 ``floor(in * scale)`` 定输出尺寸，``RH/RW = 1/scale``
    供设备内核直接算坐标（PyTorch 默认口径，不是先换算成 size 再用 in/out）。
    ``recompute_scale_factor=True`` 或 ``align_corners=True`` 时 PyTorch 改回
    size 口径，此时 ``RH/RW`` 返回 None，内核走 size 的整数坐标路径。

    scale 口径下若某轴 ``floor(in*scale) == in``，4D nearest / bilinear 与
    全部抗锯齿模式返回 ``RH=1``（原样拷贝），非抗锯齿 bicubic 仍为 ``1/scale``
    ——这是 PyTorch 实测口径，与参考层 5.51 的 ``same_size_identity`` 对齐。

    ``antialias=True`` 时坐标一律走浮点 ``s`` 口径（核宽随 ``s`` 展宽），
    所以 ``RH/RW`` 始终给出：size 口径下是 ``in/out``，scale 口径下是
    ``1/scale``。``recompute_scale_factor=True`` 时输出按 scale 定、坐标按
    ``in/out``，与参考层一致。
    """
    mode = attrs.get("mode", "nearest")
    if mode not in ("nearest", "bilinear", "bicubic"):
        raise BackendCapabilityError(
            f"{where} 只支持 mode='nearest' / 'bilinear' / 'bicubic'，收到 {mode!r}"
        )
    align = attrs.get("align_corners", False)
    if not isinstance(align, bool):
        raise BackendCapabilityError(
            f"{where} 的 align_corners 必须是 bool，收到 {align!r}"
        )
    if mode == "nearest" and align:
        raise BackendCapabilityError(
            f"{where} 的 nearest 模式不接受 align_corners=True"
        )
    antialias = _interp_antialias(attrs, mode, align, where)
    scale = _interp_scale(attrs, where)
    raw = attrs.get("size")
    if raw is not None:
        if scale is not None:
            raise BackendCapabilityError(
                f"{where} 的 size 与 scale_factor 只能给一个"
                f"（PyTorch 同样拒绝同时给出）"
            )
        if isinstance(raw, int) and not isinstance(raw, bool):
            oh = ow = int(raw)
        elif isinstance(raw, (tuple, list)) and len(raw) in (1, 2):
            oh = int(raw[0])
            ow = int(raw[-1])
        else:
            raise BackendCapabilityError(
                f"{where} 的 size 必须是 int 或长度 1/2 的序列，收到 {raw!r}"
            )
        if oh < 1 or ow < 1:
            raise BackendCapabilityError(f"{where} 的 size 必须 >= 1，收到 {(oh, ow)}")
        if antialias:
            return mode, align, oh, ow, in_h / oh, in_w / ow, True
        return mode, align, oh, ow, None, None, False
    if scale is None:
        raise BackendCapabilityError(
            f"{where} 需要 size 或 scale_factor，二者至少要给一个"
        )
    oh = int(math.floor(in_h * scale[0]))
    ow = int(math.floor(in_w * scale[1]))
    if oh < 1 or ow < 1:
        raise BackendCapabilityError(
            f"{where} 的 scale_factor 使输出尺寸为 {(oh, ow)}；"
            f"输入 {(in_h, in_w)} 与该 scale 会得到空输出，请改用 size"
        )
    if align or _interp_recompute(attrs, where):
        if antialias:
            return mode, align, oh, ow, in_h / oh, in_w / ow, True
        return mode, align, oh, ow, None, None, False
    rh = 1.0 / scale[0]
    rw = 1.0 / scale[1]
    # 实测 PyTorch：scale 口径下 ``floor(in*s) == in`` 的轴，4D nearest /
    # bilinear 与全部抗锯齿模式走原样拷贝（坐标即原位，等价 ``RH=1``）；
    # 只有非抗锯齿的 bicubic 仍按 ``1/scale`` 取坐标。参考层在 5.51 已按同一
    # 口径处理，设备端必须跟上，否则同一条图在两端语义分叉。
    if oh == in_h and (antialias or mode != "bicubic"):
        rh = 1.0
    if ow == in_w and (antialias or mode != "bicubic"):
        rw = 1.0
    return mode, align, oh, ow, rh, rw, antialias


def _interp_scale3(attrs, where: str):
    """5D 的 ``scale_factor`` -> ``(SD, SH, SW)``；未给出返回 None。

    与 ``ir/ops.py`` 的 ``_interp_scale`` 同口径：标量或长度 1/3 的序列，
    长度 1 表示三轴同值。长度 2 会被拒绝——5D 需要三个空间维。
    """
    if "scale_factor" not in attrs:
        return None
    raw = attrs["scale_factor"]
    if isinstance(raw, bool):
        raise BackendCapabilityError(
            f"{where} 的 scale_factor 必须是正数，收到 {raw!r}"
        )
    if isinstance(raw, (int, float)):
        vals = (float(raw),) * 3
    elif isinstance(raw, (tuple, list)) and len(raw) in (1, 3):
        vals = tuple(float(v) for v in raw)
        if len(vals) == 1:
            vals = vals * 3
    else:
        raise BackendCapabilityError(
            f"{where} 的 5D scale_factor 必须是数值或长度 1/3 的序列，收到 {raw!r}"
        )
    for s in vals:
        if not math.isfinite(s) or s <= 0.0:
            raise BackendCapabilityError(
                f"{where} 的 scale_factor 必须是正有限数，收到 {vals}"
            )
    return vals


def _interp_geometry3d(attrs, where: str, in_d: int, in_h: int, in_w: int) -> tuple:
    """5D 的 ``(mode, align_corners, OD, OH, OW, RD, RH, RW)``。

    与 ``ir/ops.py`` 的 5D 参考口径一致：只支持 ``nearest`` / ``trilinear``，
    ``bicubic`` 与 ``antialias`` 显式拒绝。``RD/RH/RW`` 为 None 表示坐标走
    size 的整数分子/分母路径；否则走 ``1/scale_factor`` 的浮点路径。

    与 4D 的关键差异：5D nearest **没有** "out==in 原样拷贝" 特例，所以
    scale 口径下即使 ``floor(in*scale) == in`` 也不把该轴的 ``R`` 改成 1；
    只有 trilinear 跟随参考层的 ``same_size_identity``。
    """
    mode = attrs.get("mode", "nearest")
    if mode not in ("nearest", "trilinear"):
        raise BackendCapabilityError(
            f"{where} 的 5D 输入只支持 mode='nearest' / 'trilinear'，收到 {mode!r}"
            "（PyTorch 的 5D 不支持 bicubic）"
        )
    align = attrs.get("align_corners", False)
    if not isinstance(align, bool):
        raise BackendCapabilityError(
            f"{where} 的 align_corners 必须是 bool，收到 {align!r}"
        )
    if mode == "nearest" and align:
        raise BackendCapabilityError(
            f"{where} 的 nearest 模式不接受 align_corners=True"
        )
    if attrs.get("antialias", False):
        raise BackendCapabilityError(
            f"{where} 的 antialias=True 只支持 4D 输入：PyTorch 的 5D "
            "trilinear 没有抗锯齿语义"
        )
    scale = _interp_scale3(attrs, where)
    raw = attrs.get("size")
    if raw is not None:
        if scale is not None:
            raise BackendCapabilityError(
                f"{where} 的 size 与 scale_factor 只能给一个"
                f"（PyTorch 同样拒绝同时给出）"
            )
        if isinstance(raw, int) and not isinstance(raw, bool):
            od = oh = ow = int(raw)
        elif isinstance(raw, (tuple, list)) and len(raw) in (1, 3):
            vals = [int(v) for v in raw]
            if len(vals) == 1:
                vals = vals * 3
            od, oh, ow = vals
        else:
            raise BackendCapabilityError(
                f"{where} 的 5D size 必须是 int 或长度 1/3 的序列，收到 {raw!r}"
            )
        if od < 1 or oh < 1 or ow < 1:
            raise BackendCapabilityError(
                f"{where} 的 size 必须 >= 1，收到 {(od, oh, ow)}"
            )
        return mode, align, od, oh, ow, None, None, None
    if scale is None:
        raise BackendCapabilityError(
            f"{where} 需要 size 或 scale_factor，二者至少要给一个"
        )
    od = int(math.floor(in_d * scale[0]))
    oh = int(math.floor(in_h * scale[1]))
    ow = int(math.floor(in_w * scale[2]))
    if od < 1 or oh < 1 or ow < 1:
        raise BackendCapabilityError(
            f"{where} 的 scale_factor 使输出尺寸为 {(od, oh, ow)}；"
            f"输入 {(in_d, in_h, in_w)} 与该 scale 会得到空输出，请改用 size"
        )
    if align or _interp_recompute(attrs, where):
        return mode, align, od, oh, ow, None, None, None
    rd = 1.0 / scale[0]
    rh = 1.0 / scale[1]
    rw = 1.0 / scale[2]
    # 5D nearest 没有原样拷贝早退（5.51 的参考层结论）；trilinear 有，
    # out==in 的轴取 R=1 即原位坐标。
    if mode != "nearest":
        if od == in_d:
            rd = 1.0
        if oh == in_h:
            rh = 1.0
        if ow == in_w:
            rw = 1.0
    return mode, align, od, oh, ow, rd, rh, rw


class _PoolMixin:
    """池化：最大 / 平均 / 自适应平均，含反向与取值位置。"""

    def _op_maxpool2d(self, node, args, attrs):
        """最大池化：一个输出元素一个线程，纯索引运算。

        与参考语义一致，padding 区域不参与取 max。空窗口填 ``-INFINITY``，
        而不是 0——否则负值输入会在边界处被"抬"到 0。

        ``layout="nhwc"``（5.334）只换下标公式：输入 ``(N,H,W,C)``、
        输出 ``(N,HO,WO,C)``，窗口语义与 NCHW 完全一致。
        """
        cp = self.cp
        layout = attrs.get("layout", "nchw")
        if layout not in ("nchw", "nhwc"):
            raise BackendCapabilityError(
                f"maxpool2d 的 layout 只能是 'nchw' 或 'nhwc'，收到 {layout!r}"
            )
        x = self._contig(args[0])
        if x.ndim != 4:
            raise BackendCapabilityError(
                f"{self._LABEL}的 maxpool2d 要求 NCHW/NHWC 秩 4，收到 {x.shape}"
            )
        if "kernel" not in attrs:
            raise BackendCapabilityError(f"{self._LABEL}的 maxpool2d 缺少 kernel 属性")

        kh, kw = _pair(attrs["kernel"])
        raw_stride = attrs.get("stride")
        sh, sw = _pair(attrs["kernel"] if raw_stride is None else raw_stride)
        ph, pw = _pair(attrs.get("padding", (0, 0)))
        if kh < 1 or kw < 1 or sh < 1 or sw < 1:
            raise BackendCapabilityError(
                f"maxpool2d 的 kernel/stride 必须 >= 1，得到 {(kh, kw)} 与 {(sh, sw)}"
            )
        if ph < 0 or pw < 0:
            raise BackendCapabilityError(f"maxpool2d 的 padding 必须 >= 0，得到 {(ph, pw)}")

        if layout == "nhwc":
            n, h, w, c = (int(v) for v in x.shape)
        else:
            n, c, h, w = (int(v) for v in x.shape)
        ceil_mode, _ = _pool_flags(attrs, "maxpool2d")
        ho = _pool_out_dim(h, kh, sh, ph, ceil_mode)
        wo = _pool_out_dim(w, kw, sw, pw, ceil_mode)
        if ho <= 0 or wo <= 0:
            raise BackendCapabilityError(
                f"maxpool2d 输出尺寸非法：输入 {h}x{w}、核 {kh}x{kw}、"
                f"padding {(ph, pw)}、stride {(sh, sw)}、ceil_mode={ceil_mode}"
            )

        suffix = "_nhwc" if layout == "nhwc" else ""
        out = cp.empty(
            (n, ho, wo, c) if layout == "nhwc" else (n, c, ho, wo), dtype=x.dtype
        )
        total = int(out.size)
        if total == 0:
            return out

        dtype_key = self._kind(x)
        kernel = self._kernel(
            ("maxpool2d" + suffix, dtype_key),
            lambda: self.codegen.render(self.codegen.maxpool2d_source(layout), x.dtype),
            "maxpool2d" + suffix,
        )
        block, grid = self._grid("maxpool2d", total)
        kernel(
            (grid,),
            (block,),
            (
                x,
                out,
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(kh),
                np.int32(kw),
                np.int32(ho),
                np.int32(wo),
                np.int32(sh),
                np.int32(sw),
                np.int32(ph),
                np.int32(pw),
                np.int64(total),
            ),
        )
        return out

    def _op_maxpool2d_indices(self, node, args, attrs):
        """最大池化的取值位置：i32，平面内展平下标 ``ih * W + iw``。

        与 ``maxpool2d`` 共用窗口几何、与 ``maxpool2d_backward`` 共用定位规则
        （行优先、严格大于才更新，所以并列最大值选中同一个元素）。输出固定
        int32——索引不是激活值，f16 输入也不改变这一点。
        """
        cp = self.cp
        x = self._contig(args[0])
        if x.ndim != 4:
            raise BackendCapabilityError(
                f"{self._LABEL}的 maxpool2d_indices 要求 NCHW 秩 4，收到 {x.shape}"
            )
        (kh, kw), (sh, sw), (ph, pw) = self._pool_geometry(attrs, "maxpool2d_indices")
        ceil_mode, _ = _pool_flags(attrs, "maxpool2d_indices")
        n, c, h, w = (int(v) for v in x.shape)
        ho = _pool_out_dim(h, kh, sh, ph, ceil_mode)
        wo = _pool_out_dim(w, kw, sw, pw, ceil_mode)
        if ho <= 0 or wo <= 0:
            raise BackendCapabilityError(
                f"maxpool2d_indices 输出尺寸非法：输入 {h}x{w}、核 {kh}x{kw}、"
                f"padding {(ph, pw)}、stride {(sh, sw)}、ceil_mode={ceil_mode}"
            )

        out = cp.empty((n, c, ho, wo), dtype=cp.int32)
        total = int(out.size)
        if total == 0:
            return out

        dtype_key = self._kind(x)
        kernel = self._kernel(
            ("maxpool2d_indices", dtype_key),
            lambda: self.codegen.render(self.codegen.maxpool2d_indices_source(), x.dtype),
            "maxpool2d_indices",
        )
        block, grid = self._grid("maxpool2d_indices", total)
        kernel(
            (grid,),
            (block,),
            (
                x,
                out,
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(kh),
                np.int32(kw),
                np.int32(ho),
                np.int32(wo),
                np.int32(sh),
                np.int32(sw),
                np.int32(ph),
                np.int32(pw),
                np.int64(total),
            ),
        )
        return out

    def _op_avgpool2d(self, node, args, attrs):
        """平均池化：与 maxpool2d 同一套索引，差别在"累加并按分母除"。

        分母是窗口落在 padded 输入里的格数，由内核按 ``count_include_pad``
        与 ``ceil_mode`` 现算（见 ``lower/kernels.py::avgpool2d``）——``ceil``
        的最后一格会越过 padded 输入，固定除以 ``kh * kw`` 会让角落偏小。

        ``layout="nhwc"``（5.334）只换下标公式：输入 ``(N,H,W,C)``、
        输出 ``(N,HO,WO,C)``。
        """
        cp = self.cp
        layout = attrs.get("layout", "nchw")
        if layout not in ("nchw", "nhwc"):
            raise BackendCapabilityError(
                f"avgpool2d 的 layout 只能是 'nchw' 或 'nhwc'，收到 {layout!r}"
            )
        x = self._contig(args[0])
        if x.ndim != 4:
            raise BackendCapabilityError(
                f"{self._LABEL}的 avgpool2d 要求 NCHW/NHWC 秩 4，收到 {x.shape}"
            )
        (kh, kw), (sh, sw), (ph, pw) = self._pool_geometry(attrs, "avgpool2d")
        ceil_mode, count_include_pad = _pool_flags(attrs, "avgpool2d")

        if layout == "nhwc":
            n, h, w, c = (int(v) for v in x.shape)
        else:
            n, c, h, w = (int(v) for v in x.shape)
        ho = _pool_out_dim(h, kh, sh, ph, ceil_mode)
        wo = _pool_out_dim(w, kw, sw, pw, ceil_mode)
        if ho <= 0 or wo <= 0:
            raise BackendCapabilityError(
                f"avgpool2d 输出尺寸非法：输入 {h}x{w}、核 {kh}x{kw}、"
                f"padding {(ph, pw)}、stride {(sh, sw)}、ceil_mode={ceil_mode}"
            )

        suffix = "_nhwc" if layout == "nhwc" else ""
        out = cp.empty(
            (n, ho, wo, c) if layout == "nhwc" else (n, c, ho, wo), dtype=x.dtype
        )
        total = int(out.size)
        if total == 0:
            return out

        dtype_key = self._kind(x)
        kernel = self._kernel(
            ("avgpool2d" + suffix, dtype_key),
            lambda: self.codegen.render(self.codegen.avgpool2d_source(layout), x.dtype),
            "avgpool2d" + suffix,
        )
        block, grid = self._grid("avgpool2d", total)
        kernel(
            (grid,),
            (block,),
            (
                x,
                out,
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(kh),
                np.int32(kw),
                np.int32(ho),
                np.int32(wo),
                np.int32(sh),
                np.int32(sw),
                np.int32(ph),
                np.int32(pw),
                np.int64(total),
                np.int32(1 if count_include_pad else 0),
            ),
        )
        return out

    def _op_avgpool2d_backward(self, node, args, attrs):
        """平均池化反向：``dy/分母`` 散射回真实输入。

        窗口重叠时同一个输入格会被多个输出格写，因此必须 atomicAdd；
        输出先清零，且**不能用空内核**——atomicAdd 的初值就是 0。分母与前向
        逐格一致（内含 ``ceil_mode`` 越界与 ``count_include_pad``），padding
        那一侧只参与分母，不接收梯度。

        ``layout="nhwc"``（REMIND 5.29）只换下标公式：``input_shape`` 是
        ``(N,H,W,C)``、``dy`` 是 ``(N,HO,WO,C)``。
        """
        cp = self.cp
        layout = attrs.get("layout", "nchw")
        if layout not in ("nchw", "nhwc"):
            raise BackendCapabilityError(
                f"avgpool2d_backward 的 layout 只能是 'nchw' 或 'nhwc'，收到 {layout!r}"
            )
        dy = self._contig(args[0])
        shape = tuple(int(d) for d in attrs["input_shape"])
        if len(shape) != 4:
            raise BackendCapabilityError(
                f"{self._LABEL}的 avgpool2d_backward 的 input_shape 必须是 "
                f"NCHW/NHWC 四元组，收到 {shape}"
            )
        (kh, kw), (sh, sw), (ph, pw) = self._pool_geometry(attrs, "avgpool2d_backward")
        ceil_mode, count_include_pad = _pool_flags(attrs, "avgpool2d_backward")
        if layout == "nhwc":
            n, h, w, c = shape
        else:
            n, c, h, w = shape
        ho = _pool_out_dim(h, kh, sh, ph, ceil_mode)
        wo = _pool_out_dim(w, kw, sw, pw, ceil_mode)
        if ho <= 0 or wo <= 0:
            raise BackendCapabilityError(
                f"avgpool2d_backward 的窗口尺寸非法：输入 {h}x{w}、核 {kh}x{kw}、"
                f"padding {(ph, pw)}、stride {(sh, sw)}、ceil_mode={ceil_mode}"
            )
        want_dy = (n, ho, wo, c) if layout == "nhwc" else (n, c, ho, wo)
        if tuple(dy.shape) != want_dy:
            raise BackendCapabilityError(
                f"avgpool2d_backward 的 dy 形状应为 {want_dy}，收到 {dy.shape}"
            )

        dx = cp.zeros(shape, dtype=dy.dtype)
        total = int(dy.size)
        if total == 0:
            return dx

        suffix = "_nhwc" if layout == "nhwc" else ""
        dtype_key = self._kind(dy)
        kernel = self._kernel(
            ("avgpool2d_backward" + suffix, dtype_key),
            lambda: self.codegen.render(
                self.codegen.avgpool2d_backward_source(layout), dy.dtype
            ),
            "avgpool2d_backward" + suffix,
        )
        block, grid = self._grid("avgpool2d_backward", total)
        kernel(
            (grid,),
            (block,),
            (
                dy,
                dx,
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(kh),
                np.int32(kw),
                np.int32(ho),
                np.int32(wo),
                np.int32(sh),
                np.int32(sw),
                np.int32(ph),
                np.int32(pw),
                np.int64(total),
                np.int32(1 if count_include_pad else 0),
            ),
        )
        return dx

    def _op_adaptive_avg_pool2d(self, node, args, attrs):
        """自适应平均池化：一个输出元素一个线程，窗口端点按整数公式算。

        ``start = i*H//OH``、``end = ceil((i+1)*H/OH)``，与 ``ir/ops.py`` 的
        ``_adaptive_window`` 逐字对齐——窗口端点差一格会直接导致对拍失败。
        ``output_size=(1, 1)`` 就是全局平均池化，不需要单独的算子。
        """
        cp = self.cp
        x = self._contig(args[0])
        if x.ndim != 4:
            raise BackendCapabilityError(
                f"{self._LABEL}的 adaptive_avg_pool2d 要求 NCHW 秩 4，收到 {x.shape}"
            )
        oh, ow = self._adaptive_output_size(attrs, "adaptive_avg_pool2d")
        n, c, h, w = (int(v) for v in x.shape)

        out = cp.empty((n, c, oh, ow), dtype=x.dtype)
        total = int(out.size)
        if total == 0:
            return out

        dtype_key = self._kind(x)
        kernel = self._kernel(
            ("adaptive_avg_pool2d", dtype_key),
            lambda: self.codegen.render(self.codegen.adaptive_avg_pool2d_source(), x.dtype),
            "adaptive_avg_pool2d",
        )
        block, grid = self._grid("adaptive_avg_pool2d", total)
        kernel(
            (grid,),
            (block,),
            (
                x,
                out,
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(oh),
                np.int32(ow),
                np.int64(total),
            ),
        )
        return out

    def _op_adaptive_avg_pool2d_backward(self, node, args, attrs):
        """自适应平均池化反向：``dy/窗口面积`` 散射回窗口内的每个输入格。

        输入尺寸不是输出尺寸的整数倍时窗口会重叠，同一个输入格会被多个
        输出格写，因此必须 atomicAdd；dx 先清零，且不能用空内核。
        """
        cp = self.cp
        dy = self._contig(args[0])
        shape = tuple(int(d) for d in attrs["input_shape"])
        if len(shape) != 4:
            raise BackendCapabilityError(
                f"{self._LABEL}的 adaptive_avg_pool2d_backward 的 input_shape "
                f"必须是 NCHW 四元组，收到 {shape}"
            )
        oh, ow = self._adaptive_output_size(attrs, "adaptive_avg_pool2d_backward")
        n, c, h, w = shape
        if tuple(dy.shape) != (n, c, oh, ow):
            raise BackendCapabilityError(
                f"adaptive_avg_pool2d_backward 的 dy 形状应为 {(n, c, oh, ow)}，收到 {dy.shape}"
            )

        dx = cp.zeros(shape, dtype=dy.dtype)
        total = int(dy.size)
        if total == 0:
            return dx

        dtype_key = self._kind(dy)
        kernel = self._kernel(
            ("adaptive_avg_pool2d_backward", dtype_key),
            lambda: self.codegen.render(
                self.codegen.adaptive_avg_pool2d_backward_source(), dy.dtype
            ),
            "adaptive_avg_pool2d_backward",
        )
        block, grid = self._grid("adaptive_avg_pool2d_backward", total)
        kernel(
            (grid,),
            (block,),
            (
                dy,
                dx,
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(oh),
                np.int32(ow),
                np.int64(total),
            ),
        )
        return dx

    def _op_interpolate(self, node, args, attrs):
        """二维空间插值：一个输出元素一个线程。

        坐标口径与 ``ir/ops.py`` 的参考实现完全相同（整数分子/分母），因此
        ``nearest`` 只是一次取值，``bilinear`` 是四角加权，``bicubic`` 是
        4x4 支撑（边界 tap 夹取）；``align_corners`` 是构图期属性，两套公式
        各编译一份，执行期不分支。
        """
        cp = self.cp
        x = self._contig(args[0])
        if x.ndim == 5:
            return self._interpolate_5d(x, attrs)
        if x.ndim != 4:
            raise BackendCapabilityError(
                f"{self._LABEL}的 interpolate 要求 NCHW 秩 4 或 NCDHW 秩 5，"
                f"收到 {x.shape}"
            )
        n, c, h, w = (int(v) for v in x.shape)
        mode, align, oh, ow, rh, rw, antialias = _interp_geometry(
            attrs, "interpolate", h, w
        )
        use_scale = rh is not None

        out = cp.empty((n, c, oh, ow), dtype=x.dtype)
        total = int(out.size)
        if total == 0:
            return out

        suffix = "_scale" if use_scale else ""
        if antialias:
            # tap 数是构图期常量（由 k=max(s,1) 与核半径决定），必须进缓存键，
            # 否则不同缩放比之间会复用错误的循环次数。
            nh = _interp_aa_taps(mode, rh)
            nw = _interp_aa_taps(mode, rw)
            key = f"interpolate_aa_{mode}_h{nh}w{nw}"
            func = "interpolate_aa"
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_aa_source(mode, nh, nw), x.dtype
            )
        elif mode == "nearest":
            key = func = "interpolate_nearest"
            key += suffix
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_nearest_source(scale=use_scale), x.dtype
            )
        elif mode == "bicubic":
            key = "interpolate_bicubic" + ("_ac" if align else "_half") + suffix
            func = "interpolate_bicubic"
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_bicubic_source(align, scale=use_scale),
                x.dtype,
            )
        else:
            # 两个 align_corners 口径各编译一份：缓存键带后缀，但源码里的
            # extern "C" 符号名是同一个（每个变体独立模块），取函数要用它。
            key = "interpolate_bilinear" + ("_ac" if align else "_half") + suffix
            func = "interpolate_bilinear"
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_bilinear_source(align, scale=use_scale),
                x.dtype,
            )

        dtype_key = self._kind(x)
        kernel = self._kernel((key, dtype_key), render, func)
        block, grid = self._grid(key, total)
        extra = (np.float32(rh), np.float32(rw)) if use_scale else ()
        kernel(
            (grid,),
            (block,),
            (
                x,
                out,
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(oh),
                np.int32(ow),
                np.int64(total),
            )
            + extra,
        )
        return out

    def _interpolate_5d(self, x, attrs):
        """5D（NCDHW）插值：nearest 一个源体素、trilinear 8 个角。

        几何口径见 :func:`_interp_geometry3d`；5D nearest 没有 out==in 的
        原样拷贝特例，trilinear 有（与参考层 5.51 的 ``same_size_identity``
        一致）。
        """
        cp = self.cp
        n, c, d, h, w = (int(v) for v in x.shape)
        mode, align, od, oh, ow, rd, rh, rw = _interp_geometry3d(
            attrs, "interpolate", d, h, w
        )
        use_scale = rd is not None

        out = cp.empty((n, c, od, oh, ow), dtype=x.dtype)
        total = int(out.size)
        if total == 0:
            return out

        suffix = "_scale" if use_scale else ""
        if mode == "nearest":
            key = func = "interpolate_nearest3d"
            key += suffix
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_nearest3d_source(scale=use_scale),
                x.dtype,
            )
        else:
            key = "interpolate_trilinear" + ("_ac" if align else "_half") + suffix
            func = "interpolate_trilinear"
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_trilinear_source(align, scale=use_scale),
                x.dtype,
            )

        dtype_key = self._kind(x)
        kernel = self._kernel((key, dtype_key), render, func)
        block, grid = self._grid(key, total)
        extra = (
            (np.float32(rd), np.float32(rh), np.float32(rw)) if use_scale else ()
        )
        kernel(
            (grid,),
            (block,),
            (
                x,
                out,
                np.int32(c),
                np.int32(d),
                np.int32(h),
                np.int32(w),
                np.int32(od),
                np.int32(oh),
                np.int32(ow),
                np.int64(total),
            )
            + extra,
        )
        return out

    def _op_interpolate_backward(self, node, args, attrs):
        """插值反向：dy 按源位置散射回 dx。

        最近邻一个源点、双线性四个角、双三次四乘四支撑；多个输出格可能命中
        同一输入格，因此 dx 先清零、写回走 atomicAdd（空内核会留下未初始化
        结果，不能省）。
        """
        cp = self.cp
        dy = self._contig(args[0])
        shape = tuple(int(d) for d in attrs["input_shape"])
        if len(shape) == 5:
            return self._interpolate_backward_5d(dy, shape, attrs)
        if len(shape) != 4:
            raise BackendCapabilityError(
                f"{self._LABEL}的 interpolate_backward 的 input_shape "
                f"必须是 NCHW 四元组或 NCDHW 五元组，收到 {shape}"
            )
        n, c, h, w = shape
        mode, align, oh, ow, rh, rw, antialias = _interp_geometry(
            attrs, "interpolate_backward", h, w
        )
        use_scale = rh is not None
        if tuple(dy.shape) != (n, c, oh, ow):
            raise BackendCapabilityError(
                f"interpolate_backward 的 dy 形状应为 {(n, c, oh, ow)}，收到 {dy.shape}"
            )

        dx = cp.zeros(shape, dtype=dy.dtype)
        total = int(dy.size)
        if total == 0:
            return dx

        suffix = "_scale" if use_scale else ""
        if antialias:
            nh = _interp_aa_taps(mode, rh)
            nw = _interp_aa_taps(mode, rw)
            key = f"interpolate_aa_{mode}_h{nh}w{nw}_backward"
            func = "interpolate_aa_backward"
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_aa_backward_source(mode, nh, nw), dy.dtype
            )
        elif mode == "nearest":
            key = func = "interpolate_nearest_backward"
            key += suffix
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_nearest_backward_source(scale=use_scale),
                dy.dtype,
            )
        elif mode == "bicubic":
            key = "interpolate_bicubic_backward" + ("_ac" if align else "_half") + suffix
            func = "interpolate_bicubic_backward"
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_bicubic_backward_source(align, scale=use_scale),
                dy.dtype,
            )
        else:
            key = "interpolate_bilinear_backward" + ("_ac" if align else "_half") + suffix
            func = "interpolate_bilinear_backward"
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_bilinear_backward_source(align, scale=use_scale),
                dy.dtype,
            )

        dtype_key = self._kind(dy)
        kernel = self._kernel((key, dtype_key), render, func)
        block, grid = self._grid(key, total)
        extra = (np.float32(rh), np.float32(rw)) if use_scale else ()
        kernel(
            (grid,),
            (block,),
            (
                dy,
                dx,
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(oh),
                np.int32(ow),
                np.int64(total),
            )
            + extra,
        )
        return dx

    def _interpolate_backward_5d(self, dy, shape, attrs):
        """5D 插值反向：dy 按三轴定位散射回 dx，重复命中走 atomicAdd。"""
        cp = self.cp
        n, c, d, h, w = shape
        mode, align, od, oh, ow, rd, rh, rw = _interp_geometry3d(
            attrs, "interpolate_backward", d, h, w
        )
        use_scale = rd is not None
        if tuple(dy.shape) != (n, c, od, oh, ow):
            raise BackendCapabilityError(
                f"interpolate_backward 的 dy 形状应为 {(n, c, od, oh, ow)}，"
                f"收到 {dy.shape}"
            )

        dx = cp.zeros(shape, dtype=dy.dtype)
        total = int(dy.size)
        if total == 0:
            return dx

        suffix = "_scale" if use_scale else ""
        if mode == "nearest":
            key = func = "interpolate_nearest3d_backward"
            key += suffix
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_nearest3d_backward_source(scale=use_scale),
                dy.dtype,
            )
        else:
            key = (
                "interpolate_trilinear_backward"
                + ("_ac" if align else "_half")
                + suffix
            )
            func = "interpolate_trilinear_backward"
            render = lambda: self.codegen.render(  # noqa: E731
                self.codegen.interpolate_trilinear_backward_source(
                    align, scale=use_scale
                ),
                dy.dtype,
            )

        dtype_key = self._kind(dy)
        kernel = self._kernel((key, dtype_key), render, func)
        block, grid = self._grid(key, total)
        extra = (
            (np.float32(rd), np.float32(rh), np.float32(rw)) if use_scale else ()
        )
        kernel(
            (grid,),
            (block,),
            (
                dy,
                dx,
                np.int32(c),
                np.int32(d),
                np.int32(h),
                np.int32(w),
                np.int32(od),
                np.int32(oh),
                np.int32(ow),
                np.int64(total),
            )
            + extra,
        )
        return dx

    def _op_maxpool2d_backward(self, node, args, attrs):
        """最大池化反向：dy 散射到窗口 argmax 处。

        并列最大值必须取**第一个**（行优先），与参考实现严格一致；
        重叠窗口可能命中同一个输入格，所以累加要走 atomicAdd。

        ``layout="nhwc"``（REMIND 5.29）只换下标公式：输入与 ``dx`` 是
        ``(N,H,W,C)``、``dy`` 是 ``(N,HO,WO,C)``。
        """
        cp = self.cp
        layout = attrs.get("layout", "nchw")
        if layout not in ("nchw", "nhwc"):
            raise BackendCapabilityError(
                f"maxpool2d_backward 的 layout 只能是 'nchw' 或 'nhwc'，收到 {layout!r}"
            )
        x = self._contig(args[0])
        dy = cp.ascontiguousarray(args[1])
        if x.ndim != 4:
            raise BackendCapabilityError(
                f"{self._LABEL}的 maxpool2d_backward 要求 NCHW/NHWC 秩 4，收到 {x.shape}"
            )
        (kh, kw), (sh, sw), (ph, pw) = self._pool_geometry(attrs, "maxpool2d_backward")
        ceil_mode, _ = _pool_flags(attrs, "maxpool2d_backward")
        if layout == "nhwc":
            n, h, w, c = (int(v) for v in x.shape)
        else:
            n, c, h, w = (int(v) for v in x.shape)
        ho = _pool_out_dim(h, kh, sh, ph, ceil_mode)
        wo = _pool_out_dim(w, kw, sw, pw, ceil_mode)
        if ho <= 0 or wo <= 0:
            raise BackendCapabilityError(
                f"maxpool2d_backward 的窗口尺寸非法：输入 {h}x{w}、核 {kh}x{kw}、"
                f"padding {(ph, pw)}、stride {(sh, sw)}、ceil_mode={ceil_mode}"
            )
        want_dy = (n, ho, wo, c) if layout == "nhwc" else (n, c, ho, wo)
        if tuple(dy.shape) != want_dy:
            raise BackendCapabilityError(
                f"maxpool2d_backward 的 dy 形状应为 {want_dy}，收到 {dy.shape}"
            )

        dx = cp.zeros(x.shape, dtype=x.dtype)
        total = int(dy.size)
        if total == 0:
            return dx

        suffix = "_nhwc" if layout == "nhwc" else ""
        dtype_key = self._kind(x)
        kernel = self._kernel(
            ("maxpool2d_backward" + suffix, dtype_key),
            lambda: self.codegen.render(
                self.codegen.maxpool2d_backward_source(layout), x.dtype
            ),
            "maxpool2d_backward" + suffix,
        )
        block, grid = self._grid("maxpool2d_backward", total)
        kernel(
            (grid,),
            (block,),
            (
                x,
                dy,
                dx,
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(kh),
                np.int32(kw),
                np.int32(ho),
                np.int32(wo),
                np.int32(sh),
                np.int32(sw),
                np.int32(ph),
                np.int32(pw),
                np.int64(total),
            ),
        )
        return dx
