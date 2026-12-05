"""5.334 设备端原生 NHWC：内核描述、签名与入口拒绝。

设备上的数值正确性由 ``test_layout.py::TestHipNativeNHWC`` 在真机上比对；
这里覆盖无 GPU 也能验证的三层：

1. 内核描述换的是**寻址**而不是数学——同名内核只把通道偏移从
   ``* H * W`` 换成"相邻"；
2. 签名按布局分开，NCHW 的旧签名不带 ``layout`` 字段，库里既有记录不失效；
3. 不支持实现（隐式 / Winograd）与 f32 分块核之外的 f16 请求在入口显式
   失败；im2col 是 NHWC 的合法回退路径。5.42 起分组卷积有 f32 直算核；
   5.43 起直算核按存储宽度生成，f16 显式 ``grouped`` 也走它，auto 仍
   逐组走 im2col。
"""

import unittest

import numpy as np

from aetherflow.backends.base import BackendCapabilityError
from aetherflow.backends.cuda import codegen
from aetherflow.backends.device_backend import DeviceBackend
from aetherflow.lower.kernels.conv import (
    conv2d_grouped,
    conv2d_implicit,
    conv2d_tiled,
    im2col,
    winograd_fused,
    winograd_input_transform,
    winograd_output_transform,
)
from aetherflow.lower.kernels.pool import avgpool2d, maxpool2d
from aetherflow.tuning.signature import conv2d_signature


def _src(kernel):
    return codegen.render(kernel, np.float32)


def _src16(kernel):
    return codegen.render(kernel, np.float16)


class TestKernelDescriptions(unittest.TestCase):
    """内核名与寻址：NHWC 版不是第二套数学，只换步长。"""

    def test_names_carry_layout_suffix(self):
        self.assertEqual(conv2d_tiled().name, "conv2d_tiled")
        self.assertEqual(conv2d_tiled(layout="nhwc").name, "conv2d_tiled_nhwc")
        self.assertEqual(im2col().name, "im2col")
        self.assertEqual(im2col(layout="nhwc").name, "im2col_nhwc")
        self.assertEqual(conv2d_grouped().name, "conv2d_grouped")
        self.assertEqual(conv2d_grouped(layout="nhwc").name, "conv2d_grouped_nhwc")
        self.assertEqual(maxpool2d().name, "maxpool2d")
        self.assertEqual(maxpool2d(layout="nhwc").name, "maxpool2d_nhwc")
        self.assertEqual(avgpool2d().name, "avgpool2d")
        self.assertEqual(avgpool2d(layout="nhwc").name, "avgpool2d_nhwc")
        self.assertEqual(winograd_input_transform().name, "winograd_input")
        self.assertEqual(
            winograd_input_transform(layout="nhwc").name, "winograd_input_nhwc"
        )
        self.assertEqual(winograd_output_transform().name, "winograd_output")
        self.assertEqual(
            winograd_output_transform(layout="nhwc").name, "winograd_output_nhwc"
        )
        self.assertEqual(winograd_fused().name, "winograd_fused")
        self.assertEqual(winograd_fused(layout="nhwc").name, "winograd_fused_nhwc")

    def test_unknown_layout_is_refused(self):
        for factory in (
            conv2d_tiled,
            im2col,
            conv2d_grouped,
            maxpool2d,
            avgpool2d,
            winograd_input_transform,
            winograd_output_transform,
            winograd_fused,
        ):
            with self.assertRaises(ValueError):
                factory(layout="chw")

    def test_conv_channel_offset_becomes_contiguous(self):
        """通道偏移：NCHW 每步跳 ``H*W``，NHWC 是相邻地址。"""
        nchw = _src(conv2d_tiled())
        nhwc = _src(conv2d_tiled(layout="nhwc"))
        self.assertIn("xn + (long long)(c0 + cc) * H * W", nchw)
        self.assertIn("xn + (long long)(c0 + cc);", nhwc)

    def test_conv_output_writeback_moves_channel_to_last(self):
        nchw = _src(conv2d_tiled())
        nhwc = _src(conv2d_tiled(layout="nhwc"))
        self.assertIn("((long long)n * O + oc) * HO * WO", nchw)
        self.assertIn("((long long)n * HO + ho) * WO * O + wo * O + oc", nhwc)

    def test_grouped_kernel_swaps_layout(self):
        """5.42：分组核的 NHWC 版只换下标分解与输入像素步长。"""
        nchw = _src(conv2d_grouped())
        nhwc = _src(conv2d_grouped(layout="nhwc"))
        self.assertIn(
            "x + ((long long)n * GROUPS * CG + cstart + cg) * (long long)H * W", nchw
        )
        self.assertIn("x + (long long)n * H * W * GROUPS * CG + cstart + cg", nhwc)
        self.assertIn("int o = (int)(t % C);", nchw)
        self.assertIn("int o = (int)(idx % C);", nhwc)
        self.assertIn("int wo = (int)(idx % WO);", nchw)
        self.assertIn("base[((long long)ih * W + iw) * GROUPS * CG]", nhwc)
        # 写回都是 ``out[idx]``：NHWC 的 idx 本身已是通道在末的展平顺序
        self.assertIn("out[idx] = af_st_f(acc);", nchw)
        self.assertIn("out[idx] = af_st_f(acc);", nhwc)

    def test_grouped_kernel_follows_dtype(self):
        """5.43：直算核的指针与存取随 dtype 走，f16 不再固定成 float*。"""
        for layout in ("nchw", "nhwc"):
            f32 = _src(conv2d_grouped(layout=layout))
            f16 = _src16(conv2d_grouped(layout=layout))
            self.assertIn("const float* __restrict__ x", f32)
            self.assertIn("af_ld_f(", f32)
            self.assertIn("af_st_f(acc)", f32)
            self.assertNotIn("af_ld_h", f32)
            self.assertIn("const unsigned short* __restrict__ x", f16)
            self.assertIn("const unsigned short* __restrict__ w", f16)
            self.assertIn("unsigned short* __restrict__ out", f16)
            self.assertIn("af_ld_h(base[", f16)
            self.assertIn("af_st_h(acc)", f16)
            # 除指针与存取函数外，控制流逐字相同
            self.assertIn("int o = (int)(", f16)
            self.assertIn("for (int cg = 0; cg < CG; ++cg)", f16)

    def test_im2col_nhwc_makes_channel_contiguous(self):
        """列矩阵采样：NCHW 通道隔 ``H*W``，NHWC 通道相邻。"""
        nchw = _src(im2col())
        nhwc = _src(im2col(layout="nhwc"))
        self.assertIn(
            "((long long)n * C + c) * H * W + (long long)ih * W + iw", nchw
        )
        self.assertIn("(((long long)n * H + ih) * W + iw) * C + c", nhwc)

    def test_im2col_nhwc_puts_k_inner(self):
        """列矩阵分解：NHWC 的 K（``c*KH*KW+…``）在最内层，供二维 GEMM 直接取行。"""
        nchw = _src(im2col())
        nhwc = _src(im2col(layout="nhwc"))
        self.assertIn("int wo = (int)(idx % WO);", nchw)
        self.assertIn("int k = (int)(idx % per_n);", nhwc)

    def test_pool_base_and_tap_follow_nhwc(self):
        nchw = _src(maxpool2d())
        nhwc = _src(maxpool2d(layout="nhwc"))
        self.assertIn("x + ((long long)n * C + c) * (long long)H * W", nchw)
        self.assertIn("x + ((long long)n) * (long long)H * W * C + c", nhwc)
        self.assertIn("base[(long long)ih * W + iw]", nchw)
        self.assertIn("((long long)ih * W + iw) * (long long)C", nhwc)

    def test_avgpool_nhwc_keeps_window_semantics(self):
        """池化的窗口 / 分母逻辑与布局无关，只换下标。"""
        nhwc = _src(avgpool2d(layout="nhwc"))
        self.assertIn("avgpool2d_nhwc", nhwc)
        self.assertIn("count_include_pad", nhwc)

    def test_implicit_kernel_follows_layout(self):
        """5.44：隐式 GEMM 的输入像素寻址与输出写回按布局切换。"""
        nchw = _src(conv2d_implicit())
        nhwc = _src(conv2d_implicit(layout="nhwc"))
        self.assertIn("conv2d_implicit", nchw)
        self.assertNotIn("conv2d_implicit_nhwc", nchw)
        self.assertIn("conv2d_implicit_nhwc", nhwc)
        # 输入：NCHW 通道在外（* H * W），NHWC 像素在外（* C）
        self.assertIn("(long long)n * C * H * W", nchw)
        self.assertIn("(long long)n * H * W * C", nhwc)
        self.assertIn("(long long)(c0 + cc) * H * W", nchw)
        self.assertIn("(long long)((ih0 + ki * DH) * W + iw_base + j) * C", nhwc)
        # 输出：NCHW 通道在 HO/WO 之外，NHWC 在最后
        self.assertIn("+ oc) * HO * WO", nchw)
        self.assertIn("* O + oc", nhwc)

    def test_winograd_transforms_follow_layout(self):
        """5.45：Winograd 只换输入读与输出写的下标，V/M 仍是内部布局。"""
        nchw_in = _src(winograd_input_transform())
        nhwc_in = _src(winograd_input_transform(layout="nhwc"))
        self.assertIn("winograd_input", nchw_in)
        self.assertNotIn("winograd_input_nhwc", nchw_in)
        self.assertIn("winograd_input_nhwc", nhwc_in)
        self.assertIn("((long long)n * C + c) * (long long)H * W", nchw_in)
        self.assertIn("(long long)n * H * W * C + c", nhwc_in)
        self.assertIn("* W + tw * 2 + jj - PW] : 0.f", nchw_in)
        self.assertIn("* W + tw * 2 + jj - PW) * C] : 0.f", nhwc_in)

        nchw_out = _src(winograd_output_transform())
        nhwc_out = _src(winograd_output_transform(layout="nhwc"))
        self.assertIn("winograd_output", nchw_out)
        self.assertNotIn("winograd_output_nhwc", nchw_out)
        self.assertIn("winograd_output_nhwc", nhwc_out)
        self.assertIn("(long long)n * O + o) * (long long)HO * WO", nchw_out)
        self.assertIn("(long long)n * HO * WO * O + o", nhwc_out)
        self.assertIn("y[obase + (long long)(oh) * WO + ow]", nchw_out)
        self.assertIn("y[obase + ((long long)(oh) * WO + ow) * O]", nhwc_out)

        nchw_f = _src(winograd_fused())
        nhwc_f = _src(winograd_fused(layout="nhwc"))
        self.assertIn("winograd_fused", nchw_f)
        self.assertNotIn("winograd_fused_nhwc", nchw_f)
        self.assertIn("winograd_fused_nhwc", nhwc_f)
        self.assertIn("(long long)(n * C + c) * H * W", nchw_f)
        self.assertIn("(long long)n * H * W * C + c", nhwc_f)
        self.assertIn("out[obase + row1 * WO + col1]", nchw_f)
        self.assertIn("out[obase + (row1 * WO + col1) * O]", nhwc_f)


class TestSignature(unittest.TestCase):
    """布局进签名：同一形状的两种排列不能共用调优结果。"""

    def test_nchw_keeps_legacy_signature(self):
        default = conv2d_signature((1, 3, 8, 8), (4, 3, 3, 3))
        explicit = conv2d_signature((1, 3, 8, 8), (4, 3, 3, 3), layout="nchw")
        self.assertNotIn("layout", default)
        self.assertEqual(default, explicit)

    def test_nhwc_carries_layout(self):
        sig = conv2d_signature((1, 8, 8, 3), (4, 3, 3, 3), layout="nhwc")
        self.assertEqual(sig["layout"], "nhwc")

    def test_unknown_layout_is_refused(self):
        with self.assertRaises(ValueError):
            conv2d_signature((1, 8, 8, 3), (4, 3, 3, 3), layout="chw")


def _bare(**overrides):
    """只要入口检查能跑到的最小后端：不需要设备，也不需要内核缓存。"""
    backend = object.__new__(DeviceBackend)
    backend.cp = np
    backend.conv_impl = "auto"
    # 分块 / 隐式核的 tiling 旋钮：未设置时用 plan 的默认值
    backend._conv_tile = None
    backend._conv_roc = None
    backend._conv_cb = None
    for key, value in overrides.items():
        setattr(backend, key, value)
    return backend


class TestEntryRefusals(unittest.TestCase):
    """覆盖面收窄要显式说明，不能静默换布局或换实现。"""

    def _call(self, backend, x, weight, **attrs):
        return backend._conv2d_nhwc(x, weight, None, attrs)

    def test_unknown_impl_is_refused(self):
        """NHWC 只认这七种实现；cuDNN 没有 NHWC 内核，显式指定时明确失败。"""
        x = np.zeros((1, 8, 8, 3), np.float32)
        weight = np.zeros((4, 3, 3, 3), np.float32)
        with self.assertRaises(BackendCapabilityError) as ctx:
            self._call(_bare(conv_impl="cudnn"), x, weight)
        self.assertIn("NHWC", str(ctx.exception))
        self.assertIn("cudnn", str(ctx.exception))

    def test_indivisible_groups_is_refused(self):
        """5.42：NHWC 分组只要通道能被 groups 整除，不再一律拒绝。"""
        x = np.zeros((1, 8, 8, 3), np.float32)
        weight = np.zeros((4, 3, 3, 3), np.float32)
        with self.assertRaises(BackendCapabilityError) as ctx:
            self._call(_bare(), x, weight, groups=2)
        self.assertIn("不整除", str(ctx.exception))

    def test_grouped_weight_channel_is_per_group(self):
        """权重第 2 维是**组内**输入通道，不是总输入通道。"""
        x = np.zeros((1, 8, 8, 4), np.float32)
        weight = np.zeros((4, 3, 3, 3), np.float32)
        with self.assertRaises(BackendCapabilityError) as ctx:
            self._call(_bare(), x, weight, groups=2, padding=1)
        self.assertIn("组内输入通道", str(ctx.exception))

    def test_float16_with_tiled_is_refused(self):
        """f16 只能走 im2col；显式要分块核时明确失败。"""
        x = np.zeros((1, 8, 8, 3), np.float16)
        weight = np.zeros((4, 3, 3, 3), np.float16)
        with self.assertRaises(BackendCapabilityError) as ctx:
            self._call(_bare(conv_impl="tiled"), x, weight)
        self.assertIn("float32", str(ctx.exception))

    def test_float16_auto_falls_back_to_im2col(self):
        """f16 + auto 不再被拒，而是分派到 im2col。"""
        backend = _bare(conv_impl="auto")
        seen = {}

        def fake_im2col(x, weight, **dims):
            seen["dtype"] = x.dtype
            seen["k"] = dims["k"]
            return np.zeros((dims["n"], dims["ho"], dims["wo"], dims["o"]), np.float16)

        backend._conv2d_im2col_nhwc = fake_im2col
        x = np.zeros((1, 8, 8, 3), np.float16)
        weight = np.zeros((4, 3, 3, 3), np.float16)
        out = backend._conv2d_nhwc(x, weight, None, {})
        self.assertEqual(seen["dtype"], np.float16)
        self.assertEqual(seen["k"], 27)
        self.assertEqual(out.shape, (1, 6, 6, 4))

    def test_float32_grouped_auto_uses_grouped_kernel(self):
        """5.42：f32 分组在 auto 下走一次覆盖全组的直算核。"""
        backend = _bare(conv_impl="auto")
        seen = {}

        def fake_grouped(x, weight, bias, *, groups, layout="nchw", **dims):
            seen.update(dims)
            seen.update(groups=groups, layout=layout)
            return np.zeros(
                (dims["n"], dims["ho"], dims["wo"], dims["o"] * groups), np.float32
            )

        backend._conv2d_grouped = fake_grouped
        x = np.zeros((1, 8, 8, 4), np.float32)
        weight = np.zeros((6, 2, 3, 3), np.float32)
        out = backend._conv2d_nhwc(x, weight, None, {"groups": 2, "padding": 1})
        self.assertEqual(seen["layout"], "nhwc")
        self.assertEqual(seen["groups"], 2)
        self.assertEqual((seen["c"], seen["o"], seen["k"]), (2, 3, 18))
        self.assertEqual(out.shape, (1, 8, 8, 6))

    def test_float32_grouped_im2col_splits_per_group(self):
        """显式 im2col 时逐组切片，组内通道数进 dims。"""
        backend = _bare(conv_impl="im2col")
        calls = []

        def fake_im2col(x, weight, **dims):
            calls.append((x.shape, weight.shape, dims["c"], dims["o"], dims["k"]))
            return np.zeros((dims["n"], dims["ho"], dims["wo"], dims["o"]), np.float32)

        backend._conv2d_im2col_nhwc = fake_im2col
        x = np.zeros((1, 8, 8, 4), np.float32)
        weight = np.zeros((6, 2, 3, 3), np.float32)
        out = backend._conv2d_nhwc(x, weight, None, {"groups": 2, "padding": 1})
        self.assertEqual(out.shape, (1, 8, 8, 6))
        self.assertEqual([c[0] for c in calls], [(1, 8, 8, 2), (1, 8, 8, 2)])
        self.assertEqual([c[1] for c in calls], [(3, 2, 3, 3), (3, 2, 3, 3)])
        self.assertEqual([(c[2], c[3], c[4]) for c in calls], [(2, 3, 18), (2, 3, 18)])

    def test_float16_grouped_auto_splits_per_group(self):
        """f16 的 auto 仍逐组 im2col：直算不是默认（5.43 只放开显式指定）。"""
        backend = _bare(conv_impl="auto")
        calls = []

        def fake_im2col(x, weight, **dims):
            calls.append((x.dtype, x.shape, dims["o"]))
            return np.zeros((dims["n"], dims["ho"], dims["wo"], dims["o"]), np.float16)

        backend._conv2d_im2col_nhwc = fake_im2col
        x = np.zeros((1, 8, 8, 4), np.float16)
        weight = np.zeros((6, 2, 3, 3), np.float16)
        out = backend._conv2d_nhwc(x, weight, None, {"groups": 2, "padding": 1})
        self.assertEqual(out.dtype, np.float16)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(c[0] == np.float16 for c in calls))

    def test_float16_grouped_impl_uses_grouped_kernel(self):
        """5.43：f16 显式 grouped 走一次覆盖全组的直算核，不再被拒。"""
        backend = _bare(conv_impl="grouped")
        seen = {}

        def fake_grouped(x, weight, bias, *, groups, layout="nchw", **dims):
            seen.update(dims)
            seen.update(groups=groups, layout=layout, dtype=x.dtype)
            return np.zeros(
                (dims["n"], dims["ho"], dims["wo"], dims["o"] * groups), np.float16
            )

        backend._conv2d_grouped = fake_grouped
        x = np.zeros((1, 8, 8, 4), np.float16)
        weight = np.zeros((6, 2, 3, 3), np.float16)
        out = backend._conv2d_nhwc(x, weight, None, {"groups": 2, "padding": 1})
        self.assertEqual(seen["layout"], "nhwc")
        self.assertEqual(seen["groups"], 2)
        self.assertEqual(seen["dtype"], np.float16)
        self.assertEqual((seen["c"], seen["o"], seen["k"]), (2, 3, 18))
        self.assertEqual(out.dtype, np.float16)
        self.assertEqual(out.shape, (1, 8, 8, 6))

    def test_implicit_single_group_uses_implicit_kernel(self):
        """5.44：groups=1 时显式 implicit 直接走 NHWC 隐式核，bias 融进写回。"""
        backend = _bare(conv_impl="implicit")
        seen = {}

        def fake_implicit(x, weight, bias, *, layout="nchw", **dims):
            seen.update(dims)
            seen.update(layout=layout, bias=bias is not None)
            return np.zeros((dims["n"], dims["ho"], dims["wo"], dims["o"]), np.float32)

        backend._conv2d_implicit = fake_implicit
        x = np.zeros((1, 8, 8, 3), np.float32)
        weight = np.zeros((4, 3, 3, 3), np.float32)
        bias = np.zeros((4,), np.float32)
        out = backend._conv2d_nhwc(x, weight, bias, {"padding": 1})
        self.assertEqual(seen["layout"], "nhwc")
        self.assertTrue(seen["bias"])
        self.assertEqual((seen["c"], seen["o"], seen["k"]), (3, 4, 27))
        self.assertEqual(out.shape, (1, 8, 8, 4))

    def test_float16_implicit_is_refused(self):
        """隐式核的累加器是 float，f16 在入口明确失败。"""
        x = np.zeros((1, 8, 8, 3), np.float16)
        weight = np.zeros((4, 3, 3, 3), np.float16)
        with self.assertRaises(BackendCapabilityError) as ctx:
            self._call(_bare(conv_impl="implicit"), x, weight)
        self.assertIn("float32", str(ctx.exception))

    def test_float32_grouped_implicit_splits_per_group(self):
        """5.44：分组隐式逐组切片，组内通道进 dims，bias 最后统一广播。"""
        backend = _bare(conv_impl="implicit")
        calls = []

        def fake_implicit(x, weight, bias, *, layout="nchw", **dims):
            calls.append((x.shape, weight.shape, dims["c"], dims["o"], layout))
            return np.zeros((dims["n"], dims["ho"], dims["wo"], dims["o"]), np.float32)

        backend._conv2d_implicit = fake_implicit
        x = np.zeros((1, 8, 8, 4), np.float32)
        weight = np.zeros((6, 2, 3, 3), np.float32)
        out = backend._conv2d_nhwc(x, weight, None, {"groups": 2, "padding": 1})
        self.assertEqual(out.shape, (1, 8, 8, 6))
        self.assertEqual(
            calls,
            [
                ((1, 8, 8, 2), (3, 2, 3, 3), 2, 3, "nhwc"),
                ((1, 8, 8, 2), (3, 2, 3, 3), 2, 3, "nhwc"),
            ],
        )

    def test_winograd_single_group_uses_layout(self):
        """5.45 / 5.46：显式 winograd 把布局透传给对应版本，bias 融进写回。"""
        for impl, attr in (
            ("winograd", "_conv2d_winograd"),
            ("winograd_fused", "_conv2d_winograd_fused"),
        ):
            with self.subTest(impl=impl):
                backend = _bare(conv_impl=impl)
                seen = {}

                def fake_winograd(x, weight, bias, *, layout="nchw", **dims):
                    seen.update(dims)
                    seen.update(layout=layout, bias=bias is not None)
                    return np.zeros(
                        (dims["n"], dims["ho"], dims["wo"], dims["o"]), np.float32
                    )

                setattr(backend, attr, fake_winograd)
                x = np.zeros((1, 8, 8, 3), np.float32)
                weight = np.zeros((4, 3, 3, 3), np.float32)
                bias = np.zeros((4,), np.float32)
                out = backend._conv2d_nhwc(x, weight, bias, {"padding": 1})
                self.assertEqual(seen["layout"], "nhwc")
                self.assertTrue(seen["bias"])
                self.assertEqual((seen["c"], seen["o"], seen["k"]), (3, 4, 27))
                self.assertEqual(out.shape, (1, 8, 8, 4))

    def test_winograd_geometry_is_refused(self):
        """系数矩阵只对 3x3 / stride=1 / dilation=1 成立，不满足时明确失败。"""
        x = np.zeros((1, 8, 8, 3), np.float32)
        weight = np.zeros((4, 3, 5, 5), np.float32)
        for impl in ("winograd", "winograd_fused"):
            with self.subTest(impl=impl):
                with self.assertRaises(BackendCapabilityError) as ctx:
                    self._call(_bare(conv_impl=impl), x, weight)
                self.assertIn("3x3", str(ctx.exception))

    def test_float16_winograd_is_refused(self):
        x = np.zeros((1, 8, 8, 3), np.float16)
        weight = np.zeros((4, 3, 3, 3), np.float16)
        for impl in ("winograd", "winograd_fused"):
            with self.subTest(impl=impl):
                with self.assertRaises(BackendCapabilityError) as ctx:
                    self._call(_bare(conv_impl=impl), x, weight)
                self.assertIn("float32", str(ctx.exception))

    def test_grouped_winograd_is_refused(self):
        x = np.zeros((1, 8, 8, 4), np.float32)
        weight = np.zeros((6, 2, 3, 3), np.float32)
        for impl in ("winograd", "winograd_fused"):
            with self.subTest(impl=impl):
                with self.assertRaises(BackendCapabilityError) as ctx:
                    self._call(_bare(conv_impl=impl), x, weight, groups=2)
                self.assertIn("groups=1", str(ctx.exception))

    def test_grouped_tiled_is_refused(self):
        x = np.zeros((1, 8, 8, 4), np.float32)
        weight = np.zeros((6, 2, 3, 3), np.float32)
        with self.assertRaises(BackendCapabilityError) as ctx:
            self._call(_bare(conv_impl="tiled"), x, weight, groups=2, padding=1)
        self.assertIn("groups=1", str(ctx.exception))

    def test_channel_mismatch_is_refused(self):
        x = np.zeros((1, 8, 8, 3), np.float32)
        weight = np.zeros((4, 5, 3, 3), np.float32)
        with self.assertRaises(BackendCapabilityError) as ctx:
            self._call(_bare(), x, weight, padding=1)
        self.assertIn("不一致", str(ctx.exception))


class TestNchwFloat16Dispatch(unittest.TestCase):
    """5.43/5.44：NCHW 分组分派——f16 显式 grouped 直算，auto 仍 im2col；
    f32 显式 implicit 逐组调用隐式核。"""

    def _backend(self, **overrides):
        backend = _bare(**overrides)
        backend._LABEL = ""
        backend._contig = lambda a: a
        # 这些用例只关心自研路径的分派，不走 cuDNN
        backend._pick_cudnn = lambda *args, **kwargs: False
        return backend

    def test_explicit_grouped_uses_direct_kernel(self):
        backend = self._backend(conv_impl="grouped")
        seen = {}

        def fake_grouped(x, weight, bias, *, groups, **dims):
            seen.update(dims)
            seen.update(groups=groups, dtype=x.dtype)
            return np.zeros((dims["n"], dims["o"] * groups, dims["ho"], dims["wo"]), np.float16)

        backend._conv2d_grouped = fake_grouped
        x = np.zeros((1, 4, 8, 8), np.float16)
        weight = np.zeros((6, 2, 3, 3), np.float16)
        out = backend._op_conv2d(None, [x, weight], {"groups": 2, "padding": 1})
        self.assertEqual(seen["dtype"], np.float16)
        self.assertEqual(seen["groups"], 2)
        self.assertEqual((seen["c"], seen["o"], seen["k"]), (2, 3, 18))
        self.assertEqual(out.shape, (1, 6, 8, 8))
        self.assertEqual(out.dtype, np.float16)

    def test_auto_still_runs_im2col_per_group(self):
        backend = self._backend(conv_impl="auto")
        calls = []

        def fake_im2col(x, weight, **dims):
            calls.append((x.dtype, x.shape, dims["o"]))
            return np.zeros((dims["n"], dims["o"], dims["ho"], dims["wo"]), np.float16)

        backend._conv2d_im2col = fake_im2col
        x = np.zeros((1, 4, 8, 8), np.float16)
        weight = np.zeros((6, 2, 3, 3), np.float16)
        out = backend._op_conv2d(None, [x, weight], {"groups": 2, "padding": 1})
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(c[0] == np.float16 for c in calls))
        self.assertEqual(out.shape, (1, 6, 8, 8))

    def test_float32_grouped_implicit_splits_per_group(self):
        """5.44：NCHW 分组 implicit 逐组切片，通道连续不拷贝，bias 最后统一加。"""
        backend = self._backend(conv_impl="implicit")
        calls = []

        def fake_implicit(x, weight, bias, *, layout="nchw", **dims):
            calls.append((x.shape, weight.shape, dims["c"], dims["o"], layout))
            return np.zeros((dims["n"], dims["o"], dims["ho"], dims["wo"]), np.float32)

        backend._conv2d_implicit = fake_implicit
        # bias 在最后统一广播：替身直接做 numpy 广播加
        backend._binary = lambda kind, args: args[0] + args[1]
        x = np.zeros((1, 4, 8, 8), np.float32)
        weight = np.zeros((6, 2, 3, 3), np.float32)
        bias = np.zeros((6,), np.float32)
        out = backend._op_conv2d(None, [x, weight, bias], {"groups": 2, "padding": 1})
        self.assertEqual(
            calls,
            [
                ((1, 2, 8, 8), (3, 2, 3, 3), 2, 3, "nchw"),
                ((1, 2, 8, 8), (3, 2, 3, 3), 2, 3, "nchw"),
            ],
        )
        self.assertEqual(out.shape, (1, 6, 8, 8))

    def test_float16_grouped_implicit_is_refused(self):
        """隐式核仍只覆盖 f32；f16 在分派前就被拒。"""
        backend = self._backend(conv_impl="implicit")
        x = np.zeros((1, 4, 8, 8), np.float16)
        weight = np.zeros((6, 2, 3, 3), np.float16)
        with self.assertRaises(BackendCapabilityError) as ctx:
            backend._op_conv2d(None, [x, weight], {"groups": 2, "padding": 1})
        self.assertIn("float32", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
