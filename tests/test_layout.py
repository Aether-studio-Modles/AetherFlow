"""通道在后（NHWC）布局的测试：IR 语义、后端声明与传播 pass。

三条主线：

1. **语义逐位一致**：``layout="nhwc"`` 不是第二套数学，参考执行结果必须与
   同一张图的 NCHW 版本完全相同（用 ``assert_array_equal``，不是 allclose）。
2. **传播只搬不改**：翻转后的图与翻转前的图在同样输入下输出一致，形状仍是
   NCHW；转置只出现在区域边界，数得清。
3. **不静默降级**：非法 layout、没有反向规则、后端不承接 NHWC 都必须显式
   报错，而不是算出一份"看着有值"的结果。
"""

import unittest

import numpy as np

from aetherflow import Graph, ReferenceBackend, backward, f16, f32
from aetherflow.backends.base import (
    DEFAULT_SUPPORTED_LAYOUTS,
    supported_layouts_of,
)
from aetherflow.backends.device_backend import DeviceBackend
from aetherflow.backends.hip import HIP_AVAILABLE, HipBackend
from aetherflow.passes import LayoutError, LayoutPropagation

_RNG = np.random.default_rng(246)


def _conv_graph(layout=None, activation=True):
    """x(2,3,8,8) -> conv(4 通道,3x3,s=1,p=1) [-> relu]，输出 NCHW。"""
    attrs = {"stride": 1, "padding": 1}
    if layout is not None:
        attrs["layout"] = layout
    g = Graph()
    x_shape = (2, 8, 8, 3) if layout == "nhwc" else (2, 3, 8, 8)
    x = g.input("x", f32[x_shape])
    w = g.input("w", f32[4, 3, 3, 3])
    y = g.conv2d(x, w, **attrs)
    if activation:
        y = g.relu(y)
    g.output(y, "y")
    return g, x, w


def _feeds(shape=(2, 3, 8, 8)):
    return {
        "x": _RNG.standard_normal(shape).astype(np.float32),
        "w": _RNG.standard_normal((4, 3, 3, 3)).astype(np.float32),
    }


def _pool_graph(kind, layout=None):
    """``x(N,3,7,7) -> max/avgpool(3x3,s=2,p=1)``；NHWC 时输入为 ``(N,7,7,3)``。"""
    g = Graph()
    x = g.input("x", f32[(2, 7, 7, 3) if layout == "nhwc" else (2, 3, 7, 7)])
    attrs = {"kernel": 3, "stride": 2, "padding": 1}
    if layout is not None:
        attrs["layout"] = layout
    y = g.maxpool2d(x, **attrs) if kind == "max" else g.avgpool2d(x, **attrs)
    g.output(y, "y")
    return g, x


def _pool_gradient(kind, backend, data, seed):
    """同一份数据在两种布局下求梯度；返回 (NHWC 的 dx, NCHW 的 dx)。"""
    g_nchw, x_nchw = _pool_graph(kind)
    g_nhwc, x_nhwc = _pool_graph(kind, layout="nhwc")
    b_nchw = backward(g_nchw, wrt=[x_nchw])
    b_nhwc = backward(g_nhwc, wrt=[x_nhwc])
    want = backend.execute(b_nchw, {"x": data, "dy": seed})["dx"]
    got = backend.execute(
        b_nhwc,
        {"x": np.transpose(data, (0, 2, 3, 1)), "dy": np.transpose(seed, (0, 2, 3, 1))},
    )["dx"]
    return got, want


def _conv_gradient(backend, data, weight, seed):
    """同一份数据在两种布局下求 dx/dw；返回 (NHWC 结果, NCHW 结果)。"""
    g_nchw, x_nchw, w_nchw = _conv_graph(activation=False)
    g_nhwc, x_nhwc, w_nhwc = _conv_graph(layout="nhwc", activation=False)
    b_nchw = backward(g_nchw, wrt=[x_nchw, w_nchw])
    b_nhwc = backward(g_nhwc, wrt=[x_nhwc, w_nhwc])
    want = backend.execute(b_nchw, {"x": data, "w": weight, "dy": seed})
    got = backend.execute(
        b_nhwc,
        {
            "x": np.transpose(data, (0, 2, 3, 1)),
            "w": weight,
            "dy": np.transpose(seed, (0, 2, 3, 1)),
        },
    )
    return got, want


class TestLayoutSemantics(unittest.TestCase):
    """IR 层：NHWC 与 NCHW 是同一份数学的两种排列。"""

    def test_conv2d_nhwc_matches_nchw_bitwise(self):
        feed = _feeds()
        nchw, _, _ = _conv_graph()
        nhwc, _, _ = _conv_graph(layout="nhwc")
        ref = ReferenceBackend()

        # NHWC 图的输入是同一份数据的转置视图；比较时把输出转回 NCHW。
        feed_nhwc = {"x": np.transpose(feed["x"], (0, 2, 3, 1)), "w": feed["w"]}
        got = ref.execute(nhwc, feed_nhwc)["y"]
        want = ref.execute(nchw, feed)["y"]
        self.assertEqual(got.shape, (2, 8, 8, 4))
        np.testing.assert_array_equal(np.transpose(got, (0, 3, 1, 2)), want)

    def test_maxpool2d_nhwc_matches_nchw_bitwise(self):
        g_nchw = Graph()
        x = g_nchw.input("x", f32[2, 3, 8, 8])
        g_nchw.output(g_nchw.maxpool2d(x, kernel=2, stride=2), "y")
        g_nhwc = Graph()
        xh = g_nhwc.input("x", f32[2, 8, 8, 3])
        g_nhwc.output(g_nhwc.maxpool2d(xh, kernel=2, stride=2, layout="nhwc"), "y")

        data = _RNG.standard_normal((2, 3, 8, 8)).astype(np.float32)
        ref = ReferenceBackend()
        want = ref.execute(g_nchw, {"x": data})["y"]
        got = ref.execute(g_nhwc, {"x": np.transpose(data, (0, 2, 3, 1))})["y"]
        self.assertEqual(got.shape, (2, 4, 4, 3))
        np.testing.assert_array_equal(np.transpose(got, (0, 3, 1, 2)), want)

    def test_avgpool2d_nhwc_matches_nchw_bitwise(self):
        g_nchw = Graph()
        x = g_nchw.input("x", f32[2, 3, 6, 6])
        g_nchw.output(g_nchw.avgpool2d(x, kernel=3, stride=1, padding=1), "y")
        g_nhwc = Graph()
        xh = g_nhwc.input("x", f32[2, 6, 6, 3])
        g_nhwc.output(
            g_nhwc.avgpool2d(xh, kernel=3, stride=1, padding=1, layout="nhwc"), "y"
        )

        data = _RNG.standard_normal((2, 3, 6, 6)).astype(np.float32)
        ref = ReferenceBackend()
        want = ref.execute(g_nchw, {"x": data})["y"]
        got = ref.execute(g_nhwc, {"x": np.transpose(data, (0, 2, 3, 1))})["y"]
        np.testing.assert_array_equal(np.transpose(got, (0, 3, 1, 2)), want)

    def test_maxpool2d_nhwc_backward_matches_nchw(self):
        """REMIND 5.29：NHWC 池化反向不再是"没有规则"，而是同一份梯度换个排列。"""
        data = _RNG.standard_normal((2, 3, 7, 7)).astype(np.float32)
        seed = _RNG.standard_normal((2, 3, 4, 4)).astype(np.float32)
        got, want = _pool_gradient("max", ReferenceBackend(), data, seed)
        self.assertEqual(got.shape, (2, 7, 7, 3))
        np.testing.assert_array_equal(np.transpose(got, (0, 3, 1, 2)), want)

    def test_avgpool2d_nhwc_backward_matches_nchw(self):
        data = _RNG.standard_normal((2, 3, 7, 7)).astype(np.float32)
        seed = _RNG.standard_normal((2, 3, 4, 4)).astype(np.float32)
        got, want = _pool_gradient("avg", ReferenceBackend(), data, seed)
        self.assertEqual(got.shape, (2, 7, 7, 3))
        np.testing.assert_array_equal(np.transpose(got, (0, 3, 1, 2)), want)

    def test_pool_backward_node_inherits_layout(self):
        """反向节点必须带上前向的 layout，设备端才知道该用哪套下标。"""
        g, x = _pool_graph("max", layout="nhwc")
        bwd = backward(g, wrt=[x])
        node = next(n for n in bwd.nodes if n.op.name == "maxpool2d_backward")
        self.assertEqual(node.attrs["layout"], "nhwc")

    def test_nhwc_infer_keeps_weight_layout(self):
        """权重与 bias 不随布局翻转：只有激活的维度顺序变了。"""
        g = Graph()
        x = g.input("x", f32[2, 8, 8, 3])
        w = g.input("w", f32[5, 3, 3, 3])
        b = g.input("b", f32[5])
        y = g.conv2d(x, w, b, stride=2, padding=1, layout="nhwc")
        self.assertEqual(tuple(y.type.shape), (2, 4, 4, 5))

    def test_illegal_layout_is_rejected(self):
        g = Graph()
        x = g.input("x", f32[2, 3, 8, 8])
        w = g.input("w", f32[4, 3, 3, 3])
        with self.assertRaises(ValueError) as ctx:
            g.conv2d(x, w, layout="chw")
        self.assertIn("layout", str(ctx.exception))

    def test_conv2d_nhwc_backward_matches_nchw(self):
        """REMIND 5.30：NHWC 卷积反向不再是"没有规则"，dx/dw 是同一份数学。"""
        data = _RNG.standard_normal((2, 3, 8, 8)).astype(np.float32)
        weight = _RNG.standard_normal((4, 3, 3, 3)).astype(np.float32)
        seed = _RNG.standard_normal((2, 4, 8, 8)).astype(np.float32)
        got, want = _conv_gradient(ReferenceBackend(), data, weight, seed)
        self.assertEqual(got["dx"].shape, (2, 8, 8, 3))
        np.testing.assert_array_equal(np.transpose(got["dx"], (0, 3, 1, 2)), want["dx"])
        np.testing.assert_array_equal(got["dw"], want["dw"])

    def test_conv_backward_node_inherits_layout(self):
        """反向节点必须带上前向的 layout，设备端才知道该用哪套下标。"""
        g, x, w = _conv_graph(layout="nhwc", activation=False)
        bwd = backward(g, wrt=[x, w])
        for op in ("conv2d_input_grad", "conv2d_weight_grad"):
            node = next(n for n in bwd.nodes if n.op.name == op)
            self.assertEqual(node.attrs["layout"], "nhwc")


class TestLayoutDeclaration(unittest.TestCase):
    """后端布局声明：参考后端与设备后端都接两种布局。"""

    def test_reference_backend_declares_both(self):
        self.assertEqual(
            ReferenceBackend().supported_layouts, frozenset({"nchw", "nhwc"})
        )

    def test_device_backend_declares_both(self):
        """5.334 起设备端有原生 NHWC（conv2d 分块直算 + 池化前向）。"""
        self.assertEqual(
            DeviceBackend.supported_layouts, frozenset({"nchw", "nhwc"})
        )

    def test_undeclared_backend_falls_back_to_nchw(self):
        """没写布局声明的后端按最小承诺处理，而不是"默认什么都行"。"""

        class _Old:
            name = "old"

        self.assertEqual(supported_layouts_of(_Old()), DEFAULT_SUPPORTED_LAYOUTS)
        self.assertEqual(supported_layouts_of(_Old()), frozenset({"nchw"}))


class TestLayoutPropagation(unittest.TestCase):
    """传播 pass：区域边界插转置，区域内部改属性，数值不变。"""

    def _ops(self, graph):
        return [n.op.name for n in graph.nodes]

    def _transposes(self, graph):
        return [n for n in graph.nodes if n.op.name == "transpose"]

    def test_single_conv_is_flipped(self):
        g, _, _ = _conv_graph(activation=False)
        out = LayoutPropagation().run(g)
        self.assertEqual(self._ops(out), ["transpose", "conv2d", "transpose"])
        conv = out.nodes[1]
        self.assertEqual(conv.attrs["layout"], "nhwc")
        self.assertEqual(tuple(conv.output.type.shape), (2, 8, 8, 4))

    def test_chain_is_flipped_as_one_region(self):
        """conv -> relu -> pool 整段翻，只付两次转置。"""
        g = Graph()
        x = g.input("x", f32[2, 3, 8, 8])
        w = g.input("w", f32[4, 3, 3, 3])
        h = g.relu(g.conv2d(x, w, padding=1))
        g.output(g.maxpool2d(h, kernel=2, stride=2), "y")

        out = LayoutPropagation().run(g)
        self.assertEqual(
            self._ops(out),
            ["transpose", "conv2d", "relu", "maxpool2d", "transpose"],
        )
        self.assertEqual(len(self._transposes(out)), 2)

    def test_flipped_graph_matches_unflipped(self):
        g, _, _ = _conv_graph()
        ref = ReferenceBackend()
        feed = _feeds()
        want = ref.execute(g, feed)["y"]
        got = ref.execute(LayoutPropagation().run(g), feed)["y"]
        self.assertEqual(got.shape, want.shape)
        np.testing.assert_array_equal(got, want)

    def test_flipped_chain_matches_unflipped(self):
        g = Graph()
        x = g.input("x", f32[2, 3, 8, 8])
        w = g.input("w", f32[4, 3, 3, 3])
        h = g.gelu(g.conv2d(x, w, padding=1))
        g.output(g.maxpool2d(h, kernel=2, stride=2), "y")

        ref = ReferenceBackend()
        feed = _feeds()
        want = ref.execute(g, feed)["y"]
        out = LayoutPropagation().run(g)
        got = ref.execute(out, feed)["y"]
        np.testing.assert_array_equal(got, want)
        self.assertIn("gelu", self._ops(out))
        # gelu 与 pool 都被吸收进区域，节点数只多了两次转置。
        self.assertEqual(len(out.nodes), len(g.nodes) + 2)

    def test_graph_output_stays_nchw(self):
        g, _, _ = _conv_graph()
        out = LayoutPropagation().run(g)
        self.assertEqual(tuple(out.outputs[0].type.shape), (2, 4, 8, 8))

    def test_pure_elementwise_is_not_flipped(self):
        g = Graph()
        x = g.input("x", f32[2, 3, 8, 8])
        g.output(g.relu(g.gelu(x)), "y")
        out = LayoutPropagation().run(g)
        self.assertEqual(self._ops(out), ["gelu", "relu"])

    def test_reshape_cuts_the_region(self):
        """reshape 依赖维度顺序，不能跨过它翻；两侧各自成区域。"""
        g = Graph()
        x = g.input("x", f32[2, 3, 8, 8])
        w = g.input("w", f32[4, 3, 3, 3])
        h = g.conv2d(x, w, padding=1)
        # 形状真的变了（(2,4,8,8) -> (2,4,4,16)）：同形状 reshape 会在构图期
        # 被消掉，只有改变元素排布的 reshape 才能验证"切断区域"。
        r = g.reshape(h, shape=(2, 4, 4, 16))
        w2 = g.input("w2", f32[6, 4, 3, 3])
        y = g.conv2d(r, w2, padding=1)
        g.output(g.relu(y), "y")

        out = LayoutPropagation().run(g)
        self.assertEqual(
            self._ops(out),
            [
                "transpose",
                "conv2d",
                "transpose",
                "reshape",
                "transpose",
                "conv2d",
                "relu",
                "transpose",
            ],
        )

    def test_external_consumer_shares_one_exit_transpose(self):
        """区域输出同时被区域内与区域外消费时，只插一次出口转置。"""
        g = Graph()
        x = g.input("x", f32[2, 3, 8, 8])
        w = g.input("w", f32[4, 3, 3, 3])
        h = g.conv2d(x, w, padding=1)
        g.output(g.relu(h), "y")
        g.output(g.reduce_sum(h, axis=(1, 2, 3), keepdims=True), "s")

        out = LayoutPropagation().run(g)
        # 入口一次；conv 的输出有两个消费者（relu 在区域内、reduce_sum 在
        # 区域外），出口仍只转一次；relu 的输出是图输出，再转一次。
        self.assertEqual(len(self._transposes(out)), 3)
        ref = ReferenceBackend()
        feed = _feeds()
        want = ref.execute(g, feed)
        got = ref.execute(out, feed)
        for name in want:
            np.testing.assert_array_equal(got[name], want[name])

    def test_weight_from_flippable_node_is_not_propagated(self):
        """权重来自可翻转节点时，绝不能把它当成激活去转置。"""
        g = Graph()
        x = g.input("x", f32[2, 3, 8, 8])
        w_in = g.input("w", f32[4, 3, 3, 3])
        w = g.relu(w_in)  # 逐元素节点本身可翻，但它的值在这里是**参数**
        y = g.conv2d(x, w, padding=1)
        g.output(y, "y")

        out = LayoutPropagation().run(g)
        # 这个卷积被剔除候选（权重来自可翻转节点）；relu 没有 spatial 邻居，
        # 也不成区域。整张图保持原样，代价是不做优化而不是算错。
        self.assertEqual(self._ops(out), ["relu", "conv2d"])

    def test_disjoint_regions_each_pay_two_transposes(self):
        g = Graph()
        x1 = g.input("x1", f32[2, 3, 8, 8])
        x2 = g.input("x2", f32[2, 3, 8, 8])
        w1 = g.input("w1", f32[4, 3, 3, 3])
        w2 = g.input("w2", f32[4, 3, 3, 3])
        g.output(g.conv2d(x1, w1, padding=1), "y1")
        g.output(g.conv2d(x2, w2, padding=1), "y2")

        out = LayoutPropagation().run(g)
        self.assertEqual(len(self._transposes(out)), 4)

    def test_backend_without_nhwc_is_refused(self):
        g, _, _ = _conv_graph()
        with self.assertRaises(LayoutError) as ctx:
            LayoutPropagation(supported_layouts={"nchw"}).run(g)
        self.assertIn("nhwc", str(ctx.exception))

    def test_graph_without_spatial_ops_needs_no_declaration(self):
        """没有可翻区域时不要求后端声明 NHWC。"""
        g = Graph()
        x = g.input("x", f32[4])
        g.output(g.relu(x), "y")
        out = LayoutPropagation(supported_layouts={"nchw"}).run(g)
        self.assertEqual(self._ops(out), ["relu"])

    def test_pass_does_not_mutate_input_graph(self):
        g, _, _ = _conv_graph()
        before = self._ops(g)
        LayoutPropagation().run(g)
        self.assertEqual(self._ops(g), before)
        self.assertEqual(g.nodes[1].attrs.get("layout", "nchw"), "nchw")


@unittest.skipUnless(HIP_AVAILABLE, "需要 HIP 运行时（ROCm）")
class TestHipNativeNHWC(unittest.TestCase):
    """5.334 起设备端有原生 NHWC 内核：与 NCHW 转置后逐位一致。

    5.29 起池化反向也走原生 NHWC：原子加的累加顺序不保证，因此反向用
    ``allclose`` 而不是逐位比较。
    """

    def test_nhwc_conv_matches_nchw(self):
        feed = _feeds()
        nchw, _, _ = _conv_graph(activation=False)
        nhwc, _, _ = _conv_graph(layout="nhwc", activation=False)
        backend = HipBackend()
        want = backend.execute(nchw, feed)["y"]
        got = backend.execute(
            nhwc,
            {"x": np.transpose(feed["x"], (0, 2, 3, 1)), "w": feed["w"]},
        )["y"]
        np.testing.assert_array_equal(np.transpose(got, (0, 3, 1, 2)), want)

    def test_nhwc_conv_im2col_matches_nchw(self):
        """强制 im2col：NHWC 的逐 batch GEMM 与 NCHW 批量 GEMM 数值一致。"""
        data = _RNG.standard_normal((2, 3, 8, 8)).astype(np.float32)
        weight = _RNG.standard_normal((4, 3, 3, 3)).astype(np.float32)
        nchw, _, _ = _conv_graph(activation=False)
        nhwc, _, _ = _conv_graph(layout="nhwc", activation=False)
        backend = HipBackend(conv_impl="im2col")
        want = backend.execute(nchw, {"x": data, "w": weight})["y"]
        got = backend.execute(
            nhwc, {"x": np.transpose(data, (0, 2, 3, 1)), "w": weight}
        )["y"]
        self.assertEqual(got.shape, (2, 8, 8, 4))
        np.testing.assert_allclose(
            np.transpose(got, (0, 3, 1, 2)), want, rtol=1e-5, atol=1e-5
        )

    def test_nhwc_conv_implicit_matches_nchw(self):
        """5.44：NHWC 隐式 GEMM 只换输入像素与输出通道寻址，结果与 NCHW 一致。"""
        data = _RNG.standard_normal((2, 3, 8, 8)).astype(np.float32)
        weight = _RNG.standard_normal((4, 3, 3, 3)).astype(np.float32)
        bias = _RNG.standard_normal((4,)).astype(np.float32)

        def build(layout=None):
            g = Graph()
            shape = (2, 8, 8, 3) if layout == "nhwc" else (2, 3, 8, 8)
            x = g.input("x", f32[shape])
            w = g.input("w", f32[4, 3, 3, 3])
            b = g.input("b", f32[4])
            attrs = {"stride": 1, "padding": 1}
            if layout is not None:
                attrs["layout"] = layout
            g.output(g.conv2d(x, w, b, **attrs), "y")
            return g

        backend = HipBackend(conv_impl="implicit")
        want = backend.execute(build(), {"x": data, "w": weight, "b": bias})["y"]
        got = backend.execute(
            build("nhwc"),
            {"x": np.transpose(data, (0, 2, 3, 1)), "w": weight, "b": bias},
        )["y"]
        self.assertEqual(got.shape, (2, 8, 8, 4))
        np.testing.assert_allclose(
            np.transpose(got, (0, 3, 1, 2)), want, rtol=1e-5, atol=1e-5
        )

    def test_nhwc_grouped_conv_implicit_matches_nchw(self):
        """5.44：分组隐式逐组调用，NHWC 与 NCHW 结果一致（含 bias）。"""
        data = _RNG.standard_normal((2, 4, 8, 8)).astype(np.float32)
        weight = _RNG.standard_normal((6, 2, 3, 3)).astype(np.float32)
        bias = _RNG.standard_normal((6,)).astype(np.float32)

        def build(layout=None):
            g = Graph()
            shape = (2, 8, 8, 4) if layout == "nhwc" else (2, 4, 8, 8)
            x = g.input("x", f32[shape])
            w = g.input("w", f32[6, 2, 3, 3])
            b = g.input("b", f32[6])
            attrs = {"stride": 1, "padding": 1, "groups": 2}
            if layout is not None:
                attrs["layout"] = layout
            g.output(g.conv2d(x, w, b, **attrs), "y")
            return g

        backend = HipBackend(conv_impl="implicit")
        want = backend.execute(build(), {"x": data, "w": weight, "b": bias})["y"]
        got = backend.execute(
            build("nhwc"),
            {"x": np.transpose(data, (0, 2, 3, 1)), "w": weight, "b": bias},
        )["y"]
        self.assertEqual(got.shape, (2, 8, 8, 6))
        np.testing.assert_allclose(
            np.transpose(got, (0, 3, 1, 2)), want, rtol=1e-5, atol=1e-5
        )

    def test_nhwc_conv_float16_falls_back_to_im2col(self):
        """f16 没有 NHWC 分块核，auto 回退 im2col，与 NCHW f16 结果一致。"""
        data = _RNG.standard_normal((2, 3, 8, 8)).astype(np.float16)
        weight = _RNG.standard_normal((4, 3, 3, 3)).astype(np.float16)

        def build(layout=None):
            g = Graph()
            shape = (2, 8, 8, 3) if layout == "nhwc" else (2, 3, 8, 8)
            x = g.input("x", f16[shape])
            w = g.input("w", f16[4, 3, 3, 3])
            attrs = {"stride": 1, "padding": 1}
            if layout is not None:
                attrs["layout"] = layout
            g.output(g.conv2d(x, w, **attrs), "y")
            return g

        backend = HipBackend()
        want = backend.execute(build(), {"x": data, "w": weight})["y"]
        got = backend.execute(
            build("nhwc"), {"x": np.transpose(data, (0, 2, 3, 1)), "w": weight}
        )["y"]
        self.assertEqual(got.dtype, np.float16)
        self.assertEqual(got.shape, (2, 8, 8, 4))
        np.testing.assert_allclose(
            np.transpose(got, (0, 3, 1, 2)), want, rtol=2e-2, atol=2e-2
        )

    def test_nhwc_grouped_conv_matches_nchw(self):
        """5.42：f32 分组走 NHWC 直算核，与 NCHW 分组一致（含 bias）。"""
        data = _RNG.standard_normal((2, 4, 8, 8)).astype(np.float32)
        weight = _RNG.standard_normal((6, 2, 3, 3)).astype(np.float32)
        bias = _RNG.standard_normal((6,)).astype(np.float32)

        def build(layout=None):
            g = Graph()
            shape = (2, 8, 8, 4) if layout == "nhwc" else (2, 4, 8, 8)
            x = g.input("x", f32[shape])
            w = g.input("w", f32[6, 2, 3, 3])
            b = g.input("b", f32[6])
            attrs = {"stride": 1, "padding": 1, "groups": 2}
            if layout is not None:
                attrs["layout"] = layout
            g.output(g.conv2d(x, w, b, **attrs), "y")
            return g

        backend = HipBackend()
        want = backend.execute(build(), {"x": data, "w": weight, "b": bias})["y"]
        got = backend.execute(
            build("nhwc"),
            {
                "x": np.transpose(data, (0, 2, 3, 1)),
                "w": weight,
                "b": bias,
            },
        )["y"]
        self.assertEqual(got.shape, (2, 8, 8, 6))
        np.testing.assert_allclose(
            np.transpose(got, (0, 3, 1, 2)), want, rtol=1e-5, atol=1e-5
        )

    def test_nhwc_depthwise_conv_matches_nchw(self):
        """depthwise 是 groups==C==O 的特例，NHWC 直算核一次覆盖全部组。"""
        data = _RNG.standard_normal((1, 4, 7, 7)).astype(np.float32)
        weight = _RNG.standard_normal((4, 1, 3, 3)).astype(np.float32)

        def build(layout=None):
            g = Graph()
            shape = (1, 7, 7, 4) if layout == "nhwc" else (1, 4, 7, 7)
            x = g.input("x", f32[shape])
            w = g.input("w", f32[4, 1, 3, 3])
            attrs = {"stride": 1, "padding": 1, "groups": 4}
            if layout is not None:
                attrs["layout"] = layout
            g.output(g.conv2d(x, w, **attrs), "y")
            return g

        backend = HipBackend()
        want = backend.execute(build(), {"x": data, "w": weight})["y"]
        got = backend.execute(
            build("nhwc"), {"x": np.transpose(data, (0, 2, 3, 1)), "w": weight}
        )["y"]
        self.assertEqual(got.shape, (1, 7, 7, 4))
        np.testing.assert_allclose(
            np.transpose(got, (0, 3, 1, 2)), want, rtol=1e-5, atol=1e-5
        )

    def test_nhwc_grouped_float16_falls_back_to_im2col(self):
        """f16 分组逐组走 im2col，与 NCHW 的逐组 f16 结果一致。"""
        data = _RNG.standard_normal((2, 4, 8, 8)).astype(np.float16)
        weight = (_RNG.standard_normal((6, 2, 3, 3)) * 0.3).astype(np.float16)

        def build(layout=None):
            g = Graph()
            shape = (2, 8, 8, 4) if layout == "nhwc" else (2, 4, 8, 8)
            x = g.input("x", f16[shape])
            w = g.input("w", f16[6, 2, 3, 3])
            attrs = {"stride": 1, "padding": 1, "groups": 2}
            if layout is not None:
                attrs["layout"] = layout
            g.output(g.conv2d(x, w, **attrs), "y")
            return g

        backend = HipBackend()
        want = backend.execute(build(), {"x": data, "w": weight})["y"]
        got = backend.execute(
            build("nhwc"), {"x": np.transpose(data, (0, 2, 3, 1)), "w": weight}
        )["y"]
        self.assertEqual(got.dtype, np.float16)
        self.assertEqual(got.shape, (2, 8, 8, 6))
        np.testing.assert_allclose(
            np.transpose(got, (0, 3, 1, 2)), want, rtol=2e-2, atol=2e-2
        )

    def test_nhwc_maxpool_matches_nchw(self):
        g_nchw = Graph()
        x = g_nchw.input("x", f32[2, 3, 8, 8])
        g_nchw.output(g_nchw.maxpool2d(x, kernel=2, stride=2), "y")
        g_nhwc = Graph()
        xh = g_nhwc.input("x", f32[2, 8, 8, 3])
        g_nhwc.output(g_nhwc.maxpool2d(xh, kernel=2, stride=2, layout="nhwc"), "y")

        data = _RNG.standard_normal((2, 3, 8, 8)).astype(np.float32)
        backend = HipBackend()
        want = backend.execute(g_nchw, {"x": data})["y"]
        got = backend.execute(g_nhwc, {"x": np.transpose(data, (0, 2, 3, 1))})["y"]
        np.testing.assert_array_equal(np.transpose(got, (0, 3, 1, 2)), want)

    def test_nhwc_pool_backward_matches_nchw(self):
        """NHWC 池化反向经设备内核跑通，梯度与 NCHW 版本一致。"""
        data = _RNG.standard_normal((2, 3, 7, 7)).astype(np.float32)
        seed = _RNG.standard_normal((2, 3, 4, 4)).astype(np.float32)
        backend = HipBackend()
        for kind in ("max", "avg"):
            got, want = _pool_gradient(kind, backend, data, seed)
            self.assertEqual(got.shape, (2, 7, 7, 3))
            np.testing.assert_allclose(
                np.transpose(got, (0, 3, 1, 2)),
                want,
                rtol=1e-6,
                atol=1e-6,
                err_msg=f"{kind}pool NHWC 反向与 NCHW 不一致",
            )

    def test_nhwc_conv_backward_matches_nchw(self):
        """NHWC 卷积反向经设备内核跑通，dx/dw 与 NCHW 版本一致。"""
        data = _RNG.standard_normal((2, 3, 8, 8)).astype(np.float32)
        weight = _RNG.standard_normal((4, 3, 3, 3)).astype(np.float32)
        seed = _RNG.standard_normal((2, 4, 8, 8)).astype(np.float32)
        got, want = _conv_gradient(HipBackend(), data, weight, seed)
        self.assertEqual(got["dx"].shape, (2, 8, 8, 3))
        np.testing.assert_allclose(
            np.transpose(got["dx"], (0, 3, 1, 2)),
            want["dx"],
            rtol=1e-6,
            atol=1e-6,
            err_msg="conv2d_input_grad 的 NHWC 结果与 NCHW 不一致",
        )
        np.testing.assert_allclose(
            got["dw"],
            want["dw"],
            rtol=1e-6,
            atol=1e-6,
            err_msg="conv2d_weight_grad 的 NHWC 结果与 NCHW 不一致",
        )


if __name__ == "__main__":
    unittest.main()
