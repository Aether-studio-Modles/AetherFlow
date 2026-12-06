"""新增算子的数值与梯度验收。

每个算子两条判据：

1. **前向**与一份独立写的 numpy 实现逐点一致（参考实现只定义语义，
   不能自己给自己打分）。
2. **反向**与中心差分一致。用 f64 构图：差分的噪声随精度平方增长，
   f32 下"规则写错"和"精度不够"会混在一起。

覆盖：gelu / rmsnorm / avgpool2d / 分组与 depthwise 卷积 / 自适应池化 /
concat / embedding / dropout_mask / batch_norm。
"""

import unittest

import numpy as np

from aetherflow import (
    Graph,
    NoGradientError,
    ReferenceBackend,
    backward,
    boolean,
    f32,
    f64,
    i32,
)


BACKEND = ReferenceBackend()


def _run(graph, feed):
    return BACKEND.execute(graph, feed)


def _numeric_grad(graph, feed, name, eps=1e-6):
    arr = feed[name]
    flat = arr.reshape(-1)
    grad = np.zeros(flat.size, dtype=np.float64)
    for i in range(flat.size):
        orig = float(flat[i])
        flat[i] = orig + eps
        hi = float(np.sum(list(_run(graph, feed).values())[0]))
        flat[i] = orig - eps
        lo = float(np.sum(list(_run(graph, feed).values())[0]))
        grad[i] = (hi - lo) / (2 * eps)
        flat[i] = orig
    return grad.reshape(arr.shape)


def _analytic_grad(graph, feed, names):
    bwd = backward(graph, wrt=[graph.find(n) for n in names])
    seed = "d" + graph.output_names[0]
    full = dict(feed)
    full[seed] = np.ones(graph.outputs[0].type.shape, dtype=np.float64)
    out = _run(bwd, full)
    return [out[f"d{n}"] for n in names]


class TestGelu(unittest.TestCase):
    def test_forward_matches_reference_formula(self):
        g = Graph("gelu")
        x = g.input("x", f64[3, 4])
        g.output(g.gelu(x), "y")
        rng = np.random.default_rng(0)
        xs = rng.standard_normal((3, 4)) * 2
        want = 0.5 * xs * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (xs + 0.044715 * xs**3)))
        np.testing.assert_allclose(_run(g, {"x": xs})["y"], want, rtol=1e-12)

    def test_gradient_matches_numeric(self):
        g = Graph("gelu")
        x = g.input("x", f64[3, 4])
        g.output(g.gelu(x), "y")
        rng = np.random.default_rng(1)
        feed = {"x": rng.standard_normal((3, 4))}
        (dx,) = _analytic_grad(g, feed, ["x"])
        np.testing.assert_allclose(dx, _numeric_grad(g, feed, "x"), atol=1e-7)


class TestRmsNorm(unittest.TestCase):
    def _build(self, shape=(4, 6), dtype=f64):
        g = Graph("rmsnorm")
        x = g.input("x", dtype[shape])
        gamma = g.input("gamma", dtype[shape[-1]])
        g.output(g.rmsnorm(x, gamma, axes=(-1,), eps=1e-6), "y")
        return g

    def test_forward_matches_numpy(self):
        g = self._build()
        rng = np.random.default_rng(2)
        feed = {"x": rng.standard_normal((4, 6)),
                "gamma": rng.standard_normal(6)}
        want = feed["x"] / np.sqrt(np.mean(feed["x"] ** 2, -1, keepdims=True) + 1e-6) * feed["gamma"]
        np.testing.assert_allclose(_run(g, feed)["y"], want, rtol=1e-12)

    def test_gradients_match_numeric(self):
        g = self._build()
        rng = np.random.default_rng(3)
        feed = {"x": rng.standard_normal((4, 6)),
                "gamma": rng.standard_normal(6)}
        dx, dgamma = _analytic_grad(g, feed, ["x", "gamma"])
        np.testing.assert_allclose(dx, _numeric_grad(g, feed, "x"), atol=1e-7)
        np.testing.assert_allclose(dgamma, _numeric_grad(g, feed, "gamma"), atol=1e-7)

    def test_multi_axis_normalization(self):
        g = Graph("rmsnorm2")
        x = g.input("x", f64[2, 3, 4])
        gamma = g.input("gamma", f64[3, 4])
        g.output(g.rmsnorm(x, gamma, axes=(-2, -1), eps=1e-6), "y")
        rng = np.random.default_rng(4)
        feed = {"x": rng.standard_normal((2, 3, 4)),
                "gamma": rng.standard_normal((3, 4))}
        want = (feed["x"] / np.sqrt(np.mean(feed["x"] ** 2, (-2, -1), keepdims=True) + 1e-6)
                * feed["gamma"])
        np.testing.assert_allclose(_run(g, feed)["y"], want, rtol=1e-12)


class TestAvgPool(unittest.TestCase):
    def test_forward_matches_explicit_average(self):
        g = Graph("avgpool")
        x = g.input("x", f64[2, 3, 6, 6])
        g.output(g.avgpool2d(x, kernel=(3, 3), stride=(2, 2), padding=(1, 1)), "y")
        rng = np.random.default_rng(5)
        xs = rng.standard_normal((2, 3, 6, 6))
        got = _run(g, {"x": xs})["y"]

        pad = np.pad(xs, ((0, 0), (0, 0), (1, 1), (1, 1)))
        want = np.zeros_like(got)
        for i in range(got.shape[2]):
            for j in range(got.shape[3]):
                want[:, :, i, j] = pad[:, :, 2 * i:2 * i + 3, 2 * j:2 * j + 3].mean(axis=(2, 3))
        np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_count_include_pad_false_matches_valid_counts(self):
        """分母是窗口与输入的重叠面积：角落 4 个点、边上 6 个、内部 9 个。"""
        g = Graph("avgpool_valid")
        x = g.input("x", f64[1, 2, 6, 6])
        g.output(
            g.avgpool2d(
                x, kernel=3, stride=1, padding=1, count_include_pad=False
            ),
            "y",
        )
        rng = np.random.default_rng(9)
        xs = rng.standard_normal((1, 2, 6, 6))
        got = _run(g, {"x": xs})["y"]
        want = np.zeros_like(got)
        for i in range(6):
            for j in range(6):
                r0, r1 = max(0, i - 1), min(6, i + 2)
                c0, c1 = max(0, j - 1), min(6, j + 2)
                want[:, :, i, j] = xs[:, :, r0:r1, c0:c1].mean(axis=(2, 3))
        np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_ceil_mode_output_shape(self):
        """8 的输入、3 的核、2 的步长：(8-3)/2 不整除，ceil 给 4、floor 给 3。"""
        g = Graph("avgpool_ceil")
        x = g.input("x", f64[1, 1, 8, 8])
        y = g.avgpool2d(x, kernel=3, stride=2, ceil_mode=True)
        g.output(y, "y")
        self.assertEqual(y.type, f64[1, 1, 4, 4])

    def test_ceil_mode_drops_window_starting_outside(self):
        """7 的输入、2 的核、4 的步长：ceil 先给 3 格，但最后一格起点 8 越界，去掉。"""
        g = Graph("avgpool_ceil_trim")
        x = g.input("x", f64[1, 1, 7, 7])
        y = g.avgpool2d(x, kernel=2, stride=4, ceil_mode=True)
        g.output(y, "y")
        self.assertEqual(y.type, f64[1, 1, 2, 2])

    def test_ceil_mode_rejects_symbolic(self):
        """ceil 的起点修正依赖具体 H/W，符号维上无法表达：显式报错。"""
        g = Graph("avgpool_sym")
        x = g.input("x", f64["B", 1, "H", "W"])
        with self.assertRaises(ValueError):
            g.avgpool2d(x, kernel=3, stride=2, ceil_mode=True)

    def test_ceil_mode_divisor_clips_at_padded_input(self):
        """ceil 的最后一格越过 padded 输入，那几格**不进分母**（torch 口径）。

        8x8 / k3 / s2 → 4x4 输出；最后一格窗口起点 (6,6) 只覆盖 2x2。按
        "固定除以 9" 会得到 4/9 的值，PyTorch 的分母是 4——这条差异在
        ``F.avg_pool2d(..., ceil_mode=True)`` 上会直接表现为 2.25 倍偏差。
        """
        g = Graph("avgpool_ceil_div")
        x = g.input("x", f64[1, 1, 8, 8])
        g.output(g.avgpool2d(x, kernel=3, stride=2, ceil_mode=True), "y")
        xs = np.arange(64, dtype=np.float64).reshape(1, 1, 8, 8) + 1.0
        got = _run(g, {"x": xs})["y"]
        self.assertEqual(got.shape, (1, 1, 4, 4))
        np.testing.assert_allclose(got[0, 0, -1, -1], xs[0, 0, 6:, 6:].mean())
        np.testing.assert_allclose(got[0, 0, 0, 0], xs[0, 0, :3, :3].mean())
        # padding 的零照旧计入分母：4x4 输入、k3、s1、p1 的角落窗口只有 4 个
        # 真实元素，分母仍是 9（这是 count_include_pad=True 与 False 的分界）
        g2 = Graph("avgpool_pad_div")
        x2 = g2.input("x", f64[1, 1, 4, 4])
        g2.output(g2.avgpool2d(x2, kernel=3, stride=1, padding=1), "y")
        got2 = _run(g2, {"x": np.ones((1, 1, 4, 4))})["y"]
        np.testing.assert_allclose(got2[0, 0, 0, 0], 4.0 / 9.0)

    def test_gradient_matches_numeric_with_ceil_mode(self):
        g = Graph("avgpool_ceil_bwd")
        x = g.input("x", f64[1, 1, 5, 5])
        g.output(g.avgpool2d(x, kernel=3, stride=2, ceil_mode=True), "y")
        rng = np.random.default_rng(7)
        feed = {"x": rng.standard_normal((1, 1, 5, 5))}
        (dx,) = _analytic_grad(g, feed, ["x"])
        np.testing.assert_allclose(dx, _numeric_grad(g, feed, "x"), atol=1e-8)

    def test_gradient_matches_numeric(self):
        g = Graph("avgpool")
        x = g.input("x", f64[1, 2, 4, 4])
        g.output(g.avgpool2d(x, kernel=(2, 2), stride=(2, 2)), "y")
        rng = np.random.default_rng(6)
        feed = {"x": rng.standard_normal((1, 2, 4, 4))}
        (dx,) = _analytic_grad(g, feed, ["x"])
        np.testing.assert_allclose(dx, _numeric_grad(g, feed, "x"), atol=1e-8)
        # 不重叠的 2x2 池化：每个窗口的 4 个输入各分到 dy/4，所以整幅图的梯度和
        # 等于 dy 的总和（种子里全是 1，即输出元素个数 4*4 / 4 = 4）
        np.testing.assert_allclose(dx.sum(axis=(2, 3)), np.full((1, 2), 4.0), rtol=1e-12)


class TestMaxPoolIndices(unittest.TestCase):
    """``maxpool2d_indices`` 是 PyTorch ``return_indices`` 的 IR 形态。

    它与 ``maxpool2d`` / ``maxpool2d_backward`` 共用一套定位规则，所以并列
    最大值必须落在同一个格子——否则"前向取得的值"和"位置指出去的格子"会
    在边界情形下对不上。
    """

    def test_indices_point_at_window_maximum(self):
        g = Graph("idx")
        x = g.input("x", f64[1, 1, 4, 4])
        g.output(g.maxpool2d_indices(x, kernel=2, stride=2), "y")
        xs = np.arange(16, dtype=np.float64).reshape(1, 1, 4, 4)
        got = _run(g, {"x": xs})["y"]
        self.assertEqual(got.dtype, np.int32)
        # 每个 2x2 窗口的最大值在右下：平面内下标 5 / 7 / 13 / 15。
        np.testing.assert_array_equal(
            got, np.array([[[[5, 7], [13, 15]]]], dtype=np.int32)
        )

    def test_ties_pick_first_in_row_major(self):
        g = Graph("idx_ties")
        x = g.input("x", f64[1, 1, 4, 4])
        g.output(g.maxpool2d_indices(x, kernel=2, stride=2), "y")
        got = _run(g, {"x": np.ones((1, 1, 4, 4))})["y"]
        np.testing.assert_array_equal(
            got, np.array([[[[0, 2], [8, 10]]]], dtype=np.int32)
        )

    def test_padding_excluded_from_window(self):
        g = Graph("idx_pad")
        x = g.input("x", f64[1, 1, 3, 3])
        g.output(g.maxpool2d_indices(x, kernel=3, stride=1, padding=1), "y")
        xs = np.arange(9, dtype=np.float64).reshape(1, 1, 3, 3)
        got = _run(g, {"x": xs})["y"]
        # 左上角窗口只覆盖 (0,0)/(0,1)/(1,0)/(1,1)，最大值是 4。
        self.assertEqual(int(got[0, 0, 0, 0]), 4)

    def test_ceil_mode_shape(self):
        g = Graph("idx_ceil")
        x = g.input("x", f64[1, 1, 8, 8])
        y = g.maxpool2d_indices(x, kernel=3, stride=2, ceil_mode=True)
        g.output(y, "y")
        self.assertEqual(y.type.shape, (1, 1, 4, 4))


class TestGroupedConv(unittest.TestCase):
    """分组卷积只改切片、不改算法：期望值用逐输出格的朴素循环独立算。

    如果两边都写成"逐组 einsum 再拼接"，测试只是在复核同一段思路；
    这里刻意退回到最笨的六层循环，让分组边界写错时一定对不上。
    """

    @staticmethod
    def _naive_conv(x, w, stride=1, padding=1):
        n, c, h, _ = x.shape
        o, cg, kh, kw = w.shape
        groups = c // cg
        og = o // groups
        xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
        ho = (h + 2 * padding - kh) // stride + 1
        wo = ho
        want = np.zeros((n, o, ho, wo), dtype=np.float64)
        for ni in range(n):
            for oi in range(o):
                base = (oi // og) * cg
                for i in range(ho):
                    for j in range(wo):
                        total = 0.0
                        for ci in range(cg):
                            for ki in range(kh):
                                for kj in range(kw):
                                    total += (
                                        xp[ni, base + ci, i * stride + ki, j * stride + kj]
                                        * w[oi, ci, ki, kj]
                                    )
                        want[ni, oi, i, j] = total
        return want

    def test_grouped_matches_naive_loop(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal((1, 4, 5, 5))
        w = rng.standard_normal((6, 2, 3, 3))

        g = Graph("grouped_conv")
        xv = g.input("x", f64[1, 4, 5, 5])
        wv = g.input("w", f64[6, 2, 3, 3])
        g.output(g.conv2d(xv, wv, padding=(1, 1), groups=2), "y")

        got = _run(g, {"x": x, "w": w})["y"]
        np.testing.assert_allclose(got, self._naive_conv(x, w), rtol=1e-12)

    def test_depthwise_does_not_mix_channels(self):
        """groups==C==O 时每个通道独立：1x1 核退化成逐通道标量乘。"""
        x = np.arange(1, 13, dtype=np.float64).reshape(1, 3, 2, 2)
        w = np.array([[[[2.0]]], [[[3.0]]], [[[5.0]]]], dtype=np.float64)

        g = Graph("depthwise")
        xv = g.input("x", f64[1, 3, 2, 2])
        wv = g.input("w", f64[3, 1, 1, 1])
        g.output(g.conv2d(xv, wv, groups=3), "y")

        got = _run(g, {"x": x, "w": w})["y"]
        want = x * np.array([2.0, 3.0, 5.0]).reshape(1, 3, 1, 1)
        np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_gradients_match_numeric(self):
        g = Graph("grouped_conv_grad")
        x = g.input("x", f64[1, 4, 4, 4])
        w = g.input("w", f64[2, 2, 3, 3])
        g.output(g.conv2d(x, w, padding=(1, 1), groups=2), "y")

        rng = np.random.default_rng(12)
        feed = {
            "x": rng.standard_normal((1, 4, 4, 4)),
            "w": rng.standard_normal((2, 2, 3, 3)),
        }
        dx, dw = _analytic_grad(g, feed, ["x", "w"])
        np.testing.assert_allclose(dx, _numeric_grad(g, feed, "x"), atol=1e-8)
        np.testing.assert_allclose(dw, _numeric_grad(g, feed, "w"), atol=1e-8)

    def test_invalid_groups_rejected_at_build_time(self):
        """通道不能被 groups 整除时构图就失败，不留到执行期。"""
        g = Graph("bad_groups")
        x = g.input("x", f32[1, 3, 4, 4])
        w = g.input("w", f32[4, 3, 1, 1])
        with self.assertRaises(ValueError):
            g.conv2d(x, w, groups=2)

        g2 = Graph("bad_weight_channels")
        x2 = g2.input("x", f32[1, 4, 4, 4])
        w2 = g2.input("w", f32[4, 4, 1, 1])
        with self.assertRaises(ValueError):
            g2.conv2d(x2, w2, groups=2)


class TestAdaptiveAvgPool(unittest.TestCase):
    @staticmethod
    def _windows(out_size, in_size):
        return [
            (i * in_size // out_size, ((i + 1) * in_size + out_size - 1) // out_size)
            for i in range(out_size)
        ]

    def test_windows_follow_floor_ceil(self):
        """5/3 与 4/2 不整除：窗口端点必须与 PyTorch 的 floor/ceil 规则一致。"""
        rng = np.random.default_rng(21)
        x = rng.standard_normal((1, 2, 5, 4))

        g = Graph("adaptive")
        xv = g.input("x", f64[1, 2, 5, 4])
        g.output(g.adaptive_avg_pool2d(xv, output_size=(3, 2)), "y")
        got = _run(g, {"x": x})["y"]

        want = np.zeros((1, 2, 3, 2), dtype=np.float64)
        for i, (h0, h1) in enumerate(self._windows(3, 5)):
            for j, (w0, w1) in enumerate(self._windows(2, 4)):
                want[:, :, i, j] = x[:, :, h0:h1, w0:w1].mean(axis=(2, 3))
        np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_global_pool_is_whole_map_mean(self):
        rng = np.random.default_rng(22)
        x = rng.standard_normal((2, 3, 4, 7))

        g = Graph("global_pool")
        xv = g.input("x", f64[2, 3, 4, 7])
        g.output(g.adaptive_avg_pool2d(xv, output_size=(1, 1)), "y")
        got = _run(g, {"x": x})["y"]

        self.assertEqual(got.shape, (2, 3, 1, 1))
        np.testing.assert_allclose(got[:, :, 0, 0], x.mean(axis=(2, 3)), rtol=1e-12)

    def test_int_output_size_means_square(self):
        rng = np.random.default_rng(23)
        x = rng.standard_normal((1, 1, 6, 6))

        g = Graph("square_pool")
        xv = g.input("x", f64[1, 1, 6, 6])
        g.output(g.adaptive_avg_pool2d(xv, output_size=2), "y")
        got = _run(g, {"x": x})["y"]

        self.assertEqual(got.shape, (1, 1, 2, 2))
        want = np.array(
            [[[[x[:, :, 0:3, 0:3].mean(), x[:, :, 0:3, 3:6].mean()],
               [x[:, :, 3:6, 0:3].mean(), x[:, :, 3:6, 3:6].mean()]]]]
        )
        np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_gradient_accumulates_overlapping_windows(self):
        """3 -> 2 的窗口 [0:2] 与 [1:3] 重叠，反向必须累加而不是覆盖。"""
        g = Graph("adaptive_grad")
        x = g.input("x", f64[1, 1, 3, 3])
        g.output(g.adaptive_avg_pool2d(x, output_size=(2, 2)), "y")

        rng = np.random.default_rng(24)
        feed = {"x": rng.standard_normal((1, 1, 3, 3))}
        (dx,) = _analytic_grad(g, feed, ["x"])
        np.testing.assert_allclose(dx, _numeric_grad(g, feed, "x"), atol=1e-8)

    def test_invalid_output_size_rejected(self):
        for size in (0, (0, 2), (1, 2, 3), 2.5):
            with self.subTest(size=size):
                g = Graph("bad_adaptive")
                x = g.input("x", f32[1, 1, 4, 4])
                with self.assertRaises(ValueError):
                    g.adaptive_avg_pool2d(x, output_size=size)


class TestConcat(unittest.TestCase):
    def test_forward_and_gradient(self):
        g = Graph("concat")
        a = g.input("a", f64[2, 3])
        b = g.input("b", f64[2, 5])
        g.output(g.concat(a, b, axis=1), "y")
        rng = np.random.default_rng(7)
        feed = {"a": rng.standard_normal((2, 3)), "b": rng.standard_normal((2, 5))}
        got = _run(g, feed)["y"]
        np.testing.assert_array_equal(got, np.concatenate([feed["a"], feed["b"]], axis=1))

        da, db = _analytic_grad(g, feed, ["a", "b"])
        np.testing.assert_allclose(da, _numeric_grad(g, feed, "a"), atol=1e-8)
        np.testing.assert_allclose(db, _numeric_grad(g, feed, "b"), atol=1e-8)

    def test_symbolic_non_cat_dims_are_allowed(self):
        g = Graph("concat_sym")
        a = g.input("a", f64["B", 3])
        b = g.input("b", f64["B", 5])
        g.output(g.concat(a, b, axis=1), "y")
        rng = np.random.default_rng(8)
        got = _run(g, {"a": rng.standard_normal((4, 3)), "b": rng.standard_normal((4, 5))})["y"]
        self.assertEqual(got.shape, (4, 8))

    def test_symbolic_cat_dim_is_rejected(self):
        g = Graph("concat_bad")
        a = g.input("a", f64[2, "S"])
        b = g.input("b", f64[2, "S"])
        with self.assertRaises(ValueError):
            g.concat(a, b, axis=1)

    def test_mismatched_non_cat_dims_are_rejected(self):
        g = Graph("concat_bad2")
        a = g.input("a", f64[2, 3])
        b = g.input("b", f64[3, 3])
        with self.assertRaises(ValueError):
            g.concat(a, b, axis=1)


class TestEmbedding(unittest.TestCase):
    def test_forward_matches_table_lookup(self):
        g = Graph("emb")
        table = g.input("table", f64[6, 3])
        ids = g.input("ids", i32[2, 4])
        g.output(g.embedding(table, ids), "y")
        rng = np.random.default_rng(9)
        feed = {"table": rng.standard_normal((6, 3)),
                "ids": np.array([[0, 1, 1, 5], [3, 3, 2, 0]], dtype=np.int32)}
        got = _run(g, feed)["y"]
        np.testing.assert_array_equal(got, feed["table"][feed["ids"]])
        self.assertEqual(got.shape, (2, 4, 3))

    def test_backward_accumulates_repeated_ids(self):
        g = Graph("emb")
        table = g.input("table", f64[6, 3])
        ids = g.input("ids", i32[2, 4])
        g.output(g.embedding(table, ids), "y")
        rng = np.random.default_rng(10)
        feed = {"table": rng.standard_normal((6, 3)),
                "ids": np.array([[1, 1, 1, 3], [3, 2, 1, 1]], dtype=np.int32)}

        dtable, = _analytic_grad(g, feed, ["table"])
        want = np.zeros((6, 3))
        np.add.at(want, feed["ids"], np.ones((2, 4, 3)))
        np.testing.assert_allclose(dtable, want, atol=1e-12)
        np.testing.assert_allclose(dtable, _numeric_grad(g, feed, "table"), atol=1e-8)

    def test_float_ids_are_rejected(self):
        g = Graph("emb_bad")
        table = g.input("table", f64[6, 3])
        ids = g.input("ids", f64[2, 4])
        with self.assertRaises(TypeError):
            g.embedding(table, ids)

    def test_out_of_range_ids_are_rejected(self):
        """越界下标是"图合法、数据非法"的错误：只能在执行期报。

        正向越界 numpy 本来就会抛 IndexError，负下标却会静默回绕到倒数几行——
        那是一种"看起来算完了"的错误结果，所以参考语义里统一显式检查。
        """
        g = Graph("emb_oob")
        table = g.input("table", f64[6, 3])
        ids = g.input("ids", i32[2])
        g.output(g.embedding(table, ids), "y")
        base = np.zeros((6, 3))
        for bad in ([0, 6], [-1, 2]):
            with self.subTest(ids=bad):
                with self.assertRaises(ValueError):
                    _run(g, {"table": base, "ids": np.asarray(bad, dtype=np.int32)})

    def test_backward_rejects_out_of_range_ids(self):
        """反向的 ``np.add.at`` 同样会回绕：负下标会把梯度累加到最后几行。"""
        g = Graph("emb_bwd_oob")
        table = g.input("table", f64[6, 3])
        ids = g.input("ids", i32[2])
        g.output(g.embedding(table, ids), "y")
        feed = {
            "table": np.zeros((6, 3)),
            "ids": np.array([-1, 2], dtype=np.int32),
        }
        with self.assertRaises(ValueError):
            _analytic_grad(g, feed, ["table"])


class TestGather(unittest.TestCase):
    """沿任意轴按下标取值。

    ``embedding`` 沿表的第一维取**整行**，输出形状是 ``ids.shape + table.shape[1:]``；
    ``table=[N, V]``、``ids=[N]`` 时它给 ``[N, N]``，不是逐样本收集。交叉熵取
    label logit 需要的是这里的一般形态。
    """

    def test_forward_last_axis_matches_take_along_axis(self):
        g = Graph("gather")
        x = g.input("x", f64[3, 6, 4])
        idx = g.input("idx", i32[3, 6, 2])
        g.output(g.add_node("gather", [x, idx], {"dim": -1}), "y")
        rng = np.random.default_rng(31)
        feed = {"x": rng.standard_normal((3, 6, 4)),
                "idx": rng.integers(0, 4, (3, 6, 2), dtype=np.int32)}
        got = _run(g, feed)["y"]
        want = np.take_along_axis(feed["x"], feed["idx"].astype(np.int64), axis=-1)
        np.testing.assert_array_equal(got, want)
        self.assertEqual(got.shape, (3, 6, 2))

    def test_forward_middle_axis(self):
        """非末维：inner > 1，偏移必须按 (outer, dim, inner) 三轴算。"""
        g = Graph("gather_mid")
        x = g.input("x", f64[3, 6, 4])
        idx = g.input("idx", i32[3, 2, 4])
        g.output(g.add_node("gather", [x, idx], {"dim": 1}), "y")
        rng = np.random.default_rng(32)
        feed = {"x": rng.standard_normal((3, 6, 4)),
                "idx": rng.integers(0, 6, (3, 2, 4), dtype=np.int32)}
        got = _run(g, feed)["y"]
        want = np.take_along_axis(feed["x"], feed["idx"].astype(np.int64), axis=1)
        np.testing.assert_array_equal(got, want)
        self.assertEqual(got.shape, (3, 2, 4))

    def test_int8_indices(self):
        from aetherflow import i8

        g = Graph("gather_i8")
        x = g.input("x", f64[4, 5])
        idx = g.input("idx", i8[4, 3])
        g.output(g.add_node("gather", [x, idx], {"dim": -1}), "y")
        rng = np.random.default_rng(33)
        feed = {"x": rng.standard_normal((4, 5)),
                "idx": rng.integers(0, 5, (4, 3), dtype=np.int8)}
        got = _run(g, feed)["y"]
        want = np.take_along_axis(feed["x"], feed["idx"].astype(np.int64), axis=-1)
        np.testing.assert_array_equal(got, want)

    def test_backward_accumulates_repeated_indices(self):
        g = Graph("gather_bwd")
        x = g.input("x", f64[3, 6, 4])
        idx = g.input("idx", i32[3, 2, 4])
        g.output(g.add_node("gather", [x, idx], {"dim": 1}), "y")
        rng = np.random.default_rng(34)
        feed = {"x": rng.standard_normal((3, 6, 4)),
                "idx": np.array([[[1, 1, 1, 1], [1, 1, 1, 1]]] * 3, dtype=np.int32)}

        dtable, = _analytic_grad(g, feed, ["x"])
        want = np.zeros((3, 6, 4))
        np.add.at(
            want,
            (np.arange(3)[:, None, None], feed["idx"].astype(np.int64),
             np.arange(4)[None, None, :]),
            np.ones((3, 2, 4)),
        )
        np.testing.assert_allclose(dtable, want, atol=1e-12)
        np.testing.assert_allclose(dtable, _numeric_grad(g, feed, "x"), atol=1e-8)

    def test_backward_of_the_scatter_add_is_gather(self):
        """``gather_backward`` 的 VJP：对 dy 的梯度是按同一下标 gather 回来。

        MSM 的记忆写入是 ``scatter_add(1, idx_w, outer)``，训练要让梯度穿过
        这一步回到 ``outer``，所以没有这条规则记忆就写不进可训练图。验收形状
        照工单：``x_shape=(4, 8, 2, 3, 3)``、``idx=(4, 5, 2, 3, 3)``、``dim=1``。
        """
        g = Graph("gather_backward_vjp")
        dy = g.input("g", f64[4, 5, 2, 3, 3])
        idx = g.input("idx", i32[4, 5, 2, 3, 3])
        g.output(
            g.add_node(
                "gather_backward",
                [dy, idx],
                {"x_shape": [4, 8, 2, 3, 3], "dim": 1},
            ),
            "y",
        )
        rng = np.random.default_rng(35)
        feed = {
            "g": rng.standard_normal((4, 5, 2, 3, 3)),
            "idx": rng.integers(0, 8, (4, 5, 2, 3, 3), dtype=np.int32),
        }
        seed = rng.standard_normal((4, 8, 2, 3, 3))
        bwd = backward(g, wrt=[g.find("g")])
        got = _run(bwd, {**feed, "dy": seed})["dg"]
        want = np.take_along_axis(seed, feed["idx"].astype(np.int64), axis=1)
        np.testing.assert_allclose(got, want, atol=1e-12)

        # 加权有限差分：对 sum(seed * y) 逐点扰动 dy，核对的是同一套下标路由。
        # 只对输出求和会退化成"每个 dy 恰好落一次"，全 1 梯度看不出下标错位。
        eps = 1e-6
        flat = feed["g"].reshape(-1)
        numeric = np.zeros(flat.size)
        for i in range(flat.size):
            orig = float(flat[i])
            flat[i] = orig + eps
            hi = float(np.sum(seed * _run(g, feed)["y"]))
            flat[i] = orig - eps
            lo = float(np.sum(seed * _run(g, feed)["y"]))
            numeric[i] = (hi - lo) / (2 * eps)
            flat[i] = orig
        np.testing.assert_allclose(got, numeric.reshape(got.shape), atol=1e-7)

    def test_out_of_range_indices_are_rejected(self):
        g = Graph("gather_oob")
        x = g.input("x", f64[2, 4])
        idx = g.input("idx", i32[2, 2])
        g.output(g.add_node("gather", [x, idx], {"dim": -1}), "y")
        for bad in ([0, 4], [-1, 2]):
            with self.subTest(idx=bad):
                with self.assertRaises(ValueError):
                    _run(g, {"x": np.zeros((2, 4)),
                             "idx": np.asarray([bad, [1, 2]], dtype=np.int32)})

    def test_shape_mismatch_is_rejected_at_graph_time(self):
        """除 dim 外每一维必须相等；不等时不能在构图期默默广播。"""
        g = Graph("gather_bad")
        x = g.input("x", f64[3, 6, 4])
        idx = g.input("idx", i32[3, 6, 2])
        with self.assertRaises(ValueError):
            g.add_node("gather", [x, idx], {"dim": 1})

    def test_float_indices_are_rejected(self):
        g = Graph("gather_bad_idx")
        x = g.input("x", f64[3, 6])
        idx = g.input("idx", f64[3, 2])
        with self.assertRaises(TypeError):
            g.add_node("gather", [x, idx], {"dim": -1})


class TestCrossEntropy(unittest.TestCase):
    """fused 交叉熵：语义是 ``logsumexp(logits) - logits[target]``。"""

    @staticmethod
    def _softmax(x):
        m = np.max(x, axis=-1, keepdims=True)
        e = np.exp(x - m)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _graph(self, shape, dtype=f64):
        g = Graph("ce")
        logits = g.input("logits", dtype[shape])
        target = g.input("target", i32[shape[:-1]])
        g.output(g.add_node("cross_entropy", [logits, target]), "loss")
        return g

    def test_forward_matches_negative_log_softmax(self):
        shape = (4, 7)
        g = self._graph(shape)
        rng = np.random.default_rng(41)
        feed = {"logits": rng.standard_normal(shape) * 2.0,
                "target": rng.integers(0, shape[-1], shape[:-1], dtype=np.int32)}
        got = _run(g, feed)["loss"]
        want = -np.log(self._softmax(feed["logits"])[
            np.arange(shape[0]), feed["target"]])
        np.testing.assert_allclose(got, want, rtol=1e-12)
        self.assertEqual(got.shape, (4,))

    def test_forward_is_stable_for_large_logits(self):
        """1e4 的差值不能变成 inf/nan：这正是逐行减 max 的目的。"""
        g = self._graph((2, 3))
        feed = {"logits": np.array([[1e4, 0.0, -1e4], [-1e4, 0.0, 1e4]]),
                "target": np.array([0, 2], dtype=np.int32)}
        got = _run(g, feed)["loss"]
        self.assertTrue(np.all(np.isfinite(got)))
        np.testing.assert_allclose(got, [0.0, 0.0], atol=1e-12)

    def test_backward_matches_softmax_minus_onehot(self):
        shape = (3, 5)
        g = Graph("ce_bwd")
        logits = g.input("logits", f64[shape])
        target = g.input("target", i32[shape[:-1]])
        dloss = g.input("dloss", f64[shape[:-1]])
        g.output(g.add_node("cross_entropy_backward", [logits, target, dloss]), "dlogits")
        rng = np.random.default_rng(42)
        feed = {"logits": rng.standard_normal(shape) * 2.0,
                "target": rng.integers(0, shape[-1], shape[:-1], dtype=np.int32),
                "dloss": rng.standard_normal(shape[:-1])}
        got = _run(g, feed)["dlogits"]
        onehot = np.zeros(shape)
        onehot[np.arange(shape[0]), feed["target"]] = 1.0
        want = (self._softmax(feed["logits"]) - onehot) * feed["dloss"][:, None]
        np.testing.assert_allclose(got, want, atol=1e-12)

    def test_autodiff_matches_numeric_gradient(self):
        shape = (3, 4)
        g = self._graph(shape)
        rng = np.random.default_rng(43)
        feed = {"logits": rng.standard_normal(shape) * 2.0,
                "target": rng.integers(0, shape[-1], shape[:-1], dtype=np.int32)}
        dlogits, = _analytic_grad(g, feed, ["logits"])
        np.testing.assert_allclose(dlogits, _numeric_grad(g, feed, "logits"), atol=1e-8)
        # 每行梯度之和为 0：softmax 的雅可比行和为 0，减去 onehot 后整行和也是 0
        np.testing.assert_allclose(np.sum(dlogits, axis=-1), 0.0, atol=1e-12)

    def test_out_of_range_target_is_rejected(self):
        g = self._graph((2, 4))
        for bad in ([4, 0], [-1, 2]):
            with self.subTest(target=bad):
                with self.assertRaises(ValueError):
                    _run(g, {"logits": np.zeros((2, 4)),
                             "target": np.asarray(bad, dtype=np.int32)})

    def test_dloss_dtype_mismatch_is_rejected(self):
        g = Graph("ce_bad_dtype")
        logits = g.input("logits", f64[2, 3])
        target = g.input("target", i32[2])
        dloss = g.input("dloss", f32[2])
        with self.assertRaises(TypeError):
            g.add_node("cross_entropy_backward", [logits, target, dloss])


class TestDivisionSemantics(unittest.TestCase):
    """除零的两种语义必须分开：浮点按 IEEE，整数显式拒绝。"""

    def _graph(self, dtype):
        g = Graph("div")
        a = g.input("a", dtype[2])
        b = g.input("b", dtype[2])
        g.output(g.add_node("div", [a, b]), "y")
        return g

    def test_float_division_by_zero_follows_ieee(self):
        got = _run(self._graph(f32), {"a": np.array([1.0, -1.0], np.float32),
                                      "b": np.zeros(2, np.float32)})["y"]
        self.assertTrue(np.isinf(got).all())
        self.assertEqual(got.tolist(), [np.inf, -np.inf])

    def test_integer_division_by_zero_is_rejected(self):
        """整数没有 inf：numpy 会先升到 float 再落回 i32，产物是 INT_MIN 垃圾值。"""
        with self.assertRaises(ValueError):
            _run(self._graph(i32), {"a": np.array([4, 6], np.int32),
                                    "b": np.array([2, 0], np.int32)})

    def test_integer_division_is_truncating(self):
        got = _run(self._graph(i32), {"a": np.array([7, -7], np.int32),
                                      "b": np.array([2, 2], np.int32)})["y"]
        self.assertEqual(got.tolist(), [3, -3])


class TestDropoutMask(unittest.TestCase):
    """随机算子的契约：seed 写进 attrs 之后，它其实是纯函数。

    每一条都做逐位断言而不是"统计上接近"——随机性不是放松校验的理由，
    反而因为没有外部参照，更需要把"同 seed 同结果""只依赖扁平索引"
    这类不变量钉死。
    """

    def _build(self, shape=(40, 60), p=0.25, seed=20240614, dtype=f64):
        g = Graph("drop")
        x = g.input("x", dtype[shape])
        g.output(g.dropout_mask(x, p=p, seed=seed), "y")
        return g

    def _feed(self, shape, dtype=np.float64):
        return {"x": np.random.default_rng(1).standard_normal(shape).astype(dtype)}

    def test_mask_values_are_zero_or_scale(self):
        p = 0.25
        y = _run(self._build(shape=(400, 500), p=p), self._feed((400, 500)))["y"]
        scale = float(np.float32(1.0 / (1.0 - p)))
        self.assertEqual(set(np.unique(y).tolist()), {0.0, scale})

    def test_drop_rate_is_close_to_p(self):
        # 200000 个元素下标准差约 0.001，0.01 的窗口是 10σ，不会偶发失败
        p = 0.25
        y = _run(self._build(shape=(400, 500), p=p), self._feed((400, 500)))["y"]
        self.assertAlmostEqual(float(np.mean(y == 0.0)), p, delta=0.01)

    def test_same_seed_is_bitwise_stable(self):
        g = self._build(shape=(8, 9))
        feed = self._feed((8, 9))
        np.testing.assert_array_equal(_run(g, feed)["y"], _run(g, feed)["y"])

    def test_seed_changes_the_mask(self):
        shape = (32, 32)
        feed = self._feed(shape)
        a = _run(self._build(shape=shape, seed=1), feed)["y"]
        b = _run(self._build(shape=shape, seed=2), feed)["y"]
        self.assertFalse(np.array_equal(a, b))

    def test_x_values_do_not_affect_the_mask(self):
        """x 只提供形状与 dtype：换掉数值，掩码必须逐位不变。"""
        shape = (16, 5)
        g = self._build(shape=shape)
        a = _run(g, {"x": np.zeros(shape)})["y"]
        b = _run(g, {"x": np.full(shape, 7.0)})["y"]
        np.testing.assert_array_equal(a, b)

    def test_mask_depends_on_flat_index_only(self):
        """元素数相同、形状不同的两张图，掩码序列必须一致。

        内核把扁平索引当计数器；如果哪天改成按多维下标生成，这条会立刻
        失败，而不是等到与某个后端对拍时才发现。
        """
        a = _run(self._build(shape=(3, 8)), {"x": np.zeros((3, 8))})["y"].reshape(-1)
        b = _run(self._build(shape=(24,)), {"x": np.zeros(24)})["y"].reshape(-1)
        np.testing.assert_array_equal(a, b)

    def test_gradient_is_the_mask(self):
        """``y = x * mask``：dx 等于 mask，dropout 那条边不额外贡献梯度。"""
        g = Graph("drop_train")
        x = g.input("x", f64[4, 5])
        mask = g.dropout_mask(x, p=0.4, seed=99)
        g.output(g.mul(x, mask), "y")
        feed = {"x": np.arange(20, dtype=np.float64).reshape(4, 5)}

        dx, = _analytic_grad(g, feed, ["x"])
        expected = _run(self._build(shape=(4, 5), p=0.4, seed=99), feed)["y"]
        np.testing.assert_allclose(dx, expected, atol=1e-12)
        np.testing.assert_allclose(dx, _numeric_grad(g, feed, "x"), atol=1e-8)

    def test_symbolic_batch_dim_is_allowed(self):
        """形状来自输入而不是 attrs，所以符号 batch 维也能走。"""
        g = Graph("sym")
        x = g.input("x", f32["B", 8])
        self.assertEqual(g.dropout_mask(x, p=0.5, seed=1).type, f32["B", 8])

    def test_p_one_is_rejected(self):
        g = Graph("bad")
        x = g.input("x", f32[2, 2])
        with self.assertRaises(ValueError):
            g.dropout_mask(x, p=1.0, seed=0)

    def test_negative_p_is_rejected(self):
        g = Graph("bad")
        x = g.input("x", f32[2, 2])
        with self.assertRaises(ValueError):
            g.dropout_mask(x, p=-0.1, seed=0)

    # -- 运行期 key（AF-20）--------------------------------------------

    def _keyed(self, shape=(8, 9), p=0.3, offset=0, dtype=f64):
        g = Graph("drop_keyed")
        x = g.input("x", dtype[shape])
        key = g.input("key", i32[1])
        g.output(g.dropout_mask(x, key, p=p, offset=offset), "y")
        return g

    def test_runtime_key_changes_the_mask(self):
        g = self._keyed()
        x = np.zeros((8, 9), dtype=np.float64)
        a = _run(g, {"x": x, "key": np.array([1], np.int32)})["y"]
        b = _run(g, {"x": x, "key": np.array([2], np.int32)})["y"]
        self.assertFalse(np.array_equal(a, b))

    def test_same_runtime_key_is_bitwise_stable(self):
        g = self._keyed()
        feed = {"x": np.zeros((8, 9)), "key": np.array([41], np.int32)}
        np.testing.assert_array_equal(_run(g, feed)["y"], _run(g, feed)["y"])

    def test_offset_separates_sites_sharing_one_key(self):
        """同一 key、不同 offset 必须等价于两个不同的常量 seed。"""
        shape = (16, 7)
        x = np.zeros(shape, dtype=np.float64)
        g = self._keyed(shape=shape, offset=5)
        got = _run(g, {"x": x, "key": np.array([7], np.int32)})["y"]
        expected = _run(self._build(shape=shape, p=0.3, seed=12), {"x": x})["y"]
        np.testing.assert_array_equal(got, expected)

    def test_key_must_be_i32_scalar(self):
        g = Graph("bad_key")
        x = g.input("x", f32[2, 2])
        bad_dtype = g.input("k", f32[1])
        with self.assertRaises(ValueError):
            g.dropout_mask(x, bad_dtype, p=0.5)
        g2 = Graph("bad_key2")
        x2 = g2.input("x", f32[2, 2])
        bad_shape = g2.input("k", i32[2])
        with self.assertRaises(ValueError):
            g2.dropout_mask(x2, bad_shape, p=0.5)


class TestBatchNorm(unittest.TestCase):
    """BN 的语义只有一句话：沿除通道轴外的所有轴标准化，再仿射。

    前向与反向都独立对拍（numpy 公式 / 中心差分），不拿参考实现给自己打分。
    """

    def _graph(self, shape=(2, 3, 4, 4), axis=1, dtype=f64):
        g = Graph("bn")
        x = g.input("x", dtype[shape])
        gamma = g.input("gamma", dtype[shape[axis]])
        beta = g.input("beta", dtype[shape[axis]])
        g.output(g.batch_norm(x, gamma, beta, axis=axis, eps=1e-5), "y")
        return g

    def _feed(self, shape=(2, 3, 4, 4), axis=1):
        rng = np.random.default_rng(7)
        return {
            "x": rng.standard_normal(shape) * 2.0 + 1.0,
            "gamma": rng.standard_normal(shape[axis]),
            "beta": rng.standard_normal(shape[axis]),
        }

    def _numpy_bn(self, x, gamma, beta, axis, eps=1e-5):
        red = tuple(i for i in range(x.ndim) if i != axis)
        mean = np.mean(x, axis=red, keepdims=True)
        var = np.var(x, axis=red, keepdims=True)
        sh = [1] * x.ndim
        sh[axis] = -1
        return (x - mean) / np.sqrt(var + eps) * gamma.reshape(sh) + beta.reshape(sh)

    def test_matches_numpy_for_every_channel_axis(self):
        for shape, axis in (((2, 3, 4, 4), 1), ((3, 2, 4), 0), ((2, 4, 3), 2)):
            feed = self._feed(shape, axis)
            got = _run(self._graph(shape, axis), feed)["y"]
            want = self._numpy_bn(feed["x"], feed["gamma"], feed["beta"], axis)
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

    def test_normalized_output_has_zero_mean_unit_var(self):
        shape, axis = (4, 5, 3, 3), 1
        feed = self._feed(shape, axis)
        feed["gamma"] = np.ones_like(feed["gamma"])
        feed["beta"] = np.zeros_like(feed["beta"])
        y = _run(self._graph(shape, axis), feed)["y"]
        red = (0, 2, 3)
        np.testing.assert_allclose(np.mean(y, axis=red), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.var(y, axis=red), 1.0, rtol=1e-5)

    def test_gradients_match_numeric(self):
        shape, axis = (2, 3, 2, 2), 1
        feed = self._feed(shape, axis)
        g = self._graph(shape, axis)
        grads = _analytic_grad(g, feed, ["x", "gamma", "beta"])
        for name, got in zip(("x", "gamma", "beta"), grads):
            np.testing.assert_allclose(
                got, _numeric_grad(g, feed, name), rtol=1e-6, atol=1e-8
            )

    def test_stats_returns_mean_and_var(self):
        shape = (3, 4, 5)
        g = Graph("stats")
        x = g.input("x", f64[shape])
        g.output(g.batch_norm_stats(x, axis=0), "y")
        feed = {"x": np.random.default_rng(3).standard_normal(shape)}
        got = _run(g, feed)["y"]
        self.assertEqual(got.shape, (2, 3))
        np.testing.assert_allclose(got[0], feed["x"].mean(axis=(1, 2)), rtol=1e-12)
        np.testing.assert_allclose(got[1], feed["x"].var(axis=(1, 2)), rtol=1e-12)

    def test_stats_is_not_differentiable(self):
        """统计量不进反向：接进损失必须明确报错，而不是静默当成零梯度。"""
        g = Graph("stats")
        x = g.input("x", f64[2, 3])
        g.output(g.batch_norm_stats(x, axis=1), "y")
        with self.assertRaises(NoGradientError):
            backward(g)

    def test_gamma_length_mismatch_rejected(self):
        g = Graph("bad")
        x = g.input("x", f32[2, 3, 4, 4])
        gamma = g.input("gamma", f32[5])
        beta = g.input("beta", f32[3])
        with self.assertRaises(ValueError):
            g.batch_norm(x, gamma, beta, axis=1)

    def test_symbolic_batch_forward_but_no_backward(self):
        """形状来自输入，所以符号 batch 的前向可用；反向需要每通道元素数。"""
        g = Graph("sym")
        x = g.input("x", f32["B", 3, 4, 4])
        gamma = g.input("gamma", f32[3])
        beta = g.input("beta", f32[3])
        self.assertEqual(g.batch_norm(x, gamma, beta, axis=1).type, f32["B", 3, 4, 4])
        with self.assertRaises(NoGradientError):
            backward(g)


class TestCompare(unittest.TestCase):
    """比较算子：输出 bool，是掩码的唯一产生端。"""

    def _graph(self, op, sa, sb):
        g = Graph(op)
        a = g.input("a", f32[sa])
        b = g.input("b", f32[sb])
        g.output(g.add_node(op, [a, b]), "y")
        return g

    def test_matches_numpy_and_outputs_bool(self):
        rng = np.random.default_rng(3)
        av = np.round(rng.standard_normal((4, 6)) * 2).astype(np.float32)
        bv = np.round(rng.standard_normal((4, 6)) * 2).astype(np.float32)
        cases = {
            "eq": np.equal,
            "ne": np.not_equal,
            "lt": np.less,
            "le": np.less_equal,
            "gt": np.greater,
            "ge": np.greater_equal,
        }
        for op, fn in cases.items():
            with self.subTest(op=op):
                g = self._graph(op, (4, 6), (4, 6))
                out = _run(g, {"a": av, "b": bv})["y"]
                self.assertEqual(out.dtype, np.bool_)
                np.testing.assert_array_equal(out, fn(av, bv))

    def test_broadcast_matches_numpy(self):
        rng = np.random.default_rng(4)
        av = np.round(rng.standard_normal((2, 3, 4)) * 2).astype(np.float32)
        bv = np.round(rng.standard_normal((4,)) * 2).astype(np.float32)
        g = self._graph("gt", (2, 3, 4), (4,))
        out = _run(g, {"a": av, "b": bv})["y"]
        self.assertEqual(out.shape, (2, 3, 4))
        np.testing.assert_array_equal(out, av > bv)

    def test_bool_input_compare(self):
        """bool 张量之间也能比较：``ne(mask, mask)`` 是掩码异或的常见写法。"""
        from aetherflow import boolean

        g = Graph("mask")
        m = g.input("m", boolean[2, 3])
        g.output(g.add_node("ne", [m, m]), "y")
        self.assertEqual(g.outputs[0].type, boolean[2, 3])

    def test_arithmetic_on_bool_rejected(self):
        from aetherflow import boolean

        g = Graph("bad")
        a = g.input("a", boolean[2, 3])
        b = g.input("b", boolean[2, 3])
        with self.assertRaises(TypeError):
            g.add_node("add", [a, b])

    def test_compare_has_no_gradient(self):
        g = self._graph("eq", (2, 3), (2, 3))
        with self.assertRaises(NoGradientError):
            backward(g)


class TestLogical(unittest.TestCase):
    """逻辑算子：bool 进 bool 出，是掩码的组合端（5.330）。"""

    def test_and_or_match_numpy(self):
        rng = np.random.default_rng(7)
        av = rng.integers(0, 2, (4, 6)).astype(bool)
        bv = rng.integers(0, 2, (4, 6)).astype(bool)
        for op, fn in (("logical_and", np.logical_and), ("logical_or", np.logical_or)):
            with self.subTest(op=op):
                g = Graph(op)
                a = g.input("a", boolean[4, 6])
                b = g.input("b", boolean[4, 6])
                g.output(g.add_node(op, [a, b]), "y")
                self.assertEqual(g.outputs[0].type, boolean[4, 6])
                out = _run(g, {"a": av, "b": bv})["y"]
                self.assertEqual(out.dtype, np.bool_)
                np.testing.assert_array_equal(out, fn(av, bv))

    def test_broadcast_matches_numpy(self):
        rng = np.random.default_rng(8)
        av = rng.integers(0, 2, (2, 3, 4)).astype(bool)
        bv = rng.integers(0, 2, (4,)).astype(bool)
        g = Graph("land_bcast")
        a = g.input("a", boolean[2, 3, 4])
        b = g.input("b", boolean[4])
        g.output(g.add_node("logical_and", [a, b]), "y")
        out = _run(g, {"a": av, "b": bv})["y"]
        self.assertEqual(out.shape, (2, 3, 4))
        np.testing.assert_array_equal(out, av & bv)

    def test_not_matches_numpy(self):
        rng = np.random.default_rng(9)
        xv = rng.integers(0, 2, (3, 5)).astype(bool)
        g = Graph("lnot")
        x = g.input("x", boolean[3, 5])
        g.output(g.add_node("logical_not", [x]), "y")
        out = _run(g, {"x": xv})["y"]
        self.assertEqual(out.dtype, np.bool_)
        np.testing.assert_array_equal(out, np.logical_not(xv))

    def test_float_input_rejected(self):
        g = Graph("bad")
        a = g.input("a", f32[2, 3])
        b = g.input("b", f32[2, 3])
        with self.assertRaises(TypeError):
            g.add_node("logical_and", [a, b])
        with self.assertRaises(TypeError):
            g.add_node("logical_not", [a])

    def test_has_no_gradient(self):
        g = Graph("nograd")
        a = g.input("a", boolean[2, 3])
        b = g.input("b", boolean[2, 3])
        g.output(g.add_node("logical_and", [a, b]), "y")
        with self.assertRaises(NoGradientError):
            backward(g)

    def test_mask_chain_matches_numpy(self):
        """比较 -> 逻辑 -> where：前端 masked_fill 的真实形态。"""
        rng = np.random.default_rng(10)
        xv = rng.standard_normal((3, 4)).astype(np.float32)
        g = Graph("mask_chain")
        x = g.input("x", f32[3, 4])
        lo = g.add_node("gt", [x, g.constant(0.0)])
        hi = g.add_node("lt", [x, g.constant(1.0)])
        mask = g.add_node("logical_and", [lo, hi])
        g.output(g.where(mask, x, g.constant(-1.0)), "y")
        out = _run(g, {"x": xv})["y"]
        np.testing.assert_array_equal(
            out, np.where((xv > 0.0) & (xv < 1.0), xv, np.float32(-1.0))
        )


class TestReduceBool(unittest.TestCase):
    """bool 归约：``reduce_all`` / ``reduce_any``（5.330）。"""

    def _reduce(self, op, shape, axis, keepdims, values):
        g = Graph(op)
        x = g.input("x", boolean[shape])
        g.output(g.add_node(op, [x], {"axis": axis, "keepdims": keepdims}), "y")
        return _run(g, {"x": values})["y"]

    def test_matches_numpy_axis_and_keepdims(self):
        rng = np.random.default_rng(12)
        for shape in ((3, 4), (2, 3, 4)):
            vals = rng.integers(0, 2, shape).astype(bool)
            for axis in (-1, 0):
                for keepdims in (False, True):
                    for op, fn in (
                        ("reduce_all", np.all),
                        ("reduce_any", np.any),
                    ):
                        with self.subTest(
                            shape=shape, axis=axis, keepdims=keepdims, op=op
                        ):
                            out = self._reduce(op, shape, axis, keepdims, vals)
                            self.assertEqual(out.dtype, np.bool_)
                            np.testing.assert_array_equal(
                                out, fn(vals, axis=axis, keepdims=keepdims)
                            )

    def test_empty_axis_identity(self):
        """空轴上的恒等式：全真为 True、有真为 False，与 numpy 一致。"""
        vals = np.zeros((0, 3), dtype=bool)
        np.testing.assert_array_equal(
            self._reduce("reduce_all", (0, 3), 0, False, vals),
            np.ones((3,), dtype=bool),
        )
        np.testing.assert_array_equal(
            self._reduce("reduce_any", (0, 3), 0, False, vals),
            np.zeros((3,), dtype=bool),
        )

    def test_reduce_sum_on_bool_rejected(self):
        g = Graph("bad")
        x = g.input("x", boolean[2, 3])
        with self.assertRaises(TypeError) as ctx:
            g.add_node("reduce_sum", [x], {"axis": -1})
        self.assertIn("reduce_all", str(ctx.exception))

    def test_float_input_rejected(self):
        g = Graph("bad")
        x = g.input("x", f32[2, 3])
        with self.assertRaises(TypeError):
            g.add_node("reduce_any", [x], {"axis": -1})

    def test_no_gradient(self):
        g = Graph("nograd")
        x = g.input("x", boolean[2, 3])
        g.output(g.add_node("reduce_all", [x], {"axis": -1}), "y")
        with self.assertRaises(NoGradientError):
            backward(g)


class TestBoolCast(unittest.TestCase):
    """bool 与浮点的显式桥：两个方向语义确定，但都不可导（5.330）。"""

    def test_roundtrip_matches_numpy(self):
        rng = np.random.default_rng(13)
        xv = rng.standard_normal((3, 4)).astype(np.float32)
        xv[0, 0] = 0.0
        g = Graph("to_bool")
        x = g.input("x", f32[3, 4])
        g.output(g.add_node("cast", [x], {"dtype": "bool"}), "y")
        out = _run(g, {"x": xv})["y"]
        self.assertEqual(out.dtype, np.bool_)
        np.testing.assert_array_equal(out, xv != 0)

        g2 = Graph("from_bool")
        b = g2.input("b", boolean[3, 4])
        g2.output(g2.add_node("cast", [b], {"dtype": "f32"}), "y")
        out2 = _run(g2, {"b": out})["y"]
        self.assertEqual(out2.dtype, np.float32)
        np.testing.assert_array_equal(out2, out.astype(np.float32))

    def test_from_bool_has_no_gradient(self):
        g = Graph("cast_from_bool")
        b = g.input("b", boolean[2, 3])
        g.output(g.add_node("cast", [b], {"dtype": "f32"}), "y")
        with self.assertRaises(ValueError):
            backward(g)


class TestWhere(unittest.TestCase):
    """``where(cond, a, b)``：bool 条件的三输入选择，支持三方广播。"""

    def test_same_shape_matches_numpy(self):
        from aetherflow import boolean

        rng = np.random.default_rng(11)
        cv = rng.integers(0, 2, (3, 4)).astype(bool)
        av = rng.standard_normal((3, 4)).astype(np.float32)
        bv = rng.standard_normal((3, 4)).astype(np.float32)
        g = Graph("where_same")
        c = g.input("c", boolean[3, 4])
        a = g.input("a", f32[3, 4])
        b = g.input("b", f32[3, 4])
        g.output(g.where(c, a, b), "y")
        out = _run(g, {"c": cv, "a": av, "b": bv})["y"]
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, np.where(cv, av, bv))

    def test_three_way_broadcast(self):
        from aetherflow import boolean

        rng = np.random.default_rng(12)
        cv = rng.integers(0, 2, (2, 1, 4)).astype(bool)
        av = rng.standard_normal((2, 3, 4)).astype(np.float32)
        bv = rng.standard_normal((4,)).astype(np.float32)
        g = Graph("where_bcast")
        c = g.input("c", boolean[2, 1, 4])
        a = g.input("a", f32[2, 3, 4])
        b = g.input("b", f32[4])
        g.output(g.where(c, a, b), "y")
        out = _run(g, {"c": cv, "a": av, "b": bv})["y"]
        self.assertEqual(out.shape, (2, 3, 4))
        np.testing.assert_array_equal(out, np.where(cv, av, bv))

    def test_bool_branches_select_masks(self):
        from aetherflow import boolean

        rng = np.random.default_rng(13)
        cv = rng.integers(0, 2, (2, 3)).astype(bool)
        mv = rng.integers(0, 2, (2, 3)).astype(bool)
        nv = rng.integers(0, 2, (2, 3)).astype(bool)
        g = Graph("where_mask")
        c = g.input("c", boolean[2, 3])
        m = g.input("m", boolean[2, 3])
        n = g.input("n", boolean[2, 3])
        g.output(g.where(c, m, n), "y")
        self.assertEqual(g.outputs[0].type, boolean[2, 3])
        out = _run(g, {"c": cv, "m": mv, "n": nv})["y"]
        self.assertEqual(out.dtype, np.bool_)
        np.testing.assert_array_equal(out, np.where(cv, mv, nv))

    def test_gradient_routes_by_mask(self):
        from aetherflow import boolean

        rng = np.random.default_rng(14)
        cv = rng.integers(0, 2, (4, 5)).astype(bool)
        g = Graph("where_grad")
        c = g.input("c", boolean[4, 5])
        x = g.input("x", f64[4, 5])
        z = g.input("z", f64[4, 5])
        g.output(g.where(c, x, z), "y")
        dx, dz = _analytic_grad(
            g,
            {
                "c": cv,
                "x": np.ones((4, 5), np.float64),
                "z": np.ones((4, 5), np.float64),
            },
            ["x", "z"],
        )
        np.testing.assert_array_equal(dx, cv.astype(np.float64))
        np.testing.assert_array_equal(dz, (~cv).astype(np.float64))

    def test_cond_must_be_bool(self):
        g = Graph("where_bad_cond")
        c = g.input("c", f32[2, 3])
        a = g.input("a", f32[2, 3])
        b = g.input("b", f32[2, 3])
        with self.assertRaises(TypeError):
            g.add_node("where", [c, a, b])

    def test_branch_dtypes_must_match(self):
        from aetherflow import boolean

        g = Graph("where_bad_dtype")
        c = g.input("c", boolean[2, 3])
        a = g.input("a", f32[2, 3])
        b = g.input("b", f64[2, 3])
        with self.assertRaises(TypeError):
            g.add_node("where", [c, a, b])


class TestRounding(unittest.TestCase):
    """sign / round / floor / ceil 的参考语义。

    这三个（除 round 外）都是阶梯函数：判据只看逐点取值，不看导数。
    """

    VALUES = np.array(
        [-3.5, -2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.5, 1e-8, -1e-8],
        dtype=np.float64,
    )

    def _forward(self, op, values):
        g = Graph(op)
        x = g.input("x", f64[values.shape])
        g.output(getattr(g, op)(x), "y")
        return _run(g, {"x": values})["y"]

    def test_round_is_half_to_even(self):
        got = self._forward("round", self.VALUES)
        # numpy 的 np.round 与 torch.round 都是 half-to-even：±2.5 -> ±2，±3.5 -> ±4
        np.testing.assert_array_equal(got, np.round(self.VALUES))

    def test_floor_and_ceil(self):
        np.testing.assert_array_equal(
            self._forward("floor", self.VALUES), np.floor(self.VALUES)
        )
        np.testing.assert_array_equal(
            self._forward("ceil", self.VALUES), np.ceil(self.VALUES)
        )

    def test_sign_keeps_zero_and_nan(self):
        values = np.array([-2.5, -1e-8, 0.0, 1e-8, 3.0, np.nan])
        got = self._forward("sign", values)
        np.testing.assert_array_equal(got, np.sign(values))
        # NaN 透传：两个比较都为假，原值返回
        self.assertTrue(np.isnan(got[-1]))
        self.assertEqual(got[2], 0.0)

    def test_sign_has_no_backward_rule_output(self):
        """阶梯函数的反向规则存在且返回 None（与 step 同口径），不伪造零梯度。"""
        from aetherflow.ir.grad_rules import RULES

        for name in ("sign", "round", "floor", "ceil"):
            self.assertIn(name, RULES)


class TestTopK(unittest.TestCase):
    """topk_values / topk_indices 的参考语义。

    三条判据：值降序、并列时小下标优先（稳定排序）、NaN 当作最大值
    （``torch.topk`` 的口径）。三者分别写在独立用例里，因为设备端将来
    实现时最容易在并列与 NaN 上分叉。
    """

    def _run_pair(self, values, k, axis=-1):
        values = np.asarray(values, dtype=np.float64)
        g = Graph("topk")
        x = g.input("x", f64[values.shape])
        attrs = {"k": k, "axis": axis}
        g.output(g.add_node("topk_values", [x], dict(attrs)), "v")
        g.output(g.add_node("topk_indices", [x], dict(attrs)), "i")
        out = _run(g, {"x": values})
        return out["v"], out["i"]

    def test_descending_with_indices(self):
        xs = np.array([[1.0, 3.0, 5.0, 2.0], [9.0, 0.0, 7.0, 4.0]])
        v, i = self._run_pair(xs, 2)
        np.testing.assert_array_equal(v, np.array([[5.0, 3.0], [9.0, 7.0]]))
        np.testing.assert_array_equal(i, np.array([[2, 1], [0, 2]]))
        self.assertEqual(i.dtype, np.int32)

    def test_ties_prefer_smaller_index(self):
        v, i = self._run_pair([2.0, 2.0, 1.0], 2)
        np.testing.assert_array_equal(v, [2.0, 2.0])
        np.testing.assert_array_equal(i, [0, 1])

    def test_axis0_and_full_k(self):
        xs = np.array([[1.0, 4.0], [3.0, 2.0]])
        v, i = self._run_pair(xs, 2, axis=0)
        np.testing.assert_array_equal(v, np.array([[3.0, 4.0], [1.0, 2.0]]))
        np.testing.assert_array_equal(i, np.array([[1, 0], [0, 1]]))
        # k 等于轴长时退化成一次全排序
        v2, i2 = self._run_pair(xs, 2, axis=1)
        np.testing.assert_array_equal(v2, np.array([[4.0, 1.0], [3.0, 2.0]]))
        np.testing.assert_array_equal(i2, np.array([[1, 0], [0, 1]]))

    def test_nan_counts_as_largest(self):
        _, i = self._run_pair([1.0, np.nan, 3.0], 2)
        np.testing.assert_array_equal(i, [1, 2])

    def test_gradient_scatters_back_to_picked_positions(self):
        xs = np.array([[1.0, 5.0, 3.0, 9.0]])
        g = Graph("topk_grad")
        x = g.input("x", f64[xs.shape])
        g.output(g.add_node("topk_values", [x], {"k": 2, "axis": 1}), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        np.testing.assert_array_equal(dx, np.array([[0.0, 1.0, 0.0, 1.0]]))

    def test_indices_are_not_differentiable(self):
        g = Graph("topk_indices_grad")
        x = g.input("x", f64[4])
        g.output(g.add_node("topk_indices", [x], {"k": 2}), "y")
        with self.assertRaises(NoGradientError):
            backward(g, wrt=[g.find("x")])

    def test_rejects_bad_attrs(self):
        g = Graph("topk_bad")
        x = g.input("x", f64[3])
        for attrs, exc in (
            ({"k": 0}, ValueError),
            ({"k": 4}, ValueError),
            ({"k": 1.5}, TypeError),
            ({"k": 1, "axis": (0, 1)}, ValueError),
        ):
            with self.subTest(attrs=attrs):
                with self.assertRaises(exc):
                    g.add_node("topk_values", [x], dict(attrs))
        mask = g.input("m", boolean[3])
        with self.assertRaises(TypeError):
            g.add_node("topk_indices", [mask], {"k": 1})


class TestSort(unittest.TestCase):
    """``sort``：只输出值，不输出置换下标。"""

    def test_forward_ascending_middle_axis(self):
        xs = np.array(
            [[[3.0, -1.0], [2.0, 5.0], [2.0, 0.0]]], dtype=np.float64
        )
        g = Graph("sort_asc")
        x = g.input("x", f64[1, 3, 2])
        g.output(g.sort(x, axis=1), "y")
        np.testing.assert_array_equal(_run(g, {"x": xs})["y"], np.sort(xs, axis=1))

    def test_forward_descending_is_reversed_ascending(self):
        rng = np.random.default_rng(3)
        xs = rng.standard_normal((5, 4))
        xs[0] = xs[1]  # 并列值：降序不能靠"取负再排序"那种会翻转并列顺序的写法
        g = Graph("sort_desc")
        x = g.input("x", f64[5, 4])
        g.output(g.sort(x, axis=0, descending=True), "y")
        want = np.sort(xs, axis=0)[::-1]
        np.testing.assert_array_equal(_run(g, {"x": xs})["y"], want)

    def test_has_no_gradient_rule(self):
        """排序本身在可导路径之外：没有规则时必须明确报错。"""
        g = Graph("sort_nograd")
        x = g.input("x", f64[4])
        g.output(g.sort(x), "y")
        with self.assertRaises(NoGradientError):
            backward(g, wrt=[g.find("x")])

    def test_rejects_bad_attrs(self):
        g = Graph("sort_bad")
        x = g.input("x", f64[4])
        with self.assertRaises(TypeError):
            g.sort(x, descending="yes")
        with self.assertRaises(ValueError):
            g.sort(x, axis=(0, 1))


class TestArgSort(unittest.TestCase):
    """``argsort``：输出 i32 置换下标，稳定排序，不可导。"""

    def test_forward_matches_numpy_stable(self):
        rng = np.random.default_rng(11)
        xs = rng.standard_normal((3, 4, 5))
        g = Graph("argsort_last")
        x = g.input("x", f64[3, 4, 5])
        g.output(g.argsort(x), "y")
        out = _run(g, {"x": xs})["y"]
        np.testing.assert_array_equal(
            out, np.argsort(xs, axis=-1, kind="stable")
        )
        self.assertEqual(out.dtype, np.int32)

    def test_middle_axis_matches_numpy(self):
        rng = np.random.default_rng(12)
        xs = rng.standard_normal((4, 6, 2))
        g = Graph("argsort_mid")
        x = g.input("x", f64[4, 6, 2])
        g.output(g.argsort(x, axis=1), "y")
        np.testing.assert_array_equal(
            _run(g, {"x": xs})["y"], np.argsort(xs, axis=1, kind="stable")
        )

    def test_ties_are_broken_by_index(self):
        """并列值不是"随便排"：稳定排序必须按原下标升序给出唯一答案。"""
        xs = np.array([[2.0, 1.0, 2.0, 1.0], [5.0, 5.0, 5.0, 5.0]])
        g = Graph("argsort_tie")
        x = g.input("x", f64[2, 4])
        g.output(g.argsort(x, axis=1), "y")
        np.testing.assert_array_equal(
            _run(g, {"x": xs})["y"], np.array([[1, 3, 0, 2], [0, 1, 2, 3]])
        )

    def test_descending_is_reversed_ascending(self):
        rng = np.random.default_rng(13)
        xs = rng.standard_normal((5, 4))
        xs[0] = xs[1]  # 并列值：降序必须把升序结果整体反转（下标也反转）
        g = Graph("argsort_desc")
        x = g.input("x", f64[5, 4])
        g.output(g.argsort(x, axis=0, descending=True), "y")
        want = np.argsort(xs, axis=0, kind="stable")[::-1]
        np.testing.assert_array_equal(_run(g, {"x": xs})["y"], want)

    def test_nan_sorts_last_ascending_first_descending(self):
        xs = np.array([[np.nan, 1.0, np.nan, 0.0]])
        want = np.argsort(xs, axis=1, kind="stable")
        g = Graph("argsort_nan")
        x = g.input("x", f64[1, 4])
        g.output(g.argsort(x, axis=1), "y")
        np.testing.assert_array_equal(_run(g, {"x": xs})["y"], want)
        g2 = Graph("argsort_nan_desc")
        x2 = g2.input("x", f64[1, 4])
        g2.output(g2.argsort(x2, axis=1, descending=True), "y")
        np.testing.assert_array_equal(
            _run(g2, {"x": xs})["y"], np.flip(want, axis=1)
        )

    def test_has_no_gradient_rule(self):
        g = Graph("argsort_nograd")
        x = g.input("x", f64[4])
        g.output(g.argsort(x), "y")
        with self.assertRaises(NoGradientError):
            backward(g, wrt=[g.find("x")])

    def test_rejects_bad_attrs(self):
        g = Graph("argsort_bad")
        x = g.input("x", f64[4])
        with self.assertRaises(TypeError):
            g.argsort(x, descending="yes")
        with self.assertRaises(ValueError):
            g.argsort(x, axis=(0, 1))


class TestAbs(unittest.TestCase):
    """``abs``：参考语义、sign 反向与零点的导数口径。"""

    def test_forward_matches_numpy(self):
        xs = np.array([-3.0, -0.0, 0.0, 2.5, np.nan, -np.inf, np.inf])
        g = Graph("abs_fwd")
        x = g.input("x", f64[7])
        g.output(g.abs(x), "y")
        out = _run(g, {"x": xs})["y"]
        np.testing.assert_array_equal(out, np.abs(xs))
        # -0 必须变成 +0：符号位不能留在结果里（fabsf 的口径）
        self.assertFalse(bool(np.signbit(out[1])))

    def test_backward_is_sign(self):
        xs = np.array([-2.0, -0.5, 0.25, 1.5])
        g = Graph("abs_grad")
        x = g.input("x", f64[4])
        g.output(g.abs(x), "y")
        analytic = _analytic_grad(g, {"x": xs.copy()}, ["x"])[0]
        np.testing.assert_allclose(analytic, np.sign(xs), rtol=0, atol=1e-12)
        numeric = _numeric_grad(g, {"x": xs.copy()}, "x")
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-8)

    def test_zero_gradient_at_zero(self):
        """|x| 在 0 处不可导，按项目口径取 sign(0) = 0（与 torch 一致）。"""
        g = Graph("abs_zero")
        x = g.input("x", f64[3])
        g.output(g.abs(x), "y")
        got = _analytic_grad(g, {"x": np.zeros(3)}, ["x"])[0]
        np.testing.assert_array_equal(got, np.zeros(3))


class TestLogFamily(unittest.TestCase):
    """``log1p`` / ``log2`` / ``log10``：参考语义与换底后的反向。"""

    def test_forward_matches_numpy(self):
        rng = np.random.default_rng(21)
        xs = np.abs(rng.standard_normal((4, 6))) + 0.25
        for name, fn in (("log2", np.log2), ("log10", np.log10)):
            g = Graph(name + "_fwd")
            x = g.input("x", f64[4, 6])
            g.output(g.add_node(name, [x]), "y")
            out = _run(g, {"x": xs})["y"]
            np.testing.assert_allclose(out, fn(xs), rtol=1e-15, atol=1e-15)

    def test_log1p_keeps_precision_near_zero(self):
        """``log(1+x)`` 会把 1e-12 吃成 0，log1p 必须原样保留。"""
        xs = np.array([0.0, 1e-12, -1e-12, 1e-8, 0.5, -0.5])
        g = Graph("log1p_precision")
        x = g.input("x", f64[6])
        g.output(g.add_node("log1p", [x]), "y")
        out = _run(g, {"x": xs})["y"]
        np.testing.assert_array_equal(out, np.log1p(xs))
        self.assertNotEqual(float(out[1]), 0.0)

    def test_backward_matches_analytic(self):
        xs = np.array([0.25, 0.5, 1.0, 2.0])
        cases = (
            ("log2", lambda v: 1.0 / (v * np.log(2.0))),
            ("log10", lambda v: 1.0 / (v * np.log(10.0))),
            ("log1p", lambda v: 1.0 / (1.0 + v)),
        )
        for name, expected in cases:
            g = Graph(name + "_grad")
            x = g.input("x", f64[4])
            g.output(g.add_node(name, [x]), "y")
            analytic = _analytic_grad(g, {"x": xs.copy()}, ["x"])[0]
            np.testing.assert_allclose(analytic, expected(xs), rtol=1e-12, atol=1e-12)
            numeric = _numeric_grad(g, {"x": xs.copy()}, "x")
            np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)


class TestSquareReciprocalRsqrt(unittest.TestCase):
    """``square`` / ``reciprocal`` / ``rsqrt``：前向语义与导数。"""

    def test_forward_matches_numpy(self):
        xs = np.array(
            [[-2.5, -0.5, 0.25, 0.5], [1.0, 2.0, 4.0, 8.0]], dtype=np.float64
        )
        cases = (
            ("square", np.square, xs),
            ("reciprocal", lambda v: 1.0 / v, xs),
            ("rsqrt", lambda v: 1.0 / np.sqrt(v), np.abs(xs) + 0.25),
        )
        for name, fn, values in cases:
            g = Graph(name + "_fwd")
            x = g.input("x", f64[2, 4])
            g.output(g.add_node(name, [x]), "y")
            out = _run(g, {"x": values})["y"]
            np.testing.assert_allclose(out, fn(values), rtol=1e-15, atol=0)

    def test_domain_edges_follow_ieee(self):
        """0 的倒数 / 平方根倒数为 inf，负数开方为 NaN，且不打运行时警告。"""
        xs = np.array([0.0, -1.0, 4.0], dtype=np.float64)
        g = Graph("rsqrt_edges")
        x = g.input("x", f64[3])
        g.output(g.add_node("rsqrt", [x]), "y")
        out = _run(g, {"x": xs})["y"]
        self.assertTrue(np.isinf(out[0]) and out[0] > 0)
        self.assertTrue(np.isnan(out[1]))
        np.testing.assert_allclose(out[2], 0.5, rtol=1e-15)

    def test_backward_matches_analytic(self):
        xs = np.array([0.25, 0.5, 1.0, 2.0])
        cases = (
            ("square", xs, lambda v: 2.0 * v),
            ("reciprocal", xs, lambda v: -1.0 / (v * v)),
            ("rsqrt", xs, lambda v: -0.5 / (v * np.sqrt(v))),
        )
        for name, values, expected in cases:
            g = Graph(name + "_grad")
            x = g.input("x", f64[4])
            g.output(g.add_node(name, [x]), "y")
            analytic = _analytic_grad(g, {"x": values.copy()}, ["x"])[0]
            np.testing.assert_allclose(analytic, expected(values), rtol=1e-12, atol=1e-12)
            numeric = _numeric_grad(g, {"x": values.copy()}, "x")
            np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)


class TestParametricActivations(unittest.TestCase):
    """``leaky_relu`` / ``elu`` / ``softplus``：带 attrs 的激活。"""

    def test_leaky_relu_forward_and_grad(self):
        xs = np.array([-2.0, -0.5, 0.5, 1.5, 3.0])
        slope = 0.2
        g = Graph("leaky_relu_fwd")
        x = g.input("x", f64[5])
        g.output(g.add_node("leaky_relu", [x], {"negative_slope": slope}), "y")
        out = _run(g, {"x": xs})["y"]
        np.testing.assert_allclose(out, np.where(xs > 0, xs, slope * xs), rtol=1e-15)

        analytic = _analytic_grad(g, {"x": xs.copy()}, ["x"])[0]
        np.testing.assert_allclose(
            analytic, np.where(xs > 0, 1.0, slope), rtol=1e-12, atol=0
        )
        numeric = _numeric_grad(g, {"x": xs.copy()}, "x")
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)

    def test_elu_forward_and_grad(self):
        xs = np.array([-2.0, -0.5, 0.5, 1.5, 3.0])
        alpha = 1.5
        g = Graph("elu_fwd")
        x = g.input("x", f64[5])
        g.output(g.add_node("elu", [x], {"alpha": alpha}), "y")
        out = _run(g, {"x": xs})["y"]
        np.testing.assert_allclose(
            out, np.where(xs > 0, xs, alpha * np.expm1(xs)), rtol=1e-15
        )

        analytic = _analytic_grad(g, {"x": xs.copy()}, ["x"])[0]
        np.testing.assert_allclose(
            analytic, np.where(xs > 0, 1.0, alpha * np.exp(xs)), rtol=1e-12, atol=0
        )
        numeric = _numeric_grad(g, {"x": xs.copy()}, "x")
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)

    def test_softplus_forward_and_grad(self):
        xs = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        beta = 2.0
        g = Graph("softplus_fwd")
        x = g.input("x", f64[5])
        g.output(g.add_node("softplus", [x], {"beta": beta}), "y")
        out = _run(g, {"x": xs})["y"]
        np.testing.assert_allclose(
            out, np.log1p(np.exp(beta * xs)) / beta, rtol=1e-15
        )

        analytic = _analytic_grad(g, {"x": xs.copy()}, ["x"])[0]
        expected = 1.0 / (1.0 + np.exp(-beta * xs))
        np.testing.assert_allclose(analytic, expected, rtol=1e-12, atol=0)
        numeric = _numeric_grad(g, {"x": xs.copy()}, "x")
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)

    def test_softplus_over_threshold_returns_input(self):
        """f32 下越过 threshold 必须直接返回 x；不剪枝会 exp 溢出成 inf。"""
        xs = np.array([40.0, 25.0, -40.0], dtype=np.float32)
        g = Graph("softplus_thr")
        x = g.input("x", f32[3])
        g.output(g.add_node("softplus", [x], {"beta": 1.0, "threshold": 20.0}), "y")
        out = _run(g, {"x": xs})["y"]
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_array_equal(out[:2], xs[:2])
        np.testing.assert_allclose(out[2], 0.0, atol=1e-12)

    def test_rejects_non_positive_beta(self):
        g = Graph("softplus_bad_beta")
        x = g.input("x", f32[2])
        with self.assertRaises(ValueError):
            g.add_node("softplus", [x], {"beta": 0.0})


class TestArgMin(unittest.TestCase):
    """``argmin``：输出 i32，并列取第一次出现，不可导。"""

    def test_forward_matches_numpy(self):
        rng = np.random.default_rng(4)
        xs = rng.standard_normal((4, 7))
        g = Graph("argmin_last")
        x = g.input("x", f64[4, 7])
        g.output(g.argmin(x), "y")
        np.testing.assert_array_equal(_run(g, {"x": xs})["y"], np.argmin(xs, axis=1))

    def test_tie_takes_first_occurrence(self):
        xs = np.array([[2.0, -1.0, -1.0, 4.0], [-9.0, 0.0, -9.0, -9.0]])
        g = Graph("argmin_tie")
        x = g.input("x", f64[2, 4])
        g.output(g.argmin(x, axis=1), "y")
        np.testing.assert_array_equal(_run(g, {"x": xs})["y"], np.array([1, 0]))

    def test_axis0_keepdims(self):
        rng = np.random.default_rng(5)
        xs = rng.standard_normal((3, 4, 5))
        g = Graph("argmin_axis0")
        x = g.input("x", f64[3, 4, 5])
        g.output(g.argmin(x, axis=0, keepdims=True), "y")
        out = _run(g, {"x": xs})["y"]
        np.testing.assert_array_equal(out, np.argmin(xs, axis=0)[None, ...])

    def test_has_no_gradient_rule(self):
        g = Graph("argmin_nograd")
        x = g.input("x", f64[4])
        g.output(g.argmin(x), "y")
        with self.assertRaises(NoGradientError):
            backward(g, wrt=[g.find("x")])


class TestCumProd(unittest.TestCase):
    """``cumprod``：含端点前缀积，反向靠伴随扫描而不是除法。"""

    def test_forward_matches_numpy(self):
        rng = np.random.default_rng(6)
        xs = rng.standard_normal((2, 4, 3)) * 1.5
        g = Graph("cumprod")
        x = g.input("x", f64[2, 4, 3])
        g.output(g.cumprod(x, axis=1), "y")
        np.testing.assert_allclose(
            _run(g, {"x": xs})["y"], np.cumprod(xs, axis=1), rtol=1e-12
        )

    def test_gradient_matches_numeric(self):
        rng = np.random.default_rng(7)
        xs = rng.standard_normal((2, 3, 2))
        g = Graph("cumprod_grad")
        x = g.input("x", f64[2, 3, 2])
        g.output(g.cumprod(x, axis=1), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        np.testing.assert_allclose(dx, _numeric_grad(g, {"x": xs}, "x"), atol=1e-7)

    def test_gradient_survives_zeros(self):
        """含零时闭式解 ``y/x`` 会 0/0；伴随扫描必须仍然给出正确梯度。"""
        xs = np.array([[0.0, 2.0, 3.0]])
        g = Graph("cumprod_zero")
        x = g.input("x", f64[1, 3])
        g.output(g.cumprod(x, axis=1), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        np.testing.assert_allclose(dx, _numeric_grad(g, {"x": xs}, "x"), atol=1e-7)
        # 手算：sum(y) = x0 + x0*x1 + x0*x1*x2，在 (0, 2, 3) 处为 [9, 0, 0]
        np.testing.assert_allclose(dx, np.array([[9.0, 0.0, 0.0]]), atol=1e-12)

    def test_axis0_rank3_gradient(self):
        """非末轴 + 秩 3：转置到时间维再转回来的路径。"""
        rng = np.random.default_rng(8)
        xs = rng.standard_normal((3, 2, 2)) * 0.8
        g = Graph("cumprod_axis0")
        x = g.input("x", f64[3, 2, 2])
        g.output(g.cumprod(x, axis=0), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        np.testing.assert_allclose(dx, _numeric_grad(g, {"x": xs}, "x"), atol=1e-7)

    def test_rejects_multiple_axes(self):
        g = Graph("cumprod_bad")
        x = g.input("x", f64[2, 3])
        with self.assertRaises(ValueError):
            g.cumprod(x, axis=(0, 1))


class TestFlipRoll(unittest.TestCase):
    """``flip`` / ``roll``：只搬运元素，形状与 dtype 不变。"""

    def test_flip_forward(self):
        rng = np.random.default_rng(9)
        xs = rng.standard_normal((2, 5, 3))
        g = Graph("flip")
        x = g.input("x", f64[2, 5, 3])
        g.output(g.flip(x, axis=1), "y")
        np.testing.assert_array_equal(_run(g, {"x": xs})["y"], np.flip(xs, axis=1))

    def test_flip_gradient_is_self_adjoint(self):
        rng = np.random.default_rng(10)
        xs = rng.standard_normal((3, 4))
        g = Graph("flip_grad")
        x = g.input("x", f64[3, 4])
        g.output(g.flip(x, axis=0), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        np.testing.assert_array_equal(dx, np.flip(np.ones((3, 4)), axis=0))

    def test_roll_forward_positive_and_negative(self):
        rng = np.random.default_rng(11)
        xs = rng.standard_normal((4, 3))
        for shift in (2, -1, 4):
            with self.subTest(shift=shift):
                g = Graph("roll")
                x = g.input("x", f64[4, 3])
                g.output(g.roll(x, shift=shift, axis=0), "y")
                np.testing.assert_array_equal(
                    _run(g, {"x": xs})["y"], np.roll(xs, shift, axis=0)
                )

    def test_roll_gradient_shifts_back(self):
        rng = np.random.default_rng(12)
        xs = rng.standard_normal((4, 3))
        g = Graph("roll_grad")
        x = g.input("x", f64[4, 3])
        g.output(g.roll(x, shift=1, axis=1), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        np.testing.assert_array_equal(dx, np.roll(np.ones((4, 3)), -1, axis=1))

    def test_rejects_bad_attrs(self):
        g = Graph("roll_bad")
        x = g.input("x", f64[3])
        with self.assertRaises(TypeError):
            g.roll(x, shift=1.5)
        with self.assertRaises(TypeError):
            g.roll(x, shift=True)
        with self.assertRaises(ValueError):
            g.flip(x, axis=2)


class TestLogSumExp(unittest.TestCase):
    """``logsumexp``：稳定化必须在长轴上也成立。"""

    def test_forward_matches_stable_formula(self):
        rng = np.random.default_rng(13)
        xs = rng.standard_normal((3, 4, 5)) * 8.0
        g = Graph("logsumexp")
        x = g.input("x", f64[3, 4, 5])
        g.output(g.logsumexp(x, axis=-1), "y")
        m = np.max(xs, axis=-1, keepdims=True)
        want = (m + np.log(np.sum(np.exp(xs - m), axis=-1, keepdims=True)))[..., 0]
        np.testing.assert_allclose(_run(g, {"x": xs})["y"], want, rtol=1e-12)

    def test_large_magnitude_does_not_overflow(self):
        xs = np.array([[1000.0, 1000.0], [-1000.0, -1000.0]])
        g = Graph("logsumexp_big")
        x = g.input("x", f32[2, 2])
        g.output(g.logsumexp(x, axis=1), "y")
        out = _run(g, {"x": xs.astype(np.float32)})["y"]
        np.testing.assert_allclose(out, np.array([1000.0 + np.log(2), -1000.0 + np.log(2)]), rtol=1e-6)

    def test_gradient_matches_numeric_dropped_axis(self):
        rng = np.random.default_rng(14)
        xs = rng.standard_normal((3, 4))
        g = Graph("logsumexp_grad")
        x = g.input("x", f64[3, 4])
        g.output(g.logsumexp(x, axis=1, keepdims=False), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        e = np.exp(xs - xs.max(axis=1, keepdims=True))
        want = e / e.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(dx, want, rtol=1e-12)
        np.testing.assert_allclose(dx, _numeric_grad(g, {"x": xs}, "x"), atol=1e-7)

    def test_gradient_middle_axis_keepdims(self):
        rng = np.random.default_rng(15)
        xs = rng.standard_normal((3, 4, 5))
        g = Graph("logsumexp_grad_keep")
        x = g.input("x", f64[3, 4, 5])
        g.output(g.logsumexp(x, axis=1, keepdims=True), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        np.testing.assert_allclose(dx, _numeric_grad(g, {"x": xs}, "x"), atol=1e-7)

    def test_rejects_integer_input(self):
        g = Graph("logsumexp_int")
        x = g.input("x", i32[4])
        with self.assertRaises(TypeError):
            g.logsumexp(x)


class TestAtan2(unittest.TestCase):
    """``atan2(y, x)``：四象限反正切。"""

    def test_forward_matches_numpy_in_all_quadrants(self):
        rng = np.random.default_rng(21)
        ys = rng.standard_normal((4, 5))
        xs = rng.standard_normal((4, 5))
        # 四个象限都要被覆盖：全在第一象限时 atan(y/x) 也能算对
        self.assertTrue((ys > 0).any() and (ys < 0).any())
        g = Graph("atan2")
        y = g.input("y", f64[4, 5])
        x = g.input("x", f64[4, 5])
        g.output(g.atan2(y, x), "out")
        np.testing.assert_allclose(
            _run(g, {"y": ys, "x": xs})["out"], np.arctan2(ys, xs), rtol=1e-12
        )

    def test_forward_broadcasts(self):
        g = Graph("atan2_bcast")
        y = g.input("y", f64[3, 4])
        x = g.input("x", f64[4])
        g.output(g.atan2(y, x), "out")
        ys = np.array([[1.0, -1.0, 2.0, -2.0]] * 3)
        xs = np.array([1.0, 1.0, -1.0, -1.0])
        np.testing.assert_allclose(
            _run(g, {"y": ys, "x": xs})["out"], np.arctan2(ys, xs), rtol=1e-12
        )

    def test_gradient_matches_numeric(self):
        rng = np.random.default_rng(22)
        ys = rng.standard_normal((3, 4)) + 0.5
        xs = rng.standard_normal((3, 4)) - 0.5
        g = Graph("atan2_grad")
        y = g.input("y", f64[3, 4])
        x = g.input("x", f64[3, 4])
        g.output(g.atan2(y, x), "out")
        dy, dx = _analytic_grad(g, {"y": ys, "x": xs}, ["y", "x"])
        denom = xs * xs + ys * ys
        np.testing.assert_allclose(dy, xs / denom, rtol=1e-12)
        np.testing.assert_allclose(dx, -ys / denom, rtol=1e-12)
        np.testing.assert_allclose(dx, _numeric_grad(g, {"y": ys, "x": xs}, "x"), atol=1e-6)

    def test_rejects_integer_input(self):
        g = Graph("atan2_int")
        a = g.input("a", i32[3])
        b = g.input("b", i32[3])
        with self.assertRaises(TypeError):
            g.atan2(a, b)

    def test_rejects_mixed_dtypes(self):
        g = Graph("atan2_mixed")
        a = g.input("a", f32[3])
        b = g.input("b", f64[3])
        with self.assertRaises(TypeError):
            g.atan2(a, b)


class TestRemainder(unittest.TestCase):
    """浮点取余：floor 语义（结果与除数同号）。"""

    def test_floor_semantics_on_both_signs(self):
        g = Graph("remainder")
        a = g.input("a", f64[4])
        b = g.input("b", f64[4])
        g.output(g.remainder(a, b), "y")
        av = np.array([-7.0, 7.0, -7.0, 7.0])
        bv = np.array([3.0, 3.0, -3.0, -3.0])
        got = _run(g, {"a": av, "b": bv})["y"]
        # 截断取余（fmod）会给出 -1/1/-1/1；floor 语义是 2/1/-1/-2
        np.testing.assert_allclose(got, np.mod(av, bv), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got, np.array([2.0, 1.0, -1.0, -2.0]), rtol=0.0, atol=0.0)

    def test_gradient_matches_numeric(self):
        rng = np.random.default_rng(23)
        av = rng.standard_normal((3, 4)) * 4.0
        bv = rng.standard_normal((3, 4)) + 2.5
        g = Graph("remainder_grad")
        a = g.input("a", f64[3, 4])
        b = g.input("b", f64[3, 4])
        g.output(g.remainder(a, b), "y")
        da, db = _analytic_grad(g, {"a": av, "b": bv}, ["a", "b"])
        np.testing.assert_allclose(da, np.ones_like(av), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(db, -np.floor(av / bv), rtol=1e-12)
        np.testing.assert_allclose(db, _numeric_grad(g, {"a": av, "b": bv}, "b"), atol=1e-6)

    def test_integer_points_at_mod(self):
        g = Graph("remainder_int")
        a = g.input("a", i32[3])
        b = g.input("b", i32[3])
        with self.assertRaises(TypeError) as ctx:
            g.remainder(a, b)
        self.assertIn("mod", str(ctx.exception))


class TestRepeatInterleave(unittest.TestCase):
    """沿单轴逐元素重复。"""

    def test_forward_middle_axis(self):
        rng = np.random.default_rng(24)
        xs = rng.standard_normal((2, 3, 4))
        g = Graph("repeat_interleave")
        x = g.input("x", f64[2, 3, 4])
        g.output(g.repeat_interleave(x, repeats=3, axis=1), "y")
        got = _run(g, {"x": xs})["y"]
        self.assertEqual(got.shape, (2, 9, 4))
        np.testing.assert_allclose(got, np.repeat(xs, 3, axis=1), rtol=0.0, atol=0.0)

    def test_gradient_sums_each_group(self):
        rng = np.random.default_rng(25)
        xs = rng.standard_normal((2, 3, 4))
        g = Graph("repeat_interleave_grad")
        x = g.input("x", f64[2, 3, 4])
        g.output(g.repeat_interleave(x, repeats=2, axis=1), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        # 前向把每个元素写了 repeats 份，反向就是把同组梯度加起来
        np.testing.assert_allclose(dx, np.full_like(xs, 2.0), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(dx, _numeric_grad(g, {"x": xs}, "x"), atol=1e-6)

    def test_default_axis_is_last(self):
        g = Graph("repeat_interleave_default_axis")
        x = g.input("x", f64[2, 3])
        g.output(g.repeat_interleave(x, repeats=2), "y")
        self.assertEqual(g.outputs[0].type.shape, (2, 6))

    def test_rejects_bad_repeats(self):
        for bad in (0, -1, 1.5, True):
            g = Graph(f"repeat_bad_{bad!r}")
            x = g.input("x", f64[2, 3])
            with self.assertRaises((TypeError, ValueError)):
                g.repeat_interleave(x, repeats=bad)

    def test_rejects_symbolic_axis(self):
        g = Graph("repeat_symbolic")
        x = g.input("x", f64["B", 3])
        with self.assertRaises(ValueError):
            g.repeat_interleave(x, repeats=2, axis=0)


def _interp_reference(x, size=None, mode="bilinear", align_corners=False,
                      scale_factor=None):
    """独立写的插值实现（浮点坐标），不调用参考后端。

    与 IR 的整数口径是两条不同的算法路径：如果两边都写错成同一个公式，
    对拍就失去意义。``scale_factor`` 给出时输出尺寸按 ``floor(in*s)``，
    坐标用 ``1/s``（float32），这与 PyTorch 默认口径一致。
    """
    if scale_factor is None:
        oh, ow = size
        sh = sw = None
    else:
        oh = int(np.floor(x.shape[2] * scale_factor[0]))
        ow = int(np.floor(x.shape[3] * scale_factor[1]))
        if align_corners:
            # PyTorch 的 align_corners=True 忽略 scale_factor。
            sh = sw = None
        else:
            sh = np.float32(1.0 / scale_factor[0])
            sw = np.float32(1.0 / scale_factor[1])

    def scaled_src(out_dim, s):
        dst = np.arange(out_dim, dtype=np.float32)
        return s * (dst + np.float32(0.5)) - np.float32(0.5)

    if mode == "bicubic":
        # 独立路径：浮点源坐标、不截断（边界 tap 夹取）、Keys 核 a=-0.75。
        # 与 IR 的整数分子/分母 + floor 是两条算法路径。
        def baxis(in_dim, out_dim, s):
            if s is not None:
                src = scaled_src(out_dim, s).astype(np.float64)
            else:
                dst = np.arange(out_dim, dtype=np.float64)
                if align_corners:
                    if out_dim > 1:
                        src = dst * (in_dim - 1) / (out_dim - 1)
                    else:
                        src = np.zeros_like(dst)
                else:
                    src = (dst + 0.5) * in_dim / out_dim - 0.5
            i0 = np.floor(src).astype(np.int64)
            t = src - i0
            taps = [np.clip(i0 + k, 0, in_dim - 1) for k in (-1, 0, 1, 2)]
            a = -0.75
            u = 1.0 - t
            weights = (
                a * t * u * u,
                ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0,
                ((a + 2.0) * u - (a + 3.0)) * u * u + 1.0,
                a * t * t * u,
            )
            return taps, weights

        htaps, hw = baxis(x.shape[2], oh, sh)
        wtaps, ww = baxis(x.shape[3], ow, sw)
        xf = x.astype(np.float64)
        out = np.zeros((x.shape[0], x.shape[1], oh, ow), dtype=np.float64)
        for k in range(4):
            for l in range(4):
                out += (
                    hw[k][:, None]
                    * ww[l][None, :]
                    * xf[:, :, htaps[k][:, None], wtaps[l][None, :]]
                )
        return out

    def axis(in_dim, out_dim, s):
        # PyTorch 的 4D nearest / bilinear 在给了 scale_factor、但
        # floor(in*s) == in 时走原样拷贝（实测与 1/scale 的坐标不同）。
        if s is not None and out_dim == in_dim:
            idx = np.arange(out_dim, dtype=np.int64)
            lam = None if mode == "nearest" else np.zeros(out_dim, dtype=np.float64)
            return idx, idx, lam
        if mode == "nearest":
            if s is not None:
                idx = np.floor(
                    s * np.arange(out_dim, dtype=np.float32)
                ).astype(np.int64)
                idx = np.clip(idx, 0, in_dim - 1)
            else:
                idx = (np.arange(out_dim) * (in_dim / out_dim)).astype(np.int64)
            return idx, idx, None
        if s is not None:
            src = np.maximum(scaled_src(out_dim, s), np.float32(0.0))
            src = src.astype(np.float64)
        else:
            dst = np.arange(out_dim, dtype=np.float64)
            if align_corners:
                if out_dim > 1:
                    src = dst * (in_dim - 1) / (out_dim - 1)
                else:
                    src = np.zeros_like(dst)
            else:
                src = np.clip(
                    (dst + 0.5) * in_dim / out_dim - 0.5, 0.0, float(in_dim - 1)
                )
        i0 = np.floor(src).astype(np.int64)
        return i0, np.minimum(i0 + 1, in_dim - 1), src - i0

    h0, h1, lh = axis(x.shape[2], oh, sh)
    w0, w1, lw = axis(x.shape[3], ow, sw)
    rows = h0[:, None]
    cols = w0[None, :]
    if mode == "nearest":
        return x[:, :, rows, cols]
    cols1 = w1[None, :]
    rows1 = h1[:, None]
    lhm = lh[:, None]
    lwm = lw[None, :]
    xf = x.astype(np.float64)
    return (
        (1.0 - lhm) * (1.0 - lwm) * xf[:, :, rows, cols]
        + (1.0 - lhm) * lwm * xf[:, :, rows, cols1]
        + lhm * (1.0 - lwm) * xf[:, :, rows1, cols]
        + lhm * lwm * xf[:, :, rows1, cols1]
    )


def _interp_reference_5d(x, size=None, mode="trilinear", align_corners=False,
                        scale_factor=None):
    """独立写的 5D 插值（逐轴浮点坐标 + 8 角展开），不调用参考后端。

    与 4D 版是两条算法路径：这里三轴各自算一维坐标，再把线性核写成
    8 个角的权重外积。实测 PyTorch 的 5D 口径有两处需要照抄：
    ``trilinear`` 在 ``scale_factor`` 上采样且 ``floor(in*s) == in`` 时
    原样拷贝；``nearest`` **没有**这条早退，仍按 ``floor(dst/scale)`` 取源。
    """
    if scale_factor is None:
        od, oh, ow = size
        sd = sh = sw = None
    else:
        od = int(np.floor(x.shape[2] * scale_factor[0]))
        oh = int(np.floor(x.shape[3] * scale_factor[1]))
        ow = int(np.floor(x.shape[4] * scale_factor[2]))
        if align_corners:
            sd = sh = sw = None
        else:
            sd, sh, sw = (np.float32(1.0 / s) for s in scale_factor)

    def axis(in_dim, out_dim, s):
        if mode == "nearest":
            if s is not None:
                idx = np.floor(
                    s * np.arange(out_dim, dtype=np.float32)
                ).astype(np.int64)
                idx = np.clip(idx, 0, in_dim - 1)
            else:
                idx = (np.arange(out_dim) * (in_dim / out_dim)).astype(np.int64)
            return idx, idx, None
        if s is not None and out_dim == in_dim:
            idx = np.arange(out_dim, dtype=np.int64)
            return idx, idx, np.zeros(out_dim, dtype=np.float64)
        if s is not None:
            dst = np.arange(out_dim, dtype=np.float32)
            src = np.maximum(
                s * (dst + np.float32(0.5)) - np.float32(0.5), np.float32(0.0)
            ).astype(np.float64)
        else:
            dst = np.arange(out_dim, dtype=np.float64)
            if align_corners:
                if out_dim > 1:
                    src = dst * (in_dim - 1) / (out_dim - 1)
                else:
                    src = np.zeros_like(dst)
            else:
                src = np.clip(
                    (dst + 0.5) * in_dim / out_dim - 0.5, 0.0, float(in_dim - 1)
                )
        i0 = np.floor(src).astype(np.int64)
        return i0, np.minimum(i0 + 1, in_dim - 1), src - i0

    d0, d1, ld = axis(x.shape[2], od, sd)
    h0, h1, lh = axis(x.shape[3], oh, sh)
    w0, w1, lw = axis(x.shape[4], ow, sw)
    if mode == "nearest":
        return x[:, :, d0[:, None, None], h0[None, :, None], w0[None, None, :]]
    xf = x.astype(np.float64)
    out = np.zeros((x.shape[0], x.shape[1], od, oh, ow), dtype=np.float64)
    for i in (0, 1):
        wd = (ld if i else 1.0 - ld)[:, None, None]
        di = (d1 if i else d0)[:, None, None]
        for j in (0, 1):
            wh = (lh if j else 1.0 - lh)[None, :, None]
            hi = (h1 if j else h0)[None, :, None]
            for k in (0, 1):
                ww = (lw if k else 1.0 - lw)[None, None, :]
                wi = (w1 if k else w0)[None, None, :]
                out += wd * wh * ww * xf[:, :, di, hi, wi]
    return out


def _aa_keys(d, a=-0.5):
    """抗锯齿双三次用的 Keys 核（独立书写，不引用 IR 内部实现）。"""
    d = abs(d)
    if d <= 1.0:
        return ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0
    if d < 2.0:
        return a * (d * d * d - 5.0 * d * d + 8.0 * d - 4.0)
    return 0.0


def _aa_reference(x, size=None, mode="bilinear", scale_factor=None,
                  recompute_scale_factor=False):
    """抗锯齿插值的独立实现：变长 tap 列表 + 归一化，不调用参考后端。

    与 IR 的"定长 tap 数组"是两种写法，对拍才能暴露下标/归一化错误。
    """
    if size is not None:
        oh, ow = size
        sh = x.shape[2] / oh
        sw = x.shape[3] / ow
    else:
        oh = int(np.floor(x.shape[2] * scale_factor[0]))
        ow = int(np.floor(x.shape[3] * scale_factor[1]))
        if recompute_scale_factor:
            sh = x.shape[2] / oh
            sw = x.shape[3] / ow
        else:
            sh = 1.0 / scale_factor[0]
            sw = 1.0 / scale_factor[1]

    def axis_weights(in_dim, out_dim, s):
        k = max(s, 1.0)
        radius = (2.0 if mode == "bicubic" else 1.0) * k
        cols = []
        for o in range(out_dim):
            src = s * (o + 0.5) - 0.5
            if mode != "bicubic":
                src = max(src, 0.0)
            lo = int(np.ceil(src - radius))
            hi = int(np.floor(src + radius))
            taps = [i for i in range(lo, hi + 1) if 0 <= i < in_dim]
            if mode == "bicubic":
                raw = [_aa_keys((i - src) / k) for i in taps]
            else:
                raw = [max(0.0, 1.0 - abs((i - src) / k)) for i in taps]
            total = sum(raw)
            cols.append((taps, [w / total for w in raw]))
        return cols

    hs = axis_weights(x.shape[2], oh, sh)
    ws = axis_weights(x.shape[3], ow, sw)
    xf = x.astype(np.float64)
    out = np.zeros((x.shape[0], x.shape[1], oh, ow), dtype=np.float64)
    for i, (hidx, hw) in enumerate(hs):
        for j, (widx, ww) in enumerate(ws):
            acc = np.zeros((x.shape[0], x.shape[1]), dtype=np.float64)
            for a, wh in zip(hidx, hw):
                for b, wx in zip(widx, ww):
                    acc += wh * wx * xf[:, :, a, b]
            out[:, :, i, j] = acc
    return out


class TestInterpolate(unittest.TestCase):
    """二维空间插值：最近邻 / 双线性 / 双三次，前向与反向。"""

    def test_nearest_forward_uses_floor_not_round(self):
        xs = np.arange(4, dtype=np.float64).reshape(1, 1, 2, 2)
        g = Graph("interp_nearest")
        x = g.input("x", f64[1, 1, 2, 2])
        g.output(g.interpolate(x, size=(3, 3), mode="nearest"), "y")
        got = _run(g, {"x": xs})["y"]
        # floor(dst*2/3) = [0,0,1]：四舍五入会得到 [0,1,1]
        expect = np.array([[[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [2.0, 2.0, 3.0]]]])
        np.testing.assert_allclose(got, expect, rtol=0.0, atol=0.0)

    def test_bilinear_half_pixel_values(self):
        xs = np.arange(4, dtype=np.float64).reshape(1, 1, 2, 2)
        g = Graph("interp_bilinear")
        x = g.input("x", f64[1, 1, 2, 2])
        g.output(g.interpolate(x, size=(3, 3), mode="bilinear"), "y")
        got = _run(g, {"x": xs})["y"]
        expect = np.array([[[[0.0, 0.5, 1.0], [1.0, 1.5, 2.0], [2.0, 2.5, 3.0]]]])
        np.testing.assert_allclose(got, expect, rtol=0.0, atol=0.0)

    def test_forward_matches_independent_implementation(self):
        rng = np.random.default_rng(31)
        xs = rng.standard_normal((2, 3, 4, 5))
        for mode, align in (
            ("nearest", False),
            ("bilinear", False),
            ("bilinear", True),
            ("bicubic", False),
            ("bicubic", True),
        ):
            with self.subTest(mode=mode, align_corners=align):
                g = Graph(f"interp_fwd_{mode}_{align}")
                x = g.input("x", f64[2, 3, 4, 5])
                g.output(
                    g.interpolate(x, size=(7, 6), mode=mode, align_corners=align), "y"
                )
                got = _run(g, {"x": xs})["y"]
                expect = _interp_reference(xs, (7, 6), mode, align)
                np.testing.assert_allclose(got, expect, rtol=0.0, atol=1e-9)

    def test_scale_forward_matches_independent_implementation(self):
        rng = np.random.default_rng(35)
        xs = rng.standard_normal((2, 3, 4, 5))
        sf = (1.7, 1.3)
        for mode in ("nearest", "bilinear", "bicubic"):
            with self.subTest(mode=mode):
                g = Graph(f"interp_scale_{mode}")
                x = g.input("x", f64[2, 3, 4, 5])
                g.output(g.interpolate(x, scale_factor=sf, mode=mode), "y")
                got = _run(g, {"x": xs})["y"]
                # floor(in*s)：(4, 5) * (1.7, 1.3) -> (6, 6)
                self.assertEqual(got.shape, (2, 3, 6, 6))
                expect = _interp_reference(xs, mode=mode, scale_factor=sf)
                np.testing.assert_allclose(got, expect, rtol=0.0, atol=1e-6)

    def test_scale_axis_identity_when_output_equals_input(self):
        # 实测 PyTorch：4D nearest / bilinear 在 floor(in*s)==in 的轴上原样
        # 拷贝（不是 1/scale 的坐标）；bicubic 没有这条早退，首格会插到 0 左边。
        xs = np.arange(4, dtype=np.float64).reshape(1, 1, 4, 1)
        outs = {}
        for mode in ("nearest", "bilinear", "bicubic"):
            g = Graph(f"interp_scale_identity_{mode}")
            x = g.input("x", f64[1, 1, 4, 1])
            g.output(g.interpolate(x, scale_factor=(1.2, 1.0), mode=mode), "y")
            outs[mode] = _run(g, {"x": xs})["y"].reshape(-1)
        np.testing.assert_allclose(
            outs["nearest"], np.arange(4.0), rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            outs["bilinear"], np.arange(4.0), rtol=0.0, atol=1e-9
        )
        self.assertLess(float(outs["bicubic"][0]), 0.0)

    def test_scale_align_corners_ignores_scale(self):
        # align_corners=True 时 PyTorch 忽略 scale_factor：坐标用 (in-1)/(out-1)，
        # 因此与显式 size=(6, 6) 是同一条路径。
        rng = np.random.default_rng(36)
        xs = rng.standard_normal((1, 1, 4, 5))
        for mode in ("bilinear", "bicubic"):
            with self.subTest(mode=mode):
                outs = []
                for attrs in ({"scale_factor": (1.7, 1.3)}, {"size": (6, 6)}):
                    g = Graph(f"interp_scale_ac_{mode}_{len(attrs)}")
                    x = g.input("x", f64[1, 1, 4, 5])
                    g.output(
                        g.interpolate(x, mode=mode, align_corners=True, **attrs),
                        "y",
                    )
                    outs.append(_run(g, {"x": xs})["y"])
                np.testing.assert_allclose(outs[0], outs[1], rtol=0.0, atol=1e-12)

    def test_scale_gradient_matches_numeric(self):
        rng = np.random.default_rng(37)
        xs = rng.standard_normal((1, 2, 4, 5))
        for mode in ("bilinear", "bicubic"):
            with self.subTest(mode=mode):
                g = Graph(f"interp_scale_grad_{mode}")
                x = g.input("x", f64[1, 2, 4, 5])
                g.output(g.interpolate(x, scale_factor=(1.7, 1.3), mode=mode), "y")
                (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
                np.testing.assert_allclose(
                    dx, _numeric_grad(g, {"x": xs}, "x"), atol=1e-5
                )

    def test_scale_nearest_gradient_counts_repeats(self):
        rng = np.random.default_rng(38)
        xs = rng.standard_normal((1, 1, 4, 5))
        g = Graph("interp_scale_nearest_grad")
        x = g.input("x", f64[1, 1, 4, 5])
        g.output(g.interpolate(x, scale_factor=(1.7, 1.3), mode="nearest"), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        # 最近邻每个输出格恰好命中一个源点：梯度总和等于 dy 元素数。
        self.assertAlmostEqual(float(dx.sum()), 36.0)

    def test_scale_keeps_constant_image(self):
        xs = np.full((1, 2, 4, 5), 0.75)
        for mode in ("nearest", "bilinear", "bicubic"):
            with self.subTest(mode=mode):
                g = Graph(f"interp_scale_const_{mode}")
                x = g.input("x", f64[1, 2, 4, 5])
                g.output(g.interpolate(x, scale_factor=(1.7, 1.3), mode=mode), "y")
                got = _run(g, {"x": xs})["y"]
                np.testing.assert_allclose(
                    got, np.full((1, 2, 6, 6), 0.75), rtol=0.0, atol=1e-6
                )

    def test_recompute_scale_factor_equals_size(self):
        # PyTorch 的 recompute_scale_factor=True 等价于显式 size：
        # 坐标从 1/scale 改回 in/out，两条路径应逐位相同。
        rng = np.random.default_rng(39)
        xs = rng.standard_normal((1, 2, 4, 5))
        for mode in ("nearest", "bilinear", "bicubic"):
            with self.subTest(mode=mode):
                outs = []
                for recompute in (True, None):
                    g = Graph(f"interp_recompute_{mode}_{recompute}")
                    x = g.input("x", f64[1, 2, 4, 5])
                    if recompute is None:
                        y = g.interpolate(x, size=(6, 6), mode=mode)
                    else:
                        y = g.interpolate(
                            x, scale_factor=(1.7, 1.3), mode=mode,
                            recompute_scale_factor=recompute,
                        )
                    g.output(y, "y")
                    outs.append(_run(g, {"x": xs})["y"])
                np.testing.assert_allclose(outs[0], outs[1], rtol=0.0, atol=1e-12)

    def test_recompute_false_matches_default(self):
        rng = np.random.default_rng(40)
        xs = rng.standard_normal((1, 1, 4, 5))
        outs = []
        for extra in ({}, {"recompute_scale_factor": False}):
            g = Graph(f"interp_recompute_false_{len(extra)}")
            x = g.input("x", f64[1, 1, 4, 5])
            g.output(g.interpolate(x, scale_factor=(1.7, 1.3), **extra), "y")
            outs.append(_run(g, {"x": xs})["y"])
        np.testing.assert_allclose(outs[0], outs[1], rtol=0.0, atol=0.0)

    def test_recompute_gradient_matches_size(self):
        rng = np.random.default_rng(41)
        xs = rng.standard_normal((1, 1, 4, 5))
        grads = []
        for recompute in (True, None):
            g = Graph(f"interp_recompute_grad_{recompute}")
            x = g.input("x", f64[1, 1, 4, 5])
            if recompute is None:
                y = g.interpolate(x, size=(6, 6), mode="bilinear")
            else:
                y = g.interpolate(
                    x, scale_factor=(1.7, 1.3), mode="bilinear",
                    recompute_scale_factor=recompute,
                )
            g.output(y, "y")
            grads.append(_analytic_grad(g, {"x": xs}, ["x"])[0])
        np.testing.assert_allclose(grads[0], grads[1], rtol=0.0, atol=1e-12)

    def test_size_and_scale_factor_are_mutually_exclusive(self):
        g = Graph("interp_size_and_scale")
        x = g.input("x", f64[1, 1, 4, 5])
        with self.assertRaises(ValueError):
            g.interpolate(x, size=(6, 6), scale_factor=(1.7, 1.3),
                          mode="bilinear")

    def test_device_geometry_parse_matches_reference(self):
        # 设备调度层的解析是纯 Python，无 GPU 也能验证：互斥、recompute 与
        # align 回退到 size 口径都要与参考层一致。
        from aetherflow.backends.base import BackendCapabilityError
        from aetherflow.backends.device_pool import _interp_geometry

        self.assertEqual(
            _interp_geometry({"size": (6, 6)}, "t", 4, 5),
            ("nearest", False, 6, 6, None, None, False),
        )
        got = _interp_geometry({"scale_factor": (1.7, 1.3)}, "t", 4, 5)
        self.assertEqual(got[:4], ("nearest", False, 6, 6))
        self.assertAlmostEqual(got[4], 1.0 / 1.7, places=7)
        self.assertAlmostEqual(got[5], 1.0 / 1.3, places=7)
        fallback = (
            {"scale_factor": (1.7, 1.3), "recompute_scale_factor": True},
            {"scale_factor": (1.7, 1.3), "mode": "bilinear", "align_corners": True},
        )
        for attrs in fallback:
            with self.subTest(attrs=attrs):
                oh, ow, rh, rw = _interp_geometry(attrs, "t", 4, 5)[2:6]
                self.assertEqual((oh, ow), (6, 6))
                self.assertIsNone(rh)
                self.assertIsNone(rw)
        with self.assertRaises(BackendCapabilityError):
            _interp_geometry(
                {"size": (6, 6), "scale_factor": (1.7, 1.3)}, "t", 4, 5
            )

    def test_device_geometry_scale_identity_axis(self):
        # 设备端的 RH/RW 必须与参考层的 out==in 口径一致，否则同一条图在
        # CPU（设备调度）与参考后端上会给出不同结果。
        from aetherflow.backends.device_pool import _interp_geometry

        # in=(4,5)、sf=(1.2,1.5) → out=(4,7)：H 轴 floor(4*1.2)==4 恒等。
        for mode in ("nearest", "bilinear"):
            got = _interp_geometry(
                {"scale_factor": (1.2, 1.5), "mode": mode}, "t", 4, 5
            )
            self.assertEqual(got[2], 4)
            self.assertEqual(got[4], 1.0)
            self.assertAlmostEqual(got[5], 1.0 / 1.5)
        # 非抗锯齿 bicubic 没有这条早退。
        got = _interp_geometry(
            {"scale_factor": (1.2, 1.5), "mode": "bicubic"}, "t", 4, 5
        )
        self.assertAlmostEqual(got[4], 1.0 / 1.2)
        # 抗锯齿的 bilinear / bicubic 同样原样。
        for mode in ("bilinear", "bicubic"):
            got = _interp_geometry(
                {"scale_factor": (1.2, 1.5), "mode": mode, "antialias": True},
                "t", 4, 5,
            )
            self.assertEqual(got[4], 1.0)
            self.assertAlmostEqual(got[5], 1.0 / 1.5)

    def test_antialias_forward_matches_independent_implementation(self):
        rng = np.random.default_rng(53)
        cases = (
            ((2, 3, 8, 9), {"size": (4, 5)}, "bilinear"),
            ((2, 3, 8, 9), {"size": (4, 5)}, "bicubic"),
            ((2, 3, 4, 5), {"size": (7, 6)}, "bilinear"),
            ((2, 3, 4, 5), {"size": (7, 6)}, "bicubic"),
            ((1, 2, 6, 6), {"size": (3, 9)}, "bilinear"),
            ((2, 3, 9, 7), {"scale_factor": (0.5, 0.6)}, "bilinear"),
            ((2, 3, 9, 7), {"scale_factor": (0.5, 0.6)}, "bicubic"),
            ((2, 3, 9, 7),
             {"scale_factor": (0.5, 0.6), "recompute_scale_factor": True},
             "bilinear"),
        )
        for shape, kw, mode in cases:
            with self.subTest(shape=shape, kw=kw, mode=mode):
                xs = rng.standard_normal(shape)
                g = Graph(f"aa_{mode}_{kw}")
                x = g.input("x", f64[shape])
                g.output(g.interpolate(x, mode=mode, antialias=True, **kw), "y")
                got = _run(g, {"x": xs})["y"]
                expect = _aa_reference(xs, mode=mode, **kw)
                np.testing.assert_allclose(got, expect, rtol=0.0, atol=1e-9)

    def test_antialias_bilinear_upsample_equals_plain(self):
        # k = max(s, 1)：上采样时核不展宽，抗锯齿双线性应与普通双线性逐位相同。
        rng = np.random.default_rng(59)
        xs = rng.standard_normal((2, 3, 5, 6))
        outs = []
        for aa in (False, True):
            g = Graph(f"aa_up_compare_{aa}")
            x = g.input("x", f64[2, 3, 5, 6])
            g.output(g.interpolate(x, size=(11, 9), mode="bilinear",
                                   antialias=aa), "y")
            outs.append(_run(g, {"x": xs})["y"])
        np.testing.assert_allclose(outs[0], outs[1], rtol=0.0, atol=1e-12)

    def test_antialias_forward_differs_from_plain_on_downsample(self):
        # 缩小时核展宽，结果必须与普通双线性不同——否则说明 antialias 被忽略。
        rng = np.random.default_rng(61)
        xs = rng.standard_normal((1, 2, 9, 9))
        vals = []
        for aa in (False, True):
            g = Graph(f"aa_down_compare_{aa}")
            x = g.input("x", f64[1, 2, 9, 9])
            g.output(g.interpolate(x, size=(3, 3), mode="bilinear",
                                   antialias=aa), "y")
            vals.append(_run(g, {"x": xs})["y"])
        self.assertGreater(float(np.max(np.abs(vals[0] - vals[1]))), 1e-3)

    def test_antialias_grad_matches_finite_difference(self):
        rng = np.random.default_rng(67)
        for mode in ("bilinear", "bicubic"):
            with self.subTest(mode=mode):
                xs = rng.standard_normal((1, 2, 4, 5))
                g = Graph(f"aa_grad_{mode}")
                x = g.input("x", f64[1, 2, 4, 5])
                g.output(g.interpolate(x, size=(3, 3), mode=mode,
                                       antialias=True), "y")
                feed = {"x": xs}
                ana = _analytic_grad(g, feed, ["x"])[0]
                num = _numeric_grad(g, feed, "x")
                np.testing.assert_allclose(ana, num, rtol=0.0, atol=1e-5)

    def test_rejects_antialias_with_nearest(self):
        g = Graph("aa_bad_nearest")
        x = g.input("x", f64[1, 1, 4, 5])
        with self.assertRaises(ValueError):
            g.interpolate(x, size=(3, 3), mode="nearest", antialias=True)

    def test_rejects_antialias_with_align_corners(self):
        g = Graph("aa_bad_align")
        x = g.input("x", f64[1, 1, 4, 5])
        with self.assertRaises(ValueError):
            g.interpolate(x, size=(3, 3), mode="bilinear",
                          align_corners=True, antialias=True)

    def test_antialias_device_geometry(self):
        from aetherflow.backends.base import BackendCapabilityError
        from aetherflow.backends.device_pool import _interp_geometry

        got = _interp_geometry(
            {"size": (4, 5), "mode": "bilinear", "antialias": True}, "t", 8, 9
        )
        self.assertEqual(got[:4], ("bilinear", False, 4, 5))
        self.assertAlmostEqual(got[4], 8 / 4)
        self.assertAlmostEqual(got[5], 9 / 5)
        self.assertTrue(got[6])

        got = _interp_geometry(
            {"scale_factor": (0.5, 0.6), "mode": "bicubic", "antialias": True},
            "t", 9, 7,
        )
        self.assertEqual(got[:2], ("bicubic", False))
        self.assertAlmostEqual(got[4], 2.0)
        self.assertAlmostEqual(got[5], 1.0 / 0.6)
        self.assertTrue(got[6])

        with self.assertRaises(BackendCapabilityError):
            _interp_geometry(
                {"size": (3, 3), "mode": "nearest", "antialias": True}, "t", 4, 5
            )
        with self.assertRaises(BackendCapabilityError):
            _interp_geometry(
                {"size": (3, 3), "mode": "bilinear", "align_corners": True,
                 "antialias": True},
                "t", 4, 5,
            )

    def test_rejects_bad_recompute_flag(self):
        for bad in (1, 0, "yes", 1.0):
            g = Graph(f"interp_bad_recompute_{bad!r}")
            x = g.input("x", f64[1, 1, 4, 5])
            with self.assertRaises((TypeError, ValueError)):
                g.interpolate(x, scale_factor=(1.7, 1.3),
                              recompute_scale_factor=bad, mode="bilinear")

    def test_rejects_bad_scale_factor(self):
        for bad in (0, -1.5, float("inf"), float("nan"), True,
                    (0.0, 1.0), (1.0, 2.0, 3.0), "big"):
            g = Graph(f"interp_bad_scale_{bad!r}")
            x = g.input("x", f64[1, 1, 4, 4])
            with self.assertRaises((TypeError, ValueError)):
                g.interpolate(x, scale_factor=bad, mode="bilinear")

    def test_scale_requires_static_hw(self):
        g = Graph("interp_scale_symbolic")
        x = g.input("x", f64[1, 1, "H", 4])
        with self.assertRaises(ValueError):
            g.interpolate(x, scale_factor=1.5, mode="bilinear")

    def test_rejects_scale_with_empty_output(self):
        g = Graph("interp_scale_empty")
        x = g.input("x", f64[1, 1, 4, 4])
        with self.assertRaises(ValueError):
            g.interpolate(x, scale_factor=0.1, mode="bilinear")

    def test_align_corners_changes_the_result(self):
        rng = np.random.default_rng(32)
        xs = rng.standard_normal((1, 1, 3, 3))
        outs = []
        for align in (False, True):
            g = Graph(f"interp_align_{align}")
            x = g.input("x", f64[1, 1, 3, 3])
            g.output(
                g.interpolate(x, size=(5, 5), mode="bilinear", align_corners=align), "y"
            )
            outs.append(_run(g, {"x": xs})["y"])
        self.assertGreater(np.max(np.abs(outs[0] - outs[1])), 1e-3)

    def test_bilinear_and_bicubic_gradient_matches_numeric(self):
        rng = np.random.default_rng(33)
        xs = rng.standard_normal((1, 2, 4, 5))
        for mode in ("bilinear", "bicubic"):
            for align in (False, True):
                for size in ((7, 6), (3, 2)):
                    with self.subTest(mode=mode, align_corners=align, size=size):
                        g = Graph(f"interp_grad_{mode}_{align}_{size[0]}")
                        x = g.input("x", f64[1, 2, 4, 5])
                        g.output(
                            g.interpolate(
                                x, size=size, mode=mode, align_corners=align
                            ),
                            "y",
                        )
                        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
                        np.testing.assert_allclose(
                            dx, _numeric_grad(g, {"x": xs}, "x"), atol=1e-6
                        )

    def test_nearest_gradient_counts_repeats(self):
        rng = np.random.default_rng(34)
        xs = rng.standard_normal((1, 1, 2, 2))
        g = Graph("interp_nearest_grad")
        x = g.input("x", f64[1, 1, 2, 2])
        g.output(g.interpolate(x, size=(3, 3), mode="nearest"), "y")
        (dx,) = _analytic_grad(g, {"x": xs}, ["x"])
        # 9 个输出格按 floor 映射：左上 4 次、右上 2 次、左下 2 次、右下 1 次
        expect = np.array([[[[4.0, 2.0], [2.0, 1.0]]]])
        np.testing.assert_allclose(dx, expect, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(dx, _numeric_grad(g, {"x": xs}, "x"), atol=1e-6)

    def test_single_pixel_input_broadcasts(self):
        xs = np.array([[[[2.5]]]])
        for mode in ("nearest", "bilinear", "bicubic"):
            with self.subTest(mode=mode):
                g = Graph(f"interp_single_{mode}")
                x = g.input("x", f64[1, 1, 1, 1])
                g.output(
                    g.interpolate(x, size=(3, 4), mode=mode, align_corners=False),
                    "y",
                )
                got = _run(g, {"x": xs})["y"]
                np.testing.assert_allclose(got, np.full((1, 1, 3, 4), 2.5), atol=0.0)

    def test_bicubic_keeps_constant_image(self):
        # 权重和恒为 1（含边界 tap 重复命中），常量图放大缩小都不变。
        xs = np.full((1, 2, 4, 5), 0.75)
        for align, size in ((False, (9, 8)), (True, (3, 2)), (False, (4, 5))):
            with self.subTest(align_corners=align, size=size):
                g = Graph(f"interp_bicubic_const_{align}_{size[0]}")
                x = g.input("x", f64[1, 2, 4, 5])
                g.output(
                    g.interpolate(
                        x, size=size, mode="bicubic", align_corners=align
                    ),
                    "y",
                )
                got = _run(g, {"x": xs})["y"]
                np.testing.assert_allclose(
                    got, np.full((1, 2) + size, 0.75), rtol=0.0, atol=1e-12
                )

    def test_bicubic_boundary_taps_repeat_edge_pixels(self):
        # 2x2 -> 4x4、align_corners=False：首格 src=-0.25，i0=-1、t=0.75，
        # 四个 tap 是 [0,0,0,1]（前三个都夹到边界 0）。权重
        # (w0,w1,w2,w3)=(-0.03515625,0.26171875,0.87890625,-0.10546875)，
        # 索引 0 累计 w0+w1+w2=1.10546875、索引 1 只有 w3；权重和仍为 1。
        # 若错误地把源坐标截断到 0（t=0），首格会直接等于 x[0,0]=0。
        xs = np.array([[[[0.0, 1.0], [2.0, 3.0]]]])
        g = Graph("interp_bicubic_edge")
        x = g.input("x", f64[1, 1, 2, 2])
        g.output(g.interpolate(x, size=(4, 4), mode="bicubic"), "y")
        got = _run(g, {"x": xs})["y"]
        self.assertAlmostEqual(float(got[0, 0, 0, 0]), -0.31640625, places=9)
        # 末格镜像：taps 是 [0,1,1,1]，索引 1 累计 w0+w1+w2。
        self.assertAlmostEqual(float(got[0, 0, 3, 3]), 3.31640625, places=9)

    def test_rejects_unsupported_modes(self):
        for bad in ("linear", "trilinear", "area"):
            g = Graph(f"interp_bad_mode_{bad}")
            x = g.input("x", f64[1, 1, 4, 4])
            with self.assertRaises(ValueError):
                g.interpolate(x, size=(2, 2), mode=bad)

    def test_rejects_nearest_with_align_corners(self):
        g = Graph("interp_nearest_ac")
        x = g.input("x", f64[1, 1, 4, 4])
        with self.assertRaises(ValueError):
            g.interpolate(x, size=(2, 2), mode="nearest", align_corners=True)

    def test_rejects_non_4d_or_5d_input(self):
        for shape in ((4, 4), (2, 3, 4, 5, 6, 7)):
            g = Graph(f"interp_bad_rank_{len(shape)}")
            x = g.input("x", f64[shape])
            with self.assertRaises(ValueError):
                g.interpolate(x, size=(2, 2), mode="bilinear")

    def test_rejects_integer_input(self):
        g = Graph("interp_int_input")
        x = g.input("x", i32[1, 1, 4, 4])
        with self.assertRaises(TypeError):
            g.interpolate(x, size=(2, 2), mode="bilinear")

    def test_rejects_bad_size(self):
        for bad in (0, -3, (0, 2), (2, 2, 2)):
            g = Graph(f"interp_bad_size_{bad!r}")
            x = g.input("x", f64[1, 1, 4, 4])
            with self.assertRaises((TypeError, ValueError)):
                g.interpolate(x, size=bad, mode="bilinear")


class TestInterpolate5D(unittest.TestCase):
    """5D（NCDHW）插值：nearest / trilinear，前向、反向与拒绝边界。

    PyTorch 的 5D 只支持这两种模式；bicubic 与 antialias 都要显式拒绝，
    否则会把请求静默降成别的语义。
    """

    def test_forward_matches_independent_implementation(self):
        rng = np.random.default_rng(71)
        xs = rng.standard_normal((2, 2, 3, 4, 5))
        for mode, align, size in (
            ("nearest", False, (5, 7, 6)),
            ("nearest", False, (2, 3, 2)),
            ("trilinear", False, (5, 7, 6)),
            ("trilinear", True, (5, 7, 6)),
            ("trilinear", False, (2, 3, 2)),
        ):
            with self.subTest(mode=mode, align_corners=align, size=size):
                g = Graph(f"interp5_fwd_{mode}_{align}_{size}")
                x = g.input("x", f64[2, 2, 3, 4, 5])
                g.output(
                    g.interpolate(x, size=size, mode=mode, align_corners=align), "y"
                )
                got = _run(g, {"x": xs})["y"]
                expect = _interp_reference_5d(xs, size=size, mode=mode,
                                             align_corners=align)
                self.assertEqual(got.shape, (2, 2) + size)
                np.testing.assert_allclose(got, expect, rtol=0.0, atol=1e-9)

    def test_scale_forward_matches_independent_implementation(self):
        rng = np.random.default_rng(72)
        xs = rng.standard_normal((2, 2, 3, 4, 5))
        for mode, align, sf in (
            ("trilinear", False, (1.5, 1.2, 1.4)),
            ("trilinear", False, (0.6, 0.5, 0.8)),
            ("nearest", False, (0.6, 0.5, 0.8)),
            ("nearest", False, (1.2, 1.2, 1.2)),
            ("trilinear", True, (1.5, 1.2, 1.4)),
        ):
            with self.subTest(mode=mode, align_corners=align, sf=sf):
                g = Graph(f"interp5_scale_{mode}_{align}_{sf}")
                x = g.input("x", f64[2, 2, 3, 4, 5])
                g.output(
                    g.interpolate(x, scale_factor=sf, mode=mode,
                                  align_corners=align),
                    "y",
                )
                got = _run(g, {"x": xs})["y"]
                expect = _interp_reference_5d(xs, mode=mode, align_corners=align,
                                             scale_factor=sf)
                np.testing.assert_allclose(got, expect, rtol=0.0, atol=1e-6)

    def test_scale_axis_identity_rules(self):
        # PyTorch 实测口径：trilinear 在 floor(in*s)==in 的轴上原样拷贝；
        # nearest 没有这条早退，按 floor(dst/scale) 取源。两条都要锁住。
        xs = np.arange(4, dtype=np.float64).reshape(1, 1, 1, 4, 1)
        outs = {}
        for mode in ("nearest", "trilinear"):
            g = Graph(f"interp5_identity_{mode}")
            x = g.input("x", f64[1, 1, 1, 4, 1])
            g.output(g.interpolate(x, scale_factor=(1.0, 1.2, 1.0), mode=mode), "y")
            outs[mode] = _run(g, {"x": xs})["y"].reshape(-1)
        np.testing.assert_allclose(
            outs["trilinear"], np.array([0.0, 1.0, 2.0, 3.0]), rtol=0.0, atol=0.0
        )
        # 1/1.2 = 0.8333：floor([0, 1, 2, 3] * 0.8333) = [0, 0, 1, 2]
        np.testing.assert_allclose(
            outs["nearest"], np.array([0.0, 0.0, 1.0, 2.0]), rtol=0.0, atol=0.0
        )

    def test_recompute_scale_factor_equals_size(self):
        rng = np.random.default_rng(73)
        xs = rng.standard_normal((1, 2, 3, 4, 5))
        for mode in ("nearest", "trilinear"):
            with self.subTest(mode=mode):
                outs = []
                for recompute in (True, None):
                    g = Graph(f"interp5_recompute_{mode}_{recompute}")
                    x = g.input("x", f64[1, 2, 3, 4, 5])
                    if recompute is None:
                        y = g.interpolate(x, size=(4, 4, 6), mode=mode)
                    else:
                        y = g.interpolate(
                            x, scale_factor=(1.4, 1.2, 1.3), mode=mode,
                            recompute_scale_factor=recompute,
                        )
                    g.output(y, "y")
                    outs.append(_run(g, {"x": xs})["y"])
                np.testing.assert_allclose(outs[0], outs[1], rtol=0.0, atol=1e-12)

    def test_constant_image_keeps_value(self):
        xs = np.full((1, 2, 3, 4, 5), 0.75)
        for mode in ("nearest", "trilinear"):
            with self.subTest(mode=mode):
                g = Graph(f"interp5_const_{mode}")
                x = g.input("x", f64[1, 2, 3, 4, 5])
                g.output(g.interpolate(x, size=(5, 7, 6), mode=mode), "y")
                got = _run(g, {"x": xs})["y"]
                np.testing.assert_allclose(
                    got, np.full((1, 2, 5, 7, 6), 0.75), rtol=0.0, atol=1e-6
                )

    def test_trilinear_gradient_matches_numeric(self):
        rng = np.random.default_rng(74)
        xs = rng.standard_normal((1, 2, 3, 4, 5))
        for size in ((2, 3, 2), (5, 7, 6)):
            with self.subTest(size=size):
                g = Graph(f"interp5_grad_trilinear_{size}")
                x = g.input("x", f64[1, 2, 3, 4, 5])
                g.output(g.interpolate(x, size=size, mode="trilinear"), "y")
                feed = {"x": xs}
                (dx,) = _analytic_grad(g, feed, ["x"])
                np.testing.assert_allclose(
                    dx, _numeric_grad(g, feed, "x"), rtol=0.0, atol=1e-6
                )

    def test_nearest_gradient_counts_repeats(self):
        rng = np.random.default_rng(75)
        xs = rng.standard_normal((1, 1, 2, 2, 2))
        g = Graph("interp5_grad_nearest")
        x = g.input("x", f64[1, 1, 2, 2, 2])
        g.output(g.interpolate(x, size=(3, 3, 3), mode="nearest"), "y")
        feed = {"x": xs}
        (dx,) = _analytic_grad(g, feed, ["x"])
        # 最近邻每个输出格恰好命中一个源点，梯度总和等于 dy 元素数。
        self.assertAlmostEqual(float(dx.sum()), 27.0)
        np.testing.assert_allclose(dx, _numeric_grad(g, feed, "x"), atol=1e-6)

    def test_infer_shape_with_symbolic_batch(self):
        g = Graph("interp5_symbolic")
        x = g.input("x", f64["N", 2, 3, 4, 5])
        y = g.interpolate(x, size=(5, 7, 6), mode="trilinear")
        self.assertEqual(y.type.shape, ("N", 2, 5, 7, 6))
        # 长度 1 的空间属性按三轴展开。
        z = g.interpolate(x, size=(4,), mode="trilinear")
        self.assertEqual(z.type.shape, ("N", 2, 4, 4, 4))

    def test_single_voxel_broadcasts(self):
        xs = np.array([[[[[2.5]]]]])
        for mode in ("nearest", "trilinear"):
            with self.subTest(mode=mode):
                g = Graph(f"interp5_single_{mode}")
                x = g.input("x", f64[1, 1, 1, 1, 1])
                g.output(g.interpolate(x, size=(3, 4, 2), mode=mode), "y")
                got = _run(g, {"x": xs})["y"]
                np.testing.assert_allclose(got, np.full((1, 1, 3, 4, 2), 2.5),
                                           rtol=0.0, atol=0.0)

    def test_rejects_mode_and_antialias(self):
        for mode, extra in (
            ("bicubic", {}),
            ("trilinear", {"antialias": True}),
            ("nearest", {"antialias": True}),
        ):
            with self.subTest(mode=mode, extra=extra):
                g = Graph(f"interp5_bad_{mode}_{len(extra)}")
                x = g.input("x", f64[1, 1, 3, 4, 5])
                with self.assertRaises(ValueError):
                    g.interpolate(x, size=(2, 2, 2), mode=mode, **extra)

    def test_4d_rejects_trilinear(self):
        g = Graph("interp_trilinear_4d")
        x = g.input("x", f64[1, 1, 4, 5])
        with self.assertRaises(ValueError):
            g.interpolate(x, size=(2, 2), mode="trilinear")

    def test_rejects_bad_spatial_lengths(self):
        for attrs in (
            {"size": (2, 2)},
            {"size": (2, 2, 2, 2)},
            {"scale_factor": (1.2, 1.2)},
            {"scale_factor": (1.2, 1.2, 1.2, 1.2)},
        ):
            with self.subTest(attrs=attrs):
                g = Graph(f"interp5_bad_len_{attrs}")
                x = g.input("x", f64[1, 1, 3, 4, 5])
                with self.assertRaises(ValueError):
                    g.interpolate(x, mode="trilinear", **attrs)

    def test_rejects_integer_input(self):
        g = Graph("interp5_int_input")
        x = g.input("x", i32[1, 1, 3, 4, 5])
        with self.assertRaises(TypeError):
            g.interpolate(x, size=(2, 2, 2), mode="trilinear")

    def test_device_geometry_parse_5d(self):
        # 设备调度层的 5D 解析是纯 Python，无 GPU 也能验证：尺寸、scale 口径
        # 与 out==in 的轴规则都要与参考层一致。
        from aetherflow.backends.base import BackendCapabilityError
        from aetherflow.backends.device_pool import _interp_geometry3d

        self.assertEqual(
            _interp_geometry3d({"size": (5, 7, 6)}, "t", 3, 4, 5),
            ("nearest", False, 5, 7, 6, None, None, None),
        )
        # 长度 1 的 size / scale 按三轴展开。
        self.assertEqual(
            _interp_geometry3d({"size": (4,), "mode": "trilinear"}, "t", 3, 4, 5),
            ("trilinear", False, 4, 4, 4, None, None, None),
        )
        got = _interp_geometry3d({"scale_factor": (1.5, 1.2, 1.4)}, "t", 3, 4, 5)
        self.assertEqual(got[:5], ("nearest", False, 4, 4, 7))
        self.assertAlmostEqual(got[5], 1.0 / 1.5)
        # 5D nearest 没有 out==in 早退：OH==4==in_h 仍取 1/1.2。
        self.assertAlmostEqual(got[6], 1.0 / 1.2)
        self.assertAlmostEqual(got[7], 1.0 / 1.4)
        # trilinear 有：out==in 的轴 R=1（原样拷贝）。
        got = _interp_geometry3d(
            {"scale_factor": (1.5, 1.2, 1.4), "mode": "trilinear"}, "t", 3, 4, 5
        )
        self.assertEqual(got[6], 1.0)
        self.assertAlmostEqual(got[5], 1.0 / 1.5)
        # 两轴的恒等规则在同一个例子上对照。
        got = _interp_geometry3d(
            {"scale_factor": (1.0, 1.2, 0.9), "mode": "trilinear"}, "t", 3, 4, 5
        )
        self.assertEqual((got[5], got[6]), (1.0, 1.0))
        self.assertAlmostEqual(got[7], 1.0 / 0.9)
        got = _interp_geometry3d(
            {"scale_factor": (1.0, 1.2, 0.9)}, "t", 3, 4, 5
        )
        self.assertAlmostEqual(got[5], 1.0)
        self.assertAlmostEqual(got[6], 1.0 / 1.2)

        # align_corners / recompute 回退到 size 口径。
        for attrs in (
            {"scale_factor": (1.5, 1.2, 1.4), "recompute_scale_factor": True},
            {"scale_factor": (1.5, 1.2, 1.4), "mode": "trilinear",
             "align_corners": True},
        ):
            with self.subTest(attrs=attrs):
                got = _interp_geometry3d(attrs, "t", 3, 4, 5)
                self.assertEqual(got[2:5], (4, 4, 7))
                self.assertEqual(got[5:], (None, None, None))

        for attrs in (
            {"size": (2, 2), "mode": "trilinear"},
            {"size": (2, 2, 2, 2), "mode": "trilinear"},
            {"scale_factor": (1.2, 1.2)},
            {"size": (2, 2, 2), "mode": "bicubic"},
            {"size": (2, 2, 2), "mode": "trilinear", "antialias": True},
            {"size": (2, 2, 2), "mode": "nearest", "align_corners": True},
            {"size": (2, 2, 2), "scale_factor": (1.2, 1.2, 1.2)},
            {"scale_factor": (1.2, 1.2, 0.0)},
            {"scale_factor": (0.01, 1.0, 1.0)},
        ):
            with self.subTest(attrs=attrs):
                with self.assertRaises(BackendCapabilityError):
                    _interp_geometry3d(attrs, "t", 3, 4, 5)

    def test_device_kernels_render_5d(self):
        # 内核渲染不需要 GPU：确认符号名、5D 参数与反向的原子加站点数。
        from aetherflow.backends.cuda import codegen

        cases = (
            ("interpolate_nearest3d", {}, 0),
            ("interpolate_nearest3d", {"scale": True}, 0),
            ("interpolate_trilinear", {"align_corners": False}, 0),
            ("interpolate_trilinear", {"align_corners": True, "scale": True}, 0),
            ("interpolate_nearest3d_backward", {}, 1),
            ("interpolate_nearest3d_backward", {"scale": True}, 1),
            ("interpolate_trilinear_backward", {"align_corners": False}, 8),
            ("interpolate_trilinear_backward", {"align_corners": True,
                                                "scale": True}, 8),
        )
        for name, kw, adds in cases:
            for dtype in (np.float32, np.float16):
                with self.subTest(name=name, kw=kw, dtype=dtype):
                    src = codegen.render(
                        getattr(codegen, name + "_source")(**kw), dtype
                    )
                    self.assertIn(name, src)
                    self.assertIn("int OD", src)
                    self.assertIn("int OH", src)
                    self.assertIn("int OW", src)
                    self.assertEqual(src.count("&base["), adds)
                    if kw.get("scale"):
                        for p in ("float SD", "float SH", "float SW"):
                            self.assertIn(p, src)
                    else:
                        self.assertNotIn("float SD", src)


def _naive_conv1d(x, w, b, stride, padding, dilation, groups):
    """独立写的三重循环卷积：不看被测实现，只按定义算。"""
    n, c, length = x.shape
    o, _, k = w.shape
    cg_in = c // groups
    og = o // groups
    out_len = (length + 2 * padding - dilation * (k - 1) - 1) // stride + 1
    out = np.zeros((n, o, out_len), dtype=np.float64)
    for ni in range(n):
        for oi in range(o):
            gi = oi // og
            for li in range(out_len):
                acc = 0.0
                for ci in range(cg_in):
                    for ki in range(k):
                        pos = li * stride - padding + ki * dilation
                        if 0 <= pos < length:
                            acc += x[ni, gi * cg_in + ci, pos] * w[oi, ci, ki]
                out[ni, oi, li] = acc + (0.0 if b is None else b[oi])
    return out


def _naive_conv3d(x, w, b, stride, padding, dilation, groups):
    n, c, d, h, wd = x.shape
    o, _, kd, kh, kw = w.shape
    cg_in = c // groups
    og = o // groups
    od = (d + 2 * padding[0] - dilation[0] * (kd - 1) - 1) // stride[0] + 1
    oh = (h + 2 * padding[1] - dilation[1] * (kh - 1) - 1) // stride[1] + 1
    ow = (wd + 2 * padding[2] - dilation[2] * (kw - 1) - 1) // stride[2] + 1
    out = np.zeros((n, o, od, oh, ow), dtype=np.float64)
    for ni in range(n):
        for oi in range(o):
            gi = oi // og
            for di in range(od):
                for hi in range(oh):
                    for wi in range(ow):
                        acc = 0.0
                        for ci in range(cg_in):
                            for a in range(kd):
                                for bb in range(kh):
                                    for cc in range(kw):
                                        pos = (
                                            di * stride[0] - padding[0] + a * dilation[0],
                                            hi * stride[1] - padding[1] + bb * dilation[1],
                                            wi * stride[2] - padding[2] + cc * dilation[2],
                                        )
                                        if (0 <= pos[0] < d and 0 <= pos[1] < h
                                                and 0 <= pos[2] < wd):
                                            acc += (
                                                x[ni, gi * cg_in + ci, pos[0], pos[1], pos[2]]
                                                * w[oi, ci, a, bb, cc]
                                            )
                        out[ni, oi, di, hi, wi] = acc + (
                            0.0 if b is None else b[oi]
                        )
    return out


class TestConv1d(unittest.TestCase):
    def test_forward_matches_naive(self):
        rng = np.random.default_rng(3)
        xs = rng.standard_normal((2, 4, 11))
        ws = rng.standard_normal((6, 2, 3)) * 0.3
        bs = rng.standard_normal(6) * 0.1
        g = Graph("conv1d_forward")
        x = g.input("x", f64[2, 4, 11])
        w = g.input("w", f64[6, 2, 3])
        b = g.input("b", f64[6])
        y = g.add_node("conv1d", [x, w, b],
                       {"stride": 2, "padding": 1, "dilation": 1, "groups": 2})
        g.output(y, "y")
        got = _run(g, {"x": xs, "w": ws, "b": bs})["y"]
        want = _naive_conv1d(xs, ws, bs, 2, 1, 1, 2)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

    def test_gradient_matches_numeric(self):
        rng = np.random.default_rng(4)
        xs = rng.standard_normal((1, 3, 7))
        ws = rng.standard_normal((4, 3, 3)) * 0.3
        bs = rng.standard_normal(4) * 0.1
        g = Graph("conv1d_grad")
        x = g.input("x", f64[1, 3, 7])
        w = g.input("w", f64[4, 3, 3])
        b = g.input("b", f64[4])
        y = g.add_node("conv1d", [x, w, b], {"padding": 1})
        g.output(y, "y")
        feed = {"x": xs, "w": ws, "b": bs}
        gx, gw, gb = _analytic_grad(g, feed, ["x", "w", "b"])
        np.testing.assert_allclose(gx, _numeric_grad(g, feed, "x"), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(gw, _numeric_grad(g, feed, "w"), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(gb, _numeric_grad(g, feed, "b"), rtol=1e-6, atol=1e-7)


class TestConv3d(unittest.TestCase):
    def test_forward_matches_naive(self):
        rng = np.random.default_rng(5)
        xs = rng.standard_normal((1, 2, 4, 3, 5))
        ws = rng.standard_normal((2, 2, 2, 2, 2)) * 0.3
        bs = rng.standard_normal(2) * 0.1
        g = Graph("conv3d_forward")
        x = g.input("x", f64[1, 2, 4, 3, 5])
        w = g.input("w", f64[2, 2, 2, 2, 2])
        b = g.input("b", f64[2])
        y = g.add_node("conv3d", [x, w, b],
                       {"stride": (2, 1, 1), "padding": (1, 1, 1), "groups": 1})
        g.output(y, "y")
        got = _run(g, {"x": xs, "w": ws, "b": bs})["y"]
        want = _naive_conv3d(xs, ws, bs, (2, 1, 1), (1, 1, 1), (1, 1, 1), 1)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

    def test_gradient_matches_numeric(self):
        rng = np.random.default_rng(6)
        xs = rng.standard_normal((1, 2, 3, 3, 3))
        ws = rng.standard_normal((2, 2, 2, 2, 2)) * 0.3
        g = Graph("conv3d_grad")
        x = g.input("x", f64[1, 2, 3, 3, 3])
        w = g.input("w", f64[2, 2, 2, 2, 2])
        y = g.add_node("conv3d", [x, w], {"padding": (1, 1, 1)})
        g.output(y, "y")
        feed = {"x": xs, "w": ws}
        gx, gw = _analytic_grad(g, feed, ["x", "w"])
        np.testing.assert_allclose(gx, _numeric_grad(g, feed, "x"), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(gw, _numeric_grad(g, feed, "w"), rtol=1e-6, atol=1e-7)


class TestEinsum(unittest.TestCase):
    def test_forward_matches_numpy(self):
        rng = np.random.default_rng(7)
        a = rng.standard_normal((2, 3, 4))
        c = rng.standard_normal((2, 4))
        g = Graph("einsum_forward")
        x = g.input("a", f64[2, 3, 4])
        z = g.input("c", f64[2, 4])
        g.output(g.add_node("einsum", [x, z], {"equation": "bij,bj->bi"}), "y")
        got = _run(g, {"a": a, "c": c})["y"]
        np.testing.assert_allclose(got, np.einsum("bij,bj->bi", a, c), rtol=1e-12)

    def test_gradient_two_operands(self):
        rng = np.random.default_rng(8)
        a = rng.standard_normal((2, 3, 4))
        c = rng.standard_normal((2, 4))
        g = Graph("einsum_grad2")
        x = g.input("a", f64[2, 3, 4])
        z = g.input("c", f64[2, 4])
        g.output(g.add_node("einsum", [x, z], {"equation": "bij,bj->bi"}), "y")
        feed = {"a": a, "c": c}
        ga, gc = _analytic_grad(g, feed, ["a", "c"])
        np.testing.assert_allclose(ga, _numeric_grad(g, feed, "a"), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(gc, _numeric_grad(g, feed, "c"), rtol=1e-6, atol=1e-7)

    def test_gradient_broadcasts_summed_axis(self):
        """``ij,jk->k`` 把 i 求和掉：dA 必须沿 i 广播回原形状。"""
        rng = np.random.default_rng(9)
        a = rng.standard_normal((3, 4))
        c = rng.standard_normal((4, 5))
        g = Graph("einsum_grad_missing")
        x = g.input("a", f64[3, 4])
        z = g.input("c", f64[4, 5])
        g.output(g.add_node("einsum", [x, z], {"equation": "ij,jk->k"}), "y")
        feed = {"a": a, "c": c}
        ga, gc = _analytic_grad(g, feed, ["a", "c"])
        np.testing.assert_allclose(ga, _numeric_grad(g, feed, "a"), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(gc, _numeric_grad(g, feed, "c"), rtol=1e-6, atol=1e-7)

    def test_gradient_single_operand_transpose(self):
        rng = np.random.default_rng(10)
        a = rng.standard_normal((3, 4))
        g = Graph("einsum_grad1")
        x = g.input("a", f64[3, 4])
        g.output(g.add_node("einsum", [x], {"equation": "ij->ji"}), "y")
        feed = {"a": a}
        (ga,) = _analytic_grad(g, feed, ["a"])
        np.testing.assert_allclose(ga, _numeric_grad(g, feed, "a"), rtol=1e-6, atol=1e-7)

    def test_forward_three_operands(self):
        rng = np.random.default_rng(14)
        a = rng.standard_normal((2, 3))
        b = rng.standard_normal((3, 4))
        c = rng.standard_normal((4, 5))
        g = Graph("einsum_three")
        x = g.input("a", f64[2, 3])
        y = g.input("b", f64[3, 4])
        z = g.input("c", f64[4, 5])
        g.output(
            g.add_node("einsum", [x, y, z], {"equation": "ij,jk,kl->il"}), "out"
        )
        got = _run(g, {"a": a, "b": b, "c": c})["out"]
        np.testing.assert_allclose(got, np.einsum("ij,jk,kl->il", a, b, c), rtol=1e-12)

    def test_three_operand_vjp_is_refused(self):
        """前向支持任意多操作数，反向只到 1–2：第三个要显式拒绝而不是算错。"""
        g = Graph("einsum_three_grad")
        x = g.input("a", f64[2, 3])
        y = g.input("b", f64[3, 4])
        z = g.input("c", f64[4, 5])
        g.output(g.add_node("einsum", [x, y, z], {"equation": "ij,jk,kl->il"}), "out")
        with self.assertRaises(NoGradientError):
            backward(g, wrt=[x, y, z])

    def test_ellipsis_batched_matmul(self):
        rng = np.random.default_rng(15)
        a = rng.standard_normal((2, 3, 4))
        b = rng.standard_normal((2, 4, 5))
        g = Graph("einsum_ellipsis")
        x = g.input("a", f64[2, 3, 4])
        y = g.input("b", f64[2, 4, 5])
        g.output(
            g.add_node("einsum", [x, y], {"equation": "...ij,...jk->...ik"}), "out"
        )
        self.assertEqual(g.outputs[0].type, f64[2, 3, 5])
        got = _run(g, {"a": a, "b": b})["out"]
        np.testing.assert_allclose(got, np.einsum("...ij,...jk->...ik", a, b), rtol=1e-12)

    def test_ellipsis_shorter_operand_aligns_right(self):
        rng = np.random.default_rng(16)
        a = rng.standard_normal((2, 3, 4))
        b = rng.standard_normal((4, 5))
        g = Graph("einsum_ellipsis_short")
        x = g.input("a", f64[2, 3, 4])
        y = g.input("b", f64[4, 5])
        g.output(g.add_node("einsum", [x, y], {"equation": "...ij,jk->...ik"}), "out")
        self.assertEqual(g.outputs[0].type, f64[2, 3, 5])
        got = _run(g, {"a": a, "b": b})["out"]
        np.testing.assert_allclose(got, np.einsum("...ij,jk->...ik", a, b), rtol=1e-12)

    def test_ellipsis_transpose(self):
        rng = np.random.default_rng(17)
        a = rng.standard_normal((2, 3, 4))
        g = Graph("einsum_ellipsis_transpose")
        x = g.input("a", f64[2, 3, 4])
        g.output(g.add_node("einsum", [x], {"equation": "...ij->...ji"}), "out")
        self.assertEqual(g.outputs[0].type, f64[2, 4, 3])
        np.testing.assert_allclose(
            _run(g, {"a": a})["out"], np.einsum("...ij->...ji", a), rtol=1e-12
        )

    def test_ellipsis_sums_explicit_axes(self):
        rng = np.random.default_rng(18)
        a = rng.standard_normal((2, 3, 4))
        g = Graph("einsum_ellipsis_sum")
        x = g.input("a", f64[2, 3, 4])
        g.output(g.add_node("einsum", [x], {"equation": "...ij->..."}), "out")
        self.assertEqual(g.outputs[0].type, f64[2])
        np.testing.assert_allclose(
            _run(g, {"a": a})["out"], np.einsum("...ij->...", a), rtol=1e-12
        )

    def test_ellipsis_output_must_keep_it(self):
        """与 numpy 一致：输出不写 ``...`` 时不能把省略号维求和掉。"""
        g = Graph("einsum_ellipsis_drop")
        x = g.input("a", f64[2, 3, 4])
        with self.assertRaises(ValueError):
            g.add_node("einsum", [x], {"equation": "...ij->ij"})

    def test_ellipsis_rejects_unequal_batch(self):
        g = Graph("einsum_ellipsis_bad")
        x = g.input("a", f64[2, 3, 4])
        y = g.input("b", f64[3, 4, 5])
        with self.assertRaises(ValueError):
            g.add_node("einsum", [x, y], {"equation": "...ij,...jk->...ik"})

    def test_ellipsis_rejects_more_explicit_than_rank(self):
        g = Graph("einsum_ellipsis_rank")
        x = g.input("a", f64[3, 3])
        with self.assertRaises(ValueError):
            g.add_node("einsum", [x], {"equation": "...ijk->ijk"})

    def test_ellipsis_vjp_is_refused(self):
        g = Graph("einsum_ellipsis_grad")
        x = g.input("a", f64[2, 3, 4])
        y = g.input("b", f64[2, 4, 5])
        g.output(
            g.add_node("einsum", [x, y], {"equation": "...ij,...jk->...ik"}), "out"
        )
        with self.assertRaises(NoGradientError):
            backward(g, wrt=[x, y])

    def test_diagonal_via_repeated_subscript(self):
        rng = np.random.default_rng(19)
        a = rng.standard_normal((3, 3))
        g = Graph("einsum_diag")
        x = g.input("a", f64[3, 3])
        g.output(g.add_node("einsum", [x], {"equation": "ii->i"}), "out")
        self.assertEqual(g.outputs[0].type, f64[3])
        np.testing.assert_allclose(
            _run(g, {"a": a})["out"], np.einsum("ii->i", a), rtol=1e-12
        )

    def test_trace_via_repeated_subscript(self):
        rng = np.random.default_rng(20)
        a = rng.standard_normal((3, 3))
        g = Graph("einsum_trace")
        x = g.input("a", f64[3, 3])
        g.output(g.add_node("einsum", [x], {"equation": "ii->"}), "out")
        self.assertEqual(g.outputs[0].type, f64[()])
        np.testing.assert_allclose(
            _run(g, {"a": a})["out"], np.einsum("ii->", a), rtol=1e-12
        )

    def test_repeated_subscript_requires_equal_dims(self):
        g = Graph("einsum_diag_bad")
        x = g.input("a", f64[2, 3])
        with self.assertRaises(ValueError):
            g.add_node("einsum", [x], {"equation": "ii->i"})

    def test_repeated_subscript_vjp_is_refused(self):
        g = Graph("einsum_diag_grad")
        x = g.input("a", f64[3, 3])
        g.output(g.add_node("einsum", [x], {"equation": "ii->i"}), "out")
        with self.assertRaises(NoGradientError):
            backward(g, wrt=[x])

    def test_rejects_unsupported_equations(self):
        for equation, note in (
            ("...i...->i", "同一操作数内两个省略号"),
            ("ij->ii", "输出下标重复"),
            ("i->ij", "输出下标不在任何输入里"),
            ("ij,jk", "没有 ->"),
        ):
            with self.subTest(equation=equation, note=note):
                g = Graph("einsum_bad")
                x = g.input("a", f64[3, 3])
                with self.assertRaises((ValueError, TypeError)):
                    g.output(g.add_node("einsum", [x], {"equation": equation}), "y")


class TestOneHot(unittest.TestCase):
    def test_forward(self):
        idx = np.array([[0, 2, 1]], dtype=np.int32)
        g = Graph("one_hot")
        x = g.input("idx", i32[1, 3])
        g.output(g.add_node("one_hot", [x], {"num_classes": 4}), "y")
        got = _run(g, {"idx": idx})["y"]
        want = np.zeros((1, 3, 4), dtype=np.int32)
        for j, v in enumerate(idx[0]):
            want[0, j, v] = 1
        np.testing.assert_array_equal(got, want)

    def test_out_of_range_rejected(self):
        g = Graph("one_hot_bad")
        x = g.input("idx", i32[2])
        g.output(g.add_node("one_hot", [x], {"num_classes": 3}), "y")
        with self.assertRaises(ValueError):
            _run(g, {"idx": np.array([0, 3], dtype=np.int32)})

    def test_indices_get_no_gradient(self):
        g = Graph("one_hot_grad")
        x = g.input("idx", i32[2])
        f = g.input("f", f64[2, 3])
        hot = g.add_node("one_hot", [x], {"num_classes": 3})
        y = g.add_node("mul", [f, g.cast(hot, dtype=f64)])
        g.output(y, "y")
        with self.assertRaises(NoGradientError):
            backward(g, wrt=[x])


if __name__ == "__main__":
    unittest.main()
