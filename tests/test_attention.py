"""融合 attention 的语义与反向验收。

三条判据：

1. **前向**与一份独立写的 numpy 实现（``softmax(q k^T * scale [+ mask]) @ v``）
   逐点一致，覆盖批维、交叉注意力（S != T）、加性 mask 与 dropout。
2. **反向**与中心差分一致。用 f64 构图：差分的噪声随精度平方增长，f32 下
   "规则写错"和"精度不够"会混在一起。
3. **构件层**：``fused_attention=True`` 的 Block / decoder 与手工拼的
   ``matmul + softmax + dropout`` 逐位对齐——融合必须是实现替换，
   不能夹带语义漂移。
"""

import unittest
from contextlib import contextmanager

import numpy as np

from aetherflow import (
    Graph,
    ReferenceBackend,
    backward,
    f32,
    f64,
    plan_memory,
    verify,
    verify_portable_only,
)
from aetherflow.ir import grad_rules
from aetherflow.models import (
    BlockSpec,
    TransformerSpec,
    build_transformer,
    build_transformer_block,
    causal_mask_bias,
)

BACKEND = ReferenceBackend()


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------


def _run(graph, feed):
    return BACKEND.execute(graph, feed)


def _numpy_attention(q, k, v, scale=1.0, mask=None, causal=False):
    """独立写的语义定义：逐行实现，不借用被测代码的任何中间量。"""
    if q.shape[:-2] != k.shape[:-2]:
        # GQA：kv 头按组重复到 q 的头数，再走统一计算。
        group = q.shape[-3] // k.shape[-3]
        k = np.repeat(k, group, axis=-3)
        v = np.repeat(v, group, axis=-3)
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    if mask is not None:
        scores = scores + mask
    if causal:
        s_len, t_len = scores.shape[-2], scores.shape[-1]
        # 右下对齐，与 ir/ops.py 的参考实现同一条定义。
        blocked = np.arange(t_len)[None, :] > (
            np.arange(s_len)[:, None] + (t_len - s_len)
        )
        scores = np.where(blocked, np.finfo(scores.dtype).min / 4.0, scores)
    m = np.max(scores, axis=-1, keepdims=True)
    e = np.exp(scores - m)
    p = e / np.sum(e, axis=-1, keepdims=True)
    return np.matmul(p, v)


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
    full[seed] = np.ones(
        tuple(int(d) for d in graph.outputs[0].type.shape), dtype=np.float64
    )
    out = _run(bwd, full)
    return [out[f"d{n}"] for n in names]


# --------------------------------------------------------------------------
# 前向
# --------------------------------------------------------------------------


class TestAttentionForward(unittest.TestCase):
    def _build(self, q_shape, k_shape, v_shape, *, mask_shape=None, scale=1.0,
               dropout=0.0, seed=0, dtype=f64):
        g = Graph("attn")
        q = g.input("q", dtype[q_shape])
        k = g.input("k", dtype[k_shape])
        v = g.input("v", dtype[v_shape])
        args = [q, k, v]
        if mask_shape is not None:
            args.append(g.input("mask", dtype[mask_shape]))
        g.output(g.attention(*args, scale=scale, dropout=dropout, seed=seed), "y")
        return g

    def _feed(self, seed=0, **extra):
        rng = np.random.default_rng(seed)
        feed = {
            "q": rng.standard_normal((2, 2, 3, 2)),
            "k": rng.standard_normal((2, 2, 3, 2)),
            "v": rng.standard_normal((2, 2, 3, 2)),
        }
        feed.update(extra)
        return feed

    def test_matches_numpy(self):
        g = self._build((2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2), scale=0.5)
        feed = self._feed(1)
        want = _numpy_attention(feed["q"], feed["k"], feed["v"], scale=0.5)
        np.testing.assert_allclose(_run(g, feed)["y"], want, rtol=1e-12)

    def test_cross_attention_lengths(self):
        """q 的序列长度与 k/v 可以不同，输出长度跟着 q 走。"""
        g = self._build((2, 2, 3, 2), (2, 2, 5, 2), (2, 2, 5, 2), scale=0.5)
        rng = np.random.default_rng(2)
        feed = {
            "q": rng.standard_normal((2, 2, 3, 2)),
            "k": rng.standard_normal((2, 2, 5, 2)),
            "v": rng.standard_normal((2, 2, 5, 2)),
        }
        want = _numpy_attention(feed["q"], feed["k"], feed["v"], scale=0.5)
        self.assertEqual(want.shape, (2, 2, 3, 2))
        np.testing.assert_allclose(_run(g, feed)["y"], want, rtol=1e-12)

    def test_value_dim_may_differ(self):
        g = self._build((2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 4), scale=0.5)
        rng = np.random.default_rng(3)
        feed = {
            "q": rng.standard_normal((2, 2, 3, 2)),
            "k": rng.standard_normal((2, 2, 3, 2)),
            "v": rng.standard_normal((2, 2, 3, 4)),
        }
        want = _numpy_attention(feed["q"], feed["k"], feed["v"], scale=0.5)
        self.assertEqual(want.shape, (2, 2, 3, 4))
        np.testing.assert_allclose(_run(g, feed)["y"], want, rtol=1e-12)

    def test_zero_mask_changes_nothing(self):
        plain_g = self._build((2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2), scale=0.5)
        masked_g = self._build(
            (2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2),
            mask_shape=(2, 2, 3, 3), scale=0.5,
        )
        feed = self._feed(4)
        masked_feed = dict(feed, mask=np.zeros((2, 2, 3, 3)))
        np.testing.assert_allclose(
            _run(masked_g, masked_feed)["y"], _run(plain_g, feed)["y"], rtol=1e-14
        )

    def test_causal_mask_matches_numpy(self):
        g = self._build(
            (2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2),
            mask_shape=(1, 1, 3, 3), scale=0.5,
        )
        feed = self._feed(5, mask=causal_mask_bias(3).astype(np.float64))
        want = _numpy_attention(
            feed["q"], feed["k"], feed["v"], scale=0.5, mask=feed["mask"]
        )
        np.testing.assert_allclose(_run(g, feed)["y"], want, rtol=1e-12)

    def test_causal_mask_blocks_future_values(self):
        """改最后一个位置的 v，前面位置的输出必须逐位不变。"""
        g = self._build(
            (2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2),
            mask_shape=(1, 1, 3, 3), scale=0.5,
        )
        feed = self._feed(6, mask=causal_mask_bias(3).astype(np.float64))
        base = _run(g, feed)["y"]
        perturbed = dict(feed)
        perturbed["v"] = feed["v"].copy()
        perturbed["v"][:, :, -1] += 5.0
        np.testing.assert_array_equal(_run(g, perturbed)["y"][:, :, :-1], base[:, :, :-1])

    def test_dropout_is_deterministic(self):
        g = self._build((2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2), dropout=0.5, seed=7)
        feed = self._feed(7)
        np.testing.assert_array_equal(_run(g, feed)["y"], _run(g, feed)["y"])

    def test_dropout_changes_result(self):
        plain = self._build((2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2))
        drop = self._build(
            (2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2), dropout=0.5, seed=7
        )
        feed = self._feed(8)
        self.assertFalse(np.allclose(_run(plain, feed)["y"], _run(drop, feed)["y"]))

    def test_symbolic_batch_builds_and_differentiates(self):
        """批维是符号时也能构图、也能展开反向：attention 的反向没有广播归约。"""
        g = Graph("attn_sym")
        q = g.input("q", f32["B", 2, 3, 2])
        k = g.input("k", f32["B", 2, 3, 2])
        v = g.input("v", f32["B", 2, 3, 2])
        y = g.attention(q, k, v, scale=0.5)
        self.assertEqual(y.type, f32["B", 2, 3, 2])
        g.output(y, "y")
        bwd = backward(g)
        self.assertEqual(verify(bwd), [])


# --------------------------------------------------------------------------
# 反向
# --------------------------------------------------------------------------


class TestAttentionBackward(unittest.TestCase):
    def _build(self, q_shape, k_shape, v_shape, *, mask_shape=None, scale=0.5,
               dropout=0.0, seed=0):
        g = Graph("attn")
        q = g.input("q", f64[q_shape])
        k = g.input("k", f64[k_shape])
        v = g.input("v", f64[v_shape])
        args = [q, k, v]
        if mask_shape is not None:
            args.append(g.input("mask", f64[mask_shape]))
        g.output(g.attention(*args, scale=scale, dropout=dropout, seed=seed), "y")
        return g

    def test_gradient_matches_numeric(self):
        g = self._build((2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2))
        rng = np.random.default_rng(10)
        feed = {
            "q": rng.standard_normal((2, 2, 3, 2)),
            "k": rng.standard_normal((2, 2, 3, 2)),
            "v": rng.standard_normal((2, 2, 3, 2)),
        }
        dq, dk, dv = _analytic_grad(g, feed, ["q", "k", "v"])
        for name, got in (("q", dq), ("k", dk), ("v", dv)):
            np.testing.assert_allclose(got, _numeric_grad(g, feed, name), atol=1e-7)

    def test_cross_attention_gradient(self):
        g = self._build((2, 2, 3, 2), (2, 2, 4, 2), (2, 2, 4, 2))
        rng = np.random.default_rng(11)
        feed = {
            "q": rng.standard_normal((2, 2, 3, 2)),
            "k": rng.standard_normal((2, 2, 4, 2)),
            "v": rng.standard_normal((2, 2, 4, 2)),
        }
        dq, dk, dv = _analytic_grad(g, feed, ["q", "k", "v"])
        for name, got in (("q", dq), ("k", dk), ("v", dv)):
            np.testing.assert_allclose(got, _numeric_grad(g, feed, name), atol=1e-7)

    def test_mask_with_matching_shape_gets_gradient(self):
        g = self._build(
            (2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2), mask_shape=(2, 2, 3, 3)
        )
        rng = np.random.default_rng(12)
        feed = {
            "q": rng.standard_normal((2, 2, 3, 2)),
            "k": rng.standard_normal((2, 2, 3, 2)),
            "v": rng.standard_normal((2, 2, 3, 2)),
            "mask": rng.standard_normal((2, 2, 3, 3)) * 0.1,
        }
        dmask, = _analytic_grad(g, feed, ["mask"])
        np.testing.assert_allclose(dmask, _numeric_grad(g, feed, "mask"), atol=1e-7)

    def test_broadcast_mask_gradient_sums_over_batch(self):
        """典型因果掩码（1,1,S,S）广播到 (B,H,S,S)：梯度要沿广播轴求和。

        旧规则用"形状完全相同才给梯度"，把这个输入当成常量返回 None；但加性
        偏置的数学梯度是确定的，能不能训练该由调用者决定（不放进优化器即可），
        不该由算子替它判断角色。
        """
        g = self._build(
            (2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2), mask_shape=(1, 1, 3, 3)
        )
        rng = np.random.default_rng(13)
        feed = {
            "q": rng.standard_normal((2, 2, 3, 2)),
            "k": rng.standard_normal((2, 2, 3, 2)),
            "v": rng.standard_normal((2, 2, 3, 2)),
            "mask": causal_mask_bias(3).astype(np.float64),
        }
        dmask, = _analytic_grad(g, feed, ["mask"])
        self.assertEqual(dmask.shape, (1, 1, 3, 3))
        np.testing.assert_allclose(dmask, _numeric_grad(g, feed, "mask"), atol=1e-7)

        # 默认 wrt 现在包含 mask，不该再抛 NoGradientError
        self.assertIn("dmask", backward(g).output_names)

        dq, dk, dv = _analytic_grad(g, feed, ["q", "k", "v"])
        for name, got in (("q", dq), ("k", dk), ("v", dv)):
            np.testing.assert_allclose(got, _numeric_grad(g, feed, name), atol=1e-7)

    def test_dropout_gradient_matches_numeric(self):
        g = self._build(
            (2, 2, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2), dropout=0.5, seed=3
        )
        rng = np.random.default_rng(14)
        feed = {
            "q": rng.standard_normal((2, 2, 3, 2)),
            "k": rng.standard_normal((2, 2, 3, 2)),
            "v": rng.standard_normal((2, 2, 3, 2)),
        }
        dq, dk, dv = _analytic_grad(g, feed, ["q", "k", "v"])
        for name, got in (("q", dq), ("k", dk), ("v", dv)):
            np.testing.assert_allclose(got, _numeric_grad(g, feed, name), atol=1e-7)


# --------------------------------------------------------------------------
# 构图期校验
# --------------------------------------------------------------------------


class TestAttentionValidation(unittest.TestCase):
    def _inputs(self, q_shape=(2, 2, 3, 2), k_shape=(2, 2, 3, 2), v_shape=(2, 2, 3, 2)):
        g = Graph("bad")
        return g, g.input("q", f32[q_shape]), g.input("k", f32[k_shape]), g.input("v", f32[v_shape])

    def test_batch_dims_must_match(self):
        g, q, k, v = self._inputs(q_shape=(2, 2, 3, 2), k_shape=(3, 2, 3, 2))
        with self.assertRaises(ValueError):
            g.attention(q, k, v)

    def test_head_dim_must_match(self):
        g, q, k, v = self._inputs(k_shape=(2, 2, 3, 4))
        with self.assertRaises(ValueError):
            g.attention(q, k, v)

    def test_kv_length_must_match(self):
        g, q, k, v = self._inputs(v_shape=(2, 2, 4, 2))
        with self.assertRaises(ValueError):
            g.attention(q, k, v)

    def test_dtype_must_match(self):
        g = Graph("bad")
        q = g.input("q", f32[2, 2, 3, 2])
        k = g.input("k", f64[2, 2, 3, 2])
        v = g.input("v", f32[2, 2, 3, 2])
        with self.assertRaises(TypeError):
            g.attention(q, k, v)

    def test_mask_dtype_must_match(self):
        g, q, k, v = self._inputs()
        mask = g.input("mask", f64[1, 1, 3, 3])
        with self.assertRaises(TypeError):
            g.attention(q, k, v, mask)

    def test_mask_last_dim_must_match(self):
        g, q, k, v = self._inputs()
        mask = g.input("mask", f32[1, 1, 3, 4])
        with self.assertRaises(ValueError):
            g.attention(q, k, v, mask)

    def test_dropout_range(self):
        g, q, k, v = self._inputs()
        with self.assertRaises(ValueError):
            g.attention(q, k, v, dropout=1.0)

    def test_input_count(self):
        g, q, k, v = self._inputs()
        with self.assertRaises(ValueError):
            g.attention(q, k)

    def test_head_count_must_be_multiple_of_kv(self):
        """GQA 只允许整数倍：3 个 q 头配 2 个 kv 头必须拒绝。"""
        g, q, k, v = self._inputs(
            q_shape=(2, 3, 3, 2), k_shape=(2, 2, 3, 2), v_shape=(2, 2, 3, 2)
        )
        with self.assertRaises(ValueError):
            g.attention(q, k, v)

    def test_causal_must_be_bool(self):
        g, q, k, v = self._inputs()
        with self.assertRaises(TypeError):
            g.attention(q, k, v, causal=1)


# --------------------------------------------------------------------------
# 构件层：融合必须与手工拼的图逐位一致
# --------------------------------------------------------------------------


def _fill(inputs, seed):
    rng = np.random.default_rng(seed)
    feed = {}
    for name, value in inputs.items():
        shape = tuple(int(d) for d in value.type.shape)
        feed[name] = (rng.standard_normal(shape) * 0.3).astype(np.float32)
    return feed


class TestFusedBlock(unittest.TestCase):
    def _build(self, fused, dropout=0.0):
        spec = BlockSpec(
            d_model=8, num_heads=2, d_ff=8, batch=2, seq=3,
            dropout=dropout, dropout_seed=11, fused_attention=fused,
        )
        g = Graph("blk")
        inputs, out = build_transformer_block(g, spec)
        g.output(out, "y")
        return g, inputs, spec

    def _paired_feed(self, inputs_plain, spec, seed=20):
        feed = _fill(inputs_plain, seed)
        feed["x"] = (
            np.random.default_rng(seed).standard_normal((2, 3, spec.d_model)) * 0.3
        ).astype(np.float32)
        feed["scale"] = np.array([1.0 / np.sqrt(spec.head_dim)], dtype=np.float32)
        return feed

    def test_fused_matches_plain(self):
        g_plain, inputs_plain, spec = self._build(False)
        g_fused, inputs_fused, _ = self._build(True)
        feed = self._paired_feed(inputs_plain, spec)
        fused_feed = {k: v for k, v in feed.items() if k != "scale"}
        np.testing.assert_allclose(
            _run(g_fused, fused_feed)["y"], _run(g_plain, feed)["y"],
            rtol=1e-5, atol=1e-6,
        )

    def test_fused_dropout_matches_plain(self):
        g_plain, inputs_plain, spec = self._build(False, dropout=0.25)
        g_fused, _, _ = self._build(True, dropout=0.25)
        feed = self._paired_feed(inputs_plain, spec, seed=21)
        fused_feed = {k: v for k, v in feed.items() if k != "scale"}
        np.testing.assert_allclose(
            _run(g_fused, fused_feed)["y"], _run(g_plain, feed)["y"],
            rtol=1e-5, atol=1e-6,
        )

    def test_fused_has_no_scale_parameter(self):
        _, inputs_fused, _ = self._build(True)
        self.assertNotIn("scale", inputs_fused)

    def test_fused_is_portable(self):
        g, _, _ = self._build(True)
        self.assertEqual(verify(g), [])
        self.assertEqual(verify_portable_only(g), [])


class TestFusedDecoder(unittest.TestCase):
    def _spec(self, fused, dropout=0.0):
        return TransformerSpec(
            d_model=8, num_heads=2, d_ff=8, num_layers=2, seq=3, vocab=0,
            batch=2, dropout=dropout, dropout_seed=13, fused_attention=fused,
        )

    def _build(self, fused, dropout=0.0):
        spec = self._spec(fused, dropout)
        g = Graph("lm")
        inputs, out = build_transformer(g, spec)
        g.output(out, "y")
        return g, inputs, spec

    def _feed(self, inputs, seed=30):
        feed = _fill(inputs, seed)
        feed["x"] = (
            np.random.default_rng(seed).standard_normal((2, 3, self.d_model)) * 0.3
        ).astype(np.float32)
        feed["mask"] = causal_mask_bias(3)
        return feed

    d_model = 8

    def test_fused_matches_plain(self):
        g_plain, inputs_plain, _ = self._build(False)
        g_fused, _, _ = self._build(True)
        feed = self._feed(inputs_plain)
        np.testing.assert_allclose(
            _run(g_fused, feed)["y"], _run(g_plain, feed)["y"],
            rtol=1e-5, atol=1e-5,
        )

    def test_fused_gradients_match_plain(self):
        g_plain, inputs_plain, spec = self._build(False)
        g_fused, inputs_fused, _ = self._build(True)
        feed = self._feed(inputs_plain)
        names = [n for n in spec.param_shapes if n in inputs_plain]

        def grads(graph, inputs):
            bwd = backward(graph, wrt=[inputs[n] for n in names])
            bfeed = dict(feed)
            bfeed["dy"] = np.ones((2, 3, spec.d_model), dtype=np.float32)
            out = _run(bwd, bfeed)
            return [out[f"d{n}"] for n in names]

        got_plain = grads(g_plain, inputs_plain)
        got_fused = grads(g_fused, inputs_fused)
        for name, a, b in zip(names, got_plain, got_fused):
            np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-6, err_msg=name)


# --------------------------------------------------------------------------
# 分块反向（AF-30 补）：等价性与峰值
# --------------------------------------------------------------------------


@contextmanager
def _chunk_rows(rows):
    """临时改分块行数；块大小是模块级常量，用例结束后必须还原。"""
    old = grad_rules.ATTENTION_BACKWARD_CHUNK_ROWS
    grad_rules.ATTENTION_BACKWARD_CHUNK_ROWS = rows
    try:
        yield
    finally:
        grad_rules.ATTENTION_BACKWARD_CHUNK_ROWS = old


class TestAttentionChunkedBackward(unittest.TestCase):
    """按 query 行分块重算反向，数值必须与整块图一致。

    用例里的序列维都远小于默认阈值（128），所以显式把阈值压到 2 来触发
    分块——真实场景（S=512，阈值 128）的分块图有相同的结构。
    """

    def _build(self, q_shape, k_shape, v_shape, *, mask_shape=None, scale=0.5):
        g = Graph("attn")
        q = g.input("q", f64[q_shape])
        k = g.input("k", f64[k_shape])
        v = g.input("v", f64[v_shape])
        args = [q, k, v]
        if mask_shape is not None:
            args.append(g.input("mask", f64[mask_shape]))
        g.output(g.attention(*args, scale=scale), "y")
        return g

    def _feed(self, seed, q_shape, k_shape, v_shape, mask_shape=None):
        rng = np.random.default_rng(seed)
        feed = {
            "q": rng.standard_normal(q_shape),
            "k": rng.standard_normal(k_shape),
            "v": rng.standard_normal(v_shape),
        }
        if mask_shape is not None:
            feed["mask"] = rng.standard_normal(mask_shape) * 0.1
        return feed

    def test_chunked_gradient_matches_numeric(self):
        """S=5、块=2（5=2+2+1）时 dq/dk/dv 仍与中心差分一致。"""
        shapes = (1, 1, 5, 2), (1, 1, 4, 2), (1, 1, 4, 2)
        g = self._build(*shapes)
        feed = self._feed(40, *shapes)
        with _chunk_rows(2):
            grads = _analytic_grad(g, feed, ["q", "k", "v"])
        for name, got in zip(("q", "k", "v"), grads):
            np.testing.assert_allclose(got, _numeric_grad(g, feed, name), atol=1e-7)

    def test_chunked_matches_whole_graph(self):
        """同一份输入：分块图与整块图的 dq/dk/dv 只有求和顺序带来的末位差。"""
        shapes = (2, 2, 7, 3), (2, 2, 5, 3), (2, 2, 5, 3)
        g = self._build(*shapes)
        feed = self._feed(41, *shapes)
        whole = _analytic_grad(g, feed, ["q", "k", "v"])
        with _chunk_rows(3):
            chunked = _analytic_grad(g, feed, ["q", "k", "v"])
        for a, b in zip(whole, chunked):
            np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12)

    def test_chunked_broadcast_mask_gradient_sums_all_blocks(self):
        """序列维被广播的 mask（1,1,1,T）的梯度要跨块求和，而不是丢掉某几块。"""
        shapes = (1, 1, 5, 2), (1, 1, 4, 2), (1, 1, 4, 2)
        g = self._build(*shapes, mask_shape=(1, 1, 1, 4))
        feed = self._feed(42, *shapes, mask_shape=(1, 1, 1, 4))
        with _chunk_rows(2):
            dmask, = _analytic_grad(g, feed, ["mask"])
        self.assertEqual(dmask.shape, (1, 1, 1, 4))
        np.testing.assert_allclose(dmask, _numeric_grad(g, feed, "mask"), atol=1e-7)

    def test_row_mask_gradient_matches_whole_graph(self):
        """mask 的序列维等于 S 时按行切、再 concat 回去。"""
        shapes = (1, 1, 6, 2), (1, 1, 3, 2), (1, 1, 3, 2)
        g = self._build(*shapes, mask_shape=(1, 1, 6, 3))
        feed = self._feed(43, *shapes, mask_shape=(1, 1, 6, 3))
        whole, = _analytic_grad(g, feed, ["mask"])
        with _chunk_rows(4):
            chunked, = _analytic_grad(g, feed, ["mask"])
        np.testing.assert_allclose(chunked, whole, rtol=1e-12, atol=1e-12)

    def test_dropout_backward_is_not_chunked(self):
        """带 dropout 时不给反向切块：掩码按块重建会换掉采样流。

        "同 seed 同结果"是 5.29 定的约定；这里钉住"优化没有悄悄改它"。
        """
        g = Graph("attn")
        q = g.input("q", f64[1, 1, 5, 2])
        k = g.input("k", f64[1, 1, 5, 2])
        v = g.input("v", f64[1, 1, 5, 2])
        g.output(g.attention(q, k, v, scale=0.5, dropout=0.25, seed=5), "y")
        with _chunk_rows(2):
            bwd = backward(g, wrt=[q, k, v])
        self.assertNotIn("concat", [n.op for n in bwd.nodes])

    def test_symbolic_sequence_falls_back_to_whole(self):
        """序列维是符号时切不了：退回整块重算，图仍可校验。"""
        g = Graph("attn")
        q = g.input("q", f32[2, 2, "S", 2])
        k = g.input("k", f32[2, 2, "S", 2])
        v = g.input("v", f32[2, 2, "S", 2])
        g.output(g.attention(q, k, v, scale=0.5), "y")
        with _chunk_rows(2):
            bwd = backward(g, wrt=[q, k, v])
        self.assertEqual(verify(bwd), [])
        self.assertNotIn("concat", [n.op for n in bwd.nodes])


# --------------------------------------------------------------------------
# GQA 与原生 causal
# --------------------------------------------------------------------------


class TestAttentionGqa(unittest.TestCase):
    """q 的头数是 k/v 的整数倍：语义等价于先把 kv 按组重复到 q 的头数。"""

    def _build(self, q_shape, k_shape, v_shape, **attrs):
        g = Graph("gqa")
        q = g.input("q", f64[q_shape])
        k = g.input("k", f64[k_shape])
        v = g.input("v", f64[v_shape])
        g.output(g.attention(q, k, v, scale=0.5, **attrs), "y")
        return g

    @staticmethod
    def _feed(shapes, seed=7):
        rng = np.random.default_rng(seed)
        return {
            name: rng.standard_normal(shape) for name, shape in zip("qkv", shapes)
        }

    def test_forward_matches_repeat(self):
        shapes = (2, 4, 3, 2), (2, 2, 3, 2), (2, 2, 3, 2)
        feed = self._feed(shapes)
        want = _numpy_attention(feed["q"], feed["k"], feed["v"], scale=0.5)
        np.testing.assert_allclose(
            _run(self._build(*shapes), feed)["y"], want, rtol=1e-12
        )

    def test_cross_length_forward(self):
        """S ≠ T 且 E ≠ D：分组重复不能把长度或特征维搞混。"""
        shapes = (1, 4, 2, 3), (1, 2, 5, 3), (1, 2, 5, 2)
        feed = self._feed(shapes, seed=9)
        want = _numpy_attention(feed["q"], feed["k"], feed["v"], scale=0.5)
        np.testing.assert_allclose(
            _run(self._build(*shapes), feed)["y"], want, rtol=1e-12
        )

    def test_backward_matches_numeric(self):
        shapes = (1, 4, 3, 2), (1, 2, 3, 2), (1, 2, 3, 2)
        g = self._build(*shapes)
        feed = self._feed(shapes)
        grads = _analytic_grad(g, feed, ["q", "k", "v"])
        for name, got in zip(("q", "k", "v"), grads):
            self.assertEqual(got.shape, feed[name].shape)
            np.testing.assert_allclose(got, _numeric_grad(g, feed, name), atol=1e-7)

    def test_symbolic_batch_builds(self):
        g = Graph("gqa_sym")
        q = g.input("q", f32["B", 4, 3, 2])
        k = g.input("k", f32["B", 2, 3, 2])
        v = g.input("v", f32["B", 2, 3, 2])
        g.output(g.attention(q, k, v, scale=0.5), "y")
        self.assertEqual(verify(g), [])
        bwd = backward(g, wrt=[q, k, v])
        self.assertEqual(verify(bwd), [])


class TestAttentionCausal(unittest.TestCase):
    """``causal=True``：右下对齐，且与加性 mask 的语义等价。"""

    def _build(self, shapes, mask_shape=None):
        if isinstance(shapes[0], int):
            shapes = (shapes,) * 3
        q_shape, k_shape, v_shape = shapes
        g = Graph("causal")
        q = g.input("q", f64[q_shape])
        k = g.input("k", f64[k_shape])
        v = g.input("v", f64[v_shape])
        args = [q, k, v]
        if mask_shape is not None:
            args.append(g.input("mask", f64[mask_shape]))
        g.output(g.attention(*args, scale=0.5, causal=True), "y")
        return g

    @staticmethod
    def _feed(shapes, seed=3, mask_shape=None):
        rng = np.random.default_rng(seed)
        if isinstance(shapes[0], int):
            shapes = (shapes,) * 3
        feed = {
            name: rng.standard_normal(shape) for name, shape in zip("qkv", shapes)
        }
        if mask_shape is not None:
            feed["mask"] = np.zeros(mask_shape)
        return feed

    def test_square_matches_causal_mask(self):
        """S=T：原生 causal 与叠加 causal_mask_bias 的加性 mask 一致。"""
        shapes = (1, 2, 4, 2)
        feed = self._feed(shapes)
        mask = causal_mask_bias(4)
        want = _numpy_attention(*[feed[n] for n in "qkv"], scale=0.5, mask=mask)
        np.testing.assert_allclose(
            _run(self._build(shapes), feed)["y"], want, rtol=1e-12, atol=1e-12
        )

    def test_cross_length_is_bottom_right_aligned(self):
        """S=2, T=4：第 s 行只能看到 0..s+2。"""
        shapes = (1, 1, 2, 2), (1, 1, 4, 2), (1, 1, 4, 2)
        feed = self._feed(shapes, seed=11)
        want = _numpy_attention(*[feed[n] for n in "qkv"], scale=0.5, causal=True)
        np.testing.assert_allclose(
            _run(self._build(shapes), feed)["y"], want, rtol=1e-12
        )

    def test_causal_overrides_mask(self):
        """因果禁止位即使 mask 给 0 也必须被禁掉。"""
        shapes = (1, 1, 3, 2)
        feed = self._feed(shapes, seed=13, mask_shape=(1, 1, 3, 3))
        want = _numpy_attention(*[feed[n] for n in "qkv"], scale=0.5, causal=True)
        g = self._build(shapes, mask_shape=(1, 1, 3, 3))
        np.testing.assert_allclose(_run(g, feed)["y"], want, rtol=1e-12, atol=1e-12)

    def test_gqa_causal_forward(self):
        shapes = (1, 4, 3, 2), (1, 2, 4, 2), (1, 2, 4, 2)
        feed = self._feed(shapes, seed=15)
        want = _numpy_attention(*[feed[n] for n in "qkv"], scale=0.5, causal=True)
        np.testing.assert_allclose(
            _run(self._build(shapes), feed)["y"], want, rtol=1e-12
        )

    def test_backward_matches_numeric(self):
        shapes = (1, 2, 3, 2)
        g = self._build(shapes)
        feed = self._feed(shapes, seed=17)
        grads = _analytic_grad(g, feed, ["q", "k", "v"])
        for name, got in zip(("q", "k", "v"), grads):
            np.testing.assert_allclose(got, _numeric_grad(g, feed, name), atol=1e-7)

    def test_chunked_backward_matches_whole(self):
        shapes = (1, 2, 5, 2)
        g = self._build(shapes)
        feed = self._feed(shapes, seed=19)
        whole = _analytic_grad(g, feed, ["q", "k", "v"])
        with _chunk_rows(2):
            chunked = _analytic_grad(g, feed, ["q", "k", "v"])
        for a, b in zip(whole, chunked):
            np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12)

    def test_gqa_causal_backward_matches_numeric(self):
        shapes = (1, 4, 3, 2), (1, 2, 3, 2), (1, 2, 3, 2)
        g = self._build(shapes)
        feed = self._feed(shapes, seed=21)
        grads = _analytic_grad(g, feed, ["q", "k", "v"])
        for name, got in zip(("q", "k", "v"), grads):
            self.assertEqual(got.shape, feed[name].shape)
            np.testing.assert_allclose(got, _numeric_grad(g, feed, name), atol=1e-7)


class TestAttentionKernel(unittest.TestCase):
    """内核源码里的寻址：GQA 用 bh/group，因果按右下对齐置 -1e9。"""

    @classmethod
    def setUpClass(cls):
        from aetherflow.backends.cuda import codegen
        from aetherflow.lower.kernels.attention import attention_fwd

        cls.src = codegen.render(attention_fwd(), np.float32)

    def test_kv_offsets_use_group(self):
        self.assertIn("kvh = bh / group", self.src)
        self.assertIn("k + (kvh * T + t) * D", self.src)
        self.assertIn("v + kvh * T * E", self.src)

    def test_causal_gate(self):
        self.assertIn("causal && t > s + T - S", self.src)

    def test_chunked_peak_memory_is_lower(self):
        """真实规模（S=T=512, D=64）：分块把二次缓冲的峰值压下去。

        基线必须显式关掉分块（阈值抬到序列维之上），否则两次构图都是分块图，
        比较的其实是同一张图。
        """
        g = Graph("attn")
        q = g.input("q", f32[8, 4, 512, 64])
        k = g.input("k", f32[8, 4, 512, 64])
        v = g.input("v", f32[8, 4, 512, 64])
        g.output(g.attention(q, k, v, scale=0.125), "y")

        with _chunk_rows(10**9):
            whole = plan_memory(backward(g, wrt=[q, k, v]))
        with _chunk_rows(128):
            chunked = plan_memory(backward(g, wrt=[q, k, v]))
        self.assertLess(chunked.peak_live_bytes, whole.peak_live_bytes)
        # 一块 (BH,128,T) 是整块 (BH,S,T) 的四分之一，四份二次缓冲随之缩小；
        # 留足余量，钉住"至少省四分之一"。
        self.assertLess(chunked.peak_live_bytes * 4, whole.peak_live_bytes * 3)


if __name__ == "__main__":
    unittest.main()

