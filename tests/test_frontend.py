"""前端 adapter 测试：torch.export -> IR，并验证"降级没有改变语义"。

注意这里验证的**不是**跨后端一致性，而是：
把模型翻译成 IR 之后，在参考后端上算出来的结果，与 torch eager 是否一致。
它回答的是"翻译是否保真"，不回答"不同硬件是否一致"（那需要真硬件）。
"""

import unittest

import numpy as np

from aetherflow import Graph, ReferenceBackend, verify
from aetherflow.backends.cuda import CUDA_AVAILABLE

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "需要 torch")
class TestTorchExport(unittest.TestCase):
    def setUp(self):
        from aetherflow.frontend import import_exported

        self.import_exported = import_exported
        self.ref = ReferenceBackend()

    def _roundtrip(self, model, example, atol=1e-5):
        ep = torch.export.export(model, (example,))
        imported = self.import_exported(ep)
        feed = imported.feed(**{imported.user_inputs[0]: example.numpy()})
        with torch.no_grad():
            expected = model(example).numpy()
        got = list(self.ref.execute(imported.graph, feed).values())[0]
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=atol)
        return imported

    def test_linear_bias_only(self):
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(8, 4)

            def forward(self, x):
                return self.fc(x)

        imported = self._roundtrip(M().eval(), torch.randn(3, 5, 8))
        # linear 应降级为 matmul + add（add 是 (3,5,4)+(4,) 的广播）
        self.assertIn("add", [n.op.name for n in imported.graph.nodes])

    def test_layernorm_silu(self):
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.ln = nn.LayerNorm(16)

            def forward(self, x):
                return F.silu(self.ln(x))

        self._roundtrip(M().eval(), torch.randn(2, 5, 16))

    def test_small_block(self):
        class Block(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.ln = nn.LayerNorm(d)
                self.proj = nn.Linear(d, d)
                self.ff = nn.Linear(d, 32)

            def forward(self, x):
                h = self.ln(x)
                return F.silu(self.ff(self.proj(h)))

        self._roundtrip(Block().eval(), torch.randn(2, 5, 16))

    def test_inplace_relu_and_add_are_folded(self):
        """``relu(inplace=True)`` / ``residual += x`` 在导出图里是 ``aten.relu_`` /
        ``aten.add_``。图是 SSA 的，原地写回对别的读者不可见，所以它们必须按函数式
        版本降级，而不是报"未支持的 aten 算子"。
        """

        class Net(nn.Module):
            def __init__(self, d=8):
                super().__init__()
                self.fc = nn.Linear(d, d)

            def forward(self, x):
                h = F.relu(self.fc(x), inplace=True)
                h += x
                return F.relu(h, inplace=True)

        self._roundtrip(Net().eval(), torch.randn(3, 8))

    def test_attention_shapes(self):
        class Attn(nn.Module):
            def __init__(self, d=16, h=4):
                super().__init__()
                self.h = h
                self.qkv = nn.Linear(d, 3 * d)
                self.out = nn.Linear(d, d)

            def forward(self, x):
                b, s, d = x.shape
                q, k, v = self.qkv(x).chunk(3, dim=-1)
                q = q.view(b, s, self.h, d // self.h).transpose(1, 2)
                k = k.view(b, s, self.h, d // self.h).transpose(1, 2)
                v = v.view(b, s, self.h, d // self.h).transpose(1, 2)
                att = torch.softmax(q @ k.transpose(-1, -2), dim=-1)
                y = (att @ v).transpose(1, 2).reshape(b, s, d)
                return self.out(y)

        self._roundtrip(Attn().eval(), torch.randn(2, 5, 16), atol=1e-5)

    def test_imported_graph_is_valid_ir(self):
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(8, 8)

            def forward(self, x):
                return torch.relu(self.fc(x))

        imported = self._roundtrip(M().eval(), torch.randn(2, 3, 8))
        self.assertEqual([str(i) for i in verify(imported.graph)], [])

    def test_unsupported_op_is_rejected(self):
        from aetherflow.frontend.torch_export import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x):
                # erfinv 不在映射表里，必须显式拒绝而不是猜一个近邻语义。
                return torch.erfinv(x)

        ep = torch.export.export(M().eval(), (torch.randn(4),))
        with self.assertRaises(UnsupportedOperatorError):
            self.import_exported(ep)

    def test_lenet_cnn(self):
        """LeNet 形态：conv -> relu -> pool 两轮，再 flatten + linear 端到端对拍。"""

        class LeNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.c1 = nn.Conv2d(1, 6, 5)
                self.c2 = nn.Conv2d(6, 16, 5)
                self.fc = nn.Linear(16 * 5 * 5, 10)

            def forward(self, x):
                x = F.max_pool2d(F.relu(self.c1(x)), 2)
                x = F.max_pool2d(F.relu(self.c2(x)), 2)
                return self.fc(torch.flatten(x, 1))

        imported = self._roundtrip(LeNet().eval(), torch.randn(2, 1, 32, 32))
        ops = [n.op.name for n in imported.graph.nodes]
        self.assertEqual(ops.count("conv2d"), 2)
        self.assertEqual(ops.count("maxpool2d"), 2)

    def test_conv_with_stride_padding_dilation(self):
        """非默认参数各走一条路径：stride/dilation/output shape 都由 IR 推导。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Conv2d(
                    3, 4, (3, 2), stride=(2, 1), padding=(1, 2), dilation=(2, 1)
                )

            def forward(self, x):
                return self.c(x)

        self._roundtrip(M().eval(), torch.randn(1, 3, 12, 9))

    def test_grouped_and_depthwise_conv(self):
        """分组卷积（含 depthwise）已支持：groups 原样写进 IR，结果与 eager 一致。"""

        class Grouped(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Conv2d(4, 6, 3, padding=1, groups=2)

            def forward(self, x):
                return self.c(x)

        class Depthwise(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Conv2d(4, 4, 3, padding=1, groups=4)

            def forward(self, x):
                return self.c(x)

        for model in (Grouped().eval(), Depthwise().eval()):
            with self.subTest(model=type(model).__name__):
                imported = self._roundtrip(model, torch.randn(2, 4, 8, 8))
                conv = [n for n in imported.graph.nodes if n.op.name == "conv2d"][0]
                self.assertEqual(conv.attrs["groups"], 2 if isinstance(model, Grouped) else 4)

    def test_conv1d_and_conv3d_lower_by_rank(self):
        """1D/3D 卷积按输入秩落到 ``conv1d`` / ``conv3d``，参数语义与 2D 相同。"""

        class C1d(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Conv1d(3, 5, 3, stride=2, padding=1)

            def forward(self, x):
                return self.c(x)

        class C3d(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Conv3d(2, 4, 3, padding=1)

            def forward(self, x):
                return self.c(x)

        imported = self._roundtrip(C1d().eval(), torch.randn(2, 3, 16))
        self.assertIn("conv1d", [n.op.name for n in imported.graph.nodes])

        imported = self._roundtrip(C3d().eval(), torch.randn(1, 2, 4, 4, 4))
        self.assertIn("conv3d", [n.op.name for n in imported.graph.nodes])

    def test_adaptive_avg_pool(self):
        """自适应池化（含全局池化）与 eager 一致，且只要一个节点。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = nn.AdaptiveAvgPool2d((1, 1))

            def forward(self, x):
                return self.pool(x)

        imported = self._roundtrip(M().eval(), torch.randn(2, 3, 7, 5))
        ops = [n.op.name for n in imported.graph.nodes]
        self.assertIn("adaptive_avg_pool2d", ops)

    def test_conv_transpose2d(self):
        """转置卷积落到 ``conv2d_input_grad``：不新增算子也要与 eager 一致。"""

        class M(nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.c = nn.ConvTranspose2d(2, 3, 3, **kwargs)

            def forward(self, x):
                return self.c(x)

        cases = [
            ({}, torch.randn(1, 2, 5, 5)),
            ({"stride": 2, "padding": 1, "output_padding": 1}, torch.randn(1, 2, 4, 4)),
            ({"stride": (2, 1), "padding": (1, 0), "output_padding": (1, 0)},
             torch.randn(2, 2, 3, 5)),
        ]
        for kwargs, example in cases:
            with self.subTest(kwargs=kwargs):
                imported = self._roundtrip(M(**kwargs).eval(), example)
                ops = [n.op.name for n in imported.graph.nodes]
                self.assertIn("conv2d_input_grad", ops)
                self.assertNotIn("conv2d", ops)

    def test_conv_transpose2d_grouped(self):
        """分组 / depthwise 转置卷积：weight 布局原样交给 input_grad 的内核。"""

        class Depthwise(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.ConvTranspose2d(4, 4, 3, stride=2, padding=1,
                                            output_padding=1, groups=4)

            def forward(self, x):
                return self.c(x)

        imported = self._roundtrip(Depthwise().eval(), torch.randn(1, 4, 5, 5))
        node = [n for n in imported.graph.nodes if n.op.name == "conv2d_input_grad"][0]
        self.assertEqual(node.attrs["groups"], 4)
        self.assertEqual(tuple(node.attrs["input_shape"]), (1, 4, 10, 10))

    def test_unsupported_cnn_variants_are_rejected(self):
        from aetherflow.frontend.torch_export import UnsupportedOperatorError

        class DilatedPool(nn.Module):
            def forward(self, x):
                return F.max_pool2d(x, 2, dilation=2)

        cases = [
            (DilatedPool().eval(), (torch.randn(1, 1, 6, 6),)),
        ]
        for model, example in cases:
            with self.subTest(model=type(model).__name__):
                ep = torch.export.export(model, example)
                with self.assertRaises(UnsupportedOperatorError):
                    self.import_exported(ep)

    def test_conv_transpose_output_padding_not_less_than_stride(self):
        """output_padding >= stride 会破坏"按 dy 形状反推输入尺寸"，必须拒绝。"""
        from aetherflow import f32
        from aetherflow.frontend.torch_export import (
            UnsupportedOperatorError,
            _conv_transpose2d,
        )

        class _Node:
            name = "bad"

        g = Graph("bad")
        x = g.input("x", f32[1, 2, 3, 3])
        with self.assertRaises(UnsupportedOperatorError):
            _conv_transpose2d(
                g, _Node(), [None, None, None], lambda i: x,
                stride=[1, 1], padding=[0, 0], dilation=[1, 1],
                output_padding=(1, 0), groups=1,
            )

    def test_adapter_is_removable(self):
        """ADR-005 判据：内核不依赖 frontend 模块。"""
        import aetherflow

        self.assertFalse(hasattr(aetherflow, "__torch_required__"))
        # IR / 运行时 / 后端在未导入 frontend 的情况下完全可用
        g = Graph()
        x = g.input("x", aetherflow.f32[4])
        g.output(g.relu(x), "y")
        out = self.ref.execute(g, {"x": np.array([-1.0, 2.0, -3.0, 4.0], np.float32)})
        np.testing.assert_array_equal(out["y"], [0.0, 2.0, 0.0, 4.0])

    # -- 真实模型的算子覆盖（5.39）------------------------------------

    def test_batch_norm_inference(self):
        """推理态 BN 用 running stats，与 IR 的训练态 batch_norm 是两件事。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm2d(4)

            def forward(self, x):
                return self.bn(x)

        model = M().eval()
        with torch.no_grad():
            model.bn.running_mean.normal_()
            model.bn.running_var.uniform_(0.5, 1.5)
        self._roundtrip(model, torch.randn(2, 4, 8, 8), atol=1e-6)

    def test_batch_norm_training(self):
        """训练态 BN 用当前 batch 的统计量，与 IR 的 batch_norm 语义相同（5.208）。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm2d(4)

            def forward(self, x):
                return self.bn(x)

        model = M().train()
        imported = self._roundtrip(model, torch.randn(3, 4, 6, 6), atol=1e-6)
        self.assertEqual(imported.graph.op_names(), ["batch_norm"])
        # 只把 x 当用户输入：running stats 是参数表里的常量，num_batches_tracked
        # 的原地自增被跳过，不该冒出来要求喂一个 int64 标量。
        self.assertEqual(imported.user_inputs, ["x"])

    def test_batch_norm_training_after_decompositions(self):
        """``run_decompositions()`` 之后的训练态 BN 走同一条导入口。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm2d(4)

            def forward(self, x):
                return self.bn(x)

        model = M().train()
        example = torch.randn(3, 4, 6, 6)
        ep = torch.export.export(model, (example,)).run_decompositions()
        imported = self.import_exported(ep)
        self.assertEqual(imported.graph.op_names(), ["batch_norm"])
        self.assertEqual(imported.user_inputs, ["x"])
        with torch.no_grad():
            expected = model(example).numpy()
        got = list(self.ref.execute(imported.graph, imported.feed(x=example.numpy())).values())[0]
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

    def test_batch_norm_training_is_trainable(self):
        """训练态 BN 导入后要能求导：dx / dweight / dbias 与 torch 对拍。"""
        from aetherflow import backward

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm2d(4)

            def forward(self, x):
                return self.bn(x)

        torch.manual_seed(3)
        model = M().train()
        example = torch.randn(3, 4, 6, 6, requires_grad=True)
        ep = torch.export.export(model, (example,))
        imported = self.import_exported(ep)
        out_name = imported.graph.output_names[0]
        x_name = imported.user_inputs[0]
        # 训练态 BN 会把 running_mean / running_var 也提升成图输入（它们是
        # buffer，不是用户输入），但它们不在输出依赖路径上；默认 wrt=全部
        # 输入会按 5.19x 的契约报 NoGradientError，所以要显式挑目标。
        param_inputs = {v: k for k, v in ep.graph_signature.inputs_to_parameters.items()}
        w_name = next(v for k, v in param_inputs.items() if k.split(".")[-1] == "weight")
        b_name = next(v for k, v in param_inputs.items() if k.split(".")[-1] == "bias")
        wanted = {x_name, w_name, b_name}
        bwd = backward(
            imported.graph, wrt=[v for v in imported.graph.inputs if v.name in wanted]
        )

        rng = np.random.default_rng(5)
        seed = rng.standard_normal((3, 4, 6, 6)).astype(np.float32)
        out = model(example)
        (out * torch.from_numpy(seed)).sum().backward()

        feed = imported.feed(**{x_name: example.detach().numpy()})
        feed["d" + out_name] = seed
        got = self.ref.execute(bwd, feed)

        np.testing.assert_allclose(
            got["d" + x_name], example.grad.numpy(), rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            got["d" + w_name], model.bn.weight.grad.numpy(), rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            got["d" + b_name], model.bn.bias.grad.numpy(), rtol=1e-4, atol=1e-4
        )

    def test_avg_pool_and_cat(self):
        class M(nn.Module):
            def forward(self, x, y):
                pooled = F.avg_pool2d(x, 2)
                return torch.cat([pooled, y], dim=1)

        model = M().eval()
        x = torch.randn(1, 2, 8, 8)
        y = torch.randn(1, 3, 4, 4)
        ep = torch.export.export(model, (x, y))
        imported = self.import_exported(ep)
        feed = imported.feed(
            **{imported.user_inputs[0]: x.numpy(), imported.user_inputs[1]: y.numpy()}
        )
        expected = model(x, y).numpy()
        got = list(self.ref.execute(imported.graph, feed).values())[0]
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

    def test_hardtanh_and_mean(self):
        class M(nn.Module):
            def forward(self, x):
                return F.hardtanh(x.mean(dim=(2, 3)).relu(), 0.0, 6.0)

        self._roundtrip(M().eval(), torch.randn(2, 5, 4, 4) * 4, atol=1e-6)

    def test_exact_gelu(self):
        """PyTorch 默认 GELU 是 erf 精确式，不能拿 tanh 近似顶替。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.act = nn.GELU()

            def forward(self, x):
                return self.act(x)

        self._roundtrip(M().eval(), torch.randn(3, 7) * 2, atol=1e-6)

    def test_tanh_gelu(self):
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.act = nn.GELU(approximate="tanh")

            def forward(self, x):
                return self.act(x)

        self._roundtrip(M().eval(), torch.randn(3, 7) * 2, atol=1e-6)

    def test_unary_math_family(self):
        """IR 已有的一元数学算子全部接上：每个都与 eager 逐点一致。"""
        base = torch.randn(2, 3, 4) + 1.0
        cases = {
            "tanh": (lambda x: torch.tanh(x), base, 1e-6),
            "exp": (lambda x: torch.exp(x - 2.0), base - 2.0, 1e-6),
            "log": (lambda x: torch.log(x.abs() + 1.0), base, 1e-6),
            "neg": (lambda x: -x, base, 1e-6),
            "sqrt": (lambda x: torch.sqrt(x.abs() + 1.0), base, 1e-6),
            "erf": (lambda x: torch.erf(x), base, 1e-6),
            "rsqrt": (lambda x: torch.rsqrt(x.abs() + 1.0), base, 1e-5),
            "reciprocal": (lambda x: torch.reciprocal(x + 1.0), base, 1e-6),
            "square": (lambda x: x.square(), base, 1e-6),
            "abs": (lambda x: x.abs(), base, 1e-6),
            "log1p": (lambda x: torch.log1p(x.abs()), base, 1e-5),
            "expm1": (lambda x: torch.expm1(x), base - 1.0, 1e-6),
        }

        for name, (fn, example, atol) in cases.items():
            with self.subTest(op=name):
                class M(nn.Module):
                    def forward(self, x):
                        return fn(x)

                imported = self._roundtrip(M().eval(), example, atol=atol)
                ops = [n.op.name for n in imported.graph.nodes]
                self.assertTrue(ops, "降级后不应是空图")

    def test_activation_expansions(self):
        """没有专门 IR 算子的激活：用已有原语精确展开后与 eager 对拍。"""
        cases = {
            "leaky_relu": (lambda x: F.leaky_relu(x, 0.1), 1e-6),
            "elu": (lambda x: F.elu(x, 1.3), 1e-6),
            "hardsigmoid": (lambda x: F.hardsigmoid(x), 1e-6),
            "hardswish": (lambda x: F.hardswish(x), 1e-6),
            "relu6": (lambda x: F.relu6(x), 1e-6),
            "softplus": (lambda x: F.softplus(x), 1e-6),
            "log_softmax": (lambda x: F.log_softmax(x, dim=-1), 1e-5),
        }
        example = torch.randn(3, 8) * 3
        for name, (fn, atol) in cases.items():
            with self.subTest(op=name):
                class M(nn.Module):
                    def forward(self, x):
                        return fn(x)

                self._roundtrip(M().eval(), example, atol=atol)

    def test_softplus_handles_large_values(self):
        """稳定恒等式在 ±50 上不溢出：torch 的 threshold 保护与精确解只差 e^-20。"""
        class M(nn.Module):
            def forward(self, x):
                return F.softplus(x)

        example = torch.tensor([[-50.0, -21.0, 0.0, 20.0, 50.0, 80.0]])
        self._roundtrip(M().eval(), example, atol=1e-6)

    def test_softplus_custom_threshold_is_rejected(self):
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x):
                return F.softplus(x, threshold=5.0)

        with self.assertRaisesRegex(UnsupportedOperatorError, "threshold"):
            self.import_exported(torch.export.export(M().eval(), (torch.randn(3),)))

    def test_clamp_variants(self):
        cases = {
            "clamp": lambda x: torch.clamp(x, -1.0, 2.0),
            "clamp_min": lambda x: torch.clamp_min(x, 0.5),
            "clamp_max": lambda x: torch.clamp_max(x, 0.5),
        }
        for name, fn in cases.items():
            with self.subTest(op=name):
                class M(nn.Module):
                    def forward(self, x):
                        return fn(x)

                self._roundtrip(M().eval(), torch.randn(3, 5) * 2, atol=1e-6)

    def test_clamp_with_tensor_bounds_lowers_to_where(self):
        """图内边界展开成广播比较 + ``where``，不再走"IR 只收常量"的拒绝面。"""

        class M(nn.Module):
            def forward(self, x, lo, hi):
                return torch.clamp(x, min=lo, max=hi)

        imported = self._roundtrip_args(
            M().eval(),
            (torch.randn(3, 4) * 2, torch.randn(1, 4), torch.randn(3, 1)),
        )
        names = [n.op.name for n in imported.graph.nodes]
        self.assertIn("where", names)
        self.assertNotIn("clamp", names)

    def test_clamp_min_max_with_tensor_bounds(self):
        """``clamp_min.Tensor`` / ``clamp_max.Tensor`` 的单边界路径同样落成 ``where``。"""

        for name, fn in (
            ("clamp_min", lambda x, b: torch.clamp_min(x, b)),
            ("clamp_max", lambda x, b: torch.clamp_max(x, b)),
        ):
            with self.subTest(op=name):
                class M(nn.Module):
                    def forward(self, x, b):
                        return fn(x, b)

                imported = self._roundtrip_args(
                    M().eval(), (torch.randn(3, 4) * 2, torch.randn(1, 4))
                )
                ops = [n.op.name for n in imported.graph.nodes]
                self.assertEqual(ops.count("where"), 1)
                self.assertNotIn("clamp", ops)

    def test_clamp_with_mismatched_bound_dtype_is_rejected(self):
        """边界 dtype 与输入不同时不能静默 cast：要求显式转换。"""
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x, lo):
                return torch.clamp(x, min=lo.to(torch.float64))

        args = (torch.randn(3, 4), torch.randn(3, 4))
        with self.assertRaisesRegex(UnsupportedOperatorError, "dtype"):
            self.import_exported(torch.export.export(M().eval(), args))

    def test_scalar_binary_ops(self):
        cases = {
            "add": (lambda x: x + 1.5, lambda x: x + 1.5),
            "sub": (lambda x: x - 1.5, lambda x: x - 1.5),
            "mul": (lambda x: x * 2.5, lambda x: x * 2.5),
            "div": (lambda x: x / 2.5, lambda x: x / 2.5),
            "rsub": (lambda x: 1.5 - x, lambda x: 1.5 - x),
        }
        for name, (fn, _) in cases.items():
            with self.subTest(op=name):
                class M(nn.Module):
                    def forward(self, x):
                        return fn(x)

                self._roundtrip(M().eval(), torch.randn(2, 5), atol=1e-6)

    def test_pow_scalar_expansions(self):
        cases = {
            "square": (lambda x: x ** 2, 1e-6),
            "cube": (lambda x: x ** 3, 1e-6),
            "neg1": (lambda x: x ** -1, 1e-5),
            "sqrt": (lambda x: x ** 0.5, 1e-6),
            "zero": (lambda x: x ** 0, 0.0),
            "pow16": (lambda x: x ** 16, 1e-5),
        }
        example = torch.rand(2, 4) + 0.5
        for name, (fn, atol) in cases.items():
            with self.subTest(op=name):
                class M(nn.Module):
                    def forward(self, x):
                        return fn(x)

                self._roundtrip(M().eval(), example, atol=atol)

    def test_pow_fractional_exponent_is_rejected(self):
        """exp(y*log(x)) 在非正输入上不是原式，不能当成等价降级。"""
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x):
                return x ** 1.5

        with self.assertRaisesRegex(UnsupportedOperatorError, "pow"):
            self.import_exported(torch.export.export(M().eval(), (torch.rand(3) + 1.0,)))

    def test_dtype_cast(self):
        class M(nn.Module):
            def forward(self, x):
                # f32 -> f64 -> f32 往返：cast 只改 dtype，不改值
                return x.to(torch.float64).to(torch.float32)

        self._roundtrip(M().eval(), torch.randn(2, 3), atol=0.0)

    def test_type_as_uses_the_other_tensor_dtype(self):
        class M(nn.Module):
            def forward(self, x, ref):
                return x.type_as(ref)

        x = torch.randn(3, 4)
        ref = torch.randn(3, 4).double()
        _, expected, got = self._import_and_run(M().eval(), (x, ref))
        self.assertEqual(got.dtype, np.float64)
        np.testing.assert_allclose(got, expected, rtol=0, atol=0)

    def test_cast_to_integer_matches_truncation(self):
        """f32 -> i32 是向零截断，与 torch 的 to(int64) 在 i32 范围内逐点一致。"""

        class M(nn.Module):
            def forward(self, x):
                return x.to(torch.int64).to(torch.float32)

        self._roundtrip(M().eval(), torch.randn(3) * 10, atol=0.0)

    def test_rounding_unary_ops(self):
        """sign / round / floor / ceil 与 torch 逐位一致（round 是 half-to-even）。"""
        cases = {
            "sign": lambda x: torch.sign(x),
            "round": lambda x: torch.round(x),
            "floor": lambda x: torch.floor(x),
            "ceil": lambda x: torch.ceil(x),
        }
        # 取 .5 附近的点专门检验舍入方向：2.5 -> 2、3.5 -> 4
        x = torch.tensor([-3.5, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 3.5])
        for name, fn in cases.items():
            class M(nn.Module):
                def forward(self, t):
                    return fn(t)

            self._roundtrip(M().eval(), x.clone(), atol=0.0)

    def test_reductions(self):
        cases = {
            "mean_all": lambda x: x.mean(),
            "sum_all": lambda x: x.sum(),
            "sum_dim": lambda x: x.sum(dim=1, keepdim=True),
            "sum_multi": lambda x: x.sum(dim=(0, 2)),
            "amax": lambda x: torch.amax(x, dim=1),
            "amax_multi": lambda x: torch.amax(x, dim=(1, 2), keepdim=True),
        }
        example = torch.randn(2, 3, 4)
        for name, fn in cases.items():
            with self.subTest(op=name):
                class M(nn.Module):
                    def forward(self, x):
                        return fn(x)

                self._roundtrip(M().eval(), example, atol=1e-5)

    def test_max_dim_values_and_indices(self):
        class Values(nn.Module):
            def forward(self, x):
                return torch.max(x, dim=1)[0]

        class Indices(nn.Module):
            def forward(self, x):
                return torch.max(x, dim=1)[1]

        example = torch.randn(2, 5, 3)
        for model, atol in ((Values().eval(), 1e-6), (Indices().eval(), 0.0)):
            with self.subTest(model=type(model).__name__):
                imported, expected, got = self._import_and_run(model, (example,))
                np.testing.assert_allclose(got, expected, rtol=0, atol=atol)
                self.assertIn("argmax", [n.op.name for n in imported.graph.nodes])

    def test_argmax_global(self):
        class M(nn.Module):
            def forward(self, x):
                return torch.argmax(x)

        example = torch.randn(3, 4)
        _, expected, got = self._import_and_run(M().eval(), (example,))
        self.assertEqual(int(got), int(expected))

    def test_topk_values_and_indices(self):
        """topk 的两个槽位各映射成一个 IR 节点，另一个不会残留。

        ``getitem`` 在导出图里是独立节点，所以只取 values 的模型跑一遍 DCE
        之后不该留下 ``topk_indices``——反过来也一样。这条判据同时钉住了
        "双输出算子被拆成两个单输出算子"的取舍：拆开之后两者才可能被单独剪掉。
        """
        from aetherflow.passes import DeadCodeElimination

        class Values(nn.Module):
            def forward(self, x):
                return torch.topk(x, 2, dim=-1).values

        class Indices(nn.Module):
            def forward(self, x):
                return torch.topk(x, 2, dim=-1).indices

        example = torch.randn(3, 5)
        imported, expected, got = self._import_and_run(Values().eval(), (example,))
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)
        pruned = DeadCodeElimination().run(imported.graph)
        names = [n.op.name for n in pruned.nodes]
        self.assertIn("topk_values", names)
        self.assertNotIn("topk_indices", names)

        imported, expected, got = self._import_and_run(Indices().eval(), (example,))
        np.testing.assert_array_equal(got, expected)
        pruned = DeadCodeElimination().run(imported.graph)
        names = [n.op.name for n in pruned.nodes]
        self.assertIn("topk_indices", names)
        self.assertNotIn("topk_values", names)

    def test_topk_smallest_is_rejected(self):
        from aetherflow.frontend.torch_export import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x):
                return torch.topk(x, 2, dim=1, largest=False).values

        with self.assertRaises(UnsupportedOperatorError):
            self.import_exported(
                torch.export.export(M().eval(), (torch.randn(2, 4),))
            )

    def test_tril_triu_cumsum(self):
        class M(nn.Module):
            def forward(self, x):
                return torch.tril(x, -1) + torch.triu(x, 1) + torch.cumsum(x, dim=1)

        self._roundtrip(M().eval(), torch.randn(3, 4), atol=1e-6)

    def test_triu_diagonal(self):
        cases = {
            "k0": lambda x: torch.triu(x),
            "k2": lambda x: torch.triu(x, 2),
            "kneg": lambda x: torch.triu(x, -1),
        }
        for name, fn in cases.items():
            with self.subTest(op=name):
                class M(nn.Module):
                    def forward(self, x):
                        return fn(x)

                self._roundtrip(M().eval(), torch.randn(4, 5), atol=0.0)

    def test_pad(self):
        class M(nn.Module):
            def forward(self, x):
                return F.pad(x, (1, 2, 0, 1))

        imported = self._roundtrip(M().eval(), torch.randn(2, 3, 4), atol=0.0)
        # 两对 pad 各自落到一个 IR 节点
        self.assertEqual([n.op.name for n in imported.graph.nodes].count("pad"), 2)

    def test_pad_modes(self):
        """reflect / replicate / circular 用 slice + flip + concat 展开，
        逐维独立填充，结果必须与 torch 逐位相同（全是元素搬运，atol=0）。"""

        for mode in ("reflect", "replicate", "circular"):
            with self.subTest(mode=mode, rank=2):

                class M2d(nn.Module):
                    def forward(self, x):
                        return F.pad(x, (1, 2, 1, 1), mode=mode)

                self._roundtrip(M2d().eval(), torch.randn(1, 1, 4, 4), atol=0.0)

            with self.subTest(mode=mode, rank=1):

                class M1d(nn.Module):
                    def forward(self, x):
                        return F.pad(x, (2, 1), mode=mode)

                # 非 constant 模式在 torch 里不接受一维张量，用 (B, L) 覆盖单维填充。
                self._roundtrip(M1d().eval(), torch.randn(2, 6), atol=0.0)

    def test_pad_nonzero_value(self):
        """constant 模式的非零 value：标量常量块 + broadcast_to + concat 展开，
        结果与 torch 逐位相同（纯搬运 + 已知常量，atol=0）。"""

        for value in (1.0, -2.5):
            with self.subTest(value=value, rank=1):

                class M1d(nn.Module):
                    def forward(self, x):
                        return F.pad(x, (2, 1), value=value)

                imported = self._roundtrip(M1d().eval(), torch.randn(5), atol=0.0)
                ops = [n.op.name for n in imported.graph.nodes]
                self.assertNotIn("pad", ops)
                self.assertIn("concat", ops)
                self.assertIn("constant", ops)

            with self.subTest(value=value, rank=4):

                class M4d(nn.Module):
                    def forward(self, x):
                        return F.pad(x, (1, 2, 0, 1, 2, 0), value=value)

                self._roundtrip(M4d().eval(), torch.randn(2, 3, 4, 5), atol=0.0)

        with self.subTest(dtype="int32"):
            # 整型 value 要按 i32 承载（IR 没有 i64），常量构造不能落到浮点。
            class MInt(nn.Module):
                def forward(self, x):
                    return F.pad(x, (1, 2), value=3)

            self._roundtrip(
                MInt().eval(),
                torch.arange(6, dtype=torch.int32).reshape(2, 3),
                atol=0.0,
            )

    def test_pad_zero_value_keeps_pad_node(self):
        """value=0 仍走 ``pad`` 节点：不为了统一路径白造 constant / concat。"""

        class M(nn.Module):
            def forward(self, x):
                return F.pad(x, (1, 1), value=0.0)

        imported = self._roundtrip(M().eval(), torch.randn(1, 1, 3, 3), atol=0.0)
        ops = [n.op.name for n in imported.graph.nodes]
        self.assertEqual(ops.count("pad"), 1)
        self.assertNotIn("constant", ops)

    def test_expand_as_stack_and_split(self):
        class M(nn.Module):
            def forward(self, x):
                y = torch.stack([x, x + 1.0], dim=0)
                first, second = torch.split(y, [1, 1], dim=0)
                return first + second

        example = torch.randn(2, 3)
        _, expected, got = self._import_and_run(M().eval(), (example,))
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_unbind_and_expand_as(self):
        class M(nn.Module):
            def forward(self, x, ref):
                a, b = torch.unbind(x, dim=0)
                return (a + b).expand_as(ref)

        x = torch.randn(2, 3, 4)
        ref = torch.randn(3, 4)
        _, expected, got = self._import_and_run(M().eval(), (x, ref))
        np.testing.assert_allclose(got, expected, rtol=0, atol=0)

    def test_narrow_squeeze_flatten_and_t(self):
        class M(nn.Module):
            def forward(self, x):
                y = x.narrow(1, 1, 2).unsqueeze(0)  # (1,2,2,4)
                y = y.squeeze()                      # (2,2,4)
                return y.reshape(4, 4).t().flatten()  # (16,)

        self._roundtrip(M().eval(), torch.randn(2, 3, 4), atol=0.0)

    def test_constant_construction(self):
        cases = {
            "zeros": lambda x: x + torch.zeros(2, 3),
            "ones": lambda x: x + torch.ones(2, 3),
            "full": lambda x: x + torch.full((2, 3), 2.5),
            "arange": lambda x: x + torch.arange(3.0),
            "zeros_like": lambda x: x + torch.zeros_like(x),
            "ones_like": lambda x: x + torch.ones_like(x),
            "full_like": lambda x: x + torch.full_like(x, 2.5),
        }
        for name, fn in cases.items():
            with self.subTest(constructor=name):
                class M(nn.Module):
                    def forward(self, x):
                        return fn(x)

                imported = self._roundtrip(M().eval(), torch.randn(2, 3), atol=0.0)
                ops = [n.op.name for n in imported.graph.nodes]
                self.assertEqual(ops.count("constant"), 1, ops)

    def test_constant_over_limit_is_rejected(self):
        """塞进图属性的常量有元素上限；更大的值应改成参数或显式输入。"""
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x):
                return x + torch.zeros(300, 300)

        with self.assertRaisesRegex(UnsupportedOperatorError, "65536"):
            self.import_exported(
                torch.export.export(M().eval(), (torch.randn(300, 300),))
            )

    def test_matmul_family(self):
        class MM(nn.Module):
            def forward(self, x, y):
                return torch.mm(x, y)

        class MV(nn.Module):
            def forward(self, x, v):
                return torch.mv(x, v)

        class Dot(nn.Module):
            def forward(self, x, y):
                return torch.dot(x, y)

        class AddMM(nn.Module):
            def forward(self, b, x, y):
                return torch.addmm(b, x, y, beta=0.5, alpha=2.0)

        cases = [
            (MM().eval(), (torch.randn(3, 4), torch.randn(4, 5))),
            (MV().eval(), (torch.randn(3, 4), torch.randn(4))),
            (Dot().eval(), (torch.randn(5), torch.randn(5))),
            (AddMM().eval(), (torch.randn(3, 5), torch.randn(3, 4), torch.randn(4, 5))),
        ]
        for model, example in cases:
            with self.subTest(model=type(model).__name__):
                _, expected, got = self._import_and_run(model, example)
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_shape_ops(self):
        class M(nn.Module):
            def forward(self, x):
                y = x.unsqueeze(0).expand(3, -1, -1, -1, -1)
                y = y.squeeze(0).select(1, 0)
                return y[..., 1:4]

        self._roundtrip(M().eval(), torch.randn(2, 4, 6, 5), atol=1e-6)

    def test_scaled_dot_product_attention(self):
        class M(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v)

        model = M().eval()
        q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
        ep = torch.export.export(model, (q, k, v))
        imported = self.import_exported(ep)
        feed = imported.feed(
            **{
                name: tensor.numpy()
                for name, tensor in zip(imported.user_inputs, (q, k, v))
            }
        )
        expected = model(q, k, v).numpy()
        got = list(self.ref.execute(imported.graph, feed).values())[0]
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

    def _import_and_run(self, model, example):
        """多输入模型的端到端对拍：IR 结果必须等于 torch eager 的结果。"""
        ep = torch.export.export(model, tuple(example))
        imported = self.import_exported(ep)
        feed = imported.feed(
            **{
                name: tensor.numpy()
                for name, tensor in zip(imported.user_inputs, example)
            }
        )
        with torch.no_grad():
            expected = model(*example).numpy()
        got = list(self.ref.execute(imported.graph, feed).values())[0]
        return imported, expected, got

    def test_add_alpha_is_not_ignored(self):
        class M(nn.Module):
            def forward(self, x, y):
                return torch.add(x, y, alpha=3.0)

        example = (torch.randn(3, 4), torch.randn(3, 4))
        _, expected, got = self._import_and_run(M().eval(), example)
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got, (example[0] + 3.0 * example[1]).numpy())

    def test_sub_alpha_is_not_ignored(self):
        class M(nn.Module):
            def forward(self, x, y):
                return torch.sub(x, y, alpha=2.5)

        example = (torch.randn(3, 4), torch.randn(3, 4))
        _, expected, got = self._import_and_run(M().eval(), example)
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got, (example[0] - 2.5 * example[1]).numpy())

    def test_layer_norm_positional_eps_is_not_ignored(self):
        """eps 是位置参数：只读 kwargs 会让 0.1 静默退回 1e-5。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(8))
                self.b = nn.Parameter(torch.randn(8))

            def forward(self, x):
                return F.layer_norm(x, (8,), self.w, self.b, 0.1)

        # 缩小输入方差，让 eps 的量级差异在数值上明显
        example = (torch.randn(4, 8) * 0.01,)
        model = M().eval()
        _, expected, got = self._import_and_run(model, example)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
        # 反向证明：用 1e-5 的结果必须明显偏离
        with torch.no_grad():
            wrong = F.layer_norm(example[0], (8,), model.w, model.b, 1e-5)
        self.assertGreater(float(np.abs(expected - wrong.numpy()).max()), 1e-2)

    def test_sdpa_scale_is_not_ignored(self):
        """scale 是 kw-only：按 args[6] 读永远读不到，会退回 1/sqrt(D)。"""

        class M(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v, scale=0.01)

        example = tuple(torch.randn(2, 3, 5, 8) for _ in range(3))
        _, expected, got = self._import_and_run(M().eval(), example)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

    def test_sdpa_enable_gqa_is_reported(self):
        """enable_gqa=True 是 kw-only：拒绝分支必须真的走到。"""
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        q = torch.randn(2, 4, 5, 8)
        k = torch.randn(2, 2, 5, 8)
        v = torch.randn(2, 2, 5, 8)
        with self.assertRaises(UnsupportedOperatorError):
            self.import_exported(torch.export.export(M().eval(), (q, k, v)))

    def test_maxpool_ceil_mode(self):
        class M(nn.Module):
            def forward(self, x):
                return F.max_pool2d(x, 3, 2, ceil_mode=True)

        imported = self._roundtrip(M().eval(), torch.randn(1, 2, 7, 9), atol=1e-6)
        # 5.154：ceil_mode 现在是 IR 属性，不再靠前端复制边界来凑尺寸
        node = imported.graph.nodes[-1]
        self.assertEqual(node.op.name, "maxpool2d")
        self.assertTrue(node.attrs.get("ceil_mode"))
        self.assertEqual([n.op.name for n in imported.graph.nodes].count("concat"), 0)

    def test_avgpool_ceil_mode(self):
        class M(nn.Module):
            def forward(self, x):
                return F.avg_pool2d(x, 3, 2, ceil_mode=True)

        imported = self._roundtrip(M().eval(), torch.randn(1, 2, 8, 8), atol=1e-6)
        node = imported.graph.nodes[-1]
        self.assertEqual(node.op.name, "avgpool2d")
        self.assertTrue(node.attrs.get("ceil_mode"))

    def test_avgpool_count_include_pad_false(self):
        class M(nn.Module):
            def forward(self, x):
                return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)

        imported = self._roundtrip(M().eval(), torch.randn(1, 2, 5, 5), atol=1e-6)
        node = imported.graph.nodes[-1]
        self.assertIs(node.attrs.get("count_include_pad"), False)

    def test_avgpool_divisor_override_is_rejected(self):
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x):
                return F.avg_pool2d(x, 2, divisor_override=3)

        with self.assertRaises(UnsupportedOperatorError):
            self.import_exported(torch.export.export(M().eval(), (torch.randn(1, 2, 4, 4),)))

    def test_training_dropout_is_rejected(self):
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x):
                return F.dropout(x, 0.5, training=True)

        model = M().train()
        with self.assertRaises(UnsupportedOperatorError):
            self.import_exported(torch.export.export(model, (torch.randn(4),)))

    def test_causal_attention_is_rejected(self):
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)

        model = M().eval()
        args = tuple(torch.randn(1, 2, 4, 8) for _ in range(3))
        with self.assertRaises(UnsupportedOperatorError):
            self.import_exported(torch.export.export(model, args))

    def test_resnet18_matches_torch(self):
        try:
            import torchvision.models as tvm
        except ImportError:  # pragma: no cover
            self.skipTest("需要 torchvision")
        model = tvm.resnet18(weights=None).eval()
        self._roundtrip(model, torch.randn(1, 3, 64, 64), atol=1e-5)

    def test_squeezenet_matches_torch(self):
        try:
            import torchvision.models as tvm
        except ImportError:  # pragma: no cover
            self.skipTest("需要 torchvision")
        model = tvm.squeezenet1_0(weights=None).eval()
        self._roundtrip(model, torch.randn(1, 3, 64, 64), atol=1e-5)

    def test_embedding_with_int64_tokens(self):
        """AF-32 补：int64 token 输入按 i32 承载，``table[ids]`` 落成 embedding。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(10, 4)

            def forward(self, ids):
                return self.emb(ids)

        ids = torch.tensor([[1, 2], [3, 9]], dtype=torch.int64)
        imported = self._roundtrip(M().eval(), ids)
        self.assertEqual(imported.user_inputs, ["ids"])
        ids_input = next(v for v in imported.graph.inputs if v.name == "ids")
        self.assertEqual(
            ids_input.type.dtype.value, "i32",
            "int64 应按 IR 的 i32 声明",
        )
        self.assertIn("embedding", [n.op.name for n in imported.graph.nodes])

    def test_functional_embedding_without_padding(self):
        """``F.embedding``（无 padding_idx）同样落到 embedding。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(7, 3))

            def forward(self, ids):
                return F.embedding(ids, self.w)

        ids = torch.tensor([0, 6, 2], dtype=torch.int64)
        imported = self._roundtrip(M().eval(), ids)
        self.assertEqual([n.op.name for n in imported.graph.nodes], ["embedding"])

    def test_embedding_padding_idx_is_rejected(self):
        """padding_idx 有"该行梯度恒为零"的语义，IR 没有 → 显式拒绝。"""
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(10, 4))

            def forward(self, ids):
                return F.embedding(ids, self.w, padding_idx=0)

        ids = torch.tensor([0, 3], dtype=torch.int64)
        with self.assertRaisesRegex(UnsupportedOperatorError, "padding_idx"):
            self.import_exported(torch.export.export(M().eval(), (ids,)))

    def test_general_advanced_index_is_rejected(self):
        """多索引的高级索引不能退化成"只取第一个索引"。"""
        from aetherflow.frontend import UnsupportedOperatorError

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(5, 5))

            def forward(self, a, b):
                return self.w[a, b]

        a = torch.tensor([0, 1], dtype=torch.int64)
        with self.assertRaisesRegex(UnsupportedOperatorError, "高级索引"):
            self.import_exported(torch.export.export(M().eval(), (a, a)))

    def test_lifted_constant_is_not_a_user_input(self):
        """字面量张量被提升为 placeholder，但它是常量而不是用户输入。"""

        class M(nn.Module):
            def forward(self, x):
                return x + torch.tensor([1.0, 2.0, 3.0])

        imported = self._roundtrip(M().eval(), torch.randn(2, 3))
        self.assertEqual(imported.user_inputs, ["x"])
        self.assertIn("constant", [n.op.name for n in imported.graph.nodes])
        self.assertEqual(imported.parameters, {}, "常量不能混进参数表")

    def test_get_attr_constant_becomes_constant_node(self):
        """``get_attr`` 常量同样落成 constant，而不是报未支持。"""
        from types import SimpleNamespace

        from torch.fx import Graph, GraphModule

        class Holder(nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.tensor([1.0, 2.0])

        graph = Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.randn(2, 2)
        bias = graph.get_attr("bias")
        out = graph.call_function(torch.ops.aten.add.Tensor, (x, bias))
        graph.output((out,))
        gm = GraphModule(Holder(), graph)
        sig = SimpleNamespace(
            inputs_to_parameters={},
            inputs_to_buffers={},
            inputs_to_lifted_tensor_constants={},
            user_inputs=("x",),
            user_outputs=(),  # 空表示"输出槽全部保留"（与真实签名的非空分支等价）
        )
        ep = SimpleNamespace(graph_module=gm, graph_signature=sig, state_dict={})
        imported = self.import_exported(ep)
        self.assertEqual(imported.user_inputs, ["x"])
        self.assertIn("constant", [n.op.name for n in imported.graph.nodes])

        feed = imported.feed(x=np.ones((2, 2), "float32"))
        got = list(self.ref.execute(imported.graph, feed).values())[0]
        np.testing.assert_allclose(got, np.ones((2, 2)) + np.array([1.0, 2.0]))

    def test_oversized_lifted_constant_is_rejected(self):
        """常量落进 attrs 有体积上限，超限显式拒绝而不是塞进图里。"""
        from types import SimpleNamespace

        from aetherflow.frontend import UnsupportedOperatorError
        from aetherflow.frontend.torch_export import MAX_IMPORTED_CONSTANT_ELEMENTS
        from torch.fx import Graph, GraphModule

        size = MAX_IMPORTED_CONSTANT_ELEMENTS + 1

        class Holder(nn.Module):
            def __init__(self):
                super().__init__()
                self.big = torch.zeros(size)

        graph = Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.randn(1)
        big = graph.get_attr("big")
        out = graph.call_function(torch.ops.aten.add.Tensor, (x, big))
        graph.output((out,))
        gm = GraphModule(Holder(), graph)
        ep = SimpleNamespace(
            graph_module=gm,
            graph_signature=SimpleNamespace(
                inputs_to_parameters={},
                inputs_to_buffers={},
                inputs_to_lifted_tensor_constants={},
                user_inputs=("x",),
                user_outputs=(),
            ),
            state_dict={},
        )
        with self.assertRaisesRegex(UnsupportedOperatorError, "导入上限"):
            self.import_exported(ep)

    def test_out_of_range_integer_constant_is_rejected(self):
        """常量不进执行器入口，所以 i32 范围检查必须在导入时做。"""
        from types import SimpleNamespace

        from aetherflow.frontend import UnsupportedOperatorError
        from torch.fx import Graph, GraphModule

        class Holder(nn.Module):
            def __init__(self):
                super().__init__()
                self.big = torch.tensor([2 ** 40], dtype=torch.int64)

        graph = Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.zeros(1, dtype=torch.int32)
        big = graph.get_attr("big")
        out = graph.call_function(torch.ops.aten.add.Tensor, (x, big))
        graph.output((out,))
        gm = GraphModule(Holder(), graph)
        ep = SimpleNamespace(
            graph_module=gm,
            graph_signature=SimpleNamespace(
                inputs_to_parameters={},
                inputs_to_buffers={},
                inputs_to_lifted_tensor_constants={},
                user_inputs=("x",),
                user_outputs=(),
            ),
            state_dict={},
        )
        with self.assertRaisesRegex(UnsupportedOperatorError, "i32"):
            self.import_exported(ep)

    def test_int64_input_beyond_i32_is_rejected_at_entry(self):
        """i64 → i32 是收窄：越界值在入口报错，不静默包成别的下标。"""

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(10, 4)

            def forward(self, ids):
                return self.emb(ids)

        ids = torch.tensor([1, 2], dtype=torch.int64)
        imported = self.import_exported(torch.export.export(M().eval(), (ids,)))
        feed = imported.feed(ids=np.array([[2 ** 31]], dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "i32|范围|越界"):
            self.ref.execute(imported.graph, feed)


    # ------------------------------------------------------------------
    # bool 掩码链路：比较 / where / masked_fill
    # ------------------------------------------------------------------

    def _roundtrip_args(self, model, args):
        """多输入版本：按位置喂 numpy，逐位与 eager 比对。"""
        ep = torch.export.export(model, args)
        imported = self.import_exported(ep)
        feed = imported.feed(
            **{name: arg.detach().numpy() for name, arg in zip(imported.user_inputs, args)}
        )
        with torch.no_grad():
            expected = model(*args).numpy()
        got = list(self.ref.execute(imported.graph, feed).values())[0]
        np.testing.assert_array_equal(got, expected)
        return imported

    def test_masked_fill_lowers_to_where(self):
        class M(nn.Module):
            def forward(self, x, mask):
                return torch.masked_fill(x, mask, 7.5)

        imported = self._roundtrip_args(
            M().eval(), (torch.randn(3, 4), torch.rand(3, 4) > 0.5)
        )
        names = [n.op.name for n in imported.graph.nodes]
        self.assertIn("where", names)
        self.assertNotIn("masked_fill", names)

    def test_compare_then_where(self):
        class M(nn.Module):
            def forward(self, x, y):
                return torch.where(x > y, x - y, y - x)

        imported = self._roundtrip_args(M().eval(), (torch.randn(3, 4), torch.randn(3, 4)))
        names = [n.op.name for n in imported.graph.nodes]
        self.assertIn("gt", names)
        self.assertIn("where", names)

    def test_bool_input_flows_through_where(self):
        class M(nn.Module):
            def forward(self, x, mask):
                return torch.where(mask, x, torch.zeros_like(x))

        imported = self._roundtrip_args(
            M().eval(), (torch.randn(2, 3), torch.rand(2, 3) > 0.5)
        )
        # 掩码是用户输入，导出的图里应保留 bool 声明的 placeholder
        mask = imported.graph.find("mask")
        self.assertEqual(mask.type.dtype.value, "bool")

    def test_where_requires_bool_condition(self):
        class M(nn.Module):
            def forward(self, c, x, y):
                return torch.where(c > 0, x, y)

        self._roundtrip_args(
            M().eval(),
            (torch.randn(2, 3), torch.randn(2, 3), torch.randn(2, 3)),
        )

    def test_logical_ops_and_operator_sugar(self):
        """``& | ~`` 与 ``torch.logical_*`` 在 bool 上等价，广播沿用 numpy 规则。"""

        class Sugar(nn.Module):
            def forward(self, a, b):
                return (a & b) | ~a

        class Explicit(nn.Module):
            def forward(self, a, b):
                return torch.logical_or(torch.logical_and(a, b), torch.logical_not(a))

        example = (
            torch.tensor([[True], [False]]),
            torch.tensor([[True, False, True]]),
        )
        for model in (Sugar().eval(), Explicit().eval()):
            with self.subTest(model=type(model).__name__):
                imported, expected, got = self._import_and_run(model, example)
                np.testing.assert_array_equal(got, expected)
                names = [n.op.name for n in imported.graph.nodes]
                self.assertIn("logical_and", names)
                self.assertIn("logical_or", names)
                self.assertIn("logical_not", names)

    def test_compare_and_combine_then_where(self):
        """mask 的常见写法：两个比较用 ``&`` 组合后喂给 where。"""

        class M(nn.Module):
            def forward(self, x, y):
                mask = (x > 0) & (y > 0)
                return torch.where(mask, x, y)

        imported, expected, got = self._import_and_run(
            M().eval(), (torch.randn(2, 3), torch.randn(2, 3))
        )
        np.testing.assert_array_equal(got, expected)
        self.assertIn("logical_and", [n.op.name for n in imported.graph.nodes])

    def test_bool_cast_roundtrip(self):
        """bool 与浮点显式互转：非零为真，转回是 0/1。"""

        class M(nn.Module):
            def forward(self, x):
                return x.bool().float()

        imported, expected, got = self._import_and_run(
            M().eval(), (torch.tensor([[0.0, 1.5], [-2.0, 0.0]]),)
        )
        np.testing.assert_array_equal(got, expected)
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual([n.op.name for n in imported.graph.nodes].count("cast"), 2)

    def test_bool_graph_serializes(self):
        """bool 输出（含 bool 中间值）的图可以 JSON 往返并继续执行。"""

        from aetherflow.ir.serialize import dumps, loads

        class M(nn.Module):
            def forward(self, x, y):
                return (x > 0) & (y > 0)

        x, y = torch.randn(2, 3), torch.randn(2, 3)
        imported = self.import_exported(torch.export.export(M().eval(), (x, y)))
        feed = imported.feed(x=x.numpy(), y=y.numpy())
        before = list(self.ref.execute(imported.graph, feed).values())[0]
        restored = loads(dumps(imported.graph))
        after = list(self.ref.execute(restored, feed).values())[0]
        self.assertEqual(after.dtype, np.bool_)
        np.testing.assert_array_equal(before, after)

    def test_float_logical_is_rejected(self):
        """torch 允许浮点 logical_*（非零为真），IR 要求显式比较，前端拒绝。"""

        from aetherflow.frontend.torch_export import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x, y):
                return torch.logical_and(x, y)

        ep = torch.export.export(M().eval(), (torch.randn(2, 3), torch.randn(2, 3)))
        with self.assertRaises(UnsupportedOperatorError):
            self.import_exported(ep)

    def test_integer_bitwise_is_rejected(self):
        """整数 ``&`` 是位运算而不是逻辑与，IR 没有对应算子。"""

        from aetherflow.frontend.torch_export import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x, y):
                return x & y

        ep = torch.export.export(
            M().eval(), (torch.tensor([1, 2]), torch.tensor([2, 1]))
        )
        with self.assertRaises(UnsupportedOperatorError):
            self.import_exported(ep)

    # ------------------------------------------------------------------
    # 损失函数：mse / binary_cross_entropy / nll
    # ------------------------------------------------------------------

    def test_mse_loss_reductions(self):
        """三种 reduction 都要与 eager 一致；none 不改形状。"""

        for reduction in ("none", "mean", "sum"):
            with self.subTest(reduction=reduction):

                class M(nn.Module):
                    def forward(self, x, y):
                        return F.mse_loss(x, y, reduction=reduction)

                example = (torch.randn(2, 3), torch.randn(2, 3))
                _, expected, got = self._import_and_run(M().eval(), example)
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
                if reduction == "none":
                    self.assertEqual(got.shape, (2, 3))

    def test_binary_cross_entropy_matches(self):
        """BCE 的义务是 ``log1p(-x)`` 形式：x 接近 1 时不丢精度。"""

        for reduction in ("none", "mean", "sum"):
            with self.subTest(reduction=reduction):

                class M(nn.Module):
                    def forward(self, x, y):
                        return F.binary_cross_entropy(x, y, reduction=reduction)

                probs = torch.rand(4, 5) * 0.998 + 0.001
                targets = (torch.rand(4, 5) > 0.5).float()
                _, expected, got = self._import_and_run(M().eval(), (probs, targets))
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

    def test_nll_loss_matches(self):
        """nll_loss 的输入是 log_softmax 的结果，降级为 gather + neg。"""

        logits = torch.randn(4, 6)
        target = torch.tensor([0, 3, 5, 1], dtype=torch.int64)

        for reduction in ("none", "mean", "sum"):
            with self.subTest(reduction=reduction):

                class M(nn.Module):
                    def forward(self, x, t):
                        return F.nll_loss(F.log_softmax(x, dim=1), t, reduction=reduction)

                imported, expected, got = self._import_and_run(
                    M().eval(), (logits, target)
                )
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
                self.assertIn("gather", [n.op.name for n in imported.graph.nodes])
                self.assertNotIn("nll_loss", [n.op.name for n in imported.graph.nodes])

    def test_nll_loss_with_weight_is_rejected(self):
        from aetherflow.frontend.torch_export import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, x, t, w):
                return F.nll_loss(F.log_softmax(x, dim=1), t, weight=w)

        ep = torch.export.export(
            M().eval(),
            (
                torch.randn(4, 6),
                torch.tensor([0, 3, 5, 1], dtype=torch.int64),
                torch.rand(6),
            ),
        )
        with self.assertRaises(UnsupportedOperatorError):
            self.import_exported(ep)

    # ------------------------------------------------------------------
    # 统计：var / std
    # ------------------------------------------------------------------

    def test_var_std_match_torch(self):
        """two-pass 方差：分母是 ``n - correction``，keepdim 与 dim 组合逐一验证。"""

        x = torch.randn(2, 5, 4)

        cases = (
            (torch.var, {"dim": 1}),
            (torch.var, {"dim": (0, 2), "keepdim": True}),
            (torch.var, {"dim": 2, "correction": 0}),
            (torch.std, {"dim": 1}),
            (torch.std, {"dim": (1, 2), "keepdim": True}),
            (torch.std, {"dim": 0, "correction": 0}),
        )
        for fn, kwargs in cases:
            with self.subTest(fn=fn.__name__, kwargs=kwargs):

                class M(nn.Module):
                    def forward(self, v):
                        return fn(v, **kwargs)

                _, expected, got = self._import_and_run(M().eval(), (x,))
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_var_all_dims_yields_scalar(self):
        """全归约：keepdim=False 时输出 0 维标量，与 torch 一致。"""

        x = torch.randn(3, 4)

        class M(nn.Module):
            def forward(self, v):
                return torch.var(v)

        _, expected, got = self._import_and_run(M().eval(), (x,))
        self.assertEqual(got.shape, ())
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_std_correction_nonpositive_is_rejected(self):
        """分母必须为正：否则结果是 inf/NaN，应在构图期拒绝。"""

        from aetherflow.frontend.torch_export import UnsupportedOperatorError

        class M(nn.Module):
            def forward(self, v):
                return torch.std(v, dim=1, correction=5)

        ep = torch.export.export(M().eval(), (torch.randn(2, 5),))
        with self.assertRaisesRegex(UnsupportedOperatorError, "correction"):
            self.import_exported(ep)

    # ------------------------------------------------------------------
    # 范数与归一化
    # ------------------------------------------------------------------

    def test_vector_norm_matches_torch(self):
        """1 / 2 / inf 三种 ord 与 dim / keepdim 组合，含全归约。"""

        x = torch.randn(3, 4, 5)
        cases = (
            (2, 1, False),
            (2, (1, 2), True),
            (1, 2, False),
            (float("inf"), 1, True),
            (2, None, False),
        )
        for p, dim, keepdim in cases:
            with self.subTest(p=p, dim=dim, keepdim=keepdim):

                class M(nn.Module):
                    def forward(self, v):
                        return torch.linalg.vector_norm(v, p, dim=dim, keepdim=keepdim)

                _, expected, got = self._import_and_run(M().eval(), (x,))
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_normalize_matches_torch(self):
        """``F.normalize`` 会导出 vector_norm + clamp_min + expand_as + div。"""

        x = torch.randn(4, 6)

        class M(nn.Module):
            def forward(self, v):
                return F.normalize(v, dim=1)

        _, expected, got = self._import_and_run(M().eval(), (x,))
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_rms_norm_matches_torch(self):
        """无 weight 时补标量 1；eps=None 按 dtype 的机器 epsilon 对齐 torch。"""

        x = torch.randn(3, 4)

        class NoWeight(nn.Module):
            def forward(self, v):
                return F.rms_norm(v, (4,))

        _, expected, got = self._import_and_run(NoWeight().eval(), (x,))
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

        class WithWeight(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(4))

            def forward(self, v):
                return F.rms_norm(v, (4,), self.w, 1e-5)

        imported, expected, got = self._import_and_run(WithWeight().eval(), (x,))
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
        self.assertIn("rmsnorm", [n.op.name for n in imported.graph.nodes])

    # ------------------------------------------------------------------
    # 逐元素降解
    # ------------------------------------------------------------------

    def test_elementwise_decompositions_match_torch(self):
        x = torch.randn(3, 4)
        y = torch.randn(3, 4) + 2.0  # 除数避开 0
        w = torch.rand(3, 4)

        cases = {
            "logaddexp": (torch.logaddexp, (x, y)),
            "hypot": (torch.hypot, (x, y)),
            "lerp_scalar": (lambda a, b: torch.lerp(a, b, 0.3), (x, y)),
            "lerp_tensor": (lambda a, b, c: torch.lerp(a, b, c), (x, y, w)),
            "addcmul": (lambda a, b: torch.addcmul(a, b, b, value=0.5), (x, y)),
            "trunc": (torch.trunc, (x,)),
            "exp2": (torch.exp2, (x,)),
            "floor_divide": (torch.floor_divide, (x, y)),
            "remainder": (torch.remainder, (x, y)),
            "sinc": (torch.sinc, (x,)),
        }
        for name, (fn, example) in cases.items():
            with self.subTest(name=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), example)
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_logaddexp_handles_infinities(self):
        """两个输入同为 ±inf 时 |a-b| 是 NaN，降解式要显式折叠成 0。"""

        cases = (
            (float("inf"), float("inf")),
            (float("-inf"), float("-inf")),
            (float("inf"), 0.0),
            (float("-inf"), 0.0),
        )
        for a_val, b_val in cases:
            with self.subTest(a=a_val, b=b_val):
                a = torch.tensor([a_val], dtype=torch.float32)
                b = torch.tensor([b_val], dtype=torch.float32)

                class M(nn.Module):
                    def forward(self, u, v):
                        return torch.logaddexp(u, v)

                _, expected, got = self._import_and_run(M().eval(), (a, b))
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_hypot_avoids_intermediate_overflow(self):
        """1e20 的平方会溢出 f32，稳定式必须先提公因子。"""

        x = torch.tensor([1e20], dtype=torch.float32)
        y = torch.tensor([1e20], dtype=torch.float32)

        class M(nn.Module):
            def forward(self, u, v):
                return torch.hypot(u, v)

        _, expected, got = self._import_and_run(M().eval(), (x, y))
        np.testing.assert_allclose(got, expected, rtol=1e-5)
        self.assertTrue(np.isfinite(got).all())

    def test_nan_inf_predicates_match_torch(self):
        x = torch.tensor(
            [[1.0, float("nan")], [float("inf"), float("-inf")]], dtype=torch.float32
        )
        for fn in (torch.isnan, torch.isinf, torch.isfinite):
            with self.subTest(fn=fn.__name__):

                class M(nn.Module):
                    def forward(self, v):
                        return fn(v)

                _, expected, got = self._import_and_run(M().eval(), (x,))
                np.testing.assert_array_equal(got, expected)

    def test_group_norm_matches_torch(self):
        """多组 / 全分组、带与不带仿射参数，与 ``F.group_norm`` 对拍。"""

        cases = (
            # (形状, 分组数, 是否带仿射)
            ((2, 6, 4, 5), 3, False),
            ((2, 6, 4, 5), 3, True),
            ((3, 4, 2, 2), 4, True),
            ((2, 8, 6), 2, False),
        )
        for shape, groups, affine in cases:
            with self.subTest(shape=shape, groups=groups, affine=affine):

                class M(nn.Module):
                    def __init__(self):
                        super().__init__()
                        channels = shape[1]
                        if affine:
                            self.w = nn.Parameter(torch.randn(channels))
                            self.b = nn.Parameter(torch.randn(channels))

                    def forward(self, v):
                        if affine:
                            return F.group_norm(v, groups, self.w, self.b)
                        return F.group_norm(v, groups)

                _, expected, got = self._import_and_run(
                    M().eval(), (torch.randn(*shape),)
                )
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_nan_to_num_matches_torch(self):
        x = torch.tensor(
            [[1.0, float("nan")], [float("inf"), float("-inf")]], dtype=torch.float32
        )

        class Default(nn.Module):
            def forward(self, v):
                return torch.nan_to_num(v)

        _, expected, got = self._import_and_run(Default().eval(), (x,))
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

        class Custom(nn.Module):
            def forward(self, v):
                return torch.nan_to_num(v, nan=0.5, posinf=1e4, neginf=-1e4)

        _, expected, got = self._import_and_run(Custom().eval(), (x,))
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_one_hot_matches_torch(self):
        x = torch.tensor([0, 4, 1, 4], dtype=torch.int64)

        class M(nn.Module):
            def forward(self, v):
                return F.one_hot(v, num_classes=5)

        imported, expected, got = self._import_and_run(M().eval(), (x,))
        np.testing.assert_array_equal(got, expected)
        # 直接落到 IR 的 one_hot 算子，而不是 constant+eq+cast 的展开：
        # 越界检查与 i32 输出由算子层负责，图上少两个中间节点。
        self.assertIn("one_hot", [n.op.name for n in imported.graph.nodes])
        self.assertNotIn("eq", [n.op.name for n in imported.graph.nodes])

    def test_einsum_matches_eager(self):
        """``aten.einsum`` 的方程落在 attrs、操作数按列表展开，结果与 eager 一致。"""

        class M(nn.Module):
            def forward(self, a, b):
                return torch.einsum("ij,jk->ik", a, b)

        a, b = torch.randn(3, 5), torch.randn(5, 4)
        ep = torch.export.export(M().eval(), (a, b))
        imported = self.import_exported(ep)
        feed = imported.feed(
            **{
                name: tensor.numpy()
                for name, tensor in zip(imported.user_inputs, (a, b))
            }
        )
        with torch.no_grad():
            expected = M()(a, b).numpy()
        got = list(self.ref.execute(imported.graph, feed).values())[0]
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
        self.assertIn("einsum", [n.op.name for n in imported.graph.nodes])

    def test_index_select_matches_torch(self):
        x = torch.randn(4, 6)
        cases = (
            (0, torch.tensor([3, 0], dtype=torch.int64)),
            (1, torch.tensor([5, 1, 2], dtype=torch.int64)),
        )
        for dim, index in cases:
            with self.subTest(dim=dim):

                class M(nn.Module):
                    def forward(self, v, idx):
                        return torch.index_select(v, dim, idx)

                _, expected, got = self._import_and_run(M().eval(), (x, index))
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_gather_matches_torch(self):
        x2 = torch.randn(4, 6)
        x3 = torch.randn(3, 6, 4)
        cases = (
            # dim=0，index 的行数比 input 少
            (0, x2, torch.tensor([[3, 0, 2, 1, 3, 0], [1, 1, 0, 3, 2, 2]])),
            # 负 dim，index 的列数比 input 少
            (-1, x2, torch.tensor([[5, 1, 2], [0, 3, 4], [2, 2, 2], [1, 0, 5]])),
            # dim 维比 input 长（torch 允许，index 值仍须在范围内）
            (1, x2, torch.randint(0, 6, (4, 8))),
            # 3 维 + 两个非 dim 维同时变小
            (1, x3, torch.randint(0, 6, (2, 6, 3))),
        )
        for dim, x, index in cases:
            with self.subTest(dim=dim, x=tuple(x.shape), index=tuple(index.shape)):

                class M(nn.Module):
                    def forward(self, v, idx):
                        return torch.gather(v, dim, idx)

                _, expected, got = self._import_and_run(M().eval(), (x, index))
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_more_activation_decompositions_match_torch(self):
        x = torch.randn(3, 5)
        cases = (
            ("mish", lambda v: F.mish(v)),
            ("selu", lambda v: F.selu(v)),
            ("log_sigmoid", lambda v: F.logsigmoid(v)),
            ("logit", lambda v: torch.logit(v)),
            ("logit_eps", lambda v: torch.logit(v, eps=0.05)),
        )
        positive = torch.rand(3, 5) * 0.8 + 0.1
        for name, fn in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, v):
                        return fn(v)

                arg = positive if name.startswith("logit") else x
                _, expected, got = self._import_and_run(M().eval(), (arg,))
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

        for dim, shape in ((-1, (2, 6)), (1, (2, 6, 3))):
            with self.subTest(op="glu", dim=dim):

                class Glu(nn.Module):
                    def forward(self, v):
                        return F.glu(v, dim=dim)

                _, expected, got = self._import_and_run(
                    Glu().eval(), (torch.randn(*shape),)
                )
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_cosine_similarity_and_isclose_match_torch(self):
        class Cos(nn.Module):
            def forward(self, u, v):
                return F.cosine_similarity(u, v, dim=1)

        a, b = torch.randn(2, 5), torch.randn(2, 5)
        _, expected, got = self._import_and_run(Cos().eval(), (a, b))
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

        class Close(nn.Module):
            def forward(self, u, v):
                return torch.isclose(u, v, rtol=1e-3, atol=1e-4)

        u = torch.tensor([1.0, 2.0, 3.0, float("nan")])
        v = torch.tensor([1.0001, 2.1, 3.0, float("nan")])
        _, expected, got = self._import_and_run(Close().eval(), (u, v))
        np.testing.assert_array_equal(got, expected)

        class CloseNan(nn.Module):
            def forward(self, p, q):
                return torch.isclose(p, q, equal_nan=True)

        _, expected, got = self._import_and_run(CloseNan().eval(), (u, v))
        np.testing.assert_array_equal(got, expected)

    def test_tile_repeat_and_atleast_match_torch(self):
        x = torch.randn(2, 4)
        cases = (
            ("tile", lambda v: v.tile(2, 3), x),
            ("tile_short", lambda v: v.tile(3), x),
            ("repeat", lambda v: v.repeat(3, 2), x),
            ("atleast_1d", lambda v: torch.atleast_1d(v), torch.randn(())),
            ("atleast_2d_1d", lambda v: torch.atleast_2d(v), torch.randn(4)),
            ("atleast_2d_0d", lambda v: torch.atleast_2d(v), torch.randn(())),
            ("atleast_3d_1d", lambda v: torch.atleast_3d(v), torch.randn(4)),
            ("atleast_3d_2d", lambda v: torch.atleast_3d(v), torch.randn(2, 4)),
        )
        for name, fn, arg in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, v):
                        return fn(v)

                _, expected, got = self._import_and_run(M().eval(), (arg,))
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_hstack_pixel_unshuffle_and_movedim_match_torch(self):
        cases = (
            ("hstack_1d", lambda p, q: torch.hstack((p, q)), torch.randn(4), torch.randn(4)),
            (
                "hstack_2d",
                lambda p, q: torch.hstack((p, q)),
                torch.randn(2, 4),
                torch.randn(2, 4),
            ),
            (
                "pixel_shuffle",
                lambda v: F.pixel_shuffle(v, 2),
                torch.randn(2, 8, 3, 5),
            ),
            (
                "pixel_unshuffle",
                lambda v: F.pixel_unshuffle(v, 2),
                torch.randn(2, 2, 6, 10),
            ),
            (
                "channel_shuffle",
                lambda v: torch.channel_shuffle(v, 2),
                torch.randn(2, 6, 3, 4),
            ),
            (
                "movedim_intlist",
                lambda v: torch.movedim(v, (0, 2), (2, 0)),
                torch.randn(2, 3, 4),
            ),
            ("movedim_int", lambda v: torch.movedim(v, -1, 0), torch.randn(2, 3, 4)),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_erfc_and_roll_match_torch(self):
        """erfc 降解成 1 - erf；roll 用 slice + concat 拼，含 dims=None 的展平。"""
        x = torch.randn(3, 5)
        cases = (
            ("erfc", lambda v: torch.special.erfc(v), x),
            ("roll_pair", lambda v: torch.roll(v, (1, 2), (0, 1)), x),
            ("roll_neg_dim", lambda v: torch.roll(v, 1, -1), x),
            ("roll_long_shift", lambda v: torch.roll(v, 7, 0), x),
            ("roll_negative", lambda v: torch.roll(v, -1, 0), x),
            ("roll_flatten", lambda v: torch.roll(v, 3), x),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_outer_and_addmv_match_torch(self):
        """outer 用 reshape + mul 拼；addmv 复用 mv 的 (M,1) 补维技巧。"""
        mat = torch.randn(3, 4)
        vec = torch.randn(4)
        bias = torch.randn(3)
        nan_bias = torch.full((3,), float("nan"))
        cases = (
            ("outer", lambda p, q: torch.outer(p, q), torch.randn(3), torch.randn(4)),
            ("addmv_default", lambda b, m, w: torch.addmv(b, m, w), bias, mat, vec),
            (
                "addmv_scaled",
                lambda b, m, w: torch.addmv(b, m, w, beta=0.5, alpha=2.0),
                bias,
                mat,
                vec,
            ),
            # beta=0 时 torch 不读 bias：bias 是 NaN 也要得到有限结果。
            ("addmv_beta0", lambda b, m, w: torch.addmv(b, m, w, beta=0.0), nan_bias, mat, vec),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    def test_addbmm_baddbmm_match_torch(self):
        """baddbmm 直接 matmul；addbmm 再沿 batch 求和。"""
        badd_bias = torch.randn(2, 3, 4)
        mm_bias = torch.randn(3, 4)
        m1 = torch.randn(2, 3, 5)
        m2 = torch.randn(2, 5, 4)
        cases = (
            ("baddbmm", lambda b, x, y: torch.baddbmm(b, x, y), badd_bias, m1, m2),
            (
                "baddbmm_scaled",
                lambda b, x, y: torch.baddbmm(b, x, y, beta=0.5, alpha=2.0),
                badd_bias,
                m1,
                m2,
            ),
            ("addbmm", lambda b, x, y: torch.addbmm(b, x, y), mm_bias, m1, m2),
            (
                "addbmm_scaled",
                lambda b, x, y: torch.addbmm(b, x, y, beta=0.5, alpha=3.0),
                mm_bias,
                m1,
                m2,
            ),
            (
                "addbmm_beta0",
                lambda b, x, y: torch.addbmm(b, x, y, beta=0.0),
                torch.full((3, 4), float("nan")),
                m1,
                m2,
            ),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


    def test_threshold_celu_heaviside_match_torch(self):
        """threshold 用 gt 保留严格大于；celu 的负半轴是 alpha*(exp(x/alpha)-1)。"""
        x = torch.randn(2, 3, 4)
        pos = x.abs() + 0.1
        cases = (
            ("threshold", lambda v: F.threshold(v, 0.2, 0.7), x),
            # x == threshold 时要换成 value（保留条件是严格大于）。
            ("threshold_boundary", lambda v: F.threshold(v, 0.0, -1.0), torch.zeros(3, 4)),
            ("celu", lambda v: F.celu(v, 2.0), x),
            ("heaviside", lambda a, b: torch.heaviside(a, b), x, pos),
            (
                "heaviside_zero",
                lambda a, b: torch.heaviside(a, b),
                torch.zeros(5),
                pos.reshape(-1)[:5],
            ),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_xlogy_logaddexp2_frac_fix_match_torch(self):
        """xlogy 在 x==0 时直接给 0；logaddexp2 的相等分支不能产生 NaN。"""
        x = torch.randn(2, 3, 4)
        pos = x.abs() + 0.1
        cases = (
            ("xlogy", lambda a, b: torch.xlogy(a, b), pos, pos),
            # x == 0 且 y == 0：log(0) 是 -inf，必须走 where 的 0 分支。
            ("xlogy_zero", lambda a, b: torch.xlogy(a, b), torch.zeros(3, 4), torch.zeros(3, 4)),
            ("logaddexp2", lambda a, b: torch.logaddexp2(a, b), x, x + 3.0),
            # 两个输入相等时 |a-b| == 0，稳定式不能算出 log2(1+1)。
            ("logaddexp2_equal", lambda a, b: torch.logaddexp2(a, b), x, x.clone()),
            ("frac", torch.frac, x),
            ("fix", torch.fix, x),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_nanmean_match_torch(self):
        """NaN 先换 0 求和、再除以非 NaN 个数；全 NaN 时 0/0 得 NaN。"""
        base = torch.randn(2, 3, 4).abs() + 0.1
        base[0, 0, 0] = float("nan")
        base[1, 2, 3] = float("nan")
        cases = (
            ("all_dims", lambda v: torch.nanmean(v), base),
            ("one_dim", lambda v: torch.nanmean(v, dim=1), base),
            (
                "two_dims_keepdim",
                lambda v: torch.nanmean(v, dim=(0, 2), keepdim=True),
                base,
            ),
            ("all_nan", lambda v: torch.nanmean(v), torch.full((2, 3), float("nan"))),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )


    def test_addcdiv_addr_match_torch(self):
        """addcdiv 是 value·(t1/t2) 后相加；addr 的 beta=0 不读 base。"""
        x = torch.randn(2, 3, 4)
        y = torch.randn(2, 3, 4)
        pos = y.abs() + 0.5
        base = torch.randn(3, 4)
        v1 = torch.randn(3)
        v2 = torch.randn(4)
        cases = (
            ("addcdiv", lambda a, b, c: torch.addcdiv(a, b, c), x, y, pos),
            (
                "addcdiv_value",
                lambda a, b, c: torch.addcdiv(a, b, c, value=2.0),
                x,
                y,
                pos,
            ),
            ("addr", lambda a, b, c: torch.addr(a, b, c), base, v1, v2),
            (
                "addr_scaled",
                lambda a, b, c: torch.addr(a, b, c, beta=0.5, alpha=2.0),
                base,
                v1,
                v2,
            ),
            # beta=0 时 torch 不读 base：base 是 NaN 也要得到有限结果。
            (
                "addr_beta0_nan",
                lambda a, b, c: torch.addr(a, b, c, beta=0.0),
                torch.full((3, 4), float("nan")),
                v1,
                v2,
            ),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_more_loss_decompositions_match_torch(self):
        """kl_div / soft_margin / smooth_l1 / l1 的 reduction 与数值边界。"""
        x = torch.randn(2, 3, 4)
        y = torch.randn(2, 3, 4)
        pos = y.abs() + 0.5
        tgt0 = pos.clone()
        tgt0[0, 0, 0] = 0.0
        cases = (
            ("kl_none", lambda a, b: F.kl_div(a, b, reduction="none"), x, pos),
            ("kl_mean", lambda a, b: F.kl_div(a, b), x, pos),
            ("kl_sum", lambda a, b: F.kl_div(a, b, reduction="sum"), x, pos),
            (
                "kl_batchmean",
                lambda a, b: F.kl_div(a, b, reduction="batchmean"),
                x,
                pos,
            ),
            # target == 0 时按定义贡献 0，不能算出 0·(-inf) = NaN。
            (
                "kl_zero_target",
                lambda a, b: F.kl_div(a, b, reduction="none"),
                x,
                tgt0,
            ),
            (
                "soft_margin",
                lambda a, b: F.soft_margin_loss(a, b),
                x,
                torch.sign(y),
            ),
            (
                "soft_margin_sum",
                lambda a, b: F.soft_margin_loss(a, b, reduction="sum"),
                x,
                torch.sign(y),
            ),
            ("smooth_l1", lambda a, b: F.smooth_l1_loss(a, b), x, y),
            (
                "smooth_l1_beta",
                lambda a, b: F.smooth_l1_loss(a, b, beta=0.5),
                x,
                y,
            ),
            # beta=0 时 torch 退化成 l1_loss 节点。
            (
                "smooth_l1_beta0",
                lambda a, b: F.smooth_l1_loss(a, b, beta=0.0),
                x,
                y,
            ),
            (
                "smooth_l1_none",
                lambda a, b: F.smooth_l1_loss(a, b, reduction="none"),
                x,
                y,
            ),
            ("l1", lambda a, b: F.l1_loss(a, b), x, y),
            ("l1_sum", lambda a, b: F.l1_loss(a, b, reduction="sum"), x, y),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )


    def test_cdist_and_pairwise_distance_match_torch(self):
        """cdist 用广播点对展开；pairwise_distance 的 eps 加在每个差值上。"""
        a2 = torch.randn(4, 5)
        b2 = torch.randn(3, 5)
        a3 = torch.randn(2, 4, 5)
        b3 = torch.randn(2, 3, 5)
        cases = (
            ("cdist_p2", lambda a, b: torch.cdist(a, b), a2, b2),
            ("cdist_p1", lambda a, b: torch.cdist(a, b, p=1), a2, b2),
            (
                "cdist_pinf",
                lambda a, b: torch.cdist(a, b, p=float("inf")),
                a2,
                b2,
            ),
            ("cdist_batch", lambda a, b: torch.cdist(a, b), a3, b3),
            (
                "pairwise",
                lambda a, b: F.pairwise_distance(a, b),
                a2,
                torch.randn(4, 5),
            ),
            (
                "pairwise_p1_keepdim",
                lambda a, b: F.pairwise_distance(a, b, p=1, keepdim=True),
                a2,
                torch.randn(4, 5),
            ),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_triplet_kron_cartesian_prod_match_torch(self):
        """triplet 复用 p 范数；kron 用交错 reshape；cartesian_prod 输出多列。"""
        a2 = torch.randn(4, 5)
        cases = (
            (
                "triplet",
                lambda x, p, n: F.triplet_margin_loss(x, p, n),
                a2,
                torch.randn(4, 5),
                torch.randn(4, 5),
            ),
            (
                "triplet_p1_sum",
                lambda x, p, n: F.triplet_margin_loss(
                    x, p, n, margin=0.5, p=1, reduction="sum"
                ),
                a2,
                torch.randn(4, 5),
                torch.randn(4, 5),
            ),
            (
                "kron_2d",
                lambda a, b: torch.kron(a, b),
                torch.randn(2, 3),
                torch.randn(2, 4),
            ),
            # 秩不同：kron 在左侧补 1，结果是 (1*3, 2*4)。
            (
                "kron_rank",
                lambda a, b: torch.kron(a, b),
                torch.randn(3),
                torch.randn(2, 4),
            ),
            (
                "cartesian_2",
                lambda a, b: torch.cartesian_prod(a, b),
                torch.randn(3),
                torch.randn(4),
            ),
            (
                "cartesian_3",
                lambda a, b, c: torch.cartesian_prod(a, b, c),
                torch.randn(2),
                torch.randn(3),
                torch.randn(4),
            ),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_flip_rot_unfold_diag_match_torch(self):
        """flip / rot90 / unfold 用视图拼装；diagonal / diag 用常量下标或掩码。"""
        x3 = torch.randn(2, 3, 4)
        square = torch.randn(3, 3)
        cases = (
            ("fliplr", lambda a: torch.fliplr(a), x3),
            ("flipud", lambda a: torch.flipud(a), x3),
            ("rot90_1", lambda a: torch.rot90(a, 1, [1, 2]), x3),
            ("rot90_2", lambda a: torch.rot90(a, 2, [1, 2]), x3),
            ("rot90_3", lambda a: torch.rot90(a, 3, [1, 2]), x3),
            ("rot90_neg", lambda a: torch.rot90(a, -1), square),
            ("unfold_last", lambda a: a.unfold(2, 2, 1), x3),
            ("unfold_dim1", lambda a: a.unfold(1, 2, 2), x3),
            ("diagonal", lambda a: torch.diagonal(a), square),
            (
                "diagonal_batch",
                lambda a: torch.diagonal(a, offset=1, dim1=1, dim2=2),
                x3,
            ),
            ("diagonal_neg", lambda a: torch.diagonal(a, offset=-1), square),
            ("diag_2d", lambda a: torch.diag(a), square),
            ("diag_1d", lambda a: torch.diag(a), torch.randn(4)),
            ("diag_embed", lambda a: torch.diag_embed(a), square),
            ("diag_embed_off", lambda a: torch.diag_embed(a, offset=1), x3),
            ("trace", lambda a: torch.trace(a), square),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_inner_vdot_tensordot_pdist_renorm_match_torch(self):
        """内积类走 reshape + matmul；pdist 复用点对展开；renorm 用范数截断。"""
        x3 = torch.randn(2, 3, 4)
        matrix = torch.randn(4, 5)
        cases = (
            ("inner", lambda a, b: torch.inner(a, b), x3, torch.randn(4)),
            ("inner_vec", lambda a, b: torch.inner(a, b), torch.randn(5), torch.randn(5)),
            ("vdot", lambda a, b: torch.vdot(a, b), torch.randn(12), torch.randn(12)),
            (
                "tensordot",
                lambda a, b: torch.tensordot(a, b, dims=([1, 2], [0, 1])),
                x3,
                torch.randn(3, 4, 5),
            ),
            (
                "tensordot_outer",
                lambda a, b: torch.tensordot(a, b, dims=0),
                torch.randn(2, 3),
                torch.randn(4),
            ),
            ("pdist", lambda a: F.pdist(a), matrix),
            ("pdist_p1", lambda a: F.pdist(a, p=1), matrix),
            ("pdist_pinf", lambda a: F.pdist(a, p=float("inf")), matrix),
            ("renorm", lambda a: torch.renorm(a, 2, 0, 1.0), matrix),
            ("renorm_p1", lambda a: torch.renorm(a, 1, 1, 2.0), matrix),
            ("renorm_nochange", lambda a: torch.renorm(a, 2, 0, 100.0), matrix),
        )
        for name, fn, *inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), tuple(inputs))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_meshgrid_take_along_dim_match_torch(self):
        """meshgrid 是广播视图；take_along_dim 要求非 dim 维与输入等长。"""

        class MeshIJ(nn.Module):
            def forward(self, a, b):
                return torch.stack(torch.meshgrid(a, b, indexing="ij"))

        class MeshXY(nn.Module):
            def forward(self, a, b):
                return torch.stack(torch.meshgrid(a, b, indexing="xy"))

        cases = (
            ("mesh_ij", MeshIJ(), (torch.randn(2), torch.randn(3))),
            ("mesh_xy", MeshXY(), (torch.randn(2), torch.randn(3))),
            (
                "take_dim1",
                lambda a, i: torch.take_along_dim(a, i, dim=1),
                (torch.randn(3, 4), torch.tensor([[0, 2], [1, 1], [2, 0]])),
            ),
            (
                "take_dim0",
                lambda a, i: torch.take_along_dim(a, i, dim=0),
                (torch.randn(3, 4), torch.tensor([[0, 1, 2, 0], [2, 1, 0, 2]])),
            ),
            (
                "take_flat",
                lambda a, i: torch.take_along_dim(a, i, dim=None),
                (
                    torch.randn(3, 4),
                    torch.tensor([[0, 5], [1, 4], [2, 3], [3, 2], [4, 1], [5, 0]]),
                ),
            ),
        )
        for name, fn, inputs in cases:
            with self.subTest(op=name):
                if isinstance(fn, nn.Module):
                    model = fn.eval()
                else:

                    class M(nn.Module):
                        def forward(self, *v):
                            return fn(*v)

                    model = M().eval()
                _, expected, got = self._import_and_run(model, inputs)
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_div_mode_prelu_shrink_match_torch(self):
        """div 的截断/地板取整、prelu、rrelu(eval) 与两种 shrink。"""

        x = torch.randn(2, 3, 4)
        pos = torch.rand(2, 3, 4) + 0.5
        signed = torch.randn(2, 3, 4)
        cases = (
            (
                "div_trunc",
                lambda a, b: torch.div(a, b, rounding_mode="trunc"),
                (signed, pos),
            ),
            (
                "div_floor",
                lambda a, b: torch.div(a, b, rounding_mode="floor"),
                (signed, pos),
            ),
            ("prelu_channel", lambda a, w: F.prelu(a, w), (x, torch.rand(3))),
            ("prelu_scalar", lambda a, w: F.prelu(a, w), (x, torch.rand(1))),
            ("rrelu_default", lambda a: F.rrelu(a, training=False), (x,)),
            (
                "rrelu_custom",
                lambda a: F.rrelu(a, lower=0.1, upper=0.3, training=False),
                (x,),
            ),
            ("hardshrink", lambda a: F.hardshrink(a, lambd=0.3), (x,)),
            ("softshrink", lambda a: F.softshrink(a, lambd=0.3), (x,)),
            (
                "xlog1py",
                lambda a, b: torch.special.xlog1py(a, b),
                (
                    torch.tensor([0.0, 1.0, -2.0, 3.0]),
                    torch.tensor([-1.0, 0.5, 0.25, -0.5]),
                ),
            ),
        )
        for name, fn, inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), inputs)
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_embedding_and_nll_losses_match_torch(self):
        """带 logits 的 BCE 与 embedding / ranking / nll 类损失。"""

        logits = torch.randn(4, 3)
        target = torch.rand(4, 3)
        a = torch.randn(4, 3)
        b = torch.randn(4, 3)
        sign = torch.tensor([1.0, -1.0, 1.0, -1.0])
        pos_counts = torch.rand(4, 3) + 0.5
        # weight 必须建在 lambda 外：lambda 内的 torch.rand 会留下 aten.rand.default，
        # 随机算子没法在导出期折叠成常量。
        bce_weight = torch.rand(4, 3)
        margin_weight = torch.rand(5)
        cases = (
            (
                "bce_logits_mean",
                lambda x, t: F.binary_cross_entropy_with_logits(x, t),
                (logits, target),
            ),
            (
                "bce_logits_pos_weight",
                lambda x, t: F.binary_cross_entropy_with_logits(
                    x, t, pos_weight=torch.tensor([1.5, 0.5, 2.0])
                ),
                (logits, target),
            ),
            (
                "bce_logits_weight_sum",
                lambda x, t: F.binary_cross_entropy_with_logits(
                    x, t, weight=bce_weight, reduction="sum"
                ),
                (logits, target),
            ),
            (
                "hinge",
                lambda x, t: F.hinge_embedding_loss(x, t, margin=0.7),
                (torch.randn(4), sign),
            ),
            (
                "cosine_embedding",
                lambda x, y, t: F.cosine_embedding_loss(x, y, t, margin=0.3),
                (a, b, sign),
            ),
            (
                "margin_ranking",
                lambda x, y, t: F.margin_ranking_loss(x, y, t, margin=0.4),
                (torch.randn(4), torch.randn(4), sign),
            ),
            (
                "multi_margin_p1",
                lambda x, t: F.multi_margin_loss(x, t, p=1, margin=1.0),
                (torch.randn(4, 5), torch.tensor([0, 2, 1, 4])),
            ),
            (
                "multi_margin_p2_weight",
                lambda x, t: F.multi_margin_loss(
                    x, t, p=2, margin=0.5, weight=margin_weight
                ),
                (torch.randn(4, 5), torch.tensor([0, 2, 1, 4])),
            ),
            (
                "huber",
                lambda x, y: F.huber_loss(x, y, delta=0.5),
                (a, b),
            ),
            (
                "poisson_log_input",
                lambda x, t: F.poisson_nll_loss(x, t, log_input=True),
                (torch.randn(4, 3), pos_counts),
            ),
            (
                "poisson_linear_full",
                lambda x, t: F.poisson_nll_loss(
                    x, t, log_input=False, full=True, reduction="sum"
                ),
                (pos_counts, torch.rand(4, 3) + 0.5),
            ),
        )
        for name, fn, inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), inputs)
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_flip_reduce_and_cross_entropy_match_torch(self):
        """flip / argmin / amin / logsumexp / dist / 对数家族 / 交叉熵。"""

        x = torch.randn(3, 4)
        y = torch.randn(3, 4) + 2.0
        logits = torch.randn(3, 5)
        cls = torch.tensor([0, 2, 4])
        logits_nd = torch.randn(2, 5, 6)
        cls_nd = torch.randint(0, 5, (2, 6))
        infs = torch.tensor([[-float("inf"), 0.0, float("inf")]])
        cases = (
            ("flip_two_dims", lambda a: torch.flip(a, (0, 1)), (x,)),
            ("flip_negative", lambda a: torch.flip(a, [-1]), (x,)),
            ("argmin_dim", lambda a: torch.argmin(a, dim=1), (x,)),
            ("argmin_flat", lambda a: torch.argmin(a), (x,)),
            ("argmin_keepdim", lambda a: torch.argmin(a, dim=0, keepdim=True), (x,)),
            ("amin_dim", lambda a: torch.amin(a, dim=1), (x,)),
            ("amin_all", lambda a: torch.amin(a), (x,)),
            ("logsumexp_dim", lambda a: torch.logsumexp(a, dim=1), (x,)),
            (
                "logsumexp_keepdim",
                lambda a: torch.logsumexp(a, dim=1, keepdim=True),
                (x,),
            ),
            ("dist_p2", lambda a, b: torch.dist(a, b), (x, y)),
            ("dist_p1", lambda a, b: torch.dist(a, b, p=1), (x, y)),
            ("atan2", lambda a, b: torch.atan2(a, b), (x, y - 2.0)),
            # log1p 必须走专用算子：小量上 log(1+x) 的组合会丢相对精度。
            ("log1p", lambda a: torch.log1p(a), (x * 1e-6,)),
            ("log2", lambda a: torch.log2(a.abs() + 1.0), (x,)),
            ("log10", lambda a: torch.log10(a.abs() + 1.0), (x,)),
            ("sgn", lambda a: torch.sgn(a), (x,)),
            ("isneginf", lambda a: torch.isneginf(a), (infs,)),
            ("isposinf", lambda a: torch.isposinf(a), (infs,)),
            (
                "cross_entropy_mean",
                lambda a, t: F.cross_entropy(a, t),
                (logits, cls),
            ),
            (
                "cross_entropy_sum",
                lambda a, t: F.cross_entropy(a, t, reduction="sum"),
                (logits, cls),
            ),
            (
                "cross_entropy_none",
                lambda a, t: F.cross_entropy(a, t, reduction="none"),
                (logits, cls),
            ),
            (
                "cross_entropy_nd",
                lambda a, t: F.cross_entropy(a, t),
                (logits_nd, cls_nd),
            ),
        )
        for name, fn, inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), inputs)
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                )

    def test_sort_searchsorted_and_norm_match_torch(self):
        """sort / argsort / linalg_norm / searchsorted / bucketize。"""
        x = torch.randn(4, 5)
        ties = torch.tensor([[3.0, 1.0, 3.0], [1.0, 3.0, 1.0]])
        sseq = torch.tensor([1.0, 3.0, 5.0, 7.0])
        vals = torch.tensor([[0.0, 2.0, 3.0], [6.0, 8.0, 4.0]])

        # sort 是多输出：values 与 indices 都要对拍，不能走 _import_and_run
        # （那里只取第一个返回值）。
        for name, fn, args in (
            ("sort_asc", lambda a: torch.sort(a, dim=1), (x,)),
            ("sort_desc", lambda a: torch.sort(a, dim=-1, descending=True), (x,)),
            # 并列值：只有 stable=True 才保证索引与稳定排序一致。
            ("sort_stable", lambda a: torch.sort(a, dim=1, stable=True), (ties,)),
        ):
            with self.subTest(op=name):

                class S(nn.Module):
                    def forward(self, a):
                        return fn(a)

                ep = torch.export.export(S().eval(), args)
                imported = self.import_exported(ep)
                feed = imported.feed(**{imported.user_inputs[0]: args[0].numpy()})
                expected = tuple(
                    t.numpy() for t in S().eval()(*args)
                )
                got = self.ref.execute(imported.graph, feed)
                out_names = imported.graph.output_names
                self.assertEqual(len(out_names), 2)
                np.testing.assert_allclose(
                    got[out_names[0]], expected[0], rtol=1e-6, atol=1e-6
                )
                np.testing.assert_array_equal(got[out_names[1]], expected[1])

        cases = (
            ("argsort_desc", lambda a: torch.argsort(a, dim=1, descending=True), (x,)),
            ("argsort_stable", lambda a: torch.argsort(a, dim=1, stable=True), (ties,)),
            ("norm_vec", lambda a: torch.linalg.norm(a, dim=1), (x,)),
            ("norm_all", lambda a: torch.linalg.norm(a), (x,)),
            ("norm_fro", lambda a: torch.linalg.norm(a, "fro"), (x,)),
            ("norm_two_dims", lambda a: torch.linalg.norm(a, dim=(0, 1)), (x,)),
            (
                "norm_keepdim",
                lambda a: torch.linalg.norm(a, dim=1, keepdim=True),
                (x,),
            ),
            (
                "searchsorted_left",
                lambda a, b: torch.searchsorted(a, b),
                (sseq, vals),
            ),
            (
                "searchsorted_right",
                lambda a, b: torch.searchsorted(a, b, right=True),
                (sseq, vals),
            ),
            ("bucketize_left", lambda a: torch.bucketize(a, sseq), (vals,)),
            (
                "bucketize_right",
                lambda a: torch.bucketize(a, sseq, right=True),
                (vals,),
            ),
        )
        for name, fn, inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), inputs)
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


    def test_reshape_infer_cumprod_nansum_repeat_linspace(self):
        """5.72：-1 推断、cumprod、nansum、repeat_interleave、linspace。"""
        # -1 推断：IR 的 reshape 不收 -1，前端必须按元素数补出来。
        for name, fn, shape, expected_shape in (
            ("view_-1", lambda a: a.view(-1, 4), (2, 3, 4), (6, 4)),
            ("reshape_-1", lambda a: a.reshape(4, -1), (2, 3, 4), (4, 6)),
            ("view_-1_last", lambda a: a.view(2, -1), (2, 3, 4), (2, 12)),
        ):
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, a):
                        return fn(a)

                _, expected, got = self._import_and_run(
                    M().eval(), (torch.randn(*shape),)
                )
                self.assertEqual(got.shape, expected_shape)
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

        cases = (
            ("cumprod_dim1", lambda a: a.cumprod(1), (torch.randn(2, 4, 3),)),
            (
                "cumprod_dtype",
                lambda a: a.cumprod(-1, dtype=torch.float64),
                (torch.randn(2, 3, 5),),
            ),
            ("repeat_dim", lambda a: a.repeat_interleave(2, 1), (torch.randn(2, 3, 4),)),
            ("repeat_flat", lambda a: a.repeat_interleave(3), (torch.randn(2, 3),)),
            (
                "linspace",
                lambda a: torch.linspace(0.1, 2.0, 7) + a * 0,
                (torch.zeros(7),),
            ),
            (
                "linspace_one",
                lambda a: torch.linspace(0.1, 2.0, 1) + a * 0,
                (torch.zeros(1),),
            ),
            (
                "linspace_f64",
                lambda a: torch.linspace(-1.0, 1.0, 5, dtype=torch.float64) + a * 0,
                (torch.zeros(5, dtype=torch.float64),),
            ),
        )
        for name, fn, inputs in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, *v):
                        return fn(*v)

                _, expected, got = self._import_and_run(M().eval(), inputs)
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

        # nansum：NaN 位置按 0 计；dim=None 是全归约，dtype 先 cast。
        nan_tensor = torch.tensor([[1.0, float("nan")], [3.0, 2.0]])
        for name, fn in (
            ("nansum_dim", lambda a: torch.nansum(a, dim=1)),
            ("nansum_all", lambda a: torch.nansum(a)),
            (
                "nansum_keepdim_f64",
                lambda a: torch.nansum(
                    a, dim=0, keepdim=True, dtype=torch.float64
                ),
            ),
        ):
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, a):
                        return fn(a)

                _, expected, got = self._import_and_run(
                    M().eval(), (nan_tensor.clone(),)
                )
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=1e-6, equal_nan=True
                )

    def test_instance_norm_upsample_nearest_fmod(self):
        """5.73：instance_norm、最近邻插值、fmod（含 inf 掩码）。"""
        x = torch.randn(2, 3, 4, 5)
        for name, model, inputs in (
            ("in_2d_affine", nn.InstanceNorm2d(3, affine=True), (x,)),
            ("in_2d_plain", nn.InstanceNorm2d(3), (x,)),
            ("in_1d", nn.InstanceNorm1d(3), (torch.randn(2, 3, 7),)),
            ("in_3d", nn.InstanceNorm3d(3), (torch.randn(2, 3, 3, 4, 2),)),
        ):
            with self.subTest(op=name):
                _, expected, got = self._import_and_run(model.eval(), inputs)
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

        cases = (
            ("size", lambda a: F.interpolate(a, size=(8, 10), mode="nearest")),
            ("scale", lambda a: F.interpolate(a, scale_factor=2, mode="nearest")),
            ("scale_tuple", lambda a: F.interpolate(a, scale_factor=(2, 3), mode="nearest")),
        )
        for name, fn in cases:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, a):
                        return fn(a)

                _, expected, got = self._import_and_run(M().eval(), (x,))
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

        a = torch.tensor([[[-5.5, 5.5, -4.0, 4.0]], [[float("inf"), -float("inf"), 0.0, 7.0]]])
        divisors = (
            ("finite", torch.tensor([[[2.0, 2.0, 3.0, -3.0]]])),
            ("inf", torch.tensor([[[float("inf"), -float("inf"), 1.0, 1.0]]])),
            ("zero", torch.tensor([[[0.0, 0.0, 1.0, 1.0]]])),
        )
        for name, b in divisors:
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, left, right):
                        return torch.fmod(left, right)

                _, expected, got = self._import_and_run(M().eval(), (a, b))
                np.testing.assert_allclose(
                    got, expected, rtol=1e-6, atol=1e-6, equal_nan=True
                )

    def test_kthvalue_median_match_torch(self):
        """kthvalue / median 的多输出：升序下标与 NaN 传播都要与 torch 一致。"""
        x = torch.randn(3, 5)
        ties = torch.tensor([2.0, 1.0, 2.0, 2.0])
        nan_row = torch.tensor([[3.0, float("nan"), 1.0, float("nan")]])

        def run_multi(model, example):
            ep = torch.export.export(model, tuple(example))
            imported = self.import_exported(ep)
            feed = imported.feed(
                **{
                    name: tensor.numpy()
                    for name, tensor in zip(imported.user_inputs, example)
                }
            )
            with torch.no_grad():
                raw = model(*example)
            expected = tuple(t.numpy() for t in raw)
            result = self.ref.execute(imported.graph, feed)
            got = [result[name] for name in imported.graph.output_names]
            return expected, got

        for name, fn, inputs in (
            ("kthvalue_dim", lambda a: torch.kthvalue(a, 2, 1), (x,)),
            ("kthvalue_keepdim", lambda a: torch.kthvalue(a, 2, -1, True), (x,)),
            ("kthvalue_ties", lambda a: torch.kthvalue(a, 2, 0), (ties,)),
            ("median_dim", lambda a: torch.median(a, 1), (x,)),
            ("median_dim_keepdim", lambda a: torch.median(a, -1, True), (x,)),
            ("median_nan", lambda a: torch.median(a, 1), (nan_row,)),
        ):
            with self.subTest(op=name):

                class M(nn.Module):
                    def forward(self, a):
                        return fn(a)

                expected, got = run_multi(M().eval(), inputs)
                for index, (exp, act) in enumerate(zip(expected, got)):
                    if index == 1:
                        np.testing.assert_array_equal(act, exp)
                    else:
                        np.testing.assert_allclose(
                            act, exp, rtol=1e-6, atol=1e-6, equal_nan=True
                        )

        # median.default 是全展平的标量结果（单输出）。
        class Flat(nn.Module):
            def forward(self, a):
                return torch.median(a)

        _, expected, got = self._import_and_run(Flat().eval(), (x,))
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

        class FlatNan(nn.Module):
            def forward(self, a):
                return torch.median(a)

        _, expected, got = self._import_and_run(FlatNan().eval(), (nan_row,))
        np.testing.assert_allclose(got, expected, equal_nan=True)


@unittest.skipUnless(CUDA_AVAILABLE, "需要 CUDA")
class TestTorchExportOnCuda(unittest.TestCase):
    def test_block_matches_on_gpu(self):
        from aetherflow.backends.cuda import CudaBackend
        from aetherflow.frontend import import_exported

        class Block(nn.Module):
            def __init__(self, d=32):
                super().__init__()
                self.ln = nn.LayerNorm(d)
                self.proj = nn.Linear(d, d)

            def forward(self, x):
                return F.silu(self.proj(self.ln(x)))

        model = Block().eval()
        x = torch.randn(2, 8, 32)
        imported = import_exported(torch.export.export(model, (x,)))
        feed = imported.feed(x=x.numpy())

        ref = ReferenceBackend().execute(imported.graph, feed)
        cuda = CudaBackend().execute(imported.graph, feed)
        for k in ref:
            np.testing.assert_allclose(cuda[k], ref[k], rtol=1e-4, atol=1e-4)

    def test_cnn_matches_on_gpu(self):
        """CNN 的真正验收：torch 导出 -> IR -> CUDA 与参考后端逐点一致。"""
        from aetherflow.backends.cuda import CudaBackend
        from aetherflow.frontend import import_exported

        class LeNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.c1 = nn.Conv2d(1, 6, 5)
                self.c2 = nn.Conv2d(6, 16, 5)
                self.fc = nn.Linear(16 * 5 * 5, 10)

            def forward(self, x):
                x = F.max_pool2d(F.relu(self.c1(x)), 2)
                x = F.max_pool2d(F.relu(self.c2(x)), 2)
                return self.fc(torch.flatten(x, 1))

        model = LeNet().eval()
        x = torch.randn(2, 1, 32, 32)
        imported = import_exported(torch.export.export(model, (x,)))
        feed = imported.feed(x=x.numpy())

        ref = ReferenceBackend().execute(imported.graph, feed)
        cuda = CudaBackend().execute(imported.graph, feed)
        for k in ref:
            np.testing.assert_allclose(cuda[k], ref[k], rtol=1e-4, atol=1e-4)

        with torch.no_grad():
            np.testing.assert_allclose(
                list(ref.values())[0], model(x).numpy(), rtol=1e-4, atol=1e-4
            )


class TestTorchCompatMatrix(unittest.TestCase):
    """AF-32 补：torch 兼容矩阵把"验证过的版本 / dtype"写成可查询的声明。

    矩阵的意义不是"多支持几个版本"，而是让**矩阵之外**的版本显式失败：
    ``torch.export`` 的 IR 细节会随版本变，没跑过就是没跑过。
    """

    def test_matrix_rows_are_well_formed(self):
        """区间有序、verified 版本落在区间内、dtype 都是 IR 认得的名字。"""
        from aetherflow.frontend import TORCH_MATRIX, parse_torch_version
        from aetherflow.frontend.torch_export import _TORCH_DTYPE

        self.assertTrue(TORCH_MATRIX)
        for row in TORCH_MATRIX:
            self.assertLessEqual(row.min_version, row.max_version)
            self.assertTrue(row.dtypes)
            for name in row.dtypes:
                self.assertIn(name, _TORCH_DTYPE, msg=f"{name} 没有落到 IR dtype")
            for text in row.verified:
                version = parse_torch_version(text)
                self.assertTrue(row.covers(version), msg=f"{text} 不在 {row.span} 内")

    def test_parse_version_accepts_build_and_prerelease_suffixes(self):
        """``2.13.0+cpu`` / ``2.9.0a0`` / ``2.13`` 都解析成三元组。"""
        from aetherflow.frontend import parse_torch_version

        self.assertEqual(parse_torch_version("2.13.0+cpu"), (2, 13, 0))
        self.assertEqual(parse_torch_version("2.9.0a0"), (2, 9, 0))
        self.assertEqual(parse_torch_version(" 2.13 "), (2, 13, 0))
        for bad in ("", "torch", "v2"):
            with self.subTest(text=bad):
                with self.assertRaisesRegex(ValueError, "版本号"):
                    parse_torch_version(bad)

    def test_out_of_matrix_version_is_rejected(self):
        """矩阵之外的版本抛 UnsupportedTorchVersion，并带上已验证区间。"""
        from aetherflow.frontend import UnsupportedTorchVersion, matrix_row

        with self.assertRaisesRegex(UnsupportedTorchVersion, "兼容矩阵"):
            matrix_row((9, 9, 0))
        with self.assertRaisesRegex(UnsupportedTorchVersion, r"2\.9"):
            matrix_row((1, 0, 0))

    def test_check_torch_validates_the_module_version(self):
        """check_torch 只认版本号，不认"装了就行"。"""
        from types import SimpleNamespace

        from aetherflow.frontend import UnsupportedTorchVersion, check_torch

        self.assertIsNotNone(check_torch(SimpleNamespace(__version__="2.13.0+cpu")))
        with self.assertRaises(UnsupportedTorchVersion):
            check_torch(SimpleNamespace(__version__="1.7.1"))
        with self.assertRaisesRegex(ValueError, "版本号"):
            check_torch(SimpleNamespace(__version__="nightly"))

    @unittest.skipUnless(TORCH_AVAILABLE, "需要 torch")
    def test_installed_torch_is_verified(self):
        """本机装的 torch 必须落在矩阵内，且版本被标记为 verified 之外也不静默。"""
        from aetherflow.frontend import check_torch, parse_torch_version

        row = check_torch(torch)
        version = parse_torch_version(torch.__version__)
        self.assertTrue(row.covers(version))

    @unittest.skipUnless(TORCH_AVAILABLE, "需要 torch")
    def test_dtype_coverage_matches_matrix(self):
        """矩阵内的 dtype（含 bool 掩码）能导出；矩阵外显式拒绝。"""
        from aetherflow.frontend import TORCH_MATRIX
        from aetherflow.frontend.torch_export import (
            UnsupportedOperatorError,
            _require_torch,
            _to_dtype,
        )
        from aetherflow.ir.types import bf16, boolean, i32

        row = _require_torch()
        self.assertIn(row.span, "、".join(r.span for r in TORCH_MATRIX))
        self.assertIs(_to_dtype(torch.bfloat16), bf16)
        # IR 只有 i32：int32 无损、int64 收窄（越界值在入口拒绝）
        self.assertIs(_to_dtype(torch.int32), i32)
        self.assertIs(_to_dtype(torch.int64), i32)
        # bool 只作掩码载体（比较 / where / masked_fill 的条件）
        self.assertIs(_to_dtype(torch.bool), boolean)
        with self.assertRaisesRegex(UnsupportedOperatorError, "dtype"):
            _to_dtype(torch.complex64)


if __name__ == "__main__":
    unittest.main()
