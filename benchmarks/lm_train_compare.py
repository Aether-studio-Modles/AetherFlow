"""0.5B 语言模型的训练一步：AetherFlow 与 PyTorch（eager）同机对照。

与 ``framework_compare`` 的关系：那一份比的是算子与小型整图，这一份比的是
**真实 LLM 训练流程**——同一套 Qwen2.5-0.5B 结构（GQA / RoPE / SwiGLU /
RMSNorm）、同一份参数、同一批 token，先对拍损失与若干梯度，
再测「前向 + 交叉熵 + 反向 + Adam 更新」的步耗时、吞吐与峰值显存。

口径：

* **默认 f32**，两侧都不开 TF32，逐项严格对拍。``--dtype f16`` 切换成混合
  精度口径：AetherFlow 走 ``Autocast`` + ``master_weights`` + ``GradScaler``
  （参数以 f16 驻留、在 f32 主副本上更新），torch 侧用 ``autocast``；两侧
  的 softmax / 交叉熵仍按 f32 算。f16 只比损失（容差 5e-3），梯度对拍由
  ``tests/test_amp.py`` 覆盖——两边的降精度点无法逐位对齐，硬比梯度只会
  得到"差一点"的噪声。
* **step/s 与 tokens/s** 都按一步完整训练算（含优化器更新与一次损失取值）。
  两侧每步都会等一次设备同步，否则测到的是提交时间。
* **显存不并列**。torch 侧报 ``max_memory_allocated``（实测峰值）；
  AetherFlow 侧报"参数 + 梯度 + Adam 槽位 + IR 中间值静态预算"的估算。
  两者不是同一把尺子，混着比会得出没法复核的结论。
* **torch 侧不用 HuggingFace**：直接在 torch 里按同一算式重写一遍，
  不引入 HF 的层胶水，也不引额外依赖。这不是"照顾 torch"——HF 的
  ``Qwen2ForCausalLM`` 只会更慢一点。
* **两侧的 ``lm_head`` 都独立声明**，不共享 ``embed_tokens`` 的梯度。
  这与 AetherFlow 的图一致；参数计数因此高于官方 494M（630.2M），
  但两侧相同，不影响比值，也避免了把"tied 权重未合并"的已知限制
  变成吞吐差异。
* 默认两侧交替测量（共享卡上的负载会漂移）。0.5B f32 的"参数 + 梯度 +
  Adam"在每侧约 10GiB，若卡上余量不够，用 ``--only`` 分两个进程隔离测，
  此时输出里只有一侧的数字，比值一列留空——不把两次不同时刻的数字
  硬除成比值。

用法（建议在 V100 上跑真实规模，CPU 上只用于验证脚本）::

    python -m benchmarks.lm_train_compare --preset qwen2.5-0.5b --device cuda
    python -m benchmarks.lm_train_compare --preset tiny --device cpu --rounds 2
    # 两边同时驻留显存不够时，分两个进程各测一侧（此时是隔离测量，非交替）
    python -m benchmarks.lm_train_compare --preset qwen2.5-0.5b --device cuda --only aetherflow
    python -m benchmarks.lm_train_compare --preset qwen2.5-0.5b --device cuda --only torch
    # 混合精度口径（f16）。注意：V100 + seq=128/batch=1 实测两侧都更慢，
    # 见 docs/BENCHMARKS.md——小形状填不满 tensor core，打开前先按自己的
    # batch/seq 复测。
    python -m benchmarks.lm_train_compare --preset qwen2.5-0.5b --device cuda --dtype f16

只依赖 numpy 与 torch；没有 torch 时打印跳过并以 0 退出。
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from aetherflow import backward
from aetherflow.ir.graph import Graph
from aetherflow.ir.types import f32, i32
from aetherflow.models import (
    LlamaSpec,
    build_llama,
    llama_inv_freq,
    masked_lm_loss_indexed,
)
from aetherflow.train import Adam, GradScaler, ParameterStore, Trainer
from benchmarks.framework_compare import _measure_interleaved

# 数值对拍时抽查的梯度：覆盖首层、末层、norm 与注意力投影，形状都很小。
_GRAD_PROBES = (
    "model.norm.weight",
    "model.layers.0.input_layernorm.weight",
    "model.layers.0.self_attn.q_proj.weight",
)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("tiny", "qwen2.5-0.5b"), default="tiny",
                        help="tiny = CPU 可跑的小配置；qwen2.5-0.5b = 官方结构")
    parser.add_argument("--seq", type=int, default=None, help="上下文长度（默认 presets 各自值）")
    parser.add_argument("--batch", type=int, default=None, help="批大小")
    parser.add_argument("--lr", type=float, default=1e-5, help="Adam 学习率")
    parser.add_argument("--dtype", choices=("f32", "f16"), default="f32",
                        help="计算精度：f32（默认，与 torch 严格对拍）或 f16"
                             "（混合精度，参数 f32 主副本 + f16 驻留，走 tensor core）")
    parser.add_argument("--device", default="auto", help="cuda / cpu / auto（默认）")
    parser.add_argument("--rounds", type=int, default=3, help="每侧测量轮数")
    parser.add_argument("--burst", type=int, default=3, help="每轮连续步数")
    parser.add_argument("--warmup", type=int, default=2, help="预热步数（含首次图捕获）")
    parser.add_argument("--seed", type=int, default=20261128, help="参数初始化种子")
    parser.add_argument("--no-device-state", action="store_true",
                        help="关掉参数常驻显存与图捕获，走主机态每步上传参数")
    parser.add_argument("--no-check", action="store_true",
                        help="跳过数值对拍（只测速；不推荐）")
    parser.add_argument("--only", choices=("both", "aetherflow", "torch"),
                        default="both",
                        help="只测一侧（0.5B f32 两边同时驻留显存容易 OOM 时用）")
    args = parser.parse_args(argv)
    if args.rounds < 1 or args.burst < 1 or args.warmup < 0:
        parser.error("rounds、burst 必须为正数，warmup 不能为负数")
    return args


def _spec(args: argparse.Namespace) -> LlamaSpec:
    if args.preset == "qwen2.5-0.5b":
        return LlamaSpec.qwen2_5_0_5b(
            seq=args.seq or 128,
            batch=args.batch or 1,
        )
    return LlamaSpec(
        vocab_size=1024,
        d_model=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        d_ff=256,
        seq=args.seq or 32,
        batch=args.batch or 4,
    )


def _graph(spec: LlamaSpec) -> Tuple[Graph, ParameterStore]:
    graph, _ = build_llama(spec)
    logits = graph.outputs[0]
    targets = graph.input("targets", i32[spec.batch, spec.seq])
    mask = graph.input("mask", f32[spec.batch, spec.seq])
    graph.output(masked_lm_loss_indexed(graph, logits, targets, mask), "loss")
    store = ParameterStore.from_graph(
        graph, exclude=("tokens", "targets", "mask"), seed=0
    )
    return graph, store


def _batch(spec: LlamaSpec, seed: int = 0) -> Dict[str, np.ndarray]:
    """一批随机 token 与扁平标签，形状固定（静态图要求）。"""
    rng = np.random.default_rng(seed)
    batch, steps, vocab = spec.batch, spec.seq, spec.vocab_size
    tokens = rng.integers(0, vocab, size=(batch, steps)).astype(np.int32)
    labels = rng.integers(0, vocab, size=(batch, steps))
    offset = (
        np.arange(batch)[:, None] * steps + np.arange(steps)[None, :]
    ) * vocab + labels
    return {
        "tokens": tokens,
        "targets": offset.astype(np.int32),
        "mask": np.ones((batch, steps), dtype=np.float32),
    }


def _torch_params(store: ParameterStore, torch, device: str) -> Dict:
    """把 IR 参数搬成 torch 叶子张量，**保持 IR 的 ``(in, out)`` 布局**。

    不转置回 ``nn.Linear`` 的 ``(out, in)``：这里算的是 ``x @ W``，转置一次
    反而要再转回来，还多一次 2.5GB 的拷贝。参数名与形状因此与
    ``llama_param_shapes`` 完全一致，梯度的下标也对得上。

    用 ``from_numpy(...copy())`` 而不是 ``as_tensor``：CPU 上后者与 numpy
    共享存储，Adam 原地更新会同时改掉 AetherFlow 的参数，两边就不再独立。
    """
    tensors: Dict[str, object] = {}
    for name in store.names:
        arr = np.ascontiguousarray(store[name])
        tensor = torch.from_numpy(arr.copy()).to(device)
        tensors[name] = tensor.requires_grad_(True)
    return tensors


def _torch_tables(spec: LlamaSpec, torch, device: str):
    """RoPE 的 cos/sin 与因果掩码：主机按 IR 的同一算式算好再搬上去。"""
    position = np.arange(spec.seq, dtype=np.float32)[:, None]
    freqs = (position * llama_inv_freq(spec)[None, :]).astype(np.float32)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = torch.from_numpy(np.cos(emb).copy()).to(device)
    sin = torch.from_numpy(np.sin(emb).copy()).to(device)
    mask = np.tril(np.ones((spec.seq, spec.seq), dtype=np.float32))
    bias = np.where(mask > 0, 0.0, -1e9).astype(np.float32)[None, None]
    return cos, sin, torch.from_numpy(bias.copy()).to(device)


def _rmsnorm(x, weight, eps: float):
    import torch

    return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def _rope(x, cos, sin):
    import torch

    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def _torch_logits(params: Mapping[str, object], tokens, spec: LlamaSpec, tables):
    """与 ``build_llama`` 逐项对齐的前向；attention 走显式 softmax。

    刻意不用 ``scaled_dot_product_attention``：那是 torch 自己的融合内核，
    而 AetherFlow 这里是自写的 attention 内核，拿融合路径去比非融合路径
    会把"内核实现差异"混进"框架差异"里。两边都按同一串普通算子算。
    """
    import torch
    import torch.nn.functional as F

    cos, sin, mask = tables
    batch, steps = tokens.shape
    heads, kv_heads, head_dim = spec.num_heads, spec.num_kv_heads, spec.head_dim
    group = spec.group_size
    x = F.embedding(tokens, params["model.embed_tokens.weight"])
    for index in range(spec.num_layers):
        p = f"model.layers.{index}"
        h = _rmsnorm(x, params[f"{p}.input_layernorm.weight"], spec.norm_eps)
        q = h @ params[f"{p}.self_attn.q_proj.weight"]
        k = h @ params[f"{p}.self_attn.k_proj.weight"]
        v = h @ params[f"{p}.self_attn.v_proj.weight"]
        if spec.qkv_bias:
            q = q + params[f"{p}.self_attn.q_proj.bias"]
            k = k + params[f"{p}.self_attn.k_proj.bias"]
            v = v + params[f"{p}.self_attn.v_proj.bias"]
        q = q.reshape(batch, steps, heads, head_dim).transpose(1, 2)
        k = k.reshape(batch, steps, kv_heads, head_dim).transpose(1, 2)
        v = v.reshape(batch, steps, kv_heads, head_dim).transpose(1, 2)
        q = _rope(q, cos, sin)
        k = _rope(k, cos, sin)
        if group > 1:
            k = (k.unsqueeze(2).expand(batch, kv_heads, group, steps, head_dim)
                 .reshape(batch, heads, steps, head_dim))
            v = (v.unsqueeze(2).expand(batch, kv_heads, group, steps, head_dim)
                 .reshape(batch, heads, steps, head_dim))
        scores = (q @ k.transpose(-1, -2)) * spec.attn_scale + mask
        ctx = torch.softmax(scores, dim=-1) @ v
        merged = ctx.transpose(1, 2).reshape(batch, steps, heads * head_dim)
        x = x + merged @ params[f"{p}.self_attn.o_proj.weight"]
        h = _rmsnorm(x, params[f"{p}.post_attention_layernorm.weight"], spec.norm_eps)
        gate = h @ params[f"{p}.mlp.gate_proj.weight"]
        up = h @ params[f"{p}.mlp.up_proj.weight"]
        x = x + (F.silu(gate) * up) @ params[f"{p}.mlp.down_proj.weight"]
    h = _rmsnorm(x, params["model.norm.weight"], spec.norm_eps)
    return h @ params["lm_head.weight"]


def _torch_loss(params, batch: Mapping[str, np.ndarray], spec: LlamaSpec,
                torch, tables, autocast: bool = False):
    import torch.nn.functional as F

    tokens = torch.from_numpy(batch["tokens"].copy()).long().to(
        next(iter(params.values())).device
    )
    # f16 口径与 AetherFlow 的 Autocast 对齐：矩阵乘走 tensor core，损失
    # 计算（softmax / reduce）仍在 f32。用 autocast 而不是把参数转成 half，
    # 保持 f32 主副本，与 ``master_weights=True`` 是同一种语义。
    context = (
        torch.autocast("cuda", dtype=torch.float16)
        if autocast
        else contextlib.nullcontext()
    )
    with context:
        logits = _torch_logits(params, tokens, spec, tables)
    # 交叉熵在 autocast 之外按 f32 算：AetherFlow 的 Autocast pass 把
    # softmax / reduce 固定在 f32，两侧的损失口径才会一致。
    logits = logits.float()
    flat = batch["targets"].astype(np.int64)
    # 扁平标签还原成 0..V-1 的类别下标（与 masked_lm_loss_indexed 同一编码）。
    labels = flat % spec.vocab_size
    weight = batch["mask"].reshape(-1).astype(np.float32)
    labels = torch.from_numpy(labels.reshape(-1).copy()).to(logits.device)
    weight = torch.from_numpy(weight.copy()).to(logits.device, logits.dtype)
    per_token = F.cross_entropy(
        logits.reshape(-1, spec.vocab_size), labels, reduction="none"
    )
    return (per_token * weight).sum() / weight.sum()


def _check(backend, graph, store, bwd, wrt_names, batch, spec, torch, tables,
           params_t, autocast: bool = False) -> None:
    """先对拍损失与若干梯度；不一致就直接失败，不出耗时数字。

    f16 口径下两侧都只能近似相等（tensor core 的累加次序、autocast 的
    降精度点不同），容差从 f32 的 2e-3 / 2e-2 放宽到 5e-3 / 5e-2：
    仍然能抓住"算错"，但不会因为末位差异误报。
    """
    rel_tol = 5e-3 if autocast else 2e-3
    grad_tol = 5e-2 if autocast else 2e-2
    tag = "f16" if autocast else "f32"
    print(f"数值对拍（同一份参数、同一批 token、{tag}）")
    reference = backend.execute(graph, store.feed(batch))["loss"]
    torch_loss = _torch_loss(params_t, batch, spec, torch, tables, autocast)
    torch_loss.backward()
    got = np.asarray(reference, dtype=np.float64)
    want = float(torch_loss.detach().cpu())
    rel = abs(got - want) / max(abs(want), 1e-12)
    print(f"  损失  aetherflow {got:.6f} / torch {want:.6f}  相对差 {rel:.2e}")
    if rel > rel_tol:
        raise SystemExit(f"损失与 torch 不一致（相对差 {rel:.2e}），不进入计时")

    grads = backend.execute(
        bwd, {**store.feed(batch), "dloss": np.float32(1.0)}
    )
    # 反向图的输出按 ``wrt`` 顺序命名（SSA 名），不是 ``d<参数名>``。
    outputs = bwd.output_names
    for name in _GRAD_PROBES:
        if name not in wrt_names:
            continue
        actual = np.asarray(grads[outputs[wrt_names.index(name)]], dtype=np.float64)
        expected = params_t[name].grad.detach().cpu().numpy()
        scale = max(float(np.max(np.abs(expected))), 1e-12)
        diff = float(np.max(np.abs(actual - expected)))
        print(f"  {name}  最大绝对差 {diff:.2e}（梯度最大 {scale:.2e}）")
        if diff > grad_tol * scale + 1e-8:
            raise SystemExit(f"梯度 {name} 与 torch 不一致（{diff:.2e}）")
    for param in params_t.values():
        param.grad = None


def _check_f16(trainer, batch, spec, torch, tables, params_t) -> None:
    """f16 口径的入口检查：训练路径的损失 vs torch autocast 的损失。

    只比损失，不做梯度探针：f16 的梯度对拍由 ``tests/test_amp.py`` 与
    ``tests/test_train_combinations.py`` 覆盖（那里有逐项容差断言），
    benchmark 只需要确认"同一份参数下两侧损失还在同一量级"。

    ``trainer.step`` 用的是真实训练路径（Autocast + master weights +
    GradScaler），比在 f32 图上手工比对更能代表 f16 的实际行为。
    """
    with torch.no_grad():
        want32 = float(_torch_loss(params_t, batch, spec, torch, tables, False))
        want = float(_torch_loss(params_t, batch, spec, torch, tables, True))
    got = float(trainer.step(batch))
    rel = abs(got - want) / max(abs(want), 1e-12)
    rel32 = abs(want - want32) / max(abs(want32), 1e-12)
    print("数值对拍（同一份参数、同一批 token、f16）")
    print(f"  损失  aetherflow(f16) {got:.6f} / torch(f16) {want:.6f} "
          f"/ torch(f32) {want32:.6f}")
    print(f"  相对差 vs torch(f16) {rel:.2e}；torch f16 本身偏离 f32 {rel32:.2e}")
    if rel > 5e-3:
        raise SystemExit(f"f16 损失与 torch 不一致（相对差 {rel:.2e}），不进入计时")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        import torch
    except ImportError:
        print("跳过：没有安装 torch")
        return 0

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False

    spec = _spec(args)
    use_f16 = args.dtype == "f16"
    if use_f16 and not device.startswith("cuda"):
        raise SystemExit("--dtype f16 需要 CUDA 设备：CPU 后端只支持 f32/bf16")
    graph, store = _graph(spec)
    batch = _batch(spec)
    n_params = sum(int(np.prod(store[name].shape)) for name in store.names)
    tokens_per_step = int(spec.batch) * int(spec.seq)

    if device.startswith("cuda"):
        from aetherflow.backends.cuda import CudaBackend

        backend = CudaBackend()
        import cupy as cp

        sync_af = cp.cuda.Device().synchronize
        sync_torch = torch.cuda.synchronize
    else:
        from aetherflow import ReferenceBackend

        backend = ReferenceBackend()
        cp = None
        sync_af = lambda: None  # noqa: E731
        sync_torch = lambda: None  # noqa: E731

    print(f"preset={args.preset} 设备={device} torch={torch.__version__} "
          f"参数={n_params / 1e6:.1f}M 每步 token={tokens_per_step} "
          f"seq={spec.seq} batch={spec.batch} {args.dtype}")

    params_t = _torch_params(store, torch, device)
    tables = _torch_tables(spec, torch, device)
    wrt = [v for v in graph.inputs if v.name in store]
    bwd = backward(graph, wrt=wrt, active=["loss"])

    trainer = None
    if args.only in ("both", "aetherflow"):
        # Trainer 管反向图与 Adam；设备后端默认参数常驻 + 图捕获。
        trainer = Trainer(
            graph,
            store,
            Adam(store.arrays(), lr=args.lr),
            backend=backend,
            output="loss",
            device_state=False if args.no_device_state else None,
            mixed_precision="f16" if use_f16 else None,
            master_weights=use_f16,
            scaler=GradScaler() if use_f16 else None,
        )
    if not args.no_check:
        if use_f16 and trainer is not None:
            _check_f16(trainer, batch, spec, torch, tables, params_t)
        elif not use_f16:
            _check(backend, graph, store, bwd, [v.name for v in wrt], batch,
                   spec, torch, tables, params_t)
        else:
            print("跳过对拍：--only torch 在 f16 下没有 AetherFlow 侧可对比；"
                  "要验证 f16 训练路径请跑 --only aetherflow 或不加 --only")
    optimizer = None
    if args.only in ("both", "torch"):
        optimizer = torch.optim.Adam(list(params_t.values()), lr=args.lr)
    elif device.startswith("cuda"):
        # 单跑 AetherFlow 时先把 torch 的参数与缓存还回去：0.5B f32 的
        # Adam 三份状态在两张框架里各占约 10GiB，同卡共存容易 OOM。
        del params_t
        tables = None
        torch.cuda.empty_cache()

    def af_step():
        trainer.step(batch)
        sync_af()

    def torch_step():
        loss = _torch_loss(params_t, batch, spec, torch, tables, use_f16)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        sync_torch()

    steps = {}
    if args.only == "both":
        print("预热（AetherFlow 首步含参数上传与两张图捕获）")
        for _ in range(args.warmup):
            af_step()
            torch_step()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        steps["aetherflow"], steps["torch eager"] = _measure_interleaved(
            af_step, sync_af, torch_step, sync_torch, 0, args.burst, args.rounds
        )
    else:
        fn, sync, label = ((af_step, sync_af, "aetherflow") if trainer is not None
                           else (torch_step, sync_torch, "torch eager"))
        print(f"预热 {args.warmup} 步（{label}）")
        for _ in range(args.warmup):
            fn()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        from benchmarks.framework_compare import _measure

        steps[label] = _measure(fn, sync, 0, args.burst, args.rounds)

    print("\n训练一步（前向 + 交叉熵 + 反向 + Adam；设备同步后计时）")
    print(f"{'实现':<14}{'中位 ms':>10}{'step/s':>10}{'tokens/s':>12}{'×torch':>9}")
    base = steps.get("torch eager", {}).get("median_ms")
    for label, stats in steps.items():
        med = stats["median_ms"]
        ratio = "1.00x" if label == "torch eager" else (
            f"{base / med:.2f}x" if base else "-")
        print(f"{label:<14}{med:>10.1f}{1e3 / med:>10.2f}"
              f"{tokens_per_step * 1e3 / med:>12.0f}{ratio:>9}")
        print(f"  逐轮（ms/步）：{[round(v, 1) for v in stats['samples_ms']]}")

    torch_peak = (torch.cuda.max_memory_allocated() / 2**20
                  if device.startswith("cuda") and optimizer is not None else None)
    print("\n显存（两种口径，不并列比较）：")
    if optimizer is not None:
        print(f"  torch 实测峰值 max_memory_allocated："
              f"{f'{torch_peak:.0f} MiB' if torch_peak else 'CPU 不适用'}")
    if device.startswith("cuda") and trainer is not None:
        pool = cp.get_default_memory_pool()
        from aetherflow.ir.liveness import plan_memory

        fwd_peak = plan_memory(graph, release=True).intermediate_peak_bytes
        bwd_peak = plan_memory(bwd, release=True).intermediate_peak_bytes
        param_bytes = sum(a.nbytes for a in store.arrays().values())
        estimate = 4 * param_bytes + fwd_peak + bwd_peak
        print(f"  aetherflow 估算（参数 1 + 梯度 1 + Adam 2 + IR 中间值峰值）："
              f"{estimate / 2**20:.0f} MiB（中间值 {fwd_peak / 2**20:.0f} + "
              f"{bwd_peak / 2**20:.0f} MiB）")
        print(f"  aetherflow 池内当前占用（cupy used_bytes）："
              f"{pool.used_bytes() / 2**20:.0f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
