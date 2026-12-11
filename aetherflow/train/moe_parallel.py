"""专家并行的训练闭环：主机侧前向 + 解析反向 + 优化器对接。

``models/moe.py`` 的稠密参考是一张静态图，``Trainer`` 靠 IR 自动微分训练它。
专家并行的 dispatch / combine 是**主机侧数据通路**（先换 counts、再 ``all_to_all``、
按专家算 MLP），IR 目前没有表达"跨 rank 变长打包"的节点，所以它进不了
``Trainer`` 的图。这里给出另一条闭环：

    moe = ParallelMoE(store, spec)     # store 里是 w_router / w1_e / ...
    y   = moe.forward(x)               # 单 rank：本地全专家；多 rank：dispatch_combine
    grads = moe.backward(dy)           # 解析梯度，名字与 store 参数一一对应
    opt.step(grads)                    # 复用 train.optim 的优化器

**为什么反向能手写。** 路由的离散选择（top-k 下标）在 IR 里由 ``topk_mask``
承担，它的 VJP 明确返回 ``None``——"选哪几个"是常量。于是可微路径只剩
``probs -> selected -> gates -> y`` 和专家 MLP，全部是初等函数的链式法则，
可以逐项写出来；测试拿 ``build_moe`` 的 IR 反向当判据，逐参数对拍。

**边界。**
- 反向只支持单 rank（``world_size == 1``）。多 rank 的 ``dgate`` 需要把
  ``<dy, out_e>`` 跨 rank 归约，而 ``out_e`` 只存在于持有该专家的 rank 上，
  得再设计一趟"反向 dispatch"；当前多 rank 只做前向（推理 / 对拍用）。
- 参数布局与 ``MoESpec.param_shapes`` 一致，所以可以与 IR 的 ``ParameterStore``
  共用同一份权重。
- 不含负载均衡损失的反向：``load_balance_aux`` 只依赖概率与分配比例，若要参与
  训练，可以在调用方按 ``aux`` 的解析式另加一项（IR 里的 aux 也已可微）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

import numpy as np

from .expert_parallel import ExpertParallelSpec, dispatch_combine, route
from .params import ParameterStore

__all__ = ["ParallelMoE"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _activate(value: np.ndarray, name: str) -> np.ndarray:
    if name == "relu":
        return np.maximum(value, 0.0)
    if name == "silu":
        return value / (1.0 + np.exp(-value))
    if name == "gelu":
        scale = math.sqrt(2.0 / math.pi)
        return 0.5 * value * (
            1.0 + np.tanh(scale * (value + 0.044715 * value**3))
        )
    if name == "tanh":
        return np.tanh(value)
    raise ValueError(f"未知专家激活 {name!r}")


def _activation_grad(value: np.ndarray, name: str) -> np.ndarray:
    """激活对输入的导数；与 :func:`_activate` 的公式一一对应。"""
    if name == "relu":
        return (value > 0.0).astype(value.dtype)
    if name == "silu":
        sigmoid = 1.0 / (1.0 + np.exp(-value))
        return sigmoid + value * sigmoid * (1.0 - sigmoid)
    if name == "gelu":
        scale = math.sqrt(2.0 / math.pi)
        u = scale * (value + 0.044715 * value**3)
        tanh_u = np.tanh(u)
        return 0.5 * (1.0 + tanh_u) + 0.5 * value * (
            1.0 - tanh_u * tanh_u
        ) * scale * (1.0 + 3.0 * 0.044715 * value**2)
    if name == "tanh":
        t = np.tanh(value)
        return 1.0 - t * t
    raise ValueError(f"未知专家激活 {name!r}")


def _check_store(store: ParameterStore, spec: ExpertParallelSpec) -> None:
    expected = {
        "w_router": (spec.d_model, spec.experts),
        "w1": (spec.d_model, spec.d_ff),
        "b1": (spec.d_ff,),
        "w2": (spec.d_ff, spec.d_model),
        "b2": (spec.d_model,),
    }
    names = set(store.names)
    for suffix in ("w_router",):
        if suffix not in names:
            raise KeyError(f"参数 {suffix!r} 缺失")
    for expert in range(spec.experts):
        for stem in ("w1", "b1", "w2", "b2"):
            name = f"{stem}_{expert}"
            if name not in names:
                raise KeyError(f"参数 {name!r} 缺失")
            got = tuple(store[name].shape)
            if got != expected[stem]:
                raise ValueError(
                    f"参数 {name} 的形状应为 {expected[stem]}，收到 {got}"
                )
    if tuple(store["w_router"].shape) != expected["w_router"]:
        raise ValueError(
            f"参数 w_router 的形状应为 {expected['w_router']}，"
            f"收到 {tuple(store['w_router'].shape)}"
        )


class ParallelMoE:
    """专家并行的主机侧训练模块。

    ``store`` 里的参数名与 :meth:`MoESpec.param_shapes` 一致；``spec`` 决定
    形状与激活。``world_size > 1`` 时 ``forward`` 走 :func:`dispatch_combine`
    做真正的跨 rank 前向，但 ``backward`` 会显式拒绝——见模块文档的边界。
    """

    def __init__(
        self,
        store: ParameterStore,
        spec: ExpertParallelSpec,
        *,
        world_size: int = 1,
        rank: int = 0,
        collective: Any = None,
    ) -> None:
        if not isinstance(store, ParameterStore):
            raise TypeError(f"store 必须是 ParameterStore，得到 {type(store).__name__}")
        if not isinstance(spec, ExpertParallelSpec):
            raise TypeError(
                f"spec 必须是 ExpertParallelSpec，得到 {type(spec).__name__}"
            )
        _check_store(store, spec)
        if isinstance(world_size, bool) or not isinstance(world_size, int):
            raise TypeError(f"world_size 必须是 int，收到 {world_size!r}")
        if world_size < 1:
            raise ValueError(f"world_size 必须为正，得到 {world_size}")
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError(f"rank 必须是 int，收到 {rank!r}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank={rank} 越界：world_size={world_size}")
        if world_size > 1 and collective is None:
            raise ValueError("world_size > 1 时必须提供 collective（all_to_all）")
        self.store = store
        self.spec = spec
        self.world_size = world_size
        self.rank = rank
        self.collective = collective
        self._cache: Dict[str, Any] = {}

    # -- 访问 ---------------------------------------------------------

    def parameters(self) -> Mapping[str, np.ndarray]:
        return self.store.arrays()

    # -- 前向 ---------------------------------------------------------

    def forward(self, tokens: Any) -> np.ndarray:
        """返回 ``(batch, d_model)`` 的专家输出。"""
        value = np.asarray(tokens)
        if value.ndim != 2:
            raise ValueError(f"tokens 必须是二维，收到形状 {value.shape}")
        if value.shape[1] != self.spec.d_model:
            raise ValueError(
                f"tokens 的宽度是 {value.shape[1]}，"
                f"与 d_model={self.spec.d_model} 不一致"
            )
        if not np.issubdtype(value.dtype, np.floating):
            raise TypeError(f"tokens 必须是浮点数组，收到 {value.dtype}")
        value = value.astype(np.float32, copy=False)

        if self.world_size > 1:
            local = self._local_experts()
            y = dispatch_combine(
                value,
                self.store["w_router"],
                local,
                self.spec,
                world_size=self.world_size,
                rank=self.rank,
                collective=self.collective,
            )
            self._cache = {"x": value, "parallel": True}
            return y.astype(np.float32, copy=False)

        w_router = self.store["w_router"]
        probs = _softmax(value @ w_router)
        ids, picked = route(value, w_router, top_k=self.spec.top_k)
        # route 返回的是 top-k 的条件概率；展开成全专家向量（未选中为 0），
        # 与 IR 图里 gates = selected / sum(selected) 的形状一致。
        gates = np.zeros_like(probs)
        np.put_along_axis(gates, ids, picked, axis=1)
        mask = np.zeros_like(probs)
        np.put_along_axis(mask, ids, 1.0, axis=1)
        selected = probs * mask
        total = selected.sum(axis=1, keepdims=True)

        outputs = []
        hidden = []
        pre_activations = []
        for expert in range(self.spec.experts):
            z = value @ self.store[f"w1_{expert}"] + self.store[f"b1_{expert}"]
            h = _activate(z, self.spec.activation)
            out = h @ self.store[f"w2_{expert}"] + self.store[f"b2_{expert}"]
            pre_activations.append(z)
            hidden.append(h)
            outputs.append(out)

        stacked = np.stack(outputs, axis=1)  # (B, E, D)
        y = np.sum(stacked * gates[:, :, None], axis=1)
        self._cache = {
            "x": value,
            "probs": probs,
            "ids": ids,
            "gates": gates,
            "mask": mask,
            "selected": selected,
            "total": total,
            "stacked": stacked,
            "hidden": hidden,
            "pre_activations": pre_activations,
            "parallel": False,
        }
        return y.astype(np.float32, copy=False)

    # -- 反向 ---------------------------------------------------------

    def backward(self, dy: Any) -> Dict[str, np.ndarray]:
        """返回与 ``store`` 同名参数的梯度字典。"""
        if not self._cache:
            raise RuntimeError("backward 之前必须先 forward")
        if self._cache.get("parallel"):
            raise NotImplementedError(
                "多 rank 反向需要把 <dy, out_e> 再加一趟 dispatch 归约；"
                "当前只支持 world_size=1 的解析反向"
            )
        grad = np.asarray(dy)
        if grad.ndim != 2:
            raise ValueError(f"dy 必须是二维，收到形状 {grad.shape}")
        x = self._cache["x"]
        if grad.shape != x.shape:
            raise ValueError(f"dy 的形状应为 {x.shape}，收到 {grad.shape}")
        grad = grad.astype(np.float32, copy=False)

        probs = self._cache["probs"]
        gates = self._cache["gates"]
        mask = self._cache["mask"]
        total = self._cache["total"]
        stacked = self._cache["stacked"]
        hidden = self._cache["hidden"]
        pre_activations = self._cache["pre_activations"]

        # 门控路径：dgate_e = <dy, out_e>，再经 gates = selected / sum(selected)
        # 回传到 selected，再乘 mask 回传到 probs，最后过 softmax。
        dgate = np.sum(grad[:, None, :] * stacked, axis=2)  # (B, E)
        dselected = (dgate - np.sum(dgate * gates, axis=1, keepdims=True)) / total
        dprobs = dselected * mask
        dlogits = probs * (
            dprobs - np.sum(dprobs * probs, axis=1, keepdims=True)
        )
        grads: Dict[str, np.ndarray] = {
            "w_router": (x.T @ dlogits).astype(np.float32)
        }

        # 专家路径：dout_e = dy * gate_e；其余是两层 MLP 的标准反向。
        for expert in range(self.spec.experts):
            gate = gates[:, expert : expert + 1]
            dout = grad * gate  # (B, D)
            grads[f"w2_{expert}"] = (
                hidden[expert].T @ dout
            ).astype(np.float32)
            grads[f"b2_{expert}"] = dout.sum(axis=0).astype(np.float32)
            dhidden = dout @ self.store[f"w2_{expert}"].T
            dz = dhidden * _activation_grad(
                pre_activations[expert], self.spec.activation
            )
            grads[f"w1_{expert}"] = (x.T @ dz).astype(np.float32)
            grads[f"b1_{expert}"] = dz.sum(axis=0).astype(np.float32)
        return grads

    # -- 内部 ---------------------------------------------------------

    def _local_experts(self) -> Dict[int, Tuple[np.ndarray, ...]]:
        per_rank = self.spec.experts // self.world_size
        low, high = self.rank * per_rank, (self.rank + 1) * per_rank
        return {
            expert: (
                self.store[f"w1_{expert}"],
                self.store[f"b1_{expert}"],
                self.store[f"w2_{expert}"],
                self.store[f"b2_{expert}"],
            )
            for expert in range(low, high)
        }
