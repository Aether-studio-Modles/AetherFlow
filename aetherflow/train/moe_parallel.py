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
- 多 rank 反向只返回**本 rank 持有的专家**与 router 的梯度：训练时每个 rank
  只更新自己那段权重，专家梯度不需要跨 rank 归约；router 是每 rank 一份副本，
  多 rank 下它的梯度需要调用方自己求和（测试里对拍的就是这个和）。
- 反向的 dgate 归约靠第二趟 ``all_to_all``（每个 ``(token, choice)`` 一行标量），
  不是 all_reduce，因为归约的目标是"每个 token 的每个专家"，不是全局标量。
- 不含负载均衡损失的反向：``load_balance_aux`` 只依赖概率与分配比例，若要参与
  训练，可以在调用方按 ``aux`` 的解析式另加一项（IR 里的 aux 也已可微）。
- 只有参考后端 / 主机侧验证，未接 `Trainer`（Trainer 的图入口需要先有一个 IR 层
  的 dispatch 表达，或给 Trainer 加主机模块钩子，属于设计决策）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

import numpy as np

from .expert_parallel import (
    ExpertParallelSpec,
    _exchange_send_counts,
    _owner_for,
    _owners,
    dispatch_combine,
    route,
)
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


def _check_store(
    store: ParameterStore,
    spec: ExpertParallelSpec,
    world_size: int = 1,
    rank: int = 0,
) -> None:
    """校验参数齐全与形状。

    单 rank 要求全部专家都在；多 rank 只要求**本 rank 持有的专家**存在，
    因为训练时每个 rank 只放自己那一段权重（router 仍然每 rank 一份）。
    """
    expected = {
        "w1": (spec.d_model, spec.d_ff),
        "b1": (spec.d_ff,),
        "w2": (spec.d_ff, spec.d_model),
        "b2": (spec.d_model,),
    }
    names = set(store.names)
    if "w_router" not in names:
        raise KeyError("参数 'w_router' 缺失")
    if tuple(store["w_router"].shape) != (spec.d_model, spec.experts):
        raise ValueError(
            f"参数 w_router 的形状应为 {(spec.d_model, spec.experts)}，"
            f"收到 {tuple(store['w_router'].shape)}"
        )
    owners = _owners(spec, world_size)
    owned = [expert for expert in range(spec.experts) if rank in owners[expert]]
    for expert in owned:
        for stem in ("w1", "b1", "w2", "b2"):
            name = f"{stem}_{expert}"
            if name not in names:
                raise KeyError(
                    f"参数 {name!r} 缺失；按 placement / replicas 本 rank 应持有 {owned}"
                )
            got = tuple(store[name].shape)
            if got != expected[stem]:
                raise ValueError(
                    f"参数 {name} 的形状应为 {expected[stem]}，收到 {got}"
                )


class ParallelMoE:
    """专家并行的主机侧训练模块。

    ``store`` 里的参数名与 :meth:`MoESpec.param_shapes` 一致；``spec`` 决定
    形状与激活。``world_size > 1`` 时前向走 :func:`dispatch_combine`、反向走
    一趟"反向 dispatch"，但 ``store`` 只需（且应当只）放本 rank 的专家权重。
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
        if (
            world_size > 1
            and spec.placement is None
            and spec.replicas is None
            and spec.experts % world_size != 0
        ):
            raise ValueError(
                f"专家数 {spec.experts} 不能被 world_size={world_size} 整除；"
                "默认等分布局要求整除，或显式给出 spec.placement / spec.replicas"
            )
        _check_store(store, spec, world_size, rank)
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
            probs, ids, gates, mask, total = self._route_stats(value)
            self._cache = {
                "x": value,
                "probs": probs,
                "ids": ids,
                "gates": gates,
                "mask": mask,
                "total": total,
                "parallel": True,
            }
            return y.astype(np.float32, copy=False)

        probs, ids, gates, mask, total = self._route_stats(value)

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
            "total": total,
            "stacked": stacked,
            "hidden": hidden,
            "pre_activations": pre_activations,
            "parallel": False,
        }
        return y.astype(np.float32, copy=False)

    # -- 反向 ---------------------------------------------------------

    def backward(self, dy: Any) -> Dict[str, np.ndarray]:
        """返回与 ``store`` 同名参数的梯度字典。

        单 rank 走本地解析反向；多 rank 走一趟"反向 dispatch"（把 ``x`` 与
        ``dy`` 一起发到专家所在 rank，算完把 ``dgate`` 送回来），只返回**本
        rank 持有的专家**与 router 的梯度。
        """
        if not self._cache:
            raise RuntimeError("backward 之前必须先 forward")
        grad = np.asarray(dy)
        if grad.ndim != 2:
            raise ValueError(f"dy 必须是二维，收到形状 {grad.shape}")
        x = self._cache["x"]
        if grad.shape != x.shape:
            raise ValueError(f"dy 的形状应为 {x.shape}，收到 {grad.shape}")
        grad = grad.astype(np.float32, copy=False)
        if self._cache.get("parallel"):
            return self._backward_parallel(grad)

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

    def _route_stats(
        self, value: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """与 IR 图同一套路由：softmax → top-k → 条件概率展开成全专家门控。"""
        w_router = self.store["w_router"]
        probs = _softmax(value @ w_router)
        ids, picked = route(value, w_router, top_k=self.spec.top_k)
        gates = np.zeros_like(probs)
        np.put_along_axis(gates, ids, picked, axis=1)
        mask = np.zeros_like(probs)
        np.put_along_axis(mask, ids, 1.0, axis=1)
        total = (probs * mask).sum(axis=1, keepdims=True)
        return probs, ids, gates, mask, total

    def _backward_parallel(self, grad: np.ndarray) -> Dict[str, np.ndarray]:
        """多 rank 反向：一趟 dispatch（x + dy） + 一趟 dgate 回传。

        接收侧算本地专家的参数梯度与 ``dgate = <dy, out_e>``，源侧把 dgate
        按 ``(token, expert)`` 累加后，再走与单 rank 相同的门控 / router 反向。
        """
        x = self._cache["x"]
        probs = self._cache["probs"]
        gates = self._cache["gates"]
        mask = self._cache["mask"]
        total = self._cache["total"]
        ids = self._cache["ids"]
        world = self.world_size
        owners = _owners(self.spec, world)
        batch, width = x.shape
        cols = 2 * width + 3  # [x | dy | gate | expert | token]

        sends = np.zeros(world, dtype=np.int64)
        for token in range(batch):
            for choice in range(self.spec.top_k):
                sends[_owner_for(owners, int(ids[token, choice]), token)] += 1
        seg = int(_exchange_send_counts(self.collective, sends, world).max())

        payload = np.zeros((world * seg, cols), dtype=np.float32)
        payload[:, cols - 1] = -1.0
        counters = np.zeros(world, dtype=np.int64)
        for token in range(batch):
            for choice in range(self.spec.top_k):
                expert = int(ids[token, choice])
                target = _owner_for(owners, expert, token)
                slot = int(counters[target])
                counters[target] += 1
                row = target * seg + slot
                payload[row, :width] = x[token]
                payload[row, width : 2 * width] = grad[token]
                payload[row, 2 * width] = gates[token, expert]
                payload[row, 2 * width + 1] = expert
                payload[row, 2 * width + 2] = token

        received = np.asarray(
            self.collective.all_to_all(payload), dtype=np.float32
        )
        if received.shape != payload.shape:
            raise RuntimeError(
                f"反向 dispatch 的回包形状 {received.shape} 与发送的 "
                f"{payload.shape} 不一致"
            )

        owned = [expert for expert in range(self.spec.experts) if self.rank in owners[expert]]
        grads: Dict[str, np.ndarray] = {}
        for expert in owned:
            grads[f"w1_{expert}"] = np.zeros(
                (self.spec.d_model, self.spec.d_ff), dtype=np.float32
            )
            grads[f"b1_{expert}"] = np.zeros((self.spec.d_ff,), dtype=np.float32)
            grads[f"w2_{expert}"] = np.zeros(
                (self.spec.d_ff, self.spec.d_model), dtype=np.float32
            )
            grads[f"b2_{expert}"] = np.zeros((self.spec.d_model,), dtype=np.float32)

        back = np.zeros((world * seg, 1), dtype=np.float32)
        for row in range(received.shape[0]):
            token = int(received[row, cols - 1])
            if token < 0:
                continue
            expert = int(received[row, 2 * width + 1])
            if self.rank not in owners[expert]:
                raise RuntimeError(
                    f"rank {self.rank} 收到专家 {expert} 的反向行，"
                    f"但持有它的是 {owners[expert]}"
                )
            x_row = received[row, :width]
            dy_row = received[row, width : 2 * width]
            gate = float(received[row, 2 * width])
            w1 = self.store[f"w1_{expert}"]
            b1 = self.store[f"b1_{expert}"]
            w2 = self.store[f"w2_{expert}"]
            b2 = self.store[f"b2_{expert}"]
            z = x_row @ w1 + b1
            h = _activate(z, self.spec.activation)
            out = h @ w2 + b2
            dout = dy_row * gate
            back[row, 0] = float(np.dot(dy_row, out))
            grads[f"w2_{expert}"] += np.outer(h, dout)
            grads[f"b2_{expert}"] += dout
            dz = (dout @ w2.T) * _activation_grad(z, self.spec.activation)
            grads[f"w1_{expert}"] += np.outer(x_row, dz)
            grads[f"b1_{expert}"] += dz

        combined = np.asarray(self.collective.all_to_all(back), dtype=np.float32)
        if combined.shape != back.shape:
            raise RuntimeError(
                f"dgate 回传的形状 {combined.shape} 与发送的 {back.shape} 不一致"
            )

        dgate_full = np.zeros(
            (batch, self.spec.experts), dtype=np.float32
        )
        for target in range(world):
            for slot in range(seg):
                row = target * seg + slot
                token = int(payload[row, cols - 1])
                if token < 0:
                    continue
                expert = int(payload[row, 2 * width + 1])
                dgate_full[token, expert] += float(combined[row, 0])

        dselected = (
            dgate_full - np.sum(dgate_full * gates, axis=1, keepdims=True)
        ) / total
        dprobs = dselected * mask
        dlogits = probs * (
            dprobs - np.sum(dprobs * probs, axis=1, keepdims=True)
        )
        grads["w_router"] = (x.T @ dlogits).astype(np.float32)
        return grads

    def _local_experts(self) -> Dict[int, Tuple[np.ndarray, ...]]:
        owners = _owners(self.spec, self.world_size)
        owned = [
            expert for expert in range(self.spec.experts) if self.rank in owners[expert]
        ]
        return {
            expert: (
                self.store[f"w1_{expert}"],
                self.store[f"b1_{expert}"],
                self.store[f"w2_{expert}"],
                self.store[f"b2_{expert}"],
            )
            for expert in owned
        }
