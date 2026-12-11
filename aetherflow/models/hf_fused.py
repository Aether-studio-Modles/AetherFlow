"""HF 融合张量 → 标准 Llama 命名（``qkv_proj`` / ``gate_up_proj`` 拆分）。

``load_llama_weights`` 负责"HF 名字 + 转置 + tied"这一套；但有些权重文件把
q/k/v 拼成一张 ``qkv_proj``、把 gate/up 拼成一张 ``gate_up_proj``。这里只做
一件事：按 ``spec.head_dim`` / ``spec.kv_dim`` / ``spec.d_ff`` 推出的偏移把它们
拆成标准命名，**保持 HF 的 ``(out, in)`` 布局不变**，拆完直接交给
``load_llama_weights``——转置与校验仍走那一条路，不在这里重写一遍。

    from aetherflow.models import expand_llama_fused, load_llama_weights
    tensors = load_safetensors(path)
    load_llama_weights(spec, store, expand_llama_fused(tensors, spec))

**边界。**
- 只认 ``.qkv_proj.`` 与 ``.gate_up_proj.`` 两种融合名；``fused`` 可以关掉
  其中一种，遇到不在允许集里的融合名直接报错，而不是原样带进 store。
- 拆分点由形状与 spec 推出（q = ``num_heads * head_dim``，k/v = ``kv_dim``），
  与 ``llama_param_shapes`` 用的是同一组字段；qkv 的 ``bias`` 也按同样的偏移拆。
- 未融合的张量原样返回（可能是输入数组的引用，调用方只读）。
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Tuple

import numpy as np

from .llama import LlamaSpec

__all__ = ["expand_llama_fused"]

_QKV_MARK = ".qkv_proj."
_GATE_UP_MARK = ".gate_up_proj."


def _split_qkv(
    value: np.ndarray, spec: LlamaSpec
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_dim = spec.num_heads * spec.head_dim
    kv_dim = spec.kv_dim
    expected = q_dim + 2 * kv_dim
    if value.shape[0] != expected:
        raise ValueError(
            f"融合 qkv 的第 0 维应为 {expected}（q={q_dim} + 2*kv={kv_dim}），"
            f"收到 {value.shape}；检查 spec 与权重是否属于同一个模型"
        )
    return value[:q_dim], value[q_dim : q_dim + kv_dim], value[q_dim + kv_dim :]


def _split_gate_up(
    value: np.ndarray, spec: LlamaSpec
) -> Tuple[np.ndarray, np.ndarray]:
    if value.shape[0] != 2 * spec.d_ff:
        raise ValueError(
            f"融合 gate_up 的第 0 维应为 {2 * spec.d_ff}，收到 {value.shape}"
        )
    return value[: spec.d_ff], value[spec.d_ff :]


def expand_llama_fused(
    tensors: Mapping[str, np.ndarray],
    spec: LlamaSpec,
    *,
    fused: Iterable[str] = ("qkv", "gate_up"),
) -> Dict[str, np.ndarray]:
    """把融合的 qkv / gate_up 拆成 ``q/k/v`` 与 ``gate/up`` 四组标准键。"""
    if not isinstance(spec, LlamaSpec):
        raise TypeError(f"spec 必须是 LlamaSpec，得到 {type(spec).__name__}")
    allowed = set(fused)
    unknown = allowed - {"qkv", "gate_up"}
    if unknown:
        raise ValueError(f"未知的融合形态 {sorted(unknown)}；只支持 'qkv' 与 'gate_up'")

    out: Dict[str, np.ndarray] = {}
    for name, array in tensors.items():
        key = str(name)
        value = np.asarray(array)
        if _QKV_MARK in key:
            if "qkv" not in allowed:
                raise KeyError(f"遇到融合 qkv 但 fused 未包含 'qkv'：{key}")
            prefix, rest = key.split(_QKV_MARK, 1)
            q, k, v = _split_qkv(value, spec)
            out[f"{prefix}.q_proj.{rest}"] = q
            out[f"{prefix}.k_proj.{rest}"] = k
            out[f"{prefix}.v_proj.{rest}"] = v
            continue
        if _GATE_UP_MARK in key:
            if "gate_up" not in allowed:
                raise KeyError(f"遇到融合 gate_up 但 fused 未包含 'gate_up'：{key}")
            prefix, rest = key.split(_GATE_UP_MARK, 1)
            gate, up = _split_gate_up(value, spec)
            out[f"{prefix}.gate_proj.{rest}"] = gate
            out[f"{prefix}.up_proj.{rest}"] = up
            continue
        out[key] = value
    return out
