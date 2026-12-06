"""把训练出来的参数导出成 HuggingFace ``save_pretrained`` 能直接加载的目录。

**这是"训完的模型能被生态用起来"的最后一块拼图**。入口（``load_llama_weights``）
只解决"把别人的权重搬进来"，这里解决反方向：一批 IR 布局的参数 → 一份
``config.json`` + ``model.safetensors``（+ 可选的 tokenizer 文件），
``AutoModelForCausalLM.from_pretrained(out_dir)`` 直接可读。

三处必须逐项对齐，错一处都是"能加载、但语义变了"的静默错误：

1. **布局**。IR 的 ``matmul`` 是 ``x @ W``（``(in, out)``），HF 的
   ``nn.Linear.weight`` 是 ``(out, in)``。导出按
   :func:`~aetherflow.models.llama.llama_param_transposes` 转回去——与加载侧
   同一张表，读进来再写出去必须逐位还原。
2. **tied 权重**。Qwen2.5-0.5B 的 ``lm_head`` 与 ``embed_tokens`` 共享。HF 的
   safetensors 里只存一份（缺 ``lm_head.weight``）；导出时必须把该键去掉，
   否则 ``from_pretrained`` 会报 unexpected key，而不报说明它把两份独立加载了
   ——训练时绑在一起的两份张量被解开，是不知不觉的行为改变。
3. **``config.json`` 的语义字段**。``attention_bias`` 决定 HF 会不会读 q/k/v
   的偏置，写错时加载侧不会报"少读了 bias"，只会因为 shape 对不上而报
   unexpected key；``model_type`` / ``architectures`` 决定外面用的是哪个
   模型类。所以这几项不由调用方手填时，一律从 ``LlamaSpec`` 与**实际写出的
   张量**反推。

LoRA 的合并是"在导出的副本上做"，不改 ``ParameterStore``；需要把 adapter
并入基座存档时用 :func:`merge_lora_inplace`，它原地改并清零 ``lora_b``，
重复调用幂等。
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..weights import save_safetensors
from .llama import (
    LlamaSpec,
    LoraSpec,
    llama_param_shapes,
    llama_param_transposes,
    lora_param_shapes,
)

__all__ = [
    "hf_config",
    "llama_hf_tensors",
    "merge_lora_inplace",
    "save_pretrained",
]

#: ``model_type`` → 默认 ``architectures``。两者是 HF config 里成对出现的字段：
#: 前者决定加载器用哪套 config 类，后者决定模型类。
_ARCHITECTURES: Dict[str, Tuple[str, ...]] = {
    "qwen2": ("Qwen2ForCausalLM",),
    "llama": ("LlamaForCausalLM",),
}

#: 导出时顺带复制的 tokenizer 文件（白名单，缺哪个跳过哪个）。
#:
#: 不按 ``*.json`` 全拷：``config.json`` / ``model.safetensors.index.json``
#: 也在那个目录里，拷过来会覆盖刚写好的文件或让加载器去找不存在的分片。
_TOKENIZER_FILES: Tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
)


def _check_complete(
    spec: LlamaSpec,
    store,
    lora: Optional[LoraSpec],
) -> Dict[str, Tuple[int, ...]]:
    """校验基座参数都在、形状都对；返回基座形状表。"""
    base = llama_param_shapes(spec, tie_weights="lm_head.weight" not in store)
    problems = []
    for name, want in base.items():
        if name not in store:
            problems.append(f"缺少参数 {name!r}")
        elif tuple(store[name].shape) != want:
            problems.append(
                f"参数 {name!r} 的形状是 {tuple(store[name].shape)}，期望 {want}"
            )
    if lora is not None:
        for name, want in lora_param_shapes(spec, lora).items():
            if name not in store:
                problems.append(f"缺少 LoRA 参数 {name!r}")
            elif tuple(store[name].shape) != want:
                problems.append(
                    f"LoRA 参数 {name!r} 的形状是 {tuple(store[name].shape)}，期望 {want}"
                )
    if problems:
        raise ValueError("导出前参数与 spec 不一致：\n  " + "\n  ".join(problems))
    return base


def _lora_stems(spec: LlamaSpec, lora: LoraSpec) -> Tuple[str, ...]:
    """被 LoRA 适配的参数前缀（``model.layers.0.self_attn.q_proj``）。

    ``lora_param_shapes`` 每个目标给两个键（``.lora_a`` / ``.lora_b``），
    这里按插入顺序去重——重复的 stem 会让 :func:`merge_lora_inplace` 对同一个
    基座参数合并两次（第二次恰好是 0，但这是巧合，不该依赖）。
    """
    suffixes = (".lora_a", ".lora_b")
    stems = []
    for name in lora_param_shapes(spec, lora):
        for suffix in suffixes:
            if name.endswith(suffix):
                stems.append(name[: -len(suffix)])
                break
    return tuple(dict.fromkeys(stems))


def _merge(w: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    """``w + a @ b * scale``，不修改 ``w``；缩放用 ``w`` 的 dtype 算。

    不用 Python float 直接乘：numpy 会把它当弱类型，混合 dtype 的规则随版本
    变过；显式取 ``w.dtype`` 之后结果 dtype 与 ``w`` 一致，写回 store 时不会
    再有一次隐式转换。
    """
    delta = np.matmul(a, b) * np.array(scale, dtype=w.dtype)
    return w + delta


def _is_tied(store) -> bool:
    """按**数值**判断 ``lm_head`` 是否就是 ``embed_tokens`` 的转置。

    不读 config 里的 ``tie_word_embeddings``：那个字段可能与实际权重不一致
    （改过一个、忘了另一个），而"两份张量逐位相同"是不会骗人的依据。
    """
    if "lm_head.weight" not in store:
        # tied 图训练出来的 store 本来就没有这份参数，缺键本身就是最强证据。
        return True
    embed = store["model.embed_tokens.weight"]
    head = store["lm_head.weight"]
    if head.shape != (embed.shape[1], embed.shape[0]):
        return False
    return bool(np.array_equal(head, embed.T))


def llama_hf_tensors(
    spec: LlamaSpec,
    store,
    *,
    lora: Optional[LoraSpec] = None,
    tie_word_embeddings: Optional[bool] = None,
) -> Dict[str, np.ndarray]:
    """把 ``ParameterStore`` 转成 HF ``state_dict`` 形态的字典。

    - 名字不变（``llama_param_shapes`` 用的就是 HF 的名字）；
    - 2D 投影权重按 :func:`llama_param_transposes` 转回 ``(out, in)``；
    - ``lora`` 给出时，目标投影在**返回值里**合并增量，``store`` 不动；
    - ``tie_word_embeddings=None`` 时按数值判断，``True`` 时去掉
      ``lm_head.weight``。

    返回值里未转置的张量可能是 ``store`` 内部数组的引用（0.5B 全量转置一次的
    拷贝已经是 2 GB 级别，再整份复制没有意义）。调用方只读即可；要改先
    ``np.array(..., copy=True)``。
    """
    base = _check_complete(spec, store, lora)
    merged_stems = _lora_stems(spec, lora) if lora is not None else ()
    transposed = llama_param_transposes(spec)

    out: Dict[str, np.ndarray] = {}
    for name in base:
        arr = store[name]
        stem = name[: -len(".weight")] if name.endswith(".weight") else None
        if lora is not None and stem in merged_stems:
            arr = _merge(
                arr,
                store[f"{stem}.lora_a"],
                store[f"{stem}.lora_b"],
                lora.scale,
            )
        if name in transposed:
            # 转置必然是视图，连续化之后是一份独立副本，正好不会连着 store。
            arr = np.ascontiguousarray(arr.T)
        out[name] = arr

    tied = _is_tied(store) if tie_word_embeddings is None else bool(tie_word_embeddings)
    if tied:
        out.pop("lm_head.weight", None)
    return out


def merge_lora_inplace(spec: LlamaSpec, store, lora: LoraSpec) -> Tuple[str, ...]:
    """把 LoRA 增量原地并入基座权重，返回被合并的基座参数名。

    ``lora_b`` 在合并后**清零**：不这样做，一次"合并→再合并"会把增量加两次，
    而两次调用之间没有任何可观测的差别。清零之后这份 store 的语义恰好是
    "adapter 已并入基座"，重复调用是幂等的。

    原地写是为了让优化器状态（它持有同一批数组对象）继续有效；需要保留
    adapter 或基座原值时，用 :func:`llama_hf_tensors` 的 ``lora`` 参数。
    """
    shapes = lora_param_shapes(spec, lora)
    missing = [name for name in shapes if name not in store]
    if missing:
        raise ValueError(f"缺少 LoRA 参数: {missing}")

    arrays = store.arrays()
    merged = []
    for stem in _lora_stems(spec, lora):
        w_name = f"{stem}.weight"
        if w_name not in arrays:
            raise ValueError(f"LoRA 目标 {stem!r} 没有对应的基座参数 {w_name!r}")
        w = arrays[w_name]
        a = arrays[f"{stem}.lora_a"]
        b = arrays[f"{stem}.lora_b"]
        if a.shape[0] != w.shape[0] or b.shape[1] != w.shape[1] or a.shape[1] != b.shape[0]:
            raise ValueError(
                f"{stem} 的 LoRA 增量形状不匹配：A {a.shape} @ B {b.shape} 无法加到 "
                f"W {w.shape} 上"
            )
        w[...] = _merge(w, a, b, lora.scale)
        b[...] = 0.0
        merged.append(w_name)
    return tuple(merged)


def hf_config(
    spec: LlamaSpec,
    *,
    model_type: str = "qwen2",
    architectures: Optional[Sequence[str]] = None,
    max_position_embeddings: Optional[int] = None,
    tie_word_embeddings: bool = False,
) -> Dict[str, object]:
    """从 ``LlamaSpec`` 生成 ``config.json`` 的内容。

    ``max_position_embeddings`` 默认取 ``spec.max_position_embeddings``，两者都
    没给时用 32768（Qwen2.5 的官方值），**不取** ``spec.seq``：``seq`` 是本仓库
    建图时的静态长度，与模型能接受的最大位置无关；写成 ``seq`` 会让导出的模型
    在外部只能生成 128 个 token。

    ``rope_scaling`` 由 ``spec.rope_scaling`` 生成（``None`` 时照 HF 写 null）：
    缩放只改频率表，但**必须写进 config**，否则加载侧按原始窗口建表，导出的
    权重在长上下文上立刻失效。

    ``attention_bias`` 直接取 ``spec.qkv_bias``。Qwen2 的注意力层是否带 bias
    由这个字段决定（不是按 ``model_type`` 硬编码），写错时 HF 会按"没有 bias"
    去加载，而文件里多了三组偏置张量——报错是 unexpected key，很容易被当成
    "导出多写了东西"而不是"config 写错了"。
    """
    if architectures is None:
        if model_type not in _ARCHITECTURES:
            raise ValueError(
                f"未知的 model_type {model_type!r}（已知 {sorted(_ARCHITECTURES)}）；"
                "要么改用已知类型，要么显式给 architectures"
            )
        architectures = _ARCHITECTURES[model_type]
    if max_position_embeddings is None:
        max_position_embeddings = spec.max_position_embeddings or 32768
    return {
        "architectures": list(architectures),
        "model_type": model_type,
        "vocab_size": spec.vocab_size,
        "hidden_size": spec.d_model,
        "num_hidden_layers": spec.num_layers,
        "num_attention_heads": spec.num_heads,
        "num_key_value_heads": spec.num_kv_heads,
        "intermediate_size": spec.d_ff,
        "hidden_act": "silu",
        "max_position_embeddings": int(max_position_embeddings),
        "rms_norm_eps": spec.norm_eps,
        "rope_theta": spec.rope_theta,
        "rope_scaling": (
            spec.rope_scaling.to_hf() if spec.rope_scaling is not None else None
        ),
        "attention_bias": spec.qkv_bias,
        "attention_dropout": 0.0,
        "tie_word_embeddings": bool(tie_word_embeddings),
        "torch_dtype": "float32",
        "initializer_range": 0.02,
        "use_cache": True,
    }


def _check_config(config: Mapping[str, object], spec: LlamaSpec, tied: bool) -> None:
    """自定义 config 与"实际写出的张量"不能互相矛盾。"""
    if "tie_word_embeddings" in config and bool(config["tie_word_embeddings"]) != tied:
        raise ValueError(
            f"config 的 tie_word_embeddings={config['tie_word_embeddings']!r} 与导出的"
            f"张量不一致（{'缺' if tied else '有'} lm_head.weight）："
            "HF 会按 config 去加载，结果是缺键或重复加载两份独立的词表"
        )
    if "attention_bias" in config and bool(config["attention_bias"]) != spec.qkv_bias:
        raise ValueError(
            f"config 的 attention_bias={config['attention_bias']!r} 与 spec.qkv_bias="
            f"{spec.qkv_bias} 不一致：q/k/v bias 的张量是否写出由 spec 决定"
        )


def _copy_tokenizer(tokenizer_dir, out_dir: str) -> int:
    """复制白名单里的 tokenizer 文件，返回复制了几个。"""
    root = os.fspath(tokenizer_dir)
    if not os.path.isdir(root):
        raise ValueError(f"tokenizer_dir {root!r} 不是目录")
    copied = 0
    for name in _TOKENIZER_FILES:
        src = os.path.join(root, name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(out_dir, name))
            copied += 1
    if not copied:
        raise ValueError(
            f"{root} 里没有可复制的 tokenizer 文件（找过 {list(_TOKENIZER_FILES)}）"
        )
    return copied


def save_pretrained(
    spec: LlamaSpec,
    store,
    out_dir,
    *,
    lora: Optional[LoraSpec] = None,
    config: Optional[Mapping[str, object]] = None,
    model_type: str = "qwen2",
    architectures: Optional[Sequence[str]] = None,
    max_position_embeddings: Optional[int] = None,
    tie_word_embeddings: Optional[bool] = None,
    tokenizer_dir=None,
    filename: str = "model.safetensors",
) -> str:
    """导出成 ``from_pretrained`` 可直接加载的目录，返回权重文件路径。

    - ``lora`` 给出时在导出的副本上合并，``store`` 与 adapter 都保持原样；
    - ``config`` 给出时**整体替换**自动生成的 config（仍校验 tied 与
      ``attention_bias`` 两项与张量一致）；
    - ``tokenizer_dir`` 给出时把白名单里的 tokenizer 文件复制过来，让目录
      自成一份可加载的模型。
    """
    target_dir = os.fspath(out_dir)
    os.makedirs(target_dir, exist_ok=True)

    tied = _is_tied(store) if tie_word_embeddings is None else bool(tie_word_embeddings)
    tensors = llama_hf_tensors(spec, store, lora=lora, tie_word_embeddings=tied)
    weights_path = save_safetensors(
        os.path.join(target_dir, filename), tensors, metadata={"format": "pt"}
    )

    if config is None:
        payload = hf_config(
            spec,
            model_type=model_type,
            architectures=architectures,
            max_position_embeddings=max_position_embeddings,
            tie_word_embeddings=tied,
        )
    else:
        _check_config(config, spec, tied)
        payload = dict(config)
    with open(os.path.join(target_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    if tokenizer_dir is not None:
        _copy_tokenizer(tokenizer_dir, target_dir)
    return weights_path
