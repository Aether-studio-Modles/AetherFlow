"""Llama / Qwen2 系 decoder-only 语言模型的 IR 构建器。

这是"框架能不能真的训一个开源 LLM"的第一块拼图：把一个真实架构完整地表达成
IR 图，而不是靠新增算子。当前覆盖的结构（Qwen2.5-0.5B 与 Llama 同构）：

    embedding → [ rmsnorm → qkv → RoPE → attention(GQA) → o_proj → 残差
                  → rmsnorm → gate / up → silu(gate) * up → down → 残差 ] × L
              → final rmsnorm → lm_head

**只依赖已有算子**：``embedding`` / ``rmsnorm`` / ``matmul`` / ``add`` / ``mul`` /
``silu`` / ``attention`` / ``reshape`` / ``transpose`` / ``slice`` / ``concat`` /
``broadcast_to`` / ``sin`` / ``cos``。没有为某个架构开后门，也没有把"这几层拼
起来"写成新的融合算子——融合是后端的事，IR 只负责语义。

### 与 HuggingFace 的口径对齐（对拍时逐项可查）

- RMSNorm：``x / sqrt(mean(x^2) + eps) * w``，``eps`` 默认 1e-6，归一化最后一维。
- RoPE：与 HF 的 ``rotate_half`` 完全一致——把 head_dim 的**前后两半**配对
  （不是相邻两维配对）：``rot = cat(-x2, x1)``，``out = x * cos + rot * sin``；
  频率表 ``freqs = outer(position, inv_freq)``，``inv_freq = theta^(-2i/d)``，
  ``emb = cat(freqs, freqs)``。配 ``rope_scaling`` 时只换 ``inv_freq`` 这张表
  （``linear`` / ``dynamic`` / ``yarn`` / ``llama3``），图结构与后端不变；
  ``longrope`` 需要逐维的短/长因子表，显式拒绝。
- attention：``softmax(q·k^T * scale) · v``，``scale`` 默认 ``head_dim**-0.5``；
  因果由算子属性 ``causal=True`` 承担（右下对齐），不再物化 ``(S, S)`` 的加性
  mask；GQA 也由算子原生支持，``k``/``v`` 只保留 ``num_kv_heads``。
- SwiGLU：``down(silu(gate(x)) * up(x))``。
- Qwen2 的 q/k/v 投影带 bias，Llama 不带 → ``qkv_bias``。

### 两个刻意的取舍

1. **``seq`` 必须静态**。RoPE 的频率表随序列长度变化，IR 里没有 ``arange``
   这类"按长度生成"的算子（前端会把 ``arange`` 折成常量），符号化的 ``seq``
   无法表达这张表。代价是每换一个长度要重建图；收益是 decode 之外的全部
   训练/预填场景都能一张图跑完。
2. **GQA 交给 attention 原生完成**，不物化 ``(B, H, S, D)`` 的 kv 副本。
   语义上等价于 HF 的 ``repeat_kv``，但"复制"由后端决定：内核按
   ``kvh = bh / group`` 直接寻址，重复的头共享同一份内存。

### 参数布局

参数名与 HuggingFace 的 ``state_dict`` **同名**，但形状是 IR 的约定：
``matmul`` 的权重是 ``(in, out)``，而 ``torch.nn.Linear.weight`` 是 ``(out, in)``。
所以所有 2D 投影权重在 IR 里都是转置后的形状，加载时用
``load_into_store(..., transpose=llama_param_transposes(spec))`` 一次性转好，
**图里不做转置**——``lm_head`` 是 ``(d, vocab)``，每步搬一次 136M 元素的转置
会把训练拖成内存瓶颈。

``tie_weights``（Qwen2.5-0.5B 为 True）在这里表达为"``lm_head.weight`` 独立声明"：
图需要的是一个 ``(d, vocab)`` 的边，而 ``embed_tokens`` 是 ``(vocab, d)``，
图内转置太贵。加载时把 ``embed_tokens.weight`` 转置后同时填给两者即可；训练期
是否合并两份梯度是训练器的事，不属于构建器。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, FrozenSet, Iterable, Mapping, Optional, Tuple

import numpy as np

from ..ir.graph import Graph, Value
from ..ir.types import Dim, f32, i32

if TYPE_CHECKING:  # 只为类型注解：weights 会反过来导入本包的运行期模块
    from ..train.params import ParameterStore

__all__ = [
    "LlamaSpec",
    "LoraSpec",
    "RopeScaling",
    "build_llama",
    "load_llama_weights",
    "llama_inv_freq",
    "llama_param_shapes",
    "llama_param_transposes",
    "lora_param_shapes",
]


_ROPE_SCALINGS: FrozenSet[str] = frozenset({"linear", "dynamic", "yarn", "llama3"})


@dataclass(frozen=True)
class RopeScaling:
    """RoPE 的上下文扩展配置，对应 HF ``config.rope_scaling``。

    四种类型都只改**频率表**（外加 yarn 的注意力缩放），不改图结构：表本来就是
    主机侧算好的常量，所以它们在任意后端上都能生效，不需要新增算子。

    - ``linear``：``inv_freq / factor``，等价于把位置整体压缩；
    - ``dynamic``：长度超过原始窗口时按比例放大 base，窗口内与原表逐位相同；
    - ``yarn``：按"每转多少圈"把维度分成外推段与插值段，在中间做线性过渡；
    - ``llama3``：按波长把维度分成低频（除以 factor）、中频（平滑过渡）与高频
      （不动）三段。

        ``longrope`` **不做**：它给每个维度维护"短上下文 / 长上下文"两张独立因子表，
    再按当前长度在两者之间切换——语义上已经不是一条 ``inv_freq`` 曲线。没有真实
    权重可对拍之前不实现，比"看起来能跑"更诚实。

    只保留 HF 4.46 ``modeling_rope_utils`` 真正参与计算的键。社区配置里的
    ``truncate`` / ``mscale`` / ``mscale_all_dim`` 在该版本里不被读取，这里也不读：
    猜一套"看起来更完整"的口径，只会让数值与 transformers 对不上。
    """

    kind: str
    factor: float = 1.0
    original_max_position_embeddings: Optional[int] = None
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    low_freq_factor: float = 1.0
    high_freq_factor: float = 4.0
    attention_factor: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kind not in _ROPE_SCALINGS:
            raise ValueError(
                f"未知的 RoPE 缩放 {self.kind!r}；支持 {sorted(_ROPE_SCALINGS)}。"
                "longrope 需要逐维的短/长因子表，尚未实现"
            )
        if isinstance(self.factor, bool) or not isinstance(self.factor, (int, float)):
            raise TypeError(f"factor 必须是数值，得到 {self.factor!r}")
        if self.factor <= 0:
            raise ValueError(f"factor 必须为正，得到 {self.factor}")
        window = self.original_max_position_embeddings
        if window is not None and (isinstance(window, bool) or not isinstance(window, int)):
            raise TypeError(f"original_max_position_embeddings 必须是整数，得到 {window!r}")
        if window is not None and window <= 0:
            raise ValueError(f"original_max_position_embeddings 必须为正，得到 {window}")
        if self.kind == "yarn":
            if not 0 < self.beta_slow < self.beta_fast:
                raise ValueError(
                    f"yarn 要求 0 < beta_slow < beta_fast，得到 "
                    f"beta_slow={self.beta_slow} / beta_fast={self.beta_fast}"
                )
            if self.attention_factor is not None and self.attention_factor <= 0:
                raise ValueError(f"attention_factor 必须为正，得到 {self.attention_factor}")
        if self.kind == "llama3":
            if not 0 < self.low_freq_factor < self.high_freq_factor:
                raise ValueError(
                    f"llama3 要求 0 < low_freq_factor < high_freq_factor，得到 "
                    f"{self.low_freq_factor} / {self.high_freq_factor}"
                )

    @property
    def attention_scale(self) -> float:
        """乘到 ``cos`` / ``sin`` 上的系数，与 HF ``_compute_yarn_parameters`` 一致。

        只有 yarn 不是 1：未显式给 ``attention_factor`` 时取 ``0.1 * log(factor) + 1``。
        注意 HF 4.46 的 yarn **不读** ``mscale`` / ``mscale_all_dim``（那是社区实现与
        更早版本的写法），所以这里也不读——两套口径同时存在时，对齐正在用的那一套。
        """
        if self.kind != "yarn":
            return 1.0
        if self.attention_factor is not None:
            return float(self.attention_factor)
        return float(0.1 * np.log(self.factor) + 1.0)

    @classmethod
    def from_hf(cls, config: Mapping) -> "RopeScaling":
        """HF ``config.rope_scaling`` dict → :class:`RopeScaling`。

        新版 transformers 把 ``type`` 改名成 ``rope_type``，两者都读。这里**不**
        校验多余键：HF 的配置里会同时留着两套键，逐键白名单只会制造无意义的失败。
        """
        if not isinstance(config, Mapping):
            raise TypeError(
                f"rope_scaling 必须是 dict，得到 {type(config).__name__}；"
                "from_hf_config 会替你把字典转成 RopeScaling"
            )
        kind = config.get("rope_type", config.get("type"))
        if kind is None:
            raise ValueError(
                f"rope_scaling 缺少 type / rope_type：{dict(config)!r}"
            )
        kind = str(kind)
        if kind == "longrope":
            raise ValueError(
                "longrope 需要逐维的短/长因子表，当前不支持；"
                "改用 yarn 或 linear，或自己把配置改成这两种之一"
            )
        window = config.get("original_max_position_embeddings")
        attention = config.get("attention_factor")
        return cls(
            kind=kind,
            factor=float(config.get("factor", 1.0)),
            original_max_position_embeddings=int(window) if window is not None else None,
            beta_fast=float(config.get("beta_fast", 32.0)),
            beta_slow=float(config.get("beta_slow", 1.0)),
            low_freq_factor=float(config.get("low_freq_factor", 1.0)),
            high_freq_factor=float(config.get("high_freq_factor", 4.0)),
            attention_factor=float(attention) if attention is not None else None,
        )

    def to_hf(self) -> Dict[str, object]:
        """写回 HF 的 ``config.rope_scaling``（:meth:`from_hf` 的逆向）。

        只写该类型真正会用到的键：把 ``llama3`` 用不到的 ``beta_fast`` 也写进
        去，会让导出的 config 看起来"支持一切"，而实际取值由另一个类型决定。
        """
        config: Dict[str, object] = {
            "rope_type": self.kind,
            "factor": float(self.factor),
        }
        if self.original_max_position_embeddings is not None:
            config["original_max_position_embeddings"] = int(
                self.original_max_position_embeddings
            )
        if self.kind == "yarn":
            config["beta_fast"] = float(self.beta_fast)
            config["beta_slow"] = float(self.beta_slow)
            if self.attention_factor is not None:
                config["attention_factor"] = float(self.attention_factor)
        elif self.kind == "llama3":
            config["low_freq_factor"] = float(self.low_freq_factor)
            config["high_freq_factor"] = float(self.high_freq_factor)
        return config


@dataclass(frozen=True)
class LlamaSpec:
    """Llama / Qwen2 的形状与超参。

    默认值是一组"能在一张卡上跑通闭环"的小配置，真实模型用
    :meth:`qwen2_5_0_5b` 或直接填字段。
    """

    vocab_size: int = 1024
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    d_ff: int = 256
    seq: int = 16
    batch: Dim = "B"
    norm_eps: float = 1e-6
    rope_theta: float = 1e6
    rope_scaling: Optional[RopeScaling] = None
    max_position_embeddings: Optional[int] = None
    qkv_bias: bool = False
    causal: bool = True
    scale: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.seq, int):
            raise ValueError(
                f"seq 必须是静态整数，得到 {self.seq!r}：RoPE 频率表的内容"
                "随长度变化，IR 里没有按符号长度生成它的算子"
            )
        if self.seq <= 0:
            raise ValueError(f"seq 必须为正，得到 {self.seq}")
        for name in ("vocab_size", "d_model", "num_layers", "num_heads",
                     "num_kv_heads", "d_ff"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数，得到 {value!r}")
        if self.d_model % self.num_heads:
            raise ValueError(
                f"d_model ({self.d_model}) 必须能被 num_heads ({self.num_heads}) 整除"
            )
        if self.head_dim % 2:
            raise ValueError(
                f"head_dim ({self.head_dim}) 必须是偶数：RoPE 把最后一维按前后两半配对"
            )
        if self.num_heads % self.num_kv_heads:
            raise ValueError(
                f"num_heads ({self.num_heads}) 必须是 num_kv_heads "
                f"({self.num_kv_heads}) 的整数倍（GQA 要求每组大小相同）"
            )
        if self.scale is not None and not self.scale > 0:
            raise ValueError(f"scale 必须为正，得到 {self.scale}")
        if self.rope_scaling is not None and not isinstance(self.rope_scaling, RopeScaling):
            raise TypeError(
                f"rope_scaling 必须是 RopeScaling，得到 {type(self.rope_scaling).__name__}；"
                "从 HF 配置构造请用 LlamaSpec.from_hf_config"
            )
        window = self.max_position_embeddings
        if window is not None and (
            isinstance(window, bool) or not isinstance(window, int) or window <= 0
        ):
            raise ValueError(f"max_position_embeddings 必须是正整数，得到 {window!r}")
        if self.rope_scaling is not None and self.rope_scaling.kind in ("dynamic", "llama3"):
            if self.rope_scaling.kind == "llama3":
                if self.rope_scaling.original_max_position_embeddings is None:
                    raise ValueError(
                        "llama3 缩放必须给 RopeScaling(original_max_position_embeddings=...)："
                        "HF 的 _compute_llama3_parameters 只从这个键取原始窗口，"
                        "max_position_embeddings 在 llama3 配置里是扩展后的长度"
                    )
            elif (
                self.rope_scaling.original_max_position_embeddings is None
                and window is None
            ):
                raise ValueError(
                    "dynamic 缩放需要原始训练窗口：请给 "
                    "LlamaSpec(max_position_embeddings=...) 或 "
                    "RopeScaling(original_max_position_embeddings=...)"
                )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def group_size(self) -> int:
        """每个 KV 头被多少个 query 头共享。1 表示 MHA。"""
        return self.num_heads // self.num_kv_heads

    @property
    def attn_scale(self) -> float:
        return self.scale if self.scale is not None else self.head_dim ** -0.5

    @classmethod
    def qwen2_5_0_5b(cls, **overrides) -> "LlamaSpec":
        """Qwen2.5-0.5B 的官方结构超参（``seq`` 等仍可覆盖）。"""
        base = dict(
            vocab_size=151936,
            d_model=896,
            num_layers=24,
            num_heads=14,
            num_kv_heads=2,
            d_ff=4864,
            seq=128,
            norm_eps=1e-6,
            rope_theta=1e6,
            qkv_bias=True,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def from_hf_config(
        cls,
        config: Mapping,
        *,
        seq: int,
        batch: Dim = "B",
        qkv_bias: bool = False,
        **overrides,
    ) -> "LlamaSpec":
        """从 HF 的 ``config.json``（dict）反推结构。

        ``qkv_bias`` 必须由调用方给：Qwen2 的 ``Qwen2Attention`` 硬编码
        ``bias=True``，而 config 里的 ``attention_bias`` 默认是 false——照它读
        会少加载三组偏置，且直到 loss 对不上才会发现。可靠判据是权重文件里
        是否存在 ``...self_attn.q_proj.bias``。
        """
        base = dict(
            vocab_size=int(config["vocab_size"]),
            d_model=int(config["hidden_size"]),
            num_layers=int(config["num_hidden_layers"]),
            num_heads=int(config["num_attention_heads"]),
            num_kv_heads=int(
                config.get("num_key_value_heads", config["num_attention_heads"])
            ),
            d_ff=int(config["intermediate_size"]),
            seq=seq,
            batch=batch,
            norm_eps=float(config.get("rms_norm_eps", 1e-6)),
            rope_theta=float(config.get("rope_theta", 1e4)),
            rope_scaling=(
                RopeScaling.from_hf(config["rope_scaling"])
                if config.get("rope_scaling")
                else None
            ),
            max_position_embeddings=(
                int(config["max_position_embeddings"])
                if config.get("max_position_embeddings")
                else None
            ),
            qkv_bias=qkv_bias,
        )
        base.update(overrides)
        return cls(**base)


_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class LoraSpec:
    """LoRA adapter 的形状与缩放。

    ``rank`` 是低秩瓶颈宽度，``alpha`` 是缩放分子（增量乘 ``alpha / rank``，
    与 HF PEFT 的默认口径一致）。``targets`` 取 :data:`_LORA_TARGETS` 里的
    投影名，默认只挂 q/v——原始 LoRA 论文的配置；全挂 7 个线性层通常在小
    数据上更稳，但要显式写出来。

    **``lora_b`` 必须初始化为 0**：A 是随机低秩基，B 为零时增量恰好为 0，
    带 adapter 的模型在第一步与基座逐位相同；B 也随机会让"加载基座权重"
    之后的初始损失凭空跳一下。构建器只负责形状，初始化在 ``ParameterStore``
    侧做（示例见 ``examples/llm/lora.py``）。
    """

    rank: int = 8
    alpha: float = 16.0
    targets: Tuple[str, ...] = ("q_proj", "v_proj")

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError(f"rank 必须是正整数，得到 {self.rank!r}")
        if not self.alpha > 0:
            raise ValueError(f"alpha 必须为正，得到 {self.alpha!r}")
        if not isinstance(self.targets, tuple):
            object.__setattr__(self, "targets", tuple(self.targets))
        unknown = [t for t in self.targets if t not in _LORA_TARGETS]
        if unknown:
            raise ValueError(
                f"未知的 LoRA 目标 {unknown}；可用: {list(_LORA_TARGETS)}"
            )
        if len(set(self.targets)) != len(self.targets):
            raise ValueError(f"targets 有重复: {self.targets}")

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


def llama_inv_freq(spec: LlamaSpec, *, seq: Optional[int] = None) -> np.ndarray:
    """RoPE 的逆频率，长度 ``head_dim / 2``，float32。

    无缩放时就是 ``theta^(-2i/head_dim)``，与 HF 的 ``Qwen2RotaryEmbedding``
    一致（``i`` 取 ``0, 2, 4, ...``）。配了 :class:`RopeScaling` 时按 HF 4.46 的
    ``modeling_rope_utils`` 逐条复刻：``linear`` 整体乘 ``1/factor``；``dynamic``
    在长度超过原始窗口时放大 base（NTK）；``yarn`` 把维度分成外推段与插值段并
    线性过渡；``llama3`` 按波长分三段。四条分支都只改这张表，图结构与后端不变。

    ``seq`` 只被 ``dynamic`` 用到（与 HF 一样取 ``max(seq, 原始窗口)``，窗口内
    退化成原表）；不给时用 ``spec.seq``。**中间计算全部用 float64**：缩放因子
    动辄 1e-4 量级，f32 先把 base 抬高再取幂会丢有效位。

    单独暴露出来是为了让对拍脚本能在主机上复算同一张表，而不是"相信构建器"。
    """
    if seq is not None and (isinstance(seq, bool) or not isinstance(seq, int) or seq <= 0):
        raise ValueError(f"seq 必须是正整数，得到 {seq!r}")
    scaling = spec.rope_scaling
    dim = spec.head_dim
    index = np.arange(0, dim, 2, dtype=np.float64)
    exponent = index / dim
    theta = float(spec.rope_theta)

    if scaling is None:
        inv = 1.0 / theta ** exponent
    elif scaling.kind == "linear":
        inv = 1.0 / theta ** exponent / scaling.factor
    elif scaling.kind == "dynamic":
        window = _rope_window(spec)
        length = max(seq if seq is not None else spec.seq, window)
        base = theta * (
            (scaling.factor * length / window) - (scaling.factor - 1.0)
        ) ** (dim / (dim - 2))
        inv = 1.0 / base ** exponent
    elif scaling.kind == "yarn":
        window = _rope_window(spec)
        pos_freqs = theta ** exponent
        extrapolation = 1.0 / pos_freqs
        interpolation = 1.0 / (scaling.factor * pos_freqs)
        low, high = _yarn_correction_range(scaling, dim, theta, window)
        if low == high:
            high += 0.001  # HF 的防零除处理，位置与它一致
        ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
        inv = interpolation * ramp + extrapolation * (1.0 - ramp)
    else:  # llama3
        window = _rope_window(spec)
        inv = 1.0 / theta ** exponent
        wavelen = 2.0 * np.pi / inv
        low_wavelen = window / scaling.low_freq_factor
        high_wavelen = window / scaling.high_freq_factor
        smooth = np.clip(
            (window / wavelen - scaling.low_freq_factor)
            / (scaling.high_freq_factor - scaling.low_freq_factor),
            0.0,
            1.0,
        )
        scaled = inv / scaling.factor
        inv = np.where(
            wavelen < high_wavelen,
            inv,
            np.where(wavelen > low_wavelen, scaled, smooth * inv + (1.0 - smooth) * scaled),
        )
    return np.asarray(inv, dtype=np.float32)


def _rope_window(spec: LlamaSpec) -> int:
    """RoPE 缩放使用的原始训练窗口，窗口来源按 HF 4.46 的各函数分别取。

    - ``dynamic`` / ``yarn``：HF 读 ``config.max_position_embeddings``（源码里留着
      "use the new original_max_position_embeddings" 的 TODO），没给时才回落到
      ``rope_scaling.original_max_position_embeddings``；
    - ``llama3``：HF 的 ``_compute_llama3_parameters`` **只**读
      ``rope_scaling["original_max_position_embeddings"]``——llama3 配置里的
      ``max_position_embeddings`` 是扩展后的总长度，拿它当窗口会把三段式分段
      全部推到错误的波长上。

    两套来源不一致时按"正在用的那个版本"取，而不是把两者混成一个更"合理"的
    优先级：这块本来就容易在版本间漂移，对不上时数值差不会报错。
    """
    scaling = spec.rope_scaling
    if scaling is not None and scaling.kind == "llama3":
        window = scaling.original_max_position_embeddings
        if window is None:  # LlamaSpec 已提前拒绝，这里只防直接调用
            raise ValueError("llama3 缩放要求 RopeScaling(original_max_position_embeddings=...)")
        return window
    if spec.max_position_embeddings is not None:
        return spec.max_position_embeddings
    if scaling is not None and scaling.original_max_position_embeddings is not None:
        return scaling.original_max_position_embeddings
    raise ValueError(
        f"{scaling.kind if scaling else '未配置'} 缩放需要原始训练窗口：请给 "
        "LlamaSpec(max_position_embeddings=...) 或 "
        "RopeScaling(original_max_position_embeddings=...)"
    )


def _yarn_correction_range(
    scaling: RopeScaling, dim: int, theta: float, window: int
) -> Tuple[float, float]:
    """yarn 的外推/插值分段边界（维度下标，已夹在 ``[0, dim - 1]``）。

    与 HF 的 ``find_correction_range`` 逐字一致：用"该维度在原始窗口内转多少圈"
    反解维度下标，``beta_fast`` 决定外侧边界、``beta_slow`` 决定内侧。
    """
    def correction_dim(num_rotations: float) -> float:
        return (dim * np.log(window / (num_rotations * 2.0 * np.pi))) / (2.0 * np.log(theta))

    low = np.floor(correction_dim(scaling.beta_fast))
    high = np.ceil(correction_dim(scaling.beta_slow))
    return max(float(low), 0.0), min(float(high), float(dim - 1))


def llama_param_shapes(
    spec: LlamaSpec,
    lora: Optional[LoraSpec] = None,
    tie_weights: bool = False,
) -> Dict[str, Tuple[int, ...]]:
    """IR 参数名 → 形状。名字与 HF ``state_dict`` 相同，形状已转置成 IR 约定。

    给了 ``lora`` 时把 adapter 的名字一并返回：基座参数与 adapter 在同一个
    ``ParameterStore`` 里，训练器才能把二者一起喂进图。

    ``tie_weights=True`` 时**不返回** ``lm_head.weight``：输出头直接复用
    ``embed_tokens`` 的转置（见 :func:`build_llama`）。这样参数计数与 HF 的
    tied 模型一致（Qwen2.5-0.5B 是 494M 而不是多出一份的 630M），训练时也只有
    一份梯度、不会出现两份权重各自漂移。代价是前向多一次 ``(V, d) -> (d, V)``
    的转置——参考后端是零拷贝视图，设备端会真的搬一遍，所以默认关，按模型
    是否 tied 显式打开。
    """
    d = spec.d_model
    hd = spec.head_dim
    q_dim = spec.num_heads * hd
    kv_dim = spec.kv_dim
    ff = spec.d_ff
    vocab = spec.vocab_size

    shapes: Dict[str, Tuple[int, ...]] = {"model.embed_tokens.weight": (vocab, d)}
    for i in range(spec.num_layers):
        p = f"model.layers.{i}"
        shapes[f"{p}.self_attn.q_proj.weight"] = (d, q_dim)
        shapes[f"{p}.self_attn.k_proj.weight"] = (d, kv_dim)
        shapes[f"{p}.self_attn.v_proj.weight"] = (d, kv_dim)
        shapes[f"{p}.self_attn.o_proj.weight"] = (q_dim, d)
        shapes[f"{p}.input_layernorm.weight"] = (d,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (d,)
        shapes[f"{p}.mlp.gate_proj.weight"] = (d, ff)
        shapes[f"{p}.mlp.up_proj.weight"] = (d, ff)
        shapes[f"{p}.mlp.down_proj.weight"] = (ff, d)
        if spec.qkv_bias:
            shapes[f"{p}.self_attn.q_proj.bias"] = (q_dim,)
            shapes[f"{p}.self_attn.k_proj.bias"] = (kv_dim,)
            shapes[f"{p}.self_attn.v_proj.bias"] = (kv_dim,)
    shapes["model.norm.weight"] = (d,)
    if not tie_weights:
        shapes["lm_head.weight"] = (d, vocab)
    if lora is not None:
        shapes.update(lora_param_shapes(spec, lora))
    return shapes


def lora_param_shapes(
    spec: LlamaSpec, lora: LoraSpec
) -> Dict[str, Tuple[int, ...]]:
    """LoRA adapter 的参数名 → 形状（IR 约定：``x @ A @ B``，无转置）。

    ``lora_a`` 是 ``(in, rank)``，``lora_b`` 是 ``(rank, out)``；名字挂在被
    适配的投影后面（``...self_attn.q_proj.lora_a``），与基座参数同一命名空间，
    ``load_llama_weights`` 用 ``skip`` 把它们排除在基座权重之外。
    """
    d = spec.d_model
    hd = spec.head_dim
    q_dim = spec.num_heads * hd
    kv_dim = spec.kv_dim
    ff = spec.d_ff
    rank = lora.rank
    dims = {
        "q_proj": ("self_attn", d, q_dim),
        "k_proj": ("self_attn", d, kv_dim),
        "v_proj": ("self_attn", d, kv_dim),
        "o_proj": ("self_attn", q_dim, d),
        "gate_proj": ("mlp", d, ff),
        "up_proj": ("mlp", d, ff),
        "down_proj": ("mlp", ff, d),
    }
    shapes: Dict[str, Tuple[int, ...]] = {}
    for i in range(spec.num_layers):
        for target in lora.targets:
            scope, in_dim, out_dim = dims[target]
            stem = f"model.layers.{i}.{scope}.{target}"
            shapes[f"{stem}.lora_a"] = (in_dim, rank)
            shapes[f"{stem}.lora_b"] = (rank, out_dim)
    return shapes


def llama_param_transposes(spec: LlamaSpec) -> FrozenSet[str]:
    """加载 HF 权重时需要转置的参数名（``nn.Linear.weight`` 是 ``(out, in)``）。

    ``embed_tokens`` 与 norm 的权重天然就是 IR 形状，不在此列。
    """
    names = {"lm_head.weight"}
    for i in range(spec.num_layers):
        p = f"model.layers.{i}"
        names.update(
            {
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
                f"{p}.self_attn.o_proj.weight",
                f"{p}.mlp.gate_proj.weight",
                f"{p}.mlp.up_proj.weight",
                f"{p}.mlp.down_proj.weight",
            }
        )
    return frozenset(names)


def build_llama(
    spec: LlamaSpec,
    *,
    name: str = "llama",
    with_logits: bool = True,
    lora: Optional[LoraSpec] = None,
    tie_weights: bool = False,
) -> Tuple[Graph, Dict[str, Value]]:
    """构建一张完整的 Llama / Qwen2 前向图。

    返回 ``(graph, inputs)``：``inputs`` 里同时有数据输入 ``tokens`` 与全部参数
    的 :class:`Value`，训练器用 ``ParameterStore.from_graph(graph, exclude=("tokens",))``
    即可把参数与数据分开。

    ``lora`` 给出时，``targets`` 指定的线性层多一条低秩旁路
    ``x @ A @ B * (alpha / rank)``，旁路参数与基座参数一起作为图输入。冻结
    基座、只更新旁路不是构建器的事：图只是把两者都算进去，训练器靠
    ``trainable`` 指定反向对谁求导（见 ``Trainer``）。

    ``tie_weights=True`` 时输出头不单独声明参数，而是用
    ``transpose(embed_tokens)`` 算 logits：tied 模型只有一份梯度，参数计数与
    HF 一致（见 :func:`llama_param_shapes`）。前向多一次 ``(V, d) -> (d, V)``
    转置，参考后端是零拷贝视图、设备端会真的搬一遍。

    图**不 seal**：与仓库里其他构建器一致，调用方要在这张图上继续接
    ``masked_lm_loss_indexed`` 之类的损失节点。需要冻结结构时自己调 ``seal()``。
    """
    shapes = llama_param_shapes(spec, lora, tie_weights)
    g = Graph(name)

    tokens = g.input("tokens", i32[spec.batch, spec.seq])
    params = {key: g.input(key, f32[shape]) for key, shape in shapes.items()}

    x = g.embedding(params["model.embed_tokens.weight"], tokens)

    cos, sin = _rope_tables(g, spec)
    mask = None  # 因果由 attention 的 causal 属性承担，见 _block

    for i in range(spec.num_layers):
        x = _block(g, x, params, spec, i, cos, sin, mask, lora)

    x = g.rmsnorm(
        x, params["model.norm.weight"], axes=(-1,), eps=spec.norm_eps
    )
    if with_logits:
        if tie_weights:
            head = g.transpose(params["model.embed_tokens.weight"], perm=(1, 0))
        else:
            head = params["lm_head.weight"]
        g.output(g.matmul(x, head), "logits")
    else:
        g.output(x, "hidden")
    return g, {"tokens": tokens, **params}


def load_llama_weights(
    spec: LlamaSpec,
    store: "ParameterStore",
    tensors: Mapping[str, np.ndarray],
    *,
    tie_weights: Optional[bool] = None,
    strict: bool = True,
    allow_downcast: bool = False,
    skip: Iterable[str] = (),
) -> Tuple[str, ...]:
    """把 HF 形态的张量装进 ``ParameterStore``，返回没用到的张量名。

    与 ``load_into_store`` 的区别只有一处：**`tie_weights`**。Qwen2.5-0.5B 的
    ``lm_head`` 与 ``embed_tokens`` 共享权重，而两者在 IR 里是形状不同的两个
    参数（``(d, V)`` 与 ``(V, d)``）。HF 存 safetensors 时会把 tied 的那份去掉，
    文件里只剩 ``model.embed_tokens.weight``；这里把它映射给 ``lm_head.weight``，
    转置仍由 ``llama_param_transposes`` 统一处理——两个参数共用一个来源数组，
    依次转置成各自的形状。

    ``tie_weights=None`` 时按文件内容判断（缺 ``lm_head.weight`` 即视为 tied），
    因为"文件里有什么"是唯一不会骗人的依据；显式传布尔值则覆盖该判断。

    如果 ``store`` 里没有 ``lm_head.weight``（``build_llama(tie_weights=True)``
    的 tied 图），就不再建立映射：那份权重不存在，文件里多出来的
    ``lm_head`` 张量会作为未使用项返回。

    ``skip`` 传给 ``load_into_store``：LoRA adapter 不在基座权重文件里，但必须
    已经在 store 里，加载基座时既不能要求文件提供它、也不能覆盖它。
    """
    from ..weights import load_into_store

    tied = "lm_head.weight" not in tensors if tie_weights is None else bool(tie_weights)
    mapping: Dict[str, str] = {}
    if tied and "lm_head.weight" in store:
        if "model.embed_tokens.weight" not in tensors:
            raise KeyError(
                "按 tied 权重加载，但张量里既没有 'lm_head.weight' 也没有 "
                "'model.embed_tokens.weight'：无法确定 lm_head 的来源"
            )
        mapping["lm_head.weight"] = "model.embed_tokens.weight"
    transposed = llama_param_transposes(spec)
    if "lm_head.weight" not in store:
        # tied 图没有这份参数；把它留在 transpose 集合里会让 load_into_store
        # 报"transpose 里有 store 不认识的参数名"。
        transposed = transposed.difference({"lm_head.weight"})
    return load_into_store(
        store,
        tensors,
        mapping=mapping,
        transpose=transposed,
        strict=strict,
        allow_downcast=allow_downcast,
        skip=skip,
    )


# --------------------------------------------------------------------------
# 图内构件
# --------------------------------------------------------------------------


def _rope_tables(g: Graph, spec: LlamaSpec) -> Tuple[Value, Value]:
    """``(cos, sin)``，各 ``(seq, head_dim)``，由 IR 的 ``cos`` / ``sin`` 算出。

    主机只算 ``outer(position, inv_freq)`` 这一步（纯乘加），三角函数本身留给
    图：这样 sin/cos 算子的语义、精度与后端实现都要在同一次前向里被真的用到，
    而不是"构建器在 numpy 里算完、后端缺这两个算子也发现不了"。

    RoPE 缩放在这里体现为两件事：``inv_freq`` 换一张表（见 :func:`llama_inv_freq`），
    以及 yarn 的 ``attention_scale`` 乘到 ``cos`` / ``sin`` 上（与 HF 把
    ``emb.cos() * attention_scaling`` 对齐）。两者都是主机侧常量，所以任何后端
    都自动生效，不需要新增算子。

    表只建一次、全层复用（24 层共享同一对 Value，CSE 之外的手工复用）。
    """
    half = spec.head_dim // 2
    position = np.arange(spec.seq, dtype=np.float32)[:, None]
    freqs = (position * llama_inv_freq(spec)[None, :]).astype(np.float32)
    emb = g.concat(
        g.constant(data=freqs, shape=(spec.seq, half)),
        g.constant(data=freqs, shape=(spec.seq, half)),
        axis=-1,
    )
    cos, sin = g.cos(emb), g.sin(emb)
    scale = spec.rope_scaling.attention_scale if spec.rope_scaling else 1.0
    if scale != 1.0:
        constant = g.constant(data=np.asarray(scale, dtype=np.float32), shape=())
        cos, sin = g.mul(cos, constant), g.mul(sin, constant)
    return cos, sin


def _rope(g: Graph, x: Value, cos: Value, sin: Value, spec: LlamaSpec) -> Value:
    """HF ``apply_rotary_pos_emb``：前后两半配对旋转，交给融合算子。

    从前是 ``slice ×2 + concat + neg + mul ×2 + add``，设备端要物化
    ``rot(x)``、``x*cos``、``rot(x)*sin`` 三份 ``(B,H,T,D)``；``rope`` 把
    它们收进一个内核（语义与原式逐字相同，见 ``ir.ops`` 的 reference）。
    """
    del spec  # 形状检查在 rope 的 infer 里做，不再需要在这里拆 half
    return g.rope(x, cos, sin)


def _linear(
    g: Graph,
    x: Value,
    params: Dict[str, Value],
    lora: Optional[LoraSpec],
    stem: str,
) -> Value:
    """``x @ W``，``lora`` 命中该投影时再加低秩旁路 ``x @ A @ B * scale``。

    ``stem`` 是不带后缀的参数名前缀（如 ``model.layers.0.self_attn.q_proj``），
    目标名取最后一段。旁路里 ``A`` 的形状是 ``(in, rank)``、``B`` 是
    ``(rank, out)``，与基座权重同一 IR 约定，所以三处矩阵乘共用同一套形状
    推断；缩放是 0 维常量，靠 ``mul`` 的广播把 ``(B, T, out)`` 整体乘过去，
    **不**把 scale 预先折进 B——折进去会让存档里的 B 与"标准 LoRA"语义不符。
    """
    out = g.matmul(x, params[f"{stem}.weight"])
    if lora is None or stem.rsplit(".", 1)[-1] not in lora.targets:
        return out
    delta = g.matmul(g.matmul(x, params[f"{stem}.lora_a"]), params[f"{stem}.lora_b"])
    return g.add(out, g.mul(delta, g.constant(lora.scale)))


def _block(
    g: Graph,
    x: Value,
    params: Dict[str, Value],
    spec: LlamaSpec,
    index: int,
    cos: Value,
    sin: Value,
    mask: Optional[Value],
    lora: Optional[LoraSpec] = None,
) -> Value:
    p = f"model.layers.{index}"
    batch, seq = spec.batch, spec.seq
    q_dim = spec.num_heads * spec.head_dim

    h = g.rmsnorm(x, params[f"{p}.input_layernorm.weight"], axes=(-1,), eps=spec.norm_eps)
    q = _linear(g, h, params, lora, f"{p}.self_attn.q_proj")
    k = _linear(g, h, params, lora, f"{p}.self_attn.k_proj")
    v = _linear(g, h, params, lora, f"{p}.self_attn.v_proj")
    if spec.qkv_bias:
        q = g.add(q, params[f"{p}.self_attn.q_proj.bias"])
        k = g.add(k, params[f"{p}.self_attn.k_proj.bias"])
        v = g.add(v, params[f"{p}.self_attn.v_proj.bias"])

    q = g.transpose(g.reshape(q, shape=(batch, seq, spec.num_heads, spec.head_dim)),
                    perm=(0, 2, 1, 3))
    k = g.transpose(g.reshape(k, shape=(batch, seq, spec.num_kv_heads, spec.head_dim)),
                    perm=(0, 2, 1, 3))
    v = g.transpose(g.reshape(v, shape=(batch, seq, spec.num_kv_heads, spec.head_dim)),
                    perm=(0, 2, 1, 3))

    q = _rope(g, q, cos, sin, spec)
    k = _rope(g, k, cos, sin, spec)

    # GQA 与因果都交给 attention 原生完成：k/v 保持 num_kv_heads 不物化成
    # num_heads 份，上三角也不再靠 (S,S) 的加性 mask 占一份常量内存。
    args = [q, k, v] if mask is None else [q, k, v, mask]
    ctx = g.attention(*args, scale=spec.attn_scale, causal=spec.causal)
    merged = g.reshape(
        g.transpose(ctx, perm=(0, 2, 1, 3)), shape=(batch, seq, q_dim)
    )
    x = g.add(x, _linear(g, merged, params, lora, f"{p}.self_attn.o_proj"))

    h = g.rmsnorm(
        x, params[f"{p}.post_attention_layernorm.weight"], axes=(-1,), eps=spec.norm_eps
    )
    gate = _linear(g, h, params, lora, f"{p}.mlp.gate_proj")
    up = _linear(g, h, params, lora, f"{p}.mlp.up_proj")
    x = g.add(
        x,
        _linear(
            g, g.mul(g.silu(gate), up), params, lora, f"{p}.mlp.down_proj"
        ),
    )
    return x
