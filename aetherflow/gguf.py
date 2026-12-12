"""GGUF 权重读取：llama.cpp 生态的容器格式与量化块解码。

为什么要自己读：与 ``weights.py`` 同一条理由——运行期只依赖 numpy。而且 GGUF
跟 safetensors 的差别不在"又一个容器"，在于**张量本身不是浮点数**：一个
``Q4_K`` 张量存的是 256 个元素一组的块（缩放、最小值和 4 bit 码点），不按块
解码出来的只是一串噪声。这里把容器解析与块解码放在一起，判据是"解出来能逐元素
对上"，不是"能读出个数组"。

格式（v2 / v3，均小端）：

- 头：magic ``GGUF`` + version(u32) + tensor_count(u64) + metadata_kv_count(u64)；
- metadata：key(string) + value_type(u32) + value；value 可以是标量、字符串或
  同类型数组；
- tensor info：name + n_dims(u32) + dims(u64 × n_dims) + type(u32) + offset(u64)；
  ``offset`` 相对数据区；
- 数据区起点 = 头结束位置按 ``general.alignment`` 向上取整（缺省 32）。

**维度顺序**：ggml 的 ``ne[0]`` 是最内层（变化最快）的维，numpy 的最内层是最后
一维，所以 ``info.shape`` 存的是 ``dims[::-1]``，``tensor()`` 直接按它 reshape。

**只做能逐元素对上的解码。** F32 / F16 / BF16 / Q4_0 / Q4_1 / Q5_0 / Q5_1 /
Q8_0 / Q8_1 / Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_K / TQ1_0 / TQ2_0 /
IQ4_NL 解成 float32（fp8 不在 GGUF 里）；I8 / I16 / I32 / I64 原样返回整数；
F64 原样返回。IQ 系里只有 IQ4_NL（16 项码本）有确定来源，其余（IQ2_XXS /
IQ2_XS / IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS / IQ1_S / IQ1_M）的码本表太大且
没有可靠来源，与 v1 头一起显式拒绝——不认识的码本"猜一个"会安静地给出错权重，
比读不出来更糟。

**TQ 系是三值量化。** TQ1_0 / TQ2_0（BitNet b1.58 用的 1.58 bit 格式）每块
256 个权重，取值 ``{-1, 0, +1}`` 乘一个 f16 缩放。它们的位序不是"字节内相邻"：
上游按 **digit-major** 解码——同一字节的第 0 位先落到输出 ``[m]``，第 1 位落到
``[m+32]``，依此类推。按相邻位解码不会报错，只是把权重整体打乱，所以这里逐行
照抄上游循环的顺序，而不是按直觉写。TQ1_0 的 base-3 还是**定点**表示
（``q = Σ xi·3^(4-n)`` 存成 ``ceil(q·256/243)``），用 ``% 3`` 拆开会得到另一组
值——这是它必须照抄上游而不是"看起来等价"的又一个例子。

**先校验后读。** 头部长度、字符串长度、数组元素数、张量字节范围全部在切片之前
检查；解析失败的错误里带具体字段（哪个张量、哪个偏移、期望多少字节）。
"""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

__all__ = [
    "GGUFError",
    "GGUFTensorInfo",
    "GGUFFile",
    "GGUFWriter",
    "read_gguf",
    "write_gguf",
    "GGML_TYPES",
]

_MAGIC = 0x46554747  # "GGUF" 小端
_SUPPORTED_VERSIONS = (2, 3)

# 头 / 元数据里各类计的防爆上限。正常模型 metadata 只有几十项，张量数最多几千；
# 一个声称"有 40 亿个张量"的文件只可能是在骗读取方先分配内存。
_MAX_TENSORS = 1 << 20
_MAX_KV = 1 << 20
_MAX_STRING_BYTES = 64 << 20
_MAX_ARRAY_ELEMENTS = 1 << 28

# GGUF 的元数据值类型（键 → struct 格式）。STRING / ARRAY 单独处理。
_VALUE_TYPES = {
    0: ("UINT8", "<B", 1),
    1: ("INT8", "<b", 1),
    2: ("UINT16", "<H", 2),
    3: ("INT16", "<h", 2),
    4: ("UINT32", "<I", 4),
    5: ("INT32", "<i", 4),
    6: ("FLOAT32", "<f", 4),
    7: ("BOOL", "<B", 1),
    10: ("UINT64", "<Q", 8),
    11: ("INT64", "<q", 8),
    12: ("FLOAT64", "<d", 8),
}
_VALUE_STRING = 8
_VALUE_ARRAY = 9

# ggml 张量类型：名字 → (type id, block_size, block_bytes)。block_size=1 表示
# 逐元素存储，block_bytes 就是单个元素字节数。只列能逐元素解出来的那些。
GGML_TYPES: Dict[str, Tuple[int, int, int]] = {
    "F32": (0, 1, 4),
    "F16": (1, 1, 2),
    "Q4_0": (2, 32, 18),
    "Q4_1": (3, 32, 20),
    "Q5_0": (6, 32, 22),
    "Q5_1": (7, 32, 24),
    "Q8_0": (8, 32, 34),
    "Q8_1": (9, 32, 36),
    "Q2_K": (10, 256, 84),
    "Q3_K": (11, 256, 110),
    "Q4_K": (12, 256, 144),
    "Q5_K": (13, 256, 176),
    "Q6_K": (14, 256, 210),
    "Q8_K": (15, 256, 292),
    "I8": (24, 1, 1),
    "I16": (25, 1, 2),
    "I32": (26, 1, 4),
    "I64": (27, 1, 8),
    "F64": (28, 1, 8),
    "BF16": (30, 1, 2),
    "TQ1_0": (34, 256, 54),
    "TQ2_0": (35, 256, 66),
    "IQ4_NL": (20, 32, 18),
}

_BY_ID: Dict[int, str] = {spec[0]: name for name, spec in GGML_TYPES.items()}


class GGUFError(ValueError):
    """GGUF 文件不可读、不合规，或用了本实现不支持的块类型。"""


# ---------------------------------------------------------------------------
# 块结构：与 ggml 的 block_* 布局逐字节一致（小端）。
# ---------------------------------------------------------------------------

_BLOCK_LAYOUT: Dict[str, List[Tuple[str, object]]] = {
    "Q4_0": [("d", "<f2"), ("qs", ("u1", 16))],
    "Q4_1": [("d", "<f2"), ("m", "<f2"), ("qs", ("u1", 16))],
    "Q5_0": [("d", "<f2"), ("qh", ("u1", 4)), ("qs", ("u1", 16))],
    "Q5_1": [("d", "<f2"), ("m", "<f2"), ("qh", ("u1", 4)), ("qs", ("u1", 16))],
    "Q8_0": [("d", "<f2"), ("qs", ("i1", 32))],
    "Q8_1": [("d", "<f2"), ("s", "<f2"), ("qs", ("i1", 32))],
    "Q2_K": [("scales", ("u1", 16)), ("qs", ("u1", 64)), ("d", "<f2"), ("dmin", "<f2")],
    "Q3_K": [("hmask", ("u1", 32)), ("qs", ("u1", 64)), ("scales", ("u1", 12)), ("d", "<f2")],
    "Q4_K": [("d", "<f2"), ("dmin", "<f2"), ("scales", ("u1", 12)), ("qs", ("u1", 128))],
    "Q5_K": [
        ("d", "<f2"),
        ("dmin", "<f2"),
        ("scales", ("u1", 12)),
        ("qh", ("u1", 32)),
        ("qs", ("u1", 128)),
    ],
    "Q6_K": [("ql", ("u1", 128)), ("qh", ("u1", 64)), ("scales", ("i1", 16)), ("d", "<f2")],
    "Q8_K": [("d", "<f4"), ("qs", ("i1", 256)), ("bsums", ("<i2", 16))],
    "TQ1_0": [("qs", ("u1", 48)), ("qh", ("u1", 4)), ("d", "<f2")],
    "TQ2_0": [("qs", ("u1", 64)), ("d", "<f2")],
    "IQ4_NL": [("d", "<f2"), ("qs", ("u1", 16))],
}

_BLOCK_DTYPE: Dict[str, np.dtype] = {
    name: np.dtype([(fname, ftype) if isinstance(ftype, str) else (fname, ftype[0], (ftype[1],))
                    for fname, ftype in layout])
    for name, layout in _BLOCK_LAYOUT.items()
}

for _name, _spec in GGML_TYPES.items():
    if _name in _BLOCK_DTYPE:
        _actual = _BLOCK_DTYPE[_name].itemsize
        if _actual != _spec[2]:
            raise AssertionError(f"{_name} 块结构 {_actual} 字节与类型表 {_spec[2]} 不一致")


def _f16(blocks: np.ndarray, name: str) -> np.ndarray:
    """半精度字段 → (块数, 1) 的 float32，便于广播。"""
    return blocks[name].astype(np.float32)[:, None]


def _dq_q4_0(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q4_0"], count=count)
    q = b["qs"].astype(np.int32)
    out = np.empty((count, 32), dtype=np.float32)
    out[:, :16] = (q & 0xF) - 8
    out[:, 16:] = (q >> 4) - 8
    return (out * _f16(b, "d")).reshape(-1)


def _dq_q4_1(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q4_1"], count=count)
    q = b["qs"].astype(np.int32)
    out = np.empty((count, 32), dtype=np.float32)
    out[:, :16] = q & 0xF
    out[:, 16:] = q >> 4
    return (out * _f16(b, "d") + _f16(b, "m")).reshape(-1)


def _qh_bits(blocks: np.ndarray) -> np.ndarray:
    """Q5_0 / Q5_1 的 4 字节 ``qh`` → 32 个低位标志的 ``(块数, 16)``。"""
    bytes_ = blocks["qh"].astype(np.uint32)
    word = (
        bytes_[:, 0]
        | (bytes_[:, 1] << 8)
        | (bytes_[:, 2] << 16)
        | (bytes_[:, 3] << 24)
    )
    low = np.arange(16, dtype=np.uint32)
    x0 = ((word[:, None] >> low) & 1).astype(np.int32) << 4
    x1 = ((word[:, None] >> (low + 16)) & 1).astype(np.int32) << 4
    return np.concatenate([x0, x1], axis=1)  # (块数, 32)


def _q5_codes(blocks: np.ndarray) -> np.ndarray:
    q = blocks["qs"].astype(np.int32)
    bits = _qh_bits(blocks)
    low = (q & 0xF) | bits[:, :16]
    high = (q >> 4) | bits[:, 16:]
    return np.concatenate([low, high], axis=1)  # 前 16 是低 4 位，后 16 是高 4 位


def _dq_q5_0(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q5_0"], count=count)
    # Q5_0 的 5 bit 码是有符号偏移码：ggml 解成 (q-16)*d；Q5_1 才是 q*d+m。
    return (
        (_q5_codes(b).astype(np.float32) - 16.0) * _f16(b, "d")
    ).reshape(-1)


def _dq_q5_1(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q5_1"], count=count)
    return (_q5_codes(b).astype(np.float32) * _f16(b, "d") + _f16(b, "m")).reshape(-1)


def _dq_q8_0(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q8_0"], count=count)
    return (b["qs"].astype(np.float32) * _f16(b, "d")).reshape(-1)


def _dq_q8_1(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q8_1"], count=count)
    return (b["qs"].astype(np.float32) * _f16(b, "d")).reshape(-1)


def _dq_q8_k(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q8_K"], count=count)
    return (b["qs"].astype(np.float32) * b["d"].astype(np.float32)[:, None]).reshape(-1)


def _k4_scale_min(scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Q4_K / Q5_K 的 12 字节 6 bit 缩放与最小值 → 两组各 8 个 (缩放, 最小值)。"""
    q = scales.astype(np.int32)
    counts = q.shape[0]
    ds = np.empty((counts, 8), dtype=np.int32)
    ms = np.empty((counts, 8), dtype=np.int32)
    for j in range(4):
        ds[:, j] = q[:, j] & 63
        ms[:, j] = q[:, j + 4] & 63
    for j in range(4, 8):
        ds[:, j] = (q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4)
        ms[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
    return ds, ms


def _dq_q4_k(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q4_K"], count=count)
    ds, ms = _k4_scale_min(b["scales"])
    q = b["qs"].astype(np.int32)
    nib = np.stack([q & 0xF, (q >> 4) & 0xF], axis=2)  # (块数, 128, 2)
    vals = nib.reshape(count, 4, 32, 2).transpose(0, 1, 3, 2).reshape(count, 256)
    scale = np.repeat(ds, 32, axis=1).astype(np.float32)
    minimum = np.repeat(ms, 32, axis=1).astype(np.float32)
    return (vals.astype(np.float32) * scale * _f16(b, "d") - minimum * _f16(b, "dmin")).reshape(-1)


def _dq_q5_k(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q5_K"], count=count)
    ds, ms = _k4_scale_min(b["scales"])
    q = b["qs"].astype(np.int32)
    qh = b["qh"].astype(np.int32)
    low = np.empty((count, 4, 32), dtype=np.int32)
    high = np.empty((count, 4, 32), dtype=np.int32)
    for g in range(4):
        group = q[:, g * 32 : (g + 1) * 32]
        u1 = 1 << (2 * g)
        u2 = 1 << (2 * g + 1)
        low[:, g] = (group & 0xF) + np.where((qh & u1) != 0, 16, 0)
        high[:, g] = (group >> 4) + np.where((qh & u2) != 0, 16, 0)
    vals = np.stack([low, high], axis=2).transpose(0, 1, 3, 2).reshape(count, 256)
    scale = np.repeat(ds, 32, axis=1).astype(np.float32)
    minimum = np.repeat(ms, 32, axis=1).astype(np.float32)
    return (vals.astype(np.float32) * scale * _f16(b, "d") - minimum * _f16(b, "dmin")).reshape(-1)


def _q3_scales(raw: np.ndarray) -> np.ndarray:
    """Q3_K 的 12 字节 6 bit 缩放 → (块数, 16) 的 int32。"""
    counts = raw.shape[0]
    aux = np.zeros((counts, 4), dtype=np.uint32)
    for word in range(3):
        for byte in range(4):
            aux[:, word] |= raw[:, 4 * word + byte].astype(np.uint32) << (8 * byte)
    tmp = aux[:, 2].copy()
    k1 = np.uint32(0x03030303)
    k2 = np.uint32(0x0F0F0F0F)
    a0 = (aux[:, 0] & k2) | (((tmp >> np.uint32(0)) & k1) << np.uint32(4))
    a1 = (aux[:, 1] & k2) | (((tmp >> np.uint32(2)) & k1) << np.uint32(4))
    a2 = ((aux[:, 0] >> np.uint32(4)) & k2) | (((tmp >> np.uint32(4)) & k1) << np.uint32(4))
    a3 = ((aux[:, 1] >> np.uint32(4)) & k2) | (((tmp >> np.uint32(6)) & k1) << np.uint32(4))
    packed = np.stack([a0, a1, a2, a3], axis=1)  # (块数, 4)
    bytes_ = np.stack([(packed >> np.uint32(8 * k)) & 0xFF for k in range(4)], axis=2)
    signed = bytes_.reshape(counts, 16).astype(np.int32)
    return np.where(signed >= 128, signed - 256, signed)


def _dq_q2_k(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q2_K"], count=count)
    sc = b["scales"].astype(np.int32)
    q = b["qs"].astype(np.int32)
    d = _f16(b, "d")
    dmin = _f16(b, "dmin")
    out = np.empty((count, 256), dtype=np.float32)
    for n in range(2):
        qn = q[:, n * 32 : (n + 1) * 32]
        for j in range(4):
            shift = 2 * j
            idx = n * 8 + 2 * j
            d0 = d * (sc[:, idx] & 0xF)[:, None]
            m0 = dmin * (sc[:, idx] >> 4)[:, None]
            d1 = d * (sc[:, idx + 1] & 0xF)[:, None]
            m1 = dmin * (sc[:, idx + 1] >> 4)[:, None]
            base = n * 128 + j * 32
            out[:, base : base + 16] = ((qn[:, :16] >> shift) & 3) * d0 - m0
            out[:, base + 16 : base + 32] = ((qn[:, 16:] >> shift) & 3) * d1 - m1
    return out.reshape(-1)


def _dq_q3_k(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q3_K"], count=count)
    hm = b["hmask"].astype(np.int32)
    q = b["qs"].astype(np.int32)
    sc = _q3_scales(b["scales"])
    d = _f16(b, "d")
    out = np.empty((count, 256), dtype=np.float32)
    for n in range(2):
        qn = q[:, n * 32 : (n + 1) * 32]
        for j in range(4):
            shift = 2 * j
            mask = 1 << (4 * n + j)
            base = n * 128 + j * 32
            dl = d * (sc[:, 2 * (4 * n + j)] - 32)[:, None]
            dl2 = d * (sc[:, 2 * (4 * n + j) + 1] - 32)[:, None]
            low = ((qn[:, :16] >> shift) & 3) - np.where((hm[:, :16] & mask) != 0, 0, 4)
            high = ((qn[:, 16:] >> shift) & 3) - np.where((hm[:, 16:] & mask) != 0, 0, 4)
            out[:, base : base + 16] = low * dl
            out[:, base + 16 : base + 32] = high * dl2
    return out.reshape(-1)


def _dq_q6_k(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=_BLOCK_DTYPE["Q6_K"], count=count)
    ql = b["ql"].astype(np.int32)
    qh = b["qh"].astype(np.int32)
    sc = b["scales"].astype(np.int32)
    d = _f16(b, "d")
    half = np.arange(32) // 16  # 每 16 个元素换一个缩放
    out = np.empty((count, 256), dtype=np.float32)
    for n in range(2):
        ql_n = ql[:, n * 64 : (n + 1) * 64]
        qh_n = qh[:, n * 32 : (n + 1) * 32]
        sc_n = sc[:, n * 8 : (n + 1) * 8]
        q1 = ((ql_n[:, :32] & 0xF) | (((qh_n >> 0) & 3) << 4)) - 32
        q2 = ((ql_n[:, 32:] & 0xF) | (((qh_n >> 2) & 3) << 4)) - 32
        q3 = ((ql_n[:, :32] >> 4) | (((qh_n >> 4) & 3) << 4)) - 32
        q4 = ((ql_n[:, 32:] >> 4) | (((qh_n >> 6) & 3) << 4)) - 32
        base = n * 128
        out[:, base : base + 32] = q1 * sc_n[:, half] * d
        out[:, base + 32 : base + 64] = q2 * sc_n[:, half + 2] * d
        out[:, base + 64 : base + 96] = q3 * sc_n[:, half + 4] * d
        out[:, base + 96 : base + 128] = q4 * sc_n[:, half + 6] * d
    return out.reshape(-1)


_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint32)


def _tq1_trit(columns: np.ndarray, digit: int) -> np.ndarray:
    """TQ1_0 的一个 trit：``((byte·3^digit mod 256)·3 >> 8) - 1``。

    乘法在 uint8 里回绕，把目标 digit 顶到最高位；``(·3) >> 8`` 再把它读出来。
    这是上游定点 base-3 的逆运算，用 ``% 3`` 拆会得到另一组值。
    """
    q = (columns.astype(np.uint32) * _POW3[digit]) & 0xFF
    return ((q * 3) >> 8).astype(np.int32) - 1


def _dq_tq1_0(raw: bytes, count: int) -> np.ndarray:
    """TQ1_0：每块 256 个三值（qs 48B + qh 4B + f16 缩放）。

    解码顺序是 digit-major：``qs`` 先按 32 字节一组（输出 0..160），再按 16
    字节一组（输出 160..240）；每组内先出所有字节的 digit 0，再 digit 1。
    ``qh`` 用同一套 base-3 分解，4 个 digit 也是 digit-major（输出 240..256）。
    """
    blocks = np.frombuffer(raw, dtype=_BLOCK_DTYPE["TQ1_0"], count=count)
    qs = blocks["qs"]
    qh = blocks["qh"]
    d = _f16(blocks, "d")[:, 0]
    out = np.empty((qs.shape[0], 256), dtype=np.float32)
    index = 0
    for digit in range(5):
        for byte in range(32):
            out[:, index] = _tq1_trit(qs[:, byte], digit) * d
            index += 1
    for digit in range(5):
        for byte in range(16):
            out[:, index] = _tq1_trit(qs[:, 32 + byte], digit) * d
            index += 1
    for digit in range(4):
        for byte in range(4):
            out[:, index] = _tq1_trit(qh[:, byte], digit) * d
            index += 1
    return out.reshape(-1)


def _dq_tq2_0(raw: bytes, count: int) -> np.ndarray:
    """TQ2_0：每块 256 个三值（qs 64B + f16 缩放），2 bit 码 ``w = d*(code-1)``。

    同样是 digit-major：``64`` 字节分成两个 32 字节组，组内字节 ``m`` 的
    digit ``l`` 落在 ``128*(m/32) + 32*l + (m%32)``。
    """
    blocks = np.frombuffer(raw, dtype=_BLOCK_DTYPE["TQ2_0"], count=count)
    qs = blocks["qs"]
    d = _f16(blocks, "d")[:, 0]
    out = np.empty((qs.shape[0], 256), dtype=np.float32)
    for byte in range(64):
        base = (byte // 32) * 128 + (byte % 32)
        for digit in range(4):
            code = ((qs[:, byte].astype(np.int32) >> (2 * digit)) & 3) - 1
            out[:, base + 32 * digit] = code * d
    return out.reshape(-1)


_IQ4NL = np.asarray(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def _dq_iq4_nl(raw: bytes, count: int) -> np.ndarray:
    """IQ4_NL：每块 32 个 4 bit 码（f16 缩放 + 16 字节码表索引）。

    码是 16 项非线性码本的索引（``kvalues_iq4nl``）。字节 ``j`` 的低半字节
    对应元素 ``j``、高半字节对应元素 ``j + 16``（上游 CPU 与 OpenCL 两条路径
    都是这个顺序）。
    """
    blocks = np.frombuffer(raw, dtype=_BLOCK_DTYPE["IQ4_NL"], count=count)
    qs = blocks["qs"]
    d = _f16(blocks, "d")[:, 0]
    out = np.empty((count, 32), dtype=np.float32)
    for byte in range(16):
        out[:, byte] = _IQ4NL[qs[:, byte] & 0x0F] * d
        out[:, byte + 16] = _IQ4NL[qs[:, byte] >> 4] * d
    return out.reshape(-1)


_DEQUANT = {
    "Q4_0": _dq_q4_0,
    "Q4_1": _dq_q4_1,
    "Q5_0": _dq_q5_0,
    "Q5_1": _dq_q5_1,
    "Q8_0": _dq_q8_0,
    "Q8_1": _dq_q8_1,
    "Q2_K": _dq_q2_k,
    "Q3_K": _dq_q3_k,
    "Q4_K": _dq_q4_k,
    "Q5_K": _dq_q5_k,
    "Q6_K": _dq_q6_k,
    "Q8_K": _dq_q8_k,
    "TQ1_0": _dq_tq1_0,
    "TQ2_0": _dq_tq2_0,
    "IQ4_NL": _dq_iq4_nl,
}


# ---------------------------------------------------------------------------
# 容器解析
# ---------------------------------------------------------------------------


class _Reader:
    """带边界检查的顺序读取器；任何越界都立刻报错，而不是让 numpy 猜。"""

    def __init__(self, data: Union[bytes, mmap.mmap], limit: int) -> None:
        self.data = data
        self.pos = 0
        self.limit = limit

    @property
    def remaining(self) -> int:
        return self.limit - self.pos

    def take(self, n: int, what: str) -> bytes:
        if n < 0:
            raise GGUFError(f"{what} 的长度为负：{n}")
        if n > self.remaining:
            raise GGUFError(
                f"{what} 越过文件末尾：需要 {n} 字节，从偏移 {self.pos} 起只剩 "
                f"{self.remaining} 字节"
            )
        start = self.pos
        self.pos += n
        return bytes(self.data[start : start + n])

    def scalar(self, fmt: str, what: str):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size, what))[0]

    def u32(self, what: str) -> int:
        return self.scalar("<I", what)

    def u64(self, what: str) -> int:
        return self.scalar("<Q", what)

    def string(self, what: str) -> str:
        length = self.u64(f"{what} 的长度")
        if length > _MAX_STRING_BYTES:
            raise GGUFError(f"{what} 声称有 {length} 字节，超过上限 {_MAX_STRING_BYTES}")
        raw = self.take(length, what)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFError(f"{what} 不是合法 UTF-8：{exc}") from exc

    def value(self, value_type: int, what: str, depth: int = 0):
        if value_type == _VALUE_STRING:
            return self.string(what)
        if value_type == _VALUE_ARRAY:
            if depth >= 4:
                raise GGUFError(f"{what} 的数组嵌套超过 4 层：本实现不接受嵌套数组")
            element_type = self.u32(f"{what} 的元素类型")
            count = self.u64(f"{what} 的元素数")
            if element_type == _VALUE_ARRAY:
                raise GGUFError(f"{what} 是二维数组：GGUF 的元数据数组只允许一维")
            if count > _MAX_ARRAY_ELEMENTS:
                raise GGUFError(f"{what} 声称有 {count} 个元素，超过上限 {_MAX_ARRAY_ELEMENTS}")
            if element_type in _VALUE_TYPES:
                size = _VALUE_TYPES[element_type][2]
                if count * size > self.remaining:
                    raise GGUFError(
                        f"{what} 需要 {count}×{size} 字节，越过文件末尾"
                    )
            elif element_type != _VALUE_STRING:
                raise GGUFError(f"{what} 的元素类型 {element_type} 不支持")
            return [self.value(element_type, f"{what}[{i}]", depth + 1) for i in range(count)]
        spec = _VALUE_TYPES.get(value_type)
        if spec is None:
            raise GGUFError(f"{what} 的元数据值类型 {value_type} 不受支持")
        raw = self.scalar(spec[1], what)
        return bool(raw) if spec[0] == "BOOL" else raw


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class GGUFTensorInfo:
    """一个张量的头信息；``shape`` 已换成 numpy 的维序（最内层在最后）。"""

    name: str
    dims: Tuple[int, ...]
    shape: Tuple[int, ...]
    type_name: str
    type_id: int
    offset: int
    n_elements: int
    n_bytes: int


@dataclass
class GGUFFile:
    """解析好的 GGUF 文件；``tensor()`` 按需解码，不预先展开整份权重。"""

    path: Optional[str]
    version: int
    metadata: Dict[str, object]
    tensors: Dict[str, GGUFTensorInfo]
    alignment: int
    data_offset: int
    file_size: int
    _buffer: Union[bytes, mmap.mmap] = field(repr=False, default=b"")
    _closed: bool = field(repr=False, default=False)

    def __len__(self) -> int:
        return len(self.tensors)

    def __contains__(self, name: object) -> bool:
        return name in self.tensors

    def __enter__(self) -> "GGUFFile":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if isinstance(self._buffer, mmap.mmap):
            self._buffer.close()
        self._buffer = b""

    def tensor_info(self, name: str) -> GGUFTensorInfo:
        info = self.tensors.get(name)
        if info is None:
            raise GGUFError(f"文件里没有张量 {name!r}（共有 {len(self.tensors)} 个）")
        return info

    def tensor(self, name: str) -> np.ndarray:
        """解码一个张量。

        量化类型 / F16 / BF16 统一返回 float32；I8 / I16 / I32 / I64 与 F64
        保持原生 dtype。返回的是新数组，与文件缓冲区不共享内存。
        """
        if self._closed:
            raise GGUFError("GGUFFile 已关闭，不能再读张量")
        info = self.tensor_info(name)
        start = self.data_offset + info.offset
        end = start + info.n_bytes
        raw = self._buffer[start:end]
        if len(raw) != info.n_bytes:  # 解析期已校验，这里只防缓冲区被提前释放
            raise GGUFError(
                f"张量 {name!r} 需要 {info.n_bytes} 字节，实际只取到 {len(raw)} 字节"
            )
        return _decode_tensor(info, bytes(raw))

    def names(self) -> List[str]:
        return list(self.tensors)


def _decode_tensor(info: GGUFTensorInfo, raw: bytes) -> np.ndarray:
    name = info.type_name
    block_size = GGML_TYPES[name][1]
    count = info.n_elements // block_size
    if name == "F32":
        array = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif name == "F16":
        array = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif name == "BF16":
        # bf16 就是 f32 的高 16 位：左移 16 位后按 f32 位模式解释，是精确的。
        wide = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        array = wide.view(np.float32)
    elif name == "F64":
        return np.frombuffer(raw, dtype="<f8").astype(np.float64).reshape(info.shape)
    elif name == "I8":
        array = np.frombuffer(raw, dtype="i1")
    elif name == "I16":
        array = np.frombuffer(raw, dtype="<i2")
    elif name == "I32":
        array = np.frombuffer(raw, dtype="<i4")
    elif name == "I64":
        array = np.frombuffer(raw, dtype="<i8")
    else:
        dequant = _DEQUANT.get(name)
        if dequant is None:  # 解析期已拒绝，这里防御性兜底
            raise GGUFError(f"张量类型 {name} 没有解码器")
        array = dequant(raw, count)
    if array.size != info.n_elements:
        raise GGUFError(
            f"张量 {info.name!r} 解码出 {array.size} 个元素，头部声明 {info.n_elements} 个"
        )
    return array.reshape(info.shape)


def read_gguf(source: Union[str, os.PathLike, bytes, bytearray]) -> GGUFFile:
    """读一个 GGUF 文件（路径或内存字节）。

    路径用 ``mmap`` 打开，``tensor()`` 按需解码，不把整份权重读进内存；用完
    调 ``close()``，或写成 ``with read_gguf(path) as f``。
    """
    if isinstance(source, (bytes, bytearray)):
        buffer: Union[bytes, mmap.mmap] = bytes(source)
        path = None
    else:
        path = os.fspath(source)
        try:
            handle = open(path, "rb")
        except OSError as exc:
            raise GGUFError(f"打不开 GGUF 文件 {path!r}：{exc}") from exc
        try:
            size = os.fstat(handle.fileno()).st_size
            if size < 24:
                raise GGUFError(f"文件 {path!r} 只有 {size} 字节，连 GGUF 头都放不下")
            buffer = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        except OSError as exc:
            raise GGUFError(f"映射 GGUF 文件 {path!r} 失败：{exc}") from exc
        finally:
            handle.close()
    size = len(buffer)

    reader = _Reader(buffer, size)
    magic = reader.u32("magic")
    if magic != _MAGIC:
        raise GGUFError(f"不是 GGUF 文件：magic=0x{magic:08X}，期望 0x{_MAGIC:08X}")
    version = reader.u32("version")
    if version not in _SUPPORTED_VERSIONS:
        raise GGUFError(f"GGUF 版本 {version} 不受支持：只读 v2 / v3")
    tensor_count = reader.u64("tensor_count")
    kv_count = reader.u64("metadata_kv_count")
    if tensor_count > _MAX_TENSORS:
        raise GGUFError(f"tensor_count={tensor_count} 超过上限 {_MAX_TENSORS}")
    if kv_count > _MAX_KV:
        raise GGUFError(f"metadata_kv_count={kv_count} 超过上限 {_MAX_KV}")
    # 每条 KV 至少 8 字节 key 长度 + 4 字节类型；每个张量头至少 24 字节。
    if kv_count * 12 > reader.remaining:
        raise GGUFError(
            f"metadata_kv_count={kv_count} 与剩余 {reader.remaining} 字节对不上"
        )

    metadata: Dict[str, object] = {}
    for _ in range(kv_count):
        key = reader.string("metadata key")
        if key in metadata:
            raise GGUFError(f"metadata key {key!r} 重复出现")
        value_type = reader.u32(f"metadata[{key!r}] 的类型")
        metadata[key] = reader.value(value_type, f"metadata[{key!r}]")

    alignment = 32
    raw_alignment = metadata.get("general.alignment")
    if raw_alignment is not None:
        if not isinstance(raw_alignment, int) or raw_alignment <= 0:
            raise GGUFError(f"general.alignment={raw_alignment!r} 必须是正整数")
        if raw_alignment & (raw_alignment - 1):
            raise GGUFError(f"general.alignment={raw_alignment} 不是 2 的幂")
        alignment = raw_alignment

    infos: Dict[str, GGUFTensorInfo] = {}
    if tensor_count * 24 > reader.remaining:
        raise GGUFError(f"tensor_count={tensor_count} 与剩余 {reader.remaining} 字节对不上")
    for index in range(tensor_count):
        try:
            name = reader.string(f"tensor[{index}] 的名字")
            if name in infos:
                raise GGUFError(f"张量名 {name!r} 重复")
            n_dims = reader.u32(f"tensor[{name!r}] 的维数")
            if not 1 <= n_dims <= 4:
                raise GGUFError(f"张量 {name!r} 的维数 {n_dims} 不在 1..4：ggml 最多四维")
            dims = tuple(reader.u64(f"tensor[{name!r}].ne[{d}]") for d in range(n_dims))
            if any(d == 0 for d in dims):
                raise GGUFError(f"张量 {name!r} 的维度里含 0：{dims}")
            type_id = reader.u32(f"tensor[{name!r}] 的类型")
            type_name = _BY_ID.get(type_id)
            if type_name is None:
                raise GGUFError(
                    f"张量 {name!r} 用了类型 id={type_id}：IQ 系大码本 / "
                    "分块向量布局本实现不解码（TQ1_0 / TQ2_0 / IQ4_NL 已支持），"
                    "拒绝而不是猜"
                )
            offset = reader.u64(f"tensor[{name!r}] 的偏移")
        except GGUFError as exc:
            # GGUF 没有张量表长度字段，tensor_count 说谎时只能在解析途中发现。
            # 这里补上"第几个、声明了几个"，否则现场只看到一条莫名其妙的维度错误。
            raise GGUFError(
                f"第 {index + 1} 个张量信息解析失败（头里声明 {tensor_count} 个，"
                f"与文件内容对不上）：{exc}"
            ) from exc
        n_elements = 1
        for d in dims:
            n_elements *= d
        block_size, block_bytes = GGML_TYPES[type_name][1], GGML_TYPES[type_name][2]
        if n_elements % block_size != 0:
            raise GGUFError(
                f"张量 {name!r} 有 {n_elements} 个元素，不是 {type_name} 块大小 "
                f"{block_size} 的整数倍"
            )
        n_bytes = n_elements // block_size * block_bytes
        if offset % alignment != 0:
            raise GGUFError(
                f"张量 {name!r} 的偏移 {offset} 没有按 alignment={alignment} 对齐"
            )
        infos[name] = GGUFTensorInfo(
            name=name,
            dims=dims,
            shape=tuple(reversed(dims)),
            type_name=type_name,
            type_id=type_id,
            offset=offset,
            n_elements=n_elements,
            n_bytes=n_bytes,
        )

    data_offset = _align_up(reader.pos, alignment)
    if data_offset > size:
        raise GGUFError(f"数据区起点 {data_offset} 越过文件末尾 {size}")
    for info in infos.values():
        end = data_offset + info.offset + info.n_bytes
        if end > size:
            raise GGUFError(
                f"张量 {info.name!r} 的数据 [ {data_offset + info.offset}, {end} ) "
                f"越过文件末尾 {size}"
            )

    return GGUFFile(
        path=path,
        version=version,
        metadata=metadata,
        tensors=infos,
        alignment=alignment,
        data_offset=data_offset,
        file_size=size,
        _buffer=buffer,
    )


# ---------------------------------------------------------------------------
# 写入：F32 / F16 无损，Q8_0 / Q4_0 量化
# ---------------------------------------------------------------------------

_METADATA_UINT32 = 4
_METADATA_INT32 = 5
_METADATA_FLOAT32 = 6
_METADATA_BOOL = 7
_METADATA_STRING = 8
_METADATA_ARRAY = 9

#: 能写出来的类型。K-quant 全覆盖；TQ / IQ 的编码器（码本、定点编码）没有
#: 可靠实现，不写。
_WRITABLE_TYPES = (
    "F32",
    "F16",
    "Q8_0",
    "Q4_0",
    "Q6_K",
    "Q4_K",
    "Q5_K",
    "Q2_K",
    "Q3_K",
    "TQ1_0",
    "TQ2_0",
    "IQ4_NL",
    "Q5_0",
    "Q5_1",
    "Q8_1",
    "Q8_K",
)


def _encode_string(text: str) -> bytes:
    raw = str(text).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _metadata_bytes(key: str, value: object) -> bytes:
    prefix = _encode_string(key)
    if isinstance(value, bool):
        return prefix + struct.pack("<IB", _METADATA_BOOL, 1 if value else 0)
    if isinstance(value, int):
        if 0 <= value < 2**32:
            return prefix + struct.pack("<II", _METADATA_UINT32, value)
        if -(2**31) <= value < 0:
            return prefix + struct.pack("<Ii", _METADATA_INT32, value)
        raise ValueError(f"metadata {key!r} 的整数 {value} 超出 i32/u32 范围")
    if isinstance(value, float):
        return prefix + struct.pack("<If", _METADATA_FLOAT32, value)
    if isinstance(value, str):
        return prefix + struct.pack("<I", _METADATA_STRING) + _encode_string(value)
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"metadata {key!r} 的数组不能为空：推不出元素类型")
        if all(isinstance(item, str) for item in value):
            element = _METADATA_STRING
            body = b"".join(_encode_string(item) for item in value)
        elif all(isinstance(item, int) and not isinstance(item, bool) for item in value):
            element = _METADATA_UINT32
            body = b"".join(struct.pack("<I", int(item)) for item in value)
        else:
            raise TypeError(f"metadata {key!r} 的数组元素只能是 str 或 int")
        return (
            prefix
            + struct.pack("<IIQ", _METADATA_ARRAY, element, len(value))
            + body
        )
    raise TypeError(f"metadata {key!r} 的类型 {type(value).__name__} 不支持写入")


def _quantize_q8_0(value: np.ndarray) -> bytes:
    """每 32 个元素一块：``d = amax/127``（f16），码点 ``round(x/d)`` 夹到 ±127。"""
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_0 需要 32 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    scale = np.where(d.astype(np.float32) > 0.0, d.astype(np.float32), 1.0)
    codes = np.clip(np.round(blocks / scale[:, None]), -127, 127).astype(np.int8)
    out = np.zeros(blocks.shape[0], dtype=_BLOCK_DTYPE["Q8_0"])
    out["d"] = d
    out["qs"] = codes
    return out.tobytes()


def _quantize_q4_0(value: np.ndarray) -> bytes:
    """每 32 个元素一块：``d = amax/7``（f16），码点 ``round(x/d)+8`` 夹到 0..15。

    前 16 个码点放低半字节、后 16 个放高半字节——与解码侧的读法一致。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 32 != 0:
        raise ValueError(f"Q4_0 需要 32 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = amax / 7.0
    d16 = d.astype(np.float16)
    scale = np.where(d > 0.0, d, 1.0)
    codes = np.clip(np.round(blocks / scale[:, None]) + 8, 0, 15).astype(np.uint8)
    out = np.zeros(blocks.shape[0], dtype=_BLOCK_DTYPE["Q4_0"])
    out["d"] = d16
    out["qs"] = codes[:, :16] | (codes[:, 16:] << 4)
    return out.tobytes()


def _quantize_q6_k(value: np.ndarray) -> bytes:
    """Q6_K 编码：256 元素一块，16 个 16 元素子块各一个 int8 缩放 + 一个 f16 全局 d。

    码点 ``q = round(x / (d·sc)) + 32`` 夹到 0..63；``d`` 取"最大子块步长 / 127"，
    保证子块缩放落在 int8 内。布局与 :func:`_dq_q6_k` 逐字节对应：每个半块
    128 元素里，段 0/1 的低 4 位占 ``ql`` 前 32 字节、段 2/3 占后 32 字节，
    高 2 位按段号压在 ``qh`` 的 0/2/4/6 位。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 256 != 0:
        raise ValueError(f"Q6_K 需要 256 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 256)
    n_blocks = blocks.shape[0]
    sub = blocks.reshape(n_blocks, 16, 16)
    sub_amax = np.max(np.abs(sub), axis=2)
    scales_f = sub_amax / 31.0
    max_scale = np.max(scales_f, axis=1)
    d = np.where(max_scale > 0.0, max_scale / 127.0, 0.0)
    d16 = d.astype(np.float16)
    d32 = d16.astype(np.float32)
    safe = np.where(d32 > 0.0, d32, 1.0)
    scales = np.clip(np.round(scales_f / safe[:, None]), 1, 127).astype(np.int8)
    codes = np.clip(
        np.round(sub / (safe[:, None, None] * scales[:, :, None])) + 32, 0, 63
    ).astype(np.uint8)
    q = codes.reshape(n_blocks, 256)

    ql = np.zeros((n_blocks, 128), dtype=np.uint8)
    qh = np.zeros((n_blocks, 64), dtype=np.uint8)
    for half in range(2):
        part = q[:, half * 128 : (half + 1) * 128]
        s0 = part[:, 0:32]
        s1 = part[:, 32:64]
        s2 = part[:, 64:96]
        s3 = part[:, 96:128]
        ql[:, half * 64 : half * 64 + 32] = (s0 & 0xF) | ((s2 & 0xF) << 4)
        ql[:, half * 64 + 32 : (half + 1) * 64] = (s1 & 0xF) | ((s3 & 0xF) << 4)
        qh[:, half * 32 : (half + 1) * 32] = (
            ((s0 >> 4) & 3)
            | (((s1 >> 4) & 3) << 2)
            | (((s2 >> 4) & 3) << 4)
            | (((s3 >> 4) & 3) << 6)
        )
    out = np.zeros(n_blocks, dtype=_BLOCK_DTYPE["Q6_K"])
    out["ql"] = ql
    out["qh"] = qh
    out["scales"] = scales
    out["d"] = d16
    return out.tobytes()


def _quantize_q4_k(value: np.ndarray) -> bytes:
    """Q4_K 编码：256 元素一块，8 个 32 元素子块各一个 6 bit 缩放与最小值。

    选 ``dmin = max(-min_i)/63``、``d = max((max_i + |min_i|·dmin)/(15·63))``，
    保证每个子块的缩放落在 6 bit 内；码点
    ``q = round((x + |min_i|·dmin) / (sc_i·d))`` 夹到 0..15。12 字节的
    ``scales`` 是 ``_k4_scale_min`` 的逆，``qs`` 每 32 字节组里低半字节放前
    32 个、高半字节放后 32 个元素——与 :func:`_dq_q4_k` 的 transpose 对应。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 256 != 0:
        raise ValueError(f"Q4_K 需要 256 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 256)
    n_blocks = blocks.shape[0]
    sub = blocks.reshape(n_blocks, 8, 32)
    amax = np.max(sub, axis=2)
    amin = np.min(sub, axis=2)
    neg = np.maximum(-amin, 0.0)
    dmin = np.max(neg, axis=1) / 63.0
    # 值域宽度 = amax - amin；q=0 落在 -mn·dmin ≈ amin、q=15 落在 amax。
    span = amax + neg
    d = np.max(span / (15.0 * 63.0), axis=1)
    d16 = d.astype(np.float16)
    dmin16 = dmin.astype(np.float16)
    d32 = d16.astype(np.float32)
    dmin32 = dmin16.astype(np.float32)
    safe_d = np.where(d32 > 0.0, d32, 1.0)
    safe_dmin = np.where(dmin32 > 0.0, dmin32, 1.0)
    sc = np.clip(
        np.round(span / (safe_d[:, None] * 15.0)), 1, 63
    ).astype(np.int32)
    mn = np.clip(np.round(neg / safe_dmin[:, None]), 0, 63).astype(np.int32)
    codes = np.clip(
        np.round(
            (sub + mn[:, :, None] * dmin32[:, None, None])
            / (safe_d[:, None, None] * sc[:, :, None])
        ),
        0,
        15,
    ).astype(np.uint8)
    q = codes.reshape(n_blocks, 256)

    qs = np.zeros((n_blocks, 128), dtype=np.uint8)
    for group in range(4):
        low = q[:, group * 64 : group * 64 + 32]
        high = q[:, group * 64 + 32 : group * 64 + 64]
        qs[:, group * 32 : (group + 1) * 32] = low | (high << 4)

    scales = np.zeros((n_blocks, 12), dtype=np.uint8)
    scales[:, 0:4] = (sc[:, 0:4] & 63).astype(np.uint8)
    scales[:, 4:8] = (mn[:, 0:4] & 63).astype(np.uint8)
    scales[:, 8:12] = ((sc[:, 4:8] & 0xF) | ((mn[:, 4:8] & 0xF) << 4)).astype(
        np.uint8
    )
    scales[:, 0:4] |= (((sc[:, 4:8] >> 4) & 3) << 6).astype(np.uint8)
    scales[:, 4:8] |= (((mn[:, 4:8] >> 4) & 3) << 6).astype(np.uint8)

    out = np.zeros(n_blocks, dtype=_BLOCK_DTYPE["Q4_K"])
    out["d"] = d16
    out["dmin"] = dmin16
    out["scales"] = scales
    out["qs"] = qs
    return out.tobytes()


def _quantize_q5_k(value: np.ndarray) -> bytes:
    """Q5_K 编码：Q4_K 的块结构 + 一位 ``qh``，码点范围 0..31。

    ``d = max(span)/(31·63)``（5 bit 码点），``qh`` 的第 ``j`` 字节按
    ``bit 2g / 2g+1`` 存组 ``g`` 低/高半字节元素的第 5 位——与
    :func:`_dq_q5_k` 的逐字节对应。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 256 != 0:
        raise ValueError(f"Q5_K 需要 256 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 256)
    n_blocks = blocks.shape[0]
    sub = blocks.reshape(n_blocks, 8, 32)
    amax = np.max(sub, axis=2)
    amin = np.min(sub, axis=2)
    neg = np.maximum(-amin, 0.0)
    dmin = np.max(neg, axis=1) / 63.0
    span = amax + neg
    d = np.max(span / (31.0 * 63.0), axis=1)
    d16 = d.astype(np.float16)
    dmin16 = dmin.astype(np.float16)
    d32 = d16.astype(np.float32)
    dmin32 = dmin16.astype(np.float32)
    safe_d = np.where(d32 > 0.0, d32, 1.0)
    safe_dmin = np.where(dmin32 > 0.0, dmin32, 1.0)
    sc = np.clip(
        np.round(span / (safe_d[:, None] * 31.0)), 1, 63
    ).astype(np.int32)
    mn = np.clip(np.round(neg / safe_dmin[:, None]), 0, 63).astype(np.int32)
    codes = np.clip(
        np.round(
            (sub + mn[:, :, None] * dmin32[:, None, None])
            / (safe_d[:, None, None] * sc[:, :, None])
        ),
        0,
        31,
    ).astype(np.uint8)
    q = codes.reshape(n_blocks, 256)

    qs = np.zeros((n_blocks, 128), dtype=np.uint8)
    qh = np.zeros((n_blocks, 32), dtype=np.uint8)
    for group in range(4):
        # Q5_K 的 low/high 在 64 元素组内是**交错**的（解码侧 stack 后 reshape），
        # 与 Q4_K 的"前 32 / 后 32"分段不同。
        piece = q[:, group * 64 : (group + 1) * 64]
        low = piece[:, 0::2]
        high = piece[:, 1::2]
        qs[:, group * 32 : (group + 1) * 32] = (low & 0xF) | ((high & 0xF) << 4)
        qh |= (((low >> 4) & 1) << (2 * group)).astype(np.uint8)
        qh |= (((high >> 4) & 1) << (2 * group + 1)).astype(np.uint8)

    scales = np.zeros((n_blocks, 12), dtype=np.uint8)
    scales[:, 0:4] = (sc[:, 0:4] & 63).astype(np.uint8)
    scales[:, 4:8] = (mn[:, 0:4] & 63).astype(np.uint8)
    scales[:, 8:12] = ((sc[:, 4:8] & 0xF) | ((mn[:, 4:8] & 0xF) << 4)).astype(
        np.uint8
    )
    scales[:, 0:4] |= (((sc[:, 4:8] >> 4) & 3) << 6).astype(np.uint8)
    scales[:, 4:8] |= (((mn[:, 4:8] >> 4) & 3) << 6).astype(np.uint8)

    out = np.zeros(n_blocks, dtype=_BLOCK_DTYPE["Q5_K"])
    out["d"] = d16
    out["dmin"] = dmin16
    out["scales"] = scales
    out["qh"] = qh
    out["qs"] = qs
    return out.tobytes()


def _split_k_subblocks(blocks: np.ndarray) -> np.ndarray:
    """把 256 元素块切成解码顺序的 16 个 16 元素子块。

    索引 ``n*8 + 2j`` 是半块 ``n``、组 ``j`` 的低半，``+1`` 是高半——与
    ``_dq_q2_k`` / ``_dq_q3_k`` 的 ``base`` / ``sc`` 索引一一对应。
    """
    count = blocks.shape[0]
    out = np.empty((count, 16, 16), dtype=blocks.dtype)
    for half in range(2):
        for group in range(4):
            base = half * 128 + group * 32
            out[:, half * 8 + 2 * group] = blocks[:, base : base + 16]
            out[:, half * 8 + 2 * group + 1] = blocks[:, base + 16 : base + 32]
    return out


def _pack_q3_scales(values: np.ndarray) -> np.ndarray:
    """把 16 个 6 bit 值打包成 Q3_K 的 12 字节（``_q3_scales`` 的逆）。"""
    count = values.shape[0]
    packed = values.reshape(count, 4, 4).astype(np.uint8)
    aux = np.zeros((count, 3, 4), dtype=np.uint8)
    for k in range(4):
        a0 = packed[:, 0, k]
        a1 = packed[:, 1, k]
        a2 = packed[:, 2, k]
        a3 = packed[:, 3, k]
        aux[:, 0, k] = (a0 & 0xF) | ((a2 & 0xF) << 4)
        aux[:, 1, k] = (a1 & 0xF) | ((a3 & 0xF) << 4)
        aux[:, 2, k] = (
            ((a0 >> 4) & 3)
            | (((a1 >> 4) & 3) << 2)
            | (((a2 >> 4) & 3) << 4)
            | (((a3 >> 4) & 3) << 6)
        )
    return aux.reshape(count, 12)


def _quantize_q2_k(value: np.ndarray) -> bytes:
    """Q2_K 编码：16 个 16 元素子块，各一个 4 bit 缩放与 4 bit 最小值。

    子块值域 ``span = amax - amin``，``scale = span/3``、``min = -amin``；
    ``d = max(scale)/15``、``dmin = max(min)/15``，码点
    ``q = round((x + min·dmin)/(scale·d))`` 夹到 0..3。``qs`` 每字节 4 个
    2 bit 码，按解码侧的 ``shift = 2j`` 位平面铺。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 256 != 0:
        raise ValueError(f"Q2_K 需要 256 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 256)
    count = blocks.shape[0]
    subs = _split_k_subblocks(blocks)
    amax = np.max(subs, axis=2)
    amin = np.min(subs, axis=2)
    span = amax - amin
    scale_f = span / 3.0
    min_f = -amin
    d = np.max(scale_f, axis=1) / 15.0
    dmin = np.max(min_f, axis=1) / 15.0
    d16 = d.astype(np.float16)
    dmin16 = dmin.astype(np.float16)
    d32 = d16.astype(np.float32)
    dmin32 = dmin16.astype(np.float32)
    safe_d = np.where(d32 > 0.0, d32, 1.0)
    safe_dmin = np.where(dmin32 > 0.0, dmin32, 1.0)
    sc = np.clip(np.round(scale_f / safe_d[:, None]), 0, 15).astype(np.int32)
    mn = np.clip(np.round(min_f / safe_dmin[:, None]), 0, 15).astype(np.int32)
    codes = np.clip(
        np.round(
            (subs + mn[:, :, None] * dmin32[:, None, None])
            / (safe_d[:, None, None] * np.maximum(sc, 1)[:, :, None])
        ),
        0,
        3,
    ).astype(np.uint8)
    qs = np.zeros((count, 64), dtype=np.uint8)
    for half in range(2):
        for group in range(4):
            shift = 2 * group
            lo = codes[:, half * 8 + 2 * group]
            hi = codes[:, half * 8 + 2 * group + 1]
            qs[:, half * 32 : half * 32 + 16] |= lo << shift
            qs[:, half * 32 + 16 : half * 32 + 32] |= hi << shift
    scales = ((sc & 0xF) | ((mn & 0xF) << 4)).astype(np.uint8)
    out = np.zeros(count, dtype=_BLOCK_DTYPE["Q2_K"])
    out["scales"] = scales
    out["qs"] = qs
    out["d"] = d16
    out["dmin"] = dmin16
    return out.tobytes()


def _quantize_q3_k(value: np.ndarray) -> bytes:
    """Q3_K 编码：16 个 16 元素子块，3 bit 有符号码（-4..3）+ 6 bit 缩放。

    ``scale = max|x| / 4``、``d = max(scale)/31``，``sc = round(scale/d) + 32``
    （解码侧减回 32）；码点 ``q = round(x/(scale·d))`` 夹到 -4..3，2 bit 码存
    ``q``（负数 +4），``hmask`` 的位标记"非负"——解码侧不加 4。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 256 != 0:
        raise ValueError(f"Q3_K 需要 256 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 256)
    count = blocks.shape[0]
    subs = _split_k_subblocks(blocks)
    pos = np.max(np.maximum(subs, 0.0), axis=2)
    neg = np.max(np.maximum(-subs, 0.0), axis=2)
    # 码是非对称的 -4..3：正侧只能到 3，负侧到 -4，两步长取大者。
    scale_f = np.maximum(pos / 3.0, neg / 4.0)
    d = np.max(scale_f, axis=1) / 31.0
    d16 = d.astype(np.float16)
    d32 = d16.astype(np.float32)
    safe_d = np.where(d32 > 0.0, d32, 1.0)
    sc6 = np.clip(np.round(scale_f / safe_d[:, None]) + 32, 32, 63).astype(np.int32)
    safe_sc = np.maximum(sc6 - 32, 1)
    codes = np.clip(
        np.round(subs / (safe_d[:, None, None] * safe_sc[:, :, None])), -4, 3
    ).astype(np.int32)
    qs = np.zeros((count, 64), dtype=np.uint8)
    hm = np.zeros((count, 32), dtype=np.uint8)
    for half in range(2):
        for group in range(4):
            shift = 2 * group
            mask = 1 << (4 * half + group)
            lo = codes[:, half * 8 + 2 * group]
            hi = codes[:, half * 8 + 2 * group + 1]
            qs[:, half * 32 : half * 32 + 16] |= ((lo + 4) & 3).astype(np.uint8) << shift
            qs[:, half * 32 + 16 : half * 32 + 32] |= (
                (hi + 4) & 3
            ).astype(np.uint8) << shift
            hm[:, :16] |= ((lo >= 0).astype(np.uint8) * mask)
            hm[:, 16:] |= ((hi >= 0).astype(np.uint8) * mask)
    scales = _pack_q3_scales(sc6)
    out = np.zeros(count, dtype=_BLOCK_DTYPE["Q3_K"])
    out["hmask"] = hm
    out["qs"] = qs
    out["scales"] = scales
    out["d"] = d16
    return out.tobytes()


def _quantize_tq2_0(value: np.ndarray) -> bytes:
    """TQ2_0 编码：256 个三值/块，``w = d*(code-1)``，``d = max|x|``。

    码点是 digit-major：``qs`` 的字节 ``m`` 的 digit ``l`` 对应元素
    ``128·g + 32·l + m``（``g = m//32``）。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 256 != 0:
        raise ValueError(f"TQ2_0 需要 256 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 256)
    count = blocks.shape[0]
    d = np.max(np.abs(blocks), axis=1)
    d16 = d.astype(np.float16)
    d32 = d16.astype(np.float32)
    safe = np.where(d32 > 0.0, d32, 1.0)
    codes = np.clip(np.round(blocks / safe[:, None]) + 1, 0, 2).astype(np.uint8)
    grid = codes.reshape(count, 2, 4, 32)
    qs = np.zeros((count, 64), dtype=np.uint8)
    for digit in range(4):
        qs[:, :32] |= grid[:, 0, digit, :] << (2 * digit)
        qs[:, 32:] |= grid[:, 1, digit, :] << (2 * digit)
    out = np.zeros(count, dtype=_BLOCK_DTYPE["TQ2_0"])
    out["qs"] = qs
    out["d"] = d16
    return out.tobytes()


def _encode_tq1_byte(vals: np.ndarray, digits: int) -> np.ndarray:
    """把 ``digits`` 个 trit 打包成一个 TQ1_0 字节（定点 base-3 的正向）。"""
    q = np.zeros(vals[0].shape, dtype=np.int64)
    for value in vals:
        q = q * 3 + (value + 1)
    if digits == 4:
        q = q * 3  # qh 的 4 个 digit 整体左移一位
    return ((q * 256 + 242) // 243).astype(np.uint8)


def _quantize_tq1_0(value: np.ndarray) -> bytes:
    """TQ1_0 编码：256 个三值/块，``qs[48] + qh[4] + f16 d``。

    布局与 :func:`_dq_tq1_0` 的 digit-major 对应：``qs`` 前 32 字节每字节 5 个
    trit（元素 ``digit·32 + m``），后 16 字节每字节 5 个（``160 + digit·16 + m``），
    ``qh`` 每字节 4 个（``240 + digit·4 + m``）。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 256 != 0:
        raise ValueError(f"TQ1_0 需要 256 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 256)
    count = blocks.shape[0]
    d = np.max(np.abs(blocks), axis=1)
    d16 = d.astype(np.float16)
    d32 = d16.astype(np.float32)
    safe = np.where(d32 > 0.0, d32, 1.0)
    trits = np.clip(np.round(blocks / safe[:, None]), -1, 1).astype(np.int64)
    qs = np.zeros((count, 48), dtype=np.uint8)
    for m in range(32):
        qs[:, m] = _encode_tq1_byte(
            [trits[:, digit * 32 + m] for digit in range(5)], 5
        )
    for m in range(16):
        qs[:, 32 + m] = _encode_tq1_byte(
            [trits[:, 160 + digit * 16 + m] for digit in range(5)], 5
        )
    qh = np.zeros((count, 4), dtype=np.uint8)
    for m in range(4):
        qh[:, m] = _encode_tq1_byte(
            [trits[:, 240 + digit * 4 + m] for digit in range(4)], 4
        )
    out = np.zeros(count, dtype=_BLOCK_DTYPE["TQ1_0"])
    out["qs"] = qs
    out["qh"] = qh
    out["d"] = d16
    return out.tobytes()


def _quantize_iq4_nl(value: np.ndarray) -> bytes:
    """IQ4_NL 编码：32 个元素/块，``w = d * kvalues[code]``。

    ``d = max|x| / 127``（码本最大绝对值），每个元素取码本里最近的项；字节
    ``j`` 的低半字节放元素 ``j``、高半字节放 ``j+16``，与 ``_dq_iq4_nl`` 同序。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 32 != 0:
        raise ValueError(f"IQ4_NL 需要 32 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 32)
    count = blocks.shape[0]
    d = np.max(np.abs(blocks), axis=1) / float(np.max(np.abs(_IQ4NL)))
    d16 = d.astype(np.float16)
    d32 = d16.astype(np.float32)
    safe = np.where(d32 > 0.0, d32, 1.0)
    scaled = blocks / safe[:, None]
    diff = np.abs(scaled[:, :, None] - _IQ4NL[None, None, :])
    codes = np.argmin(diff, axis=2).astype(np.uint8)
    qs = codes[:, :16] | (codes[:, 16:] << 4)
    out = np.zeros(count, dtype=_BLOCK_DTYPE["IQ4_NL"])
    out["d"] = d16
    out["qs"] = qs
    return out.tobytes()


def _pack_q5_bits(codes: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """Q5_0 / Q5_1 的 5 bit 码 → ``(qs[16], qh[4])``。

    ``qs`` 低半字节放元素 0..15 的低 4 位、高半字节放 16..31；``qh`` 的
    uint32 bit ``j`` 是元素 ``j`` 的第 5 位（j=0..31）。
    """
    count = codes.shape[0]
    qs = ((codes[:, :16] & 0xF) | ((codes[:, 16:] & 0xF) << 4)).astype(np.uint8)
    word = np.zeros(count, dtype=np.uint32)
    for j in range(32):
        word |= ((codes[:, j] >> 4) & 1).astype(np.uint32) << j
    qh = np.stack(
        [((word >> (8 * k)) & 0xFF) for k in range(4)], axis=1
    ).astype(np.uint8)
    return qs, qh


def _quantize_q5_0(value: np.ndarray) -> bytes:
    """Q5_0 编码：32 元素/块，``w = (q-16)*d``，``d = max|x|/16``。"""
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 32 != 0:
        raise ValueError(f"Q5_0 需要 32 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 32)
    count = blocks.shape[0]
    d = np.max(np.abs(blocks), axis=1) / 16.0
    d16 = d.astype(np.float16)
    d32 = d16.astype(np.float32)
    safe = np.where(d32 > 0.0, d32, 1.0)
    codes = np.clip(np.round(blocks / safe[:, None]) + 16, 0, 31).astype(np.int32)
    qs, qh = _pack_q5_bits(codes)
    out = np.zeros(count, dtype=_BLOCK_DTYPE["Q5_0"])
    out["d"] = d16
    out["qh"] = qh
    out["qs"] = qs
    return out.tobytes()


def _quantize_q5_1(value: np.ndarray) -> bytes:
    """Q5_1 编码：32 元素/块，``w = q*d + m``，``d = (max-min)/31``、``m = min``。"""
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 32 != 0:
        raise ValueError(f"Q5_1 需要 32 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 32)
    count = blocks.shape[0]
    lo = np.min(blocks, axis=1)
    hi = np.max(blocks, axis=1)
    d = (hi - lo) / 31.0
    d16 = d.astype(np.float16)
    m16 = lo.astype(np.float16)
    d32 = d16.astype(np.float32)
    m32 = m16.astype(np.float32)
    safe = np.where(d32 > 0.0, d32, 1.0)
    codes = np.clip(
        np.round((blocks - m32[:, None]) / safe[:, None]), 0, 31
    ).astype(np.int32)
    qs, qh = _pack_q5_bits(codes)
    out = np.zeros(count, dtype=_BLOCK_DTYPE["Q5_1"])
    out["d"] = d16
    out["m"] = m16
    out["qh"] = qh
    out["qs"] = qs
    return out.tobytes()


def _quantize_q8_1(value: np.ndarray) -> bytes:
    """Q8_1 编码：与 Q8_0 同一套码点，``s`` 字段写 0（解码侧不参与）。"""
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_1 需要 32 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 32)
    count = blocks.shape[0]
    d = np.max(np.abs(blocks), axis=1) / 127.0
    d16 = d.astype(np.float16)
    d32 = d16.astype(np.float32)
    safe = np.where(d32 > 0.0, d32, 1.0)
    codes = np.clip(np.round(blocks / safe[:, None]), -127, 127).astype(np.int8)
    out = np.zeros(count, dtype=_BLOCK_DTYPE["Q8_1"])
    out["d"] = d16
    out["s"] = np.float16(0.0)
    out["qs"] = codes
    return out.tobytes()


def _quantize_q8_k(value: np.ndarray) -> bytes:
    """Q8_K 编码：256 元素/块，f32 缩放 + int8 码点 + 16 个 int16 子块和。

    ``d = max|x|/127``（f32，不像其它块是 f16）；``bsums`` 是每 16 个码点的和，
    解码不用、但 llama.cpp 的量化器会填，这里照填以保持文件自洽。
    """
    flat = np.asarray(value, dtype=np.float32).ravel()
    if flat.size % 256 != 0:
        raise ValueError(f"Q8_K 需要 256 的整数倍元素，收到 {flat.size}")
    blocks = flat.reshape(-1, 256)
    count = blocks.shape[0]
    d = np.max(np.abs(blocks), axis=1) / 127.0
    safe = np.where(d > 0.0, d, 1.0)
    codes = np.clip(np.round(blocks / safe[:, None]), -127, 127).astype(np.int8)
    bsums = codes.reshape(count, 16, 16).sum(axis=2).astype(np.int16)
    out = np.zeros(count, dtype=_BLOCK_DTYPE["Q8_K"])
    out["d"] = d.astype(np.float32)
    out["qs"] = codes
    out["bsums"] = bsums
    return out.tobytes()


class GGUFWriter:
    """按 GGUF v2/v3 拼文件。

    数据区按 ``alignment``（必须是 2 的幂，默认 32）对齐；``add_tensor`` 的
    ``quantize`` 不给时按 dtype 选 F32 / F16，给了 Q8_0 / Q4_0 就走量化编码。
    """

    def __init__(self, *, alignment: int = 32, version: int = 3) -> None:
        if version not in _SUPPORTED_VERSIONS:
            raise ValueError(f"只写 GGUF v2 / v3，得到 {version!r}")
        if isinstance(alignment, bool) or not isinstance(alignment, int):
            raise TypeError(f"alignment 必须是 int，得到 {alignment!r}")
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"alignment 必须是正的 2 的幂，得到 {alignment}")
        self.alignment = alignment
        self.version = version
        self._metadata: List[bytes] = []
        self._keys: set = set()
        self._tensors: List[Tuple[str, Tuple[int, ...], str, bytes]] = []
        self._names: set = set()

    def add_metadata(self, key: str, value: object) -> "GGUFWriter":
        if key in self._keys:
            raise KeyError(f"metadata key {key!r} 重复添加")
        self._keys.add(key)
        self._metadata.append(_metadata_bytes(key, value))
        return self

    def add_tensor(
        self, name: str, array: np.ndarray, *, quantize: Optional[str] = None
    ) -> "GGUFWriter":
        if name in self._names:
            raise KeyError(f"张量名 {name!r} 重复添加")
        value = np.asarray(array)
        if not 1 <= value.ndim <= 4:
            raise ValueError(f"张量 {name!r} 的维数 {value.ndim} 不在 1..4")
        if any(dim == 0 for dim in value.shape):
            raise ValueError(f"张量 {name!r} 的维度里含 0：{value.shape}")
        type_name = self._pick_type(name, value, quantize)
        data = self._encode(name, value, type_name)
        self._names.add(name)
        self._tensors.append((name, tuple(value.shape), type_name, data))
        return self

    @staticmethod
    def _pick_type(name, value, quantize):
        if quantize is not None:
            type_name = str(quantize).upper()
            if type_name not in _WRITABLE_TYPES:
                raise ValueError(
                    f"张量 {name!r} 的 quantize={quantize!r} 不支持；"
                    f"可写类型: {', '.join(_WRITABLE_TYPES)}"
                )
            return type_name
        if value.dtype == np.float32:
            return "F32"
        if value.dtype == np.float16:
            return "F16"
        raise TypeError(
            f"张量 {name!r} 的 dtype {value.dtype} 不能自动选类型："
            "请显式传 quantize 或先转成 f32 / f16"
        )

    @staticmethod
    def _encode(name, value, type_name):
        if type_name == "F32":
            return np.ascontiguousarray(value, dtype=np.float32).tobytes()
        if type_name == "F16":
            return np.ascontiguousarray(value, dtype=np.float16).tobytes()
        if type_name == "Q8_0":
            return _quantize_q8_0(value)
        if type_name == "Q4_0":
            return _quantize_q4_0(value)
        if type_name == "Q6_K":
            return _quantize_q6_k(value)
        if type_name == "Q4_K":
            return _quantize_q4_k(value)
        if type_name == "Q5_K":
            return _quantize_q5_k(value)
        if type_name == "Q2_K":
            return _quantize_q2_k(value)
        if type_name == "Q3_K":
            return _quantize_q3_k(value)
        if type_name == "TQ1_0":
            return _quantize_tq1_0(value)
        if type_name == "TQ2_0":
            return _quantize_tq2_0(value)
        if type_name == "IQ4_NL":
            return _quantize_iq4_nl(value)
        if type_name == "Q5_0":
            return _quantize_q5_0(value)
        if type_name == "Q5_1":
            return _quantize_q5_1(value)
        if type_name == "Q8_1":
            return _quantize_q8_1(value)
        if type_name == "Q8_K":
            return _quantize_q8_k(value)
        raise ValueError(f"张量 {name!r} 的类型 {type_name} 没有编码器")

    def tobytes(self) -> bytes:
        header = struct.pack(
            "<IIQQ", _MAGIC, self.version, len(self._tensors), len(self._metadata)
        )
        header += b"".join(self._metadata)
        infos = b""
        chunks: List[bytes] = []
        offset = 0
        for name, shape, type_name, data in self._tensors:
            type_id = GGML_TYPES[type_name][0]
            infos += _encode_string(name) + struct.pack("<I", len(shape))
            # ggml 的 dims 是 ne[0]（最内层）在前，numpy 的 shape 是最后一维最内层。
            for dim in reversed(shape):
                infos += struct.pack("<Q", dim)
            infos += struct.pack("<IQ", type_id, offset)
            chunk = data + b"\x00" * ((-len(data)) % self.alignment)
            chunks.append(chunk)
            offset += len(chunk)
        body = header + infos
        body += b"\x00" * ((-len(body)) % self.alignment)
        return body + b"".join(chunks)

    def write(self, path: Union[str, os.PathLike]) -> str:
        target = os.fspath(path)
        with open(target, "wb") as handle:
            handle.write(self.tobytes())
        return target

    def __len__(self) -> int:
        return len(self._tensors)


def write_gguf(
    path: Union[str, os.PathLike],
    tensors: Dict[str, object],
    metadata: Optional[Dict[str, object]] = None,
    *,
    alignment: int = 32,
    version: int = 3,
) -> str:
    """把 ``{名字: 数组或 (数组, quantize)}`` 写成 GGUF 文件，返回路径。"""
    writer = GGUFWriter(alignment=alignment, version=version)
    for key, value in (metadata or {}).items():
        writer.add_metadata(key, value)
    for name, item in tensors.items():
        if isinstance(item, (tuple, list)) and len(item) == 2:
            array, quantize = item
        else:
            array, quantize = item, None
        writer.add_tensor(name, np.asarray(array), quantize=quantize)
    return writer.write(path)
