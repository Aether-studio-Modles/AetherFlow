"""训练数据管道：memmap token 流、跨文档打包、多 worker 分片。

:class:`~aetherflow.train.data.DataLoader` 假设"全部数据已经在内存里"：它拿的是
一组 ndarray，每个 worker 自己持有一份。这在 0.5B 预训练上不成立——10 亿
token 的 ``uint16`` 是 2 GB，多进程各拷一份就是灾难。这一层补三件事：

1. **mmap**：token 流留在文件里，只把当前批读进内存（:func:`open_token_stream`）。
   返回的是 ``np.memmap`` 的视图，切块与索引都不触发整份读取。
2. **packing**：多篇文档先用 ``eos`` 拼成一条流，再按 ``seq + 1`` 切块。块与块
   之间没有 padding：padding 位置的损失会被 mask 掉，等于白算一遍算力；而
   eos 让"上一篇结束了"成为模型能看到的信号，不是把两份无关文本硬接起来。
3. **多 worker 分片**：``dataset.shard(i, n)`` 把同一轮的批号按步长分给 n 个
   worker，互不重叠、并集完整、每轮的顺序由 ``seed + epoch`` 唯一决定。

块的数据流与 ``examples/llm/pretrain.py`` 一致：块的第 t 位预测第 t+1 位，
``targets`` 是扁平下标 ``(b*T + t)*V + y``（见 ``train/lm.py``），配合
``masked_lm_loss_indexed`` 使用。

**不做的两件事**：不猜 token 文件的 dtype（``.bin`` 必须显式给）、不把"流式"
包装成可随机访问的数据集。流式源（JSONL 边读边分词）只能顺序消费，硬造
``__getitem__`` 会得到一个只能从头扫一遍的"随机访问"，不如把两件事分开写。
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, Iterator, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "open_token_stream",
    "iter_packed_blocks",
    "write_packed_stream",
    "PackedTokenDataset",
    "WorkerShard",
]

#: 裸二进制文件的后缀 → dtype。HF datasets 的 token 流常用 ``.u16`` / ``.u32``。
#: ``.bin`` 不在这里：同一个后缀既可能是 uint16 也可能是 int32，猜错不会报错，
#: 只会训出一堆越界下标。所以 ``.bin`` 必须显式 ``dtype=``。
_RAW_SUFFIX = {".u8": np.uint8, ".u16": np.uint16, ".u32": np.uint32, ".i32": np.int32}


def open_token_stream(path, *, dtype=None) -> np.ndarray:
    """把一个 1-D token 文件映射进地址空间（不整份读）。

    - ``.npy``：走 ``np.load(..., mmap_mode="r")``，dtype 与形状以文件为准；
    - 其余后缀：按 ``dtype``（或上表后缀）解释成裸二进制，文件字节数必须被
      itemsize 整除，否则最后几个字节是半截 token，读出来就是垃圾。

    返回的是只读视图；``np.asarray`` 不会复制。文件被别的进程改短时读越界会
    由 mmap 自己报错——这不是本函数能防的，调用方要保证文件在训练期间稳定。
    """
    path = os.fspath(path)
    if path.endswith(".npy"):
        arr = np.load(path, mmap_mode="r")
        if arr.ndim != 1:
            raise ValueError(f"{path!r} 是 {arr.ndim} 维数组，token 流必须是一维")
        if arr.dtype.kind not in "iu":
            raise ValueError(f"{path!r} 的 dtype 是 {arr.dtype}，token 流必须是整数")
        if arr.size == 0:
            raise ValueError(f"{path!r} 是空文件")
        return arr

    if dtype is None:
        suffix = os.path.splitext(path)[1].lower()
        if suffix not in _RAW_SUFFIX:
            raise ValueError(
                f"{path!r} 的后缀 {suffix!r} 无法推断 dtype；已知 {sorted(_RAW_SUFFIX)}，"
                "其它后缀请显式传 dtype="
            )
        dtype = np.dtype(_RAW_SUFFIX[suffix])
    dtype = np.dtype(dtype)
    if dtype.kind not in "iu":
        raise ValueError(f"token 流的 dtype 必须是整数，得到 {dtype}")

    nbytes = os.path.getsize(path)
    if nbytes == 0:
        raise ValueError(f"{path!r} 是空文件")
    if nbytes % dtype.itemsize:
        raise ValueError(
            f"{path!r} 有 {nbytes} 字节，不是 {dtype.itemsize} 字节的整数倍："
            "文件末尾是半截 token，dtype 或文件长度至少有一个是错的"
        )
    return np.memmap(path, dtype=dtype, mode="r", shape=(nbytes // dtype.itemsize,))
def _doc_ids(doc, index: int) -> np.ndarray:
    """把一篇文档归一成 1-D 整数数组，拒绝负数与多维。"""
    ids = np.asarray(doc)
    if ids.ndim != 1:
        raise ValueError(f"第 {index} 篇文档是 {ids.ndim} 维，token 序列必须是一维")
    if ids.dtype.kind not in "iu":
        raise ValueError(f"第 {index} 篇文档的 dtype 是 {ids.dtype}，token 必须是整数")
    if ids.size and int(ids.min()) < 0:
        raise ValueError(f"第 {index} 篇文档里有负 token：{int(ids.min())}")
    return ids


def iter_packed_blocks(
    documents: Iterable[Sequence[int]],
    seq: int,
    *,
    eos_id: Optional[int] = None,
    pad_id: Optional[int] = None,
) -> Iterator[np.ndarray]:
    """把文档流按 ``seq + 1`` 打包成定长块（生成器，只缓冲不到一块）。

    每篇文档后追加 ``eos_id``（给出时），让"上一段结束"成为模型可见的信号；
    文档之间的其它拼接对语言模型来说是正常上下文，不需要额外分隔。

    尾部不足一块时：``pad_id=None`` 丢弃（默认）；给出 ``pad_id`` 则补满一块。
    流式的代价是只能顺序消费：没有洗牌、没有按批随机访问，这两件事交给
    :class:`PackedTokenDataset`（它持有可随机访问的 token 数组）。

    产出的数组是**副本**：调用方可以安全地长期持有，文档源的缓冲被复用也
    不会让已经交出去的块变形。
    """
    span = int(seq) + 1
    if span < 2:
        raise ValueError(f"seq 至少为 1，得到 {seq}")
    if eos_id is not None and int(eos_id) < 0:
        raise ValueError(f"eos_id 必须非负，得到 {eos_id}")
    if pad_id is not None and int(pad_id) < 0:
        raise ValueError(f"pad_id 必须非负，得到 {pad_id}")

    carry = np.empty(0, dtype=np.int64)
    for index, doc in enumerate(documents):
        ids = _doc_ids(doc, index)
        if ids.size == 0:
            continue
        ids = ids.astype(np.int64, copy=False)
        if eos_id is not None:
            ids = np.concatenate([ids, np.asarray([int(eos_id)], dtype=np.int64)])
        start = 0
        if carry.size:
            take = min(span - carry.size, ids.size)
            carry = np.concatenate([carry, ids[:take]])
            start = take
            if carry.size == span:
                yield carry
                carry = np.empty(0, dtype=np.int64)
        while ids.size - start >= span:
            yield ids[start : start + span].copy()
            start += span
        if start < ids.size:
            carry = ids[start:]

    if carry.size and pad_id is not None:
        yield np.concatenate(
            [carry, np.full(span - carry.size, int(pad_id), dtype=np.int64)]
        )


def write_packed_stream(
    path,
    documents: Iterable[Sequence[int]],
    seq: int,
    *,
    eos_id: Optional[int] = None,
    dtype=np.uint16,
) -> int:
    """把文档流打包成裸二进制 token 文件，返回写入的 token 数。

    这是"离线打包 → 训练时 mmap"的桥：分词与打包只做一次，训练进程只读映射。
    写临时文件再 ``os.replace``，失败时不会留下半份文件；超出 dtype 范围的
    token 当场报错，而不是静默回绕成另一个 id。
    """
    dtype = np.dtype(dtype)
    if dtype.kind not in "iu":
        raise ValueError(f"dtype 必须是整数，得到 {dtype}")
    limit = int(np.iinfo(dtype).max)
    tmp = f"{os.fspath(path)}.tmp"
    count = 0
    try:
        with open(tmp, "wb") as fh:
            for block in iter_packed_blocks(documents, seq, eos_id=eos_id):
                high = int(block.max())
                if high > limit:
                    raise ValueError(
                        f"token {high} 超出 {dtype} 的上界 {limit}；请换更宽的 dtype"
                    )
                fh.write(np.ascontiguousarray(block.astype(dtype)).tobytes())
                count += int(block.size)
        if count == 0:
            raise ValueError(
                f"没有写出任何完整块：文档总长度不足 seq+1={int(seq) + 1}，或文档流是空的"
            )
        os.replace(tmp, os.fspath(path))
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return count


def _parse_position(
    state: Mapping[str, object],
    current: Mapping[str, int],
    total_batches: int,
    label: str,
) -> Tuple[int, int]:
    """校验"存档位置能不能接上"，返回 ``(epoch, batch)``；不改任何状态。

    与 ``DataLoader`` 同一套规矩：键缺了、位置越界、配置变了都拒绝。配置不同
    意味着同一个游标指向的是另一批样本，静默恢复会把数据顺序悄悄换掉。
    """
    required = tuple(current)
    missing = [key for key in required if key not in state]
    if missing:
        raise KeyError(f"{label}的迭代状态缺少 {missing}；无法确定从哪一批继续")
    epoch = int(state["epoch"])
    batch = int(state["batch"])
    if epoch < 0:
        raise ValueError(f"{label}的迭代状态 epoch 不能为负，得到 {epoch}")
    if batch > 0 and epoch < 1:
        raise ValueError(
            f"{label}的迭代状态停在 epoch={epoch} 的第 {batch} 批；"
            "进行中的轮次编号至少是 1（epoch 表示已开始的轮次）"
        )
    if not 0 <= batch <= total_batches:
        raise ValueError(
            f"{label}的迭代状态 batch={batch} 不在 [0, {total_batches}]；"
            "存档的批位置超出了这一轮的批数"
        )
    bad = [
        f"{key}: 存档 {state[key]!r} / 当前 {current[key]!r}"
        for key in required
        if key not in ("epoch", "batch") and int(state[key]) != int(current[key])
    ]
    if bad:
        raise ValueError(f"存档的{label}迭代位置与当前配置不一致：" + "；".join(bad))
    return epoch, batch


class PackedTokenDataset:
    """把一条 token 流切成 ``(B, seq+1)`` 的块，按批产出训练图的输入。

    产出三个数组，与 ``examples/llm/pretrain.py`` 的 ``_batch`` 完全同构：

    - ``tokens``：``(B, seq)`` int32；
    - ``targets``：``(B, seq)`` int32，``t`` 位是 ``tokens[t+1]`` 的标签，编码成
      扁平下标 ``(b*seq + t)*vocab + y``（配合 ``masked_lm_loss_indexed``）；
    - ``mask``：``(B, seq)`` f32，真实 token 位为 1、补齐位为 0。

    ``tokens`` 可以是 ndarray，也可以是 :func:`open_token_stream` 给的 memmap：
    切块只做一次 ``reshape``，每批只把 ``B * (seq+1)`` 个 token 读进内存。
    尾部不足 ``seq+1`` 的 token 在构造时就丢弃（它们拼不成一块，留着只会让
    块与块之间错位）；``drop_last=False`` 时最后一批不足 ``B`` 行，用
    ``pad_id`` 补满并把 mask 清零。

    洗牌与续训语义与 ``DataLoader`` 一致：每轮用 ``seed + epoch`` 生成独立的
    置换，``state_dict()`` 存轮次与批位置，恢复后从下一批接上。
    """

    def __init__(
        self,
        tokens,
        seq: int,
        batch: int,
        *,
        vocab_size: int,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = True,
        pad_id: Optional[int] = None,
    ) -> None:
        stream = np.asanyarray(tokens)
        if stream.ndim != 1:
            raise ValueError(f"token 流必须是 1 维，得到 {stream.ndim} 维")
        if stream.dtype.kind not in "iu":
            raise ValueError(f"token 流的 dtype 是 {stream.dtype}，必须是整数")

        span = int(seq) + 1
        if span < 2:
            raise ValueError(f"seq 至少为 1，得到 {seq}")
        rows = int(batch)
        if rows < 1:
            raise ValueError(f"batch 必须为正，得到 {batch}")
        vocab = int(vocab_size)
        if vocab < 2:
            raise ValueError(f"vocab_size 至少为 2，得到 {vocab_size}")
        if not drop_last and pad_id is None:
            raise ValueError("drop_last=False 需要 pad_id：最后一批要补满才能喂给静态图")
        if pad_id is not None and not 0 <= int(pad_id) < vocab:
            raise ValueError(f"pad_id 必须落在 [0, {vocab})，得到 {pad_id}")
        # 扁平下标会静默回绕成另一个 (b,t)，比"占内存"危险得多（同 lm_batch）。
        span_index = rows * span * vocab
        if span_index > int(np.iinfo(np.int32).max):
            raise ValueError(
                f"扁平下标会溢出 int32（B*T*V={span_index} > {np.iinfo(np.int32).max}）；"
                "请减小 batch / seq / vocab_size"
            )

        blocks = stream.size // span
        if blocks < 1:
            raise ValueError(
                f"token 流只有 {stream.size} 个 token，不够一块 seq+1={span}；"
                "请加长语料或减小 seq"
            )

        self._stream = stream
        self._blocks = stream[: blocks * span].reshape(blocks, span)
        self.seq = int(seq)
        self.batch = rows
        self.vocab_size = vocab
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.pad_id = None if pad_id is None else int(pad_id)
        self._epoch = 0
        self._cursor = 0

    # -- 形状 ---------------------------------------------------------

    @property
    def num_blocks(self) -> int:
        """可用的完整块数（尾部不足一块的 token 已丢弃）。"""
        return int(self._blocks.shape[0])

    @property
    def num_tokens(self) -> int:
        """实际参与训练的 token 数（已扣除尾部）。"""
        return self.num_blocks * (self.seq + 1)

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def cursor(self) -> int:
        """当前轮已经产出的批数；0 表示停在轮次边界上。"""
        return self._cursor

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_blocks // self.batch
        return (self.num_blocks + self.batch - 1) // self.batch

    def reset(self) -> None:
        self._epoch = 0
        self._cursor = 0

    # -- 批构造（供 WorkerShard 复用） --------------------------------

    def _order(self, epoch: int):
        if not self.shuffle:
            return None
        return np.random.default_rng(self.seed + epoch).permutation(self.num_blocks)

    def _rows(self, index: int, order) -> np.ndarray:
        start = index * self.batch
        if order is None:
            return np.arange(start, min(start + self.batch, self.num_blocks))
        return order[start : start + self.batch]

    def _check_ids(self, ids: np.ndarray, what: str) -> None:
        if ids.size == 0:
            return
        low, high = int(ids.min()), int(ids.max())
        if low < 0 or high >= self.vocab_size:
            raise ValueError(
                f"{what} 的 token 落在 [{low}, {high}]，超出词表 [0, {self.vocab_size})；"
                "token 文件多半不是这份模型的词表，或 dtype 解释错了"
            )

    def _make_feed(self, rows: np.ndarray) -> Dict[str, np.ndarray]:
        span = self.seq + 1
        fill = 0 if self.pad_id is None else self.pad_id
        chunk = np.full((self.batch, span), fill, dtype=np.int64)
        if rows.size:
            chunk[: rows.size] = self._blocks[rows]
        inputs = chunk[:, :-1]
        labels = chunk[:, 1:]
        self._check_ids(inputs, "tokens")
        self._check_ids(labels, "targets")
        flat = (
            np.arange(self.batch, dtype=np.int64)[:, None] * self.seq
            + np.arange(self.seq, dtype=np.int64)[None, :]
        ) * self.vocab_size + labels
        mask = np.zeros((self.batch, self.seq), dtype=np.float32)
        mask[: rows.size] = 1.0
        return {
            "tokens": inputs.astype(np.int32),
            "targets": flat.astype(np.int32),
            "mask": mask,
        }

    # -- 续训位置 -----------------------------------------------------

    def state_dict(self) -> Dict[str, int]:
        """存**已经产出**的批数：在第 k 批之后存档，恢复后先产出第 k+1 批。"""
        return {
            "epoch": self._epoch,
            "batch": self._cursor,
            "seed": self.seed,
            "batch_size": self.batch,
            "seq": self.seq,
            "num_blocks": self.num_blocks,
            "shuffle": int(self.shuffle),
            "drop_last": int(self.drop_last),
        }

    def validate_state_dict(self, state: Mapping[str, object]) -> None:
        _parse_position(state, self._config(), len(self), "PackedTokenDataset")

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        epoch, batch = _parse_position(state, self._config(), len(self), "PackedTokenDataset")
        self._epoch = epoch
        self._cursor = batch

    def _config(self) -> Dict[str, int]:
        return {
            "seed": self.seed,
            "batch_size": self.batch,
            "seq": self.seq,
            "num_blocks": self.num_blocks,
            "shuffle": int(self.shuffle),
            "drop_last": int(self.drop_last),
        }

    # -- 迭代 ---------------------------------------------------------

    def __iter__(self) -> Iterator[Dict[str, np.ndarray]]:
        resume = self._cursor
        if resume == 0:
            epoch = self._epoch
            self._epoch += 1
        else:
            epoch = self._epoch - 1
        return self._batches(self._order(epoch), resume)

    def _batches(self, order, start_batch: int) -> Iterator[Dict[str, np.ndarray]]:
        for index in range(start_batch, len(self)):
            rows = self._rows(index, order)
            # 先推进游标再产出：调用方拿到这一批之后随时可以存档。
            self._cursor = index + 1
            yield self._make_feed(rows)
        self._cursor = 0

    # -- 多 worker ----------------------------------------------------

    def shard(self, worker_index: int, num_workers: int) -> "WorkerShard":
        """把每一轮的批号按步长分给 ``num_workers`` 个 worker 中的一个。"""
        return WorkerShard(self, worker_index, num_workers)

    def __repr__(self) -> str:
        return (
            f"PackedTokenDataset(blocks={self.num_blocks}, tokens={self.num_tokens}, "
            f"seq={self.seq}, batch={self.batch}, vocab={self.vocab_size}, "
            f"shuffle={self.shuffle}, drop_last={self.drop_last})"
        )


class WorkerShard:
    """``PackedTokenDataset`` 的一个 worker 视图：只产出属于自己的批号。

    分配规则是 ``range(worker_index, num_batches, num_workers)``。同一轮里所有
    worker 共用 ``seed + epoch`` 生成的同一份置换，再按步长切分，因此：

    - 互不重叠、并集恰好是整轮（不会漏掉尾批）；
    - 每个 worker 拿到的顺序只取决于 ``seed``、``epoch`` 与自己的编号；
    - 续训位置按"本 worker 已经产出的批数"记，与全局批号无关。

    worker 数与编号必须一致，否则同一份存档在不同并行度下指向不同数据，
    校验时会直接拒绝（与 ``DataLoader`` 的配置校验同一策略）。
    """

    def __init__(self, dataset: PackedTokenDataset, worker_index: int, num_workers: int) -> None:
        if not isinstance(dataset, PackedTokenDataset):
            raise TypeError(f"dataset 必须是 PackedTokenDataset，得到 {type(dataset).__name__}")
        workers = int(num_workers)
        index = int(worker_index)
        if workers < 1:
            raise ValueError(f"num_workers 必须为正，得到 {num_workers}")
        if not 0 <= index < workers:
            raise ValueError(f"worker_index 必须落在 [0, {workers})，得到 {worker_index}")
        self.dataset = dataset
        self.worker_index = index
        self.num_workers = workers
        self._epoch = 0
        self._cursor = 0

    def __len__(self) -> int:
        total = len(self.dataset)
        if self.worker_index >= total:
            return 0
        return (total - self.worker_index + self.num_workers - 1) // self.num_workers

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def cursor(self) -> int:
        return self._cursor

    def reset(self) -> None:
        self._epoch = 0
        self._cursor = 0

    def state_dict(self) -> Dict[str, int]:
        state = self.dataset._config()
        state.update(
            {
                "epoch": self._epoch,
                "batch": self._cursor,
                "num_workers": self.num_workers,
                "worker_index": self.worker_index,
            }
        )
        return state

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        current = self.state_dict()
        epoch, batch = _parse_position(state, current, len(self), "worker 分片")
        self._epoch = epoch
        self._cursor = batch

    def __iter__(self) -> Iterator[Dict[str, np.ndarray]]:
        resume = self._cursor
        if resume == 0:
            epoch = self._epoch
            self._epoch += 1
        else:
            epoch = self._epoch - 1
        order = self.dataset._order(epoch)
        positions = range(self.worker_index, len(self.dataset), self.num_workers)
        return self._batches(order, positions, resume)

    def _batches(self, order, positions, start_batch: int) -> Iterator[Dict[str, np.ndarray]]:
        for produced, index in enumerate(positions):
            if produced < start_batch:
                continue
            rows = self.dataset._rows(index, order)
            self._cursor = produced + 1
            yield self.dataset._make_feed(rows)
        self._cursor = 0

    def __repr__(self) -> str:
        return (
            f"WorkerShard(worker={self.worker_index}/{self.num_workers}, "
            f"batches={len(self)}, epoch={self._epoch}, cursor={self._cursor})"
        )

