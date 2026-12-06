"""批数据迭代：把对齐的数组（或 map-style 数据集）按批取出。

两条路径：

1. **对齐数组**（默认）：``dict[str, ndarray]`` 的各数组第 0 维都是样本维，
   直接切片。这是 IR 的"原生"数据形态，零额外抽象。
2. **map-style 数据集**（可选）：``len`` + ``__getitem__`` 返回
   ``dict[str, array]`` 的对象，配 ``collate_fn`` 组批。这是为真实项目里
   "每个样本要单独解码 / 增广 / 截断"的情况准备的。

为什么不直接对标 ``torch.utils.data`` 的 Dataset / Sampler / collate 三层：
这一层的默认契约仍然是"形状已经对齐"，map-style 只是显式开启的旁路——
默认 collate 要求同一键的样本形状逐维相同，对不齐会立即报错，
不会悄悄拼出一个形状错误的批。Sampler 也不单独抽象：洗牌顺序由
``seed + 轮次`` 唯一决定，多一个 Sampler 只会多一处可能与存档分叉的状态。

洗牌必须可复现：每轮用 ``seed + 轮次`` 生成独立的 ``Generator``，
而不是共享一个全局随机状态——全局 rng 的下一串数取决于之前谁用过它，
跑两次顺序就不同，实验无法复现。每轮顺序不同，但同一轮的每一次迭代相同，
这是"续训时倒回复现"的前提（见 :meth:`DataLoader.state_dict`）。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence

import numpy as np

__all__ = ["DataLoader"]


def _strict_collate(
    samples: Sequence[Mapping[str, np.ndarray]],
) -> Dict[str, np.ndarray]:
    """默认组批：逐键堆叠，键集合与形状都必须完全一致。

    变长样本需要自己传 ``collate_fn``（例如 pad 到固定长度）。这里不猜
    "取最大长度再补零"：补什么值、补在前面还是后面都是模型语义，框架
    猜错时损失曲线只会"没那么好"，很难回溯。
    """
    keys = list(samples[0])
    for index, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise TypeError(
                f"map-style 数据集的第 {index} 个样本是 {type(sample).__name__}，"
                "需要 dict[str, array]（键与模型的输入名对应）"
            )
        if list(sample) != keys:
            raise ValueError(
                f"第 {index} 个样本的键 {list(sample)} 与第 0 个样本的 {keys} 不一致"
            )
    batch: Dict[str, np.ndarray] = {}
    for key in keys:
        arrays = [np.asarray(sample[key]) for sample in samples]
        shapes = {arr.shape for arr in arrays}
        if len(shapes) != 1:
            raise ValueError(
                f"默认 collate 要求同一键的样本形状一致，{key!r} 得到 "
                f"{sorted(shapes)}；变长样本请传 collate_fn"
            )
        batch[key] = np.stack(arrays)
    return batch


class DataLoader:
    """按批取出数据；``data`` 可以是数组字典或 map-style 数据集。

    **数组字典**：每个数组的第 0 维是样本维，长度必须一致（形状其余的
    维度是每个样本自己的形状，可以是任意阶）。迭代产出
    ``dict[str, ndarray]``，键与原字典完全相同，可以直接喂给
    ``ParameterStore.feed(...)``。

    **map-style 数据集**：``len(dataset)`` 给出样本数，``dataset[i]`` 返回
    ``dict[str, array]``。默认按 :func:`_strict_collate` 组批；有变长样本时
    传 ``collate_fn(samples) -> dict[str, ndarray]``。自定义 collate 的结果
    仍会校验：必须是映射、每个值的第 0 维等于样本数。
    """

    def __init__(
        self,
        data: Any,
        batch_size: int,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
        collate_fn: Optional[
            Callable[[Sequence[Mapping[str, np.ndarray]]], Mapping[str, np.ndarray]]
        ] = None,
    ) -> None:
        size = int(batch_size)
        if size <= 0:
            raise ValueError(f"batch_size 必须为正，得到 {batch_size}")

        self._arrays: Optional[Dict[str, np.ndarray]] = None
        self._dataset = None
        if isinstance(data, Mapping):
            if collate_fn is not None:
                raise ValueError(
                    "collate_fn 只用于 map-style 数据集；数组字典已经在样本维上对齐，"
                    "不需要组批"
                )
            if not data:
                raise ValueError("DataLoader 至少需要一个数组")
            normalized: Dict[str, np.ndarray] = {}
            first: int = -1
            for name, arr in data.items():
                arr = np.asarray(arr)
                if arr.ndim == 0:
                    raise ValueError(f"数组 {name!r} 是标量，没有样本维")
                if first < 0:
                    first = int(arr.shape[0])
                elif arr.shape[0] != first:
                    raise ValueError(
                        f"数组 {name!r} 的样本数 {arr.shape[0]} 与其它数组的 {first} 不一致"
                    )
                normalized[name] = arr
            self._arrays = normalized
            self._mode = "arrays"
            self._collate = None
        else:
            if not (hasattr(data, "__len__") and hasattr(data, "__getitem__")):
                raise TypeError(
                    f"DataLoader 需要 dict[str, ndarray] 或 len+__getitem__ 的数据集，"
                    f"得到 {type(data).__name__}"
                )
            self._dataset = data
            self._mode = "samples"
            self._collate = _strict_collate if collate_fn is None else collate_fn
            if not callable(self._collate):
                raise TypeError("collate_fn 必须可调用")

        self.batch_size = size
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._epoch = 0
        # 当前轮已经产出的批数。0 表示"这一轮还没开始（或已经走完）"，
        # 非 0 表示迭代器还在这一轮的中间；续训从下一批接上。
        self._cursor = 0

    # -- 属性 ---------------------------------------------------------

    @property
    def size(self) -> int:
        """样本总数（不是批数）。"""
        if self._dataset is not None:
            return len(self._dataset)
        return int(next(iter(self._arrays.values())).shape[0])

    @property
    def epoch(self) -> int:
        """已开始的轮次。``reset()`` 会把它归零。"""
        return self._epoch

    @property
    def cursor(self) -> int:
        """当前轮已经产出的批数；0 表示停在轮次边界上。"""
        return self._cursor

    def __len__(self) -> int:
        total = self.size
        if self.drop_last:
            return total // self.batch_size
        return (total + self.batch_size - 1) // self.batch_size

    def reset(self) -> None:
        """把轮次与批位置归零：下一次迭代重放第一轮的顺序。"""
        self._epoch = 0
        self._cursor = 0

    # -- 续训位置 -----------------------------------------------------

    def state_dict(self) -> Dict[str, int]:
        """当前迭代位置，可直接放进训练存档的 meta。

        只存"走了多远"不够：洗牌顺序由 ``seed + 轮次`` 决定，配置换了以后
        同一个位置对应的是另一组样本。所以配置一起存，由
        :meth:`load_state_dict` 逐项校验。

        存的是**已经产出**的批数：在第 k 批之后存档，恢复后先产出第 k+1 批。
        """
        return {
            "epoch": self._epoch,
            "batch": self._cursor,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "size": self.size,
            "shuffle": int(self.shuffle),
            "drop_last": int(self.drop_last),
            # 两条路径的"第 k 批"含义不同（数组切片 vs 数据集取样 + 组批），
            # 存档与加载必须认同一模式，否则同样大小的数据会错位。
            "mode": self._mode,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """恢复迭代位置；配置不一致时在**改动任何状态之前**报错。

        拒绝而不是"尽量对上"：配置不同意味着同一个游标指向另一批样本，
        静默恢复会把数据顺序悄悄换掉，而这种偏差在损失曲线上看不出来。
        """
        epoch, batch = self._parse_state(state)
        self._epoch = epoch
        self._cursor = batch

    def validate_state_dict(self, state: Mapping[str, object]) -> None:
        """只校验"这个位置能不能接上"，不改动任何状态。

        训练器需要在提交权重**之前**确认数据位置与配置一致；那时若调用
        :meth:`load_state_dict` 就可能出现"数据位置已改、权重没恢复"的半现场。
        """
        self._parse_state(state)

    def _parse_state(self, state: Mapping[str, object]):
        required = ("epoch", "batch", "seed", "batch_size", "size", "shuffle", "drop_last")
        missing = [key for key in required if key not in state]
        if missing:
            raise KeyError(f"数据迭代状态缺少 {missing}；无法确定从哪一批继续")
        epoch = int(state["epoch"])
        batch = int(state["batch"])
        if epoch < 0:
            raise ValueError(f"数据迭代状态的 epoch 不能为负，得到 {epoch}")
        if batch > 0 and epoch < 1:
            raise ValueError(
                f"数据迭代状态停在 epoch={epoch} 的第 {batch} 批；"
                "进行中的轮次编号至少是 1（epoch 表示已开始的轮次）"
            )
        if not 0 <= batch <= len(self):
            raise ValueError(
                f"数据迭代状态的 batch={batch} 不在 [0, {len(self)}]；"
                "存档的批位置超出了这一轮的批数"
            )
        current = self.state_dict()
        # 旧存档没有 mode 字段，按当时的唯一路径（数组字典）解释。
        saved_mode = str(state.get("mode", "arrays"))
        if saved_mode != current["mode"]:
            raise ValueError(
                "存档的数据迭代位置与当前 DataLoader 的模式不一致："
                f"存档 {saved_mode!r} / 当前 {current['mode']!r}"
            )
        bad = [
            f"{key}: 存档 {state[key]!r} / 当前 {current[key]!r}"
            for key in ("seed", "batch_size", "size", "shuffle", "drop_last")
            if int(state[key]) != current[key]
        ]
        if bad:
            raise ValueError(
                "存档的数据迭代位置与当前 DataLoader 的配置不一致：" + "；".join(bad)
            )
        return epoch, batch

    # -- 迭代 ---------------------------------------------------------

    def __iter__(self) -> Iterator[Dict[str, np.ndarray]]:
        # 游标非 0 表示上次是在一轮中间停下的：沿用**同一个轮次编号**重建
        # 洗牌顺序，否则恢复后拿到的是另一次置换。
        resume = self._cursor
        if resume == 0:
            epoch = self._epoch
            self._epoch += 1
        else:
            epoch = self._epoch - 1
        order = None
        if self.shuffle:
            order = np.random.default_rng(self.seed + epoch).permutation(self.size)
        return self._batches(order, resume)

    def _batches(self, order, start_batch: int) -> Iterator[Dict[str, np.ndarray]]:
        total = self.size
        for index, start in enumerate(range(0, total, self.batch_size)):
            if index < start_batch:
                continue
            stop = min(start + self.batch_size, total)
            if order is None:
                index_slice = slice(start, stop)
                count = stop - start
            else:
                index_slice = order[start:stop]
                count = int(index_slice.size)
            if self.drop_last and count < self.batch_size:
                self._cursor = 0
                return
            # 先推进游标再产出：调用方拿到这一批之后随时可以存档，
            # 那时记录的必须已经是"这一批吃过了"。
            self._cursor = index + 1
            if self._dataset is not None:
                indices = range(start, stop) if order is None else order[start:stop]
                samples = [self._dataset[int(i)] for i in indices]
                batch = self._collate(samples)
                if not isinstance(batch, Mapping) or not batch:
                    raise TypeError(
                        "collate_fn 必须返回非空的 dict[str, ndarray]，"
                        f"得到 {type(batch).__name__}"
                    )
                normalized: Dict[str, np.ndarray] = {}
                for name, value in batch.items():
                    arr = np.asarray(value)
                    if arr.ndim == 0:
                        raise ValueError(f"collate_fn 产出的 {name!r} 是标量，没有批维")
                    if arr.shape[0] != count:
                        raise ValueError(
                            f"collate_fn 产出的 {name!r} 第 0 维是 {arr.shape[0]}，"
                            f"与本批样本数 {count} 不一致"
                        )
                    normalized[name] = np.ascontiguousarray(arr)
                yield normalized
            else:
                # ascontiguousarray 只在不连续时才拷贝：花式索引本来就会产生新数组，
                # 顺序切片则保持视图，避免每批都白拷一份数据
                yield {
                    name: np.ascontiguousarray(arr[index_slice])
                    for name, arr in self._arrays.items()
                }
        # 只有完整走完一轮才回到轮次边界；迭代器被提前 close 时走到这里的是
        # GeneratorExit，游标保持原值，正好支撑"中途存档"。
        self._cursor = 0

    def __repr__(self) -> str:
        return (
            f"DataLoader(mode={self._mode!r}, size={self.size}, "
            f"batch_size={self.batch_size}, shuffle={self.shuffle}, "
            f"drop_last={self.drop_last}, epoch={self._epoch}, cursor={self._cursor})"
        )
