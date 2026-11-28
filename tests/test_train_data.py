"""数据管道与训练日志回调的验收测试。

数据管道这一层的判据不是"能跑"，而是四件容易静默出错的事：

- **打包边界**：eos 有没有插在文档之间、跨文档的 carry 有没有丢 token、
  尾部不足一块时是丢弃还是补齐；
- **memmap 真的没有整份读**：文件是文件，切块之后仍是 memmap 视图；
- **续训位置**：中途存档再恢复，剩下的批必须逐位相同；配置变了要拒绝；
- **多 worker 分片**：各 worker 的批号互不重叠、并集恰好是整轮，
  换并行度时同一份存档要拒绝。

监控那部分用假时钟：断言的是"算出来的吞吐 / ETA / EMA"，不是"等了几秒"。
"""

import io
import json
import os
import tempfile
import unittest

import numpy as np

from aetherflow import Graph, f32
from aetherflow.train import (
    DataLoader,
    PackedTokenDataset,
    ParameterStore,
    SGD,
    Trainer,
    TrainingMonitor,
    WorkerShard,
    iter_packed_blocks,
    mse,
    open_token_stream,
    write_packed_stream,
)


def _dataset(tokens, seq=2, batch=1, **kwargs):
    kwargs.setdefault("vocab_size", max(int(np.max(tokens)) + 1, 2))
    return PackedTokenDataset(tokens, seq, batch, **kwargs)


def _close(array):
    """关掉 memmap 的句柄：Windows 上还有打开的文件时删不掉临时目录。"""
    handle = getattr(array, "_mmap", None)
    if handle is not None:
        handle.close()


class TestOpenTokenStream(unittest.TestCase):
    def test_npy_is_memmap_and_values_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tokens.npy")
            data = np.arange(32, dtype=np.int32)
            np.save(path, data)
            arr = open_token_stream(path)
            self.assertIsInstance(arr, np.memmap)
            np.testing.assert_array_equal(np.asarray(arr), data)
            _close(arr)

    def test_raw_suffix_sets_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tokens.u16")
            np.asarray([1, 2, 65535], dtype=np.uint16).tofile(path)
            arr = open_token_stream(path)
            self.assertEqual(arr.dtype, np.uint16)
            self.assertEqual(arr.tolist(), [1, 2, 65535])
            _close(arr)

    def test_raw_bin_requires_explicit_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tokens.bin")
            np.arange(4, dtype=np.int32).tofile(path)
            with self.assertRaises(ValueError) as ctx:
                open_token_stream(path)
            self.assertIn("dtype", str(ctx.exception))
            arr = open_token_stream(path, dtype=np.int32)
            self.assertEqual(arr.tolist(), [0, 1, 2, 3])
            _close(arr)

    def test_partial_tail_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tokens.u16")
            with open(path, "wb") as fh:
                fh.write(b"\x01\x00\x02")
            with self.assertRaises(ValueError) as ctx:
                open_token_stream(path)
            self.assertIn("整数倍", str(ctx.exception))

    def test_bad_shapes_and_dtypes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "two_dim.npy")
            np.save(path, np.zeros((2, 3), dtype=np.int32))
            with self.assertRaises(ValueError):
                open_token_stream(path)

            path = os.path.join(tmp, "float.npy")
            np.save(path, np.zeros(4, dtype=np.float32))
            with self.assertRaises(ValueError):
                open_token_stream(path)

            empty = os.path.join(tmp, "empty.npy")
            np.save(empty, np.zeros(0, dtype=np.int32))
            with self.assertRaises(ValueError):
                open_token_stream(empty)


class TestPacking(unittest.TestCase):
    def test_eos_between_documents(self):
        blocks = list(iter_packed_blocks([[1, 2, 3], [4, 5]], 2, eos_id=9))
        self.assertEqual([block.tolist() for block in blocks], [[1, 2, 3], [9, 4, 5]])

    def test_carry_across_documents(self):
        blocks = list(iter_packed_blocks([[1, 2], [3, 4], [5, 6]], 2))
        self.assertEqual([block.tolist() for block in blocks], [[1, 2, 3], [4, 5, 6]])

    def test_tail_is_dropped_or_padded(self):
        self.assertEqual(list(iter_packed_blocks([[1, 2]], 2)), [])
        padded = list(iter_packed_blocks([[1, 2]], 2, pad_id=7))
        self.assertEqual([block.tolist() for block in padded], [[1, 2, 7]])

    def test_stream_is_lazy(self):
        consumed = []

        def documents():
            for index in range(3):
                consumed.append(index)
                yield [index] * 4

        gen = iter_packed_blocks(documents(), 2)
        first = next(gen)
        self.assertEqual(first.tolist(), [0, 0, 0])
        # 第一篇文档就够一块：读第二篇之前必须已经能拿到结果。
        self.assertEqual(consumed, [0])
        gen.close()
        self.assertEqual(consumed, [0])

    def test_bad_documents_are_rejected(self):
        with self.assertRaises(ValueError):
            list(iter_packed_blocks([[1, -2]], 2))
        with self.assertRaises(ValueError):
            list(iter_packed_blocks([np.zeros((2, 2), dtype=np.int32)], 2))
        with self.assertRaises(ValueError):
            list(iter_packed_blocks([[1.5]], 2))

    def test_write_packed_stream_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "packed.u16")
            written = write_packed_stream(path, [[1, 2, 3], [4, 5]], 2, eos_id=9)
            self.assertEqual(written, 6)
            arr = open_token_stream(path)
            self.assertEqual(arr.tolist(), [1, 2, 3, 9, 4, 5])
            _close(arr)

    def test_write_rejects_overflow_and_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "packed.u8")
            with self.assertRaises(ValueError) as ctx:
                write_packed_stream(path, [[1, 300]], 1, dtype=np.uint8)
            self.assertIn("上界", str(ctx.exception))
            self.assertFalse(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".tmp"))

    def test_write_without_blocks_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "packed.u16")
            with self.assertRaises(ValueError):
                write_packed_stream(path, [[1, 2]], 4)
            self.assertFalse(os.path.exists(path))


class TestPackedTokenDataset(unittest.TestCase):
    def test_feed_matches_manual_layout(self):
        dataset = _dataset(np.arange(10), seq=4, batch=2, vocab_size=100)
        self.assertEqual(dataset.num_blocks, 2)
        self.assertEqual(dataset.num_tokens, 10)
        feed = next(iter(dataset))
        expected_tokens = np.asarray([[0, 1, 2, 3], [5, 6, 7, 8]], dtype=np.int32)
        np.testing.assert_array_equal(feed["tokens"], expected_tokens)
        expected_targets = np.asarray(
            [[1, 102, 203, 304], [406, 507, 608, 709]], dtype=np.int32
        )
        np.testing.assert_array_equal(feed["targets"], expected_targets)
        np.testing.assert_array_equal(feed["mask"], np.ones((2, 4), dtype=np.float32))

    def test_tail_tokens_are_dropped(self):
        dataset = _dataset(np.arange(14), seq=3, batch=2)
        self.assertEqual(dataset.num_blocks, 3)
        self.assertEqual(dataset.num_tokens, 12)
        self.assertEqual(len(dataset), 1)

    def test_last_batch_is_padded_when_allowed(self):
        dataset = _dataset(
            np.arange(9), seq=2, batch=2, vocab_size=100, drop_last=False, pad_id=0
        )
        self.assertEqual(len(dataset), 2)
        batches = list(dataset)
        self.assertEqual(batches[1]["tokens"].tolist()[1], [0, 0])
        np.testing.assert_array_equal(batches[1]["mask"][1], np.zeros(2, dtype=np.float32))
        self.assertEqual(int(batches[1]["targets"][1, 0]), 200)

    def test_shuffle_is_reproducible_per_epoch(self):
        tokens = np.arange(20)
        first = _dataset(tokens, seq=1, shuffle=True, seed=3)
        second = _dataset(tokens, seq=1, shuffle=True, seed=3)
        epoch0 = [int(batch["tokens"][0, 0]) // 2 for batch in first]
        self.assertEqual(epoch0, [int(batch["tokens"][0, 0]) // 2 for batch in second])
        epoch1 = [int(batch["tokens"][0, 0]) // 2 for batch in first]
        self.assertNotEqual(epoch0, epoch1)
        first.reset()
        self.assertEqual(epoch0, [int(batch["tokens"][0, 0]) // 2 for batch in first])

    def test_resume_from_mid_epoch_matches_uninterrupted(self):
        tokens = np.arange(40)
        dataset = _dataset(tokens, seq=1, batch=1, shuffle=True, seed=5)
        iterator = iter(dataset)
        head = [next(iterator)["tokens"] for _ in range(4)]
        state = dataset.state_dict()
        rest = [batch["tokens"] for batch in iterator]

        resumed = _dataset(tokens, seq=1, batch=1, shuffle=True, seed=5)
        resumed.load_state_dict(state)
        tail = [batch["tokens"] for batch in resumed]
        self.assertEqual(len(head), 4)
        self.assertEqual(len(tail), len(rest))
        for left, right in zip(rest, tail):
            np.testing.assert_array_equal(left, right)

    def test_state_mismatch_is_rejected_before_mutation(self):
        dataset = _dataset(np.arange(20), seq=1, batch=1, shuffle=True, seed=5)
        state = dataset.state_dict()
        other = _dataset(np.arange(20), seq=1, batch=1, shuffle=True, seed=6)
        with self.assertRaises(ValueError):
            other.load_state_dict(state)
        self.assertEqual(other.cursor, 0)
        self.assertEqual(other.epoch, 0)

        broken = dict(state)
        broken["seq"] = 3
        with self.assertRaises(ValueError):
            dataset.load_state_dict(broken)

        out_of_range = dict(state)
        out_of_range["epoch"] = 1
        out_of_range["batch"] = len(dataset) + 1
        with self.assertRaises(ValueError):
            dataset.load_state_dict(out_of_range)

        missing = dict(state)
        del missing["num_blocks"]
        with self.assertRaises(KeyError):
            dataset.load_state_dict(missing)

    def test_out_of_vocab_token_is_rejected(self):
        dataset = _dataset(np.asarray([0, 5, 1]), seq=1, batch=1, vocab_size=5)
        with self.assertRaises(ValueError) as ctx:
            list(dataset)
        self.assertIn("词表", str(ctx.exception))

    def test_int32_index_overflow_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            PackedTokenDataset(np.arange(4), seq=600, batch=4, vocab_size=1_000_000)
        self.assertIn("int32", str(ctx.exception))

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            PackedTokenDataset(np.arange(4), 0, 1, vocab_size=8)
        with self.assertRaises(ValueError):
            PackedTokenDataset(np.arange(4), 1, 0, vocab_size=8)
        with self.assertRaises(ValueError):
            PackedTokenDataset(np.arange(4), 1, 1, vocab_size=1)
        with self.assertRaises(ValueError):
            PackedTokenDataset(np.arange(2), 2, 1, vocab_size=8)
        with self.assertRaises(ValueError):
            PackedTokenDataset(np.arange(4), 1, 1, vocab_size=8, drop_last=False)
        with self.assertRaises(ValueError):
            PackedTokenDataset(np.arange(4), 1, 1, vocab_size=8, pad_id=8)
        with self.assertRaises(ValueError):
            PackedTokenDataset(np.zeros((2, 2), dtype=np.int32), 1, 1, vocab_size=8)
        with self.assertRaises(ValueError):
            PackedTokenDataset(np.zeros(4, dtype=np.float32), 1, 1, vocab_size=8)

    def test_memmap_blocks_stay_file_backed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tokens.npy")
            np.save(path, np.arange(64, dtype=np.int32))
            stream = open_token_stream(path)
            dataset = _dataset(stream, seq=3, batch=2, vocab_size=128)
            self.assertIsInstance(dataset._blocks, np.memmap)
            feed = next(iter(dataset))
            self.assertFalse(np.shares_memory(feed["tokens"], stream))
            _close(stream)


class TestWorkerShard(unittest.TestCase):
    def test_shards_are_disjoint_and_complete(self):
        dataset = _dataset(np.arange(21), seq=2, batch=1)
        full = [int(batch["tokens"][0, 0]) for batch in dataset]
        self.assertEqual(len(full), 7)

        seen = []
        for index in range(3):
            shard = dataset.shard(index, 3)
            values = [int(batch["tokens"][0, 0]) for batch in shard]
            self.assertEqual(len(values), len(shard))
            seen.extend(values)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(sorted(seen), sorted(full))

    def test_sharded_shuffle_still_partitions_epoch(self):
        dataset = _dataset(np.arange(40), seq=1, batch=1, shuffle=True, seed=2)
        full = sorted(int(batch["tokens"][0, 0]) for batch in dataset)
        seen = []
        for index in range(4):
            shard = dataset.shard(index, 4)
            first = [int(batch["tokens"][0, 0]) for batch in shard]
            second = [int(batch["tokens"][0, 0]) for batch in dataset.shard(index, 4)]
            self.assertEqual(first, second)
            seen.extend(first)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(sorted(seen), full)

    def test_shard_resume_matches_uninterrupted(self):
        dataset = _dataset(np.arange(20), seq=1, batch=1, shuffle=True, seed=7)
        shard = dataset.shard(1, 2)
        iterator = iter(shard)
        head = [next(iterator)["tokens"] for _ in range(2)]
        state = shard.state_dict()
        rest = [batch["tokens"] for batch in iterator]

        resumed = dataset.shard(1, 2)
        resumed.load_state_dict(state)
        tail = [batch["tokens"] for batch in resumed]
        self.assertEqual(len(head), 2)
        self.assertEqual(len(tail), len(rest))
        for left, right in zip(rest, tail):
            np.testing.assert_array_equal(left, right)

    def test_worker_config_mismatch_is_rejected(self):
        dataset = _dataset(np.arange(20), seq=1, batch=1)
        state = dataset.shard(1, 2).state_dict()
        with self.assertRaises(ValueError):
            dataset.shard(1, 4).load_state_dict(state)
        self.assertEqual(dataset.shard(1, 4).cursor, 0)

    def test_shard_validation(self):
        dataset = _dataset(np.arange(20), seq=1, batch=1)
        with self.assertRaises(ValueError):
            dataset.shard(0, 0)
        with self.assertRaises(ValueError):
            dataset.shard(-1, 2)
        with self.assertRaises(ValueError):
            dataset.shard(2, 2)
        with self.assertRaises(TypeError):
            WorkerShard(object(), 0, 1)


class _TickClock:
    """每次调用前进固定步长的假时钟。"""

    def __init__(self, step=1.0):
        self.t = 0.0
        self.step = step

    def __call__(self):
        value = self.t
        self.t += self.step
        return value


class TestTrainingMonitor(unittest.TestCase):
    def test_ema_and_log_interval(self):
        stream = io.StringIO()
        monitor = TrainingMonitor(
            log_every=2, beta=0.5, stream=stream, clock=_TickClock()
        )
        for step, loss in enumerate([1.0, 2.0, 3.0, 4.0]):
            monitor(step, loss)
        self.assertEqual([record["step"] for record in monitor.records], [2, 4])
        self.assertAlmostEqual(monitor.records[0]["ema"], 1.5)
        self.assertAlmostEqual(monitor.records[1]["ema"], 3.125)
        self.assertEqual(len(stream.getvalue().strip().splitlines()), 2)
        self.assertIn("step 2", stream.getvalue())

    def test_tokens_throughput_and_eta(self):
        monitor = TrainingMonitor(
            tokens_per_step=100,
            total_steps=6,
            log_every=2,
            stream=io.StringIO(),
            clock=_TickClock(),
        )
        for step, loss in enumerate([2.0, 2.0, 2.0, 2.0, 2.0, 2.0]):
            monitor(step, loss)
        self.assertEqual(len(monitor.records), 3)
        second = monitor.records[1]
        self.assertEqual(second["tokens"], 400)
        self.assertAlmostEqual(second["tokens_per_sec"], 100.0)
        self.assertAlmostEqual(second["eta_s"], 1.5)
        self.assertAlmostEqual(monitor.records[2]["eta_s"], 0.0)

    def test_unknown_token_count_hides_throughput(self):
        monitor = TrainingMonitor(log_every=1, stream=io.StringIO(), clock=_TickClock())
        monitor(0, 1.0)
        monitor(1, 0.5)
        self.assertIsNone(monitor.records[0]["tokens_per_sec"])
        self.assertIsNone(monitor.summary()["tokens"])
        self.assertAlmostEqual(monitor.summary()["best_loss"], 0.5)

    def test_jsonl_is_machine_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train.jsonl")
            monitor = TrainingMonitor(
                log_every=1, tokens_per_step=10, stream=io.StringIO(), path=path, clock=_TickClock()
            )
            for step in range(3):
                monitor(step, 1.0 + step)
            with open(path, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh]
            self.assertEqual([row["step"] for row in rows], [1, 2, 3])
            self.assertEqual([row["step_index"] for row in rows], [0, 1, 2])
            self.assertEqual(rows[-1]["tokens"], 30)
            self.assertIn("ema", rows[-1])

    def test_summary_and_validation(self):
        monitor = TrainingMonitor(
            log_every=1, tokens_per_step=10, stream=io.StringIO(), clock=_TickClock()
        )
        for step in range(4):
            monitor(step, 2.0)
        summary = monitor.summary()
        self.assertEqual(summary["steps"], 4)
        self.assertEqual(summary["tokens"], 40)
        self.assertAlmostEqual(summary["last_loss"], 2.0)
        self.assertAlmostEqual(summary["ema_loss"], 2.0)

        with self.assertRaises(ValueError):
            TrainingMonitor(log_every=0)
        with self.assertRaises(ValueError):
            TrainingMonitor(beta=1.0)
        with self.assertRaises(ValueError):
            TrainingMonitor(tokens_per_step=0)
        with self.assertRaises(ValueError):
            TrainingMonitor(total_steps=0)

    def test_monitor_is_accepted_by_trainer(self):
        graph = Graph("monitor")
        x = graph.input("x", f32[2, 2])
        t = graph.input("t", f32[2, 1])
        w = graph.input("w", f32[2, 1])
        graph.output(mse(graph, graph.matmul(x, w), t), "loss")
        store = ParameterStore.from_graph(graph, exclude=("x", "t"), seed=0)
        trainer = Trainer(graph, store, SGD(store.arrays(), lr=0.05))
        data = {
            "x": np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "t": np.asarray([[1.0], [2.0]], dtype=np.float32),
        }
        monitor = TrainingMonitor(log_every=1, tokens_per_step=2, stream=io.StringIO(), clock=_TickClock())
        losses = trainer.run(DataLoader(data, 2), epochs=2, on_step=monitor)
        self.assertEqual(monitor.summary()["steps"], len(losses))
        self.assertEqual([record["step"] for record in monitor.records], [1, 2])
