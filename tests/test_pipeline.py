"""GPipe 式流水的验收测试。

主判据与数据并行一致：**流水 N 步的参数必须与单卡整图 N 步在 f32 容差内
相同**。这里刻意不要求逐位相等——micro-batch 分别算再相加，矩阵乘内部的
归约顺序与整批一次算不同。

另外要证明的是结构性的三件事：段间激活真的经过了跨卡拷贝、micro-batch
的梯度按 1/份数 加权、一次 step 结束后后端回到调用前的设备。
"""

import threading
import unittest

import numpy as np

from aetherflow import Graph, ReferenceBackend, backward, f32
from aetherflow.backends.contracts import DeviceInfo
from aetherflow.runtime.executor import _HostCopy
from aetherflow.train import (
    Adam,
    ParameterStore,
    PipelineStage,
    PipelineTrainer,
    mse,
)


class _FakeDevices:
    """numpy 上的伪多设备后端（与 test_parallel 的同名实现同构）。"""

    def __init__(self, count=2):
        self._count = int(count)
        self._current = 0
        self.switches = []
        self._ref = ReferenceBackend()

    def enumerate_devices(self):
        return tuple(
            DeviceInfo(name=f"fake{index}", runtime=1, total_memory_bytes=1 << 20)
            for index in range(self._count)
        )

    def current_device(self):
        return self._current

    def set_device(self, index):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"设备索引必须是 int，收到 {index!r}")
        if not 0 <= index < self._count:
            raise ValueError(f"设备索引 {index} 越界")
        self._current = index
        self.switches.append(index)

    def to_array(self, value):
        return np.asarray(value)

    def to_host(self, value):
        return np.asarray(value)

    def execute(self, graph, inputs):
        return self._ref.execute(graph, inputs)


class _RecordingDevices(_FakeDevices):
    """记录 ``execute`` 与 D2H 的先后顺序；异步面用已完成的句柄模拟。

    句柄本身是同步的，但"发起"这一事件被记下来了——用例验证的正是重叠
    的**时机**：损失拷贝排进反向之前、梯度拷贝排进更早段反向之前。
    """

    def __init__(self, count=2):
        super().__init__(count)
        self.events = []

    def execute(self, graph, inputs):
        self.events.append(("execute", graph.name))
        return super().execute(graph, inputs)

    def to_host(self, value):
        self.events.append(("to_host", np.asarray(value).shape))
        return super().to_host(value)

    def to_host_async(self, value, stream=None):
        array = np.asarray(value)
        self.events.append(("host_async", array.shape))
        return _HostCopy(array)


def _store(seed=0):
    rng = np.random.default_rng(seed)
    return ParameterStore(
        {
            "w1": (rng.standard_normal((3, 5)) * 0.2).astype(np.float32),
            "b1": np.zeros((5,), dtype=np.float32),
            "w2": (rng.standard_normal((5, 1)) * 0.2).astype(np.float32),
            "b2": np.zeros((1,), dtype=np.float32),
        }
    )


def _store3(seed=0):
    rng = np.random.default_rng(seed)
    return ParameterStore(
        {
            "w1": (rng.standard_normal((3, 5)) * 0.2).astype(np.float32),
            "b1": np.zeros((5,), dtype=np.float32),
            "w2": (rng.standard_normal((5, 5)) * 0.2).astype(np.float32),
            "b2": np.zeros((5,), dtype=np.float32),
            "w3": (rng.standard_normal((5, 1)) * 0.2).astype(np.float32),
            "b3": np.zeros((1,), dtype=np.float32),
        }
    )


def _batch(total=8, seed=1):
    rng = np.random.default_rng(seed)
    return {
        "x": rng.standard_normal((total, 3)).astype(np.float32),
        "target": rng.standard_normal((total, 1)).astype(np.float32),
    }


def _whole(batch=4):
    g = Graph("whole")
    x = g.input("x", f32[batch, 3])
    w1 = g.input("w1", f32[3, 5])
    b1 = g.input("b1", f32[5])
    w2 = g.input("w2", f32[5, 1])
    b2 = g.input("b2", f32[1])
    target = g.input("target", f32[batch, 1])
    h = g.relu(g.add(g.matmul(x, w1), b1))
    g.output(mse(g, g.add(g.matmul(h, w2), b2), target), "loss")
    return g


def _whole3(batch=4):
    g = Graph("whole3")
    x = g.input("x", f32[batch, 3])
    w1 = g.input("w1", f32[3, 5])
    b1 = g.input("b1", f32[5])
    w2 = g.input("w2", f32[5, 5])
    b2 = g.input("b2", f32[5])
    w3 = g.input("w3", f32[5, 1])
    b3 = g.input("b3", f32[1])
    target = g.input("target", f32[batch, 1])
    h1 = g.relu(g.add(g.matmul(x, w1), b1))
    h2 = g.relu(g.add(g.matmul(h1, w2), b2))
    g.output(mse(g, g.add(g.matmul(h2, w3), b3), target), "loss")
    return g


def _stage0(batch=4):
    g = Graph("stage0")
    x = g.input("x", f32[batch, 3])
    w1 = g.input("w1", f32[3, 5])
    b1 = g.input("b1", f32[5])
    g.output(g.relu(g.add(g.matmul(x, w1), b1)), "h1")
    return g


def _stage_mid(batch=4):
    g = Graph("stage_mid")
    h1 = g.input("h1", f32[batch, 5])
    w2 = g.input("w2", f32[5, 5])
    b2 = g.input("b2", f32[5])
    g.output(g.relu(g.add(g.matmul(h1, w2), b2)), "h2")
    return g


def _stage_last(batch=4, hidden=5, incoming="h", weight="w3", bias="b3"):
    g = Graph("stage_last")
    h = g.input(incoming, f32[batch, hidden])
    w = g.input(weight, f32[hidden, 1])
    b = g.input(bias, f32[1])
    target = g.input("target", f32[batch, 1])
    g.output(mse(g, g.add(g.matmul(h, w), b), target), "loss")
    return g


def _stages(batch=4):
    return [
        PipelineStage(_stage0(batch), params=("w1", "b1"), output="h1"),
        PipelineStage(
            _stage_last(batch, incoming="h1", weight="w2", bias="b2"),
            params=("w2", "b2"),
            inputs=("h1",),
            output="loss",
        ),
    ]


def _run_single_card(graph, store, data, batch, micro, steps):
    """单卡整图跑 ``steps`` 步，作为唯一真值。"""
    opt = Adam(store.arrays(), lr=1e-2)
    bwd = backward(graph, wrt=[graph.find(n) for n in store.names])
    backend = ReferenceBackend()
    per = batch * micro
    for step in range(steps):
        start = step * per
        feed = store.feed(
            {
                "x": data["x"][start : start + per],
                "target": data["target"][start : start + per],
            }
        )
        backend.execute(graph, feed)
        seed = np.asarray(1.0, dtype=np.float32)
        result = backend.execute(bwd, {**feed, "dloss": seed})
        opt.step({name: result["d" + name] for name in store.names})


def _run_pipeline(stages, store, data, batch, micro, steps, devices=2):
    trainer = PipelineTrainer(
        stages,
        store,
        Adam(store.arrays(), lr=1e-2),
        backend=_FakeDevices(devices),
        devices=list(range(devices)),
    )
    total = batch * micro
    for step in range(steps):
        start = step * total
        trainer.step(
            {
                "x": data["x"][start : start + total],
                "target": data["target"][start : start + total],
            },
            micro_batches=micro,
        )
    return trainer


class PipelineNumericsTest(unittest.TestCase):
    def test_two_stages_match_single_card(self):
        batch, micro, steps = 4, 2, 3
        data = _batch(batch * micro * steps)

        reference = _store()
        _run_single_card(_whole(batch * micro), reference, data, batch, micro, steps)

        store = _store()
        _run_pipeline(_stages(batch), store, data, batch, micro, steps)

        for name in reference.names:
            np.testing.assert_allclose(
                store[name], reference[name], rtol=1e-5, atol=1e-6,
                err_msg=f"参数 {name} 与单卡整图不一致",
            )

    def test_three_stages_match_single_card(self):
        batch, micro, steps = 4, 2, 2
        data = _batch(batch * micro * steps)

        reference = _store3()
        _run_single_card(_whole3(batch * micro), reference, data, batch, micro, steps)

        stages = [
            PipelineStage(_stage0(batch), params=("w1", "b1"), output="h1"),
            PipelineStage(_stage_mid(batch), params=("w2", "b2"), inputs=("h1",), output="h2"),
            PipelineStage(
                _stage_last(batch, incoming="h2"), params=("w3", "b3"), inputs=("h2",), output="loss"
            ),
        ]
        store = _store3()
        _run_pipeline(stages, store, data, batch, micro, steps, devices=3)

        for name in reference.names:
            np.testing.assert_allclose(
                store[name], reference[name], rtol=1e-5, atol=1e-6,
                err_msg=f"参数 {name} 与单卡整图不一致",
            )

    def test_single_stage_is_degenerate_but_valid(self):
        store = _store()
        trainer = PipelineTrainer(
            [
                PipelineStage(
                    _whole(4),
                    params=("w1", "b1", "w2", "b2"),
                    output="loss",
                )
            ],
            store,
            Adam(store.arrays(), lr=1e-2),
            backend=_FakeDevices(1),
            devices=[0],
        )
        before = {name: store[name].copy() for name in store.names}
        trainer.step(_batch(4))
        for name in store.names:
            self.assertFalse(np.array_equal(before[name], store[name]))

    def test_micro_batch_one_matches_single_card(self):
        batch, micro, steps = 4, 1, 2
        data = _batch(batch * steps)
        reference = _store()
        _run_single_card(_whole(batch * micro), reference, data, batch, micro, steps)
        store = _store()
        _run_pipeline(_stages(batch), store, data, batch, micro, steps)
        for name in reference.names:
            np.testing.assert_allclose(store[name], reference[name], rtol=1e-5, atol=1e-6)


class PipelineValidationTest(unittest.TestCase):
    def _trainer(self, stages, devices=(0, 1), store=None, **kwargs):
        store = _store() if store is None else store
        return PipelineTrainer(
            stages,
            store,
            Adam(store.arrays(), lr=1e-2),
            backend=_FakeDevices(len(devices)),
            devices=list(devices),
            **kwargs,
        )

    def test_device_count_must_match_stage_count(self):
        with self.assertRaises(ValueError):
            self._trainer(self._stages(), devices=(0,))

    def _stages(self):
        return [
            PipelineStage(_stage0(4), params=("w1", "b1"), output="h1"),
            PipelineStage(
                _stage_last(4, incoming="h1", weight="w2", bias="b2"), params=("w2", "b2"), inputs=("h1",), output="loss"
            ),
        ]

    def test_input_name_must_match_previous_output(self):
        stages = list(self._stages())
        stages[1] = PipelineStage(
            _stage_last(4, incoming="h1", weight="w2", bias="b2"), params=("w2", "b2"), inputs=("wrong",), output="loss"
        )
        with self.assertRaises(ValueError):
            self._trainer(stages)

    def test_first_stage_must_not_have_input(self):
        stages = [
            PipelineStage(_stage0(4), params=("w1", "b1"), inputs=("h1",), output="h1"),
            PipelineStage(
                _stage_last(4, incoming="h1", weight="w2", bias="b2"), params=("w2", "b2"), inputs=("h1",), output="loss"
            ),
        ]
        with self.assertRaises(ValueError):
            self._trainer(stages)

    def test_parameter_must_belong_to_exactly_one_stage(self):
        """同名参数出现在两段：第二段必须当场拒绝，而不是两份槽位各更各的。"""
        g = Graph("dup")
        h1 = g.input("h1", f32[4, 5])
        w1 = g.input("w1", f32[5, 1])
        b = g.input("b", f32[1])
        target = g.input("target", f32[4, 1])
        g.output(mse(g, g.add(g.matmul(h1, w1), b), target), "loss")
        stages = [
            PipelineStage(_stage0(4), params=("w1", "b1"), output="h1"),
            PipelineStage(g, params=("w1", "b"), inputs=("h1",), output="loss"),
        ]
        with self.assertRaises(ValueError):
            self._trainer(stages)

    def test_store_and_stages_must_cover_the_same_names(self):
        store = ParameterStore(
            {
                "w1": np.zeros((3, 5), np.float32),
                "b1": np.zeros((5,), np.float32),
            }
        )
        with self.assertRaises(ValueError):
            self._trainer(self._stages(), store=store)

    def test_loss_must_be_scalar(self):
        g = Graph("bad_loss")
        h = g.input("h", f32[4, 5])
        w3 = g.input("w3", f32[5, 1])
        b3 = g.input("b3", f32[1])
        g.output(g.add(g.matmul(h, w3), b3), "loss")
        stages = [
            PipelineStage(_stage0(4), params=("w1", "b1"), output="h1"),
            PipelineStage(g, params=("w3", "b3"), inputs=("h1",), output="loss"),
        ]
        with self.assertRaises(ValueError):
            self._trainer(stages)

    def test_stage_graph_cannot_have_extra_inputs(self):
        stages = [
            PipelineStage(_stage0(4), params=("w1", "b1"), output="h1"),
            PipelineStage(
                _whole(4), params=("w2", "b2"), inputs=("h1",), output="loss"
            ),
        ]
        # _whole 的输入是 x/w1/b1/w2/b2/target，与"参数 + 段间输入"不符
        with self.assertRaises(ValueError):
            self._trainer(stages)

    def test_micro_batches_must_divide_batch(self):
        trainer = self._trainer(self._stages())
        with self.assertRaises(ValueError):
            trainer.step(_batch(9), micro_batches=2)

    def test_bad_micro_batches_is_refused(self):
        trainer = self._trainer(self._stages())
        for value in (0, -1):
            with self.assertRaises(ValueError):
                trainer.step(_batch(8), micro_batches=value)
        for value in (True, 2.0):
            with self.assertRaises(TypeError):
                trainer.step(_batch(8), micro_batches=value)

    def test_batch_shape_must_match_static_declaration(self):
        store = _store()
        trainer = self._trainer(
            [
                PipelineStage(_stage0(2), params=("w1", "b1"), output="h1"),
                PipelineStage(
                    _stage_last(2, incoming="h1", weight="w2", bias="b2"),
                    params=("w2", "b2"),
                    inputs=("h1",),
                    output="loss",
                ),
            ],
            store=store,
        )
        with self.assertRaises(ValueError):
            trainer.step(_batch(8), micro_batches=2)

    def test_missing_data_input_is_refused(self):
        trainer = self._trainer(self._stages())
        batch = _batch(8)
        batch.pop("target")
        with self.assertRaises(KeyError):
            trainer.step(batch, micro_batches=2)

    def test_device_is_restored_after_step(self):
        backend = _FakeDevices(2)
        backend.set_device(1)
        store = _store()
        trainer = PipelineTrainer(
            self._stages(),
            store,
            Adam(store.arrays(), lr=1e-2),
            backend=backend,
            devices=[0, 1],
        )
        trainer.step(_batch(8), micro_batches=2)
        self.assertEqual(backend.current_device(), 1)

    def test_activation_crosses_devices(self):
        backend = _FakeDevices(2)
        store = _store()
        trainer = PipelineTrainer(
            self._stages(),
            store,
            Adam(store.arrays(), lr=1e-2),
            backend=backend,
            devices=[0, 1],
        )
        trainer.step(_batch(4))
        self.assertIn(0, backend.switches)
        self.assertIn(1, backend.switches)


class PipelineScheduleTest(unittest.TestCase):
    def _stages3(self, batch=4):
        return [
            PipelineStage(_stage0(batch), params=("w1", "b1"), output="h1"),
            PipelineStage(
                _stage_mid(batch), params=("w2", "b2"), inputs=("h1",), output="h2"
            ),
            PipelineStage(
                _stage_last(batch, incoming="h2"),
                params=("w3", "b3"),
                inputs=("h2",),
                output="loss",
            ),
        ]

    def _make(self, stages, store, devices, schedule):
        return PipelineTrainer(
            stages,
            store,
            Adam(store.arrays(), lr=1e-2),
            backend=_FakeDevices(devices),
            devices=list(range(devices)),
            schedule=schedule,
        )

    def test_1f1b_matches_gpipe(self):
        data = _batch(32)
        stores = {}
        for schedule in ("gpipe", "1f1b", "sequential"):
            store = _store3()
            trainer = self._make(self._stages3(), store, 3, schedule)
            for step in range(2):
                trainer.step(
                    {
                        "x": data["x"][step * 16 : step * 16 + 16],
                        "target": data["target"][step * 16 : step * 16 + 16],
                    },
                    micro_batches=4,
                )
            stores[schedule] = store
        for name in stores["gpipe"].names:
            for schedule in ("1f1b", "sequential"):
                np.testing.assert_allclose(
                    stores[schedule][name],
                    stores["gpipe"][name],
                    rtol=1e-6,
                    atol=1e-7,
                    err_msg=(
                        f"{schedule} 与 gpipe 的 {name} 不一致："
                        "换的是调度顺序，不该换数值"
                    ),
                )

    def test_sequential_peak_is_one(self):
        store = _store3()
        trainer = self._make(self._stages3(), store, 3, "sequential")
        trainer.step(_batch(16), micro_batches=4)
        self.assertEqual(trainer.last_resident_peak, 1)

    def test_gpipe_peak_equals_micro_batches(self):
        store = _store3()
        trainer = self._make(self._stages3(), store, 3, "gpipe")
        trainer.step(_batch(16), micro_batches=4)
        self.assertEqual(trainer.last_resident_peak, 4)

    def test_1f1b_peak_is_stages_minus_one(self):
        store = _store3()
        trainer = self._make(self._stages3(), store, 3, "1f1b")
        trainer.step(_batch(16), micro_batches=4)
        # 三段、四份：预热两份，稳态里始终只有两份"前向已完、反向未做"
        self.assertEqual(trainer.last_resident_peak, 2)

    def test_1f1b_peak_capped_by_micro_batches(self):
        store = _store3()
        trainer = self._make(self._stages3(), store, 3, "1f1b")
        trainer.step(_batch(4), micro_batches=1)
        # 只有一份时预热 0 份：前向完立刻反向，驻留峰值就是 1
        self.assertEqual(trainer.last_resident_peak, 1)

    def test_single_stage_1f1b(self):
        store = _store()
        trainer = PipelineTrainer(
            [
                PipelineStage(
                    _whole(4),
                    params=("w1", "b1", "w2", "b2"),
                    output="loss",
                )
            ],
            store,
            Adam(store.arrays(), lr=1e-2),
            backend=_FakeDevices(1),
            devices=[0],
            schedule="1f1b",
        )
        before = {name: store[name].copy() for name in store.names}
        trainer.step(_batch(8), micro_batches=2)
        self.assertEqual(trainer.last_resident_peak, 1)
        for name in store.names:
            self.assertFalse(np.array_equal(before[name], store[name]))

    def test_unknown_schedule_is_refused(self):
        store = _store()
        with self.assertRaises(ValueError):
            self._make(_stages(), store, 2, "interleaved")


class PipelineOverlapTest(unittest.TestCase):
    """拷贝的重叠：发起时机推到真正需要取值之前，不与计算串成一条队。"""

    def _stages3(self, batch=4):
        return [
            PipelineStage(_stage0(batch), params=("w1", "b1"), output="h1"),
            PipelineStage(
                _stage_mid(batch), params=("w2", "b2"), inputs=("h1",), output="h2"
            ),
            PipelineStage(
                _stage_last(batch, incoming="h2"),
                params=("w3", "b3"),
                inputs=("h2",),
                output="loss",
            ),
        ]

    def _trainer(self, backend):
        store = _store3()
        return PipelineTrainer(
            self._stages3(),
            store,
            Adam(store.arrays(), lr=1e-2),
            backend=backend,
            devices=[0, 1, 2],
        )

    def test_loss_copy_is_issued_before_backward(self):
        backend = _RecordingDevices(3)
        trainer = self._trainer(backend)
        trainer.step(_batch(4), micro_batches=1)
        events = backend.events
        forward_last = events.index(("execute", "stage_last"))
        backward_last = events.index(("execute", "stage_last_backward"))
        copies = [i for i, event in enumerate(events) if event[0] == "host_async"]
        # 第一份、唯一一份前向结束后，紧接着发起的拷贝就是损失
        self.assertEqual(copies[0], forward_last + 1)
        # 取值推迟到反向之后：拷贝排进了最后一段反向之前
        self.assertLess(copies[0], backward_last)

    def test_gradient_copies_overlap_earlier_stage_backward(self):
        backend = _RecordingDevices(3)
        trainer = self._trainer(backend)
        trainer.step(_batch(4), micro_batches=1)
        events = backend.events
        positions = [
            i
            for i, event in enumerate(events)
            if event[0] == "execute" and event[1].endswith("_backward")
        ]
        self.assertEqual(len(positions), 3)
        # 每段反向 execute 之后、下一段反向 execute 之前，发起本段两个参数的
        # D2H；它并不在这里等待，而是与更早段的反向计算重叠。
        for index, start in enumerate(positions):
            end = positions[index + 1] if index + 1 < len(positions) else len(events)
            copies = [e for e in events[start + 1 : end] if e[0] == "host_async"]
            self.assertEqual(len(copies), 2)
        # 三段的两个参数，加上一次损失：全部是"发起"而不是同步拷贝
        self.assertEqual(
            sum(1 for event in events if event[0] == "host_async"), 1 + 2 * 3
        )

    def test_overlap_does_not_change_numerics(self):
        """异步面只是把同步点后移；参数更新必须与逐段同步拷贝一致。"""
        data = _batch(4)
        stores = {}
        for label, backend in (("sync", _FakeDevices(3)), ("async", _RecordingDevices(3))):
            store = _store3()
            trainer = PipelineTrainer(
                self._stages3(),
                store,
                Adam(store.arrays(), lr=1e-2),
                backend=backend,
                devices=[0, 1, 2],
            )
            trainer.step(data, micro_batches=1)
            stores[label] = store
        for name in stores["sync"].names:
            np.testing.assert_allclose(
                stores["async"][name],
                stores["sync"][name],
                rtol=1e-6,
                atol=1e-7,
                err_msg=f"重叠改动了 {name}：拷贝时机不应影响数值",
            )


class _GateDevices(_FakeDevices):
    """在"段 0 的第二份前向"与"段 1 的第一份前向"架一道双人闸。

    这两个动作没有先后依赖（前者不依赖任何段，后者的上游是段 0 的**第一**
    份前向），所以只有两个段的工作线程真并发时，闸才会同时等到两个人。
    串行实现会在这里超时——这正是本用例要区分的。
    """

    def __init__(self, count=3, timeout=5.0):
        super().__init__(count)
        self.gate = threading.Barrier(2, timeout=timeout)
        self.seen = {}
        self.lock = threading.Lock()
        self.met = []

    def execute(self, graph, inputs):
        with self.lock:
            count = self.seen.get(graph.name, 0) + 1
            self.seen[graph.name] = count
        if (graph.name, count) in (("stage0", 2), ("stage_mid", 1)):
            self.met.append((graph.name, threading.current_thread().name))
            self.gate.wait()
        return super().execute(graph, inputs)


class _ExplodingDevices(_FakeDevices):
    """第一次中间段前向正常，第二次抛错；用来验证异常能从工作线程抛回。"""

    def __init__(self, count=3):
        super().__init__(count)
        self.seen = {}
        self.lock = threading.Lock()

    def execute(self, graph, inputs):
        with self.lock:
            count = self.seen.get(graph.name, 0) + 1
            self.seen[graph.name] = count
        if graph.name == "stage_mid" and count == 2:
            raise RuntimeError("中间段第二次前向失败")
        return super().execute(graph, inputs)


class PipelineConcurrencyTest(unittest.TestCase):
    """``concurrent=True``：段级真并发，但数值与串行逐位一致。"""

    def _stages3(self, batch=4):
        return [
            PipelineStage(_stage0(batch), params=("w1", "b1"), output="h1"),
            PipelineStage(
                _stage_mid(batch), params=("w2", "b2"), inputs=("h1",), output="h2"
            ),
            PipelineStage(
                _stage_last(batch, incoming="h2"),
                params=("w3", "b3"),
                inputs=("h2",),
                output="loss",
            ),
        ]

    def _make(self, store, schedule, backend=None, concurrent=True):
        return PipelineTrainer(
            self._stages3(),
            store,
            Adam(store.arrays(), lr=1e-2),
            backend=_FakeDevices(3) if backend is None else backend,
            devices=[0, 1, 2],
            schedule=schedule,
            concurrent=concurrent,
        )

    def test_matches_serial_bitwise_for_every_schedule(self):
        batch, micro, steps = 4, 2, 2
        data = _batch(batch * micro * steps)
        for schedule in ("sequential", "gpipe", "1f1b"):
            serial_store = _store3()
            serial = self._make(serial_store, schedule, concurrent=False)
            concurrent_store = _store3()
            trainer = self._make(concurrent_store, schedule)
            for step in range(steps):
                start = step * batch * micro
                piece = {
                    "x": data["x"][start : start + batch * micro],
                    "target": data["target"][start : start + batch * micro],
                }
                serial_loss = serial.step(piece, micro_batches=micro)
                loss = trainer.step(piece, micro_batches=micro)
                self.assertEqual(loss, serial_loss, msg=f"{schedule} 第 {step} 步损失不同")
                self.assertEqual(
                    trainer.last_resident_peak,
                    serial.last_resident_peak,
                    msg=f"{schedule} 的驻留峰值与串行不同",
                )
            for name in serial_store.names:
                self.assertTrue(
                    np.array_equal(concurrent_store[name], serial_store[name]),
                    msg=f"{schedule} 的 {name} 与串行不逐位一致",
                )

    def test_stages_really_overlap(self):
        # gpipe 的段内顺序是"先全前向"：段 0 的第二份前向与段 1 的第一份
        # 前向互不依赖，必须能同时进入 execute。
        backend = _GateDevices(3)
        store = _store3()
        trainer = self._make(store, "gpipe", backend=backend)
        trainer.step(_batch(8), micro_batches=2)
        self.assertEqual(len(backend.met), 2, msg="两段没有在闸上会合")
        self.assertNotEqual(backend.met[0][1], backend.met[1][1], msg="两个动作跑在同一线程上")

    def test_worker_exception_propagates_and_does_not_step(self):
        backend = _ExplodingDevices(3)
        store = _store3()
        before = {name: store[name].copy() for name in store.names}
        trainer = self._make(store, "gpipe", backend=backend)
        with self.assertRaisesRegex(RuntimeError, "中间段第二次前向失败"):
            trainer.step(_batch(8), micro_batches=2)
        for name in store.names:
            np.testing.assert_array_equal(store[name], before[name])
        self.assertEqual(backend.current_device(), 0, msg="失败后没有回到调用前的设备")

    def test_workers_switch_all_devices_and_restore_origin(self):
        backend = _FakeDevices(3)
        store = _store3()
        trainer = self._make(store, "1f1b", backend=backend)
        trainer.step(_batch(8), micro_batches=2)
        self.assertEqual(set(backend.switches), {0, 1, 2})
        self.assertEqual(backend.current_device(), 0)

    def test_concurrent_must_be_bool(self):
        store = _store3()
        with self.assertRaises(TypeError):
            PipelineTrainer(
                self._stages3(),
                store,
                Adam(store.arrays(), lr=1e-2),
                backend=_FakeDevices(3),
                devices=[0, 1, 2],
                concurrent="yes",
            )


if __name__ == "__main__":
    unittest.main()
