"""DP / TP / PP 的组合验证：哪两维能拼、拼出来的数与单卡是否一致。

三个部件各自都有单卡对拍（``test_parallel`` / ``test_pipeline`` /
``test_tensor_parallel``），这里只回答组合问题。现有实现都是**单进程串行**：

- 数据并行（``DataParallelTrainer``）：每卡一份完整参数，切第 0 维，梯度平均；
- 流水并行（``PipelineTrainer``）：每段独占一张卡，段间只传一个同名张量；
- 张量并行（``TensorParallelBlock``）：按头 / 中间维切参数，前向做两次
  ``all_reduce``，**没有反向入口**。

因此"3D 并行"在这一层不是"一个调度器同时开三个维度"：真正的三维需要多进程、
2D/3D 通信组、TP 分片梯度与 PP 段梯度之间的归约顺序约定，单进程串行拼出来
只是"看起来像 3D"。这里钉住两条**确实成立**的组合：

1. DP × PP：两份参数副本各跑一条两段流水，每步后参数取平均，与单卡整图
   在同一个全批上的一步 SGD 相同。前提是 SGD——参数平均与梯度平均只有在
   更新对参数线性时才等价，Adam 下必须 allreduce 梯度（见 README 的限制）。
2. TP × PP：第一段用张量并行前向，第二段用普通 dense 段，串起来与"两段都
   dense"的前向一致。

拼不进去的地方也写在这里：TP 没有反向，所以含 TP 的组合只能做推理；PP 每段
只能独占一张卡，所以"段内再数据并行"没有入口。
"""

import threading
import unittest

import numpy as np

from aetherflow import Graph, ReferenceBackend, backward, f32
from aetherflow.backends.contracts import DeviceInfo
from aetherflow.models.transformer import BlockSpec, build_transformer_block
from aetherflow.train import (
    LoopbackWorld,
    ParameterStore,
    PipelineStage,
    PipelineTrainer,
    SGD,
    mse,
)
from aetherflow.train.tensor_parallel import TensorParallelBlock


class _FakeDevices:
    """numpy 上的伪多设备后端：数组就是 numpy，"设备"只记录索引。"""

    def __init__(self, count):
        self._count = int(count)
        self._current = 0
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

    def to_array(self, value):
        return np.asarray(value)

    def to_host(self, value):
        return np.asarray(value)

    def execute(self, graph, inputs):
        return self._ref.execute(graph, inputs)


# --------------------------------------------------------------------------
# DP × PP
# --------------------------------------------------------------------------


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


def _stage0(batch):
    g = Graph("stage0")
    x = g.input("x", f32[batch, 3])
    w1 = g.input("w1", f32[3, 5])
    b1 = g.input("b1", f32[5])
    g.output(g.relu(g.add(g.matmul(x, w1), b1)), "h1")
    return g


def _stage_last(batch):
    g = Graph("stage_last")
    h1 = g.input("h1", f32[batch, 5])
    w2 = g.input("w2", f32[5, 1])
    b2 = g.input("b2", f32[1])
    target = g.input("target", f32[batch, 1])
    g.output(mse(g, g.add(g.matmul(h1, w2), b2), target), "loss")
    return g


def _stages(batch):
    return [
        PipelineStage(_stage0(batch), params=("w1", "b1"), output="h1"),
        PipelineStage(
            _stage_last(batch),
            params=("w2", "b2"),
            inputs=("h1",),
            output="loss",
        ),
    ]


def _whole(batch):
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


def _single_card(store, x, target, steps, lr):
    """单卡整图 SGD：每一步都用完整 batch。"""
    g = _whole(x.shape[0])
    backend = ReferenceBackend()
    opt = SGD(store.arrays(), lr=lr)
    bwd = backward(g, wrt=[g.find(name) for name in store.names])
    for _ in range(steps):
        feed = store.feed({"x": x, "target": target})
        backend.execute(g, feed)
        grads = backend.execute(bwd, {**feed, "dloss": np.asarray(1.0, np.float32)})
        opt.step({name: grads["d" + name] for name in store.names})


def _dp_over_pp(stores, batch, x, target, steps, micro, lr):
    """两份流水副本各跑一半 batch，每步后参数平均。

    每一步都重建 ``PipelineTrainer``：它在 step 结束时缓存了设备上的参数
    （``_params_on``），外部改 store 不会自动同步；重建是最小、最不容易错的
    做法。这个限制本身也说明"DP 包 PP"不是一个可长期使用的组合入口。
    """
    backend = _FakeDevices(2 * 2)
    if batch % micro:
        raise ValueError(f"batch={batch} 不能被 micro_batches={micro} 整除")
    chunk = batch // micro
    for _ in range(steps):
        trainers = [
            PipelineTrainer(
                _stages(chunk),
                stores[index],
                SGD(stores[index].arrays(), lr=lr),
                backend=backend,
                devices=[2 * index, 2 * index + 1],
            )
            for index in range(2)
        ]
        for index, trainer in enumerate(trainers):
            part = slice(index * batch, (index + 1) * batch)
            trainer.step(
                {"x": x[part], "target": target[part]}, micro_batches=micro
            )
        for name in stores[0].names:
            mean = (stores[0][name] + stores[1][name]) * 0.5
            stores[0][name] = mean
            # 两个 store 必须各自持有一份拷贝：共用同一个数组时，下一步的
            # 原地更新会同时改掉另一份副本，等于把同一次更新做了两遍。
            stores[1][name] = mean.copy()


class TestDataParallelTimesPipeline(unittest.TestCase):
    def test_two_replicas_of_two_stages_match_full_batch(self):
        """DP=2、PP=2、micro=2 的参数与单卡全批一步相同（SGD）。

        每份副本只看一半样本、每份再切两个 micro-batch；只要"每份均值"与
        "整批均值"的口径接得上，参数平均后就该与整批一步完全一致。
        """
        for micro in (1, 2):
            with self.subTest(micro=micro):
                batch = 4
                steps = 2
                data = np.random.default_rng(21)
                x = data.standard_normal((2 * batch, 3)).astype(np.float32)
                target = data.standard_normal((2 * batch, 1)).astype(np.float32)

                reference = _store()
                _single_card(reference, x, target, steps, lr=0.1)

                stores = [_store(), _store()]
                _dp_over_pp(stores, batch, x, target, steps, micro, lr=0.1)

                for name in reference.names:
                    np.testing.assert_allclose(
                        stores[0][name],
                        reference[name],
                        rtol=1e-5,
                        atol=1e-6,
                        err_msg=f"参数 {name} 与单卡整图不一致（micro={micro}）",
                    )

    def test_replicas_stay_bitwise_identical_after_averaging(self):
        """两份副本起点相同、数据相同 → 平均后逐位不变，而不是慢慢漂移。"""
        batch = 4
        data = np.random.default_rng(22)
        x = data.standard_normal((2 * batch, 3)).astype(np.float32)
        target = data.standard_normal((2 * batch, 1)).astype(np.float32)
        stores = [_store(), _store()]
        _dp_over_pp(stores, batch, x, target, steps=1, micro=2, lr=0.1)
        for name in stores[0].names:
            np.testing.assert_array_equal(stores[0][name], stores[1][name])


# --------------------------------------------------------------------------
# TP × PP
# --------------------------------------------------------------------------


def _dense_params(spec, seed):
    rng = np.random.default_rng(seed)
    return {
        name: (rng.standard_normal(shape) * 0.2).astype(np.float32)
        for name, shape in spec.param_shapes.items()
    }


def _dense_block(spec, params, x):
    g = Graph("dense")
    _, out = build_transformer_block(g, spec)
    g.output(out, "y")
    feed = {"x": np.asarray(x)}
    feed.update(params)
    return ReferenceBackend().execute(g, feed)["y"]


def _tp_block(spec, params, x, world):
    blocks = [TensorParallelBlock(spec, rank, world) for rank in range(world)]
    per_rank = {block.rank: block.split_dense(params) for block in blocks}
    world_obj = LoopbackWorld(world)
    results = {}
    errors = []

    def work(block):
        try:
            results[block.rank] = block.run(
                world_obj.collective(block.rank), x, per_rank[block.rank]
            )
        except BaseException as exc:  # noqa: BLE001 - 把首个异常带回主线程
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(block,)) for block in blocks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)
        if thread.is_alive():
            raise AssertionError("张量并行的 rank 线程没有在 30 秒内结束")
    if errors:
        raise errors[0]
    return results[0]


class TestTensorParallelTimesPipeline(unittest.TestCase):
    spec = BlockSpec(d_model=16, num_heads=4, d_ff=32, batch=2, seq=8)

    def _input(self):
        rng = np.random.default_rng(31)
        return rng.standard_normal(
            (self.spec.batch, self.spec.seq, self.spec.d_model)
        ).astype(np.float32)

    def test_tp_stage_then_dense_stage_matches_two_dense_stages(self):
        """PP 的第一段换成张量并行，第二段仍 dense，端到端前向一致。"""
        first = _dense_params(self.spec, seed=41)
        second = _dense_params(self.spec, seed=42)
        x = self._input()

        y1_tp = _tp_block(self.spec, first, x, world=2)
        got = _dense_block(self.spec, second, y1_tp)
        want = _dense_block(self.spec, second, _dense_block(self.spec, first, x))

        self.assertEqual(got.shape, want.shape)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

    def test_tp_world_one_is_the_dense_stage(self):
        """world=1 是退化情形：该段没有通信，输出与 dense 逐位相同。"""
        params = _dense_params(self.spec, seed=43)
        x = self._input()
        np.testing.assert_array_equal(
            _tp_block(self.spec, params, x, world=1),
            _dense_block(self.spec, params, x),
        )


if __name__ == "__main__":
    unittest.main()
