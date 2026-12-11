"""``Trainer(host_module=...)`` 的验收测试。

主机模块模式让 ``Trainer`` 只做"累积 → 钩子 → 调度 → 优化器"的编排，前向 /
反向 / 损失由模块提供。判据：

1. 单步结果与手算的 SGD 一致；
2. 固定 batch 训练若干步损失下降；
3. 累积与 ``grad_hook`` 与图模式同语义（窗口未满不更新、钩子返回 None 跳过）；
4. 参数表不一致、缺方法、与 ``graph`` 同时给、``snapshot`` 都有显式拒绝。
"""

from __future__ import annotations

import unittest

import numpy as np

from aetherflow.train import (
    ParameterStore,
    SGD,
    Trainer,
)


class _LinearModule:
    """最小的主机模块：``y = x @ w + b``，MSE 损失与解析梯度。"""

    def __init__(self, store):
        self.store = store

    def parameters(self):
        return self.store.arrays()

    def train_step(self, batch):
        x = np.asarray(batch["x"])
        target = np.asarray(batch["y"])
        w = self.store["w"]
        b = self.store["b"]
        y = x @ w + b
        diff = y - target
        loss = float(np.mean(diff * diff))
        dy = (2.0 / diff.size) * diff
        grads = {"w": x.T @ dy, "b": dy.sum(axis=0)}
        return loss, grads


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    store = ParameterStore(
        {
            "w": rng.standard_normal((3, 2)).astype(np.float32),
            "b": rng.standard_normal((2,)).astype(np.float32),
        }
    )
    opt = SGD(store.arrays(), lr=0.1)
    module = _LinearModule(store)
    return store, opt, module


def _batch(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "x": rng.standard_normal((4, 3)).astype(np.float32),
        "y": np.zeros((4, 2), dtype=np.float32),
    }


class TestHostModule(unittest.TestCase):
    def test_single_step_matches_manual_sgd(self):
        store, opt, module = _setup(seed=1)
        before = {name: np.array(arr, copy=True) for name, arr in store.arrays().items()}
        batch = _batch(1)
        trainer = Trainer(None, store, opt, host_module=module)
        loss = trainer.step(batch)
        # 手算：y = x@w+b，loss = mean((y-0)^2)，dy = 2(y-0)/N
        x = batch["x"]
        w0 = before["w"]
        b0 = before["b"]
        y = x @ w0 + b0
        manual_loss = float(np.mean(y * y))
        self.assertAlmostEqual(loss, manual_loss, places=6)
        dy = (2.0 / y.size) * y
        expected_w = w0 - 0.1 * (x.T @ dy)
        expected_b = b0 - 0.1 * dy.sum(axis=0)
        np.testing.assert_allclose(store["w"], expected_w, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(store["b"], expected_b, rtol=1e-5, atol=1e-6)
        self.assertEqual(trainer.steps, 1)

    def test_loss_decreases(self):
        store, opt, module = _setup(seed=2)
        trainer = Trainer(None, store, opt, host_module=module)
        batch = _batch(2)
        losses = [trainer.step(batch) for _ in range(40)]
        self.assertLess(losses[-1], losses[0] * 0.5)

    def test_accumulation_waits_for_window(self):
        store, opt, module = _setup(seed=3)
        batch = _batch(3)
        trainer = Trainer(None, store, opt, host_module=module, accumulate_steps=2)
        before = np.array(store["w"], copy=True)
        trainer.step(batch)
        # 窗口未满：参数不动
        np.testing.assert_array_equal(store["w"], before)
        trainer.step(batch)
        self.assertEqual(trainer.steps, 2)
        self.assertFalse(np.array_equal(store["w"], before))

    def test_grad_hook_can_skip_update(self):
        store, opt, module = _setup(seed=4)
        batch = _batch(4)
        trainer = Trainer(
            None, store, opt, host_module=module, grad_hook=lambda grads: None
        )
        before = np.array(store["w"], copy=True)
        trainer.step(batch)
        np.testing.assert_array_equal(store["w"], before)

    def test_schedule_writes_lr_before_update(self):
        class _Fixed:
            def __init__(self):
                self.seen = []

            def lr_at(self, step):
                self.seen.append(step)
                return 0.25

        store, opt, module = _setup(seed=5)
        schedule = _Fixed()
        trainer = Trainer(None, store, opt, host_module=module, schedule=schedule)
        trainer.step(_batch(5))
        self.assertEqual(opt.lr, 0.25)
        self.assertEqual(schedule.seen, [0])


class TestRejects(unittest.TestCase):
    def test_graph_and_module_are_exclusive(self):
        from aetherflow import Graph

        store, opt, module = _setup(seed=6)
        graph = Graph("empty")
        with self.assertRaises(ValueError):
            Trainer(graph, store, opt, host_module=module)

    def test_module_must_match_store(self):
        store, opt, module = _setup(seed=7)
        wrong = ParameterStore({"w": np.zeros((3, 2), np.float32)})
        class _Wrong:
            def parameters(self):
                return wrong.arrays()

            def train_step(self, batch):
                return 0.0, {"w": np.zeros((3, 2), np.float32)}

        with self.assertRaises(ValueError):
            Trainer(None, store, opt, host_module=_Wrong())

    def test_module_needs_methods(self):
        store, opt, _ = _setup(seed=8)
        with self.assertRaises(TypeError):
            Trainer(None, store, opt, host_module=object())

    def test_snapshot_is_refused(self):
        store, opt, module = _setup(seed=9)
        trainer = Trainer(None, store, opt, host_module=module)
        with self.assertRaises(RuntimeError):
            trainer.snapshot()
        # sync_to_host 是空操作
        trainer.sync_to_host()


if __name__ == "__main__":
    unittest.main()
