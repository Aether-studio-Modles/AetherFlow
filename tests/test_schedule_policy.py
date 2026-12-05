"""执行期调度策略（5.333）：配置库按形状命中并接到 launch 上。

这一组在没有 GPU 的机器上钉住三件事：

1. 库的命中判据与离线写库脚本用的是**同一个**签名函数（否则库里有记录、
   运行时却永远不命中）；
2. 优先级：显式 ``set_tuning`` → 构造参数 ``block`` → 配置库 → 自动；
3. 坏记录（非 2 的幂、非正整数）明确报错，不静默退回默认。
"""

import json
import unittest

from types import SimpleNamespace

import numpy as np

from aetherflow.backends.device_backend import DeviceBackend
from aetherflow.backends.device_linear import _LinearMixin
from aetherflow.tuning import ConfigStore, SchedulePolicy, TuningRecord
from aetherflow.tuning.signature import (
    block_signature,
    conv2d_signature,
    matmul_signature,
)
from benchmarks.tune import TUNE_CASES, _mismatch


class _FakeDevice:
    def __init__(self, name):
        self.name = name


class _FakeBackend:
    """只提供 ``from_backend`` 需要的两项：名字与设备信息。"""

    name = "cuda"

    def __init__(self, device="RTX 2080 Ti"):
        self._device = device

    def device_info(self):
        return _FakeDevice(self._device)


class _Wrapper:
    def __init__(self, inner):
        self.inner = inner


def _record(op, signature, config, *, backend="cuda", device="RTX 2080 Ti"):
    return TuningRecord(
        backend=backend,
        device=device,
        op=op,
        signature=signature,
        config=config,
        median_ms=1.0,
    )


def _bare_backend(store=None, *, block=None, name="cuda"):
    """绕过构造的 ``DeviceBackend``：只装 ``_launch_block`` 用到的字段。

    这里刻意不启动硬件——要验证的是"优先级对不对"，不是"这张卡快不快"。
    """
    backend = object.__new__(DeviceBackend)
    backend.name = name
    backend.block = block
    backend.sm_count = 4
    backend._blocks = {}
    backend._launch_cache = {}
    backend._conv_tile = None
    backend._conv_roc = None
    backend._conv_cb = None
    backend.conv_impl = "auto"
    backend._conv_impl_base = "auto"
    backend._config_epoch = 0
    backend._graph_plans = {}
    backend._graph_failures = {}
    backend._schedule_policy = None
    backend.matmul_mode = "auto"
    backend._matmul_mode_base = "auto"
    backend.device_info = lambda: _FakeDevice("RTX 2080 Ti")
    if store is not None:
        backend.set_schedule(store)
    return backend


class TestSignatures(unittest.TestCase):
    def test_block_signature_has_only_work_and_vec(self):
        self.assertEqual(block_signature("add", work=4096), {"work": 4096, "vec": 1})
        self.assertEqual(
            block_signature("add", work=4096, vec=4), {"work": 4096, "vec": 4}
        )

    def test_block_signature_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            block_signature("", work=1)
        with self.assertRaises(ValueError):
            block_signature("add", work=-1)
        with self.assertRaises(ValueError):
            block_signature("add", work=1, vec=0)

    def test_conv2d_signature_is_stable_across_tuple_and_list(self):
        left = conv2d_signature((2, 3, 8, 8), (4, 3, 3, 3), stride=(2, 2), dtype="f32")
        right = conv2d_signature([2, 3, 8, 8], [4, 3, 3, 3], stride=[2, 2], dtype="f32")
        self.assertEqual(left, right)
        # 配置库按规范 JSON 比较签名：往返一次不能变成另一种东西
        self.assertEqual(json.loads(json.dumps(left)), left)
        self.assertEqual(left["stride"], [2, 2])
        self.assertEqual(left["groups"], 1)

    def test_conv2d_signature_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            conv2d_signature((2, 3, 8), (4, 3, 3, 3))
        with self.assertRaises(ValueError):
            conv2d_signature((2, 3, 8, 8), (4, 3, 3, 3), stride=(2,))
        with self.assertRaises(ValueError):
            conv2d_signature((2, 3, 8, 8), (4, 3, 3, 3), groups=0)

    def test_matmul_signature_keeps_batch_shape(self):
        left = matmul_signature((2, 1, 4, 5), [2, 3, 5, 6], dtype="float32")
        right = matmul_signature((6, 4, 5), (6, 5, 6), dtype="float32")
        self.assertEqual(left, {"dtype": "float32", "a": [2, 1, 4, 5], "b": [2, 3, 5, 6]})
        # 同样的 M/N/K 与 batch 元素数，批量维结构不同就是不同签名：
        # (2,3) 与 (6,) 的广播语义不一样，测出来的配置不能互相命中。
        self.assertNotEqual(left, right)
        self.assertEqual(json.loads(json.dumps(left)), left)

    def test_matmul_signature_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            matmul_signature((4,), (4, 6))
        with self.assertRaises(ValueError):
            matmul_signature((4, 5), (5,))
        with self.assertRaises(ValueError):
            matmul_signature((4, 5), (6, 7))


class TestSchedulePolicy(unittest.TestCase):
    def _store(self, **config):
        store = ConfigStore()
        store.put(
            _record("add", block_signature("add", work=4096), config or {"block": 256})
        )
        return store

    def test_lookup_hits(self):
        policy = SchedulePolicy.from_backend(_FakeBackend(), self._store())
        self.assertEqual(policy.backend, "cuda")
        self.assertEqual(policy.device, "RTX 2080 Ti")
        self.assertEqual(policy.lookup("add", block_signature("add", work=4096)), {"block": 256})

    def test_lookup_miss(self):
        policy = SchedulePolicy.from_backend(_FakeBackend(), self._store())
        self.assertIsNone(policy.lookup("add", block_signature("add", work=1024)))
        self.assertEqual(policy.stats()["miss"], 1)

    def test_disabled_lookup_is_not_a_miss(self):
        store = self._store()
        policy = SchedulePolicy.from_backend(_FakeBackend(), store, enabled=False)
        self.assertIsNone(policy.lookup("add", block_signature("add", work=4096)))
        self.assertEqual(policy.stats()["lookup"], 0)
        # 关掉之后可以再打开，不需要重建
        policy.enabled = True
        self.assertEqual(policy.lookup("add", block_signature("add", work=4096)), {"block": 256})

    def test_repeated_lookup_is_cached(self):
        policy = SchedulePolicy.from_backend(_FakeBackend(), self._store())
        first = policy.lookup("add", block_signature("add", work=4096))
        second = policy.lookup("add", block_signature("add", work=4096))
        self.assertEqual(first, second)
        self.assertIsNot(first, second)  # 副本：调用方改写不能污染缓存
        stats = policy.stats()
        self.assertEqual(stats["lookup"], 2)
        self.assertEqual(stats["hit"], 1)
        self.assertEqual(stats["cached"], 1)

    def test_empty_signature_is_rejected(self):
        policy = SchedulePolicy.from_backend(_FakeBackend(), self._store())
        with self.assertRaises(ValueError):
            policy.lookup("add", {})

    def test_from_backend_strips_wrapper(self):
        policy = SchedulePolicy.from_backend(_Wrapper(_FakeBackend()), self._store())
        self.assertEqual(policy.backend, "cuda")

    def test_from_backend_device_override(self):
        policy = SchedulePolicy.from_backend(_FakeBackend(), self._store(), device="别的卡")
        self.assertEqual(policy.device, "别的卡")
        self.assertIsNone(policy.lookup("add", block_signature("add", work=4096)))

    def test_missing_device_info_becomes_unknown(self):
        class _NoInfo:
            name = "cuda"

        policy = SchedulePolicy.from_backend(_NoInfo(), self._store())
        self.assertEqual(policy.device, "unknown")

    def test_invalid_arguments(self):
        with self.assertRaises(TypeError):
            SchedulePolicy({}, backend="cuda", device="x")
        with self.assertRaises(ValueError):
            SchedulePolicy(ConfigStore(), backend="", device="x")
        with self.assertRaises(ValueError):
            SchedulePolicy(ConfigStore(), backend="cuda", device="")

    def test_overlay_overrides_known_keys(self):
        policy = SchedulePolicy.from_backend(_FakeBackend(), ConfigStore())
        merged = policy.overlay(
            {"tile_w": 32, "roc": 4}, {"tile_w": None, "roc": None, "cb": None}
        )
        self.assertEqual(merged, {"tile_w": 32, "roc": 4, "cb": None})

    def test_overlay_ignores_unknown_keys(self):
        policy = SchedulePolicy.from_backend(_FakeBackend(), ConfigStore())
        merged = policy.overlay({"block": 128, "grid": 8}, {"block": None})
        self.assertEqual(merged, {"block": 128})
        self.assertEqual(policy.stats()["unknown"], 1)

    def test_overlay_rejects_bad_values(self):
        """库里的记录等于预置的调优覆盖：写坏了要在应用时暴露。"""
        policy = SchedulePolicy.from_backend(_FakeBackend(), ConfigStore())
        for value in (0, -4, True, 1.5, "128"):
            with self.assertRaises(ValueError):
                policy.overlay({"block": value}, {"block": None})

    def test_none_in_overlay_means_auto(self):
        policy = SchedulePolicy.from_backend(_FakeBackend(), ConfigStore())
        self.assertEqual(policy.overlay({"block": None}, {"block": 128}), {"block": None})

    def test_overlay_string_kind(self):
        """``impl`` 是字符串键：不能按"正整数"校验（5.37）。"""
        policy = SchedulePolicy.from_backend(_FakeBackend(), ConfigStore())
        merged = policy.overlay(
            {"impl": "implicit"},
            {"impl": None, "tile_w": None},
            kinds={"impl": str},
        )
        self.assertEqual(merged, {"impl": "implicit", "tile_w": None})
        self.assertEqual(
            policy.overlay({"impl": None}, {"impl": "tiled"}, kinds={"impl": str}),
            {"impl": None},
        )

    def test_overlay_string_kind_rejects_bad_values(self):
        policy = SchedulePolicy.from_backend(_FakeBackend(), ConfigStore())
        for value in ("", 128, True, 1.5):
            with self.assertRaises(ValueError):
                policy.overlay({"impl": value}, {"impl": None}, kinds={"impl": str})

    def test_overlay_int_keys_keep_old_check_with_kinds(self):
        """声明了 ``impl`` 是字符串，不影响同一份记录里整型键的校验。"""
        policy = SchedulePolicy.from_backend(_FakeBackend(), ConfigStore())
        with self.assertRaises(ValueError):
            policy.overlay(
                {"impl": "tiled", "tile_w": 0},
                {"impl": None, "tile_w": None},
                kinds={"impl": str},
            )


class TestBackendWiring(unittest.TestCase):
    def test_launch_block_uses_store_when_auto(self):
        store = ConfigStore()
        store.put(_record("add", block_signature("add", work=4096), {"block": 128}))
        backend = _bare_backend(store)
        self.assertEqual(backend._launch_block("add", 4096), 128)

    def test_explicit_tuning_wins_over_store(self):
        store = ConfigStore()
        store.put(_record("add", block_signature("add", work=4096), {"block": 128}))
        backend = _bare_backend(store)
        backend._blocks["add"] = 512
        self.assertEqual(backend._launch_block("add", 4096), 512)

    def test_constructor_block_wins_over_store(self):
        store = ConfigStore()
        store.put(_record("add", block_signature("add", work=4096), {"block": 128}))
        backend = _bare_backend(store, block=1024)
        self.assertEqual(backend._launch_block("add", 4096), 1024)

    def test_miss_falls_back_to_auto(self):
        backend = _bare_backend(ConfigStore())
        plain = _bare_backend()
        self.assertEqual(
            backend._launch_block("add", 4096), plain._launch_block("add", 4096)
        )

    def test_reduce_block_uses_store(self):
        store = ConfigStore()
        store.put(_record("sum", block_signature("sum", work=1024), {"block": 64}))
        backend = _bare_backend(store)
        self.assertEqual(backend._reduce_block("sum", 1024), 64)

    def test_invalid_block_in_store_raises(self):
        """非 2 的幂的 block 会让内核出错，不能静默退回自动。"""
        store = ConfigStore()
        store.put(_record("add", block_signature("add", work=4096), {"block": 96}))
        backend = _bare_backend(store)
        with self.assertRaises(ValueError):
            backend._launch_block("add", 4096)

    def test_clear_schedule_restores_auto(self):
        store = ConfigStore()
        store.put(_record("add", block_signature("add", work=4096), {"block": 128}))
        backend = _bare_backend(store)
        self.assertEqual(backend._launch_block("add", 4096), 128)
        backend.clear_schedule()
        self.assertIsNone(backend.schedule_policy())
        self.assertEqual(
            backend._launch_block("add", 4096),
            _bare_backend()._launch_block("add", 4096),
        )

    def test_set_schedule_returns_policy_and_invalidates(self):
        backend = _bare_backend()
        backend._launch_cache[("add", 4096, 1)] = (256, 16)
        policy = backend.set_schedule(ConfigStore())
        self.assertIs(backend.schedule_policy(), policy)
        self.assertEqual(backend._config_epoch, 1)
        self.assertEqual(backend._launch_cache, {})

    def test_conv2d_record_only_used_when_all_knobs_auto(self):
        """conv2d 的三个旋钮只要有一项被手动设定，就不查库。"""
        store = ConfigStore()
        store.put(
            _record(
                "conv2d",
                conv2d_signature((1, 3, 8, 8), (4, 3, 3, 3), dtype="f32"),
                {"tile_w": 32, "roc": 2, "cb": 16},
            )
        )
        backend = _bare_backend(store)
        policy = backend.schedule_policy()
        signature = conv2d_signature((1, 3, 8, 8), (4, 3, 3, 3), dtype="f32")
        self.assertIsNotNone(policy.lookup("conv2d", signature))
        merged = policy.overlay(
            policy.lookup("conv2d", signature),
            {"tile_w": None, "roc": None, "cb": None},
        )
        self.assertEqual(merged, {"tile_w": 32, "roc": 2, "cb": 16})


class TestConvImplFromStore(unittest.TestCase):
    """conv2d 的实现选择也能由配置库覆盖（5.37）。

    优先级与分块核三个旋钮一致：显式构造参数 → 库 → 自动。区别只在签名：
    实现按整个 ``conv2d_signature``（含 groups / layout）命中，因为同一个形状
    下分块核能用、Winograd 未必能用。
    """

    SHAPE = (2, 3, 8, 8)
    WEIGHT = (4, 3, 3, 3)

    def _backend(self, impl="auto", store=None, conv_impls=None):
        backend = _bare_backend(store)
        backend.conv_impl = impl
        if conv_impls is not None:
            backend.CONV_IMPLS = conv_impls
        return backend

    def _resolve(self, backend, **overrides):
        kwargs = dict(
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=1,
            dtype="float32",
            layout="nchw",
        )
        kwargs.update(overrides)
        shape = kwargs.pop("x_shape", self.SHAPE)
        weight = kwargs.pop("weight_shape", self.WEIGHT)
        return backend._resolve_conv_impl(shape, weight, **kwargs)

    def _store(self, config, **signature_overrides):
        store = ConfigStore()
        store.put(
            _record(
                "conv2d",
                conv2d_signature(
                    self.SHAPE, self.WEIGHT, dtype="float32", **signature_overrides
                ),
                config,
            )
        )
        return store

    def test_no_policy_returns_auto(self):
        self.assertEqual(self._resolve(self._backend()), "auto")

    def test_library_impl_is_used(self):
        backend = self._backend(store=self._store({"impl": "implicit"}))
        self.assertEqual(self._resolve(backend), "implicit")
        self.assertEqual(backend.schedule_policy().stats()["hit"], 1)

    def test_library_none_means_auto(self):
        backend = self._backend(store=self._store({"impl": None}))
        self.assertEqual(self._resolve(backend), "auto")

    def test_explicit_impl_wins_and_skips_lookup(self):
        backend = self._backend("im2col", self._store({"impl": "implicit"}))
        self.assertEqual(self._resolve(backend), "im2col")
        self.assertEqual(backend.schedule_policy().stats()["lookup"], 0)

    def test_library_impl_must_be_known(self):
        backend = self._backend(store=self._store({"impl": "bogus"}))
        with self.assertRaises(ValueError):
            self._resolve(backend)

    def test_library_rejects_cudnn(self):
        backend = self._backend(
            store=self._store({"impl": "cudnn"}),
            conv_impls=(
                "auto",
                "im2col",
                "tiled",
                "implicit",
                "winograd",
                "cudnn",
            ),
        )
        with self.assertRaises(ValueError):
            self._resolve(backend)

    def test_library_rejects_grouped_without_groups(self):
        backend = self._backend(
            store=self._store({"impl": "grouped"}),
            conv_impls=(
                "auto",
                "im2col",
                "tiled",
                "implicit",
                "winograd",
                "grouped",
            ),
        )
        with self.assertRaises(ValueError) as ctx:
            self._resolve(backend)
        self.assertIn("只适用于分组卷积", str(ctx.exception))

    def test_tile_knobs_in_same_record_are_not_unknown(self):
        """同一份记录里的分块旋钮属于这个算子，不该记成未知参数。"""
        backend = self._backend(store=self._store({"impl": "tiled", "tile_w": 32}))
        self.assertEqual(self._resolve(backend), "tiled")
        self.assertEqual(backend.schedule_policy().stats()["unknown"], 0)

    def test_layout_part_of_lookup(self):
        store = self._store({"impl": "implicit"}, layout="nhwc")
        backend = self._backend(store=store)
        # NCHW 查不到记录；同一个形状换 NHWC 才能命中（寻址不同，不能复用）
        self.assertEqual(self._resolve(backend), "auto")
        self.assertEqual(self._resolve(backend, layout="nhwc"), "implicit")

    def test_groups_part_of_lookup(self):
        store = self._store({"impl": "im2col"}, groups=2)
        backend = self._backend(store=store)
        self.assertEqual(self._resolve(backend), "auto")
        self.assertEqual(self._resolve(backend, groups=2), "im2col")


class TestConvImplTuning(unittest.TestCase):
    """conv2d 的 ``impl`` 进调优空间（5.41）。

    它和分块核三个旋钮放在同一个空间里，但语义不同：``impl`` 回到
    ``"auto"`` 而不是 ``None``，且 ``clear_tuning`` 要回到构造参数基线——
    构造时指定了实现的人，撤掉一轮覆盖后不该被改回自动。
    """

    SHAPE = (2, 3, 8, 8)
    WEIGHT = (4, 3, 3, 3)

    def _backend(self, impl="auto"):
        backend = _bare_backend()
        backend.conv_impl = impl
        backend._conv_impl_base = impl
        return backend

    def test_space_puts_current_impl_first(self):
        backend = self._backend()
        space = backend.tuning_space("conv2d")
        self.assertEqual(space.names()[0], "impl")
        values = space.values("impl")
        self.assertEqual(values[0], "auto")
        self.assertEqual(set(values), set(backend.CONV_IMPLS))

    def test_space_follows_constructed_impl(self):
        backend = self._backend("winograd")
        self.assertEqual(backend.tuning_space("conv2d").values("impl")[0], "winograd")

    def test_set_tuning_changes_impl_and_snapshot(self):
        backend = self._backend()
        backend.set_tuning("conv2d", {"impl": "tiled"})
        self.assertEqual(backend.conv_impl, "tiled")
        self.assertEqual(backend.tuning_config(), {"conv2d": {"impl": "tiled"}})

    def test_set_tuning_impl_wins_over_store(self):
        store = ConfigStore()
        store.put(
            _record(
                "conv2d",
                conv2d_signature(self.SHAPE, self.WEIGHT, dtype="float32"),
                {"impl": "im2col"},
            )
        )
        backend = _bare_backend(store)
        backend.set_tuning("conv2d", {"impl": "tiled"})
        resolved = backend._resolve_conv_impl(
            self.SHAPE,
            self.WEIGHT,
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=1,
            dtype="float32",
            layout="nchw",
        )
        self.assertEqual(resolved, "tiled")
        self.assertEqual(backend.schedule_policy().stats()["lookup"], 0)

    def test_clear_returns_to_constructed_impl(self):
        backend = self._backend("winograd")
        backend.set_tuning("conv2d", {"impl": "tiled", "tile_w": 32})
        self.assertEqual(
            backend.tuning_config(),
            {"conv2d": {"impl": "tiled", "tile_w": 32}},
        )
        backend.clear_tuning("conv2d")
        self.assertEqual(backend.conv_impl, "winograd")
        self.assertIsNone(backend._conv_tile)
        self.assertEqual(backend.tuning_config(), {})

    def test_auto_means_drop_the_override_not_the_baseline(self):
        backend = self._backend("winograd")
        backend.set_tuning("conv2d", {"impl": "auto"})
        # 显式压成 auto：快照里要看得见；clear 之后才回构造基线
        self.assertEqual(backend.tuning_config(), {"conv2d": {"impl": "auto"}})
        backend.clear_tuning("conv2d")
        self.assertEqual(backend.conv_impl, "winograd")
        self.assertEqual(backend.tuning_config(), {})

    def test_bad_impl_is_rejected(self):
        backend = self._backend()
        for value in ("bogus", None, 128, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    backend.set_tuning("conv2d", {"impl": value})
        self.assertEqual(backend.conv_impl, "auto")

    def test_half_valid_config_is_not_applied(self):
        backend = self._backend()
        with self.assertRaises(ValueError):
            backend.set_tuning("conv2d", {"impl": "tiled", "tile_w": 0})
        self.assertEqual(backend.conv_impl, "auto")
        self.assertIsNone(backend._conv_tile)

    def test_unknown_key_still_rejected(self):
        backend = self._backend()
        with self.assertRaises(ValueError):
            backend.set_tuning("conv2d", {"impl": "tiled", "nope": 1})

    def test_empty_config_is_rejected(self):
        backend = self._backend()
        with self.assertRaises(ValueError):
            backend.set_tuning("conv2d", {})


class TestMatmulModeFromStore(unittest.TestCase):
    """matmul 的批量维展开方式也能由配置库覆盖（5.38）。

    优先级与 conv2d 的实现选择一致：显式 ``matmul_mode`` → 库 → ``auto``。
    签名带两侧完整形状（含批量维）与 dtype：同样的 M/N/K、同样的 batch
    元素数，批量维结构不同（``(2,3)`` 对 ``(6,)``）不能互相命中。
    """

    A = (2, 3, 4, 5)
    B = (2, 5, 6)

    def _backend(self, mode="auto", store=None):
        backend = _bare_backend(store)
        backend.matmul_mode = mode
        return backend

    def _resolve(self, backend, a_shape=None, b_shape=None, dtype="float32"):
        return backend._resolve_matmul_mode(
            self.A if a_shape is None else a_shape,
            self.B if b_shape is None else b_shape,
            dtype=dtype,
        )

    def _store(self, config, **signature_overrides):
        store = ConfigStore()
        store.put(
            _record(
                "matmul",
                matmul_signature(self.A, self.B, dtype="float32", **signature_overrides),
                config,
            )
        )
        return store

    def test_no_policy_returns_auto(self):
        self.assertEqual(self._resolve(self._backend()), "auto")

    def test_library_mode_is_used(self):
        backend = self._backend(store=self._store({"mode": "loop"}))
        self.assertEqual(self._resolve(backend), "loop")
        self.assertEqual(backend.schedule_policy().stats()["hit"], 1)

    def test_library_none_means_auto(self):
        backend = self._backend(store=self._store({"mode": None}))
        self.assertEqual(self._resolve(backend), "auto")

    def test_explicit_mode_wins_and_skips_lookup(self):
        backend = self._backend("strided", self._store({"mode": "loop"}))
        self.assertEqual(self._resolve(backend), "strided")
        self.assertEqual(backend.schedule_policy().stats()["lookup"], 0)

    def test_library_mode_must_be_known(self):
        backend = self._backend(store=self._store({"mode": "bogus"}))
        with self.assertRaises(ValueError):
            self._resolve(backend)

    def test_library_rejects_auto(self):
        # ``auto`` 不是一种实现：写进库等于没说，静默接受会让人以为调优生效
        backend = self._backend(store=self._store({"mode": "auto"}))
        with self.assertRaises(ValueError):
            self._resolve(backend)

    def test_batch_structure_part_of_lookup(self):
        store = self._store({"mode": "loop"})
        backend = self._backend(store=store)
        # 同样的 M/N/K 与 batch 元素数，但批量维是 (6,) 而不是 (2,3)
        self.assertEqual(self._resolve(backend, a_shape=(6, 4, 5), b_shape=(6, 5, 6)), "auto")
        self.assertEqual(self._resolve(backend), "loop")

    def test_dtype_part_of_lookup(self):
        store = self._store({"mode": "strided"})
        backend = self._backend(store=store)
        self.assertEqual(self._resolve(backend, dtype="float16"), "auto")
        self.assertEqual(self._resolve(backend), "strided")


class TestMatmulTuningKnob(unittest.TestCase):
    """matmul 的批量维展开方式进自动调优空间（5.39）。

    与 ``TestMatmulModeFromStore`` 的分工：那里验证"库能覆盖执行方式"，
    这里验证"搜索器能把 mode 当候选"——``tuning_space`` 给候选、
    ``set_tuning`` 应用覆盖、``tuning_config`` 快照，以及离线用例的签名
    走 ``matmul_signature`` 时执行期真的能命中。
    """

    A = (4, 4, 256, 512)
    B = (4, 4, 512, 256)

    def _backend(self, mode="auto"):
        backend = _bare_backend()
        backend.matmul_mode = mode
        backend._matmul_mode_base = mode
        return backend

    def test_space_lists_all_modes_starting_with_current(self):
        backend = self._backend()
        self.assertIn("matmul", backend.tunable_ops())
        space = backend.tuning_space("matmul")
        self.assertEqual(space.names(), ("mode",))
        self.assertEqual(space.default(), {"mode": "auto"})
        self.assertEqual(set(space.values("mode")), set(backend.MATMUL_MODES))

    def test_space_puts_constructor_mode_first(self):
        backend = self._backend("strided")
        self.assertEqual(backend.tuning_space("matmul").values("mode")[0], "strided")

    def test_set_tuning_applies_and_snapshots(self):
        backend = self._backend()
        backend.set_tuning("matmul", {"mode": "loop"})
        self.assertEqual(backend.matmul_mode, "loop")
        self.assertEqual(backend.tuning_config(), {"matmul": {"mode": "loop"}})

    def test_set_tuning_rejects_bad_values(self):
        backend = self._backend()
        for config in ({"block": 128}, {}, {"mode": "batched"}, {"mode": None}):
            with self.assertRaises(ValueError):
                backend.set_tuning("matmul", config)
        self.assertEqual(backend.matmul_mode, "auto")

    def test_clear_restores_constructor_baseline(self):
        backend = self._backend("strided")
        backend.set_tuning("matmul", {"mode": "loop"})
        backend.clear_tuning("matmul")
        self.assertEqual(backend.matmul_mode, "strided")
        self.assertEqual(backend.tuning_config(), {})
        backend.set_tuning("matmul", {"mode": "loop"})
        backend.clear_tuning()
        self.assertEqual(backend.matmul_mode, "strided")

    def test_offline_case_signature_hits_at_runtime(self):
        """离线用例写库的签名（``matmul_signature``）执行期必须命中。"""
        store = ConfigStore()
        store.put(
            _record(
                "matmul",
                matmul_signature(self.A, self.B, dtype="float32"),
                {"mode": "loop"},
            )
        )
        backend = self._backend()
        backend.set_schedule(store)
        self.assertEqual(
            backend._resolve_matmul_mode(self.A, self.B, dtype=np.dtype("float32")),
            "loop",
        )
        self.assertEqual(backend.schedule_policy().stats()["hit"], 1)


class TestTuneVerification(unittest.TestCase):
    """实现类旋钮的验收口径（5.41）：换实现只放过舍入差。

    逐位对拍适用于"同一个内核换线程铺法"——``tile_w`` 不改变累加顺序。
    ``impl`` 换的是内核本身（im2col 的 GEMM vs implicit vs Winograd 的
    变换域），最后几位必然不同；这里钉住"舍入差放过、走错实现不放"。
    """

    @staticmethod
    def _case(op):
        return SimpleNamespace(name="case", op=op)

    def test_identical_results_pass_for_any_config(self):
        expected = np.arange(12, dtype=np.float32).reshape(3, 4)
        self.assertIsNone(
            _mismatch(self._case("add"), {"block": 128}, expected, expected.copy())
        )
        self.assertIsNone(
            _mismatch(
                self._case("conv2d"), {"impl": "winograd"}, expected, expected.copy()
            )
        )

    def test_rounding_difference_only_allowed_for_impl(self):
        expected = np.ones((4, 4), dtype=np.float32)
        rounded = expected * np.float32(1.0 + 5e-5)
        self.assertIsNone(
            _mismatch(self._case("conv2d"), {"impl": "winograd"}, expected, rounded)
        )
        # 同一份偏差：分块旋钮仍逐位对拍，非卷积 op 也不吃这条容差
        self.assertIsNotNone(
            _mismatch(self._case("conv2d"), {"tile_w": 32}, expected, rounded)
        )
        self.assertIsNotNone(
            _mismatch(self._case("add"), {"block": 128}, expected, rounded)
        )

    def test_wrong_implementation_is_caught(self):
        expected = np.ones((4, 4), dtype=np.float32)
        actual = expected * np.float32(1.01)
        problem = _mismatch(self._case("conv2d"), {"impl": "winograd"}, expected, actual)
        self.assertIn("winograd", problem)

    def test_shape_change_is_caught(self):
        expected = np.ones((4, 4), dtype=np.float32)
        actual = np.ones((4, 5), dtype=np.float32)
        problem = _mismatch(self._case("conv2d"), {"impl": "tiled"}, expected, actual)
        self.assertIn("形状", problem)


class TestTuneCaseSignatures(unittest.TestCase):
    """离线用例写库的签名必须与执行期查库的键一致（5.40）。

    旧的 ``_sig`` 拼的是 ``{"dtype": "f32", "inputs": [...]}``，执行期用的是
    ``block_signature`` / ``conv2d_signature`` / ``matmul_signature``，两边
    **不同源**——库里记录看着有，运行时永远 miss。这里按 `TuneCase` 的输入
    独立算一遍执行期会用的键，再让 ``_scheduled_block`` / ``_scheduled_config``
    / ``_resolve_matmul_mode`` 去命中；命中即说明离线与运行时同源。
    """

    ELEMENTWISE = {"add", "relu", "gelu", "sigmoid", "silu", "step", "dropout_mask"}
    REDUCE = {"softmax", "reduce_sum", "layernorm"}

    def _runtime_signature(self, case, feed):
        if case.op in self.ELEMENTWISE:
            work = max(int(np.prod(value.shape)) for value in feed.values())
            return block_signature(case.op, work=work)
        if case.op in self.REDUCE:
            work = max(int(value.shape[-1]) for value in feed.values())
            return block_signature(case.op, work=work)
        if case.op == "conv2d":
            return conv2d_signature(
                feed["x"].shape, feed["w"].shape, padding=(1, 1), dtype="float32"
            )
        if case.op == "matmul":
            return matmul_signature(feed["a"].shape, feed["b"].shape, dtype="float32")
        raise AssertionError(f"用例 {case.name} 的 op {case.op} 没有签名口径")

    def test_every_case_signature_hits_at_runtime(self):
        for case in TUNE_CASES:
            _, feed = case.build(np.random.default_rng(0))
            runtime = self._runtime_signature(case, feed)
            with self.subTest(case=case.name):
                self.assertEqual(dict(case.signature), runtime)

                if case.op == "conv2d":
                    config = {"tile_w": 64}
                    backend = _bare_backend()
                    backend.set_schedule(
                        self._store(case.op, dict(case.signature), config)
                    )
                    hit = backend._scheduled_config("conv2d", runtime)
                    self.assertEqual(hit["tile_w"], 64)
                    continue

                if case.op == "matmul":
                    config = {"mode": "loop"}
                    backend = _bare_backend()
                    backend.set_schedule(
                        self._store(case.op, dict(case.signature), config)
                    )
                    self.assertEqual(
                        backend._resolve_matmul_mode(
                            feed["a"].shape,
                            feed["b"].shape,
                            dtype=np.dtype("float32"),
                        ),
                        "loop",
                    )
                    continue

                config = {"block": 256}
                backend = _bare_backend()
                backend.set_schedule(self._store(case.op, dict(case.signature), config))
                self.assertEqual(backend._scheduled_block(case.op, runtime), 256)

    @staticmethod
    def _store(op, signature, config):
        store = ConfigStore()
        store.put(_record(op, signature, config))
        return store


class _FakeBlas:
    """按 ``(指针, stride)`` 的语义用 numpy 实现 sgemm / strided batched。"""

    def __init__(self):
        self.calls = []
        self.stream = None

    def set_stream(self, ptr):
        self.stream = ptr

    def sgemm(self, a, b, out):
        self.calls.append(("sgemm", int(a.shape[-2]), int(a.shape[-1]), int(b.shape[-1])))
        out[...] = np.matmul(a, b)

    def sgemm_batched(self, a, b, out, batch, stride_a, stride_b, stride_c):
        self.calls.append(("batched", batch))
        m, k = int(a.shape[-2]), int(a.shape[-1])
        n = int(b.shape[-1])
        flat_a, flat_b, flat_out = a.reshape(-1), b.reshape(-1), out.reshape(-1)
        for i in range(batch):
            av = flat_a[i * stride_a : i * stride_a + m * k].reshape(m, k)
            bv = flat_b[i * stride_b : i * stride_b + k * n].reshape(k, n)
            ov = flat_out[i * stride_c : i * stride_c + m * n].reshape(m, n)
            ov[...] = np.matmul(av, bv)


class _MatmulBackend(_LinearMixin):
    """只有 ``_op_matmul`` 用到的成员；``cp`` 换成 numpy，便于在 CPU 上对拍。"""

    _LABEL = "假后端"
    MATMUL_MODES = ("auto", "strided", "loop")

    def __init__(self, mode="auto"):
        self.cp = np
        self.matmul_mode = mode
        self._schedule_policy = None
        self.blas = _FakeBlas()

    def _contig(self, arr):
        return np.ascontiguousarray(arr)

    def _cublas(self):
        return self.blas

    def current_stream_ptr(self):
        return 0

    def matmul(self, a, b):
        return self._op_matmul(None, (a, b), {})


class TestMatmulModeEquivalence(unittest.TestCase):
    """``auto`` / ``strided`` / ``loop`` 三条展开方式必须逐位相同。"""

    def _run(self, a_shape, b_shape, mode, seed=0):
        rng = np.random.default_rng(seed)
        a = rng.standard_normal(a_shape).astype(np.float32)
        b = rng.standard_normal(b_shape).astype(np.float32)
        backend = _MatmulBackend(mode)
        out = backend.matmul(a, b)
        return out, backend

    def _check(self, a_shape, b_shape):
        base, auto = self._run(a_shape, b_shape, "auto")
        strided, _ = self._run(a_shape, b_shape, "strided")
        looped, _ = self._run(a_shape, b_shape, "loop")
        np.testing.assert_array_equal(base, strided)
        np.testing.assert_array_equal(base, looped)
        return base, auto

    def test_plain_2d(self):
        out, auto = self._check((4, 5), (5, 6))
        self.assertEqual(out.shape, (4, 6))
        # 没有批量维时 strided / loop 都退化成一次二维 GEMM
        self.assertEqual(auto.blas.calls, [("sgemm", 4, 5, 6)])
        self.assertFalse(any(call[0] == "batched" for call in auto.blas.calls))

    def test_unit_batch_stays_2d_under_auto(self):
        out, auto = self._check((1, 4, 5), (1, 5, 6))
        self.assertEqual(out.shape, (1, 4, 6))
        self.assertEqual(auto.blas.calls, [("sgemm", 4, 5, 6)])

    def test_strided_forces_batched_for_unit_batch(self):
        _, backend = self._run((1, 4, 6), (1, 6, 8), "strided")
        self.assertEqual(backend.blas.calls, [("batched", 1)])

    def test_dense_batch(self):
        self._check((2, 4, 5), (2, 5, 6))

    def test_partial_broadcast(self):
        # (2,1) 对 (2,3)：auto 物化侧边权重，loop 复用同一块视图
        self._check((2, 1, 4, 5), (2, 3, 5, 6))

    def test_one_side_without_batch(self):
        self._check((2, 4, 5), (5, 6))

    def test_loop_calls_once_per_batch_without_materializing(self):
        _, backend = self._run((2, 3, 4, 5), (2, 1, 5, 6), "loop")
        self.assertEqual(backend.blas.calls, [("sgemm", 4, 5, 6)] * 6)
        self.assertFalse(any(call[0] == "batched" for call in backend.blas.calls))


if __name__ == "__main__":
    unittest.main()
