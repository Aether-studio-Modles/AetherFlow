"""内核磁盘缓存的验收测试。

缓存这一层的判据不是"文件写进去了"，而是：

- 第二次启动**不再调编译器**（`get_or_compile` 的 build 计数）；
- 条目损坏 / 截断 / 目录不可写时**退回编译**，而不是让训练失败；
- 键把源码、选项、架构、工具链都算进去（不同输入不共用条目）；
- 删除策略按最旧优先，目录不会无限长。

全部是离线用例：不碰 GPU，也不需要 cupy / hipRTC。
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aetherflow.backends import kernel_cache
from aetherflow.backends.kernel_cache import (
    KernelCache,
    cache_enabled,
    default_cache_dir,
    kernel_cache_key,
)


class TestKey(unittest.TestCase):
    def test_same_inputs_share_key(self):
        self.assertEqual(kernel_cache_key("src", "opt"), kernel_cache_key("src", "opt"))

    def test_length_prefix_prevents_collision(self):
        self.assertNotEqual(kernel_cache_key("ab", "c"), kernel_cache_key("a", "bc"))

    def test_every_part_is_material(self):
        base = kernel_cache_key("src", "-std=c++11", "sm_70", "12.4")
        for index, other in enumerate(
            [
                kernel_cache_key("src2", "-std=c++11", "sm_70", "12.4"),
                kernel_cache_key("src", "-std=c++14", "sm_70", "12.4"),
                kernel_cache_key("src", "-std=c++11", "sm_80", "12.4"),
                kernel_cache_key("src", "-std=c++11", "sm_70", "12.5"),
            ]
        ):
            self.assertNotEqual(base, other, f"第 {index} 段不参与键")

    def test_str_and_bytes_agree(self):
        self.assertEqual(kernel_cache_key(b"abc"), kernel_cache_key("abc"))

    def test_other_types_rejected(self):
        with self.assertRaises(TypeError):
            kernel_cache_key(1)


class TestStoreLookup(unittest.TestCase):
    def _cache(self, tmp, **kwargs):
        return KernelCache(os.path.join(tmp, "kernels"), **kwargs)

    def test_roundtrip_and_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp)
            key = kernel_cache_key("source")
            cache.store(key, b"\x7fELF payload")
            path = cache.path_for(key)
            self.assertTrue(path.is_file())
            self.assertEqual(path.parent.name, key[:2])
            self.assertEqual(path.suffix, ".kbin")
            self.assertEqual(cache.lookup(key), b"\x7fELF payload")

    def test_miss_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp)
            self.assertIsNone(cache.lookup(kernel_cache_key("absent")))

    def test_truncated_entry_is_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp)
            key = kernel_cache_key("source")
            cache.store(key, b"payload")
            path = cache.path_for(key)
            raw = path.read_bytes()
            path.write_bytes(raw[: len(raw) - 2])
            self.assertIsNone(cache.lookup(key))

    def test_bad_magic_is_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp)
            key = kernel_cache_key("source")
            cache.store(key, b"payload")
            path = cache.path_for(key)
            path.write_bytes(b"XXXXX" + path.read_bytes()[5:])
            self.assertIsNone(cache.lookup(key))

    def test_bad_digest_is_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp)
            key = kernel_cache_key("source")
            cache.store(key, b"payload")
            path = cache.path_for(key)
            raw = bytearray(path.read_bytes())
            raw[-1] ^= 0xFF
            path.write_bytes(bytes(raw))
            self.assertIsNone(cache.lookup(key))

    def test_empty_payload_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp)
            with self.assertRaises(ValueError):
                cache.store(kernel_cache_key("source"), b"")

    def test_non_bytes_payload_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp)
            with self.assertRaises(TypeError):
                cache.store(kernel_cache_key("source"), "text")

    def test_unwritable_directory_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 目录位置是个普通文件：mkdir 必然失败，store 只放弃缓存。
            blocker = os.path.join(tmp, "blocker")
            with open(blocker, "w", encoding="utf-8") as fh:
                fh.write("x")
            cache = KernelCache(blocker)
            cache.store(kernel_cache_key("source"), b"payload")
            self.assertIsNone(cache.lookup(kernel_cache_key("source")))

    def test_bad_keys_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp)
            for key in ("short", "z" * 32, "A" * 32):
                with self.assertRaises(ValueError):
                    cache.path_for(key)

    def test_max_bytes_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                KernelCache(tmp, max_bytes=0)
            with self.assertRaises(TypeError):
                KernelCache(tmp, max_bytes=True)

    def test_repr(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = repr(KernelCache(tmp))
            self.assertIn("KernelCache", text)
            self.assertIn("on", text)


class TestGetOrCompile(unittest.TestCase):
    def test_compiles_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = KernelCache(tmp)
            key = kernel_cache_key("source")
            calls = []

            def build():
                calls.append(1)
                return b"cubin"

            first, hit = cache.get_or_compile(key, build)
            self.assertEqual((first, hit), (b"cubin", False))
            second, hit = cache.get_or_compile(key, build)
            self.assertEqual((second, hit), (b"cubin", True))
            self.assertEqual(len(calls), 1)

    def test_disabled_never_touches_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = KernelCache(tmp, enabled=False)
            key = kernel_cache_key("source")
            calls = []

            def build():
                calls.append(1)
                return b"cubin"

            cache.get_or_compile(key, build)
            cache.get_or_compile(key, build)
            self.assertEqual(len(calls), 2)
            self.assertIsNone(cache.lookup(key))
            self.assertFalse(os.path.exists(os.path.join(tmp, "kernels")))

    def test_build_must_return_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = KernelCache(tmp)
            with self.assertRaises(TypeError):
                cache.get_or_compile(kernel_cache_key("source"), lambda: "text")

    def test_prune_runs_periodically(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = KernelCache(tmp)
            with mock.patch.object(kernel_cache, "_PRUNE_EVERY", 2), mock.patch.object(
                KernelCache, "prune", autospec=True, return_value=0
            ) as prune:
                cache.store(kernel_cache_key("a"), b"1")
                prune.assert_not_called()
                cache.store(kernel_cache_key("b"), b"2")
                self.assertEqual(prune.call_count, 1)
                cache.store(kernel_cache_key("c"), b"3")
                self.assertEqual(prune.call_count, 1)
                cache.store(kernel_cache_key("d"), b"4")
                self.assertEqual(prune.call_count, 2)


class TestPrune(unittest.TestCase):
    def test_removes_oldest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = KernelCache(tmp)
            paths = []
            for index in range(3):
                key = kernel_cache_key(f"source-{index}")
                cache.store(key, b"x" * 100)
                path = cache.path_for(key)
                os.utime(path, times=(1000.0 + index, 1000.0 + index))
                paths.append(path)
            keep = sum(path.stat().st_size for path in paths[1:])
            self.assertEqual(cache.prune(max_bytes=keep), 1)
            self.assertFalse(paths[0].exists())
            self.assertTrue(paths[1].exists())
            self.assertTrue(paths[2].exists())

    def test_noop_under_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = KernelCache(tmp)
            cache.store(kernel_cache_key("source"), b"x" * 10)
            self.assertEqual(cache.prune(max_bytes=1024), 0)

    def test_missing_directory_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = KernelCache(os.path.join(tmp, "absent"))
            self.assertEqual(cache.prune(), 0)

    def test_bad_limit_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = KernelCache(tmp)
            with self.assertRaises(ValueError):
                cache.prune(max_bytes=0)
            with self.assertRaises(TypeError):
                cache.prune(max_bytes=True)


class TestEnvironment(unittest.TestCase):
    def test_toggle(self):
        for raw, expected in [
            ("1", True),
            ("true", True),
            ("YES", True),
            ("on", True),
            ("0", False),
            ("false", False),
            ("No", False),
            ("off", False),
            ("", True),
        ]:
            with mock.patch.dict(os.environ, {"AETHERFLOW_KERNEL_CACHE": raw}):
                self.assertIs(cache_enabled(), expected, raw)

    def test_unset_is_enabled(self):
        env = dict(os.environ)
        env.pop("AETHERFLOW_KERNEL_CACHE", None)
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(cache_enabled())

    def test_bad_value_rejected(self):
        with mock.patch.dict(os.environ, {"AETHERFLOW_KERNEL_CACHE": "maybe"}):
            with self.assertRaises(ValueError) as ctx:
                cache_enabled()
            self.assertIn("maybe", str(ctx.exception))

    def test_directory_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                os.environ, {"AETHERFLOW_KERNEL_CACHE_DIR": tmp}
            ):
                self.assertEqual(default_cache_dir(), Path(tmp))

    def test_default_layout_without_override(self):
        env = dict(os.environ)
        env.pop("AETHERFLOW_KERNEL_CACHE_DIR", None)
        with mock.patch.dict(os.environ, env, clear=True):
            path = default_cache_dir()
        self.assertEqual(path.parts[-2:], ("aetherflow", "kernels"))


if __name__ == "__main__":
    unittest.main()
