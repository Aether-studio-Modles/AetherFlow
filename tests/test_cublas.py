"""cuBLAS 动态库的选择顺序。

这一层只决定"加载哪一份 libcublas"，不涉及 GPU：真机上的性能差异（系统
CUDA 12.4 的 f32 GEMM 退到 MAGMA 通用内核，pip 的 12.6 走 Volta 专用内核）
决定了 pip 目录必须排在系统查找之前，这里把那条顺序钉住。
"""

import os
import tempfile
import unittest
from unittest import mock

from aetherflow.backends.cuda import cublas


class TestLoadLibrary(unittest.TestCase):
    """候选顺序与显式覆盖。"""

    def test_override_missing_reports_value(self):
        """写错的覆盖值要报出来，不能悄悄用别的库。"""
        with mock.patch.dict(os.environ, {"AETHERFLOW_CUBLAS_LIB": "/nope/libcublas.so.12"}):
            with self.assertRaises(OSError) as ctx:
                cublas._load_library()
        self.assertIn("/nope/libcublas.so.12", str(ctx.exception))

    def test_pip_directory_tried_before_system_lookup(self):
        """第一个 pip 目录没有库时换下一个，命中后不再走系统查找。"""
        sentinel = object()
        with mock.patch.dict(os.environ):
            os.environ.pop("AETHERFLOW_CUBLAS_LIB", None)
            with mock.patch.object(
                cublas, "_pip_library_dirs", return_value=["/a", "/b"]
            ), mock.patch.object(
                cublas, "_load_from_dir", side_effect=[None, sentinel]
            ) as loader, mock.patch.object(
                cublas.ctypes,
                "CDLL",
                side_effect=AssertionError("命中 pip 目录后不该再查系统库"),
            ):
                self.assertIs(cublas._load_library(), sentinel)
        self.assertEqual(loader.call_args_list, [mock.call("/a"), mock.call("/b")])

    def test_pip_directories_are_unique_and_point_at_package_lib(self):
        """目录表去重，且都以 ``nvidia/cublas/lib`` 结尾。"""
        paths = cublas._pip_library_dirs()
        self.assertEqual(len(paths), len(set(paths)))
        for path in paths:
            self.assertTrue(
                path.endswith(os.path.join("nvidia", "cublas", "lib")), path
            )


class TestLoadFromDir(unittest.TestCase):
    """按绝对路径加载：目录里没有这份库时返回 ``None``。"""

    def test_missing_directory_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(cublas._load_from_dir(tmp))
