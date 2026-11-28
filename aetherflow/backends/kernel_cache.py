"""NVRTC / hipRTC 编译产物的磁盘缓存。

CUDA / HIP 后端的内核都在运行期编译：一个进程启动要把当天用到的那批内核从头
编一遍（0.5B 的 LLM 训练大约 0.5～2 s）。这里把编译产物按「源码 + 编译选项 +
目标架构 + 工具链版本」落盘，同一台机器的第二次启动直接装载，不再调编译器。

几条边界：

- **缓存只加速，不改变正确性**。条目损坏、被截断、目录不可写时一律当作未命中
  回到编译，而不是报错；编译结果本身仍要过 conformance。
- **键里必须有架构与工具链**。cubin 是 SASS，换卡或换驱动都可能装出非法指令；
  把这些放进键里就不会串用。PTX 是虚拟指令集，换驱动可以重编译，但保守起见
  仍然按产物类型分别缓存。
- **不做跨进程锁**。两个进程同时未命中就各编一次，之后用 `os.replace` 原子
  替换，最后一个赢，内容相同。
- **不做远程共享**。默认目录在用户缓存下，按机器隔离：跨机器共享要求工具链
  与架构都一致，收益抵不上串用的风险。

环境变量：

- ``AETHERFLOW_KERNEL_CACHE=0`` 关闭缓存（值的白名单之外显式报错，不猜）；
- ``AETHERFLOW_KERNEL_CACHE_DIR`` 指定目录（默认见 :func:`default_cache_dir`）。
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

_MAGIC = b"AFKC\x01"
_DIGEST_SIZE = 32
_PRUNE_EVERY = 64
DEFAULT_MAX_BYTES = 256 * 1024 * 1024

_ON = frozenset({"1", "true", "yes", "on"})
_OFF = frozenset({"0", "false", "no", "off"})


def cache_enabled() -> bool:
    """``AETHERFLOW_KERNEL_CACHE`` 的布尔值；未设置时默认开启。"""
    raw = os.environ.get("AETHERFLOW_KERNEL_CACHE", "").strip().lower()
    if raw in ("",) or raw in _ON:
        return True
    if raw in _OFF:
        return False
    raise ValueError(
        "AETHERFLOW_KERNEL_CACHE 只接受 1/0、true/false、yes/no、on/off，"
        f"收到 {raw!r}"
    )


def default_cache_dir() -> Path:
    """缓存目录：优先环境变量，其次系统缓存目录，最后 ``~/.cache``。"""
    override = os.environ.get("AETHERFLOW_KERNEL_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "aetherflow" / "kernels"
        return Path.home() / "AppData" / "Local" / "aetherflow" / "kernels"
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    if base:
        return Path(base) / "aetherflow" / "kernels"
    return Path.home() / ".cache" / "aetherflow" / "kernels"


def kernel_cache_key(*parts: str | bytes) -> str:
    """把若干段拼成缓存键。

    每段前带 8 字节长度，避免 ``("ab", "c")`` 与 ``("a", "bc")`` 拼出同一个键。
    """
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, str):
            data = part.encode("utf-8")
        elif isinstance(part, bytes):
            data = part
        else:
            raise TypeError(f"缓存键只接受 str / bytes，收到 {type(part).__name__}")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


class KernelCache:
    """按内容寻址的编译产物缓存。

    ``enabled=False`` 时 :meth:`lookup` 恒为未命中、:meth:`store` 不写盘，
    调用方不需要在热路径上分支。
    """

    def __init__(
        self,
        directory: str | os.PathLike[str] | None = None,
        *,
        enabled: bool | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise TypeError(f"max_bytes 必须是 int，收到 {max_bytes!r}")
        if max_bytes <= 0:
            raise ValueError(f"max_bytes 必须为正，收到 {max_bytes}")
        self.directory = (
            Path(directory) if directory is not None else default_cache_dir()
        )
        self.enabled = cache_enabled() if enabled is None else bool(enabled)
        self.max_bytes = max_bytes
        self._writes = 0

    def path_for(self, key: str) -> Path:
        """键对应的文件；两级目录避免单目录堆上万条。"""
        if not isinstance(key, str) or not 16 <= len(key) <= 128:
            raise ValueError(f"缓存键必须是 16～128 个字符的字符串，收到 {key!r}")
        if key != key.lower() or any(ch not in "0123456789abcdef" for ch in key):
            raise ValueError(f"缓存键必须是十六进制，收到 {key!r}")
        return self.directory / key[:2] / (key + ".kbin")

    def lookup(self, key: str) -> bytes | None:
        """命中返回产物；未命中、损坏或读不到都返回 ``None``。"""
        if not self.enabled:
            return None
        try:
            raw = self.path_for(key).read_bytes()
        except OSError:
            return None
        if len(raw) < len(_MAGIC) + _DIGEST_SIZE or not raw.startswith(_MAGIC):
            return None
        end = len(_MAGIC) + _DIGEST_SIZE
        payload = raw[end:]
        expected = hashlib.sha256(_MAGIC + payload).digest()
        if raw[len(_MAGIC):end] != expected:
            return None
        return payload

    def store(self, key: str, payload: bytes) -> None:
        """原子落盘。空产物是调用方 bug；目录写不进去只放弃缓存。"""
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError(f"编译产物必须是 bytes，收到 {type(payload).__name__}")
        payload = bytes(payload)
        if not payload:
            raise ValueError("编译产物为空，拒绝写入缓存")
        if not self.enabled:
            return
        path = self.path_for(key)
        data = _MAGIC + hashlib.sha256(_MAGIC + payload).digest() + payload
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(
                dir=str(path.parent), prefix=".tmp-", suffix=".kbin"
            )
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
            tmp = None
        except OSError:
            # 只读挂载、配额满、并发删目录：缓存失效不该让训练失败。
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            return
        self._writes += 1
        if self._writes % _PRUNE_EVERY == 0:
            self.prune()

    def get_or_compile(self, key: str, build) -> tuple[bytes, bool]:
        """命中返回 ``(产物, True)``；否则调用 ``build`` 并落盘。

        ``build`` 只在未命中时调用——这是"第二次启动不再调编译器"的可测判据。
        """
        cached = self.lookup(key)
        if cached is not None:
            return cached, True
        payload = build()
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"build 必须返回 bytes，收到 {type(payload).__name__}"
            )
        payload = bytes(payload)
        self.store(key, payload)
        return payload, False

    def prune(self, max_bytes: int | None = None) -> int:
        """按最旧优先删除，直到目录不再超过上限；返回删除的条目数。"""
        limit = self.max_bytes if max_bytes is None else max_bytes
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError(f"max_bytes 必须是 int，收到 {limit!r}")
        if limit <= 0:
            raise ValueError(f"max_bytes 必须为正，收到 {limit}")
        entries: list[tuple[float, int, Path]] = []
        total = 0
        try:
            children = list(self.directory.iterdir())
        except OSError:
            return 0
        for child in children:
            if not child.is_dir():
                continue
            try:
                files = list(child.glob("*.kbin"))
            except OSError:
                continue
            for path in files:
                try:
                    stat = path.stat()
                except OSError:
                    continue
                entries.append((stat.st_mtime, stat.st_size, path))
                total += stat.st_size
        if total <= limit:
            return 0
        removed = 0
        for _mtime, size, path in sorted(entries):
            if total <= limit:
                break
            try:
                path.unlink()
            except OSError:
                continue
            total -= size
            removed += 1
        return removed

    def __repr__(self) -> str:
        state = "on" if self.enabled else "off"
        return f"KernelCache({str(self.directory)!r}, {state})"


__all__ = [
    "DEFAULT_MAX_BYTES",
    "KernelCache",
    "cache_enabled",
    "default_cache_dir",
    "kernel_cache_key",
]
