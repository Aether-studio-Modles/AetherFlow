"""跨进程主机中转集合通信：把各 rank 的数组汇到父进程、求和后再散回去。

5.232 只解决了"怎么把 W 个进程拉起来、让它们拿到同一份 unique id"，
``NcclHostCollective`` 只包了真机 NCCL。中间一直缺一条**离线可验证**的路：
没有 NCCL 的机器（本地 CPU、CI、WSL 未挂 GPU 时）也要能把多进程数据并行
完整跑一遍，否则"多进程对不对"只能靠在有卡机器上观察损失曲线。

这里的做法是最朴素的一种：父进程开一个 TCP 服务，W 个子进程各连一条连接，
同一 ``seq`` 的消息收齐后求和、按原路回发。

**为什么是主机中转，而不是设备侧。** 它不追求性能。5.331 起
``collective_support`` 在 NCCL / RCCL 可加载时默认走设备侧，这里保留为
"没有显卡 / 没有 NCCL 的机器（本地 CPU、CI、WSL 未挂 GPU）"以及显式
``device=False`` / ``collective="host"`` 时的路径，把同一条语义在跨进程里
实现一遍，让 :class:`DistributedDataParallel` 的数值判据（与单进程全 batch
逐步对拍）在没有显卡的机器上也能成立。

**协议。** 客户端先发 1 字节 rank 握手。之后每次调用发一帧
``struct("!BQQ8sB")`` = (kind, seq, count, dtype 字符串左对齐 8 字节, peer) +
``count`` 个元素的裸字节。``kind`` 区分四条通道：

- ``b"R"`` 归约（``all_reduce``）：收齐 ``world_size`` 份后按 rank 求和，
  同一份结果回给每个等待者。
- ``b"A"`` 全交换（``all_to_all``）：收齐后把源 rank ``j`` 的第 ``r`` 段
  拼给 rank ``r``，每个 rank 拿到的结果不同。
- ``b"S"`` 点对点发送（``send``）：按 ``(dst, src, tag)`` 放进收件箱，
  立即回一个空确认帧（count=0），发送方不等接收方开始收。
- ``b"G"`` 点对点接收（``recv``）：在收件箱里等 ``(rank, src, tag)`` 的
  消息，校验 count/dtype 后原样取走。

``seq`` 对 R/A 是各 rank 递增的轮次，对 S/G 是 ``tag``。``peer`` 对 S 是
目的地、对 G 是来源，R/A 填 ``0xFF`` 作为"无对端"哨兵。

**形状不进协议。** 只传元素个数与 dtype：每个 rank 本来就知道自己的形状，
服务端也不需要 reshape。这让归约退化成"一段字节相加"，校验面反而是明确的
——count 与 dtype 不一致就当场报错，不做隐式类型提升。``all_to_all`` 也
只按元素均分，要求第 0 维能被 ``world_size`` 整除；变长分发（专家路由里
每个专家收到的 token 数不一）需要上层先 pad 到等长。

**tag 配对。** ``send`` 与 ``recv`` 必须成对：同一 ``(src, dst, tag)`` 上
先到的消息进收件箱，后到的 ``recv`` 取走；``tag`` 不占用集合通信的
``seq``，所以点对点与集合调用可以交错，只要收发双方对 tag 的约定一致。

**为什么不复用 ``UniqueIdServer``。** 那个是"发一次 128 字节"的一问一答；
这里需要长期连接与多轮 barrier。硬塞进去只会让它变成一个协议很别扭的通用
服务器，两边的错误信息也会互相干扰。
"""

from __future__ import annotations

import os
import socket
import struct
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from .distributed import env_rank, env_world_size, spawn

__all__ = ["HostRelay", "HostCollective", "launch"]

#: 帧头：通道类型、轮次/tag、元素个数、dtype 字符串（最长 8 字节）、对端。
_HEADER = struct.Struct("!BQQ8sB")
_ADDR_KEY = "AF_MASTER_ADDR"
_PORT_KEY = "AF_RELAY_PORT"

_KIND_REDUCE = b"R"
_KIND_ALL_TO_ALL = b"A"
_KIND_SEND = b"S"
_KIND_RECV = b"G"
#: R/A 没有对端，``peer`` 填这个哨兵；它同时让 255 不能当收发目的地。
_NO_PEER = 0xFF
#: 空确认帧用的占位 dtype（帧头要求合法浮点，但 count=0 时没有数据）。
_ACK_DTYPE = np.dtype(np.float32).str


def _recv_exact(conn: socket.socket, size: int) -> Optional[bytes]:
    """收满 ``size`` 字节；对端先关闭时返回 ``None``（当作正常收尾）。"""
    chunks = b""
    while len(chunks) < size:
        chunk = conn.recv(size - len(chunks))
        if not chunk:
            return None if not chunks else _short(size, len(chunks))
        chunks += chunk
    return chunks


def _short(size: int, got: int) -> bytes:
    """读到一半连接就断了：这是错误，不是收尾。"""
    raise RuntimeError(f"连接在收满 {size} 字节前关闭（只收到 {got} 字节）")


def _dtype_code(raw: bytes) -> str:
    """把帧头里的 dtype 字符串还原；不认识的 dtype 当场拒绝。"""
    code = raw.rstrip(b"\x00").decode("ascii")
    try:
        dtype = np.dtype(code)
    except TypeError:
        raise ValueError(f"帧头里的 dtype {code!r} 不是合法 numpy dtype") from None
    if not np.issubdtype(dtype, np.floating):
        raise TypeError(
            f"集合通信只接受浮点数组，收到 {dtype}（整数求平均会被静默截断）"
        )
    return code


def _pack_header(
    kind: bytes, seq: int, count: int, dtype: str, peer: int
) -> bytes:
    """按帧头格式打包；dtype 字符串超过 8 字节当场报错。"""
    code = dtype.encode("ascii")
    if len(code) > 8:
        raise ValueError(f"dtype 字符串 {dtype!r} 超过帧头的 8 字节")
    raw_kind = kind[0] if isinstance(kind, bytes) else kind
    return _HEADER.pack(raw_kind, seq, count, code.ljust(8, b"\x00"), peer)


def _recv_frame(
    conn: socket.socket,
) -> Optional[Tuple[bytes, int, int, str, int, bytes]]:
    """收一整帧（头 + 数据）；对端先关闭时返回 ``None``。"""
    header = _recv_exact(conn, _HEADER.size)
    if header is None:
        return None
    raw_kind, seq, count, raw, peer = _HEADER.unpack(header)
    dtype = _dtype_code(raw)
    payload = _recv_exact(conn, count * np.dtype(dtype).itemsize)
    if payload is None:
        raise RuntimeError(f"{bytes([raw_kind])!r} 帧 seq {seq} 在数据段前被截断")
    return bytes([raw_kind]), seq, count, dtype, peer, payload


def _float_code(value: np.ndarray) -> str:
    """校验浮点并返回可放进 8 字节帧头的 dtype 字符串。"""
    if not np.issubdtype(value.dtype, np.floating):
        raise TypeError(
            f"集合通信只接受浮点数组，收到 {value.dtype}"
            "（整数求平均会被静默截断）"
        )
    code = value.dtype.str
    if len(code) > 8:
        raise ValueError(f"dtype 字符串 {code!r} 超过帧头的 8 字节")
    return code


class HostRelay:
    """父进程侧的中转服务：W 条连接、按 seq 对齐、求和后回发。

    ``serve()`` 起后台线程就返回，所以"开始监听"与"拉起子进程"可以分开：
    先 ``serve`` 再 ``spawn``，子进程连上来时服务端一定已经在听。

    错误不吞：后台线程里的异常存进 ``_error``，``wait()`` 时重新抛出；正在
    等其余 rank 的线程会被唤醒并按同一条错误退出，而不是各自等满超时。
    """

    def __init__(
        self,
        world_size: int,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        timeout: float = 60.0,
    ) -> None:
        if isinstance(world_size, bool) or not isinstance(world_size, int):
            raise TypeError(f"world_size 必须是 int，收到 {world_size!r}")
        if world_size < 1:
            raise ValueError(f"world_size 必须 >= 1，收到 {world_size}")
        if timeout <= 0:
            raise ValueError(f"timeout 必须为正，得到 {timeout}")
        self.world_size = world_size
        self.timeout = float(timeout)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(max(1, world_size))
        self.host, self.port = self._sock.getsockname()[:2]
        self._cond = threading.Condition()
        self._pending: Dict[
            Tuple[bytes, int], Dict[int, Tuple[int, str, bytes]]
        ] = {}
        self._results: Dict[
            Tuple[bytes, int], Dict[int, Tuple[int, str, bytes]]
        ] = {}
        self._inboxes: Dict[
            Tuple[int, int, int], Deque[Tuple[int, str, bytes]]
        ] = {}
        self._conns: Dict[int, socket.socket] = {}
        self._error: Optional[BaseException] = None
        self._closed = False
        self._thread: Optional[threading.Thread] = None

    # -- 生命周期 -----------------------------------------------------

    @property
    def error(self) -> Optional[BaseException]:
        """后台线程里发生过的第一个错误；正常时为 ``None``。"""
        return self._error

    def serve(self) -> None:
        """开始接受连接；返回时后台线程已在听，不阻塞。"""
        if self._thread is not None:
            raise RuntimeError("这个 HostRelay 已经在服务，不能再 serve 一次")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def wait(self, timeout: Optional[float] = None) -> None:
        """等后台线程收尾；线程里发生过的异常在这里重新抛出。

        ``close()`` 主动关掉监听后，``accept`` 的 ``OSError`` 属于正常收尾，
        不会被当成错误。
        """
        if self._thread is not None:
            self._thread.join(timeout if timeout is not None else self.timeout)
        if self._error is not None:
            raise RuntimeError(f"主机中转失败：{self._error}") from self._error

    def close(self) -> None:
        """关掉监听与全部连接；正在阻塞的读写会尽快失败。"""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            conns = list(self._conns.values())
        _close_quietly(self._sock)
        for conn in conns:
            _shutdown(conn)

    # -- 服务端 -------------------------------------------------------

    def _run(self) -> None:
        conns: Dict[int, socket.socket] = {}
        try:
            for _ in range(self.world_size):
                conn, _ = self._sock.accept()
                conn.settimeout(self.timeout)
                rank = _recv_exact(conn, 1)
                if rank is None:
                    raise RuntimeError("连接在 rank 握手前就关闭了")
                index = rank[0]
                if not 0 <= index < self.world_size:
                    raise RuntimeError(
                        f"客户端声称的 rank {index} 越界："
                        f"world_size={self.world_size}"
                    )
                if index in conns:
                    raise RuntimeError(f"rank {index} 重复连接了两次")
                conns[index] = conn
            with self._cond:
                self._conns = conns
            threads = [
                threading.Thread(
                    target=self._serve_rank, args=(rank, conn), daemon=True
                )
                for rank, conn in sorted(conns.items())
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        except OSError as exc:
            if not self._closed:
                self._fail(exc)
        except BaseException as exc:
            self._fail(exc)
        finally:
            _close_quietly(self._sock)
            # accept 阶段提前退出时连接还没登记进 ``self._conns``，也要关掉。
            for conn in list(conns.values()):
                _shutdown(conn)
            for conn in list(self._conns.values()):
                _shutdown(conn)

    def _serve_rank(self, rank: int, conn: socket.socket) -> None:
        try:
            while True:
                header = _recv_exact(conn, _HEADER.size)
                if header is None:
                    return
                raw_kind, seq, count, raw, peer = _HEADER.unpack(header)
                kind = bytes([raw_kind])
                dtype = _dtype_code(raw)
                if kind == _KIND_RECV:
                    body = b""
                else:
                    body = _recv_exact(conn, count * np.dtype(dtype).itemsize)
                    if body is None:
                        raise RuntimeError(
                            f"rank {rank} 在 {kind!r} seq {seq} 上发完帧头就关闭了连接"
                        )
                if kind in (_KIND_REDUCE, _KIND_ALL_TO_ALL):
                    result = self._submit(kind, seq, rank, count, dtype, body)
                    conn.sendall(_encode(kind, seq, result, _NO_PEER))
                elif kind == _KIND_SEND:
                    self._submit_send(rank, peer, seq, count, dtype, body)
                    ack = (0, _ACK_DTYPE, b"")
                    conn.sendall(_encode(kind, seq, ack, _NO_PEER))
                elif kind == _KIND_RECV:
                    result = self._serve_recv(rank, peer, seq, count, dtype)
                    conn.sendall(_encode(kind, seq, result, peer))
                else:
                    raise RuntimeError(f"未知的帧类型 {kind!r}")
        except (OSError, RuntimeError) as exc:
            if not self._closed:
                self._fail(exc)
        except BaseException as exc:
            self._fail(exc)
        finally:
            _close_quietly(conn)

    def _submit(
        self, kind: bytes, seq: int, rank: int, count: int, dtype: str, body: bytes
    ) -> Tuple[int, str, bytes]:
        """把一份数据放进 ``(kind, seq)`` 的槽位，等齐后聚合；返回本 rank 的帧。"""
        key = (kind, seq)
        deadline = time.monotonic() + self.timeout
        with self._cond:
            batch = self._pending.setdefault(key, {})
            if rank in batch:
                raise RuntimeError(f"rank {rank} 在 {kind!r} seq {seq} 上发了两次")
            batch[rank] = (count, dtype, body)
            while key not in self._results:
                if self._error is not None:
                    raise RuntimeError(f"中继已失败：{self._error}") from self._error
                if self._closed:
                    raise RuntimeError("中继已关闭")
                if len(batch) == self.world_size:
                    self._results[key] = self._aggregate(kind, seq, batch)
                    self._pending.pop(key, None)
                    self._cond.notify_all()
                    break
                left = deadline - time.monotonic()
                if left <= 0 or not self._cond.wait(left):
                    raise RuntimeError(
                        f"等待 {kind!r} seq {seq} 的其余 rank 超过 {self.timeout}s"
                    )
            return self._results[key][rank]

    def _aggregate(
        self, kind: bytes, seq: int, batch: Dict[int, Tuple[int, str, bytes]]
    ) -> Dict[int, Tuple[int, str, bytes]]:
        """校验整组一致后算出**每个 rank 各自**的结果帧。

        归约时各 rank 相同；``all_to_all`` 时 rank ``r`` 拿到每个源的第 ``r``
        段拼接，所以逐个 rank 单独打包。
        """
        reference: Optional[Tuple[int, str]] = None
        arrays: List[np.ndarray] = []
        for rank in range(self.world_size):
            if rank not in batch:
                raise RuntimeError(
                    f"{kind!r} seq {seq} 收齐了 {len(batch)} 份却缺 rank {rank}"
                )
            count, dtype, body = batch[rank]
            if reference is None:
                reference = (count, dtype)
            elif (count, dtype) != reference:
                raise RuntimeError(
                    f"{kind!r} seq {seq} 上 rank {rank} 的帧是 "
                    f"count={count}/dtype={dtype}，与 rank 0 的 "
                    f"count={reference[0]}/dtype={reference[1]} 不一致"
                )
            arrays.append(np.frombuffer(body, dtype=np.dtype(dtype)))
        count, dtype = reference
        if kind == _KIND_REDUCE:
            total = np.array(arrays[0], copy=True)
            for part in arrays[1:]:
                total += part
            frame = (count, dtype, total.tobytes())
            return {rank: frame for rank in range(self.world_size)}
        if count % self.world_size != 0:
            raise RuntimeError(
                f"all_to_all seq {seq} 的元素数 {count} 不能被 "
                f"world_size={self.world_size} 整除"
            )
        segment = count // self.world_size
        out: Dict[int, Tuple[int, str, bytes]] = {}
        for target in range(self.world_size):
            chunks = [
                arrays[source][target * segment : (target + 1) * segment]
                for source in range(self.world_size)
            ]
            joined = np.concatenate(chunks) if chunks else np.zeros(
                0, dtype=np.dtype(dtype)
            )
            out[target] = (count, dtype, joined.tobytes())
        return out

    def _submit_send(
        self, src: int, dst: int, tag: int, count: int, dtype: str, body: bytes
    ) -> None:
        """把一份 P2P 消息按 ``(dst, src, tag)`` 放进收件箱，立即返回。"""
        if not 0 <= dst < self.world_size:
            raise RuntimeError(
                f"rank {src} 想发给越界的 rank {dst}：world_size={self.world_size}"
            )
        with self._cond:
            self._inboxes.setdefault((dst, src, tag), deque()).append(
                (count, dtype, body)
            )
            self._cond.notify_all()

    def _serve_recv(
        self, rank: int, src: int, tag: int, count: int, dtype: str
    ) -> Tuple[int, str, bytes]:
        """在自己的收件箱里等 ``(rank, src, tag)``，校验后取走。"""
        if not 0 <= src < self.world_size:
            raise RuntimeError(
                f"rank {rank} 想收越界 rank {src} 的消息：world_size={self.world_size}"
            )
        key = (rank, src, tag)
        deadline = time.monotonic() + self.timeout
        with self._cond:
            inbox = self._inboxes.setdefault(key, deque())
            while not inbox:
                if self._error is not None:
                    raise RuntimeError(f"中继已失败：{self._error}") from self._error
                if self._closed:
                    raise RuntimeError("中继已关闭")
                left = deadline - time.monotonic()
                if left <= 0 or not self._cond.wait(left):
                    raise RuntimeError(
                        f"rank {rank} 等 rank {src} 的 tag {tag} 超过 {self.timeout}s"
                    )
            got_count, got_dtype, body = inbox.popleft()
        if (got_count, got_dtype) != (count, dtype):
            raise RuntimeError(
                f"rank {rank} 收到的 tag {tag} 帧是 count={got_count}/dtype={got_dtype}，"
                f"与请求的 count={count}/dtype={dtype} 不一致"
            )
        return (got_count, got_dtype, body)

    def _fail(self, exc: BaseException) -> None:
        with self._cond:
            if self._error is None:
                self._error = exc
            self._cond.notify_all()
        for conn in list(self._conns.values()):
            _shutdown(conn)


class HostCollective:
    """子进程侧的集合通信：连上父进程的中继，按 seq 收发。

    ``rank`` 与 ``world_size`` 必须与 ``Trainer`` 的随机流、优化器分片一致；
    :class:`DistributedDataParallel` 在构造时会核对，这里只保证接口面：
    ``all_reduce(array, op="sum")`` 返回一个同形状、同 dtype 的新数组。
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        timeout: float = 60.0,
    ) -> None:
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError(f"rank 必须是 int，收到 {rank!r}")
        if isinstance(world_size, bool) or not isinstance(world_size, int):
            raise TypeError(f"world_size 必须是 int，收到 {world_size!r}")
        if world_size < 1:
            raise ValueError(f"world_size 必须 >= 1，收到 {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} 越界：world_size={world_size}")
        if timeout <= 0:
            raise ValueError(f"timeout 必须为正，得到 {timeout}")
        self.rank = rank
        self.world_size = world_size
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self._seq = 0
        self._sock = self._connect(host, int(port))
        try:
            self._sock.sendall(bytes([rank]))
        except OSError as exc:
            self._close_quietly()
            raise RuntimeError(f"连上 {host}:{port} 后发 rank 握手失败：{exc}") from exc

    @classmethod
    def from_env(
        cls,
        *,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        timeout: float = 60.0,
        host: Optional[str] = None,
        port: Optional[int] = None,
    ) -> "HostCollective":
        """按 ``AF_*`` 环境变量建一个实例。

        ``rank`` / ``world_size`` 缺省读 ``AF_RANK`` / ``AF_WORLD_SIZE``；
        地址与端口读 ``AF_MASTER_ADDR`` / ``AF_RELAY_PORT``，**缺了直接报错**
        而不是回落到 127.0.0.1:0——端口 0 会连到一个随机端口上，症状是
        "永远等不到其余 rank"，而不是一条能看懂的配置错误。
        """
        resolved_rank = env_rank() if rank is None else rank
        resolved_world = env_world_size() if world_size is None else world_size
        address = host if host is not None else os.environ.get(_ADDR_KEY)
        if not address:
            raise RuntimeError(
                f"环境变量 {_ADDR_KEY} 未设置；由 launch() 拉起时会自动注入，"
                "手工启动请显式给出 host"
            )
        if port is None:
            raw = os.environ.get(_PORT_KEY)
            if raw is None or raw == "":
                raise RuntimeError(
                    f"环境变量 {_PORT_KEY} 未设置；由 launch() 拉起时会自动注入，"
                    "手工启动请显式给出 port"
                )
            try:
                port = int(raw)
            except ValueError:
                raise ValueError(f"环境变量 {_PORT_KEY}={raw!r} 不是整数") from None
        return cls(
            resolved_rank,
            resolved_world,
            host=address,
            port=port,
            timeout=timeout,
        )

    # -- 集合通信 -----------------------------------------------------

    def all_reduce(self, array: Any, *, op: str = "sum") -> np.ndarray:
        """对同一形状的数组求和，各 rank 拿回同一份结果。"""
        if op != "sum":
            raise ValueError(
                f"HostCollective 只实现 op='sum'，收到 {op!r}；"
                "平均在调用方做（除 world_size），服务端不做第二条归约语义"
            )
        value = np.asarray(array)
        code = _float_code(value)
        body = np.ascontiguousarray(value).tobytes()
        with self._lock:
            seq = self._seq
            self._seq += 1
            self._send_frame(_KIND_REDUCE, seq, value.size, code, _NO_PEER, body)
            count, got_dtype, _peer, payload = self._recv_reply(
                _KIND_REDUCE, seq
            )
            if count != value.size:
                raise RuntimeError(
                    f"seq {seq} 的回包元素数是 {count}，本 rank 发出的是 {value.size}"
                )
            if got_dtype != code:
                raise RuntimeError(
                    f"seq {seq} 的回包 dtype 是 {got_dtype}，"
                    f"本 rank 发出的是 {code}"
                )
        return np.frombuffer(payload, dtype=value.dtype).reshape(value.shape).copy()

    def all_to_all(self, array: Any) -> np.ndarray:
        """按第 0 维等分后全交换：rank ``r`` 的第 ``j`` 段发给 rank ``j``。

        输入 ``(world_size * seg, ...)``，输出同形状：rank ``r`` 的第 ``j``
        段来自源 rank ``j`` 的第 ``r`` 段。只在元素数能被 ``world_size``
        整除时成立；变长分发要上层先 pad。
        """
        value = np.asarray(array)
        code = _float_code(value)
        if value.ndim < 1:
            raise ValueError(
                f"all_to_all 至少需要一维（按第 0 维等分），收到形状 {value.shape}"
            )
        if value.shape[0] % self.world_size != 0:
            raise ValueError(
                f"all_to_all 的第 0 维 {value.shape[0]} 不能被 "
                f"world_size={self.world_size} 整除"
            )
        body = np.ascontiguousarray(value).tobytes()
        with self._lock:
            seq = self._seq
            self._seq += 1
            self._send_frame(_KIND_ALL_TO_ALL, seq, value.size, code, _NO_PEER, body)
            count, got_dtype, _peer, payload = self._recv_reply(
                _KIND_ALL_TO_ALL, seq
            )
            if count != value.size:
                raise RuntimeError(
                    f"all_to_all seq {seq} 的回包元素数是 {count}，"
                    f"本 rank 发出的是 {value.size}"
                )
            if got_dtype != code:
                raise RuntimeError(
                    f"all_to_all seq {seq} 的回包 dtype 是 {got_dtype}，"
                    f"本 rank 发出的是 {code}"
                )
        return np.frombuffer(payload, dtype=value.dtype).reshape(value.shape).copy()

    def send(self, array: Any, *, dst: int, tag: int = 0) -> None:
        """把数组发给 ``dst``；服务端入箱即确认，不等对方开始收。"""
        self._check_peer(dst, "dst")
        self._check_tag(tag)
        value = np.asarray(array)
        code = _float_code(value)
        body = np.ascontiguousarray(value).tobytes()
        with self._lock:
            self._send_frame(_KIND_SEND, tag, value.size, code, dst, body)
            count, _dtype, _peer, _payload = self._recv_reply(
                _KIND_SEND, tag
            )
            if count != 0:
                raise RuntimeError(
                    f"send 的确认帧应无数据，收到 {count} 个元素"
                )

    def recv(
        self,
        *,
        src: int,
        shape: Tuple[int, ...],
        dtype: Any = np.float32,
        tag: int = 0,
    ) -> np.ndarray:
        """从 ``src`` 收一份消息，并按 ``shape``/``dtype`` 还原。

        ``src`` 必填：不支持"任意源"，否则收件箱里多个来源的先后会变得不可
        预测。``shape`` 之积就是期望的元素个数，与服务端实际收到的 count 不
        一致会当场报错。
        """
        self._check_peer(src, "src")
        self._check_tag(tag)
        if not isinstance(shape, tuple) or not shape:
            raise TypeError(f"shape 必须是非空 tuple，收到 {shape!r}")
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                raise ValueError(f"shape 的每一维必须是正整数，收到 {shape!r}")
        dt = np.dtype(dtype)
        if not np.issubdtype(dt, np.floating):
            raise TypeError(
                f"点对点接收只接受浮点 dtype，收到 {dt}"
                "（整数求平均会被静默截断）"
            )
        code = dt.str
        count = int(np.prod(shape))
        with self._lock:
            self._send_frame(_KIND_RECV, tag, count, code, src)
            got_count, got_dtype, peer, payload = self._recv_reply(
                _KIND_RECV, tag
            )
            if peer != src:
                raise RuntimeError(
                    f"recv 的回包来源是 rank {peer}，本 rank 等的是 {src}"
                )
            if got_count != count:
                raise RuntimeError(
                    f"recv 的回包元素数是 {got_count}，"
                    f"本 rank 期望的 shape {shape} 是 {count}"
                )
            if got_dtype != code:
                raise RuntimeError(
                    f"recv 的回包 dtype 是 {got_dtype}，本 rank 期望的是 {code}"
                )
        return np.frombuffer(payload, dtype=dt).reshape(shape).copy()

    def close(self) -> None:
        """断开与中继的连接；重复调用是空操作。"""
        self._close_quietly()

    def __repr__(self) -> str:
        return (
            f"HostCollective(rank={self.rank}, world_size={self.world_size})"
        )

    # -- 内部 ---------------------------------------------------------

    def _send_frame(
        self,
        kind: bytes,
        seq: int,
        count: int,
        code: str,
        peer: int,
        body: bytes = b"",
    ) -> None:
        self._sock.sendall(_pack_header(kind, seq, count, code, peer) + body)

    def _recv_reply(
        self, kind: bytes, seq: int
    ) -> Tuple[int, str, int, bytes]:
        """收一帧回包，校验通道与轮次；返回 (count, dtype, peer, payload)。"""
        frame = _recv_frame(self._sock)
        if frame is None:
            raise RuntimeError(f"中继在 {kind!r} seq {seq} 上关闭了连接")
        got_kind, got_seq, count, dtype, peer, payload = frame
        if got_kind != kind:
            raise RuntimeError(f"期望 {kind!r} 的回包，收到 {got_kind!r}")
        if got_seq != seq:
            raise RuntimeError(f"期望 {kind!r} seq {seq} 的回包，收到 {got_seq}")
        return count, dtype, peer, payload

    def _check_peer(self, index: Any, name: str) -> None:
        """``send`` 的 dst / ``recv`` 的 src：合法、非本 rank、可塞进一字节。"""
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"{name} 必须是 int，收到 {index!r}")
        if not 0 <= index < self.world_size:
            raise ValueError(
                f"{name}={index} 越界：world_size={self.world_size}"
            )
        if index == self.rank:
            raise ValueError(
                f"{name} 不能等于本 rank {self.rank}（自己发给自己没有意义）"
            )
        if index == _NO_PEER:
            raise ValueError(
                f"{name}={index} 与帧头的无对端哨兵 {_NO_PEER} 冲突"
            )

    @staticmethod
    def _check_tag(tag: Any) -> None:
        if isinstance(tag, bool) or not isinstance(tag, int):
            raise TypeError(f"tag 必须是 int，收到 {tag!r}")
        if tag < 0:
            raise ValueError(f"tag 必须非负，收到 {tag}")

    def _connect(self, host: str, port: int) -> socket.socket:
        """连中继；重试到 ``timeout``，与服务端谁先起来无关。"""
        deadline = time.time() + self.timeout
        while True:
            try:
                sock = socket.create_connection((host, port), timeout=2.0)
            except OSError as exc:
                if time.time() >= deadline:
                    raise RuntimeError(
                        f"{self.timeout}s 内连不上主机中转 {host}:{port}：{exc}"
                    ) from exc
                time.sleep(0.05)
                continue
            sock.settimeout(self.timeout)
            return sock

    def _close_quietly(self) -> None:
        _close_quietly(self._sock)


def launch(
    entrypoint: str,
    world_size: int,
    *args: Any,
    master_addr: str = "127.0.0.1",
    timeout: float = 600.0,
    check: bool = True,
    python: Optional[str] = None,
) -> List[int]:
    """一条命令拉起 W 个进程，并替它们开好主机中转。

    ``entrypoint`` 与 ``spawn`` 相同（``"包.模块:函数"``）；额外的环境变量
    只有 ``AF_RELAY_PORT``——``AF_MASTER_ADDR`` 已由 ``spawn`` 按 uid 服务
    写入。子进程里用 :meth:`HostCollective.from_env` 就能拿到连接参数。

    中继在 ``spawn`` 期间保持监听，退出后立刻关闭。子进程若在集合调用上
    失败会以非 0 退出，``spawn`` 先抛错并带出它的输出；这里再补查一次中继
    自身的错误，避免"服务端早就挂了、子进程只是被连累"的情况被误导。
    """
    relay = HostRelay(world_size, host=master_addr, timeout=timeout)
    relay.serve()
    try:
        codes = spawn(
            entrypoint,
            world_size,
            *args,
            master_addr=master_addr,
            timeout=timeout,
            check=check,
            python=python,
            extra_env={_PORT_KEY: str(relay.port)},
        )
    finally:
        relay.close()
    if relay.error is not None:
        raise RuntimeError(f"主机中转失败：{relay.error}") from relay.error
    return codes


def _encode(
    kind: bytes, seq: int, frame: Tuple[int, str, bytes], peer: int
) -> bytes:
    count, dtype, body = frame
    return _pack_header(kind, seq, count, dtype, peer) + body


def _close_quietly(sock: socket.socket) -> None:
    try:
        sock.close()
    except OSError:
        pass


def _shutdown(sock: socket.socket) -> None:
    """先 ``shutdown`` 再 ``close``：另一个线程里阻塞的 ``recv`` 才会醒。"""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    _close_quietly(sock)
