"""训练层共用的数组工具：按数组所在设备挑模块。

优化器、梯度处理、EMA、存档四处都要回答同一个问题——"这个数组在主机还是
显存"。放在一处，而不是四处各写一遍 ``if cupy``：任何一处漏判，要么变成
隐式 D2H（设备态训练的收益当场消失），要么直接抛 ``TypeError``
（cupy 拒绝隐式回主机）。

判断依据是类所在的顶层包，而不是 ``import cupy`` 之后 ``isinstance``：
主机环境不一定装了 cupy，导不进来就不该有分支。
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["array_module", "register_array_module", "to_host", "host_scalar"]

# 硬件包（第三方后端）的设备数组容器：每项是 (判定函数, 模块)。训练层不
# import 具体后端——注册方在自己的包被导入时完成注册即可。
_REGISTERED: list = []


def register_array_module(matches, module) -> None:
    """把第三方后端的设备数组容器接入训练层。

    ``matches(arr)`` 为真时，训练层把 ``module`` 当作 ``xp``（同 numpy 的位置）
    使用；``module`` 需要提供 ``ndarray`` / ``asarray`` / ``asnumpy`` /
    ``array`` / ``zeros_like`` / ``sqrt`` 与逐元素运算符。

    同一 ``matches`` 重复注册时覆盖前一项，避免模块被 reload 时表无限增长。
    """
    for index, (existing, _) in enumerate(_REGISTERED):
        if existing is matches:
            _REGISTERED[index] = (matches, module)
            return
    _REGISTERED.append((matches, module))


_ADAM_SOURCE = r"""
extern "C" __global__ void adam_update(
    float* p, const float* g, float* m, float* v,
    float lr, float b1, float b2, float eps, float wd,
    float bc1, float bc2, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float gg = g[i] + wd * p[i];
    float mm = b1 * m[i] + (1.0f - b1) * gg;
    float vv = b2 * v[i] + (1.0f - b2) * gg * gg;
    m[i] = mm;
    v[i] = vv;
    p[i] -= lr * (mm / bc1) / (sqrtf(vv / bc2) + eps);
  }
}
"""

_CUPY_ADAM_KERNEL = None


class _CupyOps:
    """``cupy`` 的薄代理：只额外提供 ``adam_update``，其余属性原样转发。

    为什么要代理：优化器用 ``getattr(xp, "adam_update")`` 探测融合入口
    （见 ``optim.py`` 的 ``Adam._update``），而 ``cupy`` 模块本身没有这一项，
    于是 CUDA 上的 Adam 一直退回"每参数十几次 ufunc"的逐元素路径。0.5B
    实测 109.9 ms 对 19.2 ms，占单步三分之一。

    不直接给 ``cupy`` 模块打属性：那会污染同进程里别人的 cupy 命名空间，
    而这里需要的只是训练层自己看到的那一面。
    """

    __slots__ = ()

    def __getattr__(self, name):
        import cupy

        return getattr(cupy, name)

    def adam_update(
        self,
        param,
        grad,
        m,
        v,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        bc1: float,
        bc2: float,
    ) -> None:
        """一次内核完成 m / v / 参数的更新，与逐元素公式逐项等价。"""
        global _CUPY_ADAM_KERNEL
        if _CUPY_ADAM_KERNEL is None:
            import cupy

            _CUPY_ADAM_KERNEL = cupy.RawKernel(_ADAM_SOURCE, "adam_update")
        n = int(param.size)
        # 标量必须显式用 numpy 标量：cupy 把 Python float 当 float64、Python
        # int 当 int32 传，而内核签名是 4 字节 float 与 8 字节 long，类型
        # 错位会让后面的每个参数整体偏移，结果是一整片 NaN。
        f32 = np.float32
        _CUPY_ADAM_KERNEL(
            ((n + 255) // 256,),
            (256,),
            (
                param, grad, m, v,
                f32(lr), f32(beta1), f32(beta2), f32(eps),
                f32(weight_decay), f32(bc1), f32(bc2), np.int64(n),
            ),
        )


_CUPY_OPS = _CupyOps()


def array_module(arr) -> Any:
    """``arr`` 所属的数组模块：numpy、cupy、HIP 运行时或已注册的硬件包。

    HIP 的容器（``backends/hip/runtime.py::DeviceArray``）不是 numpy 子类，
    但它提供了优化器与梯度工具需要的那一面（``ndarray`` / ``asarray`` /
    ``asnumpy`` / ``zeros_like`` / ``sqrt`` 与逐元素运算符）。把运行时模块
    本身当作 ``xp`` 交出去，训练层的分派代码一行都不用改。
    """
    module = type(arr).__module__
    root = module.split(".", 1)[0]
    if root == "cupy":
        return _CUPY_OPS
    if module.startswith("aetherflow.backends.hip"):
        from ..backends.hip import runtime

        return runtime
    for matches, registered in _REGISTERED:
        if matches(arr):
            return registered
    return np


def to_host(arr) -> np.ndarray:
    """转成主机 numpy 数组（设备数组会同步拷回）。"""
    xp = array_module(arr)
    return arr if xp is np else xp.asnumpy(arr)


def host_scalar(value) -> float:
    """把可能是 0 维设备数组的值收成一个 Python float（一次 D2H）。"""
    xp = array_module(value)
    return float(value if xp is np else xp.asnumpy(value))
