"""优化器：SGD（含动量/Nesterov）与 Adam。

三条刻意的约束：

1. **优化器只接收 ``dict[str, ndarray]``，不接收图、不接收 ParameterStore。**
   "梯度从哪来"是自动微分的事，"参数怎么走一步"是优化器的事，混在一起
   会让"换个优化器"变成改训练流程。
2. **原地更新。** 参数数组被 ``p -= ...`` 直接改写，不返回新字典。
   否则调用方忘了替换引用，训练会看起来在跑、实际一步没动。
3. **缺梯度就报错，不补零。** 某个参数没有被损失依赖时，``grads`` 里没有它；
   这时静默跳过会掩盖"这一层根本没参与前向"的真实缺陷。
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, MutableMapping, Optional

import numpy as np

from ._arrays import array_module, to_host

__all__ = ["Optimizer", "SGD", "Adam", "AdamW", "Adagrad", "RMSprop"]


def _host_copy(arr) -> np.ndarray:
    """槽位数组的主机副本：存档里放的永远是 numpy。"""
    return np.array(to_host(arr), copy=True)


def _contiguous_f32(arr) -> bool:
    """单个数组是否可当融合内核的扁平实参：f32 且连续。"""
    return np.dtype(arr.dtype) == np.dtype(np.float32) and arr.flags.c_contiguous


def _fused_adam_ok(param, grad, m, v) -> bool:
    """融合内核的前提：四者是同一种 f32 连续数组。

    内核按扁平下标同时读写参数、梯度与两个矩，任何一项不是连续 f32 都会
    写错位置或读错类型。检查放在这里而不是内核里：不满足时静默退回逐元素
    路径，调用方不必知道有融合这回事。
    """
    f32 = np.dtype(np.float32)
    for arr in (param, grad, m, v):
        if np.dtype(arr.dtype) != f32 or not arr.flags.c_contiguous:
            return False
    return True



class Optimizer:
    """优化器基类：负责参数表校验与步数计数。"""

    def __init__(self, params: MutableMapping[str, np.ndarray], lr: float) -> None:
        if lr <= 0.0:
            raise ValueError(f"学习率必须为正，得到 {lr}")
        self.params = params
        self.lr = float(lr)
        self.step_count = 0

    def rebind(self, params: MutableMapping[str, np.ndarray]) -> None:
        """换成另一张参数表，名字与形状必须与当前完全一致。

        设备态训练需要它：参数从主机数组换成显存数组之后，"优化器改的是哪
        一份数据"必须跟着换。名字集合不许变——动量与一阶/二阶矩都按名字
        索引，悄悄少一个名字会让续训的轨迹与预期不同。

        **槽位也跟着参数走**：``load_training_state`` 把动量恢复成主机数组，
        而设备态的参数表在 rebind 之后已经是显存数组；不迁过去，第一步就会
        在 cupy 的 ufunc 里撞上 numpy 操作数。
        """
        if set(params) != set(self.params):
            raise KeyError(
                "新参数表的名字与当前不一致："
                f"多 {sorted(set(params) - set(self.params))}，"
                f"少 {sorted(set(self.params) - set(params))}"
            )
        for name, arr in params.items():
            if tuple(arr.shape) != tuple(self.params[name].shape):
                raise ValueError(
                    f"参数 {name} 的形状从 {tuple(self.params[name].shape)} "
                    f"变成 {tuple(arr.shape)}；换表不能改形状"
                )
        self.params = params
        for slot in self._slots().values():
            for name, arr in list(slot.items()):
                xp = array_module(params[name])
                if array_module(arr) is not xp:
                    slot[name] = xp.asarray(arr)
        self._invalidate_caches()

    def _invalidate_caches(self) -> None:
        """丢弃与参数/槽位身份相关的缓存（子类按需覆写）。

        ``rebind`` 会换掉整张参数表，``_commit_state`` 会换掉整批槽位；
        任何"这个参数已经验证过布局"之类的结论都必须跟着作废。
        """

    # -- 子类实现 -----------------------------------------------------

    def _update(self, name: str, param: np.ndarray, grad: np.ndarray) -> None:
        raise NotImplementedError

    # -- 对外接口 -----------------------------------------------------

    def prepare_step(self, grads: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """校验并整理这一批梯度，**不改参数、不加步数**。

        与 :meth:`apply_step` 配对，是为了让"多片/多组"的调用方先把全部
        准备工作做完再统一提交：任何一处校验失败都不该留下走了半步的参数。
        """
        missing = [n for n in self.params if n not in grads]
        if missing:
            raise KeyError(
                f"这些参数没有梯度: {missing}。"
                "通常意味着损失不依赖它们；请检查构图，而不是让优化器跳过一个不动的参数"
            )
        unknown = [n for n in grads if n not in self.params]
        if unknown:
            raise KeyError(f"梯度里出现了不认识的参数: {unknown}")

        return {
            name: self._coerce_grad(name, param, grads[name])
            for name, param in self.params.items()
        }

    def apply_step(self, prepared: Mapping[str, np.ndarray]) -> None:
        """用 :meth:`prepare_step` 的结果更新参数并推进步数。"""
        for name, param in self.params.items():
            self._update(name, param, prepared[name])
        self.step_count += 1

    def step(self, grads: Mapping[str, np.ndarray]) -> None:
        """用一批梯度走一步。``grads`` 必须覆盖全部参数。

        先对**全部**参数做形状 / dtype 校验，再统一更新。逐个"校验一个更新
        一个"会在中途失败时留下半步状态：前面的参数已经走了一步，步数却还是
        旧的，续训与调试都会看到不一致的参数。
        """
        self.apply_step(self.prepare_step(grads))

    @staticmethod
    def _coerce_grad(name: str, param: np.ndarray, grad) -> np.ndarray:
        """把梯度对齐到参数所在的设备与 dtype。

        主机态下这就是原来的 ``np.asarray``；设备态下梯度已经是显存数组，
        原样返回（既不做 D2H 也不做拷贝）。
        """
        xp = array_module(param)
        arr = grad if isinstance(grad, xp.ndarray) else xp.asarray(grad)
        if arr.dtype != param.dtype:
            arr = arr.astype(param.dtype, copy=False)
        if tuple(arr.shape) != tuple(param.shape):
            raise ValueError(
                f"参数 {name} 的梯度形状 {tuple(arr.shape)} 与参数形状 {tuple(param.shape)} 不一致"
            )
        return arr

    # -- 状态 ---------------------------------------------------------

    def hyperparams(self) -> dict:
        """影响更新语义的超参。存档把它与槽位绑在一起，加载时逐项校验。

        只存权重与槽位是不够的：``lr`` 从 0.01 改成 0.001 后加载旧存档，
        参数、动量、步数全都"对得上"，续训轨迹却与未中断相差一个量级。
        """
        return {"lr": float(self.lr)}

    def _slots(self) -> Mapping[str, MutableMapping[str, np.ndarray]]:
        """按名字暴露内部槽位（动量 / 一阶矩 / 二阶矩），供存档使用。

        返回的是内部字典本身，不是副本：``state_dict`` 负责拷贝，
        ``load_state_dict`` 负责原地覆盖，两边都不会各自维护第二份真相。
        """
        return {}

    def state_dict(self) -> dict:
        """优化器状态：步数 + 各槽位数组的副本（**不含参数本身**）。

        参数与优化器状态分开存：参数属于模型，槽位属于这次训练过程。
        把两者混在一个对象里，会导致"换优化器就得重存权重"。
        """
        return {
            "step": self.step_count,
            "hyper": self.hyperparams(),
            "slots": {
                slot: {name: _host_copy(arr) for name, arr in arrays.items()}
                for slot, arrays in self._slots().items()
            },
        }

    def load_state_dict(self, state: Mapping, *, restore_lr: bool = False) -> None:
        """恢复步数与槽位。槽位名、参数名、形状任何一处不匹配都直接报错。

        不"能恢复多少恢复多少"：少一个动量数组，续训的轨迹就与没存过不同，
        而这种偏差在损失曲线上几乎看不出来。

        恢复分两步：**先全部校验、构造好待提交的槽位，再一次性换上去**。
        中途失败不会留下"步数已经变成 100、动量还是旧的"这种自相矛盾的状态。
        训练过的存档必须带上全部槽位、且每个槽位覆盖全部参数——只检查
        "存档里出现的名字"，会让 ``{'step': 100, 'slots': {}}`` 这种残缺
        存档把旧槽位原封不动地留下来。

        ``restore_lr=True`` 用于**带学习率调度**的训练：``lr`` 是调度器的
        输出（当前位置），不是静态配置，必须从存档恢复；其余超参仍然严格
        比较。没有调度时 ``lr`` 是人为选的配置，换了就不算同一条轨迹，
        默认的严格比较才是对的。
        """
        prepared, step, restored_lr = self._prepare_state_dict(
            state, restore_lr=restore_lr
        )
        self._commit_state(prepared, step, restored_lr)

    def _prepare_state_dict(
        self, state: Mapping, *, restore_lr: bool = False
    ) -> tuple:
        """校验存档并构造待提交的槽位；**不改任何状态**。

        分片优化器会先把每一片都跑一遍这里，全部通过后再逐片
        ``_commit_state``：否则"前几片已经换掉、最后一片才报错"会留下
        各片步数与槽位不一致的半加载现场。
        """
        slots = dict(state.get("slots") or {})
        restored_lr: Optional[float] = None
        if "hyper" in state:
            saved = {
                key: (value.item() if hasattr(value, "item") else value)
                for key, value in dict(state.get("hyper") or {}).items()
            }
            if restore_lr:
                if "lr" not in saved:
                    raise KeyError(
                        "要求恢复学习率，但存档的超参里没有 lr；"
                        "这份存档不足以确定调度器的当前位置"
                    )
                candidate = float(saved["lr"])
                if not math.isfinite(candidate) or candidate <= 0.0:
                    raise ValueError(f"存档里的学习率 {saved['lr']!r} 不是有限正数")
                restored_lr = candidate
            current = self.hyperparams()
            bad = [
                f"{key}: 存档 {saved.get(key)!r} / 当前 {current.get(key)!r}"
                for key in sorted(set(saved) | set(current))
                if not (restore_lr and key == "lr")
                and saved.get(key) != current.get(key)
            ]
            if bad:
                raise ValueError(
                    "存档里的优化器超参与当前不一致（"
                    + "；".join(bad)
                    + "）。超参决定更新语义，换了超参不能接着旧状态续训"
                )
        elif restore_lr:
            raise KeyError(
                "要求恢复学习率，但存档里没有优化器超参；"
                "这份存档不足以确定调度器的当前位置"
            )
        known = self._slots()
        unknown = set(slots) - set(known)
        if unknown:
            raise KeyError(
                f"存档里的槽位 {sorted(unknown)} 当前优化器没有；"
                f"可用: {sorted(known)}。通常是优化器类型或超参换了"
            )
        step = int(state.get("step", 0))
        if slots or step > 0:
            missing_slots = set(known) - set(slots)
            if missing_slots:
                raise KeyError(
                    f"存档缺少槽位 {sorted(missing_slots)}（步数 {step}）；"
                    "训练过的优化器必须恢复全部槽位，否则续训轨迹与未中断不同"
                )
            for slot in known:
                missing_names = set(self.params) - set(slots.get(slot, {}))
                if missing_names:
                    raise KeyError(
                        f"槽位 {slot} 缺少参数 {sorted(missing_names)}；"
                        "残缺槽位会让这些参数从零动量重新开始"
                    )

        prepared: Dict[str, Dict[str, np.ndarray]] = {}
        for slot, arrays in slots.items():
            bucket: Dict[str, np.ndarray] = {}
            for name, arr in arrays.items():
                if name not in self.params:
                    raise KeyError(f"槽位 {slot} 里的参数 {name!r} 不在当前参数表中")
                shape = self.params[name].shape
                if np.shape(arr) != shape:
                    raise ValueError(
                        f"槽位 {slot}/{name} 的形状 {np.shape(arr)} 与参数形状 {shape} 不一致"
                    )
                bucket[name] = array_module(self.params[name]).array(
                    arr, dtype=self.params[name].dtype, copy=True
                )
            prepared[slot] = bucket

        return prepared, step, restored_lr

    def _commit_state(
        self,
        prepared: Dict[str, Dict[str, np.ndarray]],
        step: int,
        restored_lr: Optional[float],
    ) -> None:
        """把 ``_prepare_state_dict`` 的结果一次性换上去（这一步不会再失败）。"""
        known = self._slots()
        for slot, bucket in prepared.items():
            known[slot].clear()
            known[slot].update(bucket)
        self.step_count = step
        if restored_lr is not None:
            self.lr = restored_lr
        self._invalidate_caches()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(lr={self.lr:g}, steps={self.step_count})"


class SGD(Optimizer):
    """随机梯度下降。

    ``momentum`` 为 0 时退化为最朴素的 SGD；``nesterov=True`` 时按
    ``g + mu * buf`` 而不是 ``buf`` 更新（注意这里 buf 已经包含了当前梯度，
    与 PyTorch 的写法一致）。``weight_decay`` 是 L2 惩罚，加在**梯度**上
    （而不是直接缩参数），所以它与动量/自适应学习率的交互是可解释的。
    """

    def __init__(
        self,
        params: MutableMapping[str, np.ndarray],
        lr: float = 0.01,
        momentum: float = 0.0,
        nesterov: bool = False,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        if momentum < 0.0 or momentum >= 1.0:
            raise ValueError(f"momentum 必须落在 [0, 1)，得到 {momentum}")
        if nesterov and momentum == 0.0:
            raise ValueError("nesterov 需要 momentum > 0")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay 不能为负，得到 {weight_decay}")
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.weight_decay = float(weight_decay)
        self._buf: Dict[str, np.ndarray] = {}

    def _slots(self) -> Mapping[str, MutableMapping[str, np.ndarray]]:
        # momentum=0 时没有状态：返回空表，而不是一堆永不使用的零数组
        return {"buf": self._buf} if self.momentum else {}

    def hyperparams(self) -> dict:
        return {
            **super().hyperparams(),
            "momentum": self.momentum,
            "nesterov": self.nesterov,
            "weight_decay": self.weight_decay,
        }

    def _update(self, name: str, param: np.ndarray, grad: np.ndarray) -> None:
        g = grad
        if self.weight_decay:
            g = g + self.weight_decay * param
        if not self.momentum:
            param -= self.lr * g
            return
        buf = self._buf.get(name)
        if buf is None:
            # 按参数所在设备分配：设备态下槽位也必须留在显存
            buf = array_module(param).zeros_like(param)
            self._buf[name] = buf
        buf *= self.momentum
        buf += g
        direction = g + self.momentum * buf if self.nesterov else buf
        param -= self.lr * direction


class Adam(Optimizer):
    """Adam（含偏差修正）。

    偏差修正不是可选项：第一步 ``m`` 是 ``(1-beta1)*g``，不修正时更新量
    只有应有值的 1/10（默认 beta1=0.9），学习率实际上被悄悄缩小了一个量级。

    ``weight_decay`` 默认是 L2 口径（加到梯度上）；``AdamW`` 把
    ``decoupled_weight_decay`` 置 True，改成直接收缩参数。两者不能混用，
    否则同一份存档加载到另一个优化器会得到不同的轨迹。

    ``amsgrad=True`` 时用二阶矩的历史最大值做分母（AMSGrad），抑制
    "近期梯度变小导致步长突然放大"的振荡；代价是多一份与参数等大的槽位，
    并使用逐元素路径（设备融合内核没有这个槽位）。
    """

    #: 是否使用解耦权重衰减（AdamW）。子类覆写，不通过构造参数切换：
    #: 两种口径的更新语义不同，用布尔开关会让存档里的超参看起来一样。
    decoupled_weight_decay = False

    def __init__(
        self,
        params: MutableMapping[str, np.ndarray],
        lr: float = 0.001,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ) -> None:
        super().__init__(params, lr)
        beta1, beta2 = float(betas[0]), float(betas[1])
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"betas 必须落在 [0, 1)，得到 {betas}")
        if eps <= 0.0:
            raise ValueError(f"eps 必须为正，得到 {eps}")
        if not isinstance(amsgrad, bool):
            raise TypeError(f"amsgrad 必须是 bool，得到 {type(amsgrad).__name__}")
        # 半精度参数不能直接交给 Adam：``eps=1e-8`` 在 f16 里下溢成 0，
        # 梯度为零时 ``v=0``，更新量是 ``0 / (sqrt(0) + 0) = NaN``，一次
        # 零梯度就能把参数写成 NaN。f32 master 权重 + GradScaler 是这里的
        # 正确用法（GradScaler 只管反向的动态范围，管不了这个 eps）。
        for name, param in params.items():
            dt = np.dtype(param.dtype)
            if dt.kind == "f" and dt.itemsize < 4:
                raise TypeError(
                    f"参数 {name} 的 dtype 是 {dt}，Adam 不能直接更新半精度参数；"
                    "请用 f32 master 权重（更新后再转半精度存储），"
                    "反向的动态范围交给 GradScaler"
                )
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay 不能为负，得到 {weight_decay}")
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.amsgrad = amsgrad
        self._m: Dict[str, np.ndarray] = {}
        self._v: Dict[str, np.ndarray] = {}
        # AMSGrad 的"历史最大二阶矩"：只在这一模式存在，默认不占槽位，
        # 旧存档的超参与槽位集合因此保持原样。
        self._vmax: Dict[str, np.ndarray] = {}
        # 每参数的后端模块与"融合可用"结论：设备态下每步都要用，重复探测
        # （``array_module`` 的类型链 + 四次连续性检查）在 60 个参数上能占
        # 更新段的两成。参数表或槽位一换就由 ``_invalidate_caches`` 作废。
        self._xp_cache: Dict[str, object] = {}
        self._fused: Dict[str, tuple] = {}

    def _invalidate_caches(self) -> None:
        self._xp_cache.clear()
        self._fused.clear()

    def _slots(self) -> Mapping[str, MutableMapping[str, np.ndarray]]:
        slots = {"m": self._m, "v": self._v}
        if self.amsgrad:
            slots["vmax"] = self._vmax
        return slots

    def hyperparams(self) -> dict:
        # 逐个标量展开：存档写的是 manifest 标量，列表要先自己拆开
        hyper = {
            **super().hyperparams(),
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
        }
        # 只在开启时出现：默认 False 的存档与旧版本逐项一致，能直接加载。
        if self.amsgrad:
            hyper["amsgrad"] = True
        return hyper

    def _update(self, name: str, param: np.ndarray, grad: np.ndarray) -> None:
        xp = self._xp_cache.get(name)
        if xp is None:
            xp = array_module(param)
            self._xp_cache[name] = xp

        m = self._m.get(name)
        v = self._v.get(name)
        if m is None:
            m = xp.zeros_like(param)
            v = xp.zeros_like(param)
            self._m[name] = m
            self._v[name] = v
            if self.amsgrad:
                self._vmax[name] = xp.zeros_like(param)

        # 解耦衰减在更新前先收缩参数；L2 口径则把衰减项加进梯度（融合内核
        # 自己算）。两者只差这一处，后面的偏差修正与自适应步长完全相同。
        decay = 0.0
        if self.weight_decay:
            if self.decoupled_weight_decay:
                param *= 1.0 - self.lr * self.weight_decay
            else:
                decay = float(self.weight_decay)

        # 设备容器可以提供 ``adam_update``：一次内核完成这一步的全部算术。
        # 逐元素走 ufunc 时，一个参数要发十几次小内核，launch 开销在小模型
        # 上能占到单步的百分之几；融合后每个参数只剩一次。内核自己算
        # weight decay，所以这里传**原始**梯度——先做 `g + wd*p` 等于让每个
        # 参数白白多发两次内核，融合的收益当场少一大截。解耦口径下参数已经
        # 收缩过，内核的 wd 传 0。
        fused = getattr(xp, "adam_update", None)
        if fused is not None and not self.amsgrad:
            # AMSGrad 需要"历史最大二阶矩"，融合内核没有这个槽位；开启时
            # 退回逐元素路径，正确性优先。
            # 参数与两个矩都常驻，身份不变；梯度每步是新数组，布局必须
            # 每步单独查。只省掉前三个的重复探测。
            known = self._fused.get(name)
            if (
                known is not None
                and known[0] is param
                and known[1] is m
                and known[2] is v
                and _contiguous_f32(grad)
            ):
                ok = True
            else:
                ok = _fused_adam_ok(param, grad, m, v)
                if ok:
                    self._fused[name] = (param, m, v)
            if ok:
                t = self.step_count + 1
                fused(
                    param, grad, m, v,
                    float(self.lr), float(self.beta1), float(self.beta2),
                    float(self.eps), decay,
                    float(1.0 - math.pow(self.beta1, t)),
                    float(1.0 - math.pow(self.beta2, t)),
                )
                return

        g = grad
        if decay:
            g = g + decay * param

        m *= self.beta1
        m += (1.0 - self.beta1) * g
        v *= self.beta2
        v += (1.0 - self.beta2) * (g * g)

        t = self.step_count + 1
        m_hat = m / (1.0 - math.pow(self.beta1, t))
        if self.amsgrad:
            # 单调不减的二阶矩才有 AMSGrad 的收敛界；取逐元素最大值。
            vmax = self._vmax[name]
            xp.maximum(vmax, v, out=vmax)
            v_hat = vmax / (1.0 - math.pow(self.beta2, t))
        else:
            v_hat = v / (1.0 - math.pow(self.beta2, t))
        param -= self.lr * m_hat / (xp.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    """AdamW：解耦权重衰减。

    ``p ← p - lr * wd * p`` 与自适应步长分开做（PyTorch ``AdamW`` 的口径），
    而 ``Adam`` 的 ``weight_decay`` 是加进梯度的 L2。``weight_decay`` 非零时
    两条轨迹不同：L2 会被二阶矩缩放，解耦项不会。

    默认 ``weight_decay=0.01``，与 PyTorch 一致；``Adam`` 默认 0，保持既有
    行为不变。存档里多一个 ``decoupled`` 超参，Adam 与 AdamW 的状态不能互相
    加载——否则同一份动量会按另一种衰减口径继续跑。
    """

    decoupled_weight_decay = True

    def __init__(
        self,
        params: MutableMapping[str, np.ndarray],
        lr: float = 0.001,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        amsgrad: bool = False,
    ) -> None:
        super().__init__(
            params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            amsgrad=amsgrad,
        )

    def hyperparams(self) -> dict:
        return {**super().hyperparams(), "decoupled": True}


class Adagrad(Optimizer):
    """AdaGrad：累积历史梯度平方，按 ``1 / sqrt(sum)`` 缩放逐元素步长。

    与 Adam 的区别是**没有衰减**：早期的大梯度会永久压低该位置的步长，
    后期几乎停走。它在稀疏特征（embedding、推荐）上仍然有效，因为没被
    激活过的位置分母一直很小，一激活就能走一大步。

    ``weight_decay`` 是 L2 口径（加在梯度上）；``lr_decay`` 让学习率按
    ``lr / (1 + step * lr_decay)`` 额外衰减，与 PyTorch 的 Adagrad 一致。
    """

    def __init__(
        self,
        params: MutableMapping[str, np.ndarray],
        lr: float = 0.01,
        eps: float = 1e-10,
        weight_decay: float = 0.0,
        lr_decay: float = 0.0,
        initial_accumulator_value: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        if eps <= 0.0:
            raise ValueError(f"eps 必须为正，得到 {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay 不能为负，得到 {weight_decay}")
        if lr_decay < 0.0:
            raise ValueError(f"lr_decay 不能为负，得到 {lr_decay}")
        if initial_accumulator_value < 0.0:
            raise ValueError(
                f"initial_accumulator_value 不能为负，得到 {initial_accumulator_value}"
            )
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.lr_decay = float(lr_decay)
        self.initial_accumulator_value = float(initial_accumulator_value)
        self._sum: Dict[str, np.ndarray] = {}

    def _slots(self) -> Mapping[str, MutableMapping[str, np.ndarray]]:
        return {"sum": self._sum}

    def hyperparams(self) -> dict:
        return {
            **super().hyperparams(),
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "lr_decay": self.lr_decay,
            "initial_accumulator_value": self.initial_accumulator_value,
        }

    def _update(self, name: str, param: np.ndarray, grad: np.ndarray) -> None:
        xp = array_module(param)
        g = grad + self.weight_decay * param if self.weight_decay else grad
        acc = self._sum.get(name)
        if acc is None:
            acc = xp.full_like(param, self.initial_accumulator_value)
            self._sum[name] = acc
        acc += g * g
        # step_count 是**已完成的**步数：第 0 步取 lr，与 PyTorch 的
        # ``clr = lr / (1 + (t-1) * lr_decay)`` 对齐。
        clr = self.lr / (1.0 + self.step_count * self.lr_decay)
        param -= clr * g / (xp.sqrt(acc) + self.eps)


class RMSprop(Optimizer):
    """RMSprop：用梯度平方的指数滑动平均归一化步长。

    ``centered=True`` 时再减去梯度均值的平方（方差归一化），对持续同号的
    梯度更稳；``momentum`` 在归一化之后再加一次动量，与 PyTorch 的顺序一致。
    ``weight_decay`` 是 L2 口径（加在梯度上）。
    """

    def __init__(
        self,
        params: MutableMapping[str, np.ndarray],
        lr: float = 0.01,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ) -> None:
        super().__init__(params, lr)
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"alpha 必须落在 [0, 1)，得到 {alpha}")
        if eps <= 0.0:
            raise ValueError(f"eps 必须为正，得到 {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay 不能为负，得到 {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum 必须落在 [0, 1)，得到 {momentum}")
        if not isinstance(centered, bool):
            raise TypeError(f"centered 必须是 bool，得到 {type(centered).__name__}")
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.momentum = float(momentum)
        self.centered = centered
        self._square_avg: Dict[str, np.ndarray] = {}
        self._grad_avg: Dict[str, np.ndarray] = {}
        self._buf: Dict[str, np.ndarray] = {}

    def _slots(self) -> Mapping[str, MutableMapping[str, np.ndarray]]:
        slots: Dict[str, MutableMapping[str, np.ndarray]] = {
            "square_avg": self._square_avg
        }
        if self.momentum:
            slots["buf"] = self._buf
        if self.centered:
            slots["grad_avg"] = self._grad_avg
        return slots

    def hyperparams(self) -> dict:
        return {
            **super().hyperparams(),
            "alpha": self.alpha,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "momentum": self.momentum,
            "centered": self.centered,
        }

    def _update(self, name: str, param: np.ndarray, grad: np.ndarray) -> None:
        xp = array_module(param)
        g = grad + self.weight_decay * param if self.weight_decay else grad
        sq = self._square_avg.get(name)
        if sq is None:
            sq = xp.zeros_like(param)
            self._square_avg[name] = sq
        sq *= self.alpha
        sq += (1.0 - self.alpha) * (g * g)
        if self.centered:
            avg = self._grad_avg.get(name)
            if avg is None:
                avg = xp.zeros_like(param)
                self._grad_avg[name] = avg
            avg *= self.alpha
            avg += (1.0 - self.alpha) * g
            denom = xp.sqrt(sq - avg * avg) + self.eps
        else:
            denom = xp.sqrt(sq) + self.eps
        if self.momentum:
            buf = self._buf.get(name)
            if buf is None:
                buf = xp.zeros_like(param)
                self._buf[name] = buf
            buf *= self.momentum
            buf += g / denom
            param -= self.lr * buf
            return
        param -= self.lr * g / denom
