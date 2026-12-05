"""执行计划：把内核函数预绑定到执行组，逐元素链与 conv 后融合的静态展开。"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
from ..ir.graph import Graph, Node
from ..ir.types import DType
from ..lower.elementwise import ElemInput, ElemStep, apply_op, build_chain, channel_broadcast
from ..lower.kernel import Index, Num
from ..lower.plan import (
    CONV_SHARED_LIMIT,
    CONV_WINOGRAD_TILE,
    VEC4_ALIGN,
    cdiv,
    conv_winograd_supported,
    plan_elementwise,
    plan_reduce_tiled,
)
import numpy as np
from .device_shared import (
    FP8_DTYPES,
    FP8_OPS,
    _INDEX_ARGS,
    _INDEX_DTYPES,
    _LAYOUT_OPS,
    _chainable,
    _group_elementwise,
    _pair,
    _step_params,
)


#: 逐 batch 调用二维 GEMM 的批次数上限。超过它时 launch 开销会吃掉省下的
#: transpose / reduce 拷贝，仍交给原来的批量路径。
_FUSED_GEMM_MAX_BATCH = 16


class _ChainView:
    """``_planned_chain`` 的最小输入：它只读 ``group.nodes``。"""

    __slots__ = ("nodes",)

    def __init__(self, nodes) -> None:
        self.nodes = nodes


def _prod(dims) -> int:
    n = 1
    for dim in dims:
        n *= int(dim)
    return n


def _mul_reduce_triplet(shape, y_shape, axis):
    """``mul`` 的广播侧能否写成 ``(o/y_odiv)*y_so + r*y_sr + i*y_si``。

    ``mul`` 的输出按 ``(outer, reduce, inner)`` 三段看。与输出同形的一侧可以
    直接按线性下标读，另一侧（广播出来的视图）必须能用上面的三段线性式
    表达，否则不融合。允许的广播位置：

    - 归约轴上为 1（``(B,H,T,1,hd)`` 乘 ``(B,H,T,W,hd)``）；
    - inner 段整体为 1；
    - outer 段的**末尾**连续若干维为 1（``(B,T,1,N)`` 乘 ``(B,T,D,N)``）。

    最后一条靠 ``y_odiv`` 把 outer 的展平下标除回外层：1 只允许出现在后缀，
    是因为中间出现 1 会让"展平下标 × 固定 stride"不再对齐。

    返回 ``(y_odiv, y_so, y_sr, y_si)``；不可表达时返回 ``None``。
    """
    rank = len(shape)
    if len(y_shape) != rank:
        return None
    for dim, y_dim in zip(shape, y_shape):
        if y_dim != dim and y_dim != 1:
            return None
    outer = shape[:axis]
    inner = shape[axis + 1 :]
    y_outer = y_shape[:axis]
    y_inner = y_shape[axis + 1 :]
    if all(dim == 1 for dim in y_inner):
        y_si = 0
    elif tuple(y_inner) == tuple(inner):
        y_si = 1
    else:
        return None
    y_reduce = int(y_shape[axis])
    if y_reduce == 1:
        y_sr = 0
    elif y_reduce == shape[axis]:
        y_sr = _prod(y_inner)
    else:
        return None
    keep = len(y_outer)
    while keep > 0 and int(y_outer[keep - 1]) == 1:
        keep -= 1
    if tuple(int(dim) for dim in y_outer[:keep]) != tuple(outer[:keep]):
        return None
    if keep > 0:
        y_odiv = _prod(outer[keep:])
        # 广播侧的 outer 段元素 stride 只由它自己的 reduce / inner 段决定。
        y_so = y_reduce * _prod(y_inner)
    else:
        y_odiv = _prod(outer) if outer else 1
        y_so = 0
    return int(y_odiv), int(y_so), int(y_sr), int(y_si)


def _is_gemm_matrix(vtype) -> bool:
    """可作为转置 GEMM 操作数的静态矩阵类型。

    只要求秩 >= 2、各维为正、dtype 受 GEMM 支持；批量维的形态留给
    ``_batched_gemm_foldable`` 判断，不再要求前导维全为 1。
    """
    if not vtype.is_static:
        return False
    shape = tuple(int(d) for d in vtype.shape)
    return (
        len(shape) >= 2
        and all(d > 0 for d in shape)
        and vtype.dtype in (DType.F32, DType.F16, DType.BF16)
    )


def _transposes_last_two(node: Node) -> bool:
    """转置是否只交换最后两维（前导维保持原顺序）。

    这样的转置可以**逐 batch** 折叠进 GEMM 的转置位：``(B,M,K)`` 的
    ``perm=(0,2,1)`` 就是 ``B`` 个二维转置，批量 GEMM 的转置位对每个
    batch 同时成立。之前的实现只认前导维全 1 的三维写法，训练图里的
    ``(4, seq, d)`` 一律被漏掉。
    """
    perm = tuple(int(p) for p in node.attrs["perm"])
    if len(perm) < 2 or perm[:-2] != tuple(range(len(perm) - 2)):
        return False
    if perm[-2:] != (len(perm) - 1, len(perm) - 2):
        return False
    return _is_gemm_matrix(node.inputs[0].type)


def _batched_gemm_foldable(matmul: Node) -> bool:
    """两个操作数的批量维能否表达成"逐 batch 切片 / 整批复用"。

    批量维等于输出批量维时按 batch 切片；全为 1 时整批复用（``stride=0``
    的等价物）；其余部分广播无法用单一切片表达，留给原来的批量 GEMM。
    """
    out_type = matmul.output.type
    if not _is_gemm_matrix(out_type):
        return False
    out_batch = tuple(int(d) for d in out_type.shape[:-2])
    for value in matmul.inputs:
        if not _is_gemm_matrix(value.type):
            return False
        batch = tuple(int(d) for d in value.type.shape[:-2])
        if batch != out_batch and not all(d == 1 for d in batch):
            return False
    return True


class _PlanMixin:
    """执行计划：把内核函数预绑定到执行组，逐元素链与 conv 后融合的静态展开。"""

    # ------------------------------------------------------------------
    # 批量派发：把逐节点的校验挪到计划构建期
    # ------------------------------------------------------------------

    def _prepare_plan(self, plan) -> None:
        """为每个执行组预绑定内核函数（``invoke`` 的检查只做一次）。

        设备端每个节点都要过一遍"算子是否注册 + 每个输入 dtype 是否受支持"，
        24 节点的图每步因此扔掉几十微秒。这些判定只取决于 IR：图输入在入口
        已 cast 成声明类型，组输出在骨架里也按声明 cast，所以运行期看到的
        dtype 恒等于声明 dtype。判定一次就够了。

        任何一条不满足就把整组留在原路径上（``kernels`` 保持 ``None``），
        这样"未实现算子 / 不支持 dtype"仍在第一次执行时按原来的时机和文案
        抛出，不会因为预判而提前或消失。

        两遍扫描：常量副本要先全部上传，第二遍才知道哪些 conv 的权重来自
        常量（见 :meth:`_holds_constant_weight`）。
        """
        constant_ids = set()
        constant_values: Dict[int, Any] = {}
        for group in plan:
            # 常量节点的值只写在属性里、与运行期输入无关，因此在计划期上传
            # 一次就够：每次执行都 H2D 一份，正是 5.161 里"折叠产物大而原
            # 计算便宜时反而倒退"（mask 用例逐节点 GPU 时间 +22.4%）的根因。
            # 计划随图的版本号缓存，设备数组因此与图同寿命；切卡 / 关闭
            # arena 时由 ``_clear_plan_values`` 清掉。
            if len(group.nodes) != 1:
                continue
            node = group.nodes[0]
            if node.op.name == "constant":
                # i32 也在其中：它是 embedding / gather 的索引表，同样与运行期
                # 无关。漏掉它，捕获轮会在 ``begin_capture`` 之后才第一次
                # 物化，驱动直接拒绝捕获流上的 H2D（"H2D transfers are
                # disallowed"），整张图退回逐节点执行。
                if node.output.type.dtype in (DType.F32, DType.F16, DType.I32):
                    value = self._op_constant(node, (), node.attrs)
                    group.constants[node.output.id] = value
                    constant_ids.add(node.output.id)
                    constant_values[node.output.id] = value
                continue
            # 常量的一次 reshape 只是一次视图：目标形状与元素个数在 IR 上已经
            # 定死，运行期再派发一次没有任何数据工作可做（见
            # :meth:`_fold_constant_reshape`）。
            folded = self._fold_constant_reshape(node, constant_values)
            if folded is not None:
                group.constants[node.output.id] = folded
                constant_ids.add(node.output.id)
                constant_values[node.output.id] = folded
        for group in plan:
            fns = []
            for node in group.nodes:
                fn = self._planned_kernel(node)
                if fn is None:
                    fns = None
                    break
                if self._holds_constant_weight(node, constant_ids):
                    # 权重是常量：Winograd 的 ``U = G g G^T`` 只与权重有关，
                    # 可以跟着计划一起驻留（见 ``_conv2d_winograd_fused``）。
                    # 静态 3x3 的整条 launch 还能在计划期展开：形状、线程铺法、
                    # 标量参数都不随执行变化，运行期只剩分配与一次内核调用。
                    prepared = self._planned_winograd_fused(node)
                    if prepared is None:
                        prepared = self._planned_winograd(node)
                    fn = prepared if prepared is not None else self._resident_conv2d(fn)
                fns.append(fn)
            if fns is not None:
                group.kernels = tuple(fns)
                if len(group.nodes) > 1:
                    if group.nodes[0].op.name == "conv2d":
                        # conv + epilogue：链首不是逐元素算子，不能走
                        # ``_planned_chain``；绑定一个整组闭包，把链内联进
                        # conv 内核的写回点（见 ``_planned_conv_epilogue``）。
                        group.fused = self._planned_conv_epilogue(group)
                    elif group.nodes[0].op.name == "transpose":
                        if group.nodes[-1].op.name == "matmul":
                            group.fused = self._planned_transpose_matmul(group)
                        elif group.nodes[1].op.name == "mul":
                            # transpose + mul + reduce_sum：转置只为这条归约
                            # 服务时折进行号映射（见 ``_planned_mul_reduce``）。
                            group.fused = self._planned_mul_reduce(group)
                    elif group.nodes[0].op.name == "pad":
                        # pad + 同形 add：一个内核直接写 ``y + pad(x)``，不再
                        # 为零填充物化中间块（见 ``_planned_pad_add``）。
                        group.fused = self._planned_pad_add(group)
                    elif (
                        group.nodes[0].op.name == "mul"
                        and group.nodes[1].op.name == "reduce_sum"
                    ):
                        # mul + reduce_sum：乘法内联进归约内核，省掉中间乘积
                        # 的整块写回与读入（见 ``_planned_mul_reduce``）。
                        group.fused = self._planned_mul_reduce(group)
                        if group.fused is None:
                            group.chain = self._planned_chain(group)
                    elif group.nodes[0].op.name in ("reduce_sum", "reduce_mean"):
                        # reduce_* + 标量 mul/div：缩并进归约内核的写回点，
                        # 省掉中间结果的写回与再读入（见 ``_planned_reduce_scale``）。
                        group.fused = self._planned_reduce_scale(group)
                        if group.fused is None:
                            group.chain = self._planned_chain(group)
                    else:
                        group.chain = self._planned_chain(group)

    def _fold_constant_reshape(self, node: Node, values: Dict[int, Any]):
        """常量上的 ``reshape`` 在计划期折成视图；不是这种情形返回 ``None``。

        ``reshape`` 不读也不写数据，只换元数据。输入是计划期已上传的常量时，
        "运行期再 reshape 一次"与"计划期 reshape 好、运行期直接取用"逐位相同，
        但前者每层要付一次派发 / 形状比对 / 写回环境。8 层 conv-bn-relu 的
        ``channel`` 形态（BN 参数以 ``(C,)`` 给出、再 reshape 成 ``(1,C,1,1)``）
        因此比 ``channel4d`` 多约 0.1 ms，折掉这两处就追平。

        只折"目标形状全是字面整数"的 reshape：含符号维时目标随绑定变化，
        必须留给运行期按本次绑定解析。返回值仍是视图（与 ``_op_reshape``
        同一条数据路径）；不登记 arena 别名，因为常量在计划存活期内不会被
        回收，源数组由 ``constant_values`` 与 ``group.constants`` 双双持有。
        """
        if node.op.name != "reshape" or len(node.inputs) != 1:
            return None
        src = values.get(node.inputs[0].id)
        if src is None:
            return None
        target = node.attrs.get("shape") if isinstance(node.attrs, dict) else None
        if not target or not all(isinstance(d, int) for d in target):
            return None
        return self.cp.reshape(src, tuple(int(d) for d in target))

    @staticmethod
    def _holds_constant_weight(node: Node, constant_ids) -> bool:
        """conv 的权重是不是一个常量节点的输出。

        只有这种情况才允许缓存权重变换的结果。判据是 IR 结构（权重由
        ``constant`` 节点产生），不是"指针看起来没变"——后者在权重是图
        输入时会把原地更新的新值算成旧值，且没有任何可观测的迹象。
        """
        if node.op.name != "conv2d" or len(node.inputs) < 2:
            return False
        if node.inputs[0].type.dtype is not DType.F32:
            return False
        return node.inputs[1].id in constant_ids

    @staticmethod
    def _resident_conv2d(fn):
        """给 conv 内核挂一个"权重变换结果"的盒子（惰性、随计划存活）。

        盒子在第一次真正走融合内核时才填：计划期还不知道 cuDNN 会不会
        接管这一层，白算一次 ``U`` 只是浪费。盒子由 ``group.kernels``
        持有，因此与执行计划同寿命；计划作废（``_clear_plan_values`` /
        ``_drop_plan``）时盒子一起消失，不会跨图误用。
        """
        box: List[Any] = []

        def call(node, args, attrs):
            return fn(node, args, attrs, resident=box)

        return call

    def _winograd_static(self, node: Node, kinds: Tuple[str, ...]):
        """静态 3x3 conv 的解析结果 ``(dims, has_bias)``；不适用时返回 ``None``。

        ``kinds`` 是调用方愿意在计划期展开的实现名（融合版 / 四段版）。
        形状校验、cuDNN 让位判据与 ``_pick_conv_kernel`` 的调用都只写这一处，
        两份展开因此共用同一套阈值。显式 ``conv_impl`` 直接就是实现名，
        只有 ``auto`` 才去问判据。
        """
        if self.conv_impl not in ("auto",) + tuple(kinds):
            return None
        try:
            x_type = node.inputs[0].type
            w_type = node.inputs[1].type
            b_type = node.inputs[2].type if len(node.inputs) > 2 else None
            if not x_type.is_static or not w_type.is_static:
                return None
            if b_type is not None and not b_type.is_static:
                return None
            if len(x_type.shape) != 4 or len(w_type.shape) != 4:
                return None
            if x_type.dtype is not DType.F32:
                return None
            n, c, h, w = (int(v) for v in x_type.shape)
            o, cw, kh, kw = (int(v) for v in w_type.shape)
            attrs = node.attrs
            if int(attrs.get("groups", 1)) != 1 or cw != c:
                return None
            sh, sw = _pair(attrs.get("stride", (1, 1)))
            ph, pw = _pair(attrs.get("padding", (0, 0)))
            dh, dw = _pair(attrs.get("dilation", (1, 1)))
            if not conv_winograd_supported(kh=kh, kw=kw, sh=sh, sw=sw, dh=dh, dw=dw):
                return None
            ho = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
            wo = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
            if ho <= 0 or wo <= 0:
                return None
            has_bias = b_type is not None
            if has_bias and tuple(int(v) for v in b_type.shape) != (o,):
                return None
            k = c * kh * kw
            dims = dict(
                n=n,
                c=c,
                h=h,
                w=w,
                o=o,
                kh=kh,
                kw=kw,
                ho=ho,
                wo=wo,
                sh=sh,
                sw=sw,
                ph=ph,
                pw=pw,
                dh=dh,
                dw=dw,
                k=k,
            )
            flops = 2.0 * n * o * ho * wo * k / 1e9
            if self._pick_cudnn(self.cp.float32, 1, flops):
                return None
            kind = (
                self.conv_impl
                if self.conv_impl != "auto"
                else self._pick_conv_kernel(weight_resident=True, **dims)
            )
            if kind not in kinds:
                return None
            return dims, has_bias
        except Exception:  # noqa: BLE001 - 预解析失败只影响这条优化
            return None

    def _planned_winograd_fused(self, node: Node, epilogue=None, extra=(), epi_key=None):
        """静态 3x3 conv 的融合 Winograd launch，在计划期展开成闭包。

        运行期每次重新走 ``_op_conv2d`` 的代价不在内核：形状解包、``_pair``、
        ``_pick_conv_kernel``、``_kind``、``_kernel`` 查表与十几个 ``np.int32``
        的打包，在 A800 上合计约 15～20 µs，已经和 c16 的内核本身同量级。
        这些量在静态图上**只取决于 IR**，与绑定值无关，因此可以提前算好。

        只覆盖 ``auto`` / 显式 ``winograd_fused`` 且判据确实选中融合版的形状：
        实现选择仍由 ``_pick_conv_kernel`` 这一份判据给出，不在这里复制阈值。
        任何一条不满足就返回 ``None``，运行期走原来的 ``_op_conv2d``——报错
        时机与文案因此完全不变。

        权重必须来自常量节点（调用方已保证）：``U`` 由闭包持有的 ``box``
        驻留，与执行计划同寿命；形状或 dtype 变了就回落原路径重算，不会拿
        旧 ``U`` 算新权重。
        """
        parsed = self._winograd_static(node, ("winograd_fused",))
        if parsed is None:
            return None
        dims, has_bias = parsed
        n, c, h, w, o = dims["n"], dims["c"], dims["h"], dims["w"], dims["o"]
        ho, wo, ph, pw = dims["ho"], dims["wo"], dims["ph"], dims["pw"]
        try:
            tt = CONV_WINOGRAD_TILE
            shared = 16 * c * tt * 4
            if shared > CONV_SHARED_LIMIT:
                return None
            th, tw = cdiv(ho, 2), cdiv(wo, 2)
            nt = n * th * tw
            # 权重变换的线程铺法：与 ``_conv2d_winograd_fused`` 的 ``_grid``
            # 同一个键，缓存命中后只做一次字典查找。
            self._grid("conv2d", o * c)
            static = (
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(o),
                np.int32(th),
                np.int32(tw),
                np.int32(ho),
                np.int32(wo),
                np.int32(ph),
                np.int32(pw),
                np.int32(nt),
                np.int32(tt),
                np.int32(1 if has_bias else 0),
            )
            out_shape = (n, o, ho, wo)
            x_shape = (n, c, h, w)
            grid = (cdiv(nt, tt),)
            block = (tt * o,)
            cp = self.cp
            box: List[Any] = []

            def call(node, args, attrs):
                x = args[0]
                # 图输入可能以不同形状 / 非连续视图进来：这两种情况要求
                # 重新解析与可能的一次 ascontiguousarray，交回原路径。
                if x.shape != x_shape or x.dtype != cp.float32 or not x.flags.c_contiguous:
                    if epilogue is not None:
                        return None
                    return self._op_conv2d(node, args, attrs, resident=box)
                u = box[0] if box else None
                if u is None:
                    # 首次：让原实现算 U 并填进盒子，之后的执行才走快路径。
                    return self._conv2d_winograd_fused(
                        x,
                        args[1],
                        args[2] if has_bias else None,
                        resident=box,
                        epilogue=epilogue,
                        extra=extra,
                        extra_args=tuple(args[len(node.inputs) :]),
                        **dims,
                    )
                bias = args[2] if has_bias else None
                out = cp.empty(out_shape, dtype=x.dtype)
                bp = x if bias is None else self._contig(bias)
                fused_key = ("winograd_fused", "f32")
                if epi_key is not None:
                    fused_key += ((epi_key,),)
                self._kernel(
                    fused_key,
                    lambda: self.codegen.render(
                        self.codegen.winograd_fused_source(epilogue=epilogue, extra=extra),
                        cp.float32,
                    ),
                    "winograd_fused",
                )(
                    grid,
                    block,
                    (x, u, bp, out) + static + tuple(args[len(node.inputs) :]),
                    shared_mem=shared,
                )
                return out

            return call
        except Exception:  # noqa: BLE001 - 预解析失败只影响这条优化
            return None

    def _planned_winograd(self, node: Node, epilogue=None, extra=(), epi_key=None):
        """静态 3x3 conv 的四段 Winograd，在计划期展开成闭包。

        ``epilogue`` 非空时，闭包把后继逐元素链内联进输出变换内核：``Y``
        不再物化一次再被链读回来。``args`` 的前 ``len(node.inputs)`` 项是
        conv 自己的输入，之后是按 ``extra`` 顺序排的额外张量（由调用方的
        融合闭包拼上来）。

        ``overhead_compare`` 在 c64 上的分解：burst 0.113 / kernel 0.085 /
        三段内核 + GEMM 合计 0.044 ms。缺口里有三块中间缓冲的 ``cp.empty``、
        二十多个 ``np.int32`` 与三次 ``_grid`` / ``_kernel`` 查表——全都只取决于
        IR。展开后运行期只剩四次分配与四次提交。

        实现选择仍由 ``_pick_conv_kernel`` 给出（与融合版共用
        ``_winograd_static``）。形状 / dtype / 连续性不符时回落 ``_op_conv2d``，
        报错时机与文案不变。

        权重驻留：这条展开只在"权重是 IR 常量"的分支里被采用（见
        ``_prepare_plan``），所以权重变换 ``U`` 首次执行算一次就随计划常驻，
        每轮只做输入变换 + GEMM + 输出变换。与融合版的 ``resident`` 同一语义。
        """
        parsed = self._winograd_static(node, ("winograd",))
        if parsed is None:
            return None
        dims, has_bias = parsed
        n, c, h, w, o = dims["n"], dims["c"], dims["h"], dims["w"], dims["o"]
        ho, wo, ph, pw = dims["ho"], dims["wo"], dims["ph"], dims["pw"]
        try:
            th, tw = cdiv(ho, 2), cdiv(wo, 2)
            nt = n * th * tw
            u_shape, v_shape, m_shape = (16, o, c), (16, c, nt), (16, o, nt)
            out_shape = (n, o, ho, wo)
            x_shape = (n, c, h, w)
            w_grid, w_block = self._grid("conv2d", o * c)
            i_grid, i_block = self._grid("conv2d", c * nt)
            o_grid, o_block = self._grid("conv2d", o * nt)
            w_static = (np.int32(o), np.int32(c), np.int64(o * c))
            i_static = (
                np.int32(n),
                np.int32(c),
                np.int32(h),
                np.int32(w),
                np.int32(th),
                np.int32(tw),
                np.int32(ph),
                np.int32(pw),
                np.int64(c * nt),
            )
            o_static = (
                np.int32(n),
                np.int32(o),
                np.int32(ho),
                np.int32(wo),
                np.int32(th),
                np.int32(tw),
                np.int32(nt),
                np.int32(1 if has_bias else 0),
                np.int64(o * nt),
            )
            cp = self.cp
            dtype = np.dtype(cp.float32)
            holder: List[Any] = [None, None]  # [内核三元组, 驻留的 U]
            blas = self._cublas()
            gemm = (16, o * c, c * nt, o * nt)

            def call(node, args, attrs):
                x = args[0]
                if x.shape != x_shape or x.dtype != cp.float32 or not x.flags.c_contiguous:
                    if epilogue is not None:
                        # 形状 / 连续性不符时无法复用这份展开。带 epilogue 的
                        # 情形不能回落到 ``_op_conv2d``（那会丢掉链），交回
                        # 逐节点执行才是正确的。
                        return None
                    return self._op_conv2d(node, args, attrs)
                kernels = holder[0]
                if kernels is None:
                    out_key = ("winograd_output", "f32")
                    if epi_key is not None:
                        out_key += ((epi_key,),)
                    kernels = holder[0] = (
                        self._kernel(
                            ("winograd_weight", "f32"),
                            lambda: self.codegen.render(
                                self.codegen.winograd_weight_source(), dtype
                            ),
                            "winograd_weight",
                        ),
                        self._kernel(
                            ("winograd_input", "f32"),
                            lambda: self.codegen.render(
                                self.codegen.winograd_input_source(), dtype
                            ),
                            "winograd_input",
                        ),
                        self._kernel(
                            out_key,
                            lambda: self.codegen.render(
                                self.codegen.winograd_output_source(epilogue=epilogue, extra=extra),
                                dtype,
                            ),
                            "winograd_output",
                        ),
                    )
                k_weight, k_input, k_output = kernels
                # ``U = G g G^T`` 只依赖权重，而这条展开只在权重是常量的分支里
                # 被采用（调用点即判据）：首次执行算一次、随计划驻留，之后每轮
                # 直接读。``v`` / ``m`` 每轮都被写满且是内核输出，不驻留——
                # 复用它们会让同一张图的并发执行互相覆盖。
                u = holder[1]
                if u is None:
                    u = holder[1] = cp.empty(u_shape, dtype=x.dtype)
                    k_weight((w_grid,), (w_block,), (args[1], u) + w_static)
                v = cp.empty(v_shape, dtype=x.dtype)
                m = cp.empty(m_shape, dtype=x.dtype)
                out = cp.empty(out_shape, dtype=x.dtype)
                k_input((i_grid,), (i_block,), (x, v) + i_static)
                blas.set_stream(self.current_stream_ptr())
                blas.sgemm_batched(
                    u.reshape(u_shape), v.reshape(v_shape), m.reshape(m_shape), *gemm
                )
                bp = x if not has_bias else self._contig(args[2])
                k_output(
                    (o_grid,), (o_block,), (m, bp, out) + o_static + tuple(args[len(node.inputs) :])
                )
                return out

            return call
        except Exception:  # noqa: BLE001 - 预解析失败只影响这条优化
            return None

    def _planned_kernel(self, node: Node):
        """按 IR 声明预判能否跳过 ``invoke`` 的校验；能就返回内核函数。

        与 ``invoke`` 的检查逐条对应：注册表里有这个算子；fp8 只出现在白名单
        算子上（``FP8_OPS``：cast 与两个 fp8 线性层；其它算子遇到 fp8 要留给
        ``invoke`` 报错）；整数下标的位置（``_INDEX_ARGS``）声明为 i32/i8；
        其余输入声明为 f32，或 f16 / bf16 且该算子在该支持面内。返回 ``None``
        表示"这条不能预判"，走原路径。

        fp8 的输入 / 输出都是 f32 载体，快路径末尾会按 ``out_dtype`` 调
        ``quantize`` 把数值落回格点（cast 与节点边界，见 5.325 / 5.327）。
        """
        name = node.op.name
        fn = self.kernels.get(name)
        if fn is None:
            return None
        if node.output.type.dtype in FP8_DTYPES and name not in FP8_OPS:
            return None
        if name in _LAYOUT_OPS and node.attrs.get("layout", "nchw") != "nchw":
            # 快路径是手写的 NCHW 拼接（5.334 的 NHWC 只接在 ``invoke`` 的
            # 算子实现里），所以这里对非 NCHW 直接弃权，让调用方走慢路径。
            return None
        index_args = _INDEX_ARGS.get(name, frozenset())
        for i, value in enumerate(node.inputs):
            dtype = value.type.dtype
            if i in index_args:
                if str(np.dtype(dtype.np_dtype)) not in _INDEX_DTYPES:
                    return None
                continue
            if dtype == DType.F32:
                continue
            if dtype in FP8_DTYPES and name in FP8_OPS:
                continue
            if dtype == DType.F16 and name in self._f16_ops:
                continue
            if dtype == DType.BF16 and name in self._bf16_ops:
                continue
            return None
        return fn

    # ------------------------------------------------------------------
    # 逐元素融合（语义级 L2）
    # ------------------------------------------------------------------

    def group_nodes(self, graph):
        """相邻的同形逐元素算子交给一个内核（计划见 ``_group_elementwise``）。"""
        groups = self._merge_conv_epilogue(graph, _group_elementwise(graph))
        groups = self._merge_transpose_matmul(graph, groups)
        groups = self._merge_pad_add(graph, groups)
        groups = self._merge_mul_reduce(graph, groups)
        return self._merge_reduce_scale(graph, groups)

    def _merge_pad_add(self, graph, groups):
        """把 ``pad`` 与紧随其后的同形 ``add`` 合成一组。

        ``pad`` 的零填充单独执行是"清零 + 分段拷贝"两次 launch，紧接着的
        ``add`` 又只为把补出来的零加回去。合并后由一个内核直接写
        ``y + pad(x)``（见 ``pad_add``），反向图里 ``_band`` 的切片 VJP
        全部命中这一形态。

        静态前提与 ``_merge_conv_epilogue`` 一致：pad 的输出只被这个 add
        使用、且不是图输出；链上每个节点仍是可融合的逐元素算子。真正能否
        融合由 ``_planned_pad_add`` 定型，失败只退回逐节点执行。
        """
        users: Dict[int, List[Node]] = {}
        for node in graph.nodes:
            for value in node.inputs:
                users.setdefault(value.id, []).append(node)
        out_ids = {value.id for value in graph.outputs}
        merged: List[tuple] = []
        i = 0
        while i < len(groups):
            group = groups[i]
            if i + 1 < len(groups) and len(group) == 1 and group[0].op.name == "pad":
                pad = group[0]
                nxt = groups[i + 1]
                if (
                    nxt
                    and nxt[0].op.name == "add"
                    and pad.output.id not in out_ids
                    and users.get(pad.output.id) == [nxt[0]]
                    and all(_chainable(node) for node in nxt)
                    and pad.output.type.is_static
                    and nxt[0].output.type.is_static
                    and nxt[0].output.type.shape == pad.output.type.shape
                ):
                    merged.append(group + nxt)
                    i += 2
                    continue
            merged.append(group)
            i += 1
        return merged

    def _planned_pad_add(self, group):
        """``pad`` + 同形 ``add``（及其后的逐元素链）合成一次内核。

        运行期只核对数组的形状、dtype 与连续性；任一不符返回 ``None``，
        调用方回落逐节点执行，因此静态期的乐观假设不会算错。
        """
        nodes = group.nodes
        pad = nodes[0]
        add = nodes[1]
        out_type = pad.output.type
        if not out_type.is_static or out_type.dtype not in (DType.F32, DType.F16):
            return None
        out_shape = tuple(int(v) for v in out_type.shape)
        if not out_shape:
            return None
        x_type = pad.inputs[0].type
        if not x_type.is_static:
            return None
        x_shape = tuple(int(v) for v in x_type.shape)
        dim = pad.attrs.get("dim")
        before = pad.attrs.get("before", 0)
        after = pad.attrs.get("after", 0)
        if not isinstance(dim, (int,)) or not isinstance(before, int) or not isinstance(after, int):
            return None
        if before < 0 or after < 0:
            return None
        dim %= len(out_shape)
        if (
            x_shape
            != out_shape[:dim] + (out_shape[dim] - before - after,) + out_shape[dim + 1 :]
        ):
            return None
        length = int(x_shape[dim])
        total = 1
        for d in out_shape:
            total *= d
        if length <= 0 or total <= 0:
            return None
        inner = int(np.prod(out_shape[dim + 1 :])) if dim + 1 < len(out_shape) else 1
        # add 的另一侧必须与 pad 输出同形：这正是 ``_band`` 反向的形状。
        others = [i for i, value in enumerate(add.inputs) if value.id != pad.output.id]
        if len(others) != 1:
            return None
        other = add.inputs[others[0]]
        if not other.type.is_static or tuple(int(v) for v in other.type.shape) != out_shape:
            return None
        ir_dtype = out_type.dtype
        cp_dtype = self.cp.float32 if ir_dtype is DType.F32 else self.cp.float16
        kind = "f32" if ir_dtype is DType.F32 else "f16"
        render_dtype = np.dtype(cp_dtype)
        block, grid = self._grid("concat", total)
        # add 之后的逐元素链原样复用 ``_planned_chain``：把 add 的输出槽
        # 换成这里的 ``base`` 即可，链本身不需要知道前面多了一段 pad。
        chain_nodes = tuple(nodes[2:])
        chain_call = None
        if chain_nodes:
            chain_call = self._planned_chain(_ChainView(chain_nodes))
            if chain_call is None:
                return None
        add_out_id = add.output.id
        holder: List[Any] = [None]

        def call(args):
            x = args[0][0] if args[0] else None
            y = args[1][others[0]] if len(args[1]) > others[0] else None
            if x is None or y is None:
                return None
            if x.dtype != cp_dtype or y.dtype != cp_dtype:
                return None
            if tuple(x.shape) != x_shape or tuple(y.shape) != out_shape:
                return None
            if not x.flags.c_contiguous or not y.flags.c_contiguous:
                return None
            kernel = holder[0]
            if kernel is None:
                kernel = holder[0] = self._kernel(
                    ("pad_add", kind),
                    lambda: self.codegen.render(
                        self.codegen.pad_add_source(), render_dtype
                    ),
                    "pad_add",
                )
            base = self.cp.empty(out_shape, dtype=cp_dtype)
            kernel(
                (grid,),
                (block,),
                (
                    x,
                    y,
                    base,
                    np.int64(length),
                    np.int64(inner),
                    np.int64(out_shape[dim]),
                    np.int64(before),
                    np.int64(total),
                ),
            )
            if chain_call is None:
                return base
            adjusted = [
                tuple(base if value.id == add_out_id else arr
                      for value, arr in zip(node.inputs, node_args))
                for node, node_args in zip(chain_nodes, args[2:])
            ]
            return chain_call(chain_nodes, adjusted)

        return call

    def _merge_mul_reduce(self, graph, groups):
        """把 ``mul`` 与紧随其后的 ``reduce_sum`` 合成一组。

        ``mul`` 的输出只为这个归约服务时，先物化整块乘积再读回来归约，等于
        把同一个张量搬运两遍。合并后归约内核在循环里直接读两路输入相乘
        （见 ``mul_reduce_sum_*``），中间张量不再落全局内存。``reduce_sum``
        的 VJP、注意力分数的 softmax 前一步、SSM 的 ``mul(cv) + reduce_sum``
        都是这一形态。

        静态前提与 ``_merge_pad_add`` 一致：``mul`` 的输出只被这个归约使用、
        不是图输出、且两者都静态。能否真正融合由 ``_planned_mul_reduce`` 定型，
        失败只退回逐节点执行。

        紧邻其前的 ``transpose`` 若只被这个 ``mul`` 使用，也一并并进组里：
        SSM 里 ``transpose(scan_out)`` 的唯一消费者就是这条归约，转置物化
        的那一整块 ``(B,T,D,N)`` 可以直接省掉（见 ``_planned_mul_reduce``
        的行映射）。是否真能吸收同样由计划期判定。
        """
        users: Dict[int, List[Node]] = {}
        for node in graph.nodes:
            for value in node.inputs:
                users.setdefault(value.id, []).append(node)
        out_ids = {value.id for value in graph.outputs}
        merged: List[tuple] = []
        i = 0
        while i < len(groups):
            group = groups[i]
            if i + 1 < len(groups) and len(group) == 1 and group[0].op.name == "mul":
                mul = group[0]
                nxt = groups[i + 1]
                if (
                    len(nxt) == 1
                    and nxt[0].op.name == "reduce_sum"
                    and mul.output.id not in out_ids
                    and users.get(mul.output.id) == [nxt[0]]
                    and mul.output.type.is_static
                    and nxt[0].output.type.is_static
                ):
                    head: tuple = ()
                    if (
                        merged
                        and len(merged[-1]) == 1
                        and merged[-1][0].op.name == "transpose"
                        and merged[-1][0].output.id not in out_ids
                        and users.get(merged[-1][0].output.id) == [mul]
                        and merged[-1][0].output.type.is_static
                    ):
                        head = merged.pop()
                    merged.append(head + group + nxt)
                    i += 2
                    continue
            merged.append(group)
            i += 1
        return merged

    def _merge_reduce_scale(self, graph, groups):
        """把 ``reduce_sum/mean`` 与紧随其后的标量 ``mul`` / ``div`` 合成一组。

        ``sum(x, -1) * s`` 先物化 ``(rows,)`` 的归约结果、再读回来乘一次；
        合并后归约内核在块归约完成之后直接乘 / 除 ``s``（见 ``reduce_scale_last``），
        中间结果不再落全局内存。归约 VJP、``mean * 常数`` 之类的形态都命中。

        静态前提与其它 ``_merge_*`` 一致：归约输出只被这个标量运算使用、不是
        图输出、且两者都静态。能否真正融合由 ``_planned_reduce_scale`` 定型，
        失败只退回逐节点执行。
        """
        users: Dict[int, List[Node]] = {}
        for node in graph.nodes:
            for value in node.inputs:
                users.setdefault(value.id, []).append(node)
        out_ids = {value.id for value in graph.outputs}
        merged: List[tuple] = []
        i = 0
        while i < len(groups):
            group = groups[i]
            if (
                i + 1 < len(groups)
                and len(group) == 1
                and group[0].op.name in ("reduce_sum", "reduce_mean")
            ):
                red = group[0]
                nxt = groups[i + 1]
                if (
                    len(nxt) == 1
                    and nxt[0].op.name in ("mul", "div")
                    and red.output.id not in out_ids
                    and users.get(red.output.id) == [nxt[0]]
                    and red.output.type.is_static
                    and nxt[0].output.type.is_static
                ):
                    merged.append(group + nxt)
                    i += 2
                    continue
            merged.append(group)
            i += 1
        return merged

    def _planned_mul_reduce(self, group):
        """``mul`` + ``reduce_sum`` 合成一次内核：``reduce_sum(x * y, axis)``。

        计划期把归约轴归一成单轴、选好归约路径（窄末维 / 末维 / 两维铺法 /
        一维铺法）与广播侧的地址映射；运行期只核对数组的形状、dtype 与连续
        性。任一不符返回 ``None``，调用方回落逐节点执行，静态期的乐观假设
        不会算错。

        目前只融合 f32：这是训练图的主体精度，f16 的逐位对拍还要另外确立
        容差口径，先不放进这条路径（不命中的图仍是原来的两段执行）。

        组里若带一个前置 ``transpose``（SSM 的 ``transpose(scan)`` 只为这条
        归约服务），则把转置折进行号映射、直接读转置前的布局：省掉
        ``(T,B,D,N) -> (B,T,D,N)`` 的整块拷贝。只认"交换前两维、保持末维
        归约"这一形态，其余仍让转置单独执行。
        """
        nodes = group.nodes
        if len(nodes) == 2:
            pre = None
            mul, red = nodes
        elif len(nodes) == 3:
            pre, mul, red = nodes
            if pre.op.name != "transpose":
                return None
        else:
            return None
        out_type = mul.output.type
        red_type = red.output.type
        if not out_type.is_static or not red_type.is_static:
            return None
        if out_type.dtype is not DType.F32 or len(mul.inputs) != 2:
            return None
        shape = tuple(int(dim) for dim in out_type.shape)
        rank = len(shape)
        if rank == 0 or any(dim <= 0 for dim in shape):
            return None
        axis = red.attrs.get("axis", -1)
        axes = tuple(axis) if isinstance(axis, (list, tuple)) else (axis,)
        if len(axes) != 1:
            return None
        axis = int(axes[0]) % rank
        sides = []
        for value in mul.inputs:
            t = value.type
            if not t.is_static or t.dtype is not DType.F32:
                return None
            sides.append(tuple(int(dim) for dim in t.shape))
        if sides[0] == shape:
            base_idx = 0
        elif sides[1] == shape:
            base_idx = 1
        else:
            return None
        y_idx = 1 - base_idx
        swap = False
        x_shape = shape
        x_s0 = x_s1 = x_s2 = 1
        if pre is not None:
            perm = tuple(int(p) for p in pre.attrs.get("perm", ()))
            # 只接受"交换前两维、其余顺序不变"：归约轴必须仍在末维，
            # 这样列内偏移与源布局一致，只有行号需要映射。
            if perm != (1, 0) + tuple(range(2, rank)):
                return None
            if mul.inputs[base_idx].id != pre.output.id:
                return None
            src = pre.inputs[0].type
            if not src.is_static or src.dtype is not DType.F32:
                return None
            x_shape = tuple(int(dim) for dim in src.shape)
            if len(x_shape) != rank or any(dim <= 0 for dim in x_shape):
                return None
            if (x_shape[1], x_shape[0]) + x_shape[2:] != shape:
                return None
            x_s0, x_s1 = x_shape[0], x_shape[1]
            x_s2 = _prod(x_shape[2:-1])
            swap = True
        trip = _mul_reduce_triplet(shape, sides[y_idx], axis)
        if trip is None:
            return None
        y_odiv, y_so, y_sr, y_si = trip
        keepdims = bool(red.attrs.get("keepdims", False))
        target = shape[:axis] + ((1,) if keepdims else ()) + shape[axis + 1 :]
        outer = _prod(shape[:axis])
        reduce_len = shape[axis]
        inner = _prod(shape[axis + 1 :])
        cp_dtype = self.cp.float32
        render_dtype = np.dtype(cp_dtype)
        spatial = axis != rank - 1
        if swap and spatial:
            # 吸收转置要求归约轴在末维（见上）；非末维不做。
            return None
        if not spatial:
            rows, cols = outer, reduce_len
            if rows <= 0 or cols <= 0:
                return None
            out_size = rows
            if cols <= 32:
                nx = self._reduce_block("reduce_sum", cols)
                ny = max(1, min(256 // max(nx, 1), 32))
                kernel_name = "mul_reduce_sum_rows"
                grid = ((rows + ny - 1) // ny,)
                block = (nx, ny)
            else:
                kernel_name = "mul_reduce_sum_last"
                grid = (rows,)
                block = (self._reduce_block("reduce_sum", cols),)
            if swap:
                kernel_name += "_swap"
            launch = (np.int64(rows), np.int64(cols))
        else:
            total = outer * inner
            if total <= 0:
                return None
            out_size = total
            if self._use_tiled_reduce(inner, total):
                tx, ty = plan_reduce_tiled(inner, reduce_len)
                kernel_name = "mul_reduce_sum_axis_tiled"
                grid = (outer, cdiv(inner, tx))
                block = (tx, ty)
                launch = (np.int64(reduce_len), np.int64(inner))
            else:
                kernel_name = "mul_reduce_sum_axis"
                block_size = self._reduce_block("reduce_sum", total)
                grid = (cdiv(total, block_size),)
                block = (block_size,)
                launch = (np.int64(total), np.int64(reduce_len), np.int64(inner))

        extra = (np.int64(y_odiv), np.int64(y_so), np.int64(y_sr))
        if spatial:
            extra += (np.int64(y_si),)
        if swap:
            extra += (np.int64(x_s0), np.int64(x_s1), np.int64(x_s2))
        holder: List[Any] = [None]
        mul_pos = 1 if pre is not None else 0

        def call(args):
            mul_args = args[mul_pos]
            if len(mul_args) < 2:
                return None
            x = mul_args[base_idx]
            y = mul_args[y_idx]
            if swap and x is None:
                # 转置被并进本组：它的输出没有物化，直接读转置前的数组。
                x = args[0][0]
            if x is None or y is None:
                return None
            if x.dtype != cp_dtype or y.dtype != cp_dtype:
                return None
            if tuple(x.shape) != x_shape or tuple(y.shape) != sides[y_idx]:
                return None
            if not x.flags.c_contiguous or not y.flags.c_contiguous:
                return None
            kernel = holder[0]
            if kernel is None:
                kernel = holder[0] = self._kernel(
                    (kernel_name, "f32"),
                    lambda: self.codegen.render(
                        getattr(self.codegen, f"{kernel_name}_source")(),
                        render_dtype,
                    ),
                    kernel_name,
                )
            out = self.cp.empty(out_size, dtype=cp_dtype)
            kernel(grid, block, (x, y, out, *launch, *extra))
            return out.reshape(target)

        return call

    def _planned_reduce_scale(self, group):
        """``reduce_*`` + 标量 ``mul`` / ``div`` 合成一次内核。

        只认末维归约（``axis`` 归一后等于最后一维）、``cols > 32``（窄末维走
        打包多行的 ``reduce_sum_rows``，那条路径没有缩放位）、f32。缩放侧必须
        是单元素静态张量，且 ``div`` 只接受"归约结果除以标量"——反过来
        ``s / reduce`` 的舍入顺序不同，不能改写。

        运行期只核对数组的形状、dtype 与连续性；任一不符返回 ``None``，调用方
        回落逐节点执行。
        """
        nodes = group.nodes
        if len(nodes) != 2:
            return None
        red, nxt = nodes
        if red.op.name not in ("reduce_sum", "reduce_mean"):
            return None
        if nxt.op.name not in ("mul", "div"):
            return None
        x_type = red.inputs[0].type
        red_type = red.output.type
        out_type = nxt.output.type
        if not (x_type.is_static and red_type.is_static and out_type.is_static):
            return None
        if x_type.dtype is not DType.F32 or out_type.dtype is not DType.F32:
            return None
        shape = tuple(int(d) for d in x_type.shape)
        rank = len(shape)
        if rank == 0 or any(d <= 0 for d in shape):
            return None
        axis = red.attrs.get("axis", -1)
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        if len(axes) != 1:
            return None
        axis = int(axes[0]) % rank
        if axis != rank - 1:
            return None
        keepdims = bool(red.attrs.get("keepdims", False))
        target = shape[:-1] + ((1,) if keepdims else ())
        if tuple(int(d) for d in red_type.shape) != target:
            return None
        if tuple(int(d) for d in out_type.shape) != target:
            return None
        # 缩放侧：恰好一个非归约结果的操作数，且必须是单元素静态 f32 张量。
        others = [(i, value) for i, value in enumerate(nxt.inputs)
                  if value.id != red.output.id]
        if len(others) != 1:
            return None
        if nxt.op.name == "div" and nxt.inputs[0].id != red.output.id:
            return None
        scale_idx, scale = others[0]
        s_type = scale.type
        if not s_type.is_static or s_type.dtype is not DType.F32:
            return None
        s_shape = tuple(int(d) for d in s_type.shape)
        if any(d != 1 for d in s_shape):
            return None
        rows = _prod(shape[:-1])
        cols = shape[-1]
        if rows <= 0 or cols <= 32:
            return None
        kind = "mean" if red.op.name == "reduce_mean" else "sum"
        op = "div" if nxt.op.name == "div" else "mul"
        kernel_name = f"reduce_{kind}_{op}_last"
        source_name = f"reduce_{kind}_{op}_source"
        cp_dtype = self.cp.float32
        render_dtype = np.dtype(cp_dtype)
        grid = (rows,)
        block = (self._reduce_block(red.op.name, cols),)
        holder: List[Any] = [None]

        def call(args):
            red_args = args[0]
            scale_args = args[1]
            if len(red_args) < 1 or len(scale_args) <= scale_idx:
                return None
            x = red_args[0]
            s = scale_args[scale_idx]
            if x is None or s is None:
                return None
            if x.dtype != cp_dtype or s.dtype != cp_dtype:
                return None
            if tuple(x.shape) != shape or tuple(s.shape) != s_shape:
                return None
            if not x.flags.c_contiguous or not s.flags.c_contiguous:
                return None
            kernel = holder[0]
            if kernel is None:
                kernel = holder[0] = self._kernel(
                    (kernel_name, "f32"),
                    lambda: self.codegen.render(
                        getattr(self.codegen, source_name)(),
                        render_dtype,
                    ),
                    kernel_name,
                )
            out = self.cp.empty(rows, dtype=cp_dtype)
            kernel(grid, block, (x, out, np.int64(rows), np.int64(cols), s))
            return out.reshape(target)

        return call

    def _merge_transpose_matmul(self, graph, groups):
        """把相邻、单消费者、只交换最后两维的转置折进 GEMM 的转置位。

        之前的实现只认前导维全为 1 的写法；训练图里的激活是 ``(B, seq, d)``，
        反向的 ``dW = Xᵀ @ dY`` 因此生成 ``perm=(0, 2, 1)`` 的三维转置，被
        完整漏掉。现在前导维只要能用"逐 batch 切片 / 整批复用"表达就折叠，
        101 个 transpose 的真拷贝只剩确实改变布局的那些。
        """
        if not getattr(self, "GEMM_TRANSPOSE", False):
            return groups
        users = {}
        for node in graph.nodes:
            for value in node.inputs:
                users.setdefault(value.id, []).append(node)
        outputs = {value.id for value in graph.outputs}
        merged = []
        for group in groups:
            if len(group) == 1 and group[0].op.name == "matmul":
                matmul = group[0]
                selected = []
                wanted = {value.id for value in matmul.inputs}
                while merged and len(selected) < 2:
                    prev = merged[-1]
                    node = prev[0]
                    if not (
                        len(prev) == 1 and node.op.name == "transpose"
                        and _transposes_last_two(node)
                        and node.output.id in wanted
                        and node.output.id not in outputs
                        and users.get(node.output.id) == [matmul]
                        and _batched_gemm_foldable(matmul)
                    ):
                        break
                    selected.insert(0, merged.pop()[0])
                if selected:
                    group = tuple(selected) + group
            merged.append(group)
        return merged

    @staticmethod
    def _batched_transposed_gemm(blas, a, b, out, trans_a, trans_b,
                                 batch, accumulate):
        """逐 batch 的二维转置 GEMM；批量维无法用切片表达时返回 False。

        ``out`` 带完整形状：batch > 1 时每个 batch 的结果写进各自的输出切片，
        不能压成一块二维缓冲——那会把后一个 batch 覆盖前一个。``accumulate``
        为真时输出必须是二维（批量维被求和），从第二次起用 ``beta=1`` 累加，
        把 ``Σ_b a_bᵀ b_b``（matmul 后沿批量维求和）写成一组 GEMM。
        """
        m, n = (int(d) for d in out.shape[-2:])
        a_rows, a_cols = (int(d) for d in a.shape[-2:])
        b_rows, b_cols = (int(d) for d in b.shape[-2:])
        a_batch = int(np.prod(a.shape[:-2])) if a.ndim > 2 else 1
        b_batch = int(np.prod(b.shape[:-2])) if b.ndim > 2 else 1
        if a_batch not in (1, batch) or b_batch not in (1, batch):
            return False
        if accumulate:
            if out.ndim != 2:
                return False
            of = None
        elif out.ndim == 2:
            if batch != 1:
                return False
            of = None
        else:
            of = out.reshape(batch, m, n)
        # 二维操作数（无批量维）本身就是可直接交给 GEMM 的视图，不要再
        # reshape：多一层包装对 HIP 容器没好处，也让调用方看到的数组变了对象。
        af = None if a.ndim == 2 else a.reshape(a_batch, a_rows, a_cols)
        bf = None if b.ndim == 2 else b.reshape(b_batch, b_rows, b_cols)
        for i in range(batch):
            # 整数索引在 HIP 容器上不成立；用单元素切片再 reshape 成二维，
            # 两条实现都是零拷贝视图。
            if af is None:
                ai = a
            elif a_batch == 1:
                ai = af[0:1].reshape(a_rows, a_cols)
            else:
                ai = af[i:i + 1].reshape(a_rows, a_cols)
            if bf is None:
                bi = b
            elif b_batch == 1:
                bi = bf[0:1].reshape(b_rows, b_cols)
            else:
                bi = bf[i:i + 1].reshape(b_rows, b_cols)
            oi = out if of is None else of[i:i + 1].reshape(m, n)
            beta = 1.0 if accumulate and i else 0.0
            blas.gemm_transposed(ai, bi, oi, trans_a, trans_b, beta)
        return True

    def _planned_transpose_matmul(self, group):
        """用源矩阵和 GEMM 转置位替代组内转置副本。"""
        nodes = group.nodes
        positions = {node.output.id: i for i, node in enumerate(nodes[:-1])}
        matmul = nodes[-1]
        sources = tuple(positions.get(value.id) for value in matmul.inputs)
        shape = tuple(int(d) for d in matmul.output.type.shape)
        batch = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
        if batch > _FUSED_GEMM_MAX_BATCH:
            return None

        def call(args):
            arrays = [args[-1][i] if pos is None else args[pos][0]
                      for i, pos in enumerate(sources)]
            if any(not a.flags.c_contiguous for a in arrays):
                return None
            a, b = arrays
            if a.dtype != b.dtype or a.dtype not in (
                self.cp.float32, self.cp.float16, self.cp.uint16
            ):
                return None
            blas = self._cublas()
            if not hasattr(blas, "gemm_transposed"):
                return None
            blas.set_stream(self.current_stream_ptr())
            out = self.cp.empty(shape, dtype=a.dtype)
            if not self._batched_transposed_gemm(
                blas, a, b, out, sources[0] is not None,
                sources[1] is not None, batch, accumulate=False,
            ):
                return None
            return out

        return call

    def _merge_conv_epilogue(self, graph: Graph, groups: List[tuple]) -> List[tuple]:
        """把单个 conv 节点与紧随其后的逐元素链并成一组。

        这是 epilogue 融合的**静态前提**，所有条件都必须在这里成立，因为
        "合并之后又融合不了"会让这条链退回逐节点执行（比不合并更慢）：

        - conv 的输出只被链首使用，且不是图输出（否则中间值必须可见）；
        - 链里每个节点都在逐元素表里、形状与 dtype 与 conv 输出一致；
        - 链的额外输入只能是标量（大小 1）或逐通道 ``(1,C,1,1)``：conv
          内核按输出通道 ``o`` 索引它们，同形的第二张大张量不存在（conv
          只产出一个输出），也无法在写回点内联。

        目前只对 f32 生效：f16 / bf16 的图里 conv 输出会先舍入到存储类型，
        融合后一路在 float 里算会改变数值。
        """
        if not groups:
            return groups
        users: Dict[int, List[Node]] = {}
        for node in graph.nodes:
            for a in node.inputs:
                users.setdefault(a.id, []).append(node)
        out_ids = {v.id for v in graph.outputs}

        merged: List[tuple] = []
        i = 0
        while i < len(groups):
            group = groups[i]
            if (
                i + 1 < len(groups)
                and len(group) == 1
                and group[0].op.name == "conv2d"
                and group[0].output.type.dtype is DType.F32
            ):
                conv = group[0]
                nxt = groups[i + 1]
                mid = conv.output
                if (
                    mid.id not in out_ids
                    and users.get(mid.id) == [nxt[0]]
                    and all(_chainable(n) for n in nxt)
                    and all(
                        n.output.type.dtype is DType.F32 and n.output.type.shape == mid.type.shape
                        for n in nxt
                    )
                    and self._epilogue_inputs_ok(conv, nxt)
                ):
                    merged.append(group + nxt)
                    i += 2
                    continue
            merged.append(group)
            i += 1
        return merged

    @staticmethod
    def _epilogue_inputs_ok(conv: Node, chain: tuple) -> bool:
        """链的额外输入只能是标量或逐通道广播（见 ``_merge_conv_epilogue``）。"""
        internal = {node.output.id for node in chain}
        internal.add(conv.output.id)
        out_shape = conv.output.type.shape
        for node in chain:
            for value in node.inputs:
                if value.id in internal:
                    continue
                t = value.type
                if not t.is_static:
                    return False
                size = 1
                for d in t.shape:
                    size *= int(d)
                if size == 1:
                    continue
                if channel_broadcast(t.shape, out_shape) is None:
                    return False
        return True

    def invoke_group(self, group, args, attrs, plan=None):
        """一组节点：能融合就一次内核算完，否则逐节点执行。

        运行期还要再查一次（形状是否真的相同、是否连续、指针是否 16 字节
        对齐、长度能否被 4 整除），因此静态计划即使乐观也不会算错——最多
        白算一次计划，然后走回退路径。

        融合失败后交给父类：``plan.kernels`` 有值时走批量派发快路径，
        否则仍是原来的逐节点 ``invoke``。
        """
        if len(group) > 1:
            if (
                len(group) == 2
                and group[0].op.name == "mul"
                and group[1].op.name == "reduce_sum"
            ):
                # mul + reduce_sum：计划期把乘法内联进归约内核。融合不成立
                # （形状 / 广播 / dtype 不符）时逐节点执行仍是正确回退。
                fused = plan.fused if plan is not None else None
                if fused is not None:
                    out = fused(args)
                    if out is not None:
                        return out
                return super().invoke_group(group, args, attrs, plan=plan)
            if group[0].op.name in ("reduce_sum", "reduce_mean"):
                # reduce_* + 标量 mul/div：缩并进归约内核的写回点。融合不成立
                # （非末维 / 窄末维 / dtype 不符）时逐节点执行仍是正确回退。
                fused = plan.fused if plan is not None else None
                if fused is not None:
                    out = fused(args)
                    if out is not None:
                        return out
                return super().invoke_group(group, args, attrs, plan=plan)
            if group[0].op.name in ("conv2d", "transpose", "pad"):
                # conv 后融合、转置矩阵乘与 pad+add 都不是逐元素链，不能交给
                # ``_try_chain``。``fused`` 为 ``None``（计划期判定不成立）或
                # 运行期前提不满足时，逐节点执行仍是正确的回退路径。
                fused = plan.fused if plan is not None else None
                if fused is not None:
                    out = fused(args)
                    if out is not None:
                        return out
                return super().invoke_group(group, args, attrs, plan=plan)
            chain = plan.chain if plan is not None else None
            if chain is not None:
                out = chain(group, args)
                if out is not None:
                    return out
            fused = self._try_chain(group, args)
            if fused is not None:
                return fused
        return super().invoke_group(group, args, attrs, plan=plan)

    def _try_chain(self, group, args):
        """尝试把一组逐元素节点编成一个内核；不满足运行期前提时返回 None。"""
        cp = self.cp
        internal = {node.output.id for node in group[:-1]}
        entries: List[tuple] = []  # [(value_id, array)]，按参数顺序
        param_of: Dict[int, str] = {}
        local_of: Dict[int, str] = {}
        steps: List[ElemStep] = []

        for idx, (node, node_args) in enumerate(zip(group, args)):
            arg_names = []
            for value, arr in zip(node.inputs, node_args):
                if value.id in internal:
                    arg_names.append(local_of[value.id])
                    continue
                name = param_of.get(value.id)
                if name is None:
                    name = f"p{len(param_of)}"
                    param_of[value.id] = name
                    entries.append((value.id, arr))
                arg_names.append(name)
            local = f"t{idx}"
            local_of[node.output.id] = local
            steps.append(
                ElemStep(
                    out=local,
                    op=node.op.name,
                    args=tuple(arg_names),
                    params=_step_params(node),
                )
            )

        arrays = [arr for _, arr in entries]
        if not arrays:
            return None
        dtype = arrays[0].dtype
        if dtype not in (cp.float32, cp.float16, cp.uint16):
            return None
        if dtype == cp.uint16 and (
            not self._bf16_ops or any(node.op.name not in self._bf16_ops for node in group)
        ):
            return None
        if any(a.dtype != dtype or not a.flags.c_contiguous for a in arrays):
            return None

        shapes = [tuple(a.shape) for a in arrays]
        try:
            out_shape = tuple(np.broadcast_shapes(*shapes))
        except ValueError:
            return None

        specs = []
        for vid, arr in entries:
            shape = tuple(arr.shape)
            if shape == out_shape:
                specs.append(ElemInput(param_of[vid], scalar=False))
            elif arr.size == 1:
                specs.append(ElemInput(param_of[vid], scalar=True))
            else:
                chan = channel_broadcast(shape, out_shape)
                if chan is None:
                    return None
                specs.append(ElemInput(param_of[vid], channel=chan))

        n = int(np.prod(out_shape))
        if n == 0:
            return None

        out = cp.empty(out_shape, dtype=dtype)
        if dtype == cp.float32:
            ir_dtype = DType.F32
        elif dtype == cp.float16:
            ir_dtype = DType.F16
        else:
            ir_dtype = DType.BF16
        aligned = int(out.data.ptr) % VEC4_ALIGN == 0 and all(
            int(a.data.ptr) % VEC4_ALIGN == 0 for a in arrays
        )
        launch = plan_elementwise(
            n,
            block=self.block,
            max_blocks=self.max_blocks,
            dtype=ir_dtype.value,
            aligned=aligned,
            target_blocks=self.sm_count,
        )
        vec = launch.vec

        # 缓存键必须覆盖**完整的数据流**：每步的算子和它的参数引用（``p0`` /
        # ``p1`` / ``t0`` 以及顺序）都决定生成的源码。只记 ``(op, 参数个数)``
        # 会让 ``t=x+y; out=t-z`` 与 ``t=x+y; out=z-t`` 撞同一个键——两者
        # 算子序列相同、参数个数相同，但相减方向相反。叶子是否为标量也必须
        # 跟着它在 specs 里的名字一起进键。
        key = (
            "chain",
            tuple((s.out, s.op, s.args, s.params) for s in steps),
            # channel 必须进键：同一个链形状在不同 H*W / C 下生成的索引
            # 表达式不同，只按名字与 scalar 复用会拿错内核。
            tuple((s.name, s.scalar, s.channel) for s in specs),
            vec,
            self._kind(arrays[0]),
        )
        kernel = self._kernel(
            key,
            lambda: self.codegen.render(
                build_chain(steps, specs, vec=vec, dtype=ir_dtype, kernel_name="ew_chain"),
                dtype,
            ),
            "ew_chain",
        )
        kernel((launch.grid,), (launch.block,), (*arrays, out, np.int64(n)))
        return out

    def _planned_conv_epilogue(self, group):
        """把 conv 后继的逐元素链内联进 conv 内核的写回点。

        条件由 ``_merge_conv_epilogue`` 在分组时保证；这里只负责把链翻译成
        表达式并绑定到 Winograd 的输出变换（四段版或融合版）。链的**组外**
        输入按形状分成两类：

        - 大小 1 的标量：``e0[0]``，四条通道共用；
        - ``(1,C,1,1)`` / ``(C,1,1)`` 的逐通道参数：``e0[oo]``，用 conv 内核
          里已有的输出通道变量索引，不需要再按展平下标反算通道。

        实现选择与 ``_op_conv2d`` 走同一份判据（``_winograd_static`` 里的
        ``_pick_conv_kernel``）：任何一条不满足就返回 ``None``，整组退回逐
        节点执行。回退是**正确性优先**的：conv 先落一次全局内存，链再读回来，
        与没有这个优化时逐位相同。
        """
        conv = group.nodes[0]
        internal = {node.output.id for node in group.nodes[:-1]}
        extra: List[Tuple[str, str]] = []
        slots: List[Tuple[int, int]] = []
        named: Dict[int, Tuple[str, str]] = {}
        # 只收**链**的组外输入：conv 自己的输入（x / w / bias）不是
        # epilogue 的操作数，收进来只会给内核多加几个用不到的指针。
        for j, node in enumerate(group.nodes[1:], start=1):
            for k, value in enumerate(node.inputs):
                if value.id in internal or value.id in named:
                    continue
                t = value.type
                size = 1
                for d in t.shape:
                    size *= int(d)
                kind = "scalar" if size == 1 else "channel"
                name = f"e{len(extra)}"
                extra.append((name, kind))
                slots.append((j, k))
                named[value.id] = (name, kind)

        conv_out = conv.output.id

        def build(base, channel):
            local = {conv_out: base}
            for node in group.nodes[1:]:
                args = []
                for value in node.inputs:
                    if value.id in local:
                        args.append(local[value.id])
                        continue
                    name, kind = named[value.id]
                    args.append(Index(name, Num("0")) if kind == "scalar" else Index(name, channel))
                local[node.output.id] = apply_op(node.op.name, args, _step_params(node))
            return local[group.nodes[-1].output.id]

        epi_key = (
            tuple((node.op.name, _step_params(node)) for node in group.nodes[1:]),
            tuple(extra),
        )
        prepared = self._planned_winograd(conv, build, tuple(extra), epi_key)
        if prepared is None:
            prepared = self._planned_winograd_fused(conv, build, tuple(extra), epi_key)
        if prepared is None:
            return None

        def fused(group_args):
            extras = [group_args[j][k] for j, k in slots]
            return prepared(conv, tuple(group_args[0]) + tuple(extras), None)

        return fused

    def _planned_chain(self, group):
        """静态逐元素组在计划期展开，运行期只剩分配与一次内核调用。

        ``_try_chain`` 每次执行都要重新推导参数顺序、广播形状、线程铺法，
        再组装源码键——8 层 conv-bn-relu 上实测约 60 µs/层，比它自己的内核
        长一个数量级（DESIGN 5.261）。这些量与绑定值无关，可以一次算好。

        运行期只核对每个外部数组的形状、dtype、连续性与 16 字节对齐；任一
        不符就返回 ``None``，调用方回落 ``_try_chain``（它会按实际情况重选
        vec）。因此这里的乐观假设不会算错，最多白算一次。

        内核本身仍是惰性获取：计划期只构造键与源码生成器，第一次真正执行
        时才编译，之后把句柄留在闭包里，不再查表。
        """
        nodes = group.nodes
        out_type = nodes[-1].output.type
        if not out_type.is_static:
            return None
        out_shape = tuple(int(v) for v in out_type.shape)
        if not out_shape:
            return None
        ir_dtype = out_type.dtype
        if ir_dtype not in (DType.F32, DType.F16, DType.BF16):
            return None
        if ir_dtype is DType.BF16 and (
            not self._bf16_ops or any(node.op.name not in self._bf16_ops for node in nodes)
        ):
            return None
        internal = {node.output.id for node in nodes[:-1]}
        order: List[int] = []
        param_of: Dict[int, str] = {}
        local_of: Dict[int, str] = {}
        steps: List[ElemStep] = []
        specs: List[ElemInput] = []
        want: List[Tuple[int, ...]] = []
        for idx, node in enumerate(nodes):
            names = []
            for value in node.inputs:
                if value.id in internal:
                    names.append(local_of[value.id])
                    continue
                name = param_of.get(value.id)
                if name is None:
                    name = f"p{len(param_of)}"
                    param_of[value.id] = name
                    value_type = value.type
                    if not value_type.is_static:
                        return None
                    shape = tuple(int(v) for v in value_type.shape)
                    if shape == out_shape:
                        specs.append(ElemInput(name, scalar=False))
                    elif int(np.prod(shape)) == 1:
                        specs.append(ElemInput(name, scalar=True))
                    else:
                        chan = channel_broadcast(shape, out_shape)
                        if chan is None:
                            return None
                        specs.append(ElemInput(name, channel=chan))
                    order.append(value.id)
                    want.append(shape)
                names.append(name)
            local = f"t{idx}"
            local_of[node.output.id] = local
            steps.append(
                ElemStep(
                    out=local,
                    op=node.op.name,
                    args=tuple(names),
                    params=_step_params(node),
                )
            )
        if not order:
            return None
        n = 1
        for d in out_shape:
            n *= d
        if n == 0:
            return None

        cp = self.cp
        if ir_dtype is DType.F32:
            cp_dtype = cp.float32
        elif ir_dtype is DType.F16:
            cp_dtype = cp.float16
        else:
            cp_dtype = cp.uint16
        # ``codegen.render`` 要的是 ``numpy.dtype`` 实例；``cp.float32`` 是类型
        # 对象，直接传进去会被当成"未知 dtype"拒绝。
        render_dtype = np.dtype(cp_dtype)
        kind = {DType.F32: "f32", DType.F16: "f16", DType.BF16: "bf16"}[ir_dtype]
        # 对齐只有运行期才知道：先按对齐选铺法，闭包入口再核对指针。
        launch = plan_elementwise(
            n,
            block=self.block,
            max_blocks=self.max_blocks,
            dtype=ir_dtype.value,
            aligned=True,
            target_blocks=self.sm_count,
        )
        key = (
            "chain",
            tuple((s.out, s.op, s.args, s.params) for s in steps),
            # channel 必须进键：同一个链形状在不同 H*W / C 下生成的索引
            # 表达式不同，只按名字与 scalar 复用会拿错内核。
            tuple((s.name, s.scalar, s.channel) for s in specs),
            launch.vec,
            kind,
        )
        grid = (launch.grid,)
        block = (launch.block,)
        n_arg = np.int64(n)
        holder: List[Any] = [None]

        def call(group, args):
            arrays = []
            seen = set()
            for node, node_args in zip(group, args):
                for value, arr in zip(node.inputs, node_args):
                    if value.id in internal or value.id in seen:
                        continue
                    seen.add(value.id)
                    arrays.append(arr)
            if len(arrays) != len(want):
                return None
            for arr, shape in zip(arrays, want):
                if tuple(arr.shape) != shape or arr.dtype != cp_dtype:
                    return None
                if not arr.flags.c_contiguous or int(arr.data.ptr) % VEC4_ALIGN:
                    return None
            kernel = holder[0]
            if kernel is None:
                kernel = holder[0] = self._kernel(
                    key,
                    lambda: self.codegen.render(
                        build_chain(
                            steps,
                            specs,
                            vec=launch.vec,
                            dtype=ir_dtype,
                            kernel_name="ew_chain",
                        ),
                        render_dtype,
                    ),
                    "ew_chain",
                )
            out = cp.empty(out_shape, dtype=cp_dtype)
            kernel(grid, block, (*arrays, out, n_arg))
            return out

        return call
