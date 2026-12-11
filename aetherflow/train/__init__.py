"""训练闭环：参数容器 + 优化器 + 图内损失 + 训练循环。

这一层回答的是"这套语义 IR 能不能真的训一个模型"，而不是"再加一个框架"：

    trainer = Trainer(g, store, opt)       # 反向图只建一次
    losses  = trainer.run(loader, epochs=10)

``Trainer`` 内部就是下面四步，没有新的执行机制：

    feed  = store.feed({"x": batch})       # 参数 + 数据一起喂
    loss  = forward_loss(g, ...)           # 图内的标量
    bwd   = backward(g, wrt=params)        # 反向图也是普通 IR
    grads = ReferenceBackend().execute(bwd, {**feed, "d_loss": 1.0})
    opt.step(grads)                        # 原地更新同一批数组

训练图必须是静态形状：反向图的归约 vjp 需要把梯度广播回输入形状，符号维
下拿不到（``ir/grad_rules.py`` 明确拒绝）。
"""

from .amp import GradScaler
from .checkpoint import TrainingSnapshot, load_checkpoint, save_checkpoint
from .data import DataLoader
from .dataset import (
    PackedTokenDataset,
    WorkerShard,
    iter_packed_blocks,
    open_token_stream,
    write_packed_stream,
)
from .distributed import (
    UniqueIdServer,
    env_local_rank,
    env_rank,
    env_world_size,
    fetch_unique_id,
    spawn,
)
from .ema import EMA
from .expert_migrate import migrate_experts, migrate_replicated
from .expert_parallel import (
    DispatchStats,
    ExpertParallelSpec,
    ExpertWeights,
    dense_moe,
    dispatch_combine,
    expert_capacity,
    gather_expert_counts,
    load_balance_aux,
    route,
)
from .grads import GradientAccumulator, clip_global_norm, global_norm
from .group_collective import GroupCollective
from .host_collective import HostCollective, HostRelay, launch
from .hybrid_shard import HybridShardRank
from .loss import l2_penalty, mean, mse, softmax_cross_entropy
from .lm import lm_batch
from .loop import Trainer, TrainingState
from .moe_parallel import ParallelMoE
from .moe_trainer import MoEHostModule, MoEParallelTrainer, mse_loss_and_grad

from .monitor import TrainingMonitor
from .optim import Adagrad, Adam, AdamW, Optimizer, RMSprop, SGD
from .parallel import (
    CollectiveSupport,
    DataParallelTrainer,
    DeviceAllReduce,
    DeviceCollectiveUnavailable,
    DistributedDataParallel,
    NcclDeviceAllReduce,
    allreduce,
    allreduce_grads,
    collective_support,
    copy_across_devices,
    nccl_device_collective,
)
from .parallel_plan import ParallelGroup, ParallelPlan
from .params import ParameterStore, default_init, init_array
from .pipeline import PipelineStage, PipelineTrainer
from .sharded import ShardedOptimizer, reduce_scatter_grads, shard_params
from .shard_io import ShardedCheckpoint, merge_shards, resume_shard, split_checkpoint
from .tensor_parallel import (
    TensorParallelBlock,
    build_tensor_parallel_attention,
    column_parallel_linear,
    merge_axis,
    row_parallel_linear,
    shard_size,
    split_axis,
)
from .schedule import (
    CosineDecay,
    ExponentialDecay,
    OneCycle,
    Plateau,
    StepDecay,
    Warmup,
    apply_lr,
)
from .zero import LoopbackWorld, NcclDeviceCollective, NcclHostCollective, ZeroRank
from .zero2 import Zero2Rank
from .zero3 import Zero3Rank

__all__ = [
    "ParameterStore",
    "default_init",
    "init_array",
    "Optimizer",
    "SGD",
    "Adam",
    "AdamW",
    "Adagrad",
    "RMSprop",
    "ShardedOptimizer",
    "ShardedCheckpoint",
    "GroupCollective",
    "HybridShardRank",
    "merge_shards",
    "resume_shard",
    "split_checkpoint",
    "shard_params",
    "reduce_scatter_grads",
    "TensorParallelBlock",
    "build_tensor_parallel_attention",
    "column_parallel_linear",
    "row_parallel_linear",
    "shard_size",
    "split_axis",
    "merge_axis",
    "ExpertParallelSpec",
    "ExpertWeights",
    "DispatchStats",
    "dense_moe",
    "dispatch_combine",
    "expert_capacity",
    "gather_expert_counts",
    "load_balance_aux",
    "route",
    "migrate_experts",
    "migrate_replicated",
    "ParallelMoE",
    "MoEParallelTrainer",
    "MoEHostModule",
    "mse_loss_and_grad",
    "ZeroRank",
    "Zero2Rank",
    "Zero3Rank",
    "LoopbackWorld",
    "NcclHostCollective",
    "NcclDeviceCollective",
    "Trainer",
    "TrainingState",
    "DataParallelTrainer",
    "DistributedDataParallel",
    "PipelineStage",
    "PipelineTrainer",
    "ParallelGroup",
    "ParallelPlan",
    "allreduce",
    "allreduce_grads",
    "copy_across_devices",
    "collective_support",
    "nccl_device_collective",
    "NcclDeviceAllReduce",
    "CollectiveSupport",
    "DeviceAllReduce",
    "DeviceCollectiveUnavailable",
    "TrainingSnapshot",
    "mean",
    "mse",
    "softmax_cross_entropy",
    "l2_penalty",
    "save_checkpoint",
    "load_checkpoint",
    "DataLoader",
    "open_token_stream",
    "iter_packed_blocks",
    "write_packed_stream",
    "PackedTokenDataset",
    "WorkerShard",
    "TrainingMonitor",
    "GradScaler",
    "UniqueIdServer",
    "fetch_unique_id",
    "spawn",
    "HostRelay",
    "HostCollective",
    "launch",
    "env_rank",
    "env_world_size",
    "env_local_rank",
    "CosineDecay",
    "StepDecay",
    "ExponentialDecay",
    "OneCycle",
    "Plateau",
    "Warmup",
    "apply_lr",
    "global_norm",
    "clip_global_norm",
    "GradientAccumulator",
    "EMA",
    "lm_batch",
]
