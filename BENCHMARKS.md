# 基准数字与测量口径

这里的每个数字都能在本仓库里找到出处与复现命令。读之前请先看第一节：
**混口径比较会把 PCIe 带宽当成算力**，这是本项目最在意的一类错误。

## 1. 口径

性能有三种，混用没有意义（DESIGN 5.251）：

| 口径 | 入口 | 包含什么 | 不包含 |
|---|---|---|---|
| 端到端 | `execute()` | 输入 H2D、内核、输出 D2H | 权重加载 |
| 设备侧 | `execute_device()` / `--device-outputs` | 输入 H2D（常驻后可免）、内核 | 输出回传 |
| 纯算 / 稳态 | 基准脚本的 kernel 列 | 只计内核 | 一次调用的固定成本 |

另外两条约定：

- **同机口径，不跨机外推。** 每个数字都绑定一张具体的卡、一版驱动、一个日期。
  换机器后先重测，再比较。
- **共享卡上的数字只能当上界。** 设备态解码吃 SM 时钟，同卡有别的进程时
  A800 会从 8.2 ms/token 掉到 22.8～25.7 ms/token（宿主侧只差 6%）。所有
  设备态数字都在空闲卡上取。

## 2. 硬件与软件

| 代号 | 硬件 | 软件 |
|---|---|---|
| V100 | Tesla V100-SXM2-32GB（sm_70） | CUDA 12.x / cupy 14.2.0 |
| A800 | A800-SXM4-40GB | CUDA 12.9 / cupy 14.2 |
| RX 7650 | Radeon RX 7650 GRE（gfx1100） | ROCm 7.2 / WSL |
| CPU | 开发机（Windows / Linux） | Python 3.14 + numpy，无 GPU |

## 3. 训练

### 3.1 Qwen2.5-0.5B 结构的一步（V100）

口径：Qwen2.5-0.5B 结构、630.2M 参数、seq 128 / batch 1、f32，
一步 = 前向 + 交叉熵 + 反向 + Adam。设备驻留调用，计时含 Python 派发与同步。

**2026-11-29（当前代码；Tesla V100-SXM2-32GB、驱动 550.127.05、torch 2.13.0+cu126）**

| 实现 | ms/步 | step/s | tok/s | 备注 |
|---|---|---|---|---|
| AetherFlow | 116.7 | 8.57 | 1097 | 图模式自动，5 轮样本 116.5～116.7 |
| torch eager | 151.4 | 6.61 | 846 | 同一份权重，5 轮样本 148.5～154.1 |

正确性同轮核对：损失 `11.941039` 两侧相对差 0，抽检参数最大绝对差 ≤ 1.7e-9。

**结论：AetherFlow 快 1.30×。** 但这个反超**不是**"手写内核比 cuBLAS 快"：
GEMM 部分两边跑的是同一份 cuBLAS 的同一批内核，剩下的差异来自 torch eager
的逐算子 Python 派发（AetherFlow 的图重放把它压掉了）。

一步 116.6 ms 的内核构成（nsys，4 步合计；插桩本身约 +6.6 ms/步）：

| 类别 | ms/步 | 占比 |
|---|---|---|
| GEMM（`volta_sgemm*`） | 53.9 | 46% |
| 逐元素 / 归约 / 搬运 | 27.9 | 24% |
| Adam（`adam_update`） | 18.4 | 16% |
| attention + softmax | 9.1 | 8% |
| 框架侧（主机） | ~7.0 | 6% |

其中纯搬运 4.3 ms / 1181 次内核，逐项来源与「为什么停在这里」见 DESIGN 5.375。
Adam 的 18.4 ms 已到带宽墙（每元素 28 B × 630M ≈ 17.6 GB）。

**分段复核（2026-11-29，不靠 nsys）**。用 `grad_hook` 在反向结束处打点、
5 次取中位：整步 116.4 ms = 前向 + 反向 97.2 ms + 参数更新 19.3 ms。
Adam 纯内核 18.4 ms/步、**291 次/步（每个参数一次）**，读写约 12.6 GB
（f32 参数 + 梯度 + 一阶 / 二阶槽位，共 28 B/元素 × 630M 的两读两写折算），
折算 822 GB/s，约为 V100 峰值 900 GB/s 的 91%——**已经没有优化空间**。
早前"Adam 55.3 ms、占 54%"的说法是错的：那份统计按 `attention_fwd` 次数
把 6 步切成了 2 步（CUDA Graph replay 的内核只在首次执行被记录），
3 倍放大后的结果，见 DESIGN 5.376。

**逐元素融合的空间**。静态图分组统计：每步逐元素内核 1849 个
（前向 170、反向 1679）。把链式融合的广播规则从"仅 4 维 NCHW"放宽到
"`i % M` 与 `i / W` 两种后缀 / 末维广播"后只降到 1662 个（少 187 个，约 10%）：
多数节点是被 reduce / matmul 隔断的孤立单点（前向 61、反向 709）。
按 1849 → 约 900 个的乐观估计，节省也就 **1 ms 量级**，低于测量噪声的一半。

**f16 混合精度（同机、同形状）**。`--dtype f16` 打开 `Autocast` +
`master_weights` + `GradScaler`，两侧的损失仍在 f32 算：

| 实现 | f32 | f16 | 差 |
|---|---|---|---|
| AetherFlow | 116.4（97.2 + 19.3） | 165.8（114.3 + 51.5） | +49.4 ms |
| torch eager（autocast） | 146.7 | 162.2 | +15.5 ms |

两侧都更慢，损失相对差 3.2e-07（f16 口径本来只比损失）。原因不在框架：
seq 128 / batch 1 的 GEMM 只有 `128×896 × 896×896` 这个量级，**填不满 V100
的 tensor core**（f16 的峰值算力翻倍，但这里卡在 M 维只有 128），而
`master_weights` 每步多出 f32 ↔ f16 的 cast 与 `GradScaler` 的一次 unscale
遍历——更新段从 19.3 涨到 51.5 ms 即由此而来。V100 是 Volta，**也没有 TF32**。
结论：**这个形状下 f16 不是提速手段**，`--dtype f16` 只作为可复现入口保留；
大 batch / 长 seq 下需要重新测，不要外推。

**2026-11-28（旧实例，修复前的库选择）**

| 实现 | ms/步 | step/s | tok/s | 相对 torch |
|---|---|---|---|---|
| AetherFlow | 226.4 | 4.42 | 565 | 0.57× |
| torch eager | 128.8 | 7.76 | 994 | 1.00× |

同一台旧实例上 AetherFlow 慢 1.76×。根因不在内核与图调度，而在**进程加载了
哪一份 `libcublas`**：系统 CUDA 12.4 把 f32 GEMM 分派到通用的
`magma_sgemmEx`（V100 8.8 TFLOPS），pip 的 `nvidia-cublas-cu12` 12.6 走
`volta_sgemm` 专用内核（12.4 TFLOPS）。torch 因 wheel 的 RPATH 先加载了后者，
只用 cupy 的进程拿到系统那份。修复记录见 DESIGN 5.374。

两台实例的 torch 数字也不同（128.8 对 151.4）：**能对比的只有同一台机器上的
两行**，不要拿 226.4 与 116.7 直接算倍数。

参数口径是**本仓库 preset 的 f32 计数（15.2 万词表、630.2M）**，与官方
Qwen2.5-0.5B 权重文件的 494M 不是同一个数，别拿两者对账。

复现：

```bash
python -m benchmarks.lm_train_compare --preset qwen2.5-0.5b \
    --seq 128 --batch 1 --device cuda
```

### 3.2 两层 MLP 的训练对照（A800，2026-11-21）

口径：设备驻留、标准反向优化管线（自动图模式），计时前核对完整损失、
全部参数梯度与一步更新。

| 实现 | ms/步 |
|---|---|
| AetherFlow（优化图，普通路径） | 1.073～1.098 |
| AetherFlow（`--graph-mode auto`） | 0.509～0.536 |
| torch eager | 0.583～0.597 |

复现（`--raw-backward` 保留原始图作消融；`--compile` 在训练路径上不提供）：

```bash
python -m benchmarks.framework_compare --device cuda --training --graph-mode auto
```

### 3.3 端到端训练（小语料，验收式数字）

不是吞吐基准，而是"这步训练确实学到了东西"的证据，示例用退出码判定：

| 场景 | 结果 | 出处 |
|---|---|---|
| tiny 字节级从零预训练，200 步 | loss 5.43 → 2.86（CPU 约 9 s） | `examples/llm/pretrain.py` |
| Qwen2.5-0.5B 结构从零，60 步（V100） | loss 11.84 → 7.98，约 0.20 s/步 | DESIGN 5.359 |
| 全参 SFT，20 步（V100） | 回答段 3.60 → 0.40 | DESIGN 5.360 |
| LoRA rank8 / q,v，20 步（V100） | 回答段 3.47 → 1.03，291 个基座参数逐位不变 | DESIGN 5.361 |

## 4. 推理

### 4.1 设备态解码（A800，24 层 Mamba，`d_model=1024`、`vocab=32000`）

| 模式 | ms/token | 加速 |
|---|---|---|
| 宿主态（每步状态往返） | 81.2 | 1.00× |
| 设备态（`device_state=True`） | 8.2 | 9.89× |

RX 7650 GRE 上 8 / 12 / 24 层分别为 7.25× / 7.18× / 7.88×，逐 token 输出一致。
省下的是状态往返；采样、停止判定与 `ids` 写回仍在主机，所以这不是"设备端全流程"。

### 4.2 连续批处理（A800，32-token prompt、每条 32 token、每步状态 3.56～28.50 MiB）

| capacity | 宿主 ms/步 | 设备态 ms/步 | 宿主 tok/s | 设备态 tok/s | 加速 |
|---|---|---|---|---|---|
| 1 | 77.3 | 5.5 | 12.5 | 114.3 | 9.2× |
| 2 | 95.7 | 8.2 | 20.2 | 169.0 | 8.4× |
| 4 | 102.0 | 9.5 | 38.0 | 300.3 | 7.9× |
| 8 | 117.3 | 12.1 | 66.1 | 491.6 | 7.4× |

宿主每步成本几乎与行数无关（被整块状态往返拖住），设备态边际行成本 0.93 ms，
所以加速比随容量收窄、吞吐加速比稳定。

### 4.3 束搜索（A800，同机同口径，5.282 / 5.283 状态重排并进 decode 图）

| num_beams | 宿主 ms/步 | 设备态 ms/步 | 变化 |
|---|---|---|---|
| 1 | 14.818 | 14.010 | −5.5% |
| 2 | 21.947 | 21.032 | −4.2% |
| 4 | 33.164 | 31.662 | −4.5% |

同机宿主为 92.9 / 117.4 / 128.6 ms/步。收益小于预期，因为成本主体是每次
replay 后的越界守卫，不是 replay 边界。

## 5. 单算子（A800，CUDA 12.9 / cupy 14.2 / `graph_mode="off"`，单位 ms）

| 用例 | 端到端 | 设备侧 | 裸 cupy 常驻 |
|---|---|---|---|
| matmul_1024 | 2.13 | 1.16 | 0.19 |
| maxpool2x2 | 3.50 | 2.49 | — |
| transformer_block | 1.76 | 1.66 | — |
| cnn_lenet | 0.85 | 0.80 | — |
| relu（4M 元素） | 1.98 | — | 0.05 |

单次 `execute` 有约 0.1～1 ms 固定成本，最大一项是 4 MB 输入的 H2D（实测
8 MB / 0.9 ms ≈ 9 GB/s PCIe）。`matmul_1024` 设备侧 1.16 ms 里 0.19 ms 是
cuBLAS，其余是输入上传。复现：

```bash
python -m benchmarks.run --backend cuda            # 加 --device-outputs 看设备侧
python -m benchmarks.run --backend cuda --save my.json
python -m benchmarks.run --backend cuda --check benchmarks/baseline_cuda.json --max-slowdown 0.25
```

## 6. 卷积（A800，稳态 + 驻留输入）

按"稳态 + 驻留输入"口径读（DESIGN 5.253）：每轮 H2D 与 0.08 ms 单次延迟不算进去，
否则会把 3～15× 的假差距算到内核头上。

| 形状 | AetherFlow（auto） | cuDNN 9 | 比值 |
|---|---|---|---|
| 3x3_c8 | 0.029 ms | 0.064 ms | 0.45×（更快） |
| 3x3_c16 | 0.029～0.048 ms | 0.064 ms | 0.45～0.75× |
| 3x3_c24 | 0.048 ms | 0.064 ms | 0.75× |
| 3x3_c32 | 0.0655 ms | 0.0639 ms | 1.02× |
| 3x3_c64 | 0.0887 ms | 0.0654 ms | 1.36× |

- 低 GFLOP 形状（3x3_c3、1x1_c32、1x1_c256）与 cuDNN 同量级甚至更快
  （1x1_c32 是 0.72×）；真实差距只在宽通道 3x3 / 5x5：im2col 稳态为 cuDNN 的
  1.4～3.7×，属于内核结构差距而非调度开销。
- c8 / c16 的 0.029 ms 是 5.260 把静态 conv 的解析与线程铺法挪到计划期之后；
  常量权重的权重变换预热后 0 次（`DeviceBackend.conv_weight_transforms`）。
- c64 剩下的 1.36× 在 GEMM 本身（减少乘法量或 TF32 才能再压），主机成本已不再
  与内核同量级（`benchmarks/overhead_compare.py`：`host` / `gpu` / `kernel`
  0.062 / 0.088 / 0.042 ms）。

```bash
python -m benchmarks.conv_compare --rounds 3        # auto 的实际比值
python -m benchmarks.winograd_compare --rounds 3    # 显式 Winograd 对照列
python -m benchmarks.conv_graph_compare --blocks 8 --rounds 3   # 8 层融合链
```

## 7. 图重放与层融合

| 场景 | 关闭重放 | 开启重放 |
|---|---|---|
| `transformer_block`（HIP） | 5.90 ms | 0.83 ms |
| `transformer_block`（A800 设备侧） | 1.66 ms | 0.40 ms |
| LeNet 常驻（A800） | 0.59 ms | 0.14 ms |

单节点图无收益；默认 `graph_mode="off"`，语义差异需使用者知情。

8 层 `conv → mul → add → relu`（5.259～5.270）：`scalar` 0.919 → 0.298 ms，
再 + 捕获 0.201 ms；`channel4d` 0.905 → 0.303 ms；整条链内联进 conv 写回点后
c16 0.306 → 0.185 ms、c32 0.607 → 0.473 ms。融合路径与"关掉合并"逐位一致。

## 8. 首次启动（内核缓存，V100）

| 进程 | 耗时 | 说明 |
|---|---|---|
| 第一次（缓存空） | 0.472 s | 现场 NVRTC 编译 3 个内核 |
| 第二次（缓存命中） | 0.213 s | 编译不再发生 |

第二次启动前把 `cp.cuda.compiler.compile_using_nvrtc` 换成直接抛
`AssertionError` 的替身，仍然跑通；两次输出逐位相同（`max abs = 0`）。
缓存在 `~/.cache/aetherflow/kernels`（Windows 在 `%LOCALAPPDATA%`），
`AETHERFLOW_KERNEL_CACHE=0` 关闭。

## 9. 正确性（跨后端一致性）

`run_conformance`：193 个用例 / 125 个算子。

| 后端 | 真机 | 结果 | 覆盖算子 |
|---|---|---|---|
| 参考 | CPU（numpy） | 193 executed / 0 refused / 0 failed | 125 |
| CUDA | V100（sm_70） | 190 / 3 / 0 | 124（FFT 走 cuFFT） |
| HIP | RX 7650（gfx1100） | 182 / 10 / 0 | 121（上一轮数字，新增 RoPE 用例后应为 183 / 0 / 122） |

`refused` 是能力声明里**没有**的形态，按契约拒绝而不是静默降级：CUDA 的 3 条是
`sort` 两个方向与 f64 的 `relu`；HIP 的 10 条再加 FFT 的 7 条（没有 rocFFT 绑定）。

本地测试基线：**3771 个用例 / 464 跳过 / OK**（Python 3.14 + torch 2.13），
ruff 的 E9 + F 门槛规则通过。V100 与 HIP 的数字是上一轮的，新增用例未在真机上复跑。

## 10. 怎么贡献一个新数字

1. 在**固定机器、空闲卡**上跑，记录硬件、驱动、cupy / ROCm 版本与日期。
2. 交替 A/B（同一进程里轮流跑两边），不要"先跑完 A 再跑完 B"——共享机的
   负载漂移比 10% 的差异还大。
3. 训练对照前核对损失、梯度与一步更新，不只比时间。
4. 设备态数字必须注明"空闲卡"；共享卡上只写上界。
5. 数字进 [DESIGN.md](DESIGN.md) 的对应小节，同时更新本表；结论与"为什么"
   写在 DESIGN，本表只放可复现的测量值。

## 11. 集合通信（NCCL，双 A800-SXM4-40GB）

两进程各占一卡，`benchmarks/nccl_bench.py`，cupy 14.2 + NCCL 2.32.7。拓扑：
`nvidia-smi topo -m` 为 `PHB`（PCIe host bridge，Gen4 x16），NVLink 全部
inActive——所以这些是 **PCIe** 数字，不是 NVLink。

| 操作 | 4 MB/rank | 16 MB/rank | 64 MB/rank |
|---|---|---|---|
| all_reduce | 18.1 GB/s | 20.8 GB/s | 21.4 GB/s |
| all_gather | 18.8 GB/s | 20.1 GB/s | 21.8 GB/s |
| reduce_scatter | 15.3 GB/s | 18.3 GB/s | 20.2 GB/s |
| P2P send+recv | 5.5 GB/s | 9.7 GB/s | 10.8 GB/s |

口径：all_reduce 计 2 倍字节（发送 + 广播），all_gather / reduce_scatter 计
总搬运字节，P2P 计发送字节；每项 3 次预热 + 20 次平均。P2P 明显低于集合，
是因为两卡经 PCIe host bridge、没有 NVLink。

复现：

```bash
AF_MASTER_ADDR=127.0.0.1 AF_MASTER_PORT=29500 AF_WORLD_SIZE=2 \
  AF_RANK=0 python3 benchmarks/nccl_bench.py &
AF_MASTER_ADDR=127.0.0.1 AF_MASTER_PORT=29500 AF_WORLD_SIZE=2 \
  AF_RANK=1 python3 benchmarks/nccl_bench.py
```
