# AetherFlow：一套语义 IR 与可插拔后端驱动的统一深度学习基础设施

> 本文按学术论文结构组织，面向知乎发布。文中的数字均来自仓库内的 `BENCHMARKS.md` 与 `REMIND.md` 的实测记录；未验证的部分在正文中显式标注。

## 摘要

深度学习框架与硬件生态深度耦合：主流框架以 NVIDIA CUDA 为一等公民，跨厂商迁移往往意味着重写算子、重做数值对齐、重新调优。本文提出 AetherFlow——一套以**单一语义中间表示（IR）**为核心、以**参考语义**为唯一真值、以**可插拔后端契约**为扩展机制的深度学习基础设施。其四条硬约定是：前后端之间只有 IR 一份契约；每个算子都有一份不依赖加速库的参考实现；每个节点带可移植性标注；能力未覆盖处显式失败而非静默降级。

我们实现并交付了：80 个算子的语义 IR 与自动微分、三层 IR（高层语义 / 中层优化 / 下层内核语法）、CUDA 与 HIP 两个真机后端、训练与推理闭环（含 ZeRO-1/2/3、HSDP、专家并行与 CUDA Graph 设备态）、以及覆盖 GGUF 与 int8/fp8 量化的生态接口。跨后端一致性套件在 CUDA 与 HIP 上给出 `62 executed / 5 refused / 0 failed` 的逐项一致结果；测试规模为 3199 个用例（本地 460 跳过、CUDA 真机 2857 个用例 80 跳过、HIP 真机 2652 个用例 373 跳过）。在 2×A800 上，集合通信到达 18–21 GB/s 的 PCIe 带宽，主机态数据并行与 ZeRO-3 均可真机运行；设备态多卡因 CUDA Graph 在非 0 设备上的实现缺陷暂不可用，本文如实报告。

**关键词**：深度学习框架；中间表示；异构计算；跨后端一致性；可插拔后端；量化

---

## 1 引言

### 1.1 背景

过去十年，深度学习框架与加速硬件的绑定关系不断加深。PyTorch 以 define-by-run 的执行模型占据研究与工程的主流 [1]，JAX 以函数式变换与 XLA 编译为代表 [2]，Triton 提供了面向 GPU 的高层内核 DSL [5]。与此同时，NVIDIA 之外的硬件（AMD ROCm、各类国产加速器）持续进入市场，但"换硬件"通常意味着：重写算子、重新做数值对齐、重新调优内核，甚至重写训练循环。

这种碎片化的根因不在算子数量，而在**契约缺失**：前端产出的图、后端承接的指令之间没有一个稳定的、可验证的中间层；优化路径依赖具体硬件；能力不足时框架倾向于静默降级，把错误推迟到数值结果里。

### 1.2 问题定义

本文关注三个具体问题：

1. **可移植性**：同一张图、同一份权重，能否在换后端插件后逐位对齐？
2. **可验证性**：优化与融合是否保持语义？跨后端结果是否一致？
3. **可退化性**：能力未覆盖时，系统能否在构图/执行期明确报错，而不是给出"看起来能跑"的错误结果？

### 1.3 贡献

- 提出以**语义 IR + 参考语义 + 可移植性标注**为三件套的框架契约，并给出四条硬约定；
- 实现 80 个算子的语义 IR、自动微分与三层 IR 优化管线，CUDA / HIP 各承接 77 个；
- 构建**跨后端一致性套件**，在三后端上给出 `62 executed / 5 refused / 0 failed` 的逐项结果；
- 交付训练与推理闭环：ZeRO-1/2/3、HSDP、专家并行、CUDA Graph 设备态、GGUF 与 int8/fp8 量化；
- 以 3199 个用例的测试规模覆盖上述能力，并如实标注未验证部分。

---

## 2 相关工作

**框架与执行模型。** PyTorch [1] 以 eager 执行与 autograd 为核心，torch.export 提供了图导出通道；JAX [2] 以 jaxpr 为 IR、用 XLA 编译。两者都以"图 + 编译器"为核心，但图与后端的契约由各自生态定义。

**编译栈。** TVM [6] 以 Relay/TE 分层，MLIR [7] 以多层 dialect 支持渐进式 lowering，XLA [8] 以 HLO 为中心。它们解决"编译与优化"，但不解决"跨厂商后端插件契约 + 参考语义真值"。

**训练系统。** ZeRO [3] 与 FSDP [4] 解决显存与分片；Megatron-LM [9] 解决张量并行；GShard [13] 解决专家并行。它们建立在 PyTorch 之上，依赖框架提供的 autograd 与通信原语。

**量化与部署。** llama.cpp 与 GGUF [10] 定义了端侧量化的容器与格式；ONNX [11] 提供了模型交换格式。它们解决"部署格式"，不解决"训练期框架的跨后端一致性"。

**定位差异。** 本文的差异不在单个组件，而在**契约**：IR 是前后端唯一接口；参考语义是唯一真值；每个节点带可移植性标注；拒绝是显式语义。

---

## 3 设计目标与总体架构

### 3.1 四条硬约定

1. **前端与后端之间只有一份契约——IR。** 后端不得读取前端对象；新增硬件只写插件，不改 IR / verifier / 前端 / 优化。
2. **每个算子都有一份不依赖加速库的参考语义。** 它是跨后端对齐的唯一真值。
3. **每个节点带可移植性标注。** 跨后端共享的优化路径只允许 `PORTABLE` 节点。
4. **不静默降级。** 能力声明没覆盖到的形状 / 精度 / 算子，构图或执行期显式报错。

### 3.2 分层

```
前端            torch.export 子集 / EagerGraph 构图糖 / 动态执行
                ↓
高层语义 IR     TensorType（含符号维）/ verifier / JSON 序列化 + 版本治理 + 迁移
                ↓
中层优化 IR     DCE / CSE / 交换律 CSE / simplify / 常量折叠 / 3 条融合 / 逐元素链
                ↓
下层内核        L2 语法级 IR（表达式 + 语句 + C 打印器 + 方言）→ NVRTC / hipRTC
                ↓
后端插件        参考（numpy 语义，唯一真值）/ CUDA / HIP
```

### 3.3 插件契约

必需面：`capabilities` + `execute`。可选契约：`device` / `device_manager` / `codegen` / `tuning` / `memory` / `stream` / `allocator`。第三方包可用 pip entry point（组 `aetherflow.backends`）注册，装包即被发现；zip 硬件包支持 manifest 校验与安全解压。

---

## 4 关键设计

### 4.1 语义 IR 与参考语义

**类型系统。** `TensorType` 携带 dtype 与符号维，形状表达式支持形状推导与动态轴；`DType` 覆盖 f16/bf16/f32/f64 及 f8e4m3/f8e5m2、整数与复数。

**算子表。** 每个算子声明四项：`infer`（形状/类型推导）、`reference`（numpy 语义实现）、`portability`（PORTABLE / 后端专属）、`vjp`（反向规则）。目前 80 个算子，覆盖逐元素、归约、矩阵乘、卷积/池化、注意力、归一化、SSM、SNN、复数 FFT、量化、MoE 路由等。

**自动微分。** 反向在语义 IR 层展开：`backward()` 生成一张可序列化、可执行的反向图，37 条 VJP 规则与广播归约工具挂到算子表；二阶求导（Hessian-vector product）对反向图再求导；控制流（`Conditional` / `WhileLoop`）跨图表达。

**非标准反传。** SNN 的替代梯度与事件稀疏、SSM 的伴随递推都在同一套 VJP 机制里表达，而不是特例分支。

### 4.2 验证与跨后端一致性

**verifier。** 版本校验（主版本不同即拒）、结构校验（DAG、类型、形状）、可移植性校验（`PORTABLE` 子图）、后端能力校验（未覆盖处报 `ValueError`）。

**conformance 套件。** 同一批图在参考、CUDA、HIP 三后端上执行并逐项对拍。最近一轮结果：`62 executed / 5 refused / 0 failed`——`refused` 是能力声明里没有的形态（如 CUDA 的 3 条 `sort`/f64 `relu`、HIP 缺 rocFFT 的 7 条），按契约拒绝而不是静默降级。

**逐位一致的边界。** 主机态与设备态的数值对齐、f16 混合精度模板（存储 f16、累加 f32）、随机算子（seed 化 mask）的跨后端复现，都由测试逐条锁定。

### 4.3 多层 IR 与优化

**中层优化。** DCE、CSE、交换律 CSE、simplify、常量折叠（PORTABLE 子图求值）、3 条融合（softmax 吸收缩放、LayerNorm 吸收残差、SwiGLU 门控）、逐元素链合并、autocast（按表把计算降到 f16、边界升回 f32）。

**下层内核。** L2 语法级 IR 以表达式/语句节点 + C 打印器 + 方言为核心，9 个内核族（逐元素二元/一元/step/广播/归约/softmax/LayerNorm/RMSNorm）已接管生产路径；CUDA 与 HIP 复用同一批模板，分别走 NVRTC 与 hipRTC 运行时编译。

**内核缓存。** 产物按"源码 + 编译选项 + 架构 + 工具链版本"落盘（`~/.cache/aetherflow/kernels`），换卡或升级 CUDA 后旧条目自然失效。

**运行期计划。** CUDA Graph 的整图捕获/重放、捕获期 arena 分配（中间缓冲复用）、静态显存预算（liveness 直接算峰值与复用倍数）、自动调优（参数空间 + 网格搜索 + 按设备/形状命中的配置库）。

### 4.4 后端插件

**注册与调度。** 算子注册表"注册即声明、查表即调度"；同名多实现按代价选择；开发指南与命名空间护栏防止插件污染。

**装配。** 内置三工厂（参考 / CUDA / HIP）+ pip entry point + zip 硬件包；按名、环境变量或自动探测挑选，退回参考后端必须可见（打印原因）。

### 4.5 训练系统

**闭环。** 参数容器、SGD/Adam、图内损失、DataLoader、权重存档与优化器状态恢复（续训轨迹与未中断逐位一致）、warmup/余弦调度、全局范数裁剪、梯度累积、EMA。

**并行。** ZeRO-1/2/3（分片与整份逐位对拍）、FSDP/HSDP（组视图 + 副本组）、流水并行（1F1B）、张量并行（列/行切分 + 反向验证）、数据并行（DDP，含主机态分桶反向与桶间并发）。

**专家并行。** 容量因子/丢弃/负载均衡、变长 dispatch/combine（counts 交换 + 不等长缓冲）、`placement` 与 `replicas`、副本梯度同步、专家权重迁移。

**设备态。** 前向/反向两张图 capture，参数与梯度常驻显存；ZeRO-3 的设备常驻版本把分片与优化器都放到设备上，支持存档/续训；HSDP 的组内分片通过 `ncclCommSplit` 子组通信，组间做副本梯度同步。

### 4.6 生态与量化

**前端。** torch.export 子集（全项目唯一 torch 依赖点）、EagerGraph 构图糖、动态执行（按形状建图、声明动态轴后一次构图多次重放）；真实模型缺口用算子映射/分解承接。

**权重转换。** 支持 Llama/Qwen2 结构的权重加载与融合 qkv/gate_up 的拆分；GGUF 读取覆盖 F32/F16/Q4_0/Q5_0/Q5_1/Q8_0/Q8_1/Q2_K–Q8_K/TQ1_0/TQ2_0/IQ4_NL；写入覆盖 F32/F16 与 Q4_0/Q5_0/Q5_1/Q8_0/Q8_1/Q2_K–Q8_K/TQ1_0/TQ2_0/IQ4_NL 的量化编码。

**量化。** weight-only int8 与 W8A8（i8 输入、int32 累加，CUDA 走 `__dp4a`、HIP 走标量乘加）、非对称零点、per-group 反量化、QAT（`fake_quantize_i8` 与 LSQ 反向）、fp8 权重读取与设备端 cast。

---

## 5 实现

### 5.1 代码结构

```
aetherflow/
├── frontend/       torch_export.py（唯一 torch 依赖）、eager.py
├── ir/             types/ops/grad/grad_rules/control/graph/version/liveness/serialize/verifier
├── passes/         dce/cse/simplify/fold/fusion/registry/autocast
├── runtime/        executor/reference/telemetry/events
├── tuning/         space/search/paired/store
├── backends/       base/contracts/registry/discovery/hardware/reference/device/cuda/hip
└── train/          参数、优化器、并行、专家并行、配置、指标、存档、profiler
```

### 5.2 测试规模

| 环境 | 用例 | 跳过 | 备注 |
|---|---|---|---|
| 本地（主机） | 3199 | 460 | 纯 Python / numpy |
| CUDA 真机（A800 40GB） | 2857 | 80 | 123 条前端用例因 torch 版本不在兼容矩阵被显式拒绝 |
| HIP 真机（RX 7650 GRE / ROCm 7.2） | 2652 | 373 | 上一轮数字 |

### 5.3 工程化

插件式后端、entry point 发现、zip 硬件包、内核缓存、CI 配置（性能基线门禁）、可复现的随机数（seed 化算子）。

---

## 6 评估

### 6.0 实验环境

- NVIDIA：A800-SXM4-40GB（sm_80，CUDA 12.4、cuBLAS、cuFFT、NCCL 2.32）、
  Tesla V100（sm_70）、RTX 2080 Ti（sm_75）；
- AMD：RX 7650 GRE（gfx1100，ROCm 7.2）；
- 主机：Python 3.10 / 3.14，numpy 1.26–2.2，cupy 14.2；
- 测量口径：每项先预热再取中位数；设备态数字只在空闲卡上取；跨后端对照用
  同进程交替 A/B（`tuning/paired.py`），避免"先跑完 A 再跑 B"的负载漂移。

### 6.1 跨后端一致性

| 后端 | 硬件 | executed / refused / failed | 覆盖算子 |
|---|---|---|---|
| 参考（numpy） | CPU | 193 / 0 / 0 | 125 |
| CUDA | A800（sm_80） | 190 / 3 / 0 | 124（FFT 走 cuFFT） |
| HIP | RX 7650（gfx1100） | 182 / 10 / 0 | 121 |

`refused` 是能力声明未覆盖的形态（CUDA 3 条、HIP 10 条），按契约拒绝。

### 6.2 单算子性能（A800，CUDA 12.9 / cupy 14.2）

逐元素、归约、矩阵乘、注意力、卷积等内核在与 cuBLAS/cuDNN 的对照中记录了逐项数字（见 `BENCHMARKS.md` 第 5 节），融合内核相对逐算子的加速比来自减少的派发次数与显存往返。

### 6.3 训练与图级性能

8 层 `conv → mul → add → relu` 链经融合后每层 37 µs，整链从 0.919 ms 降到
0.185 ms（约 5.0×）；Winograd 融合路径在 `c8/c16/c24` 上为 0.029–0.048 ms，
是 cuDNN 9 的 0.45–0.75×。图重放在 HIP 上把 `transformer_block` 从 5.90 ms
降到 0.83 ms，在 A800 设备侧从 1.66 ms 降到 0.40 ms。多卡训练（1.3B dense
与 0.5B MoE）的每步耗时与 tok/s 记录在 `BENCHMARKS.md` 第 3 节。

### 6.4 推理

设备态解码（24 层 Mamba，`d_model=1024`、`vocab=32000`）：宿主态 81.2 ms/token，设备态 8.2 ms/token（9.89×）；连续批处理在 capacity 1/2/4/8 下给出 9.2×/8.4×/7.9×/7.4× 的加速。

### 6.5 多卡通信

| 操作 | 4 MB/rank | 64 MB/rank |
|---|---|---|
| all_reduce | 18.1 GB/s | 21.4 GB/s |
| all_gather | 18.8 GB/s | 21.8 GB/s |
| reduce_scatter | 15.3 GB/s | 20.2 GB/s |
| P2P send+recv | 5.5 GB/s | 10.8 GB/s |

拓扑为 PCIe Gen4 x16（`topo -m` = `PHB`，NVLink 全 inActive），所以这是 PCIe 数字。主机态 DDP + NCCL + 反向分桶重叠、ZeRO-3、HSDP 2+2 分组（每卡 2 进程）均已真机通过；设备态多卡因下述缺陷暂不可用。

### 6.6 量化与 GGUF

GGUF 读写覆盖 K-quant（Q2_K–Q8_K）、TQ1_0/TQ2_0、IQ4_NL 等类型；写入侧对 F32/F16 逐位往返、量化类型以"误差 ≤ 半个码点"为判据。未与 llama.cpp 的 `gguf` 工具对拍，这是已知的验证缺口。

---

## 7 讨论与局限

**静态图的边界。** 本项目不做 define-by-run 的 tape 形态；控制流由 `Conditional` / `WhileLoop` 在静态图内表达，但"边算边建图、张量带值回读"不在范围内。

**设备态多卡。** 在双 A800 上，设备态 DDP 在非 0 设备上失败：最小复现定位到 `CudaBackend.capture` 的预热在 device 1 上以 `cudaErrorIllegalAddress` 崩溃（纯 cupy capture 正常、先 `execute` 后 `capture` 可绕过）；进一步用 compute-sanitizer 定位到 `ew_bin` 读越界，但输入指针全部有效。当前状态是"主机态多卡可用、设备态多卡不可用"，本文不作相反宣称。

**真机覆盖。** NVIDIA 覆盖 sm_52/sm_70/sm_75/sm_80，AMD 覆盖 gfx1100/gfx1102；跨编译器版本与更多厂商（Intel/Apple）未覆盖。

**验证缺口。** GGUF 写入未与 llama.cpp 对拍；部分 CUDA/HIP 内核只在单一型号上验证。

**与主流框架的差距。** 无 define-by-run、无推理服务化、无 ONNX 导入、无预训练权重分发生态；集合通信深度（设备态重叠）尚未闭环。

---

## 8 结论与展望

AetherFlow 验证了一个判断：**框架的可移植性可以建立在"语义 IR + 参考语义 + 显式拒绝"之上**，而不必绑定单一硬件生态。三后端的逐项一致、80 算子的语义层、训练与推理闭环、以及量化与格式接口，都指向同一套契约。

下一步：修复设备态在非 0 设备上的 capture 缺陷（CUDA Graph 与 NCCL 的流语义）；补齐 ONNX 导入与推理服务化；把 GGUF 写入与 llama.cpp 做工具级对拍；在更多厂商硬件上重复 conformance。

---

## 参考文献

[1] Paszke A, Gross S, Massa F, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS, 2019.

[2] Bradbury J, Frostig R, Hawkins P, et al. JAX: Composable Transformations of Python+NumPy Programs. 2018.

[3] Rajbhandari S, Rasley J, Ruwase O, et al. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. SC, 2020.

[4] Zhao Y, Gu A, Varma R, et al. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. VLDB, 2023.

[5] Tillet P, Kung H T, Cox D. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. MAPL, 2019.

[6] Chen T, Moreau T, Jiang Z, et al. TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. OSDI, 2018.

[7] Lattner C, Amini M, Bondhugula U, et al. MLIR: A Compiler Infrastructure for the End of Moore's Law. arXiv, 2020.

[8] XLA: Optimizing Compiler for Machine Learning. https://www.tensorflow.org/xla.

[9] Shoeybi M, Patwary M, Puri R, et al. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. arXiv, 2019.

[10] Gerganov G. llama.cpp: LLM Inference in C/C++. https://github.com/ggml-org/llama.cpp.

[11] ONNX: Open Neural Network Exchange. https://onnx.ai.

[12] Dao T, Fu D Y, Ermon S, et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS, 2022.

[13] Lepikhin D, Lee H, Xu Y, et al. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. ICLR, 2021.

[14] NVIDIA Collective Communications Library (NCCL). https://developer.nvidia.com/nccl.

[15] Williams S, Waterman A, Patterson D. Roofline: An Insightful Visual Performance Model for Multicore Architectures. CACM, 2009.
