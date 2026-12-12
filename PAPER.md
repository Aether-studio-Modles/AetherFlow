# AetherFlow：一套语义 IR 与可插拔后端驱动的统一深度学习基础设施

朱晟圻

（单位暂无）

## 摘要

深度学习框架与硬件生态的耦合导致跨厂商迁移成本高企：算子需重写、数值需重新对齐、优化路径依赖具体硬件。本文提出 AetherFlow，一种以单一语义中间表示（IR）为核心、以参考语义为判定基准、以可插拔后端契约为扩展机制的深度学习基础设施。其设计遵循四条硬约定：前后端之间仅以 IR 为契约；每个算子均具备不依赖加速库的参考语义；每个节点携带可移植性标注；能力未覆盖处显式拒绝而非静默降级。本文形式化了语义 IR、算子语义与跨后端一致性，并实现 80 个算子的语义层与自动微分、三层 IR、CUDA 与 HIP 两个真机后端、训练与推理闭环，以及 GGUF 与 int8/fp8 量化接口。在跨后端一致性实验中，CUDA 与 HIP 后端分别执行 190 与 182 项测试，拒绝 3 与 10 项，失败 0 项；测试规模为 3199 个用例。在双 A800 平台上，集合通信达 18–21 GB/s（PCIe Gen4 x16），主机态数据并行与 ZeRO-3 可运行；设备态多卡受 CUDA Graph 在非 0 设备上的实现缺陷影响，尚不可用。本文报告该缺陷的定位过程与当前边界。

**关键词**：深度学习框架；中间表示；异构计算；跨后端一致性；可插拔后端；量化

## 1 引言

### 1.1 背景与动机

深度学习框架与加速硬件的绑定持续加深。PyTorch 以即时执行与自动微分为核心，torch.export 提供图导出通道；JAX 以 jaxpr 为 IR 并经 XLA 编译。二者均以"图与编译器"为中心，但图与后端之间的契约由各自生态定义。与此同时，NVIDIA 之外的硬件持续进入市场，跨厂商迁移通常需要重写算子、重做数值对齐与重新调优。

本文认为，碎片化的根因不在算子数量，而在契约缺失：前端产出的图与后端承接的指令之间缺少稳定且可验证的中间层；优化路径与具体硬件绑定；能力不足时系统倾向于静默降级，将错误延迟至数值结果。上述三点分别对应可移植性、可验证性与可退化性三类问题。

### 1.2 问题定义

本文研究以下三个问题。

RQ1（可移植性）：给定同一张图与同一份权重，更换后端插件后，输出能否在给定误差界内一致？

RQ2（可验证性）：图优化与算子融合是否保持语义，跨后端结果是否可判定一致？

RQ3（可退化性）：当后端能力未覆盖某形状、精度或算子时，系统能否在构图期或执行期显式报错，而非产生不可判定的数值结果？

### 1.3 主要贡献

1. 提出以"语义 IR、参考语义、可移植性标注"为核心的框架契约，并给出四条硬约定；
2. 形式化语义 IR、算子语义与跨后端一致性，并实现 80 个算子的语义层、自动微分与三层优化管线；
3. 构建跨后端一致性套件，在三后端上给出可复现的逐项结果；
4. 实现训练与推理闭环，包括 ZeRO-1/2/3、HSDP、专家并行、CUDA Graph 设备态与 GGUF/int8/fp8 量化接口；
5. 以 3199 个用例覆盖上述能力，并报告未验证部分与设备态多卡的当前缺陷。

## 2 相关工作

### 2.1 图与执行模型

PyTorch 以即时执行与自动微分占据主流，其图导出通道 torch.export 提供静态图能力。JAX 以 jaxpr 为中间表示，经 XLA 编译执行。二者均提供"图 + 编译器"的组合，但图与硬件的契约由各自生态定义，跨厂商迁移依赖重新实现。

### 2.2 编译栈

TVM 以 Relay 与 TE 分层，MLIR 以多层方言支持渐进式 lowering，XLA 以 HLO 为中心。三者解决编译与优化问题，但不提供跨厂商的后端契约与参考语义基准。

### 2.3 训练系统

ZeRO 与 FSDP 解决显存与参数分片，Megatron-LM 解决张量并行，GShard 解决专家并行。上述工作均构建于 PyTorch 之上，依赖框架提供的自动微分与通信原语。

### 2.4 量化与部署

llama.cpp 与 GGUF 定义端侧量化的容器与格式，ONNX 提供模型交换格式。二者解决部署与交换问题，不涉及训练期框架的跨后端一致性。

### 2.5 定位

本文的差异不在于单个组件，而在于契约：IR 是前后端唯一接口，参考语义是唯一判定基准，每个节点携带可移植性标注，拒绝是显式语义。第 5 节的实验围绕该契约的可验证性展开。

### 2.6 特性对比

表 1 从本文关注的六个维度对相关系统进行对比。"语义 IR"指是否存在前端与后端之间的显式中间表示；"参考语义基准"指是否提供不依赖加速库、作为跨后端判定依据的实现；"多后端插件契约"指是否以契约方式扩展新硬件；"显式拒绝"指能力未覆盖时是否产生可区分错误；"训练闭环"指是否覆盖训练期系统组件；"量化"指端侧量化格式支持。

| 系统 | 语义 IR | 参考语义基准 | 多后端插件契约 | 显式拒绝 | 训练闭环 | 量化 |
|---|---|---|---|---|---|---|
| PyTorch | 有（FX/export） | 无 | 无（CUDA 一等公民） | 无 | 有 | 有限 |
| JAX | 有（jaxpr） | 无 | 部分（PJRT） | 无 | 有 | 有限 |
| TVM | 有（Relay/TE） | 无 | 部分 | 部分 | 无 | 无 |
| MLIR | 有（多方言） | 无 | 部分 | 部分 | 无 | 无 |
| XLA | 有（HLO） | 无 | 部分 | 部分 | 无 | 无 |
| ONNX Runtime | 有（ONNX） | 无 | 部分 | 部分 | 无 | 有 |
| DeepSpeed / FSDP | 无 | 无 | 无 | 无 | 有 | 无 |
| llama.cpp | 无 | 无 | 无 | 无 | 无 | 有（GGUF） |
| AetherFlow（本文） | 有 | 有 | 有 | 有 | 有 | 有 |

表 1 的读法：PyTorch 与 JAX 的核心优势在于执行模型与生态，不在于跨厂商契约；TVM、MLIR、XLA 的核心优势在于编译，而不在训练期系统；llama.cpp 与 ONNX Runtime 的优势在部署与格式。本文在四个维度（语义 IR、参考语义、契约、显式拒绝）上补齐的是"可验证的跨后端一致性"，其余维度与上述系统持平。

## 3 系统设计

### 3.1 总体架构

系统自顶向下分为五层：前端层、高层语义 IR 层、中层优化 IR 层、下层内核层与后端插件层。

```
前端        torch.export 子集 / 构图糖 / 动态执行
高层语义 IR  张量类型（含符号维）/ verifier / JSON 序列化与版本治理
中层优化 IR  死代码与 CSE / 简化 / 常量折叠 / 三条融合 / 逐元素链
下层内核     语法级 IR（表达式、语句、C 打印器、方言）→ NVRTC / hipRTC
后端插件     参考（numpy，唯一真值）/ CUDA / HIP
```

![图 1 分层架构](figs/architecture.png)

### 3.2 语义 IR 的形式化

**定义 1（语义 IR）**：语义 IR 是一个有向无环图 G=(V,E)，其中 V 为节点集合，E 为张量依赖边集合。每个节点 v∈V 定义为三元组 v=(op, attrs, p)，op 为算子标识，attrs 为属性映射（形状、精度、布局等），p∈{PORTABLE, DEVICE} 为可移植性标注。每条边标注张量类型 τ=(dtype, shape)，shape 支持符号维。

式 (1) 给出节点定义的形式化写法：

```
v = (op, attrs, p),  p ∈ {PORTABLE, DEVICE}                      (1)
```

**定义 2（算子语义）**：算子 op 的语义定义为四元组 (infer, ref, vjp, port)，其中 infer 完成形状与类型推导，ref 为基于 numpy 的参考实现，vjp 为反向规则，port 为可移植性约束。

**定义 3（可移植性）**：节点 p=PORTABLE 当且仅当其参考实现与所有后端实现均在给定误差界内一致；p=DEVICE 表示该节点仅由特定后端实现，跨后端优化路径不得包含此类节点。

### 3.3 参考语义与一致性判定

**定义 4（跨后端一致性）**：设 D 为测试输入域，ref 为参考实现，bk 为后端 k 的实现，ε 为误差界。称后端 k 与参考语义一致，当且仅当对任意 x∈D，‖ref(x)−bk(x)‖∞≤ε。对离散输出（如索引、掩码）取 ε=0，即要求逐位相等。

式 (2) 给出该判定的形式化表达：

```
∀ x ∈ D :  ‖ ref(x) − b_k(x) ‖_∞ ≤ ε,   ε = 0（离散输出）或给定误差界      (2)
```

**定义 5（显式拒绝）**：若后端能力声明 C_k 不覆盖输入 x 的形态（算子、精度、形状），则执行入口须返回可区分的拒绝结果，而非静默回落至其他实现。拒绝在测试中被计为 refused，与 failed 分离统计。

### 3.4 验证

verifier 在构图期执行四类校验：版本校验（主版本不同即拒）、结构校验（DAG 性、类型、形状）、可移植性校验（PORTABLE 子图）、后端能力校验（C_k 覆盖性）。任一类失败均产生可定位的错误，而非运行时数值异常。

### 3.5 后端插件契约

插件契约分为必需面与可选契约。必需面为能力声明 capabilities() 与执行入口 execute() 两个成员；可选契约为 device、device_manager、codegen、tuning、memory、stream、allocator。第三方包可通过 entry point 注册，亦支持 zip 硬件包（含清单校验与安全解压）。

### 3.6 优化管线

中层优化以 pass 序列实现。死代码消除与公共子表达式消除在语义层完成；常量折叠仅对 PORTABLE 子图求值；融合规则包括 softmax 吸收缩放、LayerNorm 吸收残差与 SwiGLU 门控；逐元素链合并将连续的逐元素算子合并为单次派发。下层内核由语法级 IR 生成源码，经 NVRTC 或 hipRTC 运行时编译，产物按"源码、编译选项、架构、工具链版本"缓存。

**算法 1（反向展开）**：输入语义图 G=(V,E) 与求导目标集合 W，输出反向图 G'。按逆拓扑序遍历 V，对每个节点的输出梯度应用其 vjp 规则，并对同一张量的多路梯度求和。反向图 G' 与 G 同构于同一 IR，因而可序列化、可执行、可再次求导。

**算法 2（主机态分桶反向）**：输入图 G、参数桶划分 B={b_1,…,b_m} 与回调 φ。对每个桶 b_i，以 b_i 为求导目标构造反向图 G_i，执行后将梯度集合传给 φ(b_i, grads)。该算法将"参数梯度就绪"暴露为可观测事件，使集合通信与反向计算可重叠；代价是公共前缀被按桶数重算。式 (3) 给出该代价的近似表达：

```
C_bucket ≈ m · C_prefix + C_own,   m 为桶数                        (3)
```

其中 C_prefix 为各桶反向图共享的链式路径成本，C_own 为各桶自身成本。桶数增大时通信窗口增多，但总计算量随 m 线性增长，故实践中需按"通信占比"选择桶粒度。

### 3.7 训练系统

训练系统由参数容器、优化器、损失、数据加载、存档恢复与调度构成。并行策略包括：ZeRO-1/2/3（参数分片、梯度分片与优化器状态分片）、FSDP 与 HSDP（组内分片与组间复制）、流水并行（1F1B）、张量并行（列/行切分与 head 切分），以及数据并行（主机态分桶反向、桶间线程并发提交）。专家并行实现容量因子、丢弃与负载均衡、变长 dispatch/combine、专家放置与副本、副本梯度同步与权重迁移。

设备态以 CUDA Graph 捕获前向与反向两张图，参数与梯度常驻显存；ZeRO-3 的设备态版本将分片与优化器状态置于设备并支持存档续训；HSDP 组内以 NCCL 子组通信，组间执行副本梯度同步。

### 3.8 生态与量化

前端支持 torch.export 子集、构图糖与动态执行（按形状建图、声明动态轴后一次构图多次重放）。权重转换支持 Llama 与 Qwen2 结构及融合 qkv、gate_up 的拆分。GGUF 读写覆盖 F32、F16、Q4_0、Q5_0、Q5_1、Q8_0、Q8_1、Q2_K 至 Q8_K、TQ1_0、TQ2_0 与 IQ4_NL 的多数量化类型。量化实现包括 weight-only int8、W8A8（int8 输入、int32 累加，CUDA 使用 dp4a、HIP 使用标量乘加）、非对称零点、按组反量化、量化感知训练与 LSQ，以及 fp8 权重读取与设备端转换。

## 4 实现

### 4.1 代码组织

```
aetherflow/
├── frontend/    torch.export 与构图糖
├── ir/          类型、算子表、自动微分、控制流、版本、序列化、verifier
├── passes/      图优化与融合
├── runtime/     执行器、参考语义、遥测、事件
├── tuning/      调优空间、搜索、配置库
├── backends/    契约、注册表、装配、参考/CUDA/HIP 插件
└── train/       参数、优化器、并行、专家并行、配置、指标、存档、profiler
```

### 4.2 内核生成与缓存

下层内核由语法级 IR 生成 C 源码，经 NVRTC（CUDA）或 hipRTC（HIP）编译。产物按源码、编译选项、架构与工具链版本哈希缓存，换卡或升级工具链后旧条目自然失效。缓存仅起加速作用，损坏或不可写时退回现场编译。

### 4.3 测试

测试规模为 3199 个用例（本地 460 跳过；CUDA 真机 2857 个用例、80 跳过；HIP 真机 2652 个用例、373 跳过）。测试覆盖一致性、数值对齐、接口拒绝面、训练闭环与量化类型。

## 5 实验

### 5.1 实验设置

硬件：NVIDIA A800-SXM4-40GB（sm_80，CUDA 12.4、cuBLAS、cuFFT、NCCL 2.32）、V100（sm_70）、RTX 2080 Ti（sm_75）；AMD RX 7650 GRE（gfx1100，ROCm 7.2）。软件：Python 3.10 与 3.14，numpy 1.26–2.2，cupy 14.2。测量口径：预热后取中位数；设备态数据仅在空闲卡上采集；跨后端对照采用同进程交替 A/B，以降低共享机负载漂移。

### 5.2 跨后端一致性

| 后端 | 硬件 | executed / refused / failed | 覆盖算子 |
|---|---|---|---|
| 参考 | CPU | 193 / 0 / 0 | 125 |
| CUDA | A800 | 190 / 3 / 0 | 124 |
| HIP | RX 7650 | 182 / 10 / 0 | 121 |

![图 2 跨后端一致性](figs/conformance.png)

被拒绝项均来自能力声明未覆盖的形态（CUDA 的排序与双精度激活、HIP 缺少 rocFFT 的复数变换），符合定义 5 的显式拒绝语义。

### 5.3 单算子与图级性能

逐元素、归约、矩阵乘、注意力与卷积内核与 cuBLAS、cuDNN 的逐项对照记录于项目基准。融合链实验将 8 层"卷积、乘、加、激活"链的每层耗时降至 37 µs，整链由 0.919 ms 降至 0.185 ms（约 5.0×）。Winograd 融合路径在 c8、c16、c24 上为 0.029–0.048 ms，为 cuDNN 9 的 0.45–0.75×。图重放在 HIP 上将 transformer block 由 5.90 ms 降至 0.83 ms，在 A800 设备侧由 1.66 ms 降至 0.40 ms。

![图 3 图级性能](figs/performance.png)

### 5.4 推理

设备态解码（24 层 Mamba，d_model=1024，词表 32000）：宿主态 81.2 ms/token，设备态 8.2 ms/token（9.89×）。连续批处理在容量 1、2、4、8 下分别为 9.2×、8.4×、7.9×、7.4×。

### 5.5 多卡通信

双 A800 的 PCIe Gen4 x16 链路上，all_reduce 为 18.1–21.4 GB/s，all_gather 为 18.8–21.8 GB/s，reduce_scatter 为 15.3–20.2 GB/s，点对点收发为 5.5–10.8 GB/s。拓扑检测显示两卡经 PCIe 主机桥连接、NVLink 未激活，故上述为 PCIe 结果。主机态数据并行、ZeRO-3 与 HSDP 的 2+2 分组（每卡两进程）均通过真机验证。

按环算法，n 个 rank 上大小为 S 的 all_reduce 通信量可由式 (4) 估计：

```
V = 2 · (n − 1) / n · S                                          (4)
```

实测带宽与式 (4) 的比值反映协议栈开销与链路利用率；本文记录的是端到端有效带宽，不扣除启动开销。

### 5.6 量化

GGUF 读写覆盖 K-quant、三值量化与 IQ4_NL 类型；无损类型逐位往返，量化类型以误差不超过半个码点为判据。写入结果尚未与 llama.cpp 官方工具对拍，属已知验证缺口。

### 5.7 消融

融合与图重放是性能提升的两个主要来源：融合减少派发次数与显存往返，图重放降低小算子图的派发开销。二者均以逐位一致性为验收前提，不改变数值语义。

### 5.8 可复现性

代码与版本：仓库版本 v0.2.0（API 主版本 1），运行期仅依赖 numpy（≥1.24）；CUDA 后端依赖 cupy 14.2 与 CUDA 12.4，HIP 后端依赖 ROCm 7.2。所有内核在首次使用时由 NVRTC 或 hipRTC 现场编译，产物按"源码、编译选项、架构、工具链版本"缓存于 `~/.cache/aetherflow/kernels`（Windows 为 `%LOCALAPPDATA%\aetherflow\kernels`），可用 `AETHERFLOW_KERNEL_CACHE_DIR` 重定向，或设 `AETHERFLOW_KERNEL_CACHE=0` 关闭。

后端选择：`AETHERFLOW_BACKEND=cuda|hip|reference` 显式指定；未指定时按可用性自动探测，退回参考后端时打印原因。

测试：`python -m unittest discover -s tests` 运行全部用例；跨后端一致性套件位于 `tests/` 的 conformance 用例组，三后端分别执行并输出 executed/refused/failed 计数。

基准：融合与卷积对照用 `python -m benchmarks.winograd_compare --rounds 3` 与 `python -m benchmarks.conv_graph_compare --blocks 8 --rounds 3`；多卡通信基准为 `benchmarks/nccl_bench.py`，两进程各占一卡，由 `AF_MASTER_ADDR`、`AF_MASTER_PORT`、`AF_WORLD_SIZE`、`AF_RANK` 配置。全部基准的测量口径与历史数字记录在 `BENCHMARKS.md`。

## 6 讨论

### 6.1 设计权衡

静态图与即时执行：本文不支持逐算子即时求值的 tape 形态，控制流以条件与循环节点在静态图内表达。该选择使优化与一致性验证成为可能，代价是失去"边算边建图"的灵活性。

参考语义开销：参考实现以 numpy 编写，性能不是目标；其价值在于提供跨后端的唯一判定基准。该开销仅出现在测试与对齐阶段，不进入生产路径。

### 6.2 局限

设备态多卡：在双 A800 上，设备态数据并行在非 0 设备上失败。最小复现表明问题位于捕获阶段：在 device 1 上对无关小图执行捕获即报非法显存访问，而纯 cupy 捕获正常；先执行一轮逐节点计算再捕获可绕过。显存检查工具将越界定位至逐元素内核，但输入指针均有效。当前状态为主机态多卡可用、设备态多卡不可用。

真机覆盖：NVIDIA 覆盖 sm_52、sm_70、sm_75、sm_80，AMD 覆盖两种 RDNA3 型号；跨编译器版本与更多厂商尚未覆盖。

验证缺口：GGUF 写入未与 llama.cpp 对拍；部分内核仅在单一型号上验证。

### 6.3 有效性威胁

内部有效性：参考语义由 numpy 实现，与硬件浮点语义存在差异（如 f16 累加顺序），因此一致性判定需区分逐位与误差界两种口径。测量有效性：共享机负载漂移可能影响吞吐数据，故采用交替 A/B 与中位数。外部有效性：结论基于两类 NVIDIA 与两类 AMD 硬件，向其他厂商硬件的泛化性尚未验证。

## 7 结论

本文提出并实现了一种以语义 IR、参考语义与显式拒绝为核心的深度学习基础设施。跨后端一致性、80 个算子的语义层、训练与推理闭环以及量化接口均建立在同一契约之上。后续工作包括修复设备态在非 0 设备上的捕获缺陷、补充 ONNX 导入与推理服务化、将 GGUF 写入与 llama.cpp 进行工具级对拍，并在更多厂商硬件上重复一致性验证。

## 参考文献

[1] Paszke A, Gross S, Massa F, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS, 2019.

[2] Bradbury J, Frostig R, Hawkins P, et al. JAX: Composable Transformations of Python+NumPy Programs, 2018.

[3] Rajbhandari S, Rasley J, Ruwase O, et al. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. SC, 2020.

[4] Zhao Y, Gu A, Varma R, et al. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. VLDB, 2023.

[5] Tillet P, Kung H T, Cox D. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. MAPL, 2019.

[6] Chen T, Moreau T, Jiang Z, et al. TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. OSDI, 2018.

[7] Lattner C, Amini M, Bondhugula U, et al. MLIR: A Compiler Infrastructure for the End of Moore's Law, 2020.

[8] XLA: Optimizing Compiler for Machine Learning. https://www.tensorflow.org/xla.

[9] Shoeybi M, Patwary M, Puri R, et al. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism, 2019.

[10] Gerganov G. llama.cpp: LLM Inference in C/C++. https://github.com/ggml-org/llama.cpp.

[11] ONNX: Open Neural Network Exchange. https://onnx.ai.

[12] Dao T, Fu D Y, Ermon S, et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS, 2022.

[13] Lepikhin D, Lee H, Xu Y, et al. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. ICLR, 2021.

[14] NVIDIA Collective Communications Library (NCCL). https://developer.nvidia.com/nccl.

[15] Williams S, Waterman A, Patterson D. Roofline: An Insightful Visual Performance Model for Multicore Architectures. CACM, 2009.
