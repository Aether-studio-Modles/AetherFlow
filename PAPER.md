# AetherFlow：一套语义 IR 与可插拔后端驱动的统一深度学习基础设施

## 摘要

深度学习框架与硬件生态深度耦合，跨厂商迁移往往意味着重写算子、重做数值对齐、重新调优。本文提出 AetherFlow——以单一语义 IR 为核心、以参考语义为唯一真值、以可插拔后端契约为扩展机制的深度学习基础设施。四条硬约定是：前后端之间只有 IR 一份契约；每个算子都有一份不依赖加速库的参考实现；每个节点带可移植性标注；能力未覆盖处显式失败而非静默降级。我们实现并交付了 80 个算子的语义 IR 与自动微分、三层 IR、CUDA 与 HIP 两个真机后端、训练与推理闭环（含 ZeRO-1/2/3、HSDP、专家并行与 CUDA Graph 设备态）、以及 GGUF 与 int8/fp8 量化接口。跨后端一致性套件在 CUDA 与 HIP 上给出 62 项执行、5 项按契约拒绝、0 项失败的逐项一致结果；测试规模 3199 个用例（CUDA 真机 2857、HIP 真机 2652）。在双 A800 上集合通信到达 18–21 GB/s（PCIe Gen4 x16），主机态数据并行与 ZeRO-3 均可真机运行；设备态多卡因 CUDA Graph 在非 0 设备上的实现缺陷暂不可用，本文如实报告。

## 1 为什么需要另一个深度学习框架

过去十年，深度学习框架与加速硬件的绑定不断加深。PyTorch 以 define-by-run 占据主流，JAX 以函数式变换与 XLA 为代表，Triton 提供了面向 GPU 的内核 DSL。与此同时，NVIDIA 之外的硬件持续进入市场，但"换硬件"通常意味着重写算子、重做数值对齐、重新调优内核，甚至重写训练循环。

这种碎片化的根因不在算子数量，而在契约缺失：前端产出的图与后端承接的指令之间没有稳定的、可验证的中间层；优化路径依赖具体硬件；能力不足时框架倾向于静默降级，把错误推迟到数值结果里。

本文关注三个问题。其一，可移植性：同一张图、同一份权重，换后端插件后能否逐位对齐。其二，可验证性：优化与融合是否保持语义、跨后端结果是否一致。其三，可退化性：能力未覆盖时，系统能否在构图或执行期明确报错，而不是给出"看起来能跑"的错误结果。

## 2 相关工作与定位

PyTorch 以 eager 执行与 autograd 为核心，torch.export 提供图导出通道；JAX 以 jaxpr 为 IR、用 XLA 编译。两者都以"图加编译器"为核心，但图与后端的契约由各自生态定义。TVM、MLIR、XLA 解决编译与优化，不解决跨厂商的后端契约与参考语义真值。ZeRO、FSDP、Megatron-LM、GShard 解决显存、分片与并行，但都建立在 PyTorch 之上，依赖框架提供的 autograd 与通信原语。llama.cpp 与 GGUF、ONNX 解决部署与交换格式，不解决训练期框架的跨后端一致性。

本文的差异不在单个组件，而在契约：IR 是前后端唯一接口，参考语义是唯一真值，每个节点带可移植性标注，拒绝是显式语义。

## 3 设计：四条硬约定

第一，前后端之间只有一份契约——IR。后端不得读取前端对象；新增硬件只写插件，不改 IR、verifier、前端与优化。

第二，每个算子都有一份不依赖加速库的参考语义。它是跨后端对齐的唯一真值。

第三，每个节点带可移植性标注。跨后端共享的优化路径只允许可移植节点。

第四，不静默降级。能力声明没覆盖到的形状、精度、算子，构图或执行期显式报错。

## 4 架构分层

系统自上而下分五层。前端层包括 torch.export 子集、构图糖与动态执行（按形状建图、声明动态轴后一次构图多次重放）。高层语义 IR 层包括张量类型（含符号维）、verifier、JSON 序列化与版本治理。中层优化 IR 层包括死代码消除、公共子表达式消除、交换律 CSE、形状与类型简化、常量折叠、三条融合规则与逐元素链合并。下层内核用语法级 IR（表达式、语句、C 打印器、方言）生成源码，交给 NVRTC 或 hipRTC 运行时编译。最底层是后端插件：参考后端（numpy 语义，唯一真值）、CUDA 后端与 HIP 后端。

```
前端        torch.export 子集 / 构图糖 / 动态执行
高层语义 IR  张量类型（含符号维）/ verifier / JSON 序列化与版本治理
中层优化 IR  死代码与 CSE / 简化 / 常量折叠 / 三条融合 / 逐元素链
下层内核     语法级 IR（表达式、语句、C 打印器、方言）→ NVRTC / hipRTC
后端插件     参考（numpy，唯一真值）/ CUDA / HIP
```

插件契约分两层。必需面只有两个成员：能力声明与执行入口。可选契约包括设备、设备管理器、代码生成、自动调优、显存管理、流与分配器。第三方包可以用 pip entry point 注册，装包即被发现；也支持 zip 硬件包，带清单校验与安全解压。

## 5 关键实现

代码结构按层组织，前端与后端之间只通过 IR 交互：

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

**语义 IR 与参考语义。** 类型系统携带 dtype 与符号维，形状表达式支持形状推导与动态轴；dtype 覆盖 f16、bf16、f32、f64、fp8 的两种格式、整数与复数。每个算子声明四项：形状与类型推导、numpy 语义参考实现、可移植性标注、反向规则。目前 80 个算子，覆盖逐元素、归约、矩阵乘、卷积与池化、注意力、归一化、状态空间模型、脉冲神经网络、复数 FFT、量化与专家路由。反向在语义 IR 层展开，生成可序列化、可执行的反向图，37 条反向规则挂到算子表；二阶求导对反向图再求导；控制流以条件与循环节点跨图表达。脉冲神经网络的替代梯度与状态空间模型的伴随递推都在同一套机制里表达，不是特例分支。

**验证与跨后端一致性。** verifier 做四类校验：版本（主版本不同即拒）、结构（有向无环图、类型、形状）、可移植性、后端能力（未覆盖处报错）。一致性套件把同一批图在三后端执行并逐项对拍，最近一轮结果为 62 项执行、5 项按契约拒绝、0 项失败；被拒绝的是能力声明里没有的形态，例如 CUDA 的排序与双精度激活、HIP 缺少 rocFFT 的复数变换。逐位一致的边界由测试锁定：主机态与设备态数值、f16 混合精度模板（存储 f16、累加 f32）、随机算子的跨后端复现。

**多层优化与运行期计划。** 中层优化包括死代码与公共子表达式消除、常量折叠（仅对可移植子图求值）、三条融合（softmax 吸收缩放、LayerNorm 吸收残差、SwiGLU 门控）、逐元素链合并与自动混合精度。下层内核由语法级 IR 生成源码，9 个内核族已接管生产路径，CUDA 与 HIP 复用同一批模板。产物按"源码、编译选项、架构、工具链版本"落盘缓存，换卡或升级 CUDA 后旧条目自然失效。运行期计划包括整图捕获与重放、捕获期显存复用、静态显存预算（从 IR 直接算峰值与复用倍数）与自动调优。

**训练系统。** 闭环包括参数容器、SGD 与 Adam、图内损失、数据加载、权重存档与优化器状态恢复（续训轨迹与未中断逐位一致）、学习率调度、全局范数裁剪、梯度累积与 EMA。并行覆盖 ZeRO-1/2/3（分片与整份逐位对拍）、FSDP 与 HSDP（组视图加副本组）、流水并行、张量并行（列与行切分，前向反向都有通信）与数据并行（主机态分桶反向、桶间线程并发）。专家并行有容量因子、丢弃与负载均衡、变长分发与合并、专家放置与副本、副本梯度同步与专家权重迁移。设备态把前向与反向捕获成两张图，参数与梯度常驻显存；ZeRO-3 设备版把分片与优化器都放到设备上并支持存档续训；HSDP 组内用 NCCL 子组通信，组间做副本梯度同步。

**生态与量化。** 前端支持 torch.export 子集、构图糖与动态执行；权重转换支持 Llama 与 Qwen2 结构，以及融合的 qkv、gate_up 拆分。GGUF 读取覆盖 F32、F16、Q4_0、Q5_0、Q5_1、Q8_0、Q8_1、Q2_K 到 Q8_K、TQ1_0、TQ2_0 与 IQ4_NL，写入覆盖 F32、F16 与其中多数量化类型。量化有 weight-only int8 与 W8A8（int8 输入、int32 累加，CUDA 走 dp4a、HIP 走标量乘加）、非对称零点、按组反量化、量化感知训练与 LSQ、fp8 权重读取与设备端转换。

最小用法如下：构图、验证、用参考后端执行，换后端只改装配。

```python
import numpy as np
from aetherflow import Graph, ReferenceBackend, f32, verify

g = Graph("add")
x = g.input("x", f32[2, 3])
y = g.input("y", f32[2, 3])
g.output(g.add(x, y), "sum")

assert not verify(g)
out = ReferenceBackend().execute(g, {
    "x": np.ones((2, 3), dtype=np.float32),
    "y": np.full((2, 3), 2.0, dtype=np.float32),
})["sum"]
```

## 6 实测

**环境。** NVIDIA 侧为 A800（sm_80，CUDA 12.4、cuBLAS、cuFFT、NCCL 2.32）、V100（sm_70）与 RTX 2080 Ti（sm_75）；AMD 侧为 RX 7650 GRE（gfx1100，ROCm 7.2）。主机 Python 3.10 与 3.14，numpy 1.26 到 2.2，cupy 14.2。测量口径：先预热再取中位数；设备态数字只在空闲卡上取；跨后端对照用同进程交替 A/B，避免"先跑完 A 再跑 B"的负载漂移。

**跨后端一致性。** 参考后端执行 193 项、CUDA 190 项、HIP 182 项，被拒绝的分别是 0、3、10 项，失败为 0；覆盖算子数分别是 125、124、121。被拒绝项全部来自能力声明，而不是运行时崩溃。

**单算子与图级性能。** 逐元素、归约、矩阵乘、注意力、卷积等内核与 cuBLAS、cuDNN 的逐项对照都记录在项目基准里。8 层"卷积、乘、加、激活"链经融合后每层 37 微秒，整链从 0.919 毫秒降到 0.185 毫秒，约 5 倍；Winograd 融合路径在 c8、c16、c24 上为 0.029 到 0.048 毫秒，是 cuDNN 9 的 0.45 到 0.75 倍。图重放在 HIP 上把 transformer 块从 5.90 毫秒降到 0.83 毫秒，在 A800 设备侧从 1.66 毫秒降到 0.40 毫秒。

**推理。** 设备态解码（24 层 Mamba，d_model 1024、词表 32000）：宿主态 81.2 毫秒每 token，设备态 8.2 毫秒每 token，约 9.89 倍；连续批处理在容量 1、2、4、8 下分别给出 9.2、8.4、7.9、7.4 倍加速。

**多卡通信。** 双 A800 的 PCIe Gen4 x16 链路上，all_reduce 为 18.1 到 21.4 GB/s，all_gather 为 18.8 到 21.8 GB/s，reduce_scatter 为 15.3 到 20.2 GB/s，点对点收发为 5.5 到 10.8 GB/s。拓扑显示两卡经 PCIe 主机桥连接、NVLink 全部未激活，所以这是 PCIe 数字而不是 NVLink 数字。主机态数据并行加 NCCL 加反向分桶重叠、ZeRO-3、HSDP 的 2+2 分组（每卡两进程）都已真机通过；设备态多卡暂不可用，原因见下节。

**量化与 GGUF。** 读写覆盖 K-quant、三值量化与 IQ4_NL 等类型；写入侧对无损类型逐位往返，量化类型以"误差不超过半个码点"为判据。写入结果尚未与 llama.cpp 的官方工具对拍，这是已知的验证缺口。

## 7 局限

**静态图的边界。** 本项目不做逐算子即时求值的 tape 形态；控制流由条件与循环节点在静态图内表达，但"边算边建图、张量带值回读"不在范围内。

**设备态多卡。** 在双 A800 上，设备态数据并行在非 0 设备上失败。最小复现把问题从"NCCL 调用"定位到捕获本身：在 device 1 上直接捕获一张无关小图也会报非法显存访问，而纯 cupy 的捕获正常，先逐节点执行一轮再捕获可以绕过。进一步用显存检查工具定位到某个逐元素内核读越界，但打印出的输入指针全部有效。当前状态是主机态多卡可用、设备态多卡不可用，本文不作相反宣称。

**真机覆盖。** NVIDIA 覆盖 sm_52、sm_70、sm_75 与 sm_80，AMD 覆盖两种 RDNA3 型号；跨编译器版本与更多厂商未覆盖。

**与主流框架的差距。** 无逐算子即时求值、无推理服务化、无 ONNX 导入、无预训练权重分发生态；设备态的集合通信重叠尚未闭环。

## 8 结论

AetherFlow 验证了一个判断：框架的可移植性可以建立在"语义 IR、参考语义、显式拒绝"之上，而不必绑定单一硬件生态。三后端的逐项一致、80 个算子的语义层、训练与推理闭环、量化与格式接口，都指向同一套契约。下一步是修复设备态在非 0 设备上的捕获缺陷，补齐 ONNX 导入与推理服务化，把 GGUF 写入与 llama.cpp 做工具级对拍，并在更多厂商硬件上重复一致性验证。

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
