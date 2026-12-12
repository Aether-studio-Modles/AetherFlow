# AetherFlow：一套语义 IR 与可插拔后端驱动的统一深度学习基础设施

## 摘要

这个项目做的事，说简单也简单：把"图"和"硬件"之间的接口定死，让换后端只是换插件。具体来说，一套语义 IR、一份用 numpy 写的参考语义、一组可插拔的后端契约。我给自己定了四条规矩：前后端之间只认 IR；每个算子都得有不依赖加速库的参考实现；每个节点标可移植性；没覆盖到的地方直接报错，不许悄悄降级。

现在仓库里有 80 个算子的语义 IR 和自动微分、三层 IR、CUDA 和 HIP 两个真机后端、一套训练和推理闭环（ZeRO-1/2/3、HSDP、专家并行、CUDA Graph 设备态），还有 GGUF 和 int8/fp8 的量化接口。跨后端一致性套件在 CUDA 和 HIP 上跑出 62 项执行、5 项按契约拒绝、0 项失败；测试 3199 个用例（CUDA 真机 2857、HIP 真机 2652）。双 A800 上集合通信 18–21 GB/s（PCIe Gen4 x16），主机态数据并行和 ZeRO-3 都能真机跑；设备态多卡还不行，下面会讲为什么。

## 1 我为什么动手

起因很直接：同一张图，在 PyTorch 里跑得好好的，想换到 AMD 或者别的卡上，要么重写算子，要么重做数值对齐，要么重新调优。换硬件这件事，成本高得不正常。

我后来想明白，问题不在算子数量。在契约。前端吐出什么、后端接住什么，中间没有一层稳定的、能验证的东西。优化路径绑死在具体硬件上；能力不够的时候，框架倾向于"先跑起来再说"，错误被推迟到数值结果里——这比直接报错难查多了。

所以我盯三个问题。第一，同一张图、同一份权重，换个后端插件，结果能不能逐位对上。第二，我的优化和融合有没有改变语义，跨后端结果一不一致。第三，能力没覆盖到的时候，能不能在构图或执行期明确报错。

这三点听起来不新鲜，但真按这个标准做，很多"能跑"的代码要重写。

## 2 别人做到哪了

PyTorch 的强项是 define-by-run 和 autograd，torch.export 给了导出口；JAX 用 jaxpr 当 IR、交给 XLA 编译。这两家都有"图 + 编译器"，但图和后端的契约由各自的生态定。

TVM、MLIR、XLA 解决的是编译和优化，不解决"跨厂商后端契约 + 参考语义真值"这件事。ZeRO、FSDP、Megatron-LM、GShard 解决显存、分片和并行，但它们都建立在 PyTorch 上面，吃的是框架给的 autograd 和通信原语。llama.cpp 和 GGUF、ONNX 解决的是部署格式和交换格式，不管训练期的跨后端一致性。

我的位置不在单个组件上。在契约：IR 是前后端唯一接口，参考语义是唯一真值，每个节点带可移植性标注，拒绝是显式语义。

## 3 四条规矩

第一条，前后端之间只有 IR。后端不能读前端对象；加一块新硬件只写插件，IR、verifier、前端、优化一行不改。

第二条，每个算子都有一份不依赖加速库的参考语义。numpy 写，慢没关系，它是跨后端对齐的唯一真值。

第三条，每个节点标可移植性。跨后端共享的优化路径只准碰可移植节点。

第四条，不静默降级。形状、精度、算子，能力声明没覆盖的，构图或执行期直接报错。

这几条约束最直接的后果是：写内核的时候会难受，因为所有"差不多就行"的捷径都被堵死了。

## 4 分层

```
前端        torch.export 子集 / 构图糖 / 动态执行
高层语义 IR  张量类型（含符号维）/ verifier / JSON 序列化与版本治理
中层优化 IR  死代码与 CSE / 简化 / 常量折叠 / 三条融合 / 逐元素链
下层内核     语法级 IR（表达式、语句、C 打印器、方言）→ NVRTC / hipRTC
后端插件     参考（numpy，唯一真值）/ CUDA / HIP
```

前端层是 torch.export 的子集、一层构图糖，外加动态执行（按形状建图，声明动态轴后一次构图多次重放）。高层语义 IR 管张量类型（带符号维）、verifier、序列化和版本治理。中层做死代码和公共子表达式消除、简化、常量折叠、三条融合、逐元素链合并。下层是语法级 IR，表达式、语句、C 打印器、方言，直接生成源码交给 NVRTC 或 hipRTC。最底下是后端插件，参考后端是唯一真值，CUDA 和 HIP 是两个真机后端。

插件契约分两层。必需面只有两个：能力声明、执行入口。可选契约是设备、设备管理器、代码生成、自动调优、显存管理、流和分配器。第三方包可以用 pip entry point 注册，装包即被发现；也支持 zip 硬件包，带清单校验和安全解压。

## 5 关键实现

代码按层组织，前端和后端之间只通过 IR 说话：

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

**语义 IR 和参考语义。** 类型系统带 dtype 和符号维，形状表达式支持推导和动态轴；dtype 覆盖 f16、bf16、f32、f64、两种 fp8、整数和复数。一个算子在表里声明四样东西：形状和类型推导、numpy 参考实现、可移植性标注、反向规则。现在 80 个算子，逐元素、归约、矩阵乘、卷积池化、注意力、归一化、状态空间模型、脉冲神经网络、复数 FFT、量化、专家路由都有。反向是在语义 IR 层展开的，生成一张能序列化、能执行的反向图，37 条反向规则挂在算子表上；二阶求导是对反向图再求一次；控制流用条件和循环节点跨图表达。脉冲网络的替代梯度、状态空间模型的伴随递推，走的都是同一套机制，没有开特例。

**验证和一致性。** verifier 做四类检查：版本（主版本不同直接拒）、结构（是不是 DAG、类型、形状）、可移植性、后端能力。一致性套件把同一批图在三后端各跑一遍逐项对拍，最近一轮 62 项执行、5 项按契约拒绝、0 项失败。被拒的都是能力声明里没有的形态，比如 CUDA 的排序和双精度激活、HIP 缺 rocFFT 的复数变换。逐位一致这件事靠测试锁：主机态和设备态、f16 混合精度（存 f16 累加 f32）、随机算子的跨后端复现。

**优化和运行期计划。** 中层有死代码和 CSE、常量折叠（只对可移植子图求值）、三条融合（softmax 吸收缩放、LayerNorm 吸收残差、SwiGLU 门控）、逐元素链合并。下层内核由语法级 IR 出源码，9 个内核族已经接管生产路径，CUDA 和 HIP 复用同一批模板。编出来的东西按"源码、编译选项、架构、工具链版本"落盘，换卡或升 CUDA 之后旧条目自然失效。运行期计划包含整图捕获重放、捕获期显存复用、从 IR 直接算的静态显存预算，以及自动调优。

**训练。** 参数容器、SGD 和 Adam、图内损失、数据加载、权重存档和优化器状态恢复（续训轨迹和没中断过逐位一致）、学习率调度、全局范数裁剪、梯度累积、EMA。并行这块：ZeRO-1/2/3（分片和整份逐位对拍）、FSDP 和 HSDP、流水并行、张量并行（列和行切分，前向反向都有通信）、数据并行（主机态分桶反向、桶间线程并发）。专家并行有容量因子、丢弃和负载均衡、变长分发合并、专家放置和副本、副本梯度同步、专家权重迁移。设备态是把前向和反向各捕获成一张图，参数和梯度常驻显存；ZeRO-3 的设备版把分片和优化器都放到设备上，支持存档续训；HSDP 组内用 `ncclCommSplit` 拆子组，组间做副本梯度同步。

**生态和量化。** 前端有 torch.export 子集、构图糖和动态执行；权重转换支持 Llama 和 Qwen2 结构，以及融合的 qkv、gate_up 拆分。GGUF 读取覆盖 F32、F16、Q4_0、Q5_0、Q5_1、Q8_0、Q8_1、Q2_K 到 Q8_K、TQ1_0、TQ2_0 和 IQ4_NL，写入覆盖 F32、F16 和其中多数量化类型。量化有 weight-only int8 和 W8A8（int8 输入、int32 累加，CUDA 走 dp4a、HIP 走标量乘加）、非对称零点、按组反量化、量化感知训练和 LSQ、fp8 权重读取和设备端转换。

最小用法就几行。构图、验证、拿参考后端跑，换后端只改装配：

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

**环境。** NVIDIA 这边：A800（sm_80，CUDA 12.4、cuBLAS、cuFFT、NCCL 2.32）、V100（sm_70）、RTX 2080 Ti（sm_75）。AMD 这边：RX 7650 GRE（gfx1100，ROCm 7.2）。主机是 Python 3.10 和 3.14，numpy 1.26 到 2.2，cupy 14.2。测量口径：先预热再取中位数；设备态数字只在空闲卡上取；跨后端对照用同进程交替 A/B，不搞"先跑完 A 再跑 B"，那套在共享机上漂移比 10% 还大。

**一致性。** 参考后端跑 193 项、CUDA 190 项、HIP 182 项，拒绝的分别是 0、3、10，失败 0；覆盖算子 125、124、121。被拒的全是能力声明的问题，没有一个是跑着跑着崩的。

**单算子和图级性能。** 逐元素、归约、矩阵乘、注意力、卷积这些，和 cuBLAS、cuDNN 的逐项对照都在项目基准里。8 层"卷积、乘、加、激活"的链融合之后每层 37 微秒，整链从 0.919 毫秒掉到 0.185 毫秒，约 5 倍；Winograd 融合路径在 c8、c16、c24 上是 0.029 到 0.048 毫秒，cuDNN 9 的 0.45 到 0.75 倍。图重放在 HIP 上把 transformer 块从 5.90 毫秒压到 0.83 毫秒，A800 设备侧从 1.66 到 0.40 毫秒。

**推理。** 设备态解码（24 层 Mamba，d_model 1024、词表 32000）：宿主态 81.2 毫秒每 token，设备态 8.2 毫秒，约 9.89 倍。连续批处理在容量 1、2、4、8 下分别是 9.2、8.4、7.9、7.4 倍。

**多卡。** 双 A800 的 PCIe Gen4 x16 链路上，all_reduce 18.1 到 21.4 GB/s，all_gather 18.8 到 21.8，reduce_scatter 15.3 到 20.2，点对点收发 5.5 到 10.8。拓扑显示两卡走 PCIe 主机桥、NVLink 全部没激活，所以这是 PCIe 数字，不是 NVLink。主机态数据并行加 NCCL 加反向分桶重叠、ZeRO-3、HSDP 的 2+2 分组（每卡两进程）都真机通过了；设备态多卡不行，原因在下一节。

**量化。** GGUF 读写覆盖 K-quant、三值量化、IQ4_NL 这些；无损类型逐位往返，量化类型按"误差不超过半个码点"判。写入结果还没和 llama.cpp 的官方工具对拍，这是我知道的缺口。

## 7 没做好的地方

**静态图的边界。** 不做逐算子即时求值的 tape。控制流用条件和循环节点在静态图里表达，但"边算边建图、张量带值回读"不在范围内。这不是疏忽，是取舍。

**设备态多卡。** 双 A800 上，设备态数据并行在非 0 显卡上会挂。我一开始以为是 NCCL 的问题，查到最后是捕获本身：在 device 1 上直接捕获一张无关小图就报非法显存访问，纯 cupy 的捕获却正常；先逐节点执行一轮再捕获，能绕过。再用显存检查工具，定位到某个逐元素内核读越界，可打印出来的输入指针全是有效的。到现在我还没修好，状态就是：主机态多卡能用，设备态多卡不能用。这篇文章不把没验证的东西写成能用。

**真机覆盖。** NVIDIA 只覆盖了 sm_52、sm_70、sm_75、sm_80，AMD 两种 RDNA3 型号。跨编译器版本、更多厂商都没覆盖。

**和主流框架的差距。** 没有逐算子即时求值，没有推理服务化，没有 ONNX 导入，没有预训练权重的分发生态；设备态的集合通信重叠也还没闭环。

## 8 接下来

这个项目想验证的判断其实就一句：可移植性可以建立在"语义 IR、参考语义、显式拒绝"上面，不用绑死一家硬件。

三后端逐项一致、80 个算子的语义层、训练和推理闭环、量化和格式接口，都是同一套契约撑起来的。接下来先修设备态在非 0 显卡上的捕获缺陷，再补 ONNX 导入和推理服务化，把 GGUF 写入和 llama.cpp 做工具级对拍，然后在更多厂商的卡上重复一致性验证。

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
