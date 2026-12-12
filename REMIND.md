# AetherFlow 发布说明

按版本记录**对外可见**的变化：能力面、兼容性、已知限制与升级注意事项。
设计规范、逐项验收与实现历史在 [DESIGN.md](DESIGN.md)，能力速览在 [README.md](README.md)。

当前版本：`v0.2.0`（API 主版本 `1`）

---

## v0.2.0

在 v0.1.0 的 IR / 后端 / 训练闭环上补出 **LLM 训练主线**，并给出三后端一致性表。
主线只做一条（不追 PyTorch 面宽）：小参数开源 LLM（Qwen2.5-0.5B）的
**从零预训练 → 全参 SFT → LoRA**，每一段都能在 CPU 缩小版与 V100 真机上独立跑通。

### 亮点

- **Llama / Qwen2 结构**：GQA、RoPE、SwiGLU、tied embedding 与 qkv bias 按
  HF `config.json` 推导；`llama_param_shapes` 是唯一形状事实来源。载入
  safetensors 后在 V100 上与 torch 逐项对拍（Qwen2.5-0.5B：max abs 8.9e-5 参考 /
  1.4e-4 CUDA，8/8 样本 top-1 一致）。
- **从零预训练**：小语料上跑若干步验证 loss 下降、梯度与优化器状态正确
  （V100 60 步 11.84 → 7.98）；不承诺训出可用模型，验收口径写在示例的退出码里。
- **全参 SFT**：指令对训练，`mask` 只覆盖回答段（V100 20 步回答段 3.60 → 0.40）。
- **LoRA**（5.361）：`LoraSpec(rank, alpha, targets)`，图上显式
  `y = xW + (xAB) · alpha/rank`，`B` 零初始化；冻结基座不靠算子标记，而是
  `Trainer(trainable=...)` 把反向 `wrt` 收窄到 adapter（与 ZeRO-3、分桶重叠互斥）。
  Qwen2.5-0.5B 上 rank8 / alpha16 / q、v：0.54M adapter（0.09%），回答段
  3.47 → 1.03，291 个基座参数逐位不变。adapter 存成 npz，未做合并回基座的导出。
- **跨卡一致性表**（5.362）：`run_conformance` 在参考 / CUDA / HIP 三后端各跑一遍
  （193 / 190 / 182 executed，0 failed；HIP 是本轮前的数字，新增 RoPE 用例后应为
  183）；顺带修掉 HIP 上 `topk` axis0 的 `DeviceArray.transpose` 缺失。
- **真实 HF 词表**（5.363）：`BpeTokenizer.from_pretrained("Qwen2.5-0.5B/")` 直接读
  `tokenizer.json` 与 `tokenizer_config.json`（eos / pad / `chat_template`）；
  `Sequence[Split, ByteLevel]` 的预分词按白名单映射到参数化扫描器（GPT-2 /
  Qwen2 / Llama-3 三条谱系），与 transformers 逐 id 对拍 36 条文本 0 差异；
  `apply_chat_template` 只渲染 ChatML，其它 Jinja 模板显式拒绝。
- **0.5B 一步的同机对照**（5.364，5.374 修正）：V100 上同一份权重、同一批 token、
  f32，Qwen2.5-0.5B（seq 128 / batch 1）一步 116.7 ms（8.57 step/s、1097 tok/s），
  torch eager 151.4 ms（6.61 step/s、846 tok/s）；损失 11.941039 两侧相对差 0，
  抽检参数最大绝对差 ≤1.7e-9，算的是同一件事。**吞吐快 1.30×**——GEMM 两边是
  同一批 cuBLAS 内核，收益来自图重放压掉 torch eager 的逐算子派发。
  更早一版在另一台 V100 上得到 226.4 对 128.8 ms（落后 1.76×），真因是进程加载了
  系统 CUDA 12.4 的 `libcublas`（f32 GEMM 走通用的 `magma_sgemmEx`）；现在优先加载
  pip wheel 的 12.6，走 `volta_sgemm`。两台实例的 torch 数字本身也不同，不能跨机相除。
- **一步耗时的内核分解**（5.375）：修复后用 nsys 采 4 步，kernel 合计 109.7 ms/步
  （计时 123.3 是插桩放大约 6.6 ms）。构成为 GEMM 53.9（46%）、逐元素/归约/搬运
  27.9（24%）、Adam 18.4（16%）、attention+softmax 9.1（8%）、框架侧约 7.0（6%）。
  搬运 4.3 ms 逐项定位到 q/k/v 布局转置、`repeat_kv` 扩头、ctx 回写、RoPE 反向的
  slice/concat 与 `lm_head` 分块拼接；单次拷贝 3.5 µs 里约 2.5 µs 是固定开销，
  改成 stride 视图的收益上限约 2 ms 且可能被非合并访存抵消，因此先不做。试过的
  `sum_to` reshape 简化在执行图里没有效果（转置已被 5.374 的折叠吃掉），已 revert。
- **SSM / SNN 瓶颈复核（5.376）**：两者的瓶颈不是一回事。SSM 是「节点少、
  张量巨大」——`(T,B,D,N)` 的 `exp(dt*A)`、`dt*B*x`、scan 输出与 `h*C` 全部
  物化，T=1024 / B=4 / D=1024 / N=16 时每层前向写 1.55 GB、6 个 256 MB 同形
  张量；已有的 chunked scan 解决递推串行（内核 2.4–3.1×），但 IR 层物化没动。
  SNN 是「张量小、节点多」——`_lif_layer` 每步一次 `[B,K]@[K,N]`，T=8 / L=3
  时 24 次小 GEMM，DESIGN 里的 42 ms 几乎全是派发与启动。本轮落地：`_lif_layer`
  先 `concat` 成 `(T·B,K)` 再做一次 GEMM（T=8 / L=3 时 matmul 24 → 3，省 21 次
  GEMM 启动）；再加 `lif_seq` 融合算子把 T 步膜电位收进一个内核（前向与展开
  逐位相等、梯度 1e-6 对拍，`spike` 节点降为 0）。`fused selective_scan` 也
  已落地（前向整段融合，节点 13 → 1）。两者已在 WSL + ROCm 7.2（DXG 直通）
  真机验证：3822 tests / OK，前向 4.4×、反向 1.1×（T=1024 档）；反向要提速
  还需一个用 atomic 归约的融合反向内核。事件 CSR 不再加码（小模型实测比稠密
  慢 15–55%）。顺带修掉 `spike` VJP 漏乘上游梯度的既有 bug 与 `GPU_OPS`
  漏声明（见 5.376 节）。
  后续（2026-12-04）补上 SSM 与 SNN 的融合反向：SSM 反向 332 → ~70 ms，
  SNN 反向 78 → 2.8 ms（节点 1054 → 72，`graph_mode="auto"` 实测），
  详见文末「融合反向」与「SNN 反向融合」两节。
- **两个融合**（5.365）：`masked_lm_loss_indexed(chunk_steps=...)` 按 T 分块算
  logsumexp，V=151936 时静态峰值 2374 → 1187 MiB，损失逐位不变；`rotate_half`
  的 7 个节点合成单个 `rope(x, cos, sin)`，单层 `(1,14,128,64)` 的静态中间值
  1.31 → 0.44 MiB，`cos` / `sin` 必须恰好等于 `x.shape[-2:]`。
- **HF 导出**（5.366）：`save_safetensors` 自己写容器（头 8 字节对齐、数据区偏移
  连续、`memoryview` 直写、临时文件 + `os.replace` 原子替换、失败不留半份），
  `save_pretrained` 输出 `config.json` + `model.safetensors` + tokenizer 白名单。
  V100 上 Qwen2.5-0.5B 的 290 个张量与官方文件**逐位相同**（bf16 → f32 无损展宽），
  `transformers` 加载零 missing / unexpected、参数量 494,032,768（tied），
  logits 最大绝对差 8.96e-5（相对 ~4.4e-6）。tied 按 `lm_head == embed.T` 数值判定，
  `attention_bias` 取 `spec.qkv_bias`；`lora=` 在导出副本上合并、不动参数容器，
  `merge_lora_inplace` 原地合并并把 `lora_b` 清零（重复调用幂等）。
- **数据管道与训练日志**（5.367）：`open_token_stream` 只映射不读整份（`.npy` 用
  `mmap_mode="r"`，裸二进制按后缀定 dtype，`.bin` 必须显式指定）；打包按 `seq + 1`
  跨文档拼接，eos 插在文档之间，尾部不足一块时可选丢弃或 pad 补齐；
  `PackedTokenDataset` 切块后仍是 memmap 视图，洗牌按 `seed + epoch` 重新置换，
  续训存档在配置或并行度变化时拒绝而不是错位续跑；`TrainingMonitor` 用 0 起全局
  步号回调，输出 EMA / 步耗时 / token 吞吐 / ETA 并逐条 append JSONL。
  34 个用例（假时钟断言算出来的吞吐与 EMA，不等真时间）。
- **内核编译缓存与分发**（5.368）：NVRTC / hipRTC 的产物按「源码 + 编译选项 +
  架构 + 工具链版本」落盘（`~/.cache/aetherflow/kernels`，`AETHERFLOW_KERNEL_CACHE`
  开关、`AETHERFLOW_KERNEL_CACHE_DIR` 改目录），第二次启动不再编译；文件带
  magic + sha256 自校验、`os.replace` 原子写、256 MiB 按 mtime 裁剪，损坏或不可写
  一律退回现场编译。CUDA 侧改为显式 `compile_using_nvrtc` + `Module.load`
  （即 `cuModuleLoadData`）。29 个用例。V100 实测：同一张图两个进程，清空缓存后
  0.472 s → 0.213 s；第二次把 `compile_using_nvrtc` 换成抛异常的替身仍跑通，
  输出逐位相同（3 个内核、40 KB）。PyPI 分发名是 **`aetherflow-ai`**
  （`aetherflow` 已被无关项目占用），`import aetherflow` 不变；
  `python -m build` 产出的 sdist / wheel 已在干净 venv 里装过并跑通冒烟。
- **弹性重试与换卡数续训**（5.369）：`NcclComm(retries=, on_retry=)` 在
  `ncclRemoteError` / `ncclSystemError` 上做「快照 → `ncclCommAbort` → 用
  unique id 重建 → 还原缓冲 → 重放」，默认关闭、`retries > 0` 必须给回调；
  其余错误码不重试（重放只会再抛一次）。`resume_shard(paths, rank=, world_size=,
  params=)` 不落盘地把 N 份分片重划给新 world，三个 Rank 各加 `load_state()`；
  按名布局（ZeRO-1/2）必须给 `params=`，按元素布局（ZeRO-3）自带 `plan`。
  17 个用例（10 个重试面 + 三种换卡数续训与四类拒绝）。
- **长上下文 RoPE 缩放**（5.370）：`RopeScaling(kind=linear|dynamic|yarn|llama3)`
  只换 `inv_freq` 一张表，图、反向与三个后端不变。四种口径按 transformers 4.46
  逐项对拍（V100 worst rel 2.2e-7）；dynamic 窗口内逐位不变、超窗才变；
  yarn 的注意力温度默认 `0.1*log(factor)+1`，在主机侧折进 cos/sin。
  `longrope` 需要逐维短/长因子表，显式拒绝。`save_pretrained` 会写回
  `rope_scaling` 与 `max_position_embeddings`，否则外部加载按原窗口建表、
  长上下文静默失效。
- **fp8 QAT（5.371）**：`fake_quantize_fp8` / `fake_quantize_fp8_lsq` 只做
  QDQ 模拟——前向逐位等于 `dequantize_fp8(quantize_fp8(x, scale, kind), scale)`，
  GEMM 仍跑 f32，**不是** fp8 tensor core。`kind` 为 `e4m3`（±448）/ `e5m2`
  （±57344），IR 里的 f8 张量是 f32 载体（下游算术要显式 `cast` 回 f32）。
  反向：STE 版 `dx=g`（饱和区也直通），LSQ 版 `dx = g * [未饱和]`、
  `ds = sum(g*(v̂-v))`，`v̂` 用 `cast→f8→f32` 求（fp8 格点不是整数，不能用
  `round`）。设备端不新增内核：`div → clamp → cast → mul` 组合，与图上显式
  串联逐位相同。`build_fp8_qdq_linear(..., learn_scale=, kind=)` 是构图入口。
  conformance 新增 3 条用例，V100 上 `err=0`（全量 193 executed / 3 refused /
  0 failed，用例 196）；`learn_scale=True` 的 4→3 小图前向差 3.6e-7、梯度
  worst 9.5e-7（GEMM 累加顺序，QDQ 逐位一致）。
- **3D 并行组合验证（5.372）**：DP=2 × PP=2 的两份副本各跑一条两段流水，
  每步后参数平均，与单卡全批 SGD 一致（`micro=1/2`，`rtol=1e-5`）；TP 段 +
  dense 段与两段 dense 的前向一致。**限制**：参数平均只对 SGD 等线性更新等价
  于梯度平均（Adam 必须 allreduce 梯度）；`PipelineTrainer` 缓存 `_params_on`，
  外部改 store 后要重建；TP 只有前向（分片梯度的 allreduce 没接），PP 每段
  独占一张卡，`Parallel3D` 一类不存在——真三维需要多进程与 2D/3D 通信组。
- **测试基线**：本地 3800 / 464 跳过 OK（新增 4 个 3D 组合用例）；RoPE 缩放与
  fp8 QAT 的 conformance 在 V100 上跑过；V100 3683 / 81 跳过是 P0-7 那轮的
  数字，WSL HIP 3659 / 468 跳过更早，其余改动未在真机上复跑；ruff 通过。

### 已知限制

- LoRA 的 adapter 仍以 npz 存档（键 = IR 参数名）；合并回基座走
  `merge_lora_inplace` + `save_pretrained`，这条链只有缩小版的数值验收，
  真实权重的 adapter 导出尚未跑过。
- RoPE 缩放的表在构图时算一次：`build_llama` 以 `spec.seq` 作为 dynamic 的
  长度口径，换长度要重新构图（`llama_inv_freq(spec, seq=...)` 是自行算表的
  入口）；`longrope` 显式拒绝，长上下文的另一条路（context parallel）未做。
- 导出的权重是 f32（1.88 GB）；numpy 没有 bf16 / fp8 标量类型，写侧显式拒绝
  这两种，不做静默截断。
- fp8 训练只是 QDQ 模拟：GEMM 在 f32 里跑，没有 fp8 tensor core、没有
  `e8m0` 块缩放（MXFP8）与 Hopper 转置格式；`fake_quantize_fp8` 的 f8 张量
  是 f32 载体，参与其它算术前必须显式 `cast` 回 f32。
- 没有真正的 3D 并行：DP × PP 只验证了"两副本各跑流水 + 参数平均"的语义，
  TP × PP 只验证了前向；TP 无反向、PP 每段独占一卡、DP 与 TP 的分片名字空间
  未对齐。组合训练请按 `test_parallel_3d.py` 的边界使用，别指望 `Parallel3D`。
- **不做 context parallel（5.373）**：缺 all-to-all / send-recv、IR 里的跨卡
  online softmax 累积状态、以及反向环与通信重叠；"只切块不跨卡"不降显存峰值。
  长上下文目前靠 RoPE 缩放 + 分块 fused attention + 梯度检查点。
- tied 权重默认仍是"加载时复制一份转置"（`build_llama(..., tie_weights=False)`），
  参数计数 630.2M 高于官方 494M；需要语义正确的 tied 训练时显式传
  `tie_weights=True`（输出头复用 `embed.T`，参数 494.0M、只有一份梯度，
  代价是前向多一次转置）。
- `sort` 没有设备内核；HIP 没有 rocFFT 绑定，FFT 在 HIP 上按契约拒绝（7 条）。
- 内核缓存在 V100 上验证过 CUDA 侧（命中不调 NVRTC、输出逐位相同）；HIP 侧走同一
  套代码，但没有 AMD 机器，未在真机上复验。
- PyPI 分发名是 `aetherflow-ai`（`aetherflow` 被无关项目占用）；发布前需在 PyPI
  为该分发名配置 trusted publisher，否则 `v*` tag 的 `publish` 作业会被拒绝。
- NCCL 的重试路径只有假设备（假库 + 脚本化状态码）验收，**没有多机 / 多卡故障
  注入**：真实的节点掉线与超时未在硬件上复现。重试本身也不处理"调用根本不返回"，
  那种情形要靠进程级看门狗重启并从 checkpoint 续训。

---

## v0.1.0

首个可用版本。一条闭环打通：静态图（或 torch.export 子集）→ 语义 IR → 中层优化 →
可插拔后端（参考 / CUDA / HIP）→ 训练（反向、优化器、分布式）→ 推理（会话、前缀缓存、
连续批处理）。核心命题"一套 IR 落到不同硬件"已在 NVIDIA `sm_70` 与 AMD `gfx1100`
上逐项对齐。

### 亮点

- **一份语义 IR，多个硬件后端**：120 个 IR 算子，CUDA 承接 119 个（含 cuFFT 的
  `fft` / `rfft`）、HIP 承接 117 个；
  新增硬件只需写插件，不改 IR、verifier、前端与优化。
- **一份参考语义**：每个算子都有不依赖加速库的 numpy 定义，是跨后端对齐的唯一真值；
  `conformance` 套件按算子逐项比对，支持不了的地方显式失败，不静默降级。
- **算子面补齐**（5.349 / 5.350）：`sort` / `argmin` / `cumprod` / `flip` / `roll` /
  `logsumexp` 与 `atan2` / `remainder` / `repeat_interleave` 进 IR；除 `sort` 外
  都有设备内核，`sort` 设备端刻意不承接（排序要 bitonic 或库内核，不写 O(n²)
  凑合实现）。`cumprod` / `flip` / `roll` / `logsumexp` / `atan2` / `remainder` /
  `repeat_interleave` 有 VJP，`sort` / `argmin` 不注册——`backward` 遇到它们报
  `NoGradientError`，不静默给零。`argmin` 输出 i32、并列取首个；`logsumexp` 在
  f32 里稳定化求值，±1000 量级不溢出。`remainder` 是 floor 语义，设备侧走自加的
  `af_rem`——`fmodf` 是截断取余，异号时符号会错；`repeat_interleave` 复用扁平
  搬运，反向是 reshape + 归约（不新增反向内核）。
- **循环级 IR**（5.332）：`LoopIR` 把 `WhileLoop` 收敛成"单图条件 + 单图体 +
  carried"的规范形态，`split_invariants` 把每轮重算但不变的纯计算搬进
  preheader（`LoopSplit`），数值与原循环逐位相同；带 RNG / STATE / IO 的节点
  与依赖 carried 的节点留在体内。支持 JSON 往返，嵌套控制区域显式拒绝。
- **调优接进执行路径**（5.333）：`SchedulePolicy` 按 `backend + device + op +
  形状签名` 查配置库，命中后覆盖逐元素 / 归约的 block 与 conv2d 的
  tile/roc/cb。优先级是"显式 `set_tuning` → 构造参数 → 库 → 自动"；未命中
  统计可查，库里的坏值（如非 2 的幂的 block）当场报错而不是静默回退。
- **自动微分**：69 条 VJP 规则，反向图是普通可序列化图；支持二阶导、激活重算、反向图裁剪。
- **训练**：MLP / CNN / RNN / Transformer / Mamba / SNN 构件；数据并行
  （5.331 起 NCCL / RCCL 可加载时**默认设备侧归约**：单进程多卡自动
  `ncclCommInitAll`、每进程一卡自动 `ncclCommInitRank`；库缺失或显式
  `collective="host"` 才经主机中转）、
  ZeRO-1/2/3、GPipe 与 1F1B 流水、张量并行（仅前向）。
- **推理**：跨请求图缓存与权重驻留、前缀缓存、批量解码、束搜索、连续批处理；
  **分块预填充**（`ServingEngine(chunked_prefill=True)`：长 prompt 拆到多个解码步
  推进，已就绪的请求照常出 token；构图块与每步推进量都是 `chunk_size`，5.344；
  与 `device_state=True` 不组合，显式拒绝）；
  **设备态解码**（`LMRunner(device_state=True)` / `ServingEngine(device_state=True)`）：
  decode 图捕获一次、状态常驻显存、每步只把 logits 取回主机（DESIGN 5.279～5.281；
  空闲 A800 24 层 81.2 → 8.2 ms/token，连续批处理 `capacity=8` 时 66.1 → 491.6 tok/s）；
  分页 KV cache（含换出 / 换入、LRU 调度与共享前缀 `fork` / 写时复制，以及
  token→token 的贪心生成闭环 `PagedGenerator` 与自动前缀缓存，5.310 / 5.335；
  跨进程 / 落盘前缀缓存 `DiskPrefixCache`，5.337/5.339；5.353 起池内 K/V 可
  int8 存储——`quantize="i8"`，逐 token 逐头对称量化 + f32 scale，换出副本同存
  int8，解码图经 `dequantize_i8_group` 读回）
  与贪心投机
  解码（组件级，见"已知限制"）；OpenAI 兼容 HTTP 子集（`aetherflow.serve`：
  `/v1/completions`、`/v1/chat/completions`、SSE 流式）。
- **文本入口三件套**：ByteLevel BPE（`BpeTokenizer`）、WordPiece
  （`WordPieceTokenizer`）、Unigram（`UnigramTokenizer`，5.347：Viterbi 切分、
  `byte_fallback` / `fuse_unk`、`Metaspace` 预分词、SentencePiece 的
  `precompiled_charsmap` 双数组改写），都直接读 HF 的 `tokenizer.json` /
  `vocab.txt`、不引 `tokenizers`；不认识的组件显式拒绝，不给近似实现。
- **调优与可观测**：与后端无关的参数空间与搜索、conv / 逐元素 / 归约的调优旋钮、
  roofline 式成本模型（用于排序，不做性能预测）、Chrome Trace 导出。
- **量化与布局**：weight-only int8（权重驻留 1 字节，计算仍在 f32）与 W8A8
  （`linear_i8a8`：int32 累加后乘两个 scale，CUDA 走 `__dp4a`、HIP 标量乘加，
  V100 真机与参考逐位相等）；QAT 的假量化算子 `fake_quantize_i8`（f32 进出，
  前向等同量化-反量化，反向是直通估计器，5.311）与可学步长的 LSQ 版本
  `fake_quantize_i8_lsq`（前向逐位相同，反向按非饱和区直通并给 scale 梯度，
  5.312）；非对称零点的主机侧语义（`quantize_i8_zp` / `dequantize_i8_zp` /
  `linear_i8_zp` / `linear_i8a8_zp`，值域扩到含 0、W8A8 的 int32 上界收到
  `K*255*255`，5.315；量化 / 反量化两个设备内核见 5.322，`linear_i8_zp` /
  `linear_i8a8_zp` 两个融合线性层的设备内核见 5.323）与逐组 weight-only 反量化
  （`dequantize_i8_group` / `dequantize_i8_group_zp`：组大小由 `K / K_g` 推出，
  不另设 attr，5.317；设备内核 5.321，同一份源码供 NVRTC / hipRTC，只做反量化、
  不融合 GEMM，V100 上 conformance 逐位相同）；fp8（e4m3 / e5m2）的参考语义与单字节位模式
  编解码（`cast(dtype="f8e4m3")` / `pack_fp8` / `unpack_fp8`，e4m3 无 inf 并
  饱和到 ±448，e5m2 溢出到 inf，5.318），设备端 `cast` 已有量化内核（5.325，
  载体仍是 f32、不省带宽），写侧有带 scale 的量化（5.326：
  `quantize_weight_fp8` 逐输出通道 / `per_tensor=True` 对齐 HF 的
  `weight_scale`，`quantize_activation_fp8` 逐 token），线性层有
  `linear_fp8`（weight-only）与 `linear_fp8a8`（W8A8）（5.327：反量化后走
  既有 f32 GEMM、累加在浮点里，不承诺 fp8 tensor core），以及把 fp8 真正
  存成 1 字节的 `pack_fp8` / `unpack_fp8`（IR 用 i8 位模式承载）与融合内核
  `linear_fp8_packed`（5.328：权重 1 字节驻留、设备端解码后乘 scale 累加，
  读带宽降到 f32 载体的 1/4，但不省算力；主机侧入口
  `FP8Weight.pack()` / `load_fp8_linear(packed=True)`），逐组 scale 的
  `dequantize_fp8_group` / `linear_fp8_group`（`(K/G, N)` 组 scale，组数由
  形状推出；反量化输出 f32，不走 f8 载体，避免节点边界把乘过 scale 的值
  二次舍入回格点）与两端都打包的 W8A8 `linear_fp8a8_packed`（激活与权重
  各 1 字节、专用内核寄存器解码、f32 累加，5.342），主机侧入口
  `quantize_weight_fp8_group`；其它算子遇到 fp8 仍显式拒绝；没有 fp8
  tensor core，收益是读带宽不是算力；
  NHWC 布局传播 pass 与后端布局声明（设备端自 5.334 起原生承接 conv2d 分块直算
  与 maxpool2d / avgpool2d 前向）。
- **权重入口**：自带 `safetensors` 解析（不引第三方依赖，运行期仍只有 numpy），
  支持按需读取单张量与分片目录合并、bf16 无损展宽为 f32、fp8（e4m3 / e5m2）
  按位模式解码成 f32 载体（5.318 / 5.319）；
  `load_into_store` 把外部张量装进参数容器——名字映射、PyTorch `nn.Linear` 布局
  转置、有损 dtype 转换都要显式声明，先全量校验再原地写，失败不留半装状态
  （5.313）；`load_quantized_linear` / `QuantizedWeight` 读量化权重——int8 强制、
  scale 与零点的形状 / 值域 / 正值校验、逐通道与逐组、metadata 自描述
  （`quantization` / `quantization.group_size`）与张量一致（5.317）；
  `load_fp8_linear` / `FP8Weight` 读 fp8 量化权重——载荷每个值必须真的落在
  fp8 格点上（未量化的 f32 与 f8 载体同型，只能按值判定）、格式由文件 dtype
  推出、显式 kind 不许与文件矛盾、支持 `input_scale` 标量与 `(K/G, N)` 逐组
  scale（5.326）；`packed=True` 读 1 字节位模式（F8 / I8 / U8，I8 / U8 需显式
  kind，字节走 `SafeTensorsFile.raw` 不经解码再编码以免 NaN 多码归一化），
  `FP8Weight.pack()` 返回幂等的 1 字节副本且 `dequantize()` 数值不变（5.328）。
  GGUF（llama.cpp 系）走 `read_gguf`：v2/v3 容器、mmap 按需解码，F32 / F16 /
  BF16 / F64 / 四种整数，以及 Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q8_1 / Q2_K /
  Q3_K / Q4_K / Q5_K / Q6_K / Q8_K 量化块解成 f32；IQ / TQ 系与 v1 头显式拒绝
  （5.348）。
- **文本入口**：`BpeTokenizer` 读 HF `tokenizer.json` 的 ByteLevel BPE 谱系
  （GPT-2 / Qwen2 / Qwen3），不引 `tokenizers`；支持 merges 两种写法、added /
  special token 整体匹配、NFC 系 normalizer、`use_regex` / `add_prefix_space`；
  解码先把连续字节拼回再解 UTF-8。WordPiece 走独立的 `WordPieceTokenizer`：读
  BERT 系的 `vocab.txt`（行号即 id）与 `model.type == "WordPiece"` 的
  `tokenizer.json`，BasicTokenizer + 贪心最长匹配、`##` 续接、`[UNK]` 回退、
  `[PAD]` / `[SEP]` 推断（5.345）。Unigram 走独立的 `UnigramTokenizer`：读 T5 系的
  `tokenizer.json`，Viterbi 求整句总分最大的切分、`byte_fallback` 把未知字符拆成
  `<0xXX>`、`fuse_unk`、`Metaspace` 预分词，以及 SentencePiece 的
  `precompiled_charsmap`（4 字节长度 + darts-clone 双数组做最长匹配改写）；added
  token 先整体匹配再进 Viterbi（5.347）。SentencePiece 的 `.model` 二进制与
  Llama-3 的 `Split` 预分词显式拒绝——近似实现产出的 id 每个都合法，但不是训练时
  那串（5.314）。

### 安装

```bash
pip install -e .              # 运行时只依赖 numpy
pip install -e ".[frontend]"  # 额外安装 torch，用于 torch.export 前端
```

CUDA 后端需要 `cupy-cuda12x`；HIP 后端需要 ROCm 与自带的 `hip.runtime`。
参考后端只需 numpy，任何平台可用。

### 环境要求

| 项 | 要求 |
|---|---|
| Python | ≥ 3.10（本版测试在 3.14 上跑） |
| numpy | ≥ 1.24 |
| torch（可选） | 前端适配器声明区间 2.9–2.13，本版仅在 2.13.0 上验证；区间内未验证版本不承诺回归覆盖，越界显式抛 `UnsupportedTorchVersion` |
| CUDA 后端 | CUDA 12.x + 驱动 550+（2×V100 `sm_70` 上验证）；cuFFT 提供 `fft` / `rfft` |
| CUDA 实测机 | A800-SXM4-40GB、驱动 550.127、CUDA 12.4、`cupy-cuda12x` 14.2（Ubuntu 22.04 / Python 3.10）。系统没装 CUDA toolkit，cuBLAS / cuDNN 由 miniconda 的 `nvidia/{cublas,cudnn}/lib` 提供，跑卷积必须把这两条加进 `LD_LIBRARY_PATH`；对照 cuDNN 再加 `NVIDIA_TF32_OVERRIDE=0` |
| HIP 后端 | ROCm 7.2（RX 7650 GRE `gfx1100` / `gfx1102`，WSL + DXG 直通上验证）。WSL 内必须 `export HSA_ENABLE_DXG_DETECTION=1`，否则 `hsa_init` 失败、`hipGetDeviceCount` 返回 0 |

### 快速上手

```python
import numpy as np
from aetherflow import Graph, ReferenceBackend, f32, get_backend, verify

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

换后端只改装配：`get_backend()` 自动挑可用后端，或用 `AETHERFLOW_BACKEND=hip`
显式指定；图与权重不用改。

```bash
python demo_transformer_block.py
python verify_cuda.py                        # 有 NVIDIA 卡时验证 CUDA 后端
python -m benchmarks.run --backend ref        # 性能基准（另有 hip / cuda）
python -m benchmarks.framework_compare --device cuda  # 与 torch eager / compile 同机对照（整图，5.316）
```

### 已验证的配置

| 后端 | 环境 | 用例 |
|---|---|---|
| 参考 | Windows / Python 3.14 | 3576 个用例，464 跳过，全绿 |
| HIP | WSL + ROCm 7.2 / RX 7650 GRE（`gfx1102`） | 本轮复跑 `test_hip_backend` 72 条、`test_device_control` + `test_lm_device_state` 44 条，全绿 |
| CUDA | Ubuntu 22.04 / A800-SXM4-40GB（`sm_80`）/ CUDA 12.4 / 驱动 550 | 2857 个用例、80 跳过；123 条前端 error 是该机 torch 2.5.1 不在兼容矩阵内（按设计显式拒绝），CUDA 组含新增用例全过 |
| CUDA | Tesla V100-SXM2-32GB（`sm_70`）/ 驱动 550.127.05 / Ubuntu 22.04 / python3.10.12 + cupy 14.2.0 | `python3 verify_cuda.py` → `177 executed / 3 refused / 0 failed`、`coverage 119/119`（5.350 复跑：`atan2` / `remainder` / `repeat_interleave` 各 1 主用例 + 4 条边界，err 均 ≤2.4e-07；5.349 的 `cumprod` / `flip` / `roll` / `argmin` / `logsumexp` 九条仍 err=0.0；3 条 refused 是两条 `sort`——设备端按设计不承接——与既有的 `f64_input_relu`）；全量 `3562 个用例 / 178 跳过 / OK`、95 秒。历史备注：`matmul_partial_batch` 的 4.8e-07 来自 f32 GEMM 累加顺序 |

```bash
# 本地全量
python -m unittest discover -s tests -t .

# WSL + HIP 全量（WSL 内已装 ROCm，且用 ROCm 环境的 Python）
HSA_ENABLE_DXG_DETECTION=1 python -m unittest discover -s tests -t .
```

本地建议用带 torch 2.13 的解释器；3.10 环境的 torch 2.4.1 在兼容矩阵之外，
前端用例会被按设计拦下（不是代码缺陷）。

### 已知限制

- **分布式**：NCCL / RCCL 绑定已接进数据并行默认路径（5.331）。单进程多卡
  `DataParallelTrainer(collective="auto")` 在库可加载时自动
  `nccl_device_collective(backend, devices)`（`ncclCommInitAll` + 每卡原地
  AllReduce）；每进程一卡的 `DistributedDataParallel.from_env` 在设备态默认
  `NcclDeviceCollective.from_env()`（rank 0 经 `AF_MASTER_ADDR` /
  `AF_MASTER_PORT` 分发 uid，其余 rank `ncclCommInitRank`）。库缺失时显式抛
  `DeviceCollectiveUnavailable`（不静默降级），显式 `device=False` 或
  `collective="host"` 才走主机中转。`overlap` 声明的是设备态重叠，仍恒为 `False`
  （设备态强制 `bucket_bytes=0` / `threads=1`）；主机态的桶间并发是
  `DistributedDataParallel(overlap=True)` 的独立开关（5.302），5.338 已把这两件事
  在文档与 reason 文本里分开。真机只到 `world=1`（RCCL 与 CUDA 各一条），
  多卡数值与 uid 分发用例已写但当前没有多卡机器、未执行。ZeRO-1/2/3 与流水
  部分参见 DESIGN §7。
- **张量并行**：只有前向（列 / 行并行 + attention 头切分）。行并行返回**部分和**，
  需调用方归约；反向通信与优化器分片未接。
- **量化**：weight-only int8（权重驻留 1 字节，GEMM 仍走 f32 反量化）与 W8A8
  （`linear_i8a8` + `quantize_activation`：int8 激活 × int8 权重先在 int32 里
  累加，再乘激活 / 权重两个 scale）。CUDA / HIP **已有设备内核**（CUDA 走
  `__dp4a`，HIP 走标量乘加，V100 真机与参考逐位相等，5.309）；但它不是 int8
  tensor core（没有 IMMA / wmma 分块），**不要期待"int8 算得更快"的结论**；
  QAT 到假量化算子（`fake_quantize_i8`，5.311）与 LSQ 的可学步长版本
  （`fake_quantize_i8_lsq`，5.312）——后者要求 scale 作为图输入才能收到梯度，
  没有 W8A8 的 QAT 构建器，也没把假量化自动接进训练器；fp8 有参考语义、
  写入 / 读取入口与设备端 `cast`（e4m3 / e5m2，5.318 / 5.319 / 5.325 /
  5.326：带 scale 的逐通道权重与逐 token 激活量化、`FP8Weight` 容器要求载荷
  值真的在格点上；设备上 `cast` / `linear_fp8` / `linear_fp8a8` 的载体仍是
  f32、只把值落到格式格点、不省带宽），
  `linear_fp8` / `linear_fp8a8` 已有 IR 与设备实现（5.327：反量化走
  `mul`、GEMM 复用 sgemm，不承诺 tensor core）；要真正省驻留 / 读带宽就走
  5.328 的 `pack_fp8` / `unpack_fp8` + `linear_fp8_packed`（1 字节权重、
  设备端解码，但算力与 f32 GEMM 持平，且只接逐张量 / 逐通道 scale、没有
  反向），其它算子遇到 fp8 仍显式拒绝，也没有 fp8 tensor core 与逐块 scale；
  W8A8 也尚无反向（bias 除外）。非对称零点的量化 / 反量化与融合线性层都已有
  设备内核（5.322 / 5.323，V100 上 conformance 通过），但 `linear_i8a8_zp`
  走标量乘加、没用 dp4a / IMMA，也**不融合 epilogue**（int32 累加后仍物化一份
  f32 输出）；逐组反量化已有设备内核（5.321），`linear_i8_group` 由它与
  GEMM 组合（5.329，bias 在 epilogue），但反量化仍要物化一份 f32 权重、
  不融合进 GEMM；没有主机侧的逐组量化 helper（写侧由导出器负责）。
- **布局**：NHWC 传播 pass 已交付；设备端自 5.334 起有原生 NHWC 内核——conv2d
  只走分块直算（f32、groups=1），maxpool2d / avgpool2d 只覆盖前向。im2col /
  隐式 / Winograd / 分组 / cuDNN 遇到 `layout="nhwc"` 在入口显式报错；
  池化反向与取值位置（`maxpool2d_indices`）没有 layout 属性，训练图仍是 NCHW
  （NHWC 无反向规则）。配置库的 conv2d 签名在 NHWC 下多一个 `layout` 字段，
  NCHW 保持旧签名。
- **国产卡**：以 zip 硬件包接入（与 novac 同层），不改框架核心。天数（Iluvatar
  CoreX）与沐曦（MetaX C500）两个包已在各自仓库的真机跑通并实测，但它们不在
  本仓发布、也不在本仓 CI 里；主仓只验收契约（能装、能识别、无厂商库时
  `BackendUnavailableError`、清单摘要失配即拒绝），主仓自身没有国产卡
  conformance 结果（DESIGN 5.336）。
- **循环级 IR**（5.332）：`LoopIR` / `LoopSplit` 只接受单图体，嵌套控制区域
  显式抛 `LoopIRError`；只做循环不变量外提，不做循环融合 / 分块 / 软件流水，
  也未接进 schedule 搜索或编译流水线。条件图不参与外提（每轮必须求值）；
  外提判据只有"是否依赖状态 + 是否纯"，没有成本模型，极小的不变计算可能
  不如留在体内。
- **配置库的执行期命中面很窄**（5.333）：只接了逐元素 / 归约 block 与
  conv2d 分块核三个旋钮；im2col / implicit GEMM / Winograd / matmul 的选型
  仍走启发式。没测过的形状照旧走自动，不做在线探索；库被改写要重新
  `set_schedule`，不做热更新。block 签名不含 dtype（线程铺法与元素类型无关），
  离线写库必须用同一个 `block_signature`。
- **设备端控制流**：`DeviceWhileLoop` / `DeviceConditional` 把条件、分支各捕获一次、
  状态与输出常驻显存，但每次判定仍要读一次谓词；实测**不比宿主路径快**，交付的是
  执行形态而非加速。没有 device-side 真分支，`Conditional` / `WhileLoop` 的判定
  本身仍回主机（DESIGN 5.245 / 5.277）。**解码的"分支"接不进去**：判定输入是主机
  采样出的 token、每步还要写回 `ids`，设备端循环的"条件→体"之间没有主机回调位
  （DESIGN 5.278，负结果）；**但 decode 的状态已经常驻**：
  `LMRunner(device_state=True)` / `ServingEngine(device_state=True)` 捕获一次
  `steps=1` 的 decode 图，状态每步 D2D、只回传 logits 块（5.279～5.281；
  空闲 A800 24 层 81.2 → 8.2 ms/token，RX 7650 GRE 8～24 层 7.2～7.9×）。它要求
  `resident=True` 与静态形状（换 batch 重建计划），prefill 与首步仍各回传/上传
  一次状态；束搜索的状态重排已并进 decode 图（5.282 / 5.283：状态输入是
  `embedding(上一状态, parents)`，每步一次 replay；A800 同机同口径
  `num_beams=1/2/4` 各快 5.5% / 4.2% / 4.5%），投机解码仍走宿主路径。
- **算子面**：`sort` 只给值、不给下标，也没有 `stable` 参数，设备端不承接
  （构图期报 `BackendCapabilityError`）；`argmin` / `flip` / `roll` / `cumprod` /
  `repeat_interleave` 都是单轴，空轴显式拒绝，全归约请先 reshape；`roll` 的
  `shift` 只能是构图期常量，`repeat_interleave` 的 `repeats` 必须是正标量
  （张量形式不支持）。`remainder` 是 floor 语义（符号跟除数），除数为 0 返回
  NaN；`atan2` 只接同 dtype 浮点，四象限由 `atan2f` 保证。5.349 / 5.350 的 8 个
  设备内核在 V100 上数值等价（`verify_cuda.py` 177 executed / 3 refused /
  0 failed，新用例 err 全为 0），但没有吞吐基准，不作性能结论（5.349 / 5.350）。
  5.351 补了 `interpolate`：只做 4D NCHW 的 `nearest` / `bilinear`（含反向，
  反向用 `atomicAdd` 累加），`bicubic` / 三线性 / `antialias` / `scale_factor`
  在构图期显式拒绝；V100 真机数值对拍通过，没有吞吐基准。
- **动态形状**：主机态的执行与训练支持符号批维——一次构图跑不同 batch，归约反向的
  计数在运行期按实际形状算；`DynamicRunner(dynamic_axes={"x": {0: "B"}})` 把这条能力
  包成"按形状模板缓存"，声明过的轴取任意值都复用同一张图（DESIGN 5.276）。设备态
  捕获计划、分段重算、需要把若干维合并成二维的广播反向（`sum_axes`）以及 torch
  导入的 SymInt 仍要求静态形状，入口显式拒绝（契约表见 DESIGN 5.217 / 5.275）。
- **推理**：`LMRunner` 主干是 Mamba，没有随上下文增长的 KV，所以分页 KV 不在它的
  主路径上。分页缓存已带换出 / 换入与 LRU 调度：`PagedCacheManager`
  在容量不足时换出最久未使用且未 pin 的序列、被访问时自动换回（`pin` 保护正在
  解码的请求）；`PagedDecodeScheduler` 把多序列交错解码接在同一张单步图上，
  `suspend` / `resume` 对应解除保护与换入，`fork` 让新序列共享父序列的前缀。
  `fork` 在缓存层是多条序列共享同一批物理页、写入时按页拆分（块级引用计数），
  适合同前缀多路采样 / 束搜索 / 同系统提示的多请求。`PagedGenerator`（5.310）
  在调度器之上补了 token→token 的贪心生成闭环（主机侧嵌入 + 位置编码、一层
  词表头、EOS 停止）；5.335 起 `generate` 默认做**自动前缀缓存**——不传
  `fork_from` 时扫描驻留序列挑最长严格前缀（跳过换出态与等长序列），fork 后
  只 prefill 剩余 token，命中统计在 `stats()` 的 `prefix_hits` /
  `prefix_reused_tokens` / `prefix_misses`。5.337 把同一判据接到盘上：
  `DiskPrefixCache` 一条序列一个 `.npz`（token 序列 + 每层 K/V，文件名与 meta
  都带 `model_id + tokens` 摘要），内存未命中时查盘、命中就整段导入 KV，
  `generate` 结束与 `finish` 释放前把全长落盘（5.339：换出态跳过、空序列
  不留条目、`disk_stores` 只在真写入时自增）；指纹 / 形状 / dtype / 页宽失配与盘上损坏都只算
  "没有条目"并退回 prefill。5.353 起缓存池可按 int8 存储（`quantize="i8"`）：
  逐 token、逐头对称量化，换出副本同样存 int8，解码图用 `dequantize_i8_group`
  读回；边界是只支持 i8 对称、要求静态整数 batch、展平必须在主机侧（设备
  reshape / transpose 不承接 i8），落盘仍 f32。这些组件都是主机态，没有真机
  D2H 与拆页开销的实测，也要求 `batch=1` 与静态 `max_steps`。投机解码走
  `LMRunner.generate_speculative`（5.303），只支持贪心验收与 `batch=1`。
- **推理服务**：OpenAI 兼容只做子集——`logprobs` / `n>1` / 工具调用 /
  `response_format` / 非 0 penalty 显式 400。认证是**静态单密钥** Bearer
  （`api_key=...`，`/healthz` 免认证，`hmac.compare_digest` 比较），限流是
  **进程内全局**滑动窗口（`rate_limit` / `rate_window`，超限 429 + `Retry-After`，
  认证失败不占配额）；多副本与按密钥计量的集群配额没有。`stop` 已参与调度：
  每个解码步之前检查在跑请求的最长可解码前缀，命中就 `cancel` 并腾槽，
  `finish_reason` 为 `"stop"`；流式用 hold-back 压住可能是 stop 开头的尾部
  （否则前缀已发出、撤回不了）。检测粒度是 token，跨 token 的 stop 会多生成到
  完整命中为止。流式仍由每个请求轮询 `ServingEngine.progress()` 快照，并发很大
  时应改成调度器推送增量。
- **权重入口**：safetensors 与 GGUF 两套容器，各自只读（不读 PyTorch `.bin` /
  `.pt` / TF 检查点）；GGUF 只读 v2 / v3，IQ 系（格点码本）、TQ 系（三值）与分块
  向量布局不解码、遇到显式拒绝，`Q8_K` 的 `bsums` 跳过；没有拿真实 `.gguf`
  与 llama.cpp 做端到端对拍（5.348）。fp4 与稀疏张量不支持，fp8 权重读入时
  解码成 f32 载体（5.319）、
  不保留单字节；量化权重
  支持本仓库自己的 `quantization` / `quantization.group_size` 约定（5.317），
  **不声称兼容 GPTQ / AWQ 原始检查点**（它们的 int32 交织打包与 `qzeros` 的
  +1 偏移是另一套约定）；没有内置任何具体模型的转换表——名字映射与
  `nn.Linear` 转置由调用方声明；大模型按需读取的接口已就位，但没有 GB 级权重
  的实机加载耗时与内存峰值数字（5.313）。
- **文本入口**：BPE 只支持 ByteLevel 谱系，BERT 系的 WordPiece 走独立的
  `WordPieceTokenizer`，T5 系的 Unigram 走独立的 `UnigramTokenizer`；三者都不
  解析 `tokenizer_config.json` / `special_tokens_map.json`——`eos` / `pad` 靠
  added token 的候选名推断或调用方显式传入，chat 模板仍用 `ChatTemplate` 手写。
  Unigram 不做 `Split` 预分词、`treat_whitespace_as_suffix`、
  `remove_extra_whitespaces` 与自定义规则串，SentencePiece 的 `.model` 二进制
  不读；BPE 不支持 Llama-3 的 `Split` 预分词、BPE dropout 与 `lstrip` /
  `rstrip`；WordPiece 不做 added token 的整体匹配，也没有 offset mapping；
  用自造小词表逐 id 对拍，未与 HF / sentencepiece 官方实现在真实大词表上做全量
  对拍（5.314 / 5.345 / 5.347）。
- **前端**：torch.export 子集。整数只有 i32（int64 收窄、越界拒绝）；
  `bool` 作为掩码载体：比较 / `logical_and` / `logical_or` / `logical_not`
  （含 `& | ~` 写法）/ `where` / `masked_fill` / `cast` 双向已接（5.340），
  浮点 `logical_*` 与整数位运算显式拒绝；
  `sign` / `round` / `floor` / `ceil`、`baddbmm`、原地 `copy_` 无对应语义；
  非整数 `pow` 指数、图内 `clamp` 边界、非零或 reflect 的 `pad`、非默认
  `softplus.threshold` 一律拒绝；常量构造（zeros / ones / full / arange 等）
  落成图属性，单个常量上限 65536 元素；`padding_idx` / `sparse` /
  `scale_grad_by_freq` 显式拒绝。
- **数值与内核**：`fft` / `rfft` 仅 CUDA 的 cuFFT 路径（5.354 起支持 1–3 个
  末尾连续轴的 `axes`，`cufftPlanMany` 的 rank 上限为 3），且无 VJP；`topk_values` /
  `topk_indices` / `topk_mask` 的设备内核是**朴素 k 轮块内选择**（f32 / f16，
  bf16 与 `argmax` 一样不支持，k 受 48 KiB 动态共享内存约束）；`spike_linear` 的
  `dspikes` 必须稠密；卷积的差距按稳态口径读
  （DESIGN 5.253）：低 GFLOP 形状与 cuDNN 同量级（1x1_c32 是 0.72×），真实差距
  只在宽通道 3x3/5x5 的内核结构——im2col 稳态为 cuDNN 的 1.4～3.7×，tiled 与
  implicit 落后 11～18×。隐式核的空间寄存器分块试过并回退（5.254）：A800 上
  10 个形状无一获益，最差慢 29%。`conv_impl="auto"` 已按形状选择（5.252）：
  K 在 (32, 400] 且 im2col 物化缓冲 `n*ho*wo*K` ≤ 3.2M 元素时走隐式 GEMM，
  1 GFLOP 以上交给 cuDNN；A800 上 auto 与同形状最优实现差 ≤5%。
  `conv_impl="winograd"`（5.255，F(2x2,3x3)，只做 f32/stride1/dilation1/groups1）
  的融合版与权重驻留（5.256/5.257）把 A800-40GB 上 3x3_c8/c16/c24 的稳态
  压到 0.029～0.048 ms，为 cuDNN 9 的 0.45～0.75×，对 cuDNN 相对误差约 2e-7；
  CUDA 的 auto 对 3x3 且 K > 32 选它，HIP 未开。5.260 再把静态 conv 的解析、
  线程铺法与 launch 参数挪到计划期，单层 c16 的端到端从 0.054 降到 0.027 ms
  （`benchmarks/overhead_compare.py`）。c32/c64 仍走四段版，5.264 把它的
  launch 也展开到计划期、`U` 随计划驻留，c64 单层端到端 0.113 → 0.094 ms；
  设备侧的三段内核 + batched GEMM 仍是主体，与 cuDNN 的比值待机器空闲后按
  同进程交替复测（此前记录的 1.80×/4.27× 未复测）。**绝对值随机器变，
  跨机只比比值**。
- **包发布**：CI 在 `v*` tag 上通过 PyPI trusted publishing 发布（先校验 tag 与
  `__version__` 一致）；GitHub Release 仍需手工创建。版本号只有
  `aetherflow/__init__.py` 一处事实来源，`pyproject.toml` 通过 `dynamic` 读取。
- **性能口径**：`execute()` 的契约是返回主机数组，每轮都付一次 D2H（A800 上
  4 MB 约 1.4 ms，比多数内核本身还贵）。测吞吐用 `execute_device()`，基准用
  `--device-outputs`；两种口径的数字不能互相比较（见 DESIGN 5.251）。
  `graph_mode="auto"` 收益取决于逐节点开销：HIP 上 Transformer block
  5.9 → 0.83 ms，A800 设备侧多节点图 3.4～6.0×（1.66 → 0.40 ms），
  单节点图无收益。注意 5.261 的发现：conv-bn-relu 这类图在捕获期仍会做
  H2D，`_graph_failure` 报 `RuntimeError: ... H2D transfers are disallowed`，
  实际回落到逐节点路径；这类图现在靠计划期展开提速（8 层 0.919 → 0.298 ms，
  逐通道 BN 的 `channel4d` 由 5.262 降到 0.303 ms、带常量 reshape 的 `channel`
  由 5.263 降到 0.302 ms，三种形态齐平）。
  显式 `conv_impl="cudnn"` 时整图无法捕获（algo 查询是 host API），`auto`
  会在捕获期自动改走 tiled。捕获为静态输入预分配的缓冲，其首次填充与预热
  流之间用事件建立依赖（5.265）——此前是默认流异步 H2D、预热在非阻塞流上
  抢跑，输入会读到未初始化内存。

### 兼容性策略

- API 主版本为 `1`，`v0.1.x` 内不破坏现有公开接口。
- 能力缺失一律显式报错（`BackendCapabilityError` / `UnsupportedOperatorError` /
  `UnsupportedTorchVersion` / `LayoutError` 等），不做静默降级或回退。
- 后端能力以声明为准：`capabilities` 里没写的形状、精度、布局，执行期直接拒绝。

### 维护者备注

- 临时脚本（`_tmp_*.py` 等）用完即删；结论写进 DESIGN 对应小节，凭证不落盘。
- **算子总数以注册表为准**：5.357 后实测 `len(OPS) == 124`、`len(GPU_OPS) == 121`
  （HIP 的 `HIP_OPS` 直接继承；CUDA 再额外承接 `fft` / `rfft`，即 123 个）。
  不在 `GPU_OPS` 的三个是 `fft` / `rfft`（CUDA 由 cuFFT 承接）与 `sort`
  （设备端刻意不承接）。改算子面时同步 README 第 4 节，并以
  `py -3.14 -c "from aetherflow.ir.ops import OPS; from aetherflow.backends.device_shared import GPU_OPS; print(len(OPS), len(GPU_OPS))"` 复核。
- 提交后用 `git status` / `git diff --stat` 核对。曾出现工作区文件被旧版覆盖
  （表现为 `git diff` 里只有"删除已提交内容"）：用 `git checkout HEAD -- <file>`
  逐个恢复，再在其上继续编辑，不要重写整份文件。
- 代码与文档（DESIGN / 本文件 / README）分开提交。

### LLM 训练主线（2026-11-28 确认）

目标：训练栈要能真用（不是 demo），并且对外开源替公司打名气。主线只走一条，
不追 PyTorch 的面宽。

- **顺序**：预训练 → 全参 SFT → LoRA。
  - 预训练口径：**从零**训练 Qwen2.5-0.5B 结构，小语料跑若干步，只要 loss
    下降、梯度与优化器行为正确；不承诺训出可用模型，也不拿开源权重掩盖问题。
  - SFT：指令对，只对回答段算 loss（loss mask）。
  - LoRA：在 SFT 之后，只训 adapter，adapter 可单独存取。
- **不是三套工程**：三者共用同一条训练闭环（前向 / 反向 / 优化器 / 数据流 /
  checkpoint），差异只有三处——可训练参数集合、数据集、loss 掩码。
- **共同前置**：Qwen2.5-0.5B 前向闭环——Llama/Qwen2 构建器（embedding +
  rmsnorm + qkv + RoPE + attention(GQA) + o_proj + SwiGLU + final norm +
  lm_head）、HF 名称映射与 `nn.Linear` 转置表、V100 上对拍 transformers 的
  logits。
- **明确不做**：追 aten 算子面、vLLM 级推理优化、tensor core 量化、通用编译器、
  DataLoader / ONNX。
- 推理由另一个框架负责，本仓只负责训练侧与交接，对接方式未定、不阻塞训练。
- PowerShell 5.1 不支持 `&&` 与 heredoc：用 `;` 串联，`git commit` 用多个 `-m`。
- **整数内核渲染**：`render(kernel, dtype)` 的 `_dtype_key` 按 `dtype.name` 取
  `f32` / `f16`，所以必须传 `np.dtype` 实例。传 `np.float32`（类）或 `DType`
  枚举都会被拒（分别报"收到 `<class 'numpy.float32'>`"与"收到 `F32`"）；整数
  内核（如 `mod`）的类型由 `Tensor(type_name="int")` 钉死，dtype 只为拿同一份
  prelude。这个错误在参考后端的路径上不会触发，只有 HIP 真机跑 conformance
  才暴露，与 5.247 的 `grid_stride` 属同一类"渲染期才炸"的问题。

**阶段进度**

- 阶段 1 第一步（完成）：`sin` / `cos` 一元算子（DESIGN 5.357，124 / CUDA 123 /
  HIP 121 / VJP 72 / conformance 192）。
- 阶段 1 第二步（完成）：`aetherflow/models/llama.py` 的 `LlamaSpec` / `build_llama`
  / `llama_inv_freq` / `llama_param_shapes` / `llama_param_transposes`（DESIGN
  5.358，提交 3afdf93）；`tests/test_llama.py` 用独立 float64 numpy 实现对拍 13
  个用例（MHA / GQA / causal / qkv bias / 无 logits），全量 3630 通过（464 跳过）。
- 阶段 1 第三步（完成）：`load_llama_weights`（tied 判据是文件里没有
  `lm_head.weight`）+ `LlamaSpec.from_hf_config`（`qkv_bias` 看权重里有没有
  `q_proj.bias`，不信 config 的 `attention_bias`）；V100 真实权重三路对拍
  （HF f32 / 参考后端 / CUDA 后端，max abs 8.9e-5 / 1.4e-4，top-1 8/8 一致）；
  `examples/llm/forward.py`（提交 1363f3f，DESIGN 5.359）。
- 阶段 2（完成）：`examples/llm/pretrain.py` 字节级从零训练，tiny 200 步 11 秒
  loss 5.44 → 2.88；0.5B 结构（630.2M 参数、真实 15 万词表、seq64 / batch1 /
  Adam 3e-4）在 V100 上 60 步 11.84 → 7.98，0.20 s/步，峰值显存 16578 MiB。
- 阶段 3（完成）：`examples/llm/sft.py` 全参 SFT——内置 8 条中文指令对，
  `mask[t] = 1` 当 `t+1` 落在回答段（含 eos / `<|im_end|>`），targets 仍是
  扁平 `(b*T+t)*V+y`。tiny 20 步回答段 5.93 → 2.82；`--init` 接
  `pretrain.py --save` 的存档；真实 Qwen2.5-0.5B（630.2M、V100、seq128 /
  batch1 / lr2e-5）20 步回答段 3.60 → 0.40（同一批），全段 5.71 → 3.97，
  前 5 步 3.72 → 后 5 步 1.05（DESIGN 5.360）。当时 Qwen 的 tokenizer 用 `Split`
  预分词、`BpeTokenizer` 明确拒绝，所以真实词表走 `--data-json` 交预编码
  样本（`{"ids": [...], "answer_start": n}`）；5.363 起 `Split` 已支持，
  `BpeTokenizer.from_pretrained` 可直接读 Qwen2.5 的 tokenizer.json，
  `--data-json` 保留为长语料预编码入口。
- 阶段 4（完成）：LoRA——`LoraSpec` / `lora_param_shapes` / `build_llama(lora=...)`
  在 target 投影上加 `(x@A@B)*alpha/rank`；冻结靠 `Trainer(trainable=...)` 把
  反向 `wrt` 与梯度字典收窄到 adapter，优化器只持 adapter（`prepare_step` 的
  unknown/missing 检查因此通过）。`zero3` / 分桶反向 + 子集显式报错；
  `load_llama_weights(skip=...)` 让基座权重与 adapter 共存。`lora_b` 必须初始
  化为 0（零增量起步）。tiny 20 步回答段 5.93 → 4.72；真实 Qwen2.5-0.5B
  rank8 挂 q/v（0.54M / 630.17M = 0.09%）20 步回答段 3.47 → 1.03，窗口
  3.00 → 2.16，291 个基座参数逐位不变（DESIGN 5.361）。adapter 存成 npz
  （键 = IR 参数名），未做合并回基座的导出。
- 阶段 5（完成）：跨卡一致性表与发布前回归。`run_conformance` 三后端各跑一遍：
  参考 192 / 0 / 0（124 算子）、CUDA V100 189 / 3 / 0（123）、HIP RX 7650 GRE
  182 / 10 / 0（121）；refused 是 `sort` 两个方向 + f64 的 `relu`，HIP 再加
  没有 rocFFT 的 7 条 FFT。顺手修掉 HIP 上 topk axis0 的 3 个 failed：
  `device_reduce._topk_result` 原先调 `out_perm.transpose(inv)`（CuPy 的数组
  方法），HIP 的 `DeviceArray` 没有，改成两端都有的模块级
  `self.cp.transpose(out_perm, inv)`（DESIGN 5.362）。`_FakeDevices` 的分片 /
  合并用例显式 `collective="host"`：`collective_support` 只看库是否可加载，
  WSL 单卡上有 RCCL 会被默认拉到设备侧、真去 `ncclCommInitAll` 而失败。
  全量测试：本地 3659 / 464 跳过、V100 3636 / 81 跳过、WSL HIP 3659 / 468
  跳过，均 OK；ruff 通过。
- 阶段 6（进行中）：对比主流训练框架的补缺，按 P0 → P1 → P2 逐项提交。
  P0-1 真实 HF 词表（DESIGN 5.363）已完成；P0-2 训练吞吐对标（DESIGN 5.364）
  已完成，5.374 修正了当时的 1.76× 落后：真因是进程加载了系统 CUDA 12.4 的
  `libcublas`，f32 GEMM 落到通用的 `magma_sgemmEx`；改为优先加载 pip wheel 的
  12.6 后，同一张 V100 上整步 116.7 ms 对 torch eager 151.4 ms（1.30× 快）。P0-3 融合算子已完成
  （5.365）：chunked cross-entropy 与 fused RoPE；fused RMSNorm+residual 卡在
  IR 的 `Value` 单输出模型上（一个节点只能有一个输出），梯度检查点确认由已有的
  激活重算覆盖（5.75 / 5.88），不新增。P0-4 HF 导出已完成（5.366）：V100 上
  Qwen2.5-0.5B 的 290 个张量与官方文件逐位相同、`transformers` 零缺键/多键、
  logits 最大绝对差 8.96e-5。P0-5 数据管道与监控已完成（5.367）：mmap 上的
  `open_token_stream`、按 `seq+1` 跨文档打包的 `PackedTokenDataset`（含轮次
  打乱与 `shard(rank, world_size)`）、`TrainingMonitor`（EMA / 吞吐 / ETA +
  JSONL）。P0-6 首次体验已完成（5.368）：NVRTC / hipRTC 编译产物按「源码 +
  选项 + 架构 + 工具链版本」落盘缓存（V100 启动 0.472 → 0.213 s，输出逐位相同，
  提交 1b5a493），分发名改为 `aetherflow-ai` 并补 MANIFEST / PEP 639
  （d8dc5c1 / 1001bf1 / 013c721）。P0-7 弹性容错已完成（5.369，ccfeb85 /
  8b7046a）：`NcclComm(retries=, on_retry=)` 对 `ncclRemoteError` /
  `ncclSystemError` 做「快照 → abort → 重建 → 还原 → 重放」，默认关闭；
  `shard_io.resume_shard()` + 三个 Rank 的 `load_state()` 支持不落盘换
  world_size 续训。P1 开源名气材料已完成：`QUICKSTART.md`（实测输出）、
  `BENCHMARKS.md`（三种口径 + 复现命令）、`docs/why-aetherflow.md`（设计
  文章）、`CONTRIBUTING.md` 与 `.github` 的 issue 表单 / PR 模板
  （4ba7714 / 6477770 / 7f04960 / 8e239ca），README 导航与基线同步。
  下一项：P2 长期项（长上下文 RoPE 缩放 / context parallel、fp8、3D 并行验证）。
- 注意：`seq` 静态（无 `arange`），换长度要重建图；图内不做权重转置。
- `lm_head` 与 `embed_tokens` 当前各占一份（tied 只在加载时填两份），所以 0.5B
  结构实测 630.2M 参数；训练期合并两份梯度尚未做。

**V100 远端环境（2026-11-28 更新）**

- 入口（2026-11-29 新开实例）：移动 `ssh root@223.109.239.36 -p 24520`；电信
  `ssh root@180.127.11.177 -p 24520`（用户 `root`，密码 `eiN3eiw7`）。上一台
  实例（端口 24124、用户 vipuser、密码 `Ahg4EeNo`）已释放。
- 代码：`/root/af_perf`，**git 仓库**，`origin` 指 GitHub，直接
  `git fetch origin && git reset --hard origin/main` 同步。不要在远端手改代码：
  改动会被下一次 reset 吞掉，先在本地提交再拉。跑 `benchmarks/` 下的脚本要
  `PYTHONPATH=/root/af_perf`；Python 是 `/root/tvenv/bin/python`（3.10.12）。
- 卡：Tesla V100-SXM2-32GB（PG503-216）、驱动 550.127.05、`clocks.max.sm` 1530
  MHz；`nvidia-smi -lgc 1530,1530` 可锁频、`-rgc` 复位。`--query-gpu` 只查单字段
  （`clocks.sm` 可以，`clocks.sm,power.draw` 会报错）。
- nsys / ncu 在 `/usr/local/cuda/bin/`（2023.4.4）。CUDA Graph 内的 kernel 要加
  `--cuda-graph-trace=node` 才展开；配合
  `--capture-range=cudaProfilerApi --capture-range-end=stop` 与脚本里的
  `ctypes.CDLL("libcudart.so.12").cudaProfilerStart()`。
- **cuBLAS 版本会改变 f32 GEMM 的内核分派（5.374）**：系统 CUDA 12.4 的
  `libcublas` 在 V100 上走通用的 `magma_sgemmEx`（8.8 TFLOPS），pip wheel 的 12.6
  走 `volta_sgemm`（12.4 TFLOPS），整步 189 对 116 ms。torch 进程快是因为它按
  wheel 的 RPATH 先加载了后者。现在 `cublas.py` 优先加载 pip 目录；遇到"同一份
  代码换个进程就慢一倍"，先看 `/proc/self/maps` 里的 `libcublas`，别先怀疑内核。
- 模型：`/root/models/Qwen2.5-0.5B/`（`config.json` + `model.safetensors` 988 MB
  bf16 + `tokenizer.json`）。
- Python 3.10 + numpy 2.2.6 + cupy-cuda12x 14.2.0 + **torch 2.13.0+cu126**（2026-11-28
  换成 CUDA 版，装法：`/root/tvenv/bin/pip install --ignore-installed torch==2.13.0
  --index-url https://download.pytorch.org/whl/cu126`；换版时 pip 会先删旧目录，
  安装期间 `torch` 目录不存在，属正常）+ transformers 4.46.3 + safetensors。
  只跑主机侧时用 `--index-url .../whl/cpu`（196 MB）；**版本号不要越过 2.13**，
  远端装 2.14.1 会让 137 个前端用例 error（超出仓库兼容矩阵 2.9–2.13）。
- **新增设备算子要改三处，只改两处本地测不出来**：`GPU_OPS`（能力声明）、
  `device_elementwise._op_xxx`（实现）、`device_backend._register_kernels` 里的
  `r.register(...)`（注册表是手写的）。漏掉第三处时构造 `CudaBackend()` 会抛
  "声明 ['rope'] 未注册"；本机没有 CUDA，全部相关用例 skip，只有真机能暴露。
- **safetensors 写侧的三个 numpy 坑**（5.366）：① dtype 名不能从读表反查——
  `BOOL` 与 `U8` 共用 `"u1"`，反查会把布尔数组写成整数（数值对、语义错）；
  ② `np.ascontiguousarray` 对 0 维数组会升成 1 维，而 0 维在 safetensors 里合法；
  ③ `memoryview.cast("B")` 对 0 维与 shape 含 0 的数组都抛错，这两类改走
  `tobytes()`。另：`np.dtype(">f4")` 与 `"<f4"` 不是同一个字典键，查表前先
  `newbyteorder("<")`，否则大端数组会被当成"不支持的类型"。
- 上行带宽只有 ~1 MB/s，传 1 GB 权重约 15 分钟；改用远端直接
  `wget https://modelscope.cn/models/Qwen/Qwen2.5-0.5B/resolve/master/<file>`
  下载（~1.2 MB/s）。
- 远端 `masked_lm_loss_indexed` 在 `aetherflow.models` 包，不在 `models.llama`。
- 待清理的远端临时文件：`/root/verify_qwen.py`、`/root/af_pretrain_big.py`、
  `/root/af_*.log`、`/root/wget_qwen.log`、`/tmp/af_sync.tar.gz`、
  `/tmp/af_pretrain_big.py`、`/tmp/qwen25_model.safetensors`（上传中断的残片）。

**真机回归里发现的两件事（2026-11-28）**

- `b689554` 把 `REDUCE_BLOCK` 1024→256，但 `tests/test_cuda_backend.py` 的
  `test_reduce_block_override_reaches_launch` 仍断言 1024。该用例只在有 CUDA 时
  执行，本地与 CI 都是 skip，所以提交时没暴露；真机全量一跑就红。已把两处期望
  改为 256（顺带注明依据），真机 3621 个用例 / 81 跳过 / OK。
- 远端装 `torch==2.14.1` 后 137 个前端用例 error——超出仓库兼容矩阵（2.9–2.13）。
  降回 `2.13.0+cpu` 即全绿；以后在这台机器上不要随手装最新 torch。
- **`mod` 必须做 floor 修正**：C 的 `%` 与 Python `%` / `torch.remainder` 在被除数
  为负时结果不同（C 是截断语义）。设备端在 `r = x % y` 之后必须补
  `r != 0 && (r < 0) != (y < 0) ⇒ r += y`，否则负槽位哈希会与参考实现分叉。
- **L2 的 `Bin` 打印不加括号**：`(a + b) * c` 必须显式写 `Paren(...)`，否则
  渲染成 `a + b * c`。`winograd_fused` 第一版就是共享内存索引
  `(p*C + c)*TT` 少了一层括号，读写落在不同格上，数值相对误差 1.0 量级但
  内核不报错（DESIGN 5.256）。凡是"先加后乘"的索引都过一遍这一条。
- **多维写回要逐边带行偏移**：同一内核里写 2x2 输出时，四条边各自要有
  `oy*WO`；只给其中两条加，会变成"每行都往第 0 行写"，表现为一半像素对、
  一半全错。数值测试要覆盖 `HO`/`WO` 为奇数与非零 `th` 的 tile（首个 tile
  之外的分块），只测左上角看不出这类错。
- **缓存"值没变"只能看 IR 结构，不能看指针**：5.257 的权重驻留只对
  "权重由 `constant` 节点产生"的 conv 生效；`_prepare_plan` 里的盒子必须由
  `group.kernels` 持有（随计划作废），不能放到 backend 的常驻 dict 里。
  图输入权重每次可能在同一个设备缓冲里换值，按地址或对象身份缓存会静默用
  旧权重；这类错误没有任何报错或数值异常，只有"换了权重输出不变"。
  新加缓存时先问一遍：**失效条件的证据来自哪里**，再写代码。
- **基准对拍要先对齐数据生成顺序**：`winograd_compare.build` 与
  `cudnn_compare.build` 都用 `default_rng(0)`，但前者若先抽权重再抽输入，
  两条路径算的就不是同一份数据，表现为"100% 元素不匹配、最大绝对差 3.35"，
  很容易被误判成算法错误。
- **计划期展开的快路径必须留同一条回退路径**：5.260 的
  `_planned_winograd_fused` 只处理"常量权重 + 静态形状 + 连续输入"，形状、
  dtype 或连续性任一条不符就回落 `_op_conv2d`。只写快路径不写回退，图输入
  换个形状就会按旧步长读内存；这些前提在计划构建时看不见（取决于运行期
  数组），所以检查只能放在闭包入口，且必须是原路径而不是另一份近似逻辑。
- **HIP 真机才暴露的两类问题**（5.279）：容器 dtype 表缺常量（`cp.uint16`）
  会让**任何图**首次 `invoke` 就 `AttributeError`，而 HIP 用例常年跳过所以
  一直没被发现——设备用例跳过时，"跳过"本身要当成未验证而不是通过；异步
  `replay` 之后必须同步捕获流，HIP 的默认流不会等它（CUDA legacy 默认流隐式
  同步），否则收尾 D2H 读到上一次 replay 的输出。WSL 里跑 HIP 必须带
  `HSA_ENABLE_DXG_DETECTION=1`，否则设备数报 0。
- **捕获期的零拷贝视图要按"独占内存"记账**（5.280）：arena 按"最后一个读者"
  回收，视图的源可能比视图先被释放。`_shares_storage` 用 `base is source` 判定，
  在**源本身是视图**时（状态连续 slice / reshape）必然失败，地址随即被复用——
  HIP 上表现为跨 chunk 合并后 D2D `code=1`，CUDA 上表现为捕获图与逐节点
  `execute` 首步分叉。判据：先让输出独占缓冲，再把记账统一到底层持有者；
  验收时捕获图必须与 `execute` 数值一致（后者不走回收，是安全基准）。
- **训练基准审计**（5.288）：默认接 `backward_pipeline()`，本例从 30 降到
  22 节点；用 `--raw-backward` 对照旧路径，不能混用旧成绩。计时前校验完整
  loss、全部梯度与一步更新，CPU 参数必须复制防止共享存储；训练 `--compile`
  尚未支持。共享 GPU 可能同时扭曲绝对耗时和比值，`wait_event` 不是主机同步。
  自动图本例每步仍复制约 8.51 MiB，贡献比例尚未取得干净消融。A800 空闲
  窗口两批复测：优化/off 1.073～1.098 ms、auto 0.509～0.536 ms；eager 约
  0.583～0.597 ms。后来新训练占卡，污染的剖析/消融耗时不作结论。等待与
  探针已完成，结果入 DESIGN；不能只凭等待的 PID 退出就断定 GPU 独占。
- **转置并入GEMM**（5.289，代码 `0120563`）：仅CUDA、静态非空二维、相邻且单
  消费者并非图输出时融合；f32/f16/bf16覆盖，物理源行宽决定leading dimension。
  MLP执行组21→18，消除3个转置副本；同进程15轮×40步交替，中位数off
  1.0481→1.0013 ms（下降4.5%），auto 0.4817→0.4645 ms（下降3.6%）。
  A800完整CUDA回归372项、跳过1项；本地42项通过。批量、符号维、空矩阵、
  多消费者、独立转置输出及HIP保持原路径；图变更必须使融合计划失效。
  原始轮次入DESIGN，临时消融脚本完成后删除；普通路径仍明显慢于torch eager。
- **生命周期回收计划**（5.290，代码 `7d69133`）：逐步全图计数和逐边扣减已移到
  计划期，保留原回收顺序、输入/输出/缓存常量和revision失效语义；新增5项边界
  测试，本地全量2880项、跳过446项，其余通过。24/96节点主机微基准同进程
  21轮交替，配对耗时下降13.75%/14.68%，不能当作GPU端到端收益。GPU有其他
  任务占用26690 MiB、利用率75%～100%，当时设备验证延期；后续已在5.291补齐
  CUDA回归与训练消融。临时脚本结果入DESIGN后删除，不干预其他任务。
- **执行组入口固化与GPU复测**（5.291，代码 `c2896f1`）：常量快捷入口和fast
  选择移到计划期；本地2881项、跳过446项，其余通过，测试机29项及CUDA372项
  （跳过1项）通过。同进程三版本15轮×40步交替：off 1.005797→0.960074→
  0.948206ms，回收/入口两项配对变化-4.328%/-0.957%，合计-5.726%；auto无
  明显变化。独立torch eager对照：off AF0.9613/torch0.5452，auto AF0.4746/
  torch0.5679ms；保留off异常轮和auto下降趋势，不把跨进程差当优化收益。
  本轮HIP未测。输入形状相等检查因符号图略退化已撤回。下一步分离图外参数更新
  与输入复制成本。GitHub主分支推送被服务端hook拒绝，不绕过或强推。
- **设备态性能数字只能在空闲卡上取**（5.281）：同一段代码、同一台 A800，外部占用
  91%～100%（显存被占 6.3～21.8 GiB）时设备态 22.8～25.7 ms/token，空闲时 8.2；
  宿主侧只差 6%（87.7～90.2 对 79.9～81.2）。宿主路径被整块状态往返拖住，对 SM
  争用不敏感；设备路径吃时钟与同卡其它进程。测这类数字前后各记一次 `nvidia-smi`
  （利用率 / 显存 / SM 时钟），跨时段的单点数字不能直接比。
- **跨条目的宿主每步成本不可横比**（5.282 / 5.283）：同一段 decode 代码在 A800 上
  量到 8.7 ms/步（`resident=True`）与 106.8 ms/步（`resident=False`），5.281 记的
  宿主是 77.3 且标注驻留；5.283 同机同口径量到的束搜索宿主是 92.9 / 117.4 /
  128.6 ms/步，而 5.282 文档记的是 12.98 / 22.07 / 36.01——同机检出 5.282 的提交
  重跑，宿主列是 91.8 / 111.6 / 122.2，说明 5.282 的宿主列不在这一口径内。新数字
  只在同一口径内比较，不拿旧条目做加速比。
- **捕获计划的越界守卫是逐算子读回的**（5.283）：`CudaGraphPlan._check_guards`
  对每个 `embedding` 的 err 标量做一次 `int(err.item())`，48 个状态重排节点就是
  48 次同步读回，成本约 2.4 ms/步。把重排并进 decode 图只省掉一次 replay 的边界
  （0.8～1.5 ms），守卫总数不变；要再省必须把同一张图的守卫汇总成一个标量。
- **设备张量不要用整数索引降维**（5.292）：`tensor[0]` 在 numpy / cupy 上
  得到降维视图，天数 `DeviceArray` 只支持切片、会抛 `TypeError`。设备后端要
  去掉长度 1 的前导维时按形状推导后 `reshape`；`attention` 的 `(1,1,S,T)`
  mask 已改为这条路，调用方不再需要自己 squeeze。
- **坏包跳过不能连原因一起吞**（5.293）：`iter_installed` 静默跳过校验失败的
  硬件包，会让"包在、但被改过"与"根本没装"都报成"未注册的后端"。跳过行为可以
  保留，但原因要能被装配层取到；`scan_errors()` 只在错误路径上调用，不要放进
  热路径。
- **HIP 上同进程第二个设备态会话会坏**（5.282）：24 层 / `d_model=1024` 时，先后
  建两个 `LMRunner`（即使换后端实例）会给出 NaN logits 或"捕获期 arena 不够
  4 MB"；纯 `generate`（不涉及束搜索）同样复现，一个进程一个配置就正常。基准
  脚本按"每个配置一个子进程"写。**本轮在本地 WSL 的 RX 7650 GRE（ROCm 7.2）
  上系统复测未复现**：host→device 两种顺序、同后端实例 / 换实例、两个
  `device_state=True` 会话同存活、host beam → device beam、`steps=32/tokens=32`、
  `_stream_graph` 的 `steps=1/8 × batch=1/2` 全部正常。可能已随 5.282 的
  `_decode_plan_for` 形状修复消失，也可能依赖当时的机器状态；在没有新证据前
  不改代码，只把它从"已知缺陷"降级为"历史记录·当前未复现"。
- **HIP `d_model=512 / 12 层 / vocab=8192 / batch=2` 的 `generate_batch` 出 NaN**
  （5.282 顺带发现）：同配置 batch=1 正常，`d_model=1024` 的 batch=2 正常。
  **本轮同机复测未复现**：`chunk=2/4/8/32` × `plain/device` 全部与参考后端一致；
  保留这条是为了提醒"形状相关的内核问题"曾经存在，而不是断言现在仍有。
- **`Module.param` 登记 `Parameter` 必须替换前端记录**（5.294）：`graph.input()`
  返回的是 `Tensor`，只把 `.value` 交给 `Parameter` 而不调 `_replace_tensor`，
  `backward()` 的缺省求导目标仍是旧 `Tensor`——梯度能算出来，但不会写回参数，
  现象是"训练一步不动"，且前向数值完全正常。新增参数类入口时照此检查。
- **`Module.adopt` 必须拷贝外部数组**（5.294）：torch 的 `state_dict()` 直接
  `.numpy()` 得到的是共享内存视图。不拷贝就是两个框架写同一份权重，双方优化器
  各走一步、参数只前进一次；对拍征兆是第 1 步参数差 2×lr 且方向相反。
  回归用例：`test_adopt_copies_data`。
- **长程 Adam 对拍只卡 loss**（5.294）：Adam 更新近似 `sign(grad)`，两侧 1 ulp
  的浮点差能翻转单个参数的更新方向（±lr），100 步后逐参数差到 1e-4 量级属正常。
  判据分层：前 20 步逐参数 < 2e-5，全程 100 步看 MSE 相对偏差 < 1e-3；拿 100 步
  逐参数差当硬门禁，会在实现正确时随 BLAS 版本随机变红。
- **`Tensor` 的算子方法是算子表的转发**（5.294）：`__getattr__` 只接受 `OPS`
  里的名字，签名与 `Graph` DSL 一致（`x.reshape(shape=...)` 而不是
  `x.reshape(3, 2)`）；不改 `Graph` 的调用约定，也不为 PyTorch 风格另开一套。
- **autocast 重写未命名输出不能沿用旧值名**（5.295）：`output_names` 对未命名
  输出返回的是值名 `v<id>`；重写插入 cast 后值会重新编号，把旧名当别名写进新图
  就会与自动名撞车（`名字重复: v245`）。任何 `Module(...)` 构图 + 混合精度都会
  撞上。判断"有没有显式别名"要拿原值的 SSA 名，不能用重写后的新值名。回归：
  `test_rewrite_does_not_collide_and_matches_f32`。
- **设备态续训要迁两处状态，不只是参数**（5.295）：`load_training_state` 在显存
  建立之前执行，累积窗口与优化器槽位都会恢复成主机数组。续训第一步会连撞两次：
  ① 窗口里 cupy 梯度撞上 numpy 累加和；② Adam 的 `m/v` 还是 numpy，与显存参数
  同算时报 `CScalar` 类型错。修法分别是 `GradientAccumulator.add` 按梯度设备迁移、
  `Optimizer.rebind` 让槽位跟随参数；不要用隐式主机往返"修好"它。回归：
  `test_device_state_resume_restores_pending_accumulation`。
- **别用臆造形状判断 GEMM 差距**（5.298）：先抓真实清单再下结论。大档 HelixLM
  （4.28M 参数 / batch=2 / seq=8）一步是 **196 次 batched GEMM，前导维 (2,8)，
  不是合并后的 16**；torch 侧 `aten::linear` 展平成 `mm([16,256],…)`，用的是
  `ampere_sgemm_32x32_sliced1x4_tn` / `gemmSN_*` 小 tile。真实形状 A/B：
  AF 的 batched 在五个主形状上比 torch 快 12%~53%（`lm_head` 快 2.1×），只有
  K=16 的权重梯度与 batch 内 16x16 小 bmm 慢 1.2×。反过来把 `(2,8)` 合并成
  `16` 反而慢 12%~21%——**不要为了对齐 torch 去合并前导维**。
  另一方面，大 M 窄 K 形状（如 `(131072,8)x(8,768)`）是写带宽受限（271 μs
  ≈ 1.50 TB/s，A800 HBM 饱和），那里 sgemm / cublasLt / torch.mm 三者同速，
  换 tile 不可能有收益。5.297 的「57.3 μs/次」均值把不同形状混在一起，不可
  用于归因。
- **布局物化的账要按 kernel 数算，不是按字节算**（5.299）：一步 1174 次
  `ascontiguousarray` 物化（90 MB）在 A800 上值 **2.4 ms（9%）**，而同样字节的
  纯流量按峰值只有 0.12 ms——成本几乎全是每次约 1.7 μs 的固定项。标定单次成本
  要捕成小图按 replay 摊（`us ≈ 1.7 + 字节 / 0.2 TB/s`，转置的有效带宽只有约
  0.2 TB/s）；用 `event` 包住 Python 调用会把分配开销算进去、高估 2~3×。
  计数还有两个坑：`transpose` 本身零拷贝，别把它和 `ascontiguousarray` 记成
  两次；设备态捕获会**预热一轮再捕获一轮**，Python 侧计数必须除以 2。
  同模型 torch 41.68 ms vs AF 26.07 ms（AF 快 1.60×），这一项不是差距主因，
  不值得为它改 strided 寻址。
- **单内核标定不能用 `plan.run()`**（5.300）：`CudaGraphPlan.run()` 会对每个
  输出做 D2H `to_host` 并逐个同步，8192 元素的逐元素一次被报成 **30 μs**，
  高估约 20×，一版数据全部作废。要用 `run_device()`（只 replay + 同步），
  且 replay 本身还有固定的 Python/下发开销，必须用**两点法**：同形状捕 R 次
  与 R0=4 次两张小图，`(t_hi - t_lo) / (R - R0)` 才是单次成本。
- **大形状广播慢在寻址，不在带宽**（5.300）：同样是 131072 元素的 add，
  同形连续访存 **2.28 μs ≈ 691 GB/s**，广播 `(8,2,512,16)×(8,2,512,1)`
  **7.55 μs ≈ 208 GB/s**（3.3~3.5×）。`ew_broadcast` 每个元素用最多 4 维的
  `%` / `/` 还原坐标，而 `shape` 是运行期参数，编译器不知道它们都是 2 的幂，
  只能发 64 位整数除法。这一步里 112 次 131072 元素广播合计 **0.87 ms**
  （8.1% step），是 elementwise 链（1.84 ms / 17.1%）里唯一集中的可挖项；
  8192 及以下已贴着 launch 下限。下一步：主机侧传 `log2(shape)` 与标志，
  用移位/掩码替代 div/mod。
  另注：5.300 的基准是 Mamba LM（3.39M 参数、fwd 608 / bwd 2722、
  9.92~10.78 ms/步），与 5.296~5.299 的 Transformer（4.28M、998 / 2464、
  26.07 ms）不是同一模型，绝对 ms 不可跨节比较。
- **远端执行与文档同步的两个坑**（5.300）：`_remote.py exec` 对带引号的
  命令不可靠——`git commit -m "docs: ..."` 只收到 `docs:`，`python3 -c "..."`
  被切成 `import` 一个词；复杂命令要写成脚本文件上传后执行，提交信息用
  `-F 文件`。本地上传的文本是 CRLF，直接 `git add` 会让整篇 diff 变成重写
  （5.300 首次远端提交 19434 行增/19303 行删），必须先
  `bytes.replace(b"\r\n", b"\n")` 再提交。另外远端只是运行副本，DESIGN /
  REMIND 不必同步进它的 git。
- **`round` 只能是 `nearbyintf`，`sign` 不能写成差值**（5.301）：`roundf` 是
  half-away-from-zero，`torch.round` / `np.round` 是 half-to-even，差在 x.5 上，
  且只在正好 .5 时出现——数值用例要故意喂 ±0.5 / ±1.5 / ±2.5，否则测不出来。
  `sign` 写 `(x>0)-(x<0)` 会把 NaN 变成 0（两个比较都假），必须用嵌套三目把
  原值透传。
- **bool 张量是 1 字节存储，写回不能套 store helper**（5.301）：`_STORAGE`
  多一个 `"bool" → unsigned char`、`BOOL_DIALECT` 提供 `af_ld_q` / `af_st_q`
  做 0/1 与 float 的转换；但 `Store` 对 bool 输出必须 `raw=True`，否则 helper
  会把 float 语义带进来。先例是 `ew_cast` / `ew_mod_int`，新增 bool 产出算子
  照抄。
- **三输入广播的 `_collapse_dims` 要传三组 stride**（5.301）：签名已泛化成
  `_collapse_dims(shape, *strides)`，二元调用方解包 `(dim, step_a, step_b)`
  不受影响；`where` 传 `(cond, a, b)`。合并判据必须对三组都成立，否则会把
  cond 的 stride 当成 a/b 的、合并出越界下标。
- **替换以"后续定义行"结尾的代码块会删掉那个定义**（5.301，本轮踩了两次）：
  用 `def broadcast_template(...)` / `class TestTorchExportOnCuda` 当 old_string
  的结尾、new_string 忘了原样保留，结果 `NameError: broadcast_template` 与
  测试类凭空消失。锚点要么选"上一段的最后一行"，要么把锚点行原样抄进
  new_string 末尾。改完立刻跑一次相关测试，别等到全量。
- **临时脚本放在仓库根会被同名包遮蔽**（5.301）：`g:\Cloumi` 下就有 `aetherflow`
  目录，脚本 `import aetherflow` 命中的是仓库根（命名空间包），报
  `is a namespace package, use of unknown location`。要么把 cwd 设成
  `g:\Cloumi\aetherflow`，要么用
  `python -c "import runpy; runpy.run_path(r'脚本', run_name='__main__')"`。
- **接入前端算子前先 grep 测试里的"不支持"反例**（5.301）：`sign` / `floor`
  原本被 `test_unsupported_op_is_rejected` 当反例，接入后两条测试直接翻红
  （`UnsupportedOperatorError not raised`）。反例要换成真的不支持的算子
  （现在是 `torch.trunc`），并补正向用例。
- **`topk` 不能做成单算子**（5.301）：`Op.infer` 返回单个 `TensorType`、
  `reference` 返回单个数组，values + indices 必须拆成两个算子，或在前端用
  `argmax + eq/where` 组合。设备端还需要"k 轮块内选择 + 跳过已选下标"的专用
  内核（`Shared("int","sel",k)`，cache key 含 k），不能像 `where` 那样只加
  一路 stride。**已按拆两个算子落地**：`topk_values` / `topk_indices`，前端
  `getitem` 的两个槽位各映射一个节点，DCE 之后只留用到的那一个；`topk_values`
  的反向重算下标后用 `gather_backward` 散射回原位置（`x_shape` 要求静态形状）。
  设备内核已在 5.305 补齐（k 轮块内选择、动态共享内存放已选下标），三个算子
  在 CUDA/HIP 上真实执行，不再抛 `BackendCapabilityError`。
- **`np.argsort` 的 NaN 位置与 torch 相反**（5.301）：numpy 升序把 NaN 放到
  末尾，取负做"降序"时 NaN 仍留在末尾，等于被 topk 排除；`torch.topk` 把 NaN
  当最大值排最前。跨框架对齐排序语义时必须显式
  `np.where(np.isnan(x), np.inf, x)` 再排序，否则含 NaN 的输入两边选出的下标
  完全不同——而且普通随机用例永远测不出来。
- **pass 的 `run()` 返回新图，返回值必须接住**（5.301）：`DeadCodeElimination()
  .run(g)` 不原地改 `g`，`GraphRewriter.finish()` 给出的是新图；把返回值丢掉
  再检查 `g.nodes`，会看到"该删的节点还在"，很容易误判成 pass 失效。测试里
  断言 pass 效果一律写成 `pruned = Pass().run(g)`，之后只读 `pruned`。
- **GPU 上的次正规数比不出"逐位一致"**（5.301 上机验证）：V100 + CUDA 12.4 +
  cupy 14.2 上，`cp.sign(1e-38)` / `cp.greater(1e-38, 0)` 全给 0，即 FTZ
  生效；numpy 参考不冲刷。把 `1e-38` 写进一致性用例必然报一个与代码无关的
  失败（本次 `sign_special` 就是这么红的）。判据：设备用例的输入取正常数域
  （`1e-30` 即可），subnormal 的差异当环境限制记录，不要试图在参考后端里
  模拟 FTZ 去"凑一致"。
- **远端验证环境的三件坑**（5.301）：① 共享机（`/root/afv` 独立目录，
  勿动共用机的 `/root/AetherFlow`）只装了 python3.10 + 无 pip/numpy，apt 源
  索引过期时要先 `apt-get update`，cupy 用
  `pip install cupy-cuda12x -i 清华源`；② paramiko `exec_command` 的命令里
  **不能用双引号**（本地 PowerShell 5 会吞掉，反而让远端把 `grep -E a|b`
  当管道拆开）；③ SSH 连接关闭不会杀掉远端进程，`apt-get` 之类的长任务会在
  后台继续持锁，重试前先 `ps` 看有没有自己的残留。
- **内核里的局部数组 + 动态下标会落到 local memory，比 64 位 div 还贵**
  （5.300 实测）：广播坐标还原原本想用"掩码 + 右移"替掉 `%` / `/`，为此
  多传一组 `int sh[4]`（各维 log2）。V100 上 131072 元素广播反而**慢 14~15%**
  （20.60 vs 17.70 μs；where 27.12 vs 23.62 μs，两次独立测量一致）。手写
  三内核对照定位到真凶是 `sh[d]`（`d` 是循环变量）：局部数组被动态下标寻址
  时，编译器只能发 local memory 访问，抵消了 `&` / `>>` 的收益。改用
  `31 - __clz((int)shape)` 去掉数组后与 div **打平**（1.00×），说明这条优化
  本身没有净收益，pow2 分支已整体删除。以后写内核，小数组要么用编译期
  常量下标、要么完全展开，否则默认按 local memory 估性能。

- **分桶反向不是免费的**（5.302）：把反向按参数桶拆开，能让"桶归约"与
  "后续桶反向"重叠，但每个桶都要从损失重算一遍共同链式路径，桶数就是反向
  计算的倍数。因此 `overlap=True` 强制 `bucket_bytes > 0`，禁止逐参数一桶；
  桶应该按层大块切（少而大），否则计算量爆炸。
- **重叠归约只能用单线程 FIFO**（5.302）：集合调用要求各 rank 同序；桶的
  完成顺序由反向图执行顺序决定，各 rank 图相同所以顺序一致，但线程池的
  提交顺序取决于调度，一侧先发 A、另一侧先发 B 就会互相等死。`overlap=True`
  强制 `threads=1`，后台线程按提交顺序发送。
- **`backward(..., active=...)` 要传图的输出别名**（5.302）：传 loss 节点名
  （`v19` 之类）会报"active 里有图输出中不存在的别名"；构造 Trainer 时把
  用户给的输出名记住，分桶反向直接用它。
- **设备数组不要用 `isinstance(np.ndarray)` 判断**（5.302）：cupy 数组走
  `__cuda_array_interface__`；用 `np.asarray` 会把整份梯度拉回主机，正好
  抵消设备侧归约的收益。设备态 DDP 只读 `.shape` / `.dtype` 元数据。

- **投机循环要与会话生命周期解耦**（5.303）：把草稿 → 验收 → 提交抽成模块级
  `_speculative_loop`，让 `SpeculativeDecoder` 与
  `LMRunner.generate_speculative` 共用一份实现。分开写一定会分叉（停止符、
  奖励 token、提交块长的口径），而"投机 = 贪心"的等式只在两份口径完全相同时
  成立。
- **测试驻留时，草稿的 feed 不算数**（5.303）：`greedy_draft` 如果也走被记录
  的 backend，`fed` 里就会出现含权重的 feed，误判"驻留没生效"。草稿用裸
  backend，recorder 只记录会话自己的 execute。
- **`prime` 前缀可以做投机起点，但生成后必须清空**（5.303）：验收与提交都
  推进会话状态，`_advance` 返回的 state 已越过前缀；再保留 `_prefix` 会让
  下一次 `prime` 的错误不报或续接错位。
- **`lm` 与 `speculative` 的循环依赖用函数内导入打破**（5.303）：
  `speculative` 顶层依赖 `lm` 的 `_check_request` / `_prefill` 等，而
  `LMRunner.generate_speculative` 只需要 `_check_draft_tokens` /
  `_speculative_loop`；把后者放在方法体内导入，模块图保持无环。

- **换出必须同时释放页并清空块表**（5.304）：只拷副本不清块表，换出期间
  那些页会被别的序列领走，换入前的任何 `gather` 都会读到别人的数据。
  换入必须**重新领页**，不能沿用旧块表——页号只在块表里有意义。
- **换入失败要保持换出态**（5.304）：先领齐全部页再写回；页不够就抛错并
  原样保留主机副本，腾出页后可重试。半换入会同时占页与丢副本，是两种故障
  里最难排查的一种。
- **topk 的最大值初值要用 -inf 的位模式**（5.305）：`-3.4e38f` 作哨兵时，整行
  全是 `-inf` 的输入会同时不满足 `v > best` 与 `v == best`，一个元素都选不出来。
  用 `__int_as_float(0xff800000)`，配合 `v == best && j < best_i` 与
  `best_i = 0x7fffffff` 初值，`-inf` 行也能按小下标次序正常选出。
- **topk 的"已选"标记放动态共享内存，不要 `used[cols]` 字节表**（5.305）：
  一个 bool 数组把行宽钉死在 48 KiB 内；改成 `extern __shared__ int sel[k]`
  存 k 个下标后，行宽不再受限，只受 `4k + 4 KiB ≤ 48 KiB` 约束。
- **三个 topk 入口统一用 `void* outp`**（5.305）：values / mask 输出 `%T%*`、
  indices 输出 `int*`，签名无法一致；在 `extern "C"` 入口内各自转一次类型，
  device 函数保持一份，避免三份几乎相同的 k 轮选择逻辑各自漂移。
- **换出候选要跳过"已换出"和"长度 0"**（5.306）：LRU 循环里不跳过这两类，
  `_evict_one` 会返回"换出了一条"却没腾出任何页，外层重试循环看起来在推进、
  实际原地打转。管理器保证每轮至少换出一条真正占页的序列，重试次数才有
  "序列数 + 1"的上界。
- **pin 只约束自动换出，不约束显式 `evict`**（5.306）：服务层的约定是
  active 序列 pin、挂起序列 unpin；调用方明确要求换出时（`suspend(evict=True)`）
  越过 pin 是预期行为。把两者混成一个"不可换出"标志会让挂起与回收互相挡住。
- **解码步要"先算后写"**（5.306）：`step` 先执行单步图、再 `append` 写回，
  失败时序列长度与 K/V 都不变，重试同一步不会重复计数。写成"先写占位再算"
  会在页不足时留下半条序列。
- **`free` 要同时清 `_order` 与 `_pinned`**（5.306）：id 复用是常态，残留的
  使用顺序会让新序列"一出生就是最久未使用"，残留 pin 则让它永远不被换出。
- **"放手"和"腾出"必须分开算**（5.307）：页被多条序列共享时，`truncate` /
  `reset` / `swap_out` 返回"块表里放手了几页"会骗人。统一改成返回**实际回到
  空闲链**的页数（共享页只减引用），一条全共享的序列换出后返回 0。想让换出
  腾出容量就直接读这个返回值，别拿块表长度当容量。
- **拆页只拆被写到的页**（5.307）：追加落到全新页时不需要拆；落回共享的尾页
  才拆。整条 `fork` 时全拆等于没共享，而"写前不查引用"会让两条序列互相覆盖。
- **拆页的页数要进容量检查**（5.307）：`append` 必须把"新增页 + 要拆的共享页"
  一起和空闲页比，拆到一半失败会留下引用计数与块表不一致的缓存，比直接抛
  `PagedCacheFullError` 难查得多。
- **自动换出要跳过全共享序列**（5.307）：LRU 先搬走一条 `exclusive_blocks == 0`
  的父序列，腾出零页、再搬下一条，白多一次换出还抬高 `swaps_out`。用
  `exclusive_blocks` 预筛，保证每次自动换出都真的腾出页。
- **上层错误信息要指向本层的动作**（5.307）：缓存层说"先 swap_in"，但
  `PagedDecodeScheduler` 的调用方只认识 `resume`。调度器层先判一次换出态，抛
  "先 resume(rid) 再 fork"，比把底层术语透出去更好排查。
- **能广播 ≠ 能提出求和号**（5.308）：W8A8 的 `(int32(x) @ int32(w)) * sx * sw`
  要求激活 scale 沿 K 维恒定、权重 scale 沿 K 维恒定。`sx` 形状 `(B, K)` 虽然
  能广播到 `(B, K)`，但每列不同，乘到累加结果上就不再等于原来的点积——必须
  在 infer 处显式拒绝"沿压缩轴不是 1"的 scale，而不是静默当 per-token。
- **整数累加的溢出要当语义问题**（5.308）：`K * 127 * 127 > 2**31 - 1` 时
  int32 会回绕，而回绕结果依赖溢出行为，不能跨后端对拍。构图期（K 静态）与
  执行期各查一次，宁可拒绝也不"让它绕一圈"。
- **只有参考实现的新算子也要有 conformance 形态**（5.308）：`covered_ops`
  必须覆盖全部 IR 算子；设备端没有内核时，形态会被记成 refused，这是**显式
  拒绝**的正常路径，不要为了凑 executed 数量而在设备上退回 f32 累加。
- **同名相近的两套累加语义要分开立形态**（5.309）：`linear_i8` 是"读 i8 权重、
  反量化后走 f32 GEMM"，`linear_i8a8` 是"i8 输入、int32 累加"。K=512 的用例已
  证明两者数值不同，conformance 不能用一个覆盖另一个。
- **共享签名、分叉实现是跨厂商 int8 的正确姿势**（5.309）：CUDA 直接用
  `__dp4a`（sm_61+，V100 实测编译通过），HIP 的 hipRTC 不带 `hip_runtime.h`，
  用标量乘加。两条路都是精确整数运算，累加逐位相同——分叉的只是指令，不是语义。
- **设备端的形状校验不能省**（5.309）：IR 已保证 `x_scale` 是"前导维 + 1"，
  但设备执行也可能来自手工构图或旧序列化图；把 dtype / 形状 / 长度再查一遍，
  让错误报成语义错误而不是越界读。
- **整次 `execute` 的墙钟不能当内核吞吐**（5.309）：512³ 的中位 1.14 ms 包含
  图查找、传输与启动；文档里必须写清口径，否则就成了没有依据的"加速"。
- **"未接主干"有时是分类错误，不是欠债**（5.310）：`LMRunner` 的主干是 Mamba，
  没有 K/V，"把分页 KV 接进 `LMRunner`"本身就不成立。接主路径之前先确认主干
  有没有这个对象；没有就补在真正的主路径上（Transformer 增量解码），而不是硬塞。
- **新增一层不要改被复用函数的返回值面**（5.310）：`build_cached_decoder_step`
  的 `(inputs, y, new_kv)` 被多处解包，为词表头改元数会牵动所有调用方。给生成器
  单独一张 `(1,d)→(1,V)` 的小图、多一次 `execute`，换来零侵入——正确性优先时
  这笔交易划算。
- **生成闭环要自己持有 token 历史**（5.310）：分页调度器只记长度，`fork` 的
  前缀一致性校验需要 token 本身；由此暴露"fork 后 prompt 必须比父长一个 token"
  这类边界，写进 API 与报错文案，不要靠调用方猜。
- **"串联两个算子能算出来"不等于"能训练"**（5.311）：
  `dequantize_i8(quantize_i8(x))` 的前向就是假量化，但中间类型是 i8、
  `quantize_i8` 没有也不该有反向规则，训练图到这里就断了。前向等价时可以
  接受组合路径，**反向不可导时必须补独立算子**；设备端仍可复用那两个内核。
- **STE 不是数学导数，语义要钉在文档里**（5.311）：直通估计器让 `rint` /
  `clip` 几乎处处为零的解析梯度不挡训练，这是训练时的选择而不是求导结果。
  写清"梯度直通、饱和区不额外截断、scale 不接收梯度、学 scale 是另一条
  规则（LSQ）"，否则读代码的人会以为反向写漏了。
- **可学参数必须是图输入，不能是 `constant`**（5.312）：vjp 返回非 `None` 的
  梯度会写成对应输入的 cotangent；若那个输入是 `constant` 节点，cotangent
  到常量处按"零输入"被静默丢弃——不报错，训练就是不更新。给"参数"发梯度
  前先确认它是 placeholder，并把这条约束写进算子 doc 与测试。
- **前向相同、反向不同时，拆成两个算子而不是加属性**（5.312）：`fake_quantize_i8`
  与 `fake_quantize_i8_lsq` 的前向逐位相同，只差 vjp。用 `learnable_scale`
  之类的 attrs 也能实现，但"这个 scale 到底会不会被训练"就藏进了属性；
  两个算子名让 `backward(wrt=[s])` 从报错变返回梯度的差异直接写在图上。
- **外部权重格式自己解析，不为一个容器加依赖**（5.313）：运行期只依赖 numpy 是
  "参考后端在任意平台可用"的前提。safetensors 的头就是 8 字节小端长度 + 一段
  JSON，标准库足够；而且校验口径（头长上限、offsets 边界、字节数与 shape 相符）
  要按本项目的"显式失败"自己定，通用读取器的默认宽容度不一样。
- **装载不能猜名字、布局与精度**（5.313）：HF 的 `...q_proj.weight` 与本地参数名
  没有可推导关系；PyTorch `nn.Linear` 是 `(out, in)` 而本仓库 `x @ W` 是
  `(in, out)`。猜错的后果不是崩溃，是静默训出一个错模型——所以映射、转置、
  有损 dtype 都必须显式声明。另：先全量校验再 `dst[...] = ...` 原地写，
  避免失败时留下"一半新权重、一半旧初始化"。
- **分词器的分歧不会报错，只会让模型变笨**（5.314）：预分词边界偏一位、BPE
  合并顺序换了、特殊 token 被拆成字节，产出的 id 都"合法"，只是不是训练时那串。
  所以判据必须是 id 级对拍（往返、rank 顺序、`"  hello"` 的空白切法、`it's`
  的后缀），而不是"encode 出来看着像"。规则里 `\p{L}` 别用 Python `re` 近似成
  `[A-Za-z]`——那会让中文整段错位；用 `unicodedata.category` 的 `L*` / `N*`。
- **窄支持面优于近似实现**（5.314）：Llama-3 的 `Split` 预分词带一个会改切分
  边界的正则（数字按 1～3 位分组），忽略它就是拿别的分词器当自己的用。宁可
  显式报"不支持 Split"，也不静默产出"看起来能用"的 id。
- **远端 V100 的凭证与环境**（5.304 / 5.309 / 5.320）：两条线路同一个端口与
  密码，移动 `ssh root@223.109.239.36 -p 24432`、电信
  `ssh root@180.127.11.177 -p 24432`，账户 `root`（`vipuser` 也登记过），
  密码 `goobei9s`（旧密码 `hogheiW9` 已失效）。
  单卡 Tesla V100-SXM2-32GB（32768 MiB，compute_cap 7.0 / `sm_70`，驱动
  550.127.05），Ubuntu 22.04（内核 6.2.0-37）、python3.10.12 + numpy 2.2.6 +
  cupy 14.2.0，系统未装 nvcc。同步方式：本地
  `tar -czf`（排除 `.git` / `__pycache__` / `.pytest_cache`，含 `aetherflow
  tests benchmarks examples pyproject.toml verify_cuda.py`，约 1.37 MB）→
  paramiko SFTP 上传 `/root/af_latest.tgz` → `/root/afv3` 解压。上一台
  `223.109.239.32:20824` / `180.127.11.166:20824`（密码 `co7eeNie`、
  `/root/afv2`）已释放，别再用。
  SSH 偶发 `banner` 被重置，连接要带 3–5 次重试，别把一次失败当环境坏了。
  2026-11-28 复测：两条线路 `root` × `goobei9s` 均登录成功，是同一台
  `ubuntu22`（V100-SXM2-32GB / 驱动 550.127.05 / py 3.10.12 + np 2.2.6），
  `/root/afv3` 与 `/root/af_latest.tgz` 仍在。旧密码 `hogheiW9` 已失效。
  同日真机结果：`verify_cuda.py` 全部通过，全量 `3444 tests / OK（178 跳过）`
  （少的那 14 条是该机 torch 2.5.1 不在兼容矩阵、前端用例被
  `UnsupportedTorchVersion` 拒绝；修复前同一套是 `failures=2`，见 5.346）。
- **两条执行路径要逐条对齐检查**（5.320）：设备后端同时有逐节点 `invoke` 与
  计划期预绑定后的批量派发快路径。5.318 只在 `invoke` 里判 fp8，`_planned_kernel`
  只扫输入 dtype，于是 `cast`（输入 f32、输出 fp8）被预绑定、绕开检查，真机上
  表现为 "算错" 而不是 "拒绝"（`verify_cuda.py` 从 2 refused 变 2 failed）。
  预绑定条件必须与 `invoke` 的检查一一对应，**输入与输出都要判**；判不了就返回
  `None` 退回原路径，报错时机与文案不变。
- **NVRTC / hipRTC 源码只能是 ASCII**（5.325 / 5.346）：`device_shared.py` 的
  `_SRC` 里写中文注释，本地看不出来，真机上抛
  `UnicodeEncodeError: 'ascii' codec can't encode characters`，并被 conformance
  记成 `failed`（不是编译错误）。内核注释一律用英文，Python 侧的注释不受影响。
  5.325 只把旧模板加进白名单，5.346 新加的 fp8 / i8a8_zp 源码又踩一次——现在
  测试改成扫 `backends/**/*.py` 的 AST，凡含 `__global__ void` /
  `__device__ __forceinline__` / `extern "C"` 的字符串常量都断言 `isascii()`，
  白名单不再需要维护。
- **默认流与 `seg_stream` 之间没有隐式同步**（5.346）：分段 + 设备态训练里，
  边界值用过一次默认流的 D2D 写回、损失 D2H 却排在非阻塞的 `seg_stream` 上，
  顺序颠倒后读到上一轮的缓冲——真机表现是损失整体滞后一步，前向数值全对，
  很容易误判成"反向错了"。D2H 的源要么就是本段图输出（与前向 replay 同流），
  要么必须显式建跨流事件依赖。
- **秩 >= 3 的激活走 2D 内核要 reshape 回去**（5.346）：`linear_fp8a8_packed`
  把 `xq` 展平成 `(m, k)`、输出按 `(m, n)` 分配，忘了 IR 推导的是
  `(..., n)`；执行器写回时形状对不上，conformance 记成 `strictness`（抛了
  `ShapeMismatchError` 而不是 `BackendCapabilityError`）。内核只按线性索引写
  `m*n` 个数，形状不进内核，所以正确做法是**按输入前导维分配再 reshape 成
  2D 视图**传进去。
- **设备端 fp8 是 f32 载体**（5.325）：`cast` 到 f8 只把值舍入到格式格点，
  不省带宽也不省显存；`invoke` 与 `_planned_kernel` 只对 `cast` 放行，其它
  算子仍 refused。`_fast_step` 的量化标记要包含 `F8E4M3` / `F8E5M2`，否则
  图输出会跳过 `quantize`、真机表现为 failed。
- **fp8 的"格式"在设备端不可见**（5.327）：载荷是 f32 载体，内核从数组
  dtype 分不出它是 e4m3、e5m2 还是未量化的 f32。所以设备端**不能**靠 dtype
  兜底，只能信 IR 声明 + 写入侧的格点校验（`load_fp8_linear`）；`linear_fp8`
  的内核注释写死了这条分工。放行名单用共享常量 `FP8_OPS`（cast + 两个
  线性层），`invoke` 与 `_planned_kernel` 同源判定，别再各自维护一份。
- **1 字节 fp8 用 i8 位模式承载**（5.328）：`pack_fp8` 的输出是 `int8` 的
  **位模式**，不是整数——`-128` 就是码 `0x80`。设备端读 `unsigned char`
  再解码，主机侧比对必须先 `view(np.uint8)`；直接拿 int8 值去比码会在
  负码上差 256。`linear_fp8_packed` 不在 `FP8_OPS` 里（输出是 f32，图里没有
  fp8 dtype），但它的权重输入是 1 字节，必须进 `_INDEX_ARGS`
  （`{1}`），否则字节数推断会按 f32 算成 4 倍。
- **packed 路径只降存储，不降算力**（5.328）：V100 是 sm_70，没有 fp8
  tensor core，也不存在吃 1 字节权重的 GEMM；`af_linear_fp8_packed` 是
  每线程一个输出元素的朴素内核（逐元素解码 + f32 累加），速度与 f32 GEMM
  持平甚至略慢。要速度得换硬件，不是换内核。逐组 scale 与 W8A8 的打包
  激活都未接，构图期显式拒绝，别静默降级成逐张量。
- **真机脚本不要硬编码 SSH 密码**：本机执行策略会以"物化具体凭证"为由
  拒绝运行（哪怕凭证已在本文件里）。需要真机回归时先向用户明确说明风险并
  取得授权，或用用户自己的终端执行同步与验证命令。
- **W8A8 的连续量只有两路 scale**（5.329）：`linear_i8a8` 的 vjp 对 int8 码
  返回 `None`，`backward` 对码求导会抛 `NoGradientError`；梯度只送
  `x_scale` / `w_scale`（`sum_to` 归约到声明形状），bias 沿前导维求和。
  想训就显式用 `build_int8a8_linear_qat`，别在部署路径里偷偷给码加 STE。
- **逐组 scale 只能沿 K 分组**（5.329）：`linear_i8_group` 的 scale 形状
  `(K/G, N)`，`K` 与 `K/G` 必须静态且整除（`_check_group_params`）。沿 K
  逐元素变化的 scale 提不到 int32 累加外面——这是 `linear_i8a8` 拒绝逐元素
  scale 的同一条理由，不是没实现。设备端是 `dequantize_i8_group` + f32
  GEMM 组合，**没有专用内核**，别以为它比 `linear_i8` 快。
- **QAT 与部署只共享"格点"**（5.329）：`fake_quantize_i8` 与
  `quantize_weight` / `quantize_activation` 共用 RNE + 饱和，所以导出得到的
  int8 码逐位相同；但训练走 f32 matmul、部署走 int32 累加，末位可能差
  1 ulp。写文档时别说成"逐位相同"。
- **融合 epilogue 必须显式 RN**（5.329）：`linear_i8a8_zp` 的 bias 进内核后，
  `(float)acc * xs * ws + bias` 若让编译器发 FFMA，与"两颗内核各自 RN 舍入"
  会差 1 ulp。用 `__fmul_rn` / `__fadd_rn` 钉死；带 bias 与无 bias 两个入口
  共用 `af_i8a8_zp_acc`，累加体只能有一份。dp4a 仍延后：零点相减后不再是
  int8，要复用整数点积只能走 `P - zx*Sw - zw*Sx + K*zx*zw` 的展开，等有
  真机能对拍再动。
- **动态 per-token scale 的零 token**（5.329）：`amax == 0` 时 `where` 必须
  给 1.0；给 0 会被 `quantize_i8` 以"非正 scale"拒绝。整条链只用既有算子
  （`ge` / `neg` / `where` / `reduce_max` / `gt` / `div` / `quantize_i8`），
  没有新增内核，量化格点与 `quantize_activation` 逐位相同。
- **5.329 的真机债**：`linear_i8_group` 的 conformance、
  `af_linear_i8a8_zp_bias` 的编译与逐位、动态 scale 链在 V100 上均未验证；
  新增内核注释为 ASCII（沿用 5.325 的约束）。
- **bool 求和不叫求和，叫计数**（5.330）：`reduce_sum(mask)` 在 numpy 里会
  把 true 当 1 累加，读代码的人却以为在求和。5.330 起 `_infer_reduce` 在入口
  拒绝 bool（`reduce_max` / `reduce_mean` 同样拒绝，它们会退化成 OR / 比例），
  错误信息给出两条替代：判定用 `reduce_all` / `reduce_any`，计数先 `cast`
  到 f32。别再给 bool 开"参考端能跑就行"的口子——两端不一致比不支持更糟。
- **逻辑算子不猜"非零即真"**（5.330）：`logical_and` / `logical_or` /
  `logical_not` 只接受 bool，浮点输入直接拒绝并提示 `ne(x, 0)`。隐式转换在
  NaN 与负数上会与显式比较分叉，等调用方踩到再解释就晚了。设备端复用比较
  模板（`&&` / `||`）与一元模板（`lnot`），**没有新内核**。
- **bool 结果必须 raw store，方言按 dtype 自动选**（5.330）：`logical_*` 的
  输出是 1 字节 bool，走 store helper 会被按 float 语义写宽。CUDA / HIP 的
  `render` 现在自己判断 `_dtype_key(dtype) == "bool"` 并选 `BOOL_DIALECT`，
  调用点不必各自记住传方言；新增 bool 产出算子时只要走 `render` 就安全。
- **cast 跨 bool 没有梯度**（5.330）：设备端 f32↔bool 走 `src != 0` / 升 f32，
  f16 / bf16 必须经 f32 中转（直连 `__half` 会 Unresolved extern，bf16 的
  uint16 按数值读会变成位模式）。反向对"源或目标是 bool"显式抛
  `ValueError`——掩码不该进损失；`reduce_sum(bool)` 的反向同理（原先会静默
  把 bool 梯度传回去）。
- **bool 归约里的"和"只是计数器**（5.341）：`reduce_any` / `reduce_all` 复用
  `block_reduce_sum` 的骨架，判定必须在块内归约**之后**——逐元素阶段只能
  确定"全假"，"全真"要等所有元素加完。`all` 的等式"和 == 列数"要求求和
  精确，因此轴长超过 2^24 显式拒绝（float 的整数精确区间），`any` 与它
  同口径。
- **5.341 的真机债**：`reduce_any` / `reduce_all` 已进 `GPU_OPS` /
  `_BOOL_OPS`，但 CUDA / HIP 上的执行、逻辑组合与 bool cast 的设备路径仍只有
  源码级检查，V100 / gfx1100 未回归。
- **能力声明按"库能不能加载"，不按"路径有没有接"**（5.331）：
  `collective_support` 先前恒报 `device_allreduce=False`，理由是"路径没接"，
  但 5.228 / 5.244 之后库已能加载。声明与实际不符会让调用方永远不敢用设备侧
  路径。现在的判据只有一个：`nccl.vendor()` / `version_string()` 成功即 True。
- **默认值可以改变行为，但必须写进 DESIGN**（5.331）：
  `DataParallelTrainer` 的 `collective` 从 `"host"` 改成 `"auto"`，在有 NCCL
  的机器上会把既有调用的通信从主机搬到设备。这是有意的（设备态梯度本就在
  显存里），但"默认值变更"属于对外行为，必须在小节里点名，不能只藏在代码。
- **不静默降级是硬约束**（5.331）：设备侧不可用时抛
  `DeviceCollectiveUnavailable` 并给出 `device=False` / `collective="host"`
  的出口，而不是悄悄走主机中转——否则调用方会以为通信留在设备上，性能结论
  整体失真。
- **uid 分发先挂线程再初始化自己**（5.331）：`ncclCommInitRank` 阻塞到全员
  到齐，rank 0 若先初始化再分发，其余 rank 会在 `fetch_unique_id` 上白等到
  超时。顺序反过来才对；`world_size == 1` 直接返回 `_LocalComm`，单卡调试
  不该被"必须先装 NCCL"挡住。
- **切卡与 `ncclCommInitRank` 必须合并**（5.331）：`nccl.init_rank` 先
  `cp.cuda.Device(device)` 再建 comm。分开写的话，"comm 绑错卡"要到第一次
  集合调用才炸，错误现场离配置错误太远；没有 cupy 时直接抛 `NcclUnavailable`，
  不猜卡号。
- **5.331 的真机债**：本机没有 NCCL / RCCL，所有"有库"分支靠 mock 覆盖；
  `ncclCommInitAll` 多卡归约、`NcclDeviceCollective.from_env` 的 uid 分发与
  两卡数值用例均待授权真机回归。`overlap` 仍为 False（它声明的是设备态重叠），
  设备态强制 `bucket_bytes=0` / `threads=1` / `overlap=False`；主机态桶间并发
  已在 5.302，两者不是同一件事（5.338）。
- **可外提的前提是"纯"与"不读状态"**（5.332）：只按 `op.pure` 与 carried
  依赖判断；RNG 每轮重新采样、STATE / IO 有副作用，都不能外提，它们的
  消费者也不能——否则新体会引用一个留在体内的值。
- **常量不参与外提，但要跟着复制**（5.332）：`constant` 从 `invariant_nodes`
  里排除（外提它只会多一次每轮输入），但外提节点依赖的常量必须复制进
  preheader，否则少一条边；体内直接引用的常量就地复制，不变成循环输入。
- **外提值用原名接回**（5.332）：新体把外提值作为同名输入，carried 映射与
  输出别名因此都不用改，调用方也从 preheader 输出名直接对上。
- **重写后必须过 verifier**（5.332）：外提最容易出的事故是"新图少一条边"，
  而它看起来仍是一张合法 DAG；`split_invariants` 对 preheader 与新体各跑
  一次 verify，ERROR 直接抛。
- **写库与查库必须是同一个签名函数**（5.333）：执行期用
  `tuning.signature.block_signature` / `conv2d_signature`，离线脚本也必须用
  它们。手工拼 `{"work": 4096}` 这类字典很容易多一个键或把 tuple 留成
  tuple，结果是"库里有记录、运行时永远 miss"，且不会报错。
- **库里的坏值要报错而不是回退**（5.333）：配置记录等于"预置的
  `set_tuning`"。`block=96` 会被内核按 3 的倍数派线程，静默退回自动只会
  表现为"调优没生效"；`overlay` 对非正整数抛错，几何越界交给
  `plan_conv_tiled` 在执行前拒绝。
- **conv2d 只在三个旋钮全为 None 时查库**（5.333）：手动设过任意一项说明
  正在做 A/B；此时叠库里的值会分不清"这次改的到底起没起作用"。命中后用
  局部变量，不回写 `_conv_*` 字段。
- **反量化的输出不是 f8 载体**（5.342）：`dequantize_fp8_group` 的输出
  dtype 是 f32。用 f8 载体的话，执行器会在节点边界把
  `unpack(q) * scale` 二次舍入回 fp8 格点——`1.875 * 0.75 = 1.40625`
  被舍成 `1.375`，误差一整个间距（scale 不是 2 的幂时必然发生）。`unpack_fp8`
  本身保持 f8 载体，因为它只做位模式到格点值、结果仍在格点上。这条也决定
  了它不进 `FP8_OPS`：图里没有 fp8 类型，白名单只管带 fp8 载体的节点。
- **fp8 逐组与两端打包的收益在读带宽**（5.342）：`linear_fp8a8_packed` 的
  激活与权重各 1 字节，`linear_fp8_group` 的权重常驻 1 字节；解码都在寄存器
  里做，没有 fp8 tensor core，算力与 f32 GEMM 持平或更慢。`linear_fp8_group`
  在设备端还会物化一份 f32 权重副本（反量化 → sgemm），运行期显存峰值不降。
  三个新算子都没有 VJP 规则（量化权重与量化激活按冻结常量处理），设备端
  只做源码级验证，真机 conformance 待授权。
- **4 bit 的值与打包字节都装在 i8 里**（5.343）：不新增 `u4` dtype。值域
  0..15 的值是一个 i8，打包字节是 i8 位模式，与 fp8 的 pack / unpack 同构。
  加 0.5 字节类型会让所有既有内核多一条存储宽度分支，收益只是省掉显式的
  `pack_int4`。
- **unpack 必须先转无符号**（5.343）：`0xA5` 作为 i8 是 -91，直接算术右移
  会得到 -6；先 `(unsigned char)` 再取半字节才是 10。参考实现先
  `astype(uint8)` 再取位，设备内核用 `(unsigned char)` 读。
- **零点用 f32 承载而不是 i8**（5.343）：4 bit 的 zp 只有 0..15，两种承载都
  放得下；选 f32 是为了与 scale 同形同类型，设备内核直接按浮点读、形状校验
  只写一次。
- **4 bit 逐组只改量化粒度，不改算力**（5.343）：`linear_u4_group` 读的 `q`
  仍是每权重 1 字节（i8 承载 4 bit 值），反量化后走 sgemm，没有 int4 tensor
  core；存储减半要靠 `pack_int4` 离线打包，本版没有打包线性层，设备端还会
  物化 f32 权重副本。没有 VJP（量化权重按冻结常量处理），设备端只做源码级
  验证，真机 conformance 待授权。
- **表达式级设备 helper 必须由使用方"恰好拼一次"**（5.350）：新增的 `af_rem`
  起初拼进 `_F32/_F16/_BF16_HELPERS` 三块，`cast` 与比较族方言的 helper 是
  把三块**拼在一起**（`_CAST_HELPERS` / `_BOOL_HELPERS`），于是同一个生成
  单元里 `af_rem` 出现 3 次，NVRTC 报 `function "af_rem" has already been
  defined`，连带 `logical_and` / `logical_or` / `logical_not` / `reduce_all` /
  `reduce_any` 五条既有用例全部编译失败。本地没有 GPU、后端构造测试被跳过，
  只有真机 `verify_cuda.py` 暴露。现在三个 dtype 块只放"按存储宽度读写"的
  函数，表达式级 helper 由单 dtype 方言各追加一份、组合方言追加一次；核对
  手段是 `dialect.prelude(dtype).count("af_rem(")` 对 6 个方言 × dtype 全部
  等于 1（本地就能查）。
- **函数调用式算子不能塞进 `BINARY_OP`**（5.350）：`BINARY_OP` 是中缀拼接
  表（`a + b`），把 `atan2` / `remainder` 放进去会打印成 `a atan2f b`。单开
  `BINARY_CALL` 走 `Call`，由 `_binary_value` 统一分派；实参**不加** `Paren`
  ——`Paren` 只用于中缀表达式的优先级保护，套在函数实参上会让"生产源码与
  手写模板逐 token 相等"的对照用例失败。
- **`fmodf` 是截断取余，不是 floor 取余**（5.350）：C 的 `-7 % 3` 给 -1，
  而 numpy / PyTorch 的 `mod` / `remainder` 给 2（符号跟除数）。设备侧因此
  自加 `af_rem`：`r = fmodf(a, b)`，`r` 与 `b` 异号时补一个 `b`。HIP 的
  `fmod` 语义相同，同一份 helper 逐字复用。
- **`verify_cuda._run_extra` 统一按 `["y"]` 取输出**（5.350）：新用例把输出
  名写成 `out` 会报 `KeyError: 'y'`。`out` 在 `Graph` 里本身合法（只要不与
  输入重名），这是验证脚本的取用约定，不是算子缺陷；新用例的输出名保持 `y`，
  输入另起名（`a` / `b`）避开重名。
- **`repeat_interleave` 的源下标**（5.350）：输出轴被放大成 `steps·repeats`，
  源下标 `(o·steps + j/repeats)·inner + i`（`j ∈ [0, steps·repeats)`）。L2
  打印器不推断优先级，`o·steps + j/repeats` 这类嵌套 `Bin` 每一层都要显式
  `Paren`，否则 `j / repeats * inner` 会被左结合成 `(j/repeats)*inner` 之外
  的另一种切分。
- **f16 的像素读取必须走 `Load`**（5.351）：`_tap_at` 只返回 `Index`（下标
  表达式），裸解引用 `base[...]` 在 f32 下正常，在 f16 下读到的是 16 位存储的
  位模式（`1.0` → 15360），`verify_cuda` 的 f16 插值用例 ACTUAL 给出 48832
  这类数。正确写法是 `Load("base", _tap_at(...).index)`（卷积早已如此）。
  f32 的 conformance 全绿发现不了，只有真机 f16 用例能抓到。
- **内核局部变量不能与坐标变量重名**（5.351）：双线性权重起初叫
  `a/b/c/d`，与 `int c = (int)(t % C)` 撞名；L2 DSL 不查重，本地渲染"看起来
  对"，NVRTC 才报 `redefinition`。权重改 `wa/wb/wc/wd`；新内核命名先避开
  `c / h / w / idx / total`。
- **同一内核的两个编译变体共用符号名**（5.351）：`interpolate_bilinear` 的
  `align_corners` 两套源码都叫 `extern "C" void interpolate_bilinear(...)`，
  `_kernel(key, render, func)` 里的 `key` 只用于缓存分变体（`_half` / `_ac`），
  `func` 必须是源码里的真实符号名；把 key 当 func 传会在真机报
  `CUDA_ERROR_NOT_FOUND: named symbol not found`。
- **融合用例里的"否定结论"要和判据一起改**（5.352）：5.36 曾把"pre-norm 残差
  fanout == 2 因此不命中"写成结构断言钉在 `TestFusedPipelineOnBlockExtended`
  里；5.352 放开判据后这条用例立刻 FAIL。改融合判据前先 grep `fanout` /
  `不命中`，把断言改成新边界（只融合 norm、add 不吸收），否则旧结论会伪装成
  实现 bug。
- **fanout == 2 的"另一个消费者"必须排除自身**（5.352）：`_consumers` 只给
  引用计数，"另一个是 add"的判断要另建 id → 使用者列表的映射并 `u is not node`；
  只靠计数会把 layernorm 自己算成第二个消费者。
- **V100 上传脚本的参数**（5.351）：paramiko 连 `223.109.239.36:24432`
  （备线 `180.127.11.177:24432`），密码 `goobei9s`，远端解到 `/root/afv3`。
  走 tar.gz + SFTP，排除 `.git/__pycache__/.pytest_cache`；跑
  `python3 verify_cuda.py` 与 `python3 -m unittest discover -s tests -t .`
  （后者约 95 秒，tail -n 60 才能看到完整失败段）。
- **设备端的 `reshape` / `transpose` 都不承接 int8**（5.353）：CUDA 后端对 i8
  张量直接拒绝 reshape 与 transpose（"不做隐式降级：请在前端显式插入 cast"），
  而 `cast` 的源类型白名单里没有 i8。结论：int8 张量在图上**只能被
  `dequantize_i8_group` 消费**。要展平就在主机侧做
  （`np.ascontiguousarray(x.transpose(0, 2, 1)).reshape(...)`，1 字节/元素一次
  拷贝），图内只留反量化与 f32 的 reshape / transpose。
- **逐 token 逐头的 scale 要靠"组大小 = head_dim"承载**（5.353）：
  `dequantize_i8_group` 要求 q 是 `(K, N)`、scale 是 `(K/G, N)`，列方向必须
  完整给出。缓存按 `(T*D, H)`（D = head_dim、H = 头数）喂入，组大小取 D，
  正好让一行 scale 覆盖"一个 token 的一个头"的 D 个元素；换成 `(T, H*D)` 的
  布局找不到可用的组大小。
- **cuda 与 ref 的量化路径不逐位**（5.353）：两条路径的 f32 乘加次序不同，
  `cached_forward(quantize="i8")` 实测最大绝对差 `4.77e-07`（相对 `3.33e-05`），
  用 `assert_allclose(rtol=1e-5, atol=1e-5)`；写 `assert_array_equal` 会得到
  35/48 不匹配的假失败。
- **`cufftPlanMany` 的 `n` 与 numpy 形状同序，不是文档说的"n[0] 最内层"**
  （5.354）：V100（cufft 11.2）实测，`n = (10, 4)` 的结果等于
  `np.fft.fft2(x.reshape(10, 4))`，`n = (4, 10)` 才等于对原 `(4, 10)` 数组做
  二维变换。一维看不出差别（正反序相同），二维及以上会整体错位，最大绝对
  误差是 O(10) 量级而不是 1e-7。最小复现是**单 batch 二维**（`(4, 10)`、
  rows=1），不需要 batch 参与就能判断是布局问题还是 idist 问题。
- **`verify_cuda.py` 的失败项会被尾部截断掩盖**（5.354）：报告只打印末尾
  12000 字符，新加的用例排在前面时 `[FAIL]` 会被截掉，只能看到
  `result : FAIL`。定位用 `python3 verify_cuda.py 2>&1 | grep -n -i -B4 -A20 fail`
  （或先 `| head -n 120`），不要只看 stdout 尾部。
- **`cusparseSpMM` 的 alpha / beta 类型由 computeType 决定**（5.355）：
  computeType 是 `CUDA_R_32F` 时 alpha / beta 必须是 `ctypes.c_float`，
  传 `c_double` 会被按前半段位模式读，结果静默错。另外 f16 的**存储**类型是
  `CUDA_R_16F`、**累加**必须 `CUDA_R_32F`，两者不是同一个枚举，别再合并成
  一个 `dtype` 表。
- **库路径不能单独放开自研核不承接的 dtype**（5.355）：`sparse_linear` 的
  自研核只到 f16 / f32，cuSPARSE 也就不登记 f64——否则同一张图换个
  `sparse_impl` 会从"能跑"变成"报错"，实现优劣改变了算子承接面。

---

## 归约类内核的 block 上限改为 256（5.357，2026-11-28）

`plan_reduce` 原来把"一行一 block"的归约（sum / max / mean / softmax /
layernorm / rmsnorm）铺到 `BLOCK_MAX`（1024）线程。天数 MR-V100 实测这是
明确的反向选择：一行只有 cols 个元素，1024 线程时每 SM 只能驻 2 行，而
`block_reduce_*` 的折半树有 10 级 `__syncthreads`，行级并行度全被屏障吃掉。

把上限改成新增常量 `REDUCE_BLOCK = 256`，同形状实测（3355 万元素、f16）：

| 用例 | cols=1024 旧 | 新 | 提升 |
|---|---|---|---|
| layernorm | 1.62 ms / 124 GB/s | 0.62 ms / 325 GB/s | -62% |
| softmax | 1.45 ms / 93 GB/s | 0.63 ms / 212 GB/s | -56% |
| rmsnorm | 1.11 ms / 121 GB/s | 0.45 ms / 298 GB/s | -59% |

按实际扫描遍数折算：layernorm（3 遍读 + 1 遍写）410 GB/s、rmsnorm
（2 遍）429 GB/s，elementwise 的峰值是 420~436 GB/s——归约类在 256 线程下
只剩"多扫一遍"的差距。block 再降到 128 反而变慢（每线程串行链变长），
cols=256 的极窄行是 128 略好，但 256 只差 13%，不为此加分支。f32 同样以
256 最优或接近最优（cols=4096 时 512 略好 6%，不做 dtype 特化）。

**代价**：block 变小后每线程跨步处理 cols/block 个元素，求和顺序与原来的
1024 折半树不同（差异 ~1e-7）。一致性套件 `executed=146 refused=4
failed=16` 与基线同名同数（既有 fp8 / topk / bool 缺口），归约类
err 1e-8~5e-7；`test_plan.py` / `test_transformer` 相关本地测试全过。

## 归约类内核的寄存器缓存：整行只读一遍（5.358，2026-11-28）

5.357 之后归约类已经贴到带宽上限，但瓶颈转换成"扫太多遍"：softmax 3 遍、
layernorm 3 遍、rmsnorm 2 遍，每次都重读显存。

做法：`_reduce_cache(cols, block)` 在 `cols % block == 0` 且每线程元素数
不超过 8 时返回 `cols / block`；三个模板（`norm.layernorm_last`、
`norm.rmsnorm_last`、`reduce.softmax_last`）用 `ArrayDecl` 把值存进每线程
float 数组，后面的扫描直接读寄存器。softmax 连 `exp` 结果也存一份，省掉
第二次 `expf`。内核源码与 key 都按 cache 分档（`(op, dtype, cache)`），
不整除或更宽的行继续走逐遍重读。

天数 MR-V100 实测（3355 万元素 f16、block=256）：

| 用例 | 5.357 | 5.358 | 对最初 |
|---|---|---|---|
| layernorm | 0.651 ms | 0.362 ms | -78%（1.637） |
| softmax | 0.675 ms | 0.353 ms | -76%（1.457） |
| rmsnorm | 0.466 ms | 0.311 ms | -71%（1.079） |

折算有效带宽 370 / 380 / 431 GB/s，elementwise 峰值是 424~470 GB/s。

**数值不变**：缓存的 float 与"重新读 f16 再转 float"逐位相同，求和顺序
也没动。原生探针 v1/v2 对拍 `nbad=0`；真机 conformance 三项 err
1.2e-7 / 2.4e-7 / 4.8e-7。整包同步后一致性基线更新为
`executed=165 refused=10 failed=17`（失败全是既有缺口：fp8 / topk /
bool 归约 / remainder_floor / logical_not）。

**当时未覆盖**：`layernorm_residual_last` 仍是逐遍重读——5.359 已补齐。

---

端到端（单层图 LN→GEMM→GELU→softmax→+x→GEMM，`(64,512,1024)` f16，
两个 GEMM 走 cuBLAS）：最初 5.674 ms → block=256 后 3.647（-35.7%）→
寄存器缓存后 3.094（**-45.5%**）。注意这一层归约占比偏高（两个 1024³×
32768 的 GEMM 合计只约 1.4 ms），所以这是收益上限的口径；真实 LLM 层
还有 attention，GEMM 占比更高，端到端提升会按占比打折。

复测脚本见 `aetherflow_iluvatar/bench/op_bw_probe.py`（f16 各算子带宽表）。

## 残差归一化与首层卷积的两处补丁（5.359，2026-11-28）

**残差版归一化**：5.358 的寄存器缓存补进 `layernorm_residual_last(cache)`。
第一遍把 `Narrow(x + residual)` 的 float 值存进寄存器，后两遍不再重读两个
输入、也不再重算加法（与原来"每次重算再窄化"逐位相同）。天数真机
`(64,512,1024)` f16：**0.692 → 0.474 ms（-31.5%）**。

**首层卷积**：新增厂商门槛 `DeviceBackend.CONV_TILED_MIN_K`（默认 1，
其他后端行为不变），`_use_tiled_conv` 在 `k < CONV_TILED_MIN_K` 时直接
让给 im2col。天数设 32（C=3 的 3x3 是 K=27）。实测 `(32,3,32,32)→64`
f32：tiled 1.953 ms、im2col 0.393 ms、auto 改后 **0.382 ms（-80%）**。
C=4 的 3x3（K=36）仍在门槛之上，继续走分块。

一致性：`executed=165 refused=10 failed=17`，与 5.358 逐项相同；conv 用例
err 2.4e-7~3.8e-6。

---

## 融合 Adam：一个参数一次内核（5.360，2026-11-28）

**动机**：`Adam._update` 是纯 ufunc 组合，一次参数更新要发十几次小内核
（wd 乘加、两矩各两次、偏差修正、开方、除法、减参数）。参数小的时候
launch 开销压过算力，小模型单步能占到百分之几；天数上 2M f32 的元素级
A/B 里，逐元素路径 1.643 ms，而同样数据量的一次融合内核只要 0.132 ms。

**协议**：容器模块可选提供

```python
adam_update(param, grad, m, v, lr, beta1, beta2, eps, weight_decay, bc1, bc2)
```

原地更新 param / m / v。`bc1` / `bc2` 是这一步的偏差修正分母（`1-beta^t`），
由训练层算好传入——`t` 属于优化器状态，不该让内核猜。`_update` 用
`getattr(xp, "adam_update", None)` 探测，再用 `_fused_adam_ok` 检查四者
同 dtype、f32、连续；任何一项不满足就**静默退回**原逐元素路径。numpy
没有这个函数，主机态行为完全不变（`test_train` / `test_resume` /
`test_sharded` 96 项通过）。

**天数实测**（MR-V100，2M f32，含 weight_decay=1e-2）：

| 路径 | 每步耗时 |
|---|---|
| 逐元素 ufunc | 1.643 ms |
| 融合内核 | 0.132 ms（**12.4×**） |

精度：10 步后参数 max_abs = 2.98e-8（f32 舍入级，来自编译器的 FMA 收缩）；
Trainer 5 步设备态与主机态 loss 完全相同、参数差 0.0。

**CUDA 侧已接上（2026-11-29）**：`array_module` 对 cupy 数组返回薄代理
`_CupyOps`，只补 `adam_update`，其余属性经 `__getattr__` 转发给 cupy 本身——
直接给 cupy 模块挂属性会污染同进程里别人的命名空间。0.5B 一步 109.9 → 19.2 ms。
`RawKernel` 的标量必须显式传 numpy 标量（`np.float32` / `np.int64`）：cupy 把
Python float 当 float64、int 当 int32，签名错位会让后面每个参数整体偏移，结果
是一整片 NaN。HIP 侧已接上（2026-12-04）：`aetherflow/backends/hip/runtime.py`
提供同名模块级 `adam_update`，走 hipRTC 的同一条编译 / 装载路径（`function`），
源码与 CUDA 版逐行相同；标量同样显式 `np.float32` / `np.int64`。天数内核在
`aetherflow_iluvatar/iluvatar_af/runtime.py`，签名与上面一致。

---

## 训练步瓶颈：转置入 GEMM、单轴归约、HIP 融合 Adam（2026-12-04）

**复盘口径**（用户提供）：tiny LLM，d_model=128、2 层、seq=64、batch=4、
0.36M 参数，设备态每步只有数据上传与损失回读。4.03 ms/step、63.5 ktok/s；
forward 0.532 ms（13%）、backward 2.504 ms（62%）、Adam 0.648 ms（16%）、
其余 0.35 ms（9%）。反向图 620 节点：`mul` 106、`transpose` 101、`reshape` 100、
`reduce_sum` 56、`matmul` 55——瓶颈已不在内核，三条都在框架层。

**① 让 GEMM 直接吃转置视图（两个后端）**

- 判据从"前导维全为 1"放宽到"任意可切片的批量维"：
  `_is_gemm_matrix`（秩 >= 2、各维 > 0、f32/f16/bf16）、
  `_transposes_last_two`（perm 只交换最后两维、前导维原位）、
  `_batched_gemm_foldable`（两个操作数的批量维等于输出的批量维，或全 1）。
  旧实现只认 `(1, seq, d)`，训练里的 `(B, seq, d)` 整片漏掉。
- `_batched_transposed_gemm` 逐 batch 调二维 GEMM：用 `x[i:i+1].reshape(...)`
  取零拷贝视图（HIP 容器不支持整数索引），二维操作数直接传原对象；
  批次数上限 `_FUSED_GEMM_MAX_BATCH = 16`，超过或部分广播时返回 `None`
  回退原路径。输出按 batch 各写自己的切片，不共用一块二维缓冲。
- `gemm_transposed` 新增 `beta` 参数：`beta=1` 可在同一输出上累加，
  把 `Σ_b a_bᵀ b_b` 写成一组 GEMM。HIP 侧新增 `gemm_transposed`
  （`hipblasSgemm` / `hipblasGemmEx`，f32/f16）并置 `GEMM_TRANSPOSE = True`；
  CUDA 侧原来只有 `beta=0`，同步补上参数。

**② 自动微分不再为单轴归约插转置**

后端 `device_reduce._reduce_any_axis` 早就支持任意轴，旧注释「CUDA 只实现
最后一维」是过时的：

- `_sum_axis_keep` 直接 `reduce_sum(axis=axis, keepdims=True)`，删掉前后两次
  transpose（原来每个广播反向都整张量往返两趟）。
- `sum_axes` 单轴时直接 `reduce_sum(axis=..., keepdims=False)`。
- `sum_to` 在 `lead == 1`（只多一个 batch 维）时直接沿 axis 0 归约——这是
  `dW = Xᵀ @ dY` 之外 dW 对 batch 求和的主路径。

**③ 融合 Adam 省掉 weight decay 预算**

`Adam._update` 在融合可用时传**原始梯度**，wd 由内核自己算；旧写法先做
`g + wd*p` 等于每个参数白白多发两次内核，融合收益当场少一截。回退路径
仍然显式做 `g + wd*p`。HIP 的 `adam_update` 见上一节。

**实测（临时脚本，seq=64 / batch=4，同一构图）**

| 指标 | 改动前 | 改动后 |
|---|---|---|
| forward 节点 | 106 | 106 |
| backward 节点 | 593 | 593（mul 103 / reshape 76 / transpose 69 / reduce_sum 60 / matmul 55） |
| 计划组（`GEMM_TRANSPOSE=False`） | — | 553 组、69 standalone transpose、55 standalone matmul |
| 计划组（`GEMM_TRANSPOSE=True`） | — | 519 组、**34 个 transpose 被吸收**、35 standalone transpose、21 standalone matmul、60 reduce_sum |

节点数比用户的 620 / 101 / 100 / 56 / 55 略低，应是 vocab 或构图细节不同；
比例一致。剩余 35 个 standalone transpose 的 perm：`(0,2,1,3)` 16、
`(2,3,0,1)` 8、`(2,0,1)` 5、`(0,1,3,2)` 4、`(0,1)` 2；下游 reshape 25、
matmul 6、rope/slice/mul 4——多为 attention 头的 4D 布局转换，需要内核级
支持或跨节点融合，本轮不动。

**验证**：`tests/test_cuda_backend.py` 新增 batch>1 的闭包用例（逐 batch
写各自输出切片，两片不共享内存）；`test_cuda_backend` / `test_hip_backend` /
`test_plan` / `test_autodiff` / `test_train` 共 268 passed / 402 skipped /
54 subtests。全量（排除 `test_frontend.py`，本机 torch 2.4.1 不在兼容矩阵）
3246 passed / 464 skipped / 491 subtests。

**待办**：无 GPU 真机，HIP `gemm_transposed`（f32/f16）与 `adam_update`
只做了导入与属性探测，未跑数值等价；需要在同一配置上复测 4.03 ms/step、
backward 2.504 ms、Adam 0.648 ms 的前后对比。55 个小 GEMM 本身的数量与
效率未动。

---

## SSM / SNN 瓶颈复核（5.376）

两者的瓶颈不是一回事：SSM 是「节点很少、张量巨大」的访存问题，SNN 是
「张量很小、节点太多」的调度问题。用同一套手段会打偏。

**SSM：12 个节点、1.55 GB 中间张量。** 图静态统计（优化管线后）：
T=256 / B=8 / D=256 / N=16 每层前向写 198 MB、最大单张量 32 MB × 6；
T=1024 / B=4 / D=1024 / N=16 写 1.55 GB、256 MB × 6。12 个节点里 6 个在读写
同形 4D 张量，算力几乎为零，纯 HBM 搬运；反向还要再读写保存值。
`scan_linear` 的 chunked scan 已解决递推串行（内核本身 2.4–3.1×），
但 `exp(dt*A)`、`dt*B*x`、`h*C` 与 `reduce_sum` 仍是独立物化。

**SNN：2.9 MB 数据、约 136 次启动。** T=8 / L=3 / B=32 / H=128 稠密路径
优化后 187 节点、约 136 个内核组；事件 CSR 213 节点、约 162 组。
DESIGN 的实测（steps=8 / batch=4 / hidden=(64,64,64)）稠密 42 ms、事件
48–65 ms——这点 FLOPs 本该是微秒级，42 ms 全是 Python 派发与启动。
小尺寸下 CSR 的 offsets / build 固定开销比省下的乘加更贵。

**已落地（1）：SNN 稠密路径的 GEMM 合并。** `_lif_layer` 不再每步调一次
`matmul(x_t, w)`，而是先 `concat` 成 `(T·B,K)` 做一次 GEMM，结果按步
切片进 LIF。T=8 / L=3 时 matmul 24 → 3、新增 concat 3 个；节点总数
235 → 256（多出的 slice / reshape 是零拷贝视图，不产生内核），GEMM 启动
省 21 次。

**已落地（2）：`lif_seq` 时间维融合算子（2026-12-04）。** 接口
`lif_seq(x, v0, decay, threshold, alpha, reset) -> spikes`，`x: (T, *S)`、
`v0: (*S)`、输出 `(T, *S)`，时间维必须静态。语义与 `build_snn` 的逐步展开
**逐位相同**（`v_pre = decay*v + x_t`；`subtract` 时 `v = v_pre - thr*s`，
`none` 时 `v = v_pre`）。实现铺法：

- `ir/ops.py`：`_infer_lif_seq` 校验 dtype 一致 / `v0.shape == x.shape[1:]` /
  时间维静态 / `reset` 与 `alpha` 合法；`_ref_lif_seq` 用 numpy 沿 T 循环。
- `ir/grad_rules.py`：`@vjp("lif_seq")` 先在反向图重算整段 `v_pre`，再从
  T-1 倒推 `dpre = gt*w + dv*(1 - thr*w)`（subtract）/ `gt*w + dv`（none），
  `dv = dpre*decay`；`dx_t` 按步 reshape 后 `concat` 回 `(T, *S)`。
  三角窗权重抽成 `_surrogate_weight`，与 `spike` 共用。
- `lower/kernels/scan.py::lif_seq`：每线程沿 T 串行（`_flat_loop` 走 `elems`
  个后部元素），膜电位用 float 累加（f16 长序列不失真），`subtract` 由 host
  折成 0/1 参与乘法，避免每元素每步分支；HIP 由 `hip/codegen.py` 自动复用
  CUDA 模板。
- `backends/device_scan.py::_op_lif_seq` + `device_backend.py` 注册；
  `models/snn.py::lif_seq` 构图入口，`_lif_layer` 改为「一次 GEMM → 一个
  `lif_seq`」，每层 `spike` 节点数降为 0。

CPU 对拍：前向 `assert_array_equal`（`subtract` / `none` 两种 reset 均逐位
相等），`dx` / `dv0` 与展开路径相对 1e-6 一致；JSON 往返与 `verify` /
`verify_portable_only` 覆盖前反向图。`tests/test_snn.py` 64 passed /
1 skipped；回归批（plan / train / autodiff / conformance / lower_kernel /
models_extra / ssm）404 passed / 4 skipped。

**已落地（3）：`fused_selective_scan` 融合算子（2026-12-04）。** 接口
`fused_selective_scan(x, dt, A, B, C, D, h0) -> y`，`x/dt: (T, *lead, d)`、
`A: (d, n)`、`B/C: (T, *lead, n)`、`D: (d,)`、`h0: (*lead, d, n)`、
输出 `(T, *lead, d)`；模型入口 `models/ssm.py::build_selective_scan_fused`
（`D` / `h0` 缺省补零常量，图仍自包含）。时间维与 `A` 的 `(d, n)` 必须静态
（N 是内核数组长度），不支持 `reset`。

- 内核 `lower/kernels/scan.py::fused_selective_scan(states)`：一个线程负责一条
  `(row, d)` 链，`float h[N]` 留在**线程私有数组**里沿 T 推进；每步
  `a = expf(dt*A)`、`b = dt*B*x`、`h = a*h + b`、`acc += h*C`，最后写
  `out = acc + D*x`。只落盘 `(T, *lead, d)`，前向字节 1.55 GB → 约 34 MB。
  渲染结果核对过：`float h[4]` 在循环体内、`expf`、`h[n]`、`Dk` 乘法、
  `af_ld_f/af_st_f` 全部正确；HIP 经 `hip/codegen.py::__getattr__` 复用。
- VJP（`ir/grad_rules.py::_fused_selective_scan`）按"重算换显存"：
  `dh_y = dy ⊙ C`（**不含 h**）、`dC = Σ_d(h ⊙ dy)`，
  `dh = scan_linear_backward(a, dh_y)`；`h_prev = [h0, h_0..h_{T-2}]`
  由 `pad(h) + slice` 得到，`da = dh ⊙ h_prev`、`dh0 = a_0 ⊙ dh_0`、
  `du = da ⊙ a`；`ddt = Σ_n(du⊙A) + Σ_n(dh⊙B⊙x)`、
  `dA = Σ_{t,b}(du⊙dt)`、`dB = Σ_d(dh⊙dt⊙x)`、`dx = Σ_n(dh⊙dt⊙B) + dy⊙D`、
  `dD = Σ_{t,b}(dy⊙x)`。
- **教训（差点写错的地方）**：`y = Σ_n h_n C_n` 对 h 的伴随是 `dy⊙C`，
  对 C 的伴随是 `dy⊙h`，两者不是同一个张量；把 `dh_y` 直接归约成 `dC`
  会让 7 个梯度全错。另外 `sum_to` 只能对齐**后缀**维，去掉末尾的 n 要用
  `reduce_sum(axis=-1)`，去掉 d 用 `axis=-2`。
- CPU 对拍：前向与组合图四种 skip/h0 组合逐位一致；7 个梯度与组合图最大
  差 9.5e-7，且两者都已由中心差分独立验证；节点 13 → 1。回归批
  （ssm / snn / conformance / autodiff / lower_kernel）268 passed / 5 skipped。
- **教训**：`scan.py` 新内核漏 import `ArrayDecl` / `Call`，只在渲染时才
  暴露（IR 层注册与参考实现对拍不碰 L2）。以后新增内核必须真跑一次
  `render(..., np.float32)`。

**顺带修掉既有 bug：`spike` 的 VJP 漏乘上游梯度。** 原规则返回局部三角窗
权重 `w`，未乘 `ctx.g`，即 `y = mul(spike(x), 2)` 的 `dx` 只有 `w` 而不是
`2w`。此前只有 `test_snn_gradients_match_torch` 覆盖 spike 的反向，而它只对
w / bias 求导、不经 `spike` 节点，所以一直没暴露；`lif_seq` 与事件路径对拍时
才显形（dx 相对差约 0.49 = `decay`）。改为 `mul(ctx.g, w)` 后全部通过。

**评估后不做**：

- SSM 的 `mul(h,C) + reduce_sum` 换批量 matmul：N=1 的 strided-batched
  GEMM 会退化成 GEMV，小 N 下未必快于按行归约；无 GPU 也无法验证
  那 33% 访存收益。
- 事件 CSR 继续加码：小模型上已被本地数据证伪（负优化）。`build_snn_events`
  保持显式选择，默认稠密；不给自动切换阈值，避免小模型误用。

**真机验证（2026-12-04，WSL + ROCm 7.2.4 + DXG 直通）**：

- 环境：RX 7650 GRE（gfx1102）。WSL 里 `/dev/kfd` **不存在**但 `/dev/dxg`
  在；ROCm 7.2 的 HIP 走 `librocdxg`，必须 `HSA_ENABLE_DXG_DETECTION=1`，
  否则 `rocminfo` 直接 `hsa_init failed`。上轮"本机无可用 GPU"的结论只看
  `/dev/kfd`，是错的。另外 `HSA_OVERRIDE_GFX_VERSION=11.0.0`（gfx1102 伪装
  gfx1100）是 `Nucleus/ARCHITECTURE.md` 里 torch 路径的既有避坑记录；本仓库
  的 ctypes hip 不加也能跑，加上后 `sm_count` 仍为 1，两次独立进程测得前向
  15.3 → 12.4 ms、反向 196.6 → 168.7 ms，未做交替重复对照，只当提示。
  WSL 下 `nohup` 后台训练会随实例关闭被杀，长任务要留前台进程。
- 全量：`wsl -e sh -c "export HSA_ENABLE_DXG_DETECTION=1; cd /mnt/g/Cloumi/aetherflow
  && python3 -m unittest discover -s tests -t ."` → **3822 tests / OK（470 跳过）/
  88.7 s**。
- 数值：`fused_selective_scan` 前向 err 1.2e-7、`lif_seq` 两例 err 0；
  反向 7 个梯度与参考后端最大差 4.8e-7（小形状 f32）。大形状
  T=1024 / B=2 / D=1024 / N=16 前向 max abs diff 1.9e-6、梯度 3.1e-5。
- 性能（`execute` 含 H2D/D2H）：前向组合 50.9 ms → 融合 11.5 ms（**4.4×**），
  反向 197 ms → 178 ms（1.1×）。恒等图只搬 16 MB 就要 5.6 ms，WSL 的
  H2D 很慢；真实训练数据驻留显存时收益会高于此。
- 反向不变快是预期内：VJP 在 IR 层重建了 `a / b / h` 三个 `(T,...,D,N)`
  张量，工作量与组合图同构。要拿反向收益需要按 `(row,d)` 沿 T 倒走、
  用 block 归约 + atomic 累加 `dA/dB/dC/dD` 的融合反向内核。
- 逐 `wrt` 隔离证实了上面的判断：对 `D / C / h0 / B / x / dt / A` 分别单独
  `backward`，得到 168.7 / 161.1 / 165.9 / 173.9 / 171.9 / 168.1 / 166.5 ms，
  彼此差不到 8%，而前向只要 12.4 ms。原因是 `fused_selective_scan` 是**单节点**，
  它的 VJP 一次性返回全部输入梯度，`wrt` 裁剪无法在节点内部细拆——哪怕只
  要 `dD = sum(dy*x)`，也得先把 `a / b / h` 与反向扫描整段跑完。所以反向的
  优化点不是"哪个归约慢"，而是把这段约 165 ms 的固定成本整体搬进一个内核。

**顺带修掉的设备端 bug：`GPU_OPS` 漏声明。** `lif_seq` 与
`fused_selective_scan` 只注册了 `_op_*`、没进 `GPU_OPS`，真机构造后端直接抛
"注册了但没声明"。这个对账只在构造设备后端时执行，CPU 测试全部跳过，所以
连续两轮都没暴露。已补声明；并在 `tests/test_conformance.py` 加
`TestDeviceOpDeclarations`，用源码静态扫描 `r.register("...")` 与 `GPU_OPS`
对账，无 GPU 也能拦住同类回归。

**WSL 驱动坑：`hipDevAttrMultiProcessorCount` 返回 0。** `sm_count` 因此取
`max(1, 0) = 1`，auto_block 的 target_blocks 退化成 1。实测把 `sm_count`
手工改 32（rocminfo 的 CU 数）对 fused 前向没有可测差异：8×256 与 32×64 的
总 wavefront 都是 32，恰好铺满 32 CU。暂不为此加环境变量覆盖。

**后续**：

1. 反向融合内核（`fused_selective_scan_backward`）：一个线程沿 T 倒走，
   重算 `a / b / h` 并直接产出 `dx / ddt`，`dA / dB / dC / dD` 用 block 内
   归约 + atomic 累加。当前反向只有 1.1×，这是 SSM 训练吞吐的下一块。
2. 训练期 chunk 大小（128 → 256）需真机实测，先不改默认值。
3. 端到端：T=8 / L=3 的 SNN 与 SSM 层，量启动次数与 step 时间。


## 内核缓存与分发名（5.368，2026-11-28）

**cupy 接口事实**（照上游源码核实，别再猜）：

- `cupy.cuda.__init__` 顶层导入了 `compiler` / `function` / `nvrtc`，所以
  `cp.cuda.compiler.compile_using_nvrtc`、`cp.cuda.function.Module`、
  `cp.cuda.nvrtc.getVersion()` 都能直接用，不必额外 import 子模块。
- `Device().compute_capability` 返回**字符串**（`"70"`），不是 `(7, 0)`；
  解包成两个变量会 `ValueError`。
- `compile_using_nvrtc(source, options=(), arch=None)` 返回 `(bytes, mapping)`，
  `arch` 传字符串；`Module().load(blob)` 走 `cuModuleLoadData`，与
  `RawModule(code=...)` 是同一条路，只是编译与加载被拆开。
- `nvrtc.getVersion()` 返回 `(major, minor)`。

**PyPI**：`aetherflow` 已被无关项目 `aicodedao/aetherflow`（0.0.14）占用，
分发名改为 `aetherflow-ai`，导入名不变。发 `v*` tag 之前要先在 PyPI 上为
这个分发名配置 trusted publisher，否则 OIDC 发布会被拒。

**打包坑**：`license = { text = "Apache-2.0" }` 已弃用，要 PEP 639 的
`license = "Apache-2.0"` + `license-files`（setuptools ≥ 77）；`MANIFEST.in`
只影响 sdist，wheel 的内容完全由 `packages.find` 决定；sdist 2.4 MB 里
`DESIGN.md`（1.7 MB）是主要体积来源。

---

## 性能分解口径（2026-11-29）

**nsys 拆不了 CUDA Graph 的图内内核。** replay 的内核只在首次执行时被追溯
记录，之后每次 replay 没有独立时间戳。两条弯路都踩过：
按 `attention_fwd` 次数切步（48 次/步 → 每 24 次一步）会把 6 步当 2 步，
所有分项放大 3 倍（这就是"Adam 55.281 ms、873 次/步、占 54%"的错误来源，
`873 / 3 = 291` 才是真的）；按 `adam_update` 时间戳聚类切步，Adam 准了，
但图内内核全部落在窗口外。**结论：该场景只有图外的 Adam 能用 nsys 定量，
图内必须用 `grad_hook` 打点。**

**可信的分段与上限**（Qwen2.5-0.5B、seq 128、batch 1、f32、V100）：

- 整步 116.4 ms = 前向 + 反向 97.2 + 更新 19.3（5 次中位）。
- Adam 18.4 ms/步、291 次/步（每参数一次）、约 12.6 GB 读写 →
  822 GB/s ≈ V100 峰值 91%，已到带宽墙。
- 逐元素内核 1849 个/步（前向 170、反向 1679）；把链式融合广播规则放宽到
  `i % M` / `i / W` 只减 187 个（孤立单点：前向 61、反向 709），收益约 1 ms。
- 逐形状 cuBLASLt 约 1.2 ms。**f32 剩余空间合计 3～4 ms（3%）。**

**f16 在同形状下是负收益，别再当提速手段试。** AetherFlow 165.8 ms
（前向 + 反向 114.3、更新 51.5）对 f32 116.4；torch autocast 162.2 对
eager f32 146.7。原因：`128×896×896` 的 GEMM 填不满 V100 tensor core；
`master_weights` 每步多两次整参数量 cast、`GradScaler` 多一遍 unscale；
Volta 没有 TF32。`--dtype f16` 仅作可复现入口（默认 f32），换大
batch / 长 seq 必须重测。

---

## 首发（2026-11-29）

v0.2.0 已作为首个公开版本发布：

- **PyPI**：`aetherflow-ai==0.2.0` 已上传（`aetherflow_ai-0.2.0-py3-none-any.whl` +
  `sdist`），`twine check` 两项 PASSED，`https://pypi.org/pypi/aetherflow-ai/json`
  返回 `version=0.2.0`、`requires_python=>=3.10`。
- **tag**：annotated `v0.2.0` 指向 `c23c8ec`，已推送到 GitHub 与 gitee。
- **凭证**：PyPI token 由用户本人写入 `~/.pypirc`（`[pypi]` 段，`__token__`），
  值不在仓库里；该 token 曾在对话中出现，发布后应吊销并换成只授权
  `aetherflow-ai` 的 token。
- **CI**：tag 推送会触发 `publish` 作业。它走 OIDC trusted publishing，
  未在 PyPI 配 pending publisher 时该作业会失败；已上传的 0.2.0 不受影响，
  配好后 rerun 即通过（`skip-existing: true` 让重复上传变成 no-op）。
- **发布说明**：中英双版在 `dist/RELEASE_NOTES_v0.2.0.md`（`dist/` 已忽略），
  供 GitHub / Gitee 的 Release 页面粘贴——本机 git 凭证不能建 Release，
  需要额外 token。

---

## CI 的 3.10 门禁（2026-11-29）

tag `v0.2.0` 那次 run 里「正确性（Python 3.10）」红、3.11 / 3.12 绿，失败步骤是
「单元测试（带覆盖率）」。Actions 日志匿名读不到（`/actions/jobs/{id}/logs`
返回 403，check-run 的 `output` 为空），改在 V100（Linux，Python 3.10.12）上复现：

- 干净 venv 只装 `numpy`，跑 `python -m unittest discover -s tests -t .` →
  3806 个用例全绿。**与代码、测试无关**，之前 `8deed61` 修的两处只是另一件事。
- 按 CI 原样装上 `coverage` 再跑，立刻报
  `Can't read 'pyproject.toml' without TOML support. Install with [toml] extra`
  并以非零码退出。

根因：`pyproject.toml` 里有 `[tool.coverage]`，coverage 读它需要 TOML 解析器。
3.11+ 用 stdlib `tomllib`，3.10 没有，必须装 `tomli`；CI 装的是裸 `coverage`，
所以在 3.10 上必红、3.11 / 3.12 必绿。修复是把 `cpu` job 的依赖改成
`python -m pip install numpy "coverage[toml]"`——`tomli` 这一依赖只在 <3.11
生效，3.11 / 3.12 不会多装东西。改完在 V100 上按同一命令复跑：3806 个用例 OK，
`coverage report` 正常出表。

教训：**门禁命令与门禁环境要在最低支持版本上先跑一遍**。本地 Windows 3.10
早先也报过同一句 `Can't read 'pyproject.toml'`，当时被当成"pip 太旧"绕过，
其实那是根因本身。

修复推上去后，`d53febb` 的 run 里「正确性（Python 3.10 / 3.11 / 3.12）」三个
作业全部 success，tag 以来的 CI 红灯清零。

---

## 发布通道（2026-11-29）

**已恢复**：同日晚 `git push origin main`（`d255943..c23c8ec`）与 `v0.2.0` tag
均推送成功，本节以下内容作为当时的故障记录保留。

**再次中断后已恢复（同日稍后）**：CI 3.10 修复的三个提交（`6797a8d` /
`6998976` / `d53febb`）先只落到 gitee——GitHub 侧连续 `Connection was reset` /
`port 443 after 21000 ms`。排查结果：本机 DNS 把 `github.com` 解析到
`20.6.7.17`（该 IP 在当前网络不可达），而 `github.com:22` 与
`ssh.github.com:443` 可连、`140.82.112.4:443` 也可连；但本机 SSH key 未注册到
GitHub（`Permission denied (publickey)`），所以只剩 HTTPS。

开代理后一条命令即通（**不要把代理写进全局配置**，梯子关掉后会让所有远端操作失败）：

```bash
git -C g:\Cloumi\aetherflow -c http.proxy=http://127.0.0.1:7890 push origin main
```

代理端口从注册表读 `HKCU\Software\Microsoft\Windows\CurrentVersion\Internet
Settings` 的 `ProxyServer`（本次为 `127.0.0.1:7890`），再用 `netstat` 确认在
LISTENING 上；git 不读系统代理，必须显式注入。

本机到 `github.com:443` 的连接被重置（`Failed to connect ... port 443 after
21080 ms`），系统代理开关是关的（`ProxyEnable=0`，配置里写着 `127.0.0.1:7890`
但该端口没有监听），常见代理端口（7890 / 7897 / 1080 / 10808 / 8080 / 20171）
全部不通。所以在 GitHub 恢复前，提交只能落到 gitee：

- 推送：`git push gitee main`（同一份 main 的镜像）。
- 远端验证：`git fetch https://gitee.com/xy--yd/AetherFlow.git main -q &&
  git reset --hard FETCH_HEAD -q`（远端 `/root/af_perf` 就用这条，不要用
  `git fetch origin`）。
- 恢复后补推：`git push origin main`；本地领先几个提交以 `git status -sb`
  的 `ahead N` 为准，不要凭记忆。

---

## 融合反向 `fused_selective_scan_backward`（2026-12-04）

**动机**：前向融合后只剩 `fused_selective_scan` 12 ms 级，但反向仍是组合图，
固定成本 300 ms+。目标是把「重算 + 伴随」收进内核，只保留一次 h 的 HBM 往返。

**结构**（两个内核 + 一个打包输出）：

- 主内核 `fused_selective_scan_backward_source(states)`：线程铺法与前向一致
  （一个线程一条 `(row, d)` 链）。阶段 1 正向重算 `h` 落 `hbuf`；阶段 2 倒扫，
  `dh_t = dy_t·C_t + a_{t+1}·dh_{t+1}`，直接读写 `dhbuf[t+1]`，寄存器里只留
  `anext[n]` / `dAl[n]`，同时写 `dx` / `ddt` / `dh0`，并把 `dA` / `dD` 原子累加。
- 归约内核 `fused_selective_scan_backward_reduce_source(states)`：`dC`/`dB` 要沿
  `d` 求和，另铺 `(t, row, lane)`，一个线程读 `d` 的一段，累加后原子写回。
- **打包单输出**：IR 节点只允许一个输出，所以按
  `dx | ddt | dA | dB | dC | dD | dh0` 拼成一维，VJP 里用
  `slice(dim=0) + reshape` 拆成 7 个梯度。段长与总长由
  `_fused_scan_bwd_layout` 统一算，算子 infer / 参考实现 / 设备层三处必须一致。

**真机性能**（RX 7650 GRE / gfx1102，T=1024, B=4, D=1024, N=16, f32）：

| 版本 | 反向耗时 | 备注 |
|---|---|---|
| 组合图反向 | ~320–350 ms | 基线 |
| 融合反向（首版） | ~200–248 ms | 只快 ~35% |
| 融合反向（归约修好） | **~70 ms** | 主内核 8.5 ms + 归约 5.6 ms |

**当前真机性能总览（2026-12-04，RX 7650 GRE / gfx1102，f32，`be.execute` 墙钟最小值）**：

| 模型 / 配置 | 前向 | 反向 |
|---|---|---|
| SSM 融合 T=1024,B=4,D=1024,N=16 | **15.9 ms** | **70 ms** |
| SSM 组合图 同配置 | 97.8 ms | 332 ms |
| SNN T=8,B=32,in=128,h=(256,256,256),cls=10（逐节点） | 4.6 ms | 9.0 ms |
| SNN 同上（`graph_mode="auto"`） | **1.55 ms** | **2.81 ms**（设备态 1.36） |
| SNN T=16,B=64,in=256,h=(512,512,512),cls=10（逐节点） | 10.3 ms | 23.3 ms |
| SNN 同上（`graph_mode="auto"`） | **2.06 ms** | **4.71 ms**（设备态 3.01） |

- SSM：融合相对组合图前向 6.2×、反向 4.7×。
- SNN：融合反向落地后小配置反向 **80 → 2.81 ms（约 28×，逐节点模式 9.0 ms /
  8.9×）**，大配置 252 → 4.71 ms（约 53×，逐节点 23.3 ms / 10.8×）。
  节点数 1054 → 72，详见下面「SNN 反向融合」一节。

## SNN 反向融合 `lif_seq_backward`（2026-12-04）

**动机**：`lif_seq` 前向已收成一个内核，但它的 VJP 仍是逐时间步展开的图——
T=8 的单层反向就是 272 个节点（`constant` 73、`mul` 63、`sub` 31、`reshape` 24、
`add` 24、`relu` 24、`slice` 16、`neg` 8、`spike` 7）。整网反向 1054 个节点、
78 ms，其中内核真实算数不到 1 ms，其余全是逐节点派遣与中间张量。

**结构**（一个新内核 + 打包输出）：

- `lif_seq_backward_source()`（`lower/kernels/scan.py`）：线程铺法与前向一致
  （一个线程一条尾元素链）。阶段 1 正扫重算 `v_pre` 写进 `vpbuf`
  （`steps*elems`，x dtype）；阶段 2 倒扫 `dpre_t = g_t·w_t + dv·local`，
  `dx_t = dpre_t`、`dv = dpre_t·decay`，最后把 `dv` 写进 `dv0` 段。
  - 三角窗权重 `w = max(0, 1-|vp-thr|/alpha)/alpha`；`|d|` 用分支写，避免
    `sqrt(d*d)` 在 `d=0` 的 0/0。
  - `reset='none'` 用 `local = 1 - thr·w·subtract` 的 `subtract∈{0,1}` 表达，
    内核里没有分支。
- **打包单输出**：`dx | dv0` 拼成一维，VJP 里 `slice(dim=0) + reshape` 拆成
  两个梯度（`seg = prod(x.shape)`，`dv0` 段长 `prod(tail)`）。
- 配套：`ir/ops.py` 的 infer + numpy 参考、`cuda/codegen.py` 的 `*_source`
  （HIP 经 `hip/codegen.py` 的 `__getattr__` 自动复用）、`device_scan.py` 的
  `_op_lif_seq_backward`（分配 `vpbuf` 与打包输出）、`device_backend` 注册、
  `device_shared.GPU_OPS` 双向声明、conformance 两条用例。

**顺带清掉稠密路径的“切 T 份再拼回去”**（`models/snn.py::build_snn_network`）：
时间轴现在以 `(T,B,K)` 整块张量在层间流动，`reshape → GEMM → reshape →
lif_seq → reshape`，读出用一次 `reduce_sum(axis=0)`（与 `mean_rate` 逐位同义，
稠密 vs 事件网络的 `assert_array_equal` 仍然通过）。前向节点 96 → **24**。

**真机数据**（同配置 T=8,B=32,in=128,h=(256,256,256),cls=10）：

| 版本 | 前向节点 | 反向节点 | 反向（逐节点） | 反向（graph auto） |
|---|---|---|---|---|
| 逐时间步 VJP | 96 | 1054 | 78.2 ms | — |
| 融合 `lif_seq_backward` | 96 | 259 | 27.6 ms | 3.04 ms |
| 再叠「整块时间轴」 | **24** | **72** | **9.0 ms** | **2.81 ms** |

单层 `lif_seq`（T=8,B=32,N=256）反向：272 节点 / 15.02 ms → **6 节点 /
1.35 ms**（设备态 1.13 ms）；`dx` / `dv0` 相对误差 5.0e-7 / 3.1e-7。
整网梯度与参考后端 worst rel diff 1.3e-5（GEMM 累加顺序），前向 7.6e-6。

**踩坑**：

1. `vpbuf` 必须落 `v_pre` 而不是脉冲：`reset='subtract'` 时 `v_pre` 无法从
   脉冲与末态反推（多个 `v_pre` 映射到同一 `v`）。
2. 参考实现里 `w` 用 `np.maximum(0.0, 1-|d|/alpha)/alpha`；`np.abs` 与内核的
   分支写法在 `d=0` 处同值，但不要在核心里写 `sqrt(d*d)`。
3. `reduce_sum` 的属性名是 `axis`（不是 `dim`），`keepdims=False` 才能直接
   得到 `(B,N)`。

**关键踩坑（按影响排序）**：

1. **归约内核慢 25 倍的真因**：`states` 写成运行期 `Scalar` 时，内层
   `for (n < states)` 不展开，`float dc[16]` / `db[16]` 被动态索引打到
   **local memory**，一次归约 150 ms。把循环边界改成编译期字面量
   （`ns = Num(str(states))`）后降到 5.6 ms。**凡是模板参数能定死的循环，
   边界就用字面量，不要用同名 Scalar**。主内核 `h` / `anext` / `dAl` 同样
   做了这个替换：数值不变，但端到端仍在 65 ms 左右——它只有 4096 个线程，
   瓶颈已经在串行依赖与图执行的切片/回传，而不是 local memory。
   前向 `fused_selective_scan` 一并替换（顺带把 `i % dims` / `i / dims` 提到
   时间循环外）：真机 18.1–18.9 ms → **15.2–15.8 ms**（约 15%）。
2. `Bin` 渲染不加括号：复合操作数必须手动 `Paren`；`Cond`（三元）同样要外层
   `Paren`，否则 `x * cond ? a : b` 优先级错。
3. `hp` 的时间步长是 `elems * states`，不是 `states`；取相邻 t 时必须
   `hp ± elems*states + n`。
4. `ddt` 段偏移是 `seg = elems * steps`，不是 `elems`。
5. `_flat_loop(count=...)` 的 `count` 名必须在 params 里有对应 `Scalar`，否则
   渲染出未定义变量（`work` 那次）。
6. IR 单输出限制是硬约束，不要试图让算子返回多输出。

**WSL 真机运行模板**（本机 WSL 有 GPU，走 DXG 直通；细节见
`g:/Cloumi/Nucleus/ARCHITECTURE.md`）：

```bash
wsl -e sh -c "export HSA_ENABLE_DXG_DETECTION=1; \
  export HSA_OVERRIDE_GFX_VERSION=11.0.0; \
  export PYTHONPATH=/mnt/g/Cloumi/aetherflow; \
  cd /mnt/g/Cloumi/aetherflow && python3 <script>"
```

- 漏掉 `HSA_ENABLE_DXG_DETECTION=1` → `hipInit 失败（code=100）`。
- HIP 后端没有 `be.synchronize()`；用
  `from aetherflow.backends.hip import runtime as hip_runtime; hip_runtime.synchronize()`。
- 计时脚本里 numpy 输入要先 `cp.ascontiguousarray` 成设备数组，否则内核参数
  打包报 `内核参数类型不支持：ndarray`。
- 不要把复合命令交给 `Select-Object -First N`，会提前关管道让 wsl 进程 exit -1；
  用 `grep` / `tail` 在 wsl 内过滤。

---

## 版本记录

| 版本 | 日期 | 摘要 |
|---|---|---|
| v0.2.0 | 2026-11-29 | **首个公开版本**：已发布到 PyPI（`aetherflow-ai`）并打 tag；LLM 训练主线（Llama / Qwen2、从零预训练、全参 SFT、LoRA）；跨卡一致性表 |
| v0.1.0 | 2026-11-20 | 内部里程碑（未打 tag、未发布）：IR / 参考执行器 / 自动微分 / 训练与推理闭环 / CUDA 与 HIP 后端 / 一致性套件 |

---

## HelixLM 训练性能优化（2026-12-04，进行中）

**目标**：极致优化 `Nucleus/nucleus/text/helix_af.py` 构图 + aetherflow 设备态训练的每步耗时。
本机只有 WSL ROCm（RX 7650 GRE / gfx1100，RDNA3），绝对 ms 不能与 A800/V100 直接比，
只能做本机 A/B。

**已落地改动（6 个文件，全部未提交）**：

1. `aetherflow/train/loop.py`：反向图接 `backward_pipeline()`（形状噪声消除 / 常量折叠 /
   交换律 CSE / DCE）。反向 1798 → **1517** 节点（-15.6%），梯度输出名完整保留。
   segments（CheckpointPlan）分支尚未接 pass。
2. `aetherflow/passes/simplify.py`：`SimplifyShapeOps` 新增「对长度为 1 的轴归约是恒等」
   规则（keepdims=True 且轴长 1 → 直接 remap）。
3. `aetherflow/lower/kernels/misc.py` + `lower/kernels/__init__.py`：新增 `pad_add()`
   L2 内核描述，一个线程摊平输出，`out = y + (在 pad 区间内 ? x : 0)`；三元必须
   `Paren` 包裹。新增 `Load` 导入。
4. `aetherflow/backends/cuda/codegen.py`：新增 `pad_add_source()`（HIP 经
   `hip/codegen.py` 的 `__getattr__` 自动复用）。
5. `aetherflow/backends/device_plan.py`：新增 `_ChainView`（给 `_planned_chain` 的最小
   视图）、`_merge_pad_add`（`group_nodes` 链尾调用，pad 单节点组 + 紧随其后、
   首节点为 add 的单消费者组，形状一致、pad 输出不是图输出）、`_planned_pad_add`
   （绑定 `group.fused`：一次 pad_add 内核 + 可选复用 `_planned_chain` 跑后面的链）；
   `_prepare_plan` 增加 `pad` 分支，`invoke_group` 特例判断扩为
   `("conv2d", "transpose", "pad")`。

**已验证数据（本机 HIP，图捕获 `graph_mode="auto"`，3 轮取最小）**：

| 档位 | 节点 | 参数 | 基线 | 优化后 | 降幅 |
|---|---|---|---|---|---|
| vocab 4096 / embed 32 / layers 2 | 254 | 0.280M | 9.877 ms | **8.845 ms** | -10.4% |
| vocab 8192 / embed 192 / layers 4 | 502 | 4.341M | 33.6 ms | **27.945 ms** | -16.8% |

大档分段（replay）：fwd 5.96 / loss_d2h 0.21 / bwd 20.47 / update 2.09 ms。
结构归因：反向 1291 个真实 kernel、~18.6us/kernel，瓶颈是 kernel 数（launch）。
融合候选：pad→add 112、mul→reduce_sum 86、add→add 68（未相邻）、
reduce_sum→reduce_sum 36（第二个是长度 1 轴的 no-op）。

**pad_add 融合验证（2026-12-05）**：

- 微图（2x3x4 pad dim=1 before=2 after=1 + add）：`groups=1 pad_led=1 lens=[2]`，
  与 `np.pad` 对拍 `max|diff| = 0`，融合内核数值正确。
- 小图（反向 785 节点）：pad 组 60（len=2 的 40、len=1 的 20），fused = 40。
- 大图（反向 1305 组）：`pad_led=121`，实际命中 **80** 组；关闭融合时
  `total=1385`。命中数少于估计的 112，是因为前两步合并改变了分组。
- 同会话交替 A/B（20 步 × 3 轮取最小）：ON 29.755 / OFF 30.272 / ON 29.616 ms；
  三步 loss 依次 0.076526 / 0.076527 / 0.076529（梯度一致）。
  **收益仅 -1.5% ~ -2%**，即 80 个 kernel 只省约 0.5 ms。
- 结论：`graph_mode="auto"` 下 fwd/bwd 各一次 hipGraph replay 已生效，
  单 kernel launch 的 CPU 侧成本已被吃掉；剩余约 29 ms 主要是 GPU 侧小 kernel
  的固定开销与访存带宽，**"减少 kernel 数"这条路的边际收益很低**。
  下一步要提收益，得减少**物化张量**和**关键路径上的串行段**，而不是继续做逐元素
  链融合。

**回归**：`pytest tests --ignore=tests/test_frontend.py -q` → 3261 passed /
466 skipped / 495 subtests passed（总计 3727，与基线同）；`test_passes` /
`test_plan` / `test_train_loop` / `test_loop_ir` / `test_conformance` /
`test_lower_kernel` 单独跑 379 passed。

**后续候选（按预期收益排序，均未实施）**：

1. `slice(pad(x))` / `pad` 与视图算子的代数抵消：窗口注意力每条通路一次
   `pad` + W 次 `slice`，前向 2 组、反向更多；若能在 IR 层直接改写成
   "越界读返回 0"的带上界判断的视图，可同时省掉物化与 kernel。
2. `mul → reduce_sum` epilogue 融合（86 处）：省的是中间张量 `[B,H,T,W,hd]`
   的写入/回读，属于带宽优化而非 launch 优化，值得做。
3. SSM `hs` 物化：`[B,T,D,N]` 的扫描输出整块写回再被 `mul(cv)` + `reduce_sum`
   读走。若把 `reduce_sum(cv * hs)` 折进 scan_linear 的 epilogue，可省一次
   整块写 + 读（大档 D=192, T=64, B=8, N=8 → 每层 3.1 MB × 2 次访存）。
4. `_band` 的 W 次 slice + concat 若改成一次 strided copy，可合并 W 个 kernel；
   但需要后端支持带 padding 的 strided gather。

**临时脚本（已按规则删除，重建要点）**：

- `Nucleus/_tmp_helix_bench.py`：`importlib.util.spec_from_file_location` 按文件加载
  `helix_af.py`；`build(vocab, embed, layers, batch, seq, d_state, n_scales, window,
  n_heads)` 构图 CE loss；`init_params`（`_b`→0、`ln_w`/`ln_f_w`→1、`a_log`→log(1..n)、
  `d_w`→1、其余 N(0,0.02)）；`Trainer(g, store, Adam(...), backend=HipBackend(
  graph_mode="auto"), output="loss", device_state=True)`；warmup 3 + 3 轮 × steps 取最小；
  分段计时 `_fwd_plan.run_device` / `_host_async` / `_bwd_plan.run_device` / `_update`。
  另有 `--static`（op 计数、单消费者 op 对）与 `--diag`（transpose 可折性、形状样例），
  以及本轮新增的 `--seg`（fwd / loss_d2h / bwd / update 分段计时）、
  `--micro`（单个融合内核的 total / inner_launch / pack_wrap 细分）、
  `--probe`（打印跨步的 param / grad / 动量指针，用于判断能否缓存调用计划）。
  两档参数：小档 `--vocab 4096 --embed 32 --layers 2`，大档
  `--vocab 8192 --embed 192 --layers 4`，其余 `--batch 8 --seq 64 --d-state 8
  --n-scales 2 --window 8 --n-heads 4`。
- 真机命令：
  `wsl -e sh -c "export HSA_ENABLE_DXG_DETECTION=1; export HSA_OVERRIDE_GFX_VERSION=11.0.0;
  export PYTHONPATH=/mnt/g/Cloumi/aetherflow:/mnt/g/Cloumi/Nucleus;
  cd /mnt/g/Cloumi/Nucleus && python3 _tmp_helix_bench.py --vocab 8192 --embed 192
  --layers 4 --batch 8 --seq 64 --steps 20"`。
- `Nucleus/_tmp_pad_diag.py`：仅做融合命中诊断（构建反向图 → 分组 → 统计）。
- 注意：`TelemetryRecorder` 的逐节点 GPU ms 在 WSL 上严重失真，只能看 op 计数与形状；
  大档单次 20 步波动可达 ±15%，必须 3 轮取最小值。

**Adam 更新段优化（2026-12-05）**：

`--micro` 细分把"单次 Adam 调用 41µs"这个旧结论推翻了：真正的
`hipModuleLaunchKernel` 只有 **3.7µs**，其余 **18.7µs 全在 Python 侧**——
每次调用重算源码摘要查表、重建 12 个 ctypes 实参对象。旧数字是计时干扰。

两处改动：

1. `backends/hip/runtime.py`：`HipFunction.plan()` + `_CallPlan`——指针实参
   打包一次，之后 `launch(*scalars)` 只写标量槽位再 launch；Adam 内核模块级
   缓存，`adam_update` 按 `(param, grad, m, v 指针, 元素数)` 缓存计划。
   单次调用 22.8 → **4.3µs**。缓存命中即代表实参指向同一块内存；是否连续
   仍由 `Adam._update` 的 `_fused_adam_ok` 把关，所以视图不会走错。
2. `train/optim.py`：`Adam` 缓存 `array_module` 结果与"param/m/v 已验证可融合"
   结论（grad 每步是新数组，布局每步照查）；新增 `_invalidate_caches()`，
   由 `rebind` 与 `_commit_state` 调用，换参数表/换槽位时作废。

分段实测（大档 E=192 L=4 B=8 T=64，10 步）：

| 段 | 优化前 | 优化后 |
|---|---|---|
| update（host 派发） | 1.863 ms | **0.74 ms** |
| update_wait | 0.091 ms | 0.09–0.28 ms |

同会话总步 20 步 × 3 轮取最小 27.5 → 26.7 ms；loss **5.493780** 与基线逐位
一致（5 步单轮对拍）。结论：设备态的优化器更新瓶颈在 Python/ctypes 单次
调用成本，不在 GPU；压掉"每参数一次调用"的固定开销即可，不必做扁平单内核。

**`_band` 改 gather：语义正确但更慢，已回退**

把 `pad + W 次 slice + concat` 换成常量下标 `gather`（单次内核、反向单次
散射）：节点 502→383、loss 完全一致（5.493780），但 5 步实测
30.55 → **33.71 ms**（慢 ~10%）。原因是 gather 内核逐元素做整数 div/mod、
读 3.1MB 下标表，反向还要原子累加争用，比连续 concat 拷贝更贵。已完整回退。

**注意**：`g:\Cloumi\Nucleus` 里有用户自己未提交的改动，不要提交、不要 reset，只放临时脚本。

---

## HelixLM 跨框架对比（2026-12-05）

**A800 同机实测（优化前代码，`verify_af_helix_gpu.py --device-state`）**：

| 配置 | 节点 / 参数 | AF device-state | torch eager | 比值 |
|---|---|---|---|---|
| vocab 4096 / embed 32 / layers 2 | 254 / 0.280M | 9.224 ms | 13.103 ms | AF 快 1.42× |
| vocab 8192 / embed 192 / layers 4 | 502 / 4.215M | 33.738 ms | 29.998 ms | AF 慢 ~12% |
| embed 256 / layers 8 / seq 8 / batch 2 / vocab 24 | — / 4.281M | 26.07 ms | 41.68 ms | AF 快 1.60× |

host-state 同口径的比率（0.325× / 0.526×）只说明「每步 D2H 回传」的代价，
不是框架效率；对外比较一律用 device-state 对 device-state。

**本轮优化只影响主机派发段**：Adam update 1.863 → 0.74 ms、总步 -3%
（本机 27.5 → 26.7 ms）。按同比例**推算** A800 大档 33.7 → 约 32.6–33.2 ms，
仍落后 torch eager 约 9–11%；小档优势会进一步扩大。这是推算，不是实测。

**缺失的数据**：仓库没有 Helix 的 torch.compile / JAX 对照。`framework_compare.py`
只测 matmul / conv / transformer_block / lenet / MLP 单步，且 `--device` 只有
cuda/cpu，不支持 HIP，也不认识 Helix 图。torch.compile 的逐元素链融合正是
小档 AF「图重放」优势的主要竞争者，这一块只能上真机量。

**本机 torch GPU 不可用（已核实，不必重试）**：WSL 里 torch 2.10.0+rocm7.0，
设备实际为 `gfx1102`（RX 7650 GRE），`torch.cuda.device_count()==0`、
`is_available()==False`，告警 `Can't initialize amdsmi - Error code: 4294967295`。
monkeypatch `torch.cuda._device_count_amdsmi` 后 count 变 1，但
`torch.empty(device="cuda")` 仍在 `_C._cuda_init` 抛
`RuntimeError: No HIP GPUs are available`；加 `HSA_OVERRIDE_GFX_VERSION=11.0.0`
同样无效。AF 的 HIP 后端（直接用 `libamdhip64`）不受影响。因此本机只能做
AF 自身的 A/B，torch 对照必须在 A800 / V100 真机上跑。

## mul→reduce_sum 融合（2026-12-05，第一批：融合与物化消除）

**范围**：CUDA + HIP 双后端，只做训练 / 前向图里的 `reduce_sum(x * y, axis)`，
推理服务由另一个项目负责，不在本轮。

**形态**：执行计划层把相邻的 `[mul]` + `[reduce_sum]` 合成一组
（`device_plan.py::_merge_mul_reduce`），`_prepare_plan` 里由
`_planned_mul_reduce` 定型：选与输出同形的一侧线性读，另一侧（广播视图）
用 `(o/y_odiv)*y_so + r*y_sr + i*y_si` 表达。允许的广播位置只有三种：

- 归约轴上为 1（`(B,H,T,1,hd) × (B,H,T,W,hd)`，`y_sr=0`）；
- inner 段整体为 1（`y_si=0`）或与输出完全相同（`y_si=1`）；
- outer 段**末尾**连续若干维为 1；1 出现在 outer 中间则不复用 `y_odiv`
  整除回退，直接拒绝（否则展平下标 × 固定 stride 不再对齐）。

不做通用多维 stride 解码：内核里逐维拆下标会把省下的带宽又还回去。

**四条归约路径与 `_op_reduce_sum` 完全对齐**，各自有一个融合内核
（`lower/kernels/reduce.py`，CUDA `codegen.py` 出源码，HIP 复用）：

| 条件 | 内核 | 启动 |
|---|---|---|
| 末维 cols>32 | `mul_reduce_sum_last` | `(rows,)` |
| 末维 cols<=32 | `mul_reduce_sum_rows` | `(⌈rows/ny⌉,)`，block `(nx,ny)` |
| 非末维且 `_use_tiled_reduce` | `mul_reduce_sum_axis_tiled` | `(outer, ⌈inner/tx⌉)` |
| 其余非末维 | `mul_reduce_sum_axis` | `(⌈total/bs⌉,)` |

运行期只核对 dtype==f32、形状严格相等、两侧 `c_contiguous`；任一不符返回
`None`，回落逐节点执行（`invoke_group` 的 `[mul, reduce_sum]` 分支随后交给
父类）。`f16` 不融合——逐位对拍容差口径没定，先不进这条路径。

**命中统计**（HelixLM CE 图，vocab 8192 / embed 192 / layers 4 / batch 8 /
seq 64 / d_state 8 / n_scales 2 / window 8 / n_heads 4）：
前向 `mul+red=12`、反向 `82`，**94/94 全部可融合**。主要来源是 SSM 的
`reduce_sum(cv * hs, axis=3)`、窗口注意力的 `y_local`，以及反向里成对出现的
`d(·)*其他操作数`。

**A/B（本机 ROCm / gfx1102，device_state，每轮 3×40 步取最小，交替 4 轮）**：

| 轮次 | 关闭融合 | 开启融合 |
|---|---|---|
| 1 | 28.5 ms | 27.7 ms |
| 2 | 29.2 ms | 28.1 ms |
| 3 | 30.3 ms | 29.1 ms |
| 4 | 28.7 ms | 28.5 ms |

最小步耗时 28.5 → 27.7 ms（**-2.8%**，约 0.8 ms/步）。量级符合带宽估算：
大档每层 `hs`/乘积各 3.1 MB，前向省一次整块写 + 读，4 层约 25 MB，反向更多
但被 GEMM / Adam 掩盖。本机波动大（单轮可达 ±15%），只能看最小值；
torch 对照仍需 A800 / V100。

**数值**：融合与不融合在 f32 上**逐位一致**（乘法与 `block_reduce_sum` 的加法
次序完全相同），`test_hip_backend.py::TestHipMulReduceFusion` 用
`assert_array_equal` 断言，并覆盖 7 种可融合形态、keepdims、f16 不融合、
outer 中间广播拒绝、`mul` 输出被两个 reduce 消费时不合并且逐位对比参考后端。

**回归**：本机 HIP 全量 `3261 passed / 471 skipped / 495 subtests`，0 失败。

**临时脚本**：`Nucleus/_tmp_helix_bench.py`（A/B + `--count` 命中统计），按规则已删除；
重建要点见上文「临时脚本」一段，入口改为自建 CE 图（`keepdims=False`，Trainer 只收
标量损失），A/B 用 `--fused on|off` 各起一个进程（同一进程内第二次 capture 会撞
「arena 容量没覆盖捕获轮」，与本次改动无关）。

## 5.19.2 SSM `hs` 物化消除：`transpose` 并入 `mul→reduce_sum`

**问题**：SSM 的 `hs = transpose(scan, (1,0,2,3))` 在第 5.18 的融合之后仍要先
物化一整块 `(B,T,D,N)`（大档 64×8×192×16 ≈ 6.29 MB），随后那条
`reduce_sum(cv * hs, axis=3)` 再把它整块读回来。`hs` 的唯一消费者就是这条
`mul`，这份拷贝在图上没有别的意义。

**做法**：执行计划层把 `[transpose]` 也吸进组
（`device_plan.py::_merge_mul_reduce`），组变成
`[transpose, mul, reduce_sum]`；`_planned_mul_reduce` 识别
`perm == (1,0) + range(2, rank)`、转置输出只被这条 `mul` 消费、且
`(x.shape[1], x.shape[0]) + x.shape[2:]` 恰为目标形状时，改用 `swap` 内核：
内核里把线性下标 `row` 按 `x_s0`/`x_s1`/`x_s2` 换成源布局的行号，
直接读 `(T,B,D,N)`，归约仍在末维上做。省掉的是一次整块写 + 整块读。

**内核参数**：`mul_reduce_sum_last_swap` / `mul_reduce_sum_rows_swap`
（`lower/kernels/reduce.py`，CUDA 出源码、HIP 复用）在原有
`(x, y, out, rows, cols, y_odiv, y_so, y_sr)` 后追加
`(x_s0, x_s1, x_s2)`；`_mul_x_row` 的映射是
`m = ((row % x_s2 % x_s0) * x_s1 + (row % x_s2) / x_s0) * x_s2 + row % x_s2`
（转置只交换前两维，尾部 `x_s2` 是其余前导维之积）。

**两个 `Paren` 是修复关键**：`Bin` 渲染不加括号，而 `*` 与 `/` 同级左结合。
`Bin("*", swapped, x_s2)` 会被读成 `... + (q/x_s0)*x_s2`，`Ptr` 里
`Bin("*", _mul_x_row(...), cols)` 会被读成 `... + rest*cols`。两处都显式包
`Paren` 后，逐位对拍才通过。这是本轮唯一两个真 bug，探针分别观测到
`m=(t*B+b)+d` 与 `S=20t+5b+16d`（期望 `m=(t*B+b)+d*cols` 与
`S=((t*B+b)*N+d)`）。

**保守拒绝**：`swap` 与「非末维 + tiled/spatial」组合直接返回 `None`；
`perm` 不是前两维交换、转置输出另有消费者/是图输出、形状对不上，都退回
「转置物化 + 两节点融合」的旧路径。

**单测**（`test_hip_backend.py::TestHipMulReduceTransposeFusion`，4 个）：
逐位对拍（末维 cols>32 / cols≤32 / 负轴）、转置在 `mul` 左侧、
非交换 `perm` 回落、转置共享时不吸收且两个输出都对参考后端。

**性能（本机 gfx1102，同进程交错 replay，30 轮中位数）**：
`(T,B,D,N)=(64,8,192,16)` 的 SSM 子图上，旧路径 0.470 ms → 吸收后 0.423 ms，
**-0.047 ms/层（约 -10%）**。仅注入一次转置的额外读写即
6.29 MB × 2 ≈ 12.6 MB，按本机带宽约 0.04 ms，量级吻合。注意单进程内不同批次
测得的绝对值会漂移（曾见 0.526/0.371），**只能信同进程交错 A/B 的差值**。

**回归**：本机 HIP 全量 `3261 passed / 475 skipped / 495 subtests`，0 失败
（skipped 比上轮多 4 个，即新增的 4 个测试在全量会话里被 `skipUnless` 跳过，
原因见下条）。

**环境限制（pre-existing，与本次改动无关，记录备查）**：

1. **全量 pytest 会话里 `HIP_AVAILABLE` 会变 False**。会话开始时
   （`pytest_configure`）探测为 True；跑过 `test_example_hardware.py` /
   `test_hardware_package.py` 这类会起子进程、装临时硬件包的用例后，
   `aetherflow.backends.hip` 被重新导入时 `hipGetDeviceCount` 不再成功，
   于是该文件里所有 HIP 测试（含本轮新增的 4 个）整体 skip。单文件跑
   `pytest tests/test_hip_backend.py -k MulReduce` 正常：9 passed。
   结论：**新增 HIP 测试必须带 `@unittest.skipUnless(HIP_AVAILABLE, ...)`**，
   与文件里其它类一致；不要指望全量会话覆盖 HIP 数值路径。
2. **Helix 全模型在 `capture` warmup 时**
   `hipblasSgemmStridedBatched` 报 `HIPBLAS_STATUS_INTERNAL_ERROR（code=6）`。
   失败参数 `a=(2,8,32), b=(32,64), out=(2,8,64), batch=2, stride_a=256,
   stride_b=0, stride_c=512`，三个指针 256 对齐、三数组 contiguous、stream
   非空。同样 broadcast GEMM 在独立小图（默认流 / 自定义流 / arena 分配器）
   都能跑通，关闭融合也照样失败，故与本次改动无关，未在本轮处理。

## 5.19.3 `slice(pad(x))` 精确覆盖的代数抵消

**问题**：`pad` 沿一维两侧补零，紧随其后的 `slice` 如果正好把补出来的两侧
切掉（`start == before`、`stop == before + x.shape[dim]`），整条链等于恒等。
此前仍会先把张量扩大写一遍、再读回来，图上多一个节点。

**做法**：在 `Graph.add_node` 的构图期判定（`_cancel_slice_of_pad`）。命中时
直接返回 pad 的输入 `x`：不新增节点、不增 `revision`，下游拿到的就是原值。
选择构图期而不是 `SimplifyShapeOps`，因为默认执行路径不跑任何 IR pass（只有
`fuzz` 与训练反向图会跑），放进 pass 对正常执行无效；而 `GraphRewriter` 重写
也走 `add_node`，pass 管线因此自动继承这条化简。

**保守条件**（缺一即保留两个节点）：

- 切片与 pad 归一化后作用在同一条轴上；
- `start == before`，`stop == before + x.shape[dim]`（`stop` 缺省时按 pad
  输出长度取，因此只有 `after == 0` 才可能命中）；
- pad 的输入是静态形状，且抵消后的类型与 `x` 完全一致（dtype 与各维）。

只认"完全覆盖原区域"：切片只取回部分原区域时不改写。若 `add_node` 带显式
SSA 名（反序列化重放），该名字登记为 `x` 的别名，旧存档按名字解析引用仍然
成立。

**为什么不做 DCE**：抵消后 pad 若没有其它消费者会成为死节点；未跑 `dce` 的
执行器仍会执行它（语义正确，只是没有收益）。要连 pad 一起省掉，需要在执行
计划层支持"跳过不可达纯函数节点"，会牵动 `group_nodes` 与捕获计划的索引，
超出本轮范围，留作后续。

**单测**（`test_ir.py::TestSlicePadCancellation`，6 个）：精确覆盖（节点只剩
pad、输出逐位等于 x）、`after=0` 时 `stop` 缺省命中、含前补零的偏移切片不
命中且数值对参考、切另一条轴不命中、符号维不命中、pad 仍是图输出时保留且
两路输出都对参考。

**回归**：本机 HIP 全量 `3267 passed / 475 skipped / 495 subtests`，0 失败
（比 5.19.2 的 3261 多 6 个，即本轮新增单测）。HIP 数值路径不受影响：抵消
发生在构图期。配合 5.20 的计划剪枝，此后 pad 若没有其它消费者，连执行都会
被跳过。

## 5.20 执行计划剪掉不可达的纯函数节点

**问题**：执行计划此前是全量节点列表，没有消费者的纯函数节点照样执行。5.19.3
的 `slice(pad(x))` 抵消后，pad 就成了这样的死节点——"省一次拷贝"只落到 slice
上，pad 的整块物化仍在。更一般地，构图期做任何代数抵消都会留下这种残骸。

**做法**：`Executor._plan` 在建计划前先算活跃节点集合（`_live_nodes`）：从图
输出与所有带 `effects` 的节点反向遍历 producer，得到可达集合；后端
`group_nodes` 产出的组只要与集合无交集就整组丢弃。`remaining`（引用计数与
释放计划）改为按过滤后的计划统计，否则死节点会让它消费的中间值永远不被释放。

**为什么不删节点**：IR 图是 append-only 的（SSA id 与名字、执行计划缓存都依赖
这一约束），没有删除入口。剪枝放在执行计划层，图本身不动，序列化与缓存语义
不变；参考后端与设备后端走同一个 `_plan`，两端看到的是同一套剪枝。

**副作用节点是根**：`RNG` / `STATE` / `IO` 节点即使没有读者也必须执行——删掉
就改变了可观察行为（与 `passes/dce.py` 同一口径）。无读者的 `dropout_mask`
在测试里被显式验证仍会执行。

**单测**（`test_executor_fastpath.py::DeadNodePruningTest`，3 个）：死 pad 不进
计划（`invoke` 只收到 `add`）、无读者的 `dropout_mask` 仍执行、引用计数不把死
节点算进去（中间值在该释放时释放）。

**收益**（本机 HIP / gfx1102，同进程交错、40 轮取中位数）：
`(1,4,1024,64) f32 → pad(dim=2, ±64) → slice(取回原区域)`，剪枝前 0.5706 ms
（pad 与 slice 融合成一组），剪枝后 0.0080 ms（整张图没有节点要跑），单次省
0.563 ms。合成微基准，不代表整网比例；其他死节点形态的收益按其物化量计。

**回归**：本机 HIP 全量 `3270 passed / 475 skipped / 495 subtests`，0 失败
（比 5.19.3 的 3267 多 3 个，即本轮新增单测）。

**限制**：`group_nodes` 的后端融合仍把死节点当成普通消费者来数（例如"中间值
只有一个用户"），因此可能错过本可成立的融合；这只会让优化保守，不影响正确性。

## 5.21 恒等的 cast / transpose / slice 在构图期抵消

**问题**：三类节点的输出类型与输入完全一致，语义上是恒等：同 dtype 的
`cast`、恒等置换（或两次互逆置换复合）的 `transpose`、沿整条轴不切的
`slice`。它们此前照样建节点、占一次派发；更麻烦的是"存在一个读者"会让
前序生产链被判为活跃，5.20 的剪枝因此不敢跳过它——即使读者本身什么也不做。

**做法**：`Graph.add_node` 在 `_cancel_slice_of_pad` 之后调用
`_cancel_identity`，命中就直接返回输入 `Value`：不建节点、不增 `revision`。
带显式 SSA 名时登记为别名，旧存档按名字解析仍成立（与 5.19.3 同一处理）。

- `cast(x, 同 dtype)`：由 `out_type == src.type` 判定；
- `slice(x, 整条轴)`：`start == 0` 且 `stop` 取到该维长度；要求源类型静态
  （符号维算不出字面长度，保守放弃）；
- `transpose(x, 恒等置换)`，以及 `transpose(transpose(x, p1), p2)` 且
  `p1[p2[i]] == i`（内层置换的逆）；
- 一律再核对 `out_type` 与返回值的类型完全相等，任何一维对不上就放过原图。

**`reshape` 故意不在其中**：即使目标形状与源相同，`passes/layout.py` 也把
它当作 NHWC 传播的区域边界。本轮先把它纳入后，`test_layout` 的
`test_reshape_cuts_the_region` 立刻失败——那个用例的 `reshape` 目标恰好等于
conv 输出，被消掉后两段卷积连通成一段，中间少了一对边界转置。数值仍然正确，
但改变了布局优化策略；而同形状 `reshape` 本来就只是一次视图，收益极小。
权衡后只保留 `cast` / `transpose` / `slice`，并把这个用例的 `reshape` 改成
真正改变形状的 `(2,4,8,8) -> (2,4,4,16)`，让它继续守住"切区域"的语义。

**同理修正的两处既有测试**（行为变化本身是正确的，测试口径跟上）：

- `test_autocast::TestCastGradient::test_same_dtype_adds_nothing`：前向的同
  dtype cast 已在构图期消掉，反向图里自然一个都不剩，断言由 1 改为 0。
- `test_fp8::test_plain_cast_is_still_prebound`：构不出同 dtype cast 节点，
  改用 f32 -> i32 这个非恒等的普通 cast，验证的仍是"非 fp8 的 cast 可以预
  绑定内核"。

**单测**（`test_ir.py::TestShapeAlgebraCancellation`，9 个）：同 dtype cast
抵消且数值对参考、异 dtype cast 保留、恒等 transpose（静态 / 符号形状）、
互逆置换复合抵消而内层转置保留、非恒等复合保留且数值对参考、整轴 slice
抵消、部分 slice 保留、符号形状的整轴 slice 保留（保守）、同形状 reshape
必须保留（布局边界）、被抵消节点的显式名解析回输入。

**收益**（本机 HIP / gfx1102，同进程交错、每档 3×40 轮取中位数，
`(16,256,256) f32`）：

- `relu -> cast(f32) -> transpose(恒等) -> slice(整轴)`：计划 4 组降到 1 组，
  1.2822 ms -> 1.2673 ms，省 0.015 ms。设备端这几个恒等算子本来就多返回
  视图 / 自身，收益近似一次派发的开销。
- `relu -> transpose((1,0,2)) -> transpose((1,0,2))`：计划 3 组降到 1 组，
  3.5888 ms -> 1.2374 ms，省 2.351 ms。外层复合恒等被抵消后，内层那次
  16 MB 真转置没有任何读者，由 5.20 的剪枝整组跳过——这才是这条规则的主要
  收益形态：**省掉的是已经没人读的生产链，而不只是恒等节点自己**。

**回归**：本机 HIP 全量 `3281 passed / 475 skipped / 495 subtests`，0 失败
（比 5.20 的 3270 多 11 个，即本轮新增与改写的单测）。

**与 5.20 的分工**：5.20 决定"哪些节点不必执行"，本节决定"哪些节点根本不必
存在"。两者叠加后，一条被代数消掉的链从构图到执行都不会再出现。

## 5.22 单位元算术 `x*1` / `x/1` / `x-0` 在构图期抵消

**问题**：权重缩放、归一化、mask 与 loss 组合里常见"乘 1 / 除 1 / 减 0"的
写法（例如自适应缩放系数恰好取 1、`GradScaler` 关闭时的回退分支、模板生成
的表达式）。它们各占一次逐元素内核：`(16,256,256)` f32 每层要读 64 MB、
写 64 MB，单次约 0.4 ms，纯属白跑。

**做法**：`_cancel_identity` 增加二元分支，交给新增的 `Graph._cancel_unit`：
`mul` / `div` 的常量侧为 1、`sub` 的常量侧为 0 且 `out_type == x.type` 时
直接返回 `x`；乘法左右两侧都认（可交换），减法只认常量在右侧（`0 - x` 是
取负）。常量必须是**标量 `value` 填充**（`shape=()`、无 `data`）：

- 形状非空的常量参与广播，是否恒等取决于具体维度，不在此处推断；
- `data` 形式的标量常量在 JSON 里是嵌套 tuple，判定成本高于它可能省下的
  一次派发，保守放过。

**为什么跳过 `x + 0`**：`-0.0 + 0.0` 是 `+0.0`，与输入**不逐位相同**；而
`x * 1`、`x / 1`、`x - 0` 对 NaN、无穷与 `-0.0` 都保持 IEEE-754 位模式。
这一条不靠推理默认，`test_neutral_elements_are_bitwise_identity` 把常量换成
图输入（构图期抵消不生效，走真实内核）后逐位比较 `uint32` 视图。

**单测**（`test_ir.py::TestShapeAlgebraCancellation`，新增 7 个）：三种单位元
都抵消且只留下无消费者的常量、符号形状同样成立、`1 * x` 左侧常量成立、
非单位元（×2、÷2、−1）保留、`0 - x` 保留且数值为取负、`x + 0` 保留且
`-0` 变 `+0`、三种单位元对 NaN / Inf / -0 逐位恒等。

**收益**（本机 HIP / gfx1102，同进程交错、40 轮取中位数，`(16,256,256) f32`，
`execute_device` 含每次的 H2D，因此绝对值偏高）：

- `x*1 -> x/1 -> x-0`：3 个节点降到 0 个，3.4642 ms -> 2.2734 ms，省
  1.19 ms（其中内核侧就是 3 × ~0.4 ms；剩余 2.27 ms 是 64 MB 的 H2D）。

**回归**：本机 HIP 全量 `3288 passed / 475 skipped / 504 subtests`，0 失败
（比 5.21 的 3281 多 7 个，即本轮新增单测）。

## 5.23 `broadcast_to(x, x.shape)` 与单输入 `concat` 在构图期抵消

**问题**：模板化构图里常见 `broadcast_to(x, 目标形状)` 的目标恰好就是源形状，
以及 `concat([x], axis)` 只拼一个输入。两者输出类型与输入完全一致，但设备端
都是**物料化拷贝**（`broadcast_to` 的参考语义就是 `np.array(np.broadcast_to(...))`，
不是视图）：`(16,256,256)` f32 各要读写 64 MB，单次约 0.5 ms。

**做法**：并入 `_cancel_identity` 的两条分支，判据仍是"`out_type` 与输入类型
完全相等"：

- `broadcast_to`：目标形状与源形状相同（含符号维逐一相等）时返回输入；
  目标形状更大、或降维/扩维的写法一律保留；
- `concat`：恰好一个输入时返回它（拼接维求和后不变）；多输入保留。

命中的都是真拷贝，所以语义与 5.21 的恒等视图一致：IR 的 `Value` 是值而不是
缓冲区，SSA 里没有 inplace，返回输入本身与返回一份内容相同的拷贝等价。
需要独占缓冲的调用方本来就得自己 `copy()`（`execute_device` 的输出同样复用
计划缓冲，见 5.251）。

**单测**（`test_ir.py::TestShapeAlgebraCancellation`，新增 4 个）：同形状
`broadcast_to` 抵消且图里没有节点、广播到更大形状保留且数值对参考、单输入
`concat` 抵消、双输入 `concat` 保留且数值对参考。

**收益**（本机 HIP / gfx1102，同进程交错、40 轮取中位数，`(16,256,256) f32`，
`execute_device` 含 H2D）：`relu -> broadcast_to(同形) -> concat([x])`
4.9012 ms -> 3.8158 ms，省 1.085 ms，即两次 64 MB 物料化拷贝。

**回归**：本机 HIP 全量 `3292 passed / 475 skipped / 504 subtests`，0 失败
（比 5.22 的 3288 多 4 个）。

## 5.24 `reshape` 成对回到原形状时在构图期抵消

**问题**：模板化构图常出现 `reshape(reshape(x, s), x.shape)` 这种"先摊平再
塑回"的写法（例如把激活送进一个只认二维的算子再复原）。外层输出与最初输入
的元素扁平序、形状都相同，是一次纯粹的往返；设备端每个 `reshape` 虽然只是
零拷贝视图（`_op_reshape` 的 `cp.reshape`），但仍要走一次 `_contig` 检查、
一次 `_shared_view` 生命周期记账与一次派发。

**做法**：`_cancel_identity` 新增一条 `reshape` 分支：输入的生产者恰好也是
`reshape` 且只有一路输入、`out_type` 与那个**内层 reshape 的输入**类型完全
相等时，直接返回最初输入。判据不是"内外层形状相等"，而是回到**内层输入的
形状**——形状回到原形就是恒等，回到别的形状（如 `(6,2) -> (2,6)`）仍然要
保留两次 reshape。

**为什么不顺手抵消单层 `reshape`**：单层 reshape 是布局传播
（`passes/layout.py`）认定的区域边界，保留它才能让两侧的卷积各自翻成 NHWC；
把单层也消掉会让整段被一个"看不见"的视图节点连起来。只有成对回原形时外层
抵消是安全的：内层若没有别的消费者，由执行计划剪掉（5.20）。

**单测**（`test_ir.py::TestShapeAlgebraCancellation`，新增 3 个）：成对回
原形状时 `assertIs(y, x)` 且只剩无消费者的内层；塑到别的形状保留两层且数值
对参考；`reshape -> mul -> reshape` 中间隔了真实计算时外层保留。

**收益**（本机 HIP / gfx1102，同进程交错、40 轮取中位数，`(16,256,256) f32`，
`execute_device` 含 64 MB 的 H2D）：2 个 reshape 节点降到 1 个，3.3945 ms ->
3.2704 ms，省 0.124 ms。绝对值大头是每次的 H2D，reshape 本身没有带宽开销，
所以收益只体现在派发与视图记账上；真正的价值是让连续两次 reshape 不再把布局
传播切出两个区域。

**回归**：本机 HIP 全量 `3295 passed / 475 skipped / 504 subtests`，0 失败
（比 5.23 的 3292 多 3 个）。

## 5.25 HIP NHWC 分块卷积的边界分支使用了 NCHW 通道偏移

**现象**：单跑 `tests/test_layout.py` 时
`TestHipNativeNHWC::test_nhwc_conv_matches_nchw` 失败，输出与 NCHW 参考相差
10.17 量级（结构正确、数值错位）。用 `git stash` 回退本轮所有改动后仍然复现，
确认是**既有 bug**，与 5.22 ~ 5.24 的构图期抵消无关。

**根因**：`conv2d_tiled` 内核在输入越界的 `inside == false` 分支里，把
"取零"元素的地址硬编码成 `xn + (c0+cc)*H*W`。这是 NCHW 的通道偏移（通道
跨度 `H*W`）；NHWC 下相邻通道只差一个元素，通道跨度应为 1。于是边界像素
读到的是别的像素（甚至越界之后的地址），只在卷积核触及图像边缘、且走分块
直算路径（NHWC 唯一承接的实现）时暴露。`inside` 分支用的本来就是随
`layout` 生成的 `_channel_offset`，两条分支不一致。

**修复**：边界分支改用同一个 `_channel_offset(Bin("+", Var("c0"), Var("cc")))`
（NHWC 返回 `Cast(long long, index)`，NCHW 仍是 `index*H*W`），让两条分支
共用一份偏移定义。改动在
[aetherflow/lower/kernels/conv.py](aetherflow/lower/kernels/conv.py) 的
`conv2d_tiled` 源码生成段。

**验证**：临时诊断脚本对同一输入比较 NHWC 与 NCHW 分块卷积，最大绝对误差
19.53 -> 4.77e-06；`TestHipNativeNHWC` 单跑通过，`tests/test_layout.py`
单跑 24 passed；全量回归 `3295 passed / 475 skipped / 504 subtests`，0 失败。

**已知的测试环境问题（与本修复无关，未在本轮处理）**：

- 全量跑 `pytest tests` 时 `TestHipNativeNHWC` 会被 SKIPPED（`pytest -v`
  确认），所以这个真实 bug 只在单跑 `tests/test_layout.py` 时暴露；原因未
  查清，疑与 `HIP_AVAILABLE` 在 import 时求值、被前面测试的设备枚举影响有关
  （`tests/test_hip_backend.py tests/test_layout.py` 组合下该用例是 PASSED）。
- 单跑 `tests/test_hip_backend.py` 有 2 个失败
  （`TestHipDeviceStateTraining::test_sgd_trajectory_matches_host`、
  `TestHipReduceTuning::test_reduce_block_override_reaches_launch`）；
  stash 回退到 64121c3 后同样失败，属既有环境问题。

## 5.26 `where(cond, x, x)` 与 `repeat_interleave(x, 1)` 在构图期抵消

**问题**：`where(cond, x, x)` 两个分支是同一个值，条件取哪边结果都一样；
`repeat_interleave(x, 1, axis)` 每个元素只重复一次。两者在模板/自动微分里都
会自然出现，但设备端各占一次真实内核：`where` 要读条件与两个分支、写输出
（4 路 `n` 元素访存），`repeat_interleave` 是一次物料化拷贝。

**做法**：并入 `_cancel_identity`：

- `where`（三输入分支）：`args[1] is args[2]` 且 `out_type == args[1].type`
  时返回该分支。条件与分支是**三方广播**，条件把结果撑大时
  （如 `cond: (1,3)`、分支 `(3,)`）输出类型与分支不同，此时不抵消——那等价
  于一次 `broadcast_to`，归 5.23 的规则管；
- `repeat_interleave`：`repeats == 1` 且 `out_type == src.type` 时返回输入。
  轴只影响重复次数，取哪条轴结果都一样。

语义上都是逐位恒等（不做类型转换、不做数值运算），与 5.21 ~ 5.24 的视图类
抵消同一口径。

**单测**（`test_ir.py::TestShapeAlgebraCancellation`，新增 5 个）：同分支
`where` 抵消且只剩无消费者的 `cond` 计算、条件广播撑大输出时保留且数值对
参考、不同分支保留且数值等于 `minimum`、`repeat_interleave(1)` 抵消、重复 2
次保留且数值对参考。

**收益**（本机 HIP / gfx1102，同进程交错、40 轮取中位数，`(16,256,256) f32`，
`execute_device` 含 3 个输入共 192 MB 的 H2D）：`lt -> where(cond, x, x)` 两个
节点降到 0 个，11.3681 ms -> 9.4693 ms，省 1.899 ms，即 `lt` 与 `where` 两次
逐元素内核。`repeat_interleave(1)` 没有单独计时；从实现看它是逐元素读写一遍
的物料化拷贝，量级同 5.23 的单次 64 MB 拷贝（约 0.5 ms）。

**回归**：本机 HIP 全量 `3300 passed / 475 skipped / 504 subtests`，0 失败
（比 5.25 多 5 个）。

## 5.27 追赶路线与明确不做的范围

**起点**：README 第 6 节列出的差距按"对真实模型接入与训练/推理性能的影响"排
序，追赶只做三块：

1. **动态形状**：设备态捕获计划、分段重算、广播反向都要求静态形状，换 batch
   要重建计划。目标是让设备态计划按"形状签名 + 可符号化的批维"复用，运行期
   按实际形状算 grid 与切片，不再整图重捕获。
2. **通用融合**：现有融合是规则表，缺归约与 GEMM 的 epilogue。先做归约
   epilogue（`reduce_*` 后接逐元素），再做 GEMM epilogue（bias / 激活 / 量化
   在累加后一次写完），最后才考虑按依赖图搜索可融合组。
3. **内核性能**：卷积把 NHWC 从 conv2d 分块直算扩到 im2col / implicit /
   Winograd 与池化反向；attention 补 causal / GQA 变体。tensor core 级
   int8/fp8 内核不在本轮（需要硬件相关的 fragment 编程，收益与风险都在另一
   量级）。

**明确不做**：

- **推理服务**：不做 vLLM 级的分页注意力设备内核、多副本调度、按密钥计量的
  集群配额、投机解码的多 beam / 变长扩展。现有 `aetherflow.serve` 的 OpenAI
  兼容子集、`LMRunner(device_state=True)`、`PagedGenerator` 保持现状，只做
  回归维护，不再作为功能面扩展。
- **前端 / 生态**：不引入 define-by-run、JIT fallback 或 ONNX 导入；仍只吃
  `torch.export` 的 aten 子集，遇到不能精确表达的算子显式拒绝。
- **硬件**：不新增 Intel / Apple / 移动端后端；国产卡仍在独立仓库。

每一项按既有流程推进：改代码 → 单测 → 单跑相关文件 → 全量回归 → 同机 HIP
A/B → 本节追加子章节 → 只 add 真实改动文件提交 → 删除临时脚本。

## 5.28 归约 epilogue：`reduce_*` 后接标量乘 / 除融合进归约内核

**问题**：`sum(x, -1) * s`、`mean(x, -1) / s`（归约 VJP、损失按 batch 归一化、
各类"先求和再缩放"的写法）在图上先物化 `(rows,)` 的归约结果，再起一个逐元素
内核把它读回来乘 / 除一次。中间块很小，但每次多一次内核启动、一次写回 + 一次
读入；这也是 5.27 通用融合清单里"归约 epilogue"的第一项。

**顺序是硬约束**：缩放必须排在块归约（以及 `mean` 的除以列数）**之后**。先乘
再归约会改变浮点求和顺序，结果不再逐位一致，所以不能这样改写。

**做法**：

- `_reduce_last` 增加 `post_scale`（`"mul"` / `"div"`），在块归约结果上直接
  乘 / 除；缩放值以**设备指针**传入（内核里取 `scale[0]`），而不是主机 float
  参数——否则每次执行都要 D2H 取一次值，既是一次同步，也会让整张图无法被
  CUDA Graph 捕获（与 `ew_binary` 的约定一致，见 5.313）。
- 新增 `reduce_scale_last(mean, divide)` 工厂与四个模板方法
  `reduce_{sum,mean}_{mul,div}_source`；HIP codegen 通过 `__getattr__` 复用
  CUDA 模板，不需要单独实现。
- `device_plan` 新增 `_merge_reduce_scale`：相邻 `[reduce_sum|reduce_mean]` 与
  `[mul|div]` 在"归约输出只被它使用、不是图输出、类型静态"时并成一组；能否
  真正融合由 `_planned_reduce_scale` 定型，失败只退回逐节点执行。
- 融合范围：末维、`cols > 32`（窄末维走打包多行的 `reduce_sum_rows`，没有
  缩放位）、f32、缩放侧为单元素静态张量；`div` 只认"归约结果 / 标量"，
  反过来 `s / reduce` 的舍入顺序不同，不改写。`keepdims` 只影响输出形状，
  内核照常写 `(rows,)` 再 reshape 回目标。

**单测**（`TestHipReduceScaleFusion`，8 个）：sum / mean × mul / div 四种组合
与 `keepdims` 的逐位对拍（关闭融合的同一后端 + 主机参考三层对比）、常量缩放侧、
`keepdims=True` 形状还原、`cols <= 32` 回落、非末维回落、f16 回落、
`s / reduce` 不融合、归约输出被多处使用时不融合。

**收益**（本机 HIP / gfx1102，同进程交错、40 轮取中位数，`(8192,512) f32`
常驻设备、`graph_mode=off`，`execute_device` 端到端）：

| 组合 | 融合后 | 融合前 | 差值 |
| --- | --- | --- | --- |
| `sum(x,-1) * s` | 0.447 ms | 0.790 ms | −0.342 ms（−43.4%） |
| `sum(x,-1) / s` | 0.304 ms | 0.705 ms | −0.401 ms（−56.9%） |
| `mean(x,-1) * s` | 0.363 ms | 0.955 ms | −0.592 ms（−62.0%） |
| `mean(x,-1) / s` | 0.311 ms | 0.547 ms | −0.236 ms（−43.2%） |

省下的是多出来的一次内核启动与中间块的写回 / 读入；归约本体不变。

**回归**：本机 HIP 全量 `3300 passed / 483 skipped / 504 subtests`，0 失败。
新增的 8 个用例在全量跑里被 SKIPPED（单跑 `tests/test_hip_backend.py` 时
PASSED），与 5.25 记录的既有环境问题同一个（`HIP_AVAILABLE` 在 import 时
求值）；单跑该文件仍只有那 2 个既有失败。

## 5.29 池化反向支持 NHWC：训练图不必先转回 NCHW

**问题**：5.334 起设备端池化前向支持 NHWC，但反向仍是 NCHW-only：
`maxpool2d_backward` / `avgpool2d_backward` 的 IR 参考实现、L2 内核与
`device_pool` 的形状校验都按 `(N,C,H,W)` 写死，`grad_rules` 直接
`_require_nchw_backward` 抛 `NoGradientError`（`adaptive_avg_pool2d` 前向
本身没有 `layout` 属性，不在本次范围）。结果：NHWC 前向能跑，反传必须先整块
转回 NCHW，再转回来。这是 5.27"内核性能"清单里池化反向那一项。

**做法**：

- IR：两个反向算子的 `attrs_schema` 增加 `layout`（默认 nchw）；参考实现按
  layout 先把 `x` / `dy` 转成 NCHW、复用原计算、再转回，因此 NHWC 与 NCHW
  是同一份数学。`avgpool2d_backward` 的 `input_shape` 在 NHWC 下解释为
  `(N,H,W,C)`。
- 反向规则：`maxpool2d` / `avgpool2d` 不再拒绝 NHWC，改为把前向的 `layout`
  原样传给反向节点。顺带修了两个既有遗漏：`ceil_mode`（以及 avgpool 的
  `count_include_pad`）此前没有透传，设备端会用默认值重算输出尺寸 / 分母，
  与前向 `ceil_mode=True` 的 `dy` 对不上。
- 内核：`maxpool2d_backward(layout=)` / `avgpool2d_backward(layout=)` 复用
  `_layout_fragments` 的 `split / slice_ / tap`；最大池化反向的 atomicAdd
  落点新增 `_tap_at_nhwc`（`(像素偏移) * C`）——`best_ih/best_iw` 不是约定
  变量名，不能复用 `_tap_nhwc`。NCHW 生成的 C 源码逐字不变。
- 设备端：`device_pool` 两个反向算子按 layout 解析形状、校验 `dy`、选择
  `*_nhwc` 内核；kernel cache 键带后缀，NCHW / NHWC 各编译一份。

**踩坑**：`Bin("*", Bin("+", ...), C)` 的打印器不会给加法补括号，生成的
NHWC 落点变成 `ih*W + iw*C`（通道只乘到列偏移上），表现为"部分值对、部分
位置错"。L2 表达式不自动加括号，必须显式 `Paren`。

**单测**（`tests/test_layout.py`，3 个参考 + 1 个设备）：`maxpool2d` /
`avgpool2d` 的 NHWC 反向与 NCHW 转置后逐位一致（参考后端）、反向节点继承
`layout`、HIP 上两种池化反向 allclose 一致。全量跑里设备用例被既有
`HIP_AVAILABLE` 问题跳过；单跑 `tests/test_layout.py` 28 passed。

**收益**（本机 HIP / gfx1102，`N=8,C=64,H=W=112`、3x3 / s=2 / p=1，30 轮
平均，`graph_mode=off`，端到端含反向图执行）：

| 池化 | 原生 NHWC 反向 | 转 NCHW 再反传 | 差值 |
| --- | --- | --- | --- |
| maxpool2d | 18.82 ms | 22.80 ms | −17.4% |
| avgpool2d | 19.01 ms | 20.70 ms | −8.2% |

省下的是 `x` 与 `dx` 两次整块转置（各 25 MB）；池化反向本体在 NHWC 下窗口
访存是跨步的，比 NCHW 略慢，但小于两次转置的成本。按通道向量化留待后续。

**回归**：全量 `3303 passed / 484 skipped / 504 subtests`，0 失败（原 3300 +
新增 3 个参考用例）。

## 5.30 卷积反向支持 NHWC：训练图不必先转回 NCHW

**问题**：5.334 起设备端卷积前向支持 NHWC（分块直算），但
`conv2d_input_grad` / `conv2d_weight_grad` 的 IR 参考实现、L2 内核与
`device_misc` 的形状校验都按 `(N,C,H,W)` 写死，`grad_rules` 直接
`_require_nchw_backward` 抛 `NoGradientError`。结果：NHWC 前向能跑，反传必须
先整块转回 NCHW，再转回来。这是 5.27"内核性能"清单里卷积反向那一项（池化
反向已在 5.29 完成）。

**做法**：

- IR：两个反向算子的 `attrs_schema` 增加 `layout`（默认 nchw）；参考实现按
  layout 先把 `dy`（weight_grad 还有 `x`）转成 NCHW、复用原计算、再转回，
  因此 NHWC 与 NCHW 是同一份数学。`input_shape` 在 NHWC 下解释为
  `(N,H,W,C)`；权重与 `dw` 两种布局都是 `(O,C,KH,KW)`，不做任何转换。
- 反向规则：`conv2d` 不再拒绝 NHWC，`layout` 随 `stride/padding/dilation/
  groups` 一起透传；`layout` 为默认值时不写进属性，NCHW 图与旧版逐字相同。
- 内核：`conv2d_input_grad(layout=)` / `conv2d_weight_grad(layout=)` 只换
  下标——`dx` 的展平下标按 `(N,H,W,C)` 拆分，`dy` / `x` 的取样改用
  `_conv_tap_nhwc`（`(像素偏移)*C + 通道`）；权重的 `(O,C,KH,KW)` 下标不变。
  NCHW 生成的 C 源码逐字不变。
- 设备端：`device_misc` 两个反向按 layout 解析 / 校验形状、分组切片落在末轴、
  选择 `*_nhwc` 内核；kernel cache 键带后缀，NCHW / NHWC 各编译一份。

**单测**（`tests/test_layout.py`）：NHWC 卷积反向的 `dx` / `dw` 与 NCHW
转置后逐位一致（参考后端）、反向节点继承 `layout`、HIP 上 allclose 一致；
删除已失效的 `test_nhwc_conv_has_no_backward_rule`。

**收益**（本机 HIP / gfx1102，`N=8,C=32,H=W=56,O=32`、3x3 / s=1 / p=1，
30 轮中位数，`graph_mode=off`，端到端含 dx 与 dw，两轮独立测量）：

| 轮次 | 原生 NHWC 反向 | 转 NCHW 反传 + 两次转置 | 差值 |
| --- | --- | --- | --- |
| 1 | 18.35 ms | 21.07 ms | −12.9% |
| 2 | 17.61 ms | 23.30 ms | −24.4% |

反向本体在 NHWC 下比 NCHW 慢（约 18 vs 12–14 ms：窗口与通道访存在 NHWC 下
更跨步），但省掉 `x` 与 `dx` 两次整块转置（各约 4.3–5.0 ms）后整体仍是净
收益。让内层沿通道走（按通道向量化）的原生 NHWC 反向留待后续。

**回归**：全量 `3304 passed / 485 skipped / 504 subtests`，0 失败（原 3303 +
新增 1 个参考用例；另有 1 个设备用例在全量跑里按既有 `HIP_AVAILABLE` 问题
跳过）。单跑 `tests/test_layout.py` 30 passed。

## 5.31 卷积 NHWC 前向补 im2col：f16 与大 K 有了回退路径

**问题**：5.334 起的 NHWC 前向只有分块直算一条路——f16 在入口直接报错，
`auto` 遇到 `K > CONV_TILED_MAX_K` 或输出总量太小也没有别的选择（判据虽然
存在，但失败只因 `conv_impl="tiled"` 是唯一实现）。5.27 追赶清单里"NHWC
前向覆盖"因此不完整：混合精度训练与深通道卷积要么退回 NCHW，要么跑不动。

**做法**：

- 内核：`im2col(layout=)` 在 NHWC 下把列矩阵排成 `(N, HO*WO, C*KH*KW)`，
  K 在最内层（`c*KH*KW + ki*KW + kj`，与 NCHW 逐字相同，两种布局共用同一份
  权重展平）；采样地址换成 `(((n*H + ih)*W + iw)*C + c)`，通道相邻。
  codegen 的 `im2col_source(layout=)` 透传，NCHW 生成的 C 源码逐字不变。
- 设备端：新增 `_conv2d_im2col_nhwc`，逐 batch 做二维 GEMM
  `(HO*WO, K) @ (K, O)`，输出块正好是 NHWC 的连续切片，不需要转置或 col2im。
  用 `gemm_transposed(trans_b=True)`（批量接口只绑了不转置的版本，batch 数
  通常很小）；HIP / CuPy 都不支持会降秩的整数下标，取 `b:b+1` 切片再
  `reshape` 成二维视图，不拷贝。f16 由 GemmEx 承接，内部仍按 f32 累加。
- 入口：`_conv2d_nhwc` 的合法 `conv_impl` 扩到 `auto / tiled / im2col`。
  f16 强制 im2col（显式 `tiled` 明确报错）；f32 的 `auto` 复用
  `_use_tiled_conv`，K 超限 / 输出过小时回退 im2col。bias 与 NCHW im2col
  一样用一次 broadcast add 融合。

**单测**：`tests/test_nhwc_native.py` 增加 im2col 的内核名、未知布局、通道
相邻采样与 K 内层分解断言；`f16 + tiled` 仍拒绝，`f16 + auto` 改为分派
im2col（替掉已失效的"f16 一律拒绝"用例）。`tests/test_layout.py` 新增 HIP
对拍：强制 im2col 时 NHWC 与 NCHW 数值一致；f16 自动回退 im2col 后与 NCHW
f16 结果一致（半精度容差）。

**收益**（本机 HIP / gfx1102，3x3 / s=1 / p=1，30 轮中位数，`graph_mode=off`）：

| 形状 | f32 tiled | f32 im2col | f16 im2col |
| --- | --- | --- | --- |
| N8 C32 H56 O32，K=288 | 7.25 ms | 7.32 ms（1.01x） | 4.40 ms（0.60x vs f32） |
| N4 C256 H28 O256，K=2304 | 17.35 ms | 10.38 ms（0.60x） | 6.17 ms（0.60x vs f32） |

K=288 两者持平（首轮独立测量一度是 im2col 慢 12%，属噪声量级），说明
`CONV_TILED_MAX_K=32` 在 HIP 上偏保守但不会踩坑；K=2304 时 im2col 快 40%，
这才是补这条路的实际收益。f16 相对 f32 约快 40%（列矩阵与输出带宽减半）。
tiled 与 im2col 的交集形状最大绝对误差 3.3e-5（0.025% 元素，累加顺序差异）。

**回归**：全量 `3307 passed / 487 skipped / 504 subtests`，0 失败（新增 3 个
用例）。刻意没做：批量 GEMM 的转置绑定（batch 很小时几次下发可忽略）、
NHWC 的 col2im / 分组 / Winograd（前向仍按 5.27 的边界显式失败）。

## 5.32 attention 原生 causal 与 GQA：不再物化 (S,S) mask 与重复的 kv 头

**问题**：Llama 的因果掩码在构图期被折成 `(1,1,S,S)` 常量，作为 attention 的
第 4 个输入；GQA 则用 `reshape + broadcast_to + reshape` 把 k/v 从
`num_kv_heads` 扩成 `num_heads` 份再送进算子。两处都不算错，但代价与真实
模型规模成正比：S=2048、32 层的 f32 mask 常量合计 512 MiB，且每层还要多出
约 50 MiB 的 kv 展开值；设备端也只接受"所有批维一致"的 attention，真正的
GQA/MQA 模型必须先展开，等于要求后端在显存里复制 kv。同时算子语义里没有
causal，后端连"这是因果注意力"都无从得知。

**做法**：

- **IR**：attrs 从 `(scale, dropout, seed)` 扩到
  `(scale, dropout, seed, causal)`。infer 只要求头以外的批维一致，新增两条
  约束：k/v 头数必须相等、q 头数须是 k/v 头数的整数倍（`kv <= 0` 或除不尽
  即拒绝）；`causal` 必须是 bool。参考实现在 matmul 前按
  `np.repeat(kv, H // KV, axis=-3)` 展开，之后若 `causal` 则按右下对齐把
  `t > s + (T - S)` 置成 `finfo(dtype).min / 4`。
- **语义定死**：禁止位用有限大负数而不是 `-inf`。一是 f16 表示不了 -1e9，
  二是 `T < S` 时前 `S-T` 行整行被禁，`-inf` 会让 softmax 得到 NaN，有限
  大负数则退化成均匀分布，与"这些位置没有可见的 key"一致。`S == T` 时
  右下对齐就是标准下三角。causal 作用在 mask **之后**，即两者同时存在时
  causal 覆盖 mask。
- **前向内核**：`attention_fwd` 末尾新增 `group`（long long）与 `causal`
  （int）两个标量；`kvh = bh / group` 决定 k/v 基址（k 行偏移改为
  `(kvh*T + t)*D`，v 基址改为 `kvh*T*E`）；mask 之后加
  `if (causal && t > s + T - S) sc = -1e9f;`。kernel cache key 仍是
  `("attention", kind)`——group/causal 是运行期标量，不影响源码。
- **设备端**：解析 k/v 批维、校验整除、用 `kv_bh = bh // group` 做 reshape；
  causal 转 `int32` 随调用下发。形状非法时抛 `BackendCapabilityError`。
- **反向**：全部仍用已有 PORTABLE 算子，不新增 IR 节点。`_repeat_kv_like`
  用 `reshape/broadcast_to` 把 k/v 视图级重复到 q 头数（只在头数不同且都是
  静态整数时进入，cross attention 不会误触发）；`_reduce_kv_group` 在组维上
  `reduce_sum` 归约 dk/dv，两个函数互为伴随。causal 由
  `_attention_causal_gate` 造一张常量 bool 掩码再用 `where` 置负——不用加性
  偏置，因为 `T < S` 的整行全禁需要"所有位置同值"才能与前向一致。反向按行
  分块时传块起始行 `row_offset` 与全局 `total_s`，避免右下对齐被块边界切错；
  序列维非静态时明确抛 `NoGradientError`。
- **llama**：删掉 `(S,S)` mask 常量与 `_repeat_kv`，直接
  `attention(q, k, v, causal=spec.causal)`；k/v 保持 `num_kv_heads`。

**验证**：

- `tests/test_attention.py` 新增 15 条（GQA 前向/交叉长度/反向/符号批；
  causal 方阵/右下对齐/覆盖 mask/GQA+causal/反向/分块一致；内核源码中的
  `kvh` 偏移与 causal 条件；以及头数整除、causal 必须 bool 两条构图期拒绝）。
  全文件 `50 passed`。
- `tests/test_lower_kernel.py` 的手写对照物 `ATTENTION_SRC` 同步了新增参数与
  偏移（它不参与生产，只被逐 token 对照读取），`-k Attention` 4 passed。
- `tests/test_hip_backend.py` 新增 `TestHipAttentionGqaCausal` 4 条：GQA、
  causal、两者组合、f16 组合，与参考实现对齐（f32 1e-5，f16 5e-2）。
  单跑 `-k Attention` 7 passed。
- 全量 `3322 passed / 491 skipped / 504 subtests`，0 失败（新增 19 条，
  其中 4 条设备用例在全量批次里因既有的 HIP 探测问题被跳过，单跑通过）。

**收益**：以 S=2048、32 层、H=32 / KV=8、D=128 的 f32 训练图估算，图里少掉
512 MiB 的 mask 常量，以及每层约 50 MiB 的 kv 展开值（峰值实际减少量取决于
内存计划的复用）；设备端不再要求主机侧复制 kv，MQA（`KV=1`）同样可用。

**明确没做**：不按 causal 跳过上三角块——前向仍逐块算完再用 -1e9 禁止，
跳过块需要分块内核知道全局行列位置，收益留到有实测需求时再谈；CUDA 侧
`cuda/codegen.py` 的 `ATTENTION_SRC` 只做同步，不在生产路径。

## 5.33 符号批维下的归一化与切分反向：只要求真正用到的轴静态

**问题**：5.217 的动态形状契约里，自动微分是 per-op——执行器能按实际形状绑定
符号维，但反向规则大量调用 `_static()` 拿整张量形状，符号批维一进来就在构图期
抛 `NoGradientError`。最典型的是两条主干：`sum_axes` 的多轴归约（3D matmul 的
`db` 要沿 `(0,1)` 求和）与 LayerNorm / RMSNorm 的 `count`（每行元素数）。结果是
"batch 维符号、特征维静态"这种最常见的动态形状，连一层归一化 + 权重梯度都建不
出反向图；slice / pad / concat / repeat_interleave 同样因为整张量静态的要求被挡。

**做法**：

- **只收窄到用到的轴**：新增 `_static_axis(value, axis, what)`，只取一维长度，
  含符号时给出"第 N 维静态"的清晰错误。`slice` / `pad` / `concat` /
  `repeat_interleave` 改用它的切分轴 / 拼接轴 / 重复轴，其余轴（包括 batch）
  可以是符号维。
- **`sum_axes` 的符号回退**：多轴归约原路径要"保留维转置 + 合并成二维 + 沿末维
  归约"，合并后的长度需要运行期表达式。含符号维时改为**从大到小逐轴**
  `reduce_sum`（先删高轴，低轴下标不会被挪动），只依赖秩；求和顺序与二维化
  不同，是末位级等价。全静态输入仍走原路径，数值逐位不变。
- **归一化**：LayerNorm / RMSNorm 只要求归一化轴静态，`count` 仍是构图期常量；
  batch / 序列维不参与任何常量计算。归一化轴本身是符号时保留显式拒绝。
- 动态形状契约表里 `autodiff` 的说明同步改写（不再说 `sum_axes` 要求具体形状）。

**验证**：

- `tests/test_shape_contract.py` 新增 6 条：3D matmul 的 `db` 与 einsum 对拍
  （batch 1/3/7）；LayerNorm / RMSNorm 的符号图与静态图在**同一份输入**上逐位
  相等（`assert_array_equal`，batch 1/3/7）；标量 gamma/beta 的梯度形状仍是
  `()`；归一化轴含符号、切分轴含符号两条明确拒绝。全文件 `26 passed`。
- 相关子集（shape_contract / autodiff / train / train_loop / llama / dynamic）
  `250 passed / 49 subtests`。
- 全量 `3421 passed / 495 skipped / 570 subtests`，0 失败。

**明确没做**：`batch_norm` 的逐通道计数仍要求整张量静态（`(N,C,H,W)` 的
`N*H*W` 要写进图）；`embedding` / `gather` 的输出形状仍要求静态；设备态捕获
计划的形状复用没有动——CUDA Graph 的 grid 与缓冲在捕获时固定，换形状仍要
重捕获，这一条是硬边界；分段重算的入口守卫（`recompute` 仍是 `rejected`）
也保持不变。本轮只把"构图期能建出反向图"这条打通，数值验收覆盖主机参考后端。

## 5.34 前端支持图内 clamp 边界：广播比较 + where

**问题**：IR 的 `clamp` 边界写在节点属性里，只收常量；`torch.export` 对

```python
torch.clamp(x, min=lo, max=hi)   # lo / hi 是张量输入
```

导出的是 `aten.clamp.Tensor`（以及 `aten.clamp_min.Tensor` /
`aten.clamp_max.Tensor`），前端此前对这些 target 显式拒绝。凡是边界来自输入的
模型（动态范围裁剪、逐通道阈值、训练中可变的截断值）都没法导入，只能改写成
`min` / `max` 或先取常量——前者不保证 NaN 语义，后者直接丢失动态性。

**做法**：

- **等价展开**：新增 `_clamp_by_values`，把 `min(max(x, lo), hi)` 落成
  `where(lt(x, lo), lo, x)` 与 `where(gt(x, hi), hi, x)`。比较与 `where` 都是
  三方广播，边界可以是标量张量，也可以与 `x` 同形；NaN 时比较为 False，
  `where` 保留原值，与 torch 的透传语义一致。
- **参数解析**：张量边界不能用 `_aten_arg` 读——它返回的是 FX 节点对象而不是
  已翻译的 `Value`。改用 `_translate` 内已有的 `t(index, key)`，位置与关键字
  两种写法都从 `env` 取 `Value`，缺省仍返回 None（单边界算子）。
- **不静默 cast**：边界 dtype 与输入不同直接拒绝，错误信息要求显式 cast；
  与比较算子"同 dtype"的既有约定保持一致。
- 标量 `clamp` 分支的拒绝信息同步改写，指向张量形式这条新路径。

**验证**：

- `tests/test_frontend.py` 新增 3 条：`clamp(x, min=(1,4), max=(3,1))` 对
  `(3,4)` 输入端到端对拍，图里含 `where`、不含 `clamp`；`clamp_min` /
  `clamp_max` 的单边界各落成恰好一个 `where`；边界 dtype 不同（f64）被拒绝。
  全文件 `98 passed / 2 skipped`。
- 全量 `3423 passed / 495 skipped / 572 subtests`，0 失败。
- `README.md` 的生态段落同步：`masked_fill` 已支持（旧文误列为拒绝），
  图内 `clamp` 边界移出拒绝清单。

**明确没做**：边界不做自动 dtype 提升（要求显式 cast）；`copy_`、非零或
reflect 的 `pad`、非整数 `pow` 指数仍显式拒绝；没有为 `clamp` 新增设备内核，
`where` / 比较的既有设备路径直接复用。

## 5.35 前端支持 pad 的 reflect / replicate / circular

**问题**：IR 的 `pad` 只补零；`torch_export.py` 的 `aten.pad.default` 分支对
`mode != "constant"` 一律拒绝。凡是上游模型用 `F.pad(mode="reflect")` 做
边缘延拓（卷积前的 same padding、扩散模型 / U-Net 的边界处理、图像增强）都
无法导入，只能在外面改成常数填充或把预处理挪出模型——两种做法都改变了语义。

**做法**：

- **不新增原语**：三种模式的语义是"取输入自身的边界元素"，用已有重排算子
  拼出来即可，设备端不需要新内核（`flip` 早在 5.349 落地，设备可承接）。
  新增 `_nonconstant_pad_axis` 逐维展开，外层沿用原来逐对遍历 pad 列表的
  结构：
  - `reflect`：左填充取 `x[1:before+1]` 再 `flip`，右填充取
    `x[size-1-after:size-1]` 再 `flip`，与 `x` 在填充维 `concat`（左镜像不含
    边缘元素，与 numpy / torch 的 reflect 定义一致）；
  - `replicate`：取首 / 尾单个切片，`broadcast_to` 到目标长度后拼接——比
    重复 `concat` 少一次线性增长的参数表；
  - `circular`：左填充取尾部 `x[size-before:]`，右填充取头部 `x[:after]`。
- **上限与 torch 对齐并显式拒绝**：reflect 要求填充量 < 维长（严格），
  circular 要求 <= 维长（最多绕一圈）；超出时报错指向具体维与尺寸，而不是
  让空区间在 `slice` 的类型推导里变成一句无关的 `slice 区间非法`。
- **静态维**：非 constant 填充要读取边界元素，维长必须是静态 int，符号维
  显式拒绝；负 pad（裁剪）仍统一拒绝并提示改用 `slice`。
- `value` 只在 constant 下有意义，其它模式保持忽略（与 torch 一致）；
  非零 value 仍拒绝（IR 只有零填充，做整张量掩码常量代价不可控）。

**验证**：

- `tests/test_frontend.py` 把原来的 `test_pad_reflect_is_rejected` 换成
  `test_pad_modes`：三种模式分别在 `(1,1,4,4)` 上做两维非对称填充
  `(1,2,1,1)`、在 `(2,6)` 上做单维 `(2,1)`，共 6 个 subTest，与 torch eager
  逐位对拍（`atol=0.0`，全是搬运不应有数值差异）。constant 零填充的既有
  回归不变。全文件 `98 passed / 2 skipped`。
- 全量 `3423 passed / 495 skipped / 578 subtests`，0 失败。
- `README.md` 生态段落同步：`pad` 的三种非零模式移出拒绝清单，写明展开方式
  与上限。

**明确没做**：非零 `value` 的 constant pad；负 pad（裁剪）仍要求显式 `slice`；
`torch.nn.functional.pad` 在 torch 里对 1D 输入的非 constant 模式本身就不支持，
这里跟随同一约束、不加特殊处理；没有为这三种模式新增设备内核（`flip` /
`slice` / `concat` / `broadcast_to` 的既有设备路径直接复用）。

## 5.36 前端支持 constant pad 的非零 value

**问题**：IR 的 `pad` 只补零，`aten.pad.default` 对 `mode="constant"` 且
`value != 0` 一律拒绝（5.35 的「明确没做」）。`F.pad(value=...)` 在卷积 /
Transformer 的 attention bias、VAE 的边缘填充里很常见，拒绝意味着整个模型
无法导入。

**做法**：

- **不新增内核**：非零 constant 填充等价于"把每一维两端的新增区域换成
  value"。新增 `_constant_pad_axis`：建一个 0 维 `constant` 节点，按当前维
  用 `broadcast_to` 摊成 `before` / `after` 长度的块，再与原张量在该维
  `concat`。块形状由 `x` 的静态维直接推出，非拼接维沿用原形状（符号维可
  保留，`concat` 只要求拼接维静态）。
- **零值不换路**：`value` 为 0（或 pad 全零）仍走原来的单个 `pad` 节点，
  不为统一路径白造常量 / concat；非零时才建常量节点，全零 pad 不产生死节点。
- **标量归一**：`constant` 的 `value` 按 float 存、参考语义再转 dtype。bool
  归一成 0/1；i32 要求整数值（`value=1.5` 显式拒绝，避免 numpy 静默截断成
  1）；其余 dtype 原样透传。
- 负 pad（裁剪）仍统一拒绝并指向 `slice`，与 5.35 一致。

**验证**：

- `tests/test_frontend.py`：旧的 `test_pad_nonzero_value_is_rejected` 换成
  `test_pad_nonzero_value`：`value=1.0` / `-2.5` 各在 1D `(2,1)` 与 4D
  `(1,2,0,1,2,0)` 上填充，另加 i32 输入 `value=3` 的 2D case，共 5 个
  subTest，与 torch eager 逐位对拍（`atol=0.0`）；1D case 断言图里不含
  `pad`、含 `constant` 与 `concat`。新增
  `test_pad_zero_value_keeps_pad_node` 固定"零值仍只有一个 pad、不产生
  constant 节点"的回归。全文件 `99 passed / 2 skipped`。
- 全量回归：`3424 passed / 495 skipped / 583 subtests`，0 失败。
- `README.md` 生态段：非零 `value` 移出拒绝清单，写明拼接方式与"`value=0`
  仍走单个 `pad` 节点"。

**明确没做**：负 pad（裁剪）仍要求显式 `slice`；value 不做跨 dtype 提升
（输入 dtype 决定常量 dtype，i32 只校验整值）；没有新增设备内核
（`constant` / `broadcast_to` / `concat` 的既有设备路径直接复用）。

## 5.37 conv2d 的实现选择接入配置库

**问题**：5.333 把配置库接到执行期，但只覆盖逐元素 / 归约的 block 与
conv2d 的 tile / roc / cb。实现选择（tiled / im2col / implicit / winograd /
grouped）仍只由构造参数 `conv_impl` 决定：要么全局一刀切，要么改代码。
离线搜索已经知道某个形状下哪条实现更快，却没有路径落到执行期。

**做法**：

- `SchedulePolicy.overlay` 增加 `kinds` 参数，给字符串键（`impl`）声明类型；
  其余键仍按"正整数或 None"校验，旧记录的报错口径不变。
- `_ConvMixin._resolve_conv_impl`：显式 `conv_impl != "auto"` 直接返回（对照
  实验不受库干扰）；否则按 `conv2d_signature`（含 groups / layout）查库，
  库里的 `impl` 为 `None` 时回到 auto。入口解析一次，之后所有分派用局部
  `impl`，不再读 `self.conv_impl`。
- 白名单用后端自己的 `CONV_IMPLS`，排除 `auto` 与 `cudnn`：前者不是实现，
  后者要判断运行库是否存在、是否在 CUDA Graph 捕获期，仍走构造参数。
  非白名单值、以及 groups=1 时的 `grouped` 明确报错，不静默回落。
- `_pick_conv_kernel` / `_use_tiled_conv` 增加 `impl=None` 参数，`None` 时
  回退 `self.conv_impl`——执行计划预解析（`_winograd_static`）不查库，保持
  旧行为。
- `_conv2d_tiled` 的 overlay 一并申明 `impl` 键，避免同一份记录里的 `impl`
  被记成未知参数、把 `unknown` 统计冲高。
- NHWC 入口同样解析；库给出 `implicit` / `winograd` / `grouped` 等 NHWC
  没有的实现时，沿用原有的明确报错。
- cuDNN 的自动判断改为 `impl in ("auto", "cudnn")`：库覆盖成自研实现时不再
  被 `_pick_cudnn` 抢走。

**验证**：

- `tests/test_schedule_policy.py` 新增 13 条：`overlay` 字符串键（合法 / 空串
  与整型非法 / 同记录整型键仍校验）、库命中 implicit、值为 None 回 auto、
  显式 `conv_impl` 覆盖且不查库、非白名单与 `cudnn` / `grouped`+groups=1
  报错、`impl` 与 tile 键同记录时 unknown=0、layout 与 groups 参与命中。
  单文件 `39 passed`。
- `tests/test_conv_impl_pick.py` `24 passed`（`_pick_conv_kernel` 新增
  `impl` 参数后无回归）。
- 全量回归：`3437 passed / 495 skipped / 583 subtests`，0 失败。
- WSL HIP 冒烟：`(1,3,8,8)` conv 在库里写 `{"impl": "im2col"}`，入口解析为
  `im2col`、`unknown=0`，输出与 auto 逐位一致（max diff 0.0）。
- `README.md` 调优段与差距段同步：conv2d 的实现选择已接库；matmul 仍未接。

**明确没做**：不把 `impl` 放进 `tuning/cost.py` 的搜索空间（成本模型只认
tiled 的三个旋钮）；不支持库指定 `cudnn`；执行计划的 `_winograd_static`
仍按构造参数预解析（库覆盖只在执行期生效）；matmul 与 NHWC 分组 / f16 的
实现选择未接库。

## 5.38 matmul 的批量维展开方式接入配置库

**问题**：5.37 把 conv2d 的实现选择接进了配置库，matmul 仍只有一条路——
批量维全 1 时走二维 GEMM，否则走 StridedBatched，部分广播时先把批量维
物化成密集数组。这三件事都是 `auto` 里的固定判据：某张卡上 unit batch
走 StridedBatched 更快、或某个形状下部分广播物化的拷贝比多几次 launch
更贵，都没有路径把测量结果落到执行期。

**做法**：

- `tuning/signature.py` 新增 `matmul_signature(a_shape, b_shape, dtype=)`：
  两侧**完整形状**（含批量维）+ dtype。不折成 `M/N/K/batch`：同样的
  `batch=6`，`(2,3)` 与 `(6,)` 的展开方式与广播结构不同，测出来的配置
  不该互相命中。只校验秩 ≥ 2 与内维相等，广播留给执行期。
- `DeviceBackend` 增加 `MATMUL_MODES = ("auto", "strided", "loop")` 与
  构造参数 `matmul_mode`（CUDA / HIP 透传）。语义：
  `auto` 保持既有判据；`strided` 只要真有批量维就走 StridedBatched
  （unit batch 也走，用于在别的卡上复验 5.79 的结论）；`loop` 逐 batch
  调二维 GEMM。
- `_resolve_matmul_mode` 沿用 conv2d 的优先级：显式 `matmul_mode` →
  配置库 → `auto`。库里的键是 `mode`，`overlay(..., kinds={"mode": str})`；
  值必须是两条显式实现之一，`auto` 或未知值当场报错（写 `auto` 等于没说，
  静默接受会让人以为调优生效）。
- `loop` 对部分广播不再物化：`_align_batch` 给批量维补前导 1，按 out 的
  索引切片，广播维取 0 复用同一块视图，代价是 `prod(batch_shape)` 次
  launch。`auto` 的物化逻辑一行未动。
- 没有批量维、或批量维为空时，`strided` / `loop` 都退化成一次二维 GEMM
  ——此时三种模式逐位相同，不必报错。

**验证**：

- `tests/test_schedule_policy.py` 新增 17 条：`matmul_signature` 的批量维
  结构 / JSON 往返 / 两类坏形状；库命中 `loop`、值为 `None` 回 auto、
  显式 `matmul_mode` 覆盖且 `lookup=0`、未知值与 `auto` 报错、批量维结构与
  dtype 参与命中；以及 `auto` / `strided` / `loop` 的数值对拍（二维、
  unit batch、密集批量、部分广播、单侧无批量）逐位相同，并断言 loop 在
  `(2,3)` 批量下是 6 次 `sgemm`、没有 `batched`。单文件 `56 passed`。
- WSL HIP（RX 7650 GRE / gfx1100）冒烟：`(2,1,4,5) @ (2,3,5,6)`，库里写
  `{"mode": "loop"}`，`stats {'lookup': 1, 'hit': 1, 'miss': 0, 'cached': 0,
  'unknown': 0}`，与 auto / 显式 strided 输出 `array_equal`，max diff 0.0。
  真机上 HipBackend 的容器**不支持整数索引**（会降维），首版 `a[index]`
  直接报错；改成「长度为 1 的切片 + reshape」后通过。
- 全量回归：`3949 tests / OK / 491 skipped`，0 失败。
- `README.md` 调优段与差距段同步：matmul 的批量维展开方式已接库。

**明确没做**：不新增自研 GEMM / split-k 内核，选型只覆盖现有 cuBLAS /
hipBLAS 调用的组织方式；不把 `mode` 放进 `tuning/cost.py` 的搜索空间；
不改离线搜索脚本的默认空间（库里写什么由调用方决定）。

## 5.39 matmul 的展开方式进离线调优空间

**问题**：5.38 让配置库能在执行期覆盖 matmul 的 `mode`，但搜索侧还看不到
它——`tunable_ops()` 里没有 matmul，`tuning_space("matmul")` 会当成坏算子
报错，`benchmarks/tune.py` 也没有 matmul 用例。结果是 `mode` 只能靠手写
配置库或构造参数落地，"测出来哪个快"与"写进库"之间没有闭环。

另外核对签名时发现：tune.py 的 `_sig` 一直拼的是
`{"dtype": "f32", "inputs": [...]}`，而执行期 5.333 起用的是
`block_signature` 的 `{"dtype": "float32", "work": ..., "vec": ...}`，
两边**不同源**；本轮新增的 matmul 用例因此走 `matmul_signature`，
保证写进去的键执行期能命中。把全部旧用例统一到 `block_signature` 要复刻
执行期的 `work` / `vec` 推导，不在本轮范围，已记在"明确没做"。

**做法**：

- `device_shared.py` 增加 `_MATMUL_OP = "matmul"`，`_ALL_TUNABLE_OPS`
  并入它；`tunable_ops()` 因此自动包含 matmul，`_require_tunable` 不受影响
  （matmul 拧的不是 block）。
- `tuning_space("matmul")` 返回单参数 `mode`，候选是
  `(当前生效值,) + 其余 MATMUL_MODES`。`auto` 也在候选里：它表示"按判据
  自动"，不是像 `block=None` 那样"撤掉覆盖"。
- `set_tuning("matmul", {"mode": ...})` 走新增的 `_set_matmul_tuning`：
  未知参数、缺 `mode`、非法值（含 `None`）当场报错；合法值直接写
  `self.matmul_mode`，与 `_resolve_matmul_mode` 的"显式优先"共用同一字段，
  不新增一层查找。
- 构造参数被记为基线 `_matmul_mode_base`：`clear_tuning("matmul")` 与
  `clear_tuning()` 撤回到它，而不是硬编码回 `auto`；`tuning_config()`
  只在当前值与基线不同时才报 `{"matmul": {"mode": ...}}`。
- `benchmarks/tune.py` 新增两条用例：
  `matmul_batched`（两侧都有 `(4,4)` 批量维）与 `matmul_broadcast`
  （权重侧整批广播），签名都用 `matmul_signature(..., dtype="float32")`。
  两者都是单算子图，`apply_and_verify` 的严格对拍成立——三种 mode 只是
  展开方式不同，结果逐位一致。

**验证**：

- `tests/test_schedule_policy.py` 新增 6 条：matmul 在 `tunable_ops` 里、
  空间含三种候选且首候选是当前值、`set_tuning` 生效并进快照、四类坏配置
  （未知键 / 缺 mode / 未知值 / `None`）报错、`clear_tuning` 回到构造基线
  （单算子与全局各一次）、以及**离线签名往返**：用 `matmul_signature`
  写库 → `set_schedule` → `_resolve_matmul_mode` 命中 `loop` 且 `hit=1`。
  单文件 `62 tests OK`。
- 全量回归：`3955 tests / OK / 491 skipped`，0 失败。
- WSL HIP（RX 7650 GRE / gfx1100）冒烟：`tuning_space("matmul")` 给出
  `('auto', 'strided', 'loop')`；`set_tuning` 写 `loop` 后快照为
  `{"matmul": {"mode": "loop"}}`，与默认路径输出 `array_equal`、
  max diff 0.0；`clear_tuning` 后 `matmul_mode == "auto"`、快照为空。
- `benchmarks/tune.py` 的两条 matmul 用例可独立构建（各 1 个节点），
  签名与 `matmul_signature` 逐字段相同；ruff 通过。
- `README.md` 调优段与差距段同步。

**明确没做**：conv2d 的 `impl` 仍未进调优空间——不同实现（im2col /
implicit / winograd）的累加顺序不同，`apply_and_verify` 的严格对拍会
误报，需要先给"实现类旋钮"单独定义验收口径；旧用例的 `_sig` 尚未统一
到 `block_signature`（要复刻执行期的 `work` / `vec` 推导）；`mode`
仍不进 `tuning/cost.py` 的成本模型。

## 5.40 离线调优写库与执行期查库共用同一签名

**问题**：`benchmarks/tune.py` 的 `_sig` 从 5.333 之前一直拼
`{"dtype": "f32", "inputs": [[...], ...]}`，而执行期
`_launch_block` / `_reduce_block` 用的是 `block_signature(op, work=...,
vec=...)`，conv2d 用的是 `conv2d_signature(...)`。两边**不同源**，离线
搜索写进配置库的记录在执行期永远 miss——库里有数据、调优看起来跑过，
但换来的加速一点没生效。5.39 新增的 matmul 用例已经走
`matmul_signature`，旧用例没跟上。

**做法**（`benchmarks/tune.py`）：

- 删掉 `_sig`，全部改用 `aetherflow.tuning` 的签名入口：
  - 逐元素 8 条（add / add_broadcast / relu / gelu / sigmoid / silu /
    step / dropout_mask）：`block_signature(op, work=输出元素数)`。
    `vec` 不传，与执行期 `_grid(op, n)` 的默认 1 一致。
  - 归约 3 条（softmax / reduce_sum / layernorm）：
    `block_signature(op, work=归约列数)`。
  - conv2d：`conv2d_signature(x_shape, w_shape, padding=(1, 1),
    dtype="float32")`，与 `_conv_tiled` 的构图参数一致。
  - matmul 两条保持 5.39 的 `matmul_signature`。
- 广播用例的 `work` 取广播后的元素数（`4*32*64 = 8192`），不是输入形状
  里最小的那个；硅谷式的"按第一个输入算"会让 `add_broadcast` 与
  `add_same` 的签名互相错位。

**验证**：

- `tests/test_schedule_policy.py` 新增 `TestTuneCaseSignatures`：遍历
  `TUNE_CASES`，按各自的 feed 形状**独立**算一遍执行期的键（逐元素取
  元素数、归约取列数、conv 取 `(x, w, padding, dtype)`），断言与
  `case.signature` 逐字段相同；再把这份签名写进 `ConfigStore`，用
  `_scheduled_block` / `_scheduled_config` / `_resolve_matmul_mode` 去命中
  （12 条用例全部命中，`subTest` 逐条报失败）。单文件 `63 tests OK`。
- 全量回归：`3956 tests / OK / 491 skipped`，0 失败；ruff 通过。
- 本轮不改执行路径，无需真机复跑；签名一致性与设备无关。

**明确没做**：conv2d 的 `impl` 仍不进搜索空间（数值不等价，严格对拍会
误报）；不为 `_sig` 保留兼容层——它是 tune.py 的私有辅助，删除后若有
外部脚本依赖会在导入期直接失败，比静默 miss 更早暴露；配置库仍不参与
编译流水线。

## 5.41 conv2d 的实现选择进离线调优空间，验收口径按实现区分

**问题**：5.37 让 conv2d 的 `impl` 能通过配置库在执行期命中，5.39 把
matmul 的展开方式放进离线空间，但 conv2d 的 `impl` 一直留在空间外——
离线搜索只能调线程铺法（`tile_w` / `roc` / `cb`），改不了"走哪条内核"。
5.40 的"明确没做"写明了原因：不同实现（im2col 的 GEMM、implicit、
Winograd 的变换域）累加顺序不同，`apply_and_verify` 的逐位对拍必然误报。

**做法**：

- `device_backend`：
  - 构造时记 `_conv_impl_base`；`clear_tuning("conv2d")` 与全局清理都回到
    这个基线（构造时指定 `winograd` 的人，撤掉一轮覆盖后不该被改回
    `auto`），与 matmul 的 `_matmul_mode_base` 同口径。
  - `tuning_space("conv2d")` 从三键变四键：`impl` 的首候选是当前实现，其余
    来自后端自己的 `CONV_IMPLS`（CUDA 八条，多出 `cudnn` / `winograd_fused` /
    `grouped`；HIP 五条，多出 `grouped`）。
  - `set_tuning("conv2d", {"impl": ...})`：字符串且必须在 `CONV_IMPLS` 里，
    `auto` 合法（撤掉实现覆盖）；它与三个旋钮一起**先整份校验再落库**，
    `{"impl": "tiled", "tile_w": 0}` 不会留下半应用的实现。
  - `tuning_config()` 里 `impl` 与构造基线不同才出现——它没有 `None` 语义，
    不能用"非 None 才出现"的规则。
- `benchmarks/tune.py`：
  - 新增 `_mismatch`：含 `impl` 的 conv2d 记录用
    `np.allclose(rtol=1e-3, atol=1e-4)`，其余仍 `array_equal`；形状变化先抓。
    口径依据：换内核只改变舍入（f32 下约 1e-6 量级），走错实现或算错卷积
    的偏差是 O(1) 量级，1e-3 的相对余量不该放过后者。
  - `staged` 搜索对有 `impl` 的空间传 `first=("impl",)`：实现决定走哪条内核，
    而 `tile_w` / `roc` / `cb` 只对分块核有意义；默认"候选最少"的挑法可能
    先扫一个对当前实现无效的旋钮。
- `tests/test_cuda_backend.py` 的 conv 空间断言同步为四键。

**验证**：

- `TestConvImplTuning` 10 条：首候选跟随构造实现、`set_tuning` 生效并进
  快照、显式实现优先于库（`lookup == 0`）、`clear_tuning` 回构造基线、
  `auto` 是"覆盖成自动"而不是撤回基线、坏值 / 半应用 / 未知键 / 空配置
  全部拒绝。
- `TestTuneVerification` 4 条：逐位相同通过；5e-5 的相对偏差只在含 `impl`
  时放过，`tile_w` 与非卷积 op 仍逐位；1% 的偏差与形状变化都能抓住。
- `tests/test_schedule_policy.py` 单文件 `77 tests OK`；全量回归
  `3970 tests / OK / 491 skipped`；ruff 通过。
- 本地无 GPU，未跑真机 impl 搜索；本轮不动任何内核，只动空间与验收口径，
  `winograd` / `cudnn` 的实际最优留到下次真机调优复测。

**明确没做**：不同实现之间仍是"容差等价"而不是逐位等价；`apply_and_verify`
不检查性能回退（那是搜索的职责，验收只看结果对不对）；配置库仍不参与编译
流水线；真机上的 impl 搜索未复跑。

## 5.42 NHWC 分组卷积前向：f32 直算，f16 逐组 im2col

**问题**：`LayoutPropagation` 的翻转判据只看"空间算子 + 激活秩 4"，不看
`groups`；而设备端入口自 5.334 起一律拒绝 `groups != 1`。于是 depthwise /
分组卷积所在的连通区域会被整段翻成 NHWC，执行期却在 conv2d 节点上按契约报
"NHWC 只支持 groups=1"——能翻、不能跑。要绕开只能让 pass 在这类区域中间
切两刀转置，等于白丢整段收益。

**做法**：

- `lower/kernels/conv.py`：`conv2d_grouped(layout=...)`，`nhwc` 版只换三处：
  展平下标的分解顺序（`idx % C` 先得输出通道）、输入像素的步长
  （`GROUPS * CG` 个通道相邻）、分组循环里的偏移（`cstart + cg` 不变）；
  写回仍是 `out[idx]`，权重布局与分组语义不变。输入像素步长刻意不用参数
  `C`——那是**输出**总通道数，非 depthwise 分组下与输入通道数不相等。
  内核名带 `_nhwc` 后缀，缓存与日志据此分开。
- `backends/cuda/codegen.py`：`conv2d_grouped_source(layout="nchw")` 透传；
  HIP 侧经 `__getattr__` 复用同一份描述，不加显式方法。
- `backends/device_conv.py`：
  - `_conv2d_nhwc` 放开分组，校验 `c % groups == 0`、`o % groups == 0`、
    权重第 2 维等于组内输入通道 `c / groups`；`dims` 里的 `c` / `o` / `k`
    统一改成**组内**口径，逐组调用与直算核共用。
  - 分派：f32 的 `auto` / `grouped` 走一次覆盖全部组的直算核，bias 在核内
    融合；f32 显式 `im2col` 与全部 f16 走逐组切片（`x[..., gi*cg:(gi+1)*cg]`
    先 `ascontiguousarray`）+ im2col，再沿通道拼回。f32 分组在 `auto` 下
    选直算而不是逐组 im2col：NHWC 下每组通道相邻，直算核既省列矩阵，也省
    逐组切片那次物化拷贝。
  - `tiled` + `groups > 1` 仍显式拒绝（分块核的 shared staging 假设每个
    输出通道看全部输入通道）；f16 + 显式 `grouped` 拒绝（直算核全程 float）。
  - `_conv2d_grouped` 加 `layout` 参数：NHWC 输出 `(N, HO, WO, O)`，其余
    几何与 launch 参数不变。

**验证**：

- `tests/test_nhwc_native.py` 13 → 23 条：分组核 NHWC 版的分解顺序 / 像素
  步长 / `out[idx]` 写回；入口分派（f32 auto 直算、f32 im2col 逐组、f16 auto
  逐组、tiled 与 f16-grouped 拒绝、通道不整除与组内通道不一致拒绝）。
- `tests/test_layout.py::TestHipNativeNHWC` 新增 3 条真机用例：f32 分组（含
  bias）、depthwise（groups == C == O）、f16 分组逐组 im2col，均与 NCHW 同
  数据对拍；本地无 GPU 按既有口径跳过。
- 全量回归 `3980 tests / OK / 494 skipped`；ruff 通过。本轮不动 NCHW 内核
  描述，未在 ROCm 真机上复跑。

**明确没做**：f16 分组仍没有直算核（要新增 f16 的 `conv2d_grouped`，本轮
只保证能跑）；NHWC 分块核仍不支持分组；隐式 / Winograd / cuDNN 的 NHWC
没有补；池化反向的原生 NHWC 早已在 5.29 落地，README 里"池化反向仍只有
NCHW"是陈旧描述，本轮一并订正。


## 5.43 f16 分组直算核：存储跟随 dtype

**问题**：5.42 的 `conv2d_grouped` 把四个张量写死成 `type_name="float"`，
f16 时参数仍是 `const float*`，而 `Load` / `Store` 会按 dtype 选 `af_ld_h` /
`af_st_h`，源码无法编译。于是设备端只能让 f16 分组逐组走 im2col：
NHWC 下显式 `conv_impl="grouped"` 被拒绝，NCHW 下则被**静默**改成 im2col
（显式指定却没生效，属于要修的边界）。

**做法**：
- 内核：去掉 `conv2d_grouped` 四个 `Tensor` 的固定 `type_name`，让指针与
  存取函数跟随方言的 dtype（f32 → `float*` + `af_ld_f` / `af_st_f`，
  f16 → `unsigned short*` + `af_ld_h` / `af_st_h`）。累加器、偏置与乘加仍
  是 `float`，只在写回时舍入一次，与 im2col + hgemm 的语义一致。f32 的
  渲染结果除参数类型来源外逐字不变。
- NCHW 入口：f16 下显式 `grouped`（groups>1）走直算核；`tiled` /
  `implicit` / `winograd` / `winograd_fused` 仍明确拒绝。auto 保持 im2col
  默认——hgemm 在 f16 上更成熟，不把默认性能押在缺同形状 A/B 的直算上。
- NHWC 入口：去掉 f16 + grouped 的拒绝；f32 的 auto / grouped 与 f16 的
  显式 grouped 都走一次覆盖全组的直算核，f16 auto 仍逐组 im2col。

**验证**：
- `tests/test_nhwc_native.py`：新增 f32/f16 渲染对照（指针、`af_ld_h` /
  `af_st_h`、控制流）与 NCHW f16 分派两条（显式 grouped 直算、auto 逐组
  im2col）；原「f16 grouped 被拒」改为「走直算核」。
- `tests/test_lower_kernel.py`：分组核的 f16 断言从"指针仍是 float"改为
  `unsigned short*` + `af_ld_h` / `af_st_h`。
- `tests/test_cuda_backend.py`：新增
  `TestCudaFloat16.test_conv2d_grouped_impl_for_f16`，真机上比较 f16 直算与
  im2col 的输出；本地无 GPU 按既有口径跳过。
- 全量回归 `3984 tests / OK / 495 skipped`；ruff 通过，未在 ROCm 真机上复跑。

**明确没做**：f16 的 auto 不走直算（保持 im2col 默认，缺同形状 A/B）；
NHWC 分块核仍不支持分组；隐式 / Winograd / cuDNN 的 NHWC 仍未补。


## 5.44 NHWC 隐式 GEMM（含分组）

**问题**：分块直算与 im2col 都有 NHWC 版，隐式 GEMM 仍只有 NCHW。K 落在
(32, 400] 的目标形状在 NHWC 图上只能退回逐 batch im2col，物化列矩阵。

**做法**：
- 内核：`conv2d_implicit(layout="nhwc")` 只换两处寻址——输入像素按
  `((ih*W+iw)*C + c)` 取（`Paren` 显式补齐，`cstyle` 的 `Bin` 打印不按优先级
  加括号），输出按 `((n*HO+ho)*WO+wo)*O+oc` 写回；窗口 staging、K 分块与
  累加逻辑逐字不变。内核名带 `_nhwc` 后缀，与其它布局版一致。
- 入口：NHWC 白名单加入 `implicit`；groups=1 时显式 `implicit` 直接走隐式核
  （bias 融进写回）；分组时逐组 `ascontiguousarray` 切出组内连续视图再调用
  （与逐组 im2col 同一代价），最后沿输出通道拼回、bias 统一广播。
- NCHW 侧的对称放开：分组 implicit 不再被拒，逐组切片（通道天然连续、零拷贝）。
- auto 不变：NHWC 的 auto 仍不选 implicit（缺同形状 A/B），NCHW 判据不动。

**验证**：
- `tests/test_nhwc_native.py`：隐式核渲染断言（输入 `* C`、输出 `* O + oc`），
  NHWC 单组 / 分组 / f16 拒绝三条入口分派，NCHW 分组 implicit 与 f16 拒绝。
- `tests/test_layout.py`：真机 `HipBackend(conv_impl="implicit")` 的 NHWC vs
  NCHW 单组与分组对拍（含 bias），本地无 GPU 按既有口径跳过。
- `tests/test_cuda_backend.py`：原「隐式拒绝 groups」改为「分组隐式与逐组
  im2col 一致」，bias 有/无两侧都测。
- 全量回归 `3992 tests / OK / 497 skipped`；ruff 通过。

**明确没做**：f16 隐式仍被入口拒绝（核内累加器与参数类型固定为 float）；
NHWC 的 auto 不选隐式；Winograd / cuDNN 仍只有 NCHW。


## 5.45 NHWC Winograd 四段版

**问题**：分块 / im2col / 隐式都有 NHWC 版，Winograd 四段版仍只接受 NCHW，
NHWC 图上的 3x3 宽通道形状只能退回分块或 im2col。

**做法**：
- 内核：`winograd_input_transform(layout="nhwc")` 只换读 `x` 的寻址，从
  `((n*C+c)*H + ih)*W + iw` 改成 `((n*H+ih)*W + iw)*C + c`（`Paren` 显式补齐
  乘法优先级）；`winograd_output_transform(layout="nhwc")` 只换写 `y` 的寻址，
  从 `((n*O+o)*HO + oh)*WO + ow` 改成 `((n*HO+oh)*WO + ow)*O + o`。`U` / `V` /
  `M` 是内部缓冲，两种布局完全相同，因此 16 路 GEMM 逐字不变。内核名带
  `_nhwc` 后缀。
- 设备路径：`_conv2d_winograd(layout=...)` 负责三件事——`out` 形状切成
  `(N,HO,WO,O)`、输入 / 输出变换的源码参数带上 layout、launch 缓存键带上
  layout（否则两种布局会共用同一份已编译内核）。权重变换与 GEMM 不受影响。
- 入口：NHWC 白名单加入 `winograd`；限定 groups=1、f32、3x3 / stride=1 /
  dilation=1，不满足显式报错；bias 融进输出变换。auto 不变（仍是分块 /
  im2col 二选一），融合版 `winograd_fused` 保持 NCHW。
- HIP 不变：`_HIP_CONV_IMPLS` 本来就不含 winograd。

**验证**：
- `tests/test_nhwc_native.py`：两种布局的输入 / 输出变换渲染断言（`base`、
  `obase` 的下标与内核名），显式 winograd 的布局透传与 bias，几何 / f16 /
  groups 三条拒绝，NHWC 白名单拒绝改用 `winograd_fused`。
- `tests/test_cuda_backend.py`：新增 `TestCudaConvWinograd`，真机上比较
  Winograd NHWC 与 NCHW（要求逐位相等，含 bias）以及与参考实现的对拍；
  本地无 GPU 按既有口径跳过。
- 全量回归 `3999 tests / OK / 499 skipped`；ruff 通过。

**明确没做**：融合版 `winograd_fused` 仍只有 NCHW；NHWC 的 auto 不选
Winograd；HIP 仍未开放 winograd 实现。


## 5.46 NHWC 融合版 Winograd

**问题**：5.45 只接了四段版；显式 `conv_impl="winograd_fused"` 在 NHWC 图上
仍被入口拒绝，想做 fused 的对照实验只能换回 NCHW。

**做法**：
- 内核：`winograd_fused(layout="nhwc")` 复用 5.45 的两组寻址——输入
  `((n*H+ih)*W+iw)*C+c`、四个输出像素 `((n*HO+oh)*WO+ow)*O+oo`；`sv` / `U`
  与线程分工（`TT*O` 个线程、共享内存 `16*C*TT*4`）完全不变。四个 `Store`
  统一收口到 `to_out(oh, ow)`，NCHW 分支展开与改动前逐字相同。内核名带
  `_nhwc` 后缀。
- 设备路径：`_conv2d_winograd_fused(layout=...)` 只做三件事——`out` 形状切成
  `(N,HO,WO,O)`、源码参数带 layout、launch 缓存键带 layout。权重变换与 `U`
  驻留逻辑不受影响。
- 入口：NHWC 白名单加入 `winograd_fused`，与四段版合并成同一分支（同样的
  groups=1、f32、3x3 / stride=1 / dilation=1 判据，bias 融进写回）。auto
  仍不选 Winograd。
- HIP 不变：`_HIP_CONV_IMPLS` 本来就不含 winograd / winograd_fused。

**验证**：
- `tests/test_nhwc_native.py`：融合版的 `base` / `obase` / 四个 `Store` 渲染
  断言与内核名；显式分派的实现选择按 `impl` 参数化，bias 与布局透传；几何 /
  f16 / groups 三类拒绝同时对两个版本断言；未知实现改用 `cudnn`。
- `tests/test_cuda_backend.py`：`TestCudaConvWinograd` 参数化到两个实现，
  真机上均要求 NHWC 与 NCHW 逐位相等，并与参考实现按 1e-4 对拍。
- 全量回归 `3999 tests / OK / 499 skipped`；ruff 通过。

**明确没做**：NHWC 的 auto 仍不选 Winograd；HIP 仍未开放 winograd；融合版
的 NHWC 路径暂不接执行计划的 `resident` 权重盒（NHWC 入口本来就不经过
`_prepare_plan` 的卷积融合，行为与 5.45 的 NHWC 四段版一致）。


## 5.47 interpolate 双三次（bicubic）

**问题**：5.351 只做 `nearest` / `bilinear`，`bicubic` 在构图期被拒。双三次
是超分 / 上采样回路的常用口径，缺它只能提前在宿主用 numpy 做插值，整张图
被钉死在静态形状。

**口径（以 PyTorch `F.interpolate(mode="bicubic")` 为准，本机 torch 2.13
逐位对拍确认）**：
- 坐标公式与 bilinear 相同：`align_corners=False` 用
  `src = ((2*dst+1)*in - out) / (2*out)`，`True` 用 `src = dst*(in-1)/(out-1)`；
  区别是**源坐标不截断**，`i0 = floor(src)`，`t = src - i0`。
- 四个 tap 为 `i0-1 .. i0+2`，**索引各自夹到 `[0, in-1]`**——边界格会重复
  取边界像素，不是跳过。
- 权重是 Keys 核 `a=-0.75` 的闭式：`w0 = a*t*u^2`、
  `w1 = ((a+2)t-(a+3))t^2+1`、`w2 = ((a+2)u-(a+3))u^2+1`、`w3 = a*t^2*u`，
  `u = 1-t`，权重和恒为 1（含负权重）。
- 前向 4x4=16 项累加；反向把 `dy * wh * ww` 原子加到 16 个（可能重复的）
  输入格，边界重复命中自然累加。

**做法**：
- 参考语义：`ir/ops.py` 加 `_cubic_axis`（float64 算 `t` / 权重、整数算 tap）
  与 `_ref_interpolate` / `_ref_interpolate_backward` 的 bicubic 分支。
- 设备内核：`lower/kernels/interpolate.py` 加 `_floor_div`（C 的 `/` 向零截断，
  负数用 `(num-den+1)/den` 还原 floor）、`_clamp_index`、`_cubic_axis`（生成
  `num / den / i0 / rem / t / u / t0..t3 / w0..w3` 的 Let 序列）与
  `interpolate_bicubic` / `interpolate_bicubic_backward`；`codegen.py` 加两个
  `*_source(align_corners)`；`device_pool.py` 的 `_interp_geometry` 与两个
  `_op_*` 白名单放开 bicubic，内核缓存键沿用 `_ac` / `_half` 变体。
- conformance：bicubic 与 bilinear 共用 `align_corners` 分支（判据从
  `mode == "bilinear"` 改成 `mode != "nearest"`），新增放大 / align / 缩小 /
  反向四条形态。

**验证**：
- `tests/test_ops_extra.py`：独立 numpy 版 bicubic 与 IR 参考实现按 1e-9 对拍；
  梯度与中心差分（放大 / 缩小 × 两种 align）；常量图在 0.75 下 `atol=1e-12`
  不变；边界格重复 tap 的显式用例断言 2x2→4x4 首格 `-0.31640625`、末格
  `3.31640625`（与 PyTorch 逐位相同，索引 0 累计 `w0+w1+w2=1.10546875`）。
- 全量回归 `4001 tests / OK / 499 skipped`；ruff 通过。

**明确没做**：三线性（5D）、`antialias`（先模糊再采样）、`scale_factor`
（输出尺寸依赖输入形状，需构图期现算）仍未做；双三次的 CUDA 真机内核只做
渲染检查与本机单测，本机无 GPU，按既有口径跳过真机执行。






## 5.48 interpolate 的 scale_factor

**问题**：5.351 / 5.47 的 `interpolate` 只接受 `size`，`scale_factor` 在构图期
被拒。PyTorch 的默认口径（`recompute_scale_factor=None/False`）并不等价于
"先算 size 再用 in/out 坐标"，非整数 scale 下两者坐标不同；按 size 换算会让
输出与 `F.interpolate` 对不上。

**探针结论（本机 torch 2.13 实测）**：
- 输出尺寸 = `floor(in * scale)`：`in=5,s=1.7 -> 8`、`4,0.6 -> 2`、`7,3 -> 21`。
- 默认口径用 `scale = 1/scale_factor`（double 算完落 float32）直接参与坐标：
  - nearest：`src = scale * dst`，再夹到 `[0, in-1]`；
  - bilinear：`src = scale*(dst+0.5) - 0.5`，负值截到 0；
  - bicubic：同 bilinear 但不截断（`i0 = floor(src)`）。
- `recompute_scale_factor=True` 才等价于"先换算成 size"。默认不是它。
- **`align_corners=True` 时 PyTorch 的 `area_pixel_compute_scale` 忽略
  scale_factor**，直接返回 `(in-1)/(out-1)`——与 size 口径完全一致，因此
  align 情形复用原有整数坐标内核，不传 scale。
- 参考实现用 float32 坐标 + float64 权重，与 torch 的 max|diff| 在 1e-6 量级
  （浮点舍入）。

**做法**：
- 参考语义 `ir/ops.py`：`_interp_size` 未给 size 时返回 None；新增
  `_interp_scale`（正有限标量或长度 1/2 序列）与 `_interp_target`
  （size 优先，否则 `floor(in*scale)`，要求静态 H/W 且输出 >=1）；`_interp_axis`
  与 `_cubic_axis` 加 `scale` 参数（`np.float32(1/s)`，nearest 的 `floor(sf*dst)`、
  双线性的 `sf*(dst+0.5)-0.5` 再截下界）；`_ref_interpolate*` 在
  `align_corners=True` 时把 scale 置 None。
- 内核算子 `lower/kernels/interpolate.py`：`_params(scale)` /
  `_backward_params(scale)` 末尾追加 `Scalar("float", "SH/SW")`；新增
  `_nearest_index_scale`（`(int)(SH*oh)`）、`_bilinear_index_scale`
  （`src = SH*(oh+0.5f)-0.5f`，负值 If 置 0）与 `_cubic_index_head`
  （scale 分支 `i0 = (int)floorf(src)`）；6 个 kernel 构造函数加 `scale` 参数。
  `codegen.py` 的 6 个 `*_source` 同步透传。
- 调度 `device_pool.py`：`_interp_geometry(attrs, where, in_h, in_w)` 返回
  `(mode, align, OH, OW, RH, RW)`，RH/RW 为 `1/scale`（size 或 align 时为
  None）；scale 时缓存键加 `_scale` 后缀、参数末尾追加
  `np.float32(rh), np.float32(rw)`；align 情形自动落回 size 内核。
- conformance：`_interpolate` / `_interpolate_backward` 支持 `scale_factor`，
  输出形状按 `floor(in*s)` 推导；新增 nearest / bilinear / bicubic /
  align / 反向缩小 / 反向最近邻 6 条形态。
- README 算子行补 5.48 说明，并把 `scale_factor` 从"显式拒绝"里去掉。

**验证**：
- 临时探针脚本（已删）三份：输出尺寸与三态 `recompute`、公式 f32/f64 变体、
  参考实现对拍 torch（10 组 scale 形态 + 错误路径），前向 / 反向均在 1e-6
  量级。
- `tests/test_ops_extra.py`：独立 numpy 实现同步成 f32 坐标口径，nearest /
  bilinear / bicubic 前向 `atol=1e-6`；`align_corners=True` + scale 与显式
  size 逐位相同；bilinear / bicubic 梯度对中心差分；nearest 梯度总和 =
  dy 元素数；常量图不变；负 / 零 / inf / nan / bool / 空序列 / 三维序列 /
  字符串 scale、符号 H/W、输出 <1 均显式报错。
- `RunConformance` 的 16 条 interpolate 形态（含新增 6 条）全部 executed、
  err=0；`tests/test_conformance.py` OK（skipped=4）。
- 全量回归 `4009 tests / OK / 499 skipped`（基线 4001 + 新增 8 条测试）；
  ruff 0.17.6 通过。

**明确没做**：三线性（5D）、`antialias`；scale 仍要求静态 H/W（输出尺寸必须
构图期确定）；CUDA 真机只做渲染与单测，本机无 GPU，按既有口径跳过。


## 5.49 interpolate 的 recompute_scale_factor 与 size/scale 互斥

**探针结论（torch 2.13.0+cpu 实测）**：
- `size` 与 `scale_factor` 同时给出 -> `ValueError: only one of size or
  scale_factor should be defined`，三种 mode 一致；5.48 的"size 优先"与此不符，
  本版改为互斥报错。
- `recompute_scale_factor=True` 与显式 `size=floor(in*s)` **逐位相同**
  （nearest / bilinear / bicubic、align_corners 两种，max|diff| = 0.0）；
  `None` / `False` 互相相同、且与 size 口径有可见差异
  （nearest 6.0、bilinear 2.05、bicubic 2.33）。
- `align_corners=True` 时三种 recompute 取值结果一致（PyTorch 忽略 scale）。

**做法**：
- `ir/ops.py`：新增 `_interp_recompute`（bool / None，其余类型报错）；
  `_interp_target` 在 size 与 scale 同时非 None 时报错，`recompute=True` 时
  计算 `floor(in*scale)` 后把 scale 置 None（走 size 的 in/out 坐标）；
  前向 / 反向 `attrs_schema` 与 doc 同步。
- `ir/grad_rules.py`：反向透传 `recompute_scale_factor`，避免前向按 size 口径、
  反向却按 1/scale 口径错位。
- `device_pool.py`：`_interp_recompute` + `_interp_geometry` 同步互斥与回退；
  recompute=True 时 RH/RW 为 None，自动复用 size 内核，缓存键不带 `_scale`。
- conformance：`_interpolate` / `_interpolate_backward` 支持
  `recompute_scale_factor`，新增 True / False / 反向 True 三条形态（共 19 条
  interpolate 形态）。
- tests：recompute=True 与显式 size 前向逐位相同、梯度逐位相同；False 与缺省
  完全相同；size+scale 互斥报错；非 bool recompute 报错；设备 `_interp_geometry`
  的互斥 / recompute / align 回退纯逻辑单测。
- README 算子行补 5.49 说明。

**验证**（本机无 GPU，设备内核仍按既有口径只做渲染与单测）：
- `tests.test_ops_extra.TestInterpolate` 28 条 OK。
- `RunConformance` 的 19 条 interpolate 形态全部 executed、failed 为空。
- 全量回归 `4015 tests / OK / 499 skipped`（5.48 基线 4009 + 新增 6 条）；ruff
  0.17.6 通过。

**明确没做**：`antialias`、三线性（5D）。`recompute_scale_factor` 是 PyTorch
的 deprecated 参数，这里只做语义对齐，不向用户推荐。


## 5.50 interpolate 的 antialias

**探针结论（torch 2.13.0+cpu 实测；float64 numpy 模型在 14 个 case 上与
torch 逐位一致，maxdiff ≤ 4.4e-16）**：
- `antialias=True` 只允许 `bilinear` / `bicubic`；`nearest + antialias` 直接
  报错。`align_corners=True + antialias=True` 在 torch 里能跑，但与统一模型
  不符（maxdiff≈0.11）且官方未定义，本版**拒绝**而不是猜一个口径。
- 每轴独立：给了 `scale_factor` 时 `s = 1/scale_factor`，否则 `s = in/out`；
  `k = max(s, 1)`；半径 `radius = k`（bilinear）/ `2k`（bicubic）。
- `src = s*(o+0.5) - 0.5`；bilinear 时 `src = max(src, 0)`，bicubic 不截断。
- tap 取 `i ∈ [ceil(src-radius), floor(src+radius)]`，只保留 `0 <= i < in`，
  权重 `kernel((i-src)/k)`，最后**除以权重代数和归一化**。
- bilinear 核 `max(0, 1-|d|)`；bicubic AA 的 Keys 参数是 `a=-0.5`（非 AA 的
  `a=-0.75` 不变）。
- 上采样时 `k=max(s,1)` 让 bilinear AA 退化成标准双线性（逐位相同）；
  bicubic AA 上采样仍与普通 bicubic 不同（0.0335）。
- `recompute_scale_factor=True + antialias` 与显式 size 口径逐位相同。

**做法**：
- `ir/ops.py`：新增 `_interp_antialias`（bool 校验；nearest、align_corners=True
  报错）、`_aa_kernel`、`_aa_tap_count = ceil(2*radius)+2`、`_aa_axis`（返回
  定长 taps / weights，越界 tap 权重置 0 但下标夹到 `[0, in-1]`，权重按列和
  归一化）；前向 / 反向 `attrs_schema` 与 doc 同步。
- `ir/grad_rules.py`：反向透传 `antialias`，避免前向 AA、反向却按普通核。
- `lower/kernels/interpolate.py`：新增 `interpolate_aa` / `interpolate_aa_backward`。
  tap 数是构图期常量（`ceil(2*radius)+2`，编入 kernel cache key），运行期用
  `For` 循环算 `raw = lo+i`、核值、有效性与夹取下标；前向双循环累加后除以
  `hsum*wsum`，反向 `atomicAdd(g/(hsum*wsum) * wh * ww)`。越界 tap 权重为 0，
  但读 / 原子加用夹取后的下标，避免越界访存。
- `backends/cuda/codegen.py` 新增 `interpolate_aa_source` /
  `interpolate_aa_backward_source`；`backends/device_pool.py` 新增
  `_interp_antialias` / `_interp_aa_taps`，`_interp_geometry` 改返回 7 元组
  （多一个 antialias），AA 时统一走浮点 `s` 口径（size 口径给 `in/out`，
  scale 口径给 `1/scale`）。
- conformance：`_interpolate` / `_interpolate_backward` 支持 `antialias`，新增
  10 条形态（双线性 / 双三次的下采样与上采样、mixed axes、scale 口径、
  recompute、3 条反向；interpolate 形态共 29 条）。
- tests：独立变长 tap 的参考实现（与 IR 的定长数组写法不同）8 组对拍；
  上采样与普通双线性逐位相同；下采样确与普通双线性不同；反向有限差分
  （bilinear / bicubic，atol=1e-5）；拒绝 nearest + AA、align_corners + AA；
  设备 `_interp_geometry` 的 AA 口径与拒绝纯逻辑单测。
- README 算子行补 5.50 说明。

**验证**（本机无 GPU，设备内核仍按既有口径只做渲染与单测）：
- `tests.test_ops_extra.TestInterpolate` 35 条 OK。
- `tests.test_conformance` 18 条 OK / skipped=4（新增 10 条 AA 形态，设备侧
  在本机跳过，待有卡机器复跑）。
- 全量回归 `4022 tests / OK / 499 skipped`（5.49 基线 4015 + 新增 7 条）；
  ruff 0.17.6 通过。

**明确没做**：三线性（5D）；AA + `align_corners=True` 明确拒绝而不是近似；
设备真机只做渲染与单测（本机无 GPU），依赖 conformance 在有卡机器上复跑。


## 5.51 interpolate 的 5D（nearest / trilinear）

**探针结论（torch 2.13.0+cpu 实测；独立 8 角 numpy 模型在 10 组 size / scale /
align / recompute 前向与 2 组反向 scatter 上与 torch 逐位一致）**：
- 5D（NCDHW）只支持 `nearest` / `trilinear`；`bicubic` 直接
  `NotImplementedError`，`antialias` 没有 5D 语义。
- `nearest`：三轴各自 `floor(o*in/out)`（size 口径）或 `floor(o/scale)`
  （scale 口径），源下标独立组合；输出格重复命中同一源点时反向必须累加。
- `trilinear`：三轴各自算一维 `(i0, i1, λ)`，输出是 8 个角
  `λd^a·λh^b·λw^c` 的权重积；与三轴各自 4D `bilinear` 的复合逐位一致。

**out==in 的 scale 特例（本轮实测，顺带修正 4D 的既有边界）**：
- 给了 `scale_factor` 但 `floor(in*s) == in` 时，4D `nearest` / `bilinear`
  与 5D `trilinear` 对该轴**原样拷贝**；4D `bicubic` 与 5D `nearest`
  **没有**这条早退（仍按 `1/scale` 取坐标）。
- 实测：4D in=3/4、sf=1.2（out==in）→ nearest / bilinear 输出
  `[0,1,2(,3)]`；4D bicubic 首格 `-0.0525`；5D trilinear `[0,1,2]`；
  5D nearest `[0,0,1]` / `[0,0,1,2]`（即 `floor(dst/1.2)`）。因此
  `_interp_axis` 新增 `same_size_identity`，5D nearest 调用时传 `False`。
- 4D 既有用例没覆盖 out==in，行为变化未破坏现有测试；新增 4D 对照单测锁住。

**做法**：
- `ir/ops.py`：`_interp_size` / `_interp_scale` 接受 int 或 1/2/3 元素序列；
  `_interp_target` 增加 `in_d`，按 `ndim=2/3` 展开长度 1 的属性并校验长度；
  `_interp_mode` / `_interp_antialias` 增加 `rank`（5D 只 nearest/trilinear，
  拒绝 bicubic 与 antialias）；`_interp_axis` 增加 `same_size_identity`；
  `_infer_interpolate` / `_ref_interpolate` / `_infer_interpolate_backward` /
  `_ref_interpolate_backward` 增加 5D 分支（三轴索引 / 8 角散射），doc 同步。
- conformance：`_interp_out` 按 `shape[2:]` 泛化（不再写死 H/W），反向 dy
  形状随之派生；新增 10 条 5D 形态（nearest / trilinear 的 size、上采样、
  下采样、align、scale、recompute，2 条反向 `deterministic=False`）。
  interpolate 形态共 27 条。
- tests：独立三轴 8 角参考实现（与 IR 的 8 角循环是不同写法对应不同路径），
  覆盖 size / scale / align / recompute / 常量 / 单体素、反向有限差分与
  最近邻重复计数、符号 batch、4D/5D 秩与属性长度拒绝、5D bicubic/antialias
  拒绝；4D 侧补 out==in 的 nearest/bilinear/bicubic 口径对照。
- README 算子行把"三线性（5D）构图期显式拒绝"改成已支持，并写明
  5D bicubic / antialias 拒绝、设备端仍只承接 4D。

**验证**（本机无 GPU，设备内核仍只承接 4D）：
- `tests.test_ops_extra.TestInterpolate` 36 条 OK（新增 1 条 4D out==in）。
- `tests.test_ops_extra.TestInterpolate5D` 13 条 OK。
- `tests.test_conformance` 18 条 OK / skipped=4；参考后端 234 张图全 PASS
  （5.50 基线 224 + 新增 10 条 5D）。
- 全量回归 `4036 tests / OK / 499 skipped`（5.50 基线 4022 + 新增 14 条）；
  ruff 0.17.6 通过。
- 临时探针 / 对拍脚本（`_tmp_5d_probe.py`、`_tmp_5d_ref.py`、
  `_tmp_5d_dbg.py`）用完即删，结论已并入本章。

**明确没做**：5D `bicubic` 与 5D `antialias`（PyTorch 5D 同样没有，构图期
显式拒绝）；设备端 5D 内核（`_op_interpolate` / `_op_interpolate_backward`
的秩检查显式报 `BackendCapabilityError`，参考后端完整承接，conformance
记为 refused 合规）。


## 5.52 设备端 interpolate 的 out==in scale 口径对齐

**问题**：5.51 修正参考层 `_interp_axis` 的 out==in 特例后，设备调度层
`_interp_geometry` 仍无条件返回 `1/scale`。同一条 4D 图在参考后端与设备后端
会在"scale 上采样且 floor(in*s)==in"的轴上分叉：参考输出原值，设备按
`1/scale` 偏移。这属于跨层语义不一致，必须在设备侧同步。

**实测（torch 2.13.0+cpu，4D，独立逐轴探针）**：
- 非抗锯齿：`nearest` / `bilinear` 在 out==in 轴原样拷贝；`bicubic` 仍按
  `1/scale`（in=4、sf=1.2 时首格 `-0.0525`）。
- 抗锯齿：`bilinear` / `bicubic` 在 out==in 轴都原样拷贝（AA 内核的早退）。
- `size` / `align_corners` / `recompute_scale_factor` 走 in/out 比例，
  out==in 时天然恒等，不需要特例。

**做法**：`_interp_geometry` 的 scale 分支在 `oh == in_h` / `ow == in_w` 时把
对应 `RH` / `RW` 置 `1.0`，条件是 `antialias or mode != "bicubic"`；size 与
align/recompute 分支不变。AA 的 tap 数由 `k=max(s,1)` 决定，out==in 时 s 从
`1/1.2≈0.833` 变成 `1` 并不改变 tap 数（都是 4 / 6），只把坐标归位。

**验证**：
- 新增 `test_device_geometry_scale_identity_axis`：覆盖 nearest / bilinear /
  非 AA bicubic / AA bilinear / AA bicubic 五种口径。
- `tests.test_ops_extra.TestInterpolate` 37 条 OK。
- 全量回归 `4037 tests / OK / 499 skipped`；ruff 0.17.6 通过。
- 临时探针 `_tmp_aa_identity.py` 用完即删，结论并入本章。

**仍缺**（明确没做）：设备端 5D 内核（nearest / trilinear 前向 + 反向）。
当前 5D 在设备端按 `BackendCapabilityError` 显式拒绝，参考后端与 conformance
完整承接；5D `bicubic` / `antialias` 与 PyTorch 一样不支持。


## 5.53 设备端 5D interpolate 内核（nearest / trilinear 前向 + 反向）

**目标**：把 5D（NCDHW）从设备调度层的"显式拒绝"变成真承接，语义继续以
`ir/ops.py` 的 `_ref_interpolate` 为唯一口径。5D 只支持 `nearest` /
`trilinear`；`bicubic` 与 `antialias=True` 构图期已拒绝，设备端不重复判断。

**内核**（`lower/kernels/interpolate.py`，CUDA / HIP 共用）：
- `interpolate_nearest3d` / `_backward`、`interpolate_trilinear` /
  `_backward`，各带 `scale` 变体；size 与 scale 两种口径编译成不同源码
  （与 4D 的做法一致，执行期不分支）。
- 5D 索引布局 `_FIVE_D_LAYOUT = Layout(("n","c","d","h","w"), ...)`；
  平面下标统一走 `_flat_5d`（`((d*H + h)*W + w)`），偏移量用 `long long`，
  避免大张量（D*H*W 超 2^31）溢出。
- trilinear 三轴各自展开成 `i0/i1 + lam`，8 角权重是三轴 `(1-lam, lam)` 之积；
  反向每个角一条 `AtomicAdd`，重复命中（下采样 / scale<1）按 atomicAdd 累加。
- 8 角公式复用 `_bilinear_index` / `_bilinear_index_scale`，与 4D 的双线性
  坐标逐字一致；scale 口径 `src=(1/scale)*(dst+0.5)-0.5` 下界截 0。

**几何解析**（`backends/device_pool.py`）：
- 新增 `_interp_scale3`：`scale_factor` 允许标量或长度 1/3 序列，长度 1 三轴
  展开，长度 2 显式拒绝（5D 没有"只给 H/W"的口径）。
- 新增 `_interp_geometry3d(attrs, where, in_d, in_h, in_w)`，返回
  `(mode, align, OD, OH, OW, RD, RH, RW)`；`recompute_scale_factor=True` 或
  `align_corners=True` 回退 size 口径（`R*` 全 None）；size 与 scale 互斥。
- **scale 口径的恒等轴只有 trilinear 有**：`mode != "nearest"` 且
  `floor(in*s) == in` 时把该轴 `R` 置 1（原样拷贝）；5D nearest **没有**
  这条早退，仍按 `1/scale` 取坐标——与参考层 5.51 的 `same_size_identity`
  传 `False` 完全对齐。这条差异单独在单测里锁住。
- `_op_interpolate` / `_op_interpolate_backward` 按秩分派到新增的
  `_interpolate_5d` / `_interpolate_backward_5d`（刻意不用 `_op_` 前缀：
  `test_kernel_registry` 的反射检查要求 `CUDA_OPS` 与 `_op_*` 一一对应，
  5D 与 4D 共用同一个 IR 算子名，不能多出 `interpolate_5d` 条目）。
- 5D 反向 `cp.zeros(shape)` 后交给原子加；dy 形状按 `(N,C,OD,OH,OW)` 校验。

**codegen**（`backends/cuda/codegen.py`）：新增
`interpolate_nearest3d_source` / `interpolate_trilinear_source` 及两个
`*_backward_source`，均带 `scale` / `align_corners` 参数；HIP codegen 通过
`__getattr__` 转发，不需要单独注册。

**验证**（本机无 GPU，只做渲染 + 数值公式仿真）：
- 设备公式的 numpy 仿真 vs 参考层前向 / 解析反向：7 个场景（size 的
  nearest / trilinear、align、scale 的 nearest / trilinear（含 out==in 轴）、
  scale nearest 含恒等轴）全部 `rtol=1e-6, atol=1e-6` 通过。
- 新增 `test_device_geometry_parse_5d`（9 种拒绝 + size/scale/长度 1 展开 +
  trilinear 恒等轴 R=1 + nearest 不恒等 + recompute/align 回退）与
  `test_device_kernels_render_5d`（4 个 source × scale/align × f32/f16，
  断言符号名、`int OD/OH/OW`、`&base[` 原子站点数：前向 0、nearest 反向 1、
  trilinear 反向 8、scale 参数 `float SD/SH/SW`）。
- `TestInterpolate5D` 15 条 OK；全量回归 `4039 tests / OK / 499 skipped`；
  ruff 0.17.6 通过。
- 临时探针 `_tmp_5d_device.py` 用完即删，结论已并入本章。

**明确没做**：5D `bicubic` / `antialias`（PyTorch 同样不支持，构图期拒绝）；
5D 真机执行验证（本机无 GPU，只有渲染与公式仿真，conformance 的设备路径
需在 GPU 机器上跑）。

## 5.54 AdamW 与设备端 sort（2026-12-05）

**AdamW**（`train/optim.py`）：
- `Adam` 的 `weight_decay` 保持 L2 语义（加进梯度）；新增 `AdamW(Adam)`，
  类属性 `decoupled_weight_decay = True`，更新前先 `param *= 1 - lr * wd`，
  再以 `decay=0` 走既有 Adam 路径。融合内核与逐元素路径共用同一分支。
- `AdamW.__init__` 默认 `weight_decay=0.01`（与 PyTorch 一致）；
  `hyperparams()` 多一个 `"decoupled": True`。一致性校验因此会拒绝
  Adam / AdamW 存档互载（抛 `ValueError`，匹配"超参"）。
- 从 `aetherflow.train` 导出。三条单测：零梯度时 AdamW 一步 1.0→0.95、
  Adam L2 一步 1.0→0.9；两步手算对拍 `rtol=1e-5`；存档互载被拒。

**设备端 sort**（`backends/device_reduce.py` + `cuda/codegen.py`）：
- 新增手写模板 `SORT_SRC` / `sort_source()`：一 block 一行，行搬进动态
  共享内存，补齐到 2 的幂后做 bitonic；`af_sort_gt` / `af_sort_lt` 把 NaN
  视为最大值。升序 NaN 排末尾，`descending` 在写回时反向索引，与参考层
  "升序结果整体反转"一致（并列顺序也保留）。
- 新增 `_op_sort` / `_sort_launch`：复用 topk 的 `_topk_flatten` /
  `_last_dim_2d` / `_topk_result`，非末轴先置换到末维再还原；空行 / 空轴
  不发起 launch。`GPU_OPS` 加入 `"sort"`，HIP 经 `__getattr__` 自动复用。
- **踩坑**：补齐哨兵首版用 `+inf`，而比较函数把 NaN 当最大值，`+inf`
  会被换进数据区（仿真输出 `inf`）。改成 `__int_as_float(0x7fc00000)`
  （NaN）后，真实 NaN 与哨兵不交换，前 `cols` 个结果不受污染。
- **边界**：共享内存 `4 * pad`，上限 48 KiB。pad 必须是 2 的幂，所以
  f32 轴长上限是 8192（`4*8192=32 KiB`）；8193 会补齐到 16384
  （64 KiB）并显式抛 `BackendCapabilityError`，不退回串行排序。
- **验证**：临时仿真复刻 bitonic 逻辑 vs `np.sort`，长度
  `[0,1,2,3,5,8,13,17,33,64,100]` × 20 次 × 升/降序 + 并列值，共 442 例，
  `bad 0`；脚本用完即删。正式单测 `TestDeviceSortKernel` 4 条：
  f32/f16 渲染（`sort_last` / `af_sort_*` / `af_ld_h` / `af_st_h` / NaN
  哨兵 / 无占位符残留）、HIP f16 方言、pad 与 descending 参数、8192 通过
  / 8193 拒绝、0 维与多轴在触到 cupy 前拒绝。
- **明确没做**：sort 真机执行（本机无 GPU，只有渲染与仿真）；bf16 sort
  （不在 `BF16_OPS`）；轴长 >8192 的排序（显式拒绝）。
- 全量回归 `4046 tests / OK / 499 skipped`，ruff 0.17.6 通过。

## 5.55 argsort（参考层 + 设备端，2026-12-05）

**语义**：
- 沿单轴返回置换下标，输出 i32、与输入同形；不可导（下标不是连续量，
  vjp 留 None，接进损失在 backward 时明确报错）。
- 升序按 `(是否 NaN, 值, 原下标)` 字典序 = **稳定**：并列值按下标升序，
  NaN 排末尾。`descending` 与 sort 同口径——升序结果整体反转（值降序、
  并列下标降序）。
- 参考实现 `np.argsort(kind="stable")` + `np.flip`；`kind` 不能省，
  默认 introsort 对并列值不保序。

**设备端**（`cuda/codegen.py` + `device_reduce.py`）：
- 新增 `ARGSORT_SRC` / `argsort_source()`，bitonic 网络与 SORT_SRC 相同；
  每个 lane 额外携带原下标，`af_argsort_gt/lt` 在值相等时比较下标
  （升序 `ia > ib`、降序 `ia < ib`），交换时值与下标一起换。两个 NaN
  也按下标比较，因此补齐区的哨兵 NaN（下标 ≥ cols）永远排在真实 NaN 后。
- 新增 `_op_argsort` / `_argsort_launch`，复用 `_topk_flatten` /
  `_last_dim_2d` / `_topk_result`；输出 `cp.int32`。`GPU_OPS` 加
  `"argsort"`，HIP 自动复用。
- **补漏**：5.54 的 sort 只落到 `GPU_OPS` 与 `_op_sort`，忘了在
  `_register_kernels` 里 `r.register("sort", ...)`——有 GPU 的机器上
  `CudaBackend()` 会因 `capabilities() != self._OPS` 直接抛错。本次一并
  补上，与 argsort 的注册放在一起。
- **边界**：共享内存 `8 * pad`（值 4*pad + 索引 4*pad），48 KiB 下 pad
  最大 4096，即轴长上限 4096；4097 补齐到 8192（64 KiB）显式抛
  `BackendCapabilityError`，不降级。
- **验证**：临时 numpy 仿真严格复刻 bitonic（36 种长度 × 12 组随机 ×
  升/降序，含 NaN 与大量并列值），共 864 例 `bad 0`，脚本用完即删。
  正式单测：`TestArgSort` 7 条（末轴/中间轴对拍、并列按下标、降序反转、
  NaN 位置、dtype i32、不可导、坏属性）；`TestDeviceArgsortKernel` 4 条
  （f32/f16/HIP 渲染、pad 与 descending 转发、4096 通过 / 4097 拒绝、
  0 维与多轴在触到 cupy 前拒绝）。conformance 加 2 条（升序含并列、
  降序非末轴，`rtol=atol=0`）。
- **明确没做**：真机执行（本机无 GPU）；bf16 argsort（不在 `BF16_OPS`）；
  轴长 >4096（显式拒绝）。
- 全量回归 `4057 tests / OK / 499 skipped`（新增 7 + 4 条），ruff 0.17.6
  通过。

## 5.56 abs（一元，2026-12-05）

**动机**：PyTorch / numpy 最常用的一元算子之一（L1 损失、幅度、量化尺度
估计都离不开它），IR 里此前没有——只能拿 `where(ge(x,0), x, neg(x))` 拼，
既多两个节点，设备端也无法参与一元融合。

**语义**：
- 参考 `np.abs`：负数取相反数、`-0` 归一成 `+0`、NaN / ±inf 透传。
- 反向 `sign(x)`；x = 0 处取 0（与 torch 一致，`|x|` 在该点本就不可导）。

**改动面**（一元算子要登记的六处，缺一处就会"参考层能跑、设备端不支持"
或反过来）：
- `ir/ops.py` 一元表加 `("abs", np.abs, ...)`；
- `ir/grad_rules.py` 加 `@vjp("abs")` → `g * sign(x)`；
- `lower/kernels/elementwise.py` 的 `UNARY_EXPR` 加 `fabsf`（融合路径）；
- `backends/cuda/codegen.py` 的 `UNARY_EXPR` 同步（逐 token 对齐）；
- `backends/device_elementwise.py` 加 `_op_abs`，`device_backend.py` 注册；
- 精度面：`GPU_OPS` / `CUDA_OPS` / `BF16_OPS` 都加 `abs`（bf16 早就支持
  sign / floor 等一元，abs 同样只是 f32 计算 + 16 位存储）；
- `passes/layout.py` 的 `_ELEMENTWISE_OPS` 加 `abs`，NHWC pass 不必在它处
  断链；conformance 加 1 条（scale=2 的正负随机值）。

**验证**：
- `TestAbs` 3 条：前向对拍（含 -0 / NaN / ±inf，并断言 -0 结果的符号位为
  0）、反向与数值梯度对拍、x = 0 处导数为 0。
- `TestDeviceAbsKernel` 2 条：f32 / f16 / HIP 渲染含 `fabsf` 且无占位符
  残留、f16 走 `af_ld_h`、HIP 用 `_Float16`；三张精度表都含 `abs`。
- 明确没做：真机执行（本机无 GPU）；复数 `abs`（项目无复数 IR）。
- 全量回归 `4062 tests / OK / 499 skipped`（新增 5 条），ruff 0.17.6
  通过。

### 5.57 log1p / log2 / log10 一元算子（2026-12-05）

**语义**：
- 参考 `np.log1p` / `np.log2` / `np.log10`。`log1p` 在 x 接近 0 时保持
  相对精度（`log(1+x)` 会把 1e-8 以下的增量吃成 0），定义域 x > -1，
  越界按 numpy 返回 NaN。
- 反向分别是 `1/(1+x)`、`1/(x·ln2)`、`1/(x·ln10)`；换底常数用 f64 字面量
  写进 `constant`，再按输出 dtype 降精度，不新增常量节点类型。

**改动面**：与 5.56 同一条登记面——`ir/ops.py` 一元表、`ir/grad_rules.py`
的 `@vjp`、`lower/kernels/elementwise.py` 与 `backends/cuda/codegen.py`
两处 `UNARY_EXPR`、`device_elementwise.py` 的 `_op_*` 与 `device_backend.py`
注册、`GPU_OPS` / `_ELEMENTWISE_TUNABLE_OPS` / `BF16_OPS` /
`_ELEMENTWISE_OPS`。conformance 加 3 条；输入取正，避开 `log1p(x < -1)`
的 NaN——确定性检查用 `np.array_equal`，NaN 会被误判成"两次结果不同"。

**验证**：
- `TestLogFamily` 3 条：`log2` / `log10` 前向对拍；`log1p` 在 `±1e-12`
  处与 `np.log1p` 逐位相同且不为 0；三个反向与解析式、数值梯度对拍。
- `TestDeviceLogFamilyKernel` 2 条：f32 / f16 / HIP 渲染含 `log1pf` /
  `log2f` / `log10f` 且无占位符残留、f16 走 `af_ld_h`、HIP 用
  `_Float16`；三张精度表与可调优表都登记。
- 明确没做：真机执行（本机无 GPU）。
- 全量回归 `4067 tests / OK / 499 skipped`（新增 5 条），ruff 0.17.6
  通过。

### 5.58 square / reciprocal / rsqrt 一元算子（2026-12-05）

**语义**：
- 参考 `np.square`、`1/x`、`1/np.sqrt(x)`。后两者定义域外按 IEEE 返回：
  0 的倒数是 inf，负数开方是 NaN；用 `_ieee_math` 包住，宿主上不打
  RuntimeWarning，与 `log` / `sqrt` 同口径。
- 反向：`d(x²)/dx = 2x`；`d(1/x)/dx = -1/x²`；
  `d(x^-0.5)/dx = -0.5/(x·sqrt(x))`。最后一条刻意不写 `x ** -1.5`——
  IR 没有 pow，且 `x·sqrt(x)` 在设备端复用已有的 `mul` / `sqrt` 语义
  （负数时两边都出 NaN）。

**改动面**：与 5.56 / 5.57 同一条登记面——`ir/ops.py` 一元表、
`ir/grad_rules.py` 的 `@vjp`、`lower/kernels/elementwise.py` 与
`backends/cuda/codegen.py` 两处 `UNARY_EXPR`、`device_elementwise.py` 的
`_op_*` 与 `device_backend.py` 注册、`GPU_OPS` / `_ELEMENTWISE_TUNABLE_OPS` /
`BF16_OPS` / `_ELEMENTWISE_OPS`。conformance 加 3 条；`reciprocal` /
`rsqrt` 的输入取正，避开 0 处的 inf 与负数处的 NaN——确定性检查用
`np.array_equal`，NaN 会被误判成"两次结果不同"。

**验证**：
- `TestSquareReciprocalRsqrt` 3 条：前向与 numpy 对拍（含 f64 的
  `1e-15` 相对误差）；`rsqrt` 的 0 → inf、负数 → NaN、4 → 0.5；三个反向
  与解析式、数值梯度对拍。
- `TestDeviceSquareReciprocalRsqrtKernel` 2 条：f32 / f16 / HIP 渲染含
  `(x) * (x)` / `1.f / (x)` / `rsqrtf(x)` 且无占位符残留、f16 走
  `af_ld_h`、HIP 用 `_Float16`；三张精度表与可调优表都登记。
- 明确没做：真机执行（本机无 GPU）。
- README 里顺带校正了三处随算子增长而滞后的计数：IR 139、CUDA 承接
  137、bf16 52、VJP 84。
- 全量回归 `4072 tests / OK / 499 skipped`（新增 5 条），ruff 0.17.6
  通过。

### 5.59 leaky_relu / elu / softplus 带参激活（2026-12-05）

**语义**：
- `leaky_relu(x, negative_slope=0.01)`：`x > 0 ? x : slope·x`。0 处两支
  同值，反向取 slope（与 torch 一致）。
- `elu(x, alpha=1.0)`：`x > 0 ? x : alpha·(e^x - 1)`。设备端用 `expm1f`，
  写成 `expf - 1` 会在 x 接近 0 时把 `alpha·x` 抵消成 0。
- `softplus(x, beta=1.0, threshold=20.0)`：`log(1+e^(beta·x))/beta`；
  `beta·x > threshold` 时直接返回 x（torch 的同一约定）。不剪枝时
  `expf(40)` 在 f32 下溢出成 inf，`log1pf(inf)` 仍是 inf，与直返分叉。
- 反向：`g·(x>0 ? 1 : slope)`；`g·(x>0 ? 1 : alpha·e^x)`（负支复用输出
  `y + alpha`，不必再算 exp）；`g·sigmoid(beta·x)`。

**参数传递**：三个算子的 attrs 不进源码，而是作为内核标量
（`Scalar("float", ...)`）在发射时传入。同一个算子在不同层的参数不同时
共用同一份编译内核，缓存不会因 `negative_slope=0.01` / `0.02` 翻倍。
`softplus` 的 `beta` 在 infer 里校验必须为正。

**改动面**：`ir/ops.py` 注册 + `ir/grad_rules.py` 三条 VJP；L2
`lower/kernels/elementwise.py` 三个内核并在 `lower/kernels/__init__.py`
导出；`cuda/codegen.py` 三个 `*_source()`（HIP 经 `__getattr__` 复用同一
L2）；`device_elementwise.py` 的 `_activation` 公共发射与三个 `_op_*`；
`device_backend.py` 注册；`GPU_OPS` / `_ELEMENTWISE_TUNABLE_OPS` /
`BF16_OPS` / `_ELEMENTWISE_OPS`；conformance 三条。

**验证**：
- `TestParametricActivations` 5 条：三者的前向与 numpy 对拍、解析反向与
  数值梯度对拍（f64）；`softplus` 在 f32 下 `x=40` 越过阈值必须返回 40
  且结果有限；`beta=0` 在构图期报 `ValueError`。
- `TestDeviceParametricActivationKernel` 2 条：f32 / f16 / HIP 渲染含
  内核名与 `expm1f` / `log1pf`，无占位符残留，f16 走 `af_ld_h`、HIP 用
  `_Float16`；四张登记表都包含三个算子。
- 明确没做：真机执行（本机无 GPU）。
- README 计数同步：IR 142、CUDA 承接 140、bf16 55、VJP 87。
- 全量回归 `4079 tests / OK / 499 skipped`（新增 7 条），ruff 0.17.6
  通过。

### 5.60 前端损失与 var/std 降解（2026-12-05）

**动机**：IR 只保留原子算子，损失与统计是已有算子的组合，不进算子表——
这样不需要为它们新增设备内核、bf16 名单和 VJP 规则，数值口径也与
`torch.mean` / `torch.sum` 走同一条归约路径。

**目标名（实测 torch 2.13）**：
- `aten.mse_loss.default`（reduction 在位置 2）
- `aten.binary_cross_entropy.default`（reduction 在位置 3）
- `aten.nll_loss_nd.default` / `aten.nll_loss.default`：输入已经是
  `aten.log_softmax.int` 的结果，只做 gather + neg
- `aten.var.dim` / `aten.var.correction` / `aten.std.dim` /
  `aten.std.correction`
- `aten.broadcast_tensors.default`：`mse_loss` 前面会插一个，参数是
  `args[0]` 里的 Tensor[] 列表，不是逐个位置参数

**降级**：
- `mse_loss`：`(x-t)²` 后接 `_loss_reduction`（0=none / 1=mean / 2=sum）。
- `binary_cross_entropy`：`-(t·log(x) + (1-t)·log1p(-x))`，与 torch 同样
  用 `log1p(-x)`，x 接近 1 时不丢精度；带 weight 显式拒绝。
- `nll_loss`：target 先 cast 到 i32，reshape 在 dim1 插 1，`gather(dim=1)`
  取出对应类别的 log 概率，再 reshape 去掉 dim1、`neg`、归约。带 weight 或
  非默认 `ignore_index` 显式拒绝（两者都改变 reduction 的分母）。
- `var` / `std`：two-pass `sum((x-mean)²)/(n-correction)`。归约维长度必须
  静态（分母是构图期常量），`n-correction` 不为正时构图期报错；
  `keepdim=False` 用一次 reshape 去掉归约维，全归约得到 0 维标量。
  `var.dim` 的 `unbiased` 默认 True → correction=1；`*.correction` 版本
  直接读 `correction`。
- `broadcast_tensors`：静态形状按 numpy 规则合并，逐个展开
  `broadcast_to`；已在目标形状的输入直接复用，不插恒等节点。

**踩坑**：`broadcast_tensors` 的第一版按 `a(i)` 逐位置读参数，实际
`args[0]` 是 `immutable_list`（Tensor[]），报
`'immutable_list' object has no attribute 'name'`；改成与 `stack` 相同的
列表展开方式。

**验证**：
- `test_mse_loss_reductions`（3 种 reduction，none 校验形状）、
  `test_binary_cross_entropy_matches`（3 种）、`test_nll_loss_matches`
  （3 种 + 图里必须是 gather 而不是 nll_loss）、
  `test_nll_loss_with_weight_is_rejected`、
  `test_var_std_match_torch`（6 组 dim / keepdim / correction 组合）、
  `test_var_all_dims_yields_scalar`（0 维输出）、
  `test_std_correction_nonpositive_is_rejected`。
- 前端 106 tests 通过（skip 2）。
- 全量回归 `4086 tests / OK / 499 skipped`，ruff 通过。

### 5.61 前端补齐范数、归一化与逐元素降解（2026-12-05）

**缺口探测**（临时脚本 `_probe_gap.py`，用后已删）实测 torch 2.13 的导出目标，
按"纯前端可降解"筛选后补齐 13 个 aten 目标：

- `aten.rms_norm.default` → IR `rmsnorm`（IR 早已有算子，此前前端没接）。
  `eps=None` 时 torch 用该 dtype 的机器 epsilon（f16 2⁻¹⁰、bf16 2⁻⁸、
  f32 2⁻²³、f64 2⁻⁵²），不能用 IR 默认的 1e-6 顶替；`weight=None` 时给
  标量 1，避免为整块权重造常量。
- `aten.linalg_vector_norm.default`：只展开 ord ∈ {1, 2, inf}（含 `'fro'`），
  其他 p 需要泛化幂而 IR 没有，显式拒绝；`dim=None` 是全归约，`dtype`
  参数先 cast。`F.normalize` / `torch.norm` 经它一并打通。
- `aten.logaddexp.default`：`max + log1p(exp(-|a-b|))`；两个输入相等
  （含同为 ±inf）时 |a-b| 是 NaN，先按相等折成 0，否则
  `logaddexp(inf, inf)` 会得到 NaN。
- `aten.hypot.default`：稳定式 `m·sqrt(1+(n/m)²)`（m 为较大绝对值），
  直接平方在 1e20 上会先溢出；`n == m` 时比值取 1，同时覆盖 0/0 与 inf/inf。
- `aten.lerp.Scalar/Tensor`：`start + w·(end-start)`。
- `aten.addcmul.default/Scalar`：`self + value·t1·t2`。
- `aten.trunc.default`：`where(x>=0, floor, ceil)`，-0.5 → -0.0 与 torch 一致。
- `aten.exp2.default`：`exp(x·ln2)`。
- `aten.floor_divide.default`：`floor(a/b)`。
- `aten.remainder.Tensor/Scalar`：`a - floor(a/b)·b`。
- `aten.sinc.default`：`where(x==0, 1, sin(πx)/(πx))`。
- `aten.isnan/isinf/isfinite`：`isnan = ne(x,x)`；`isinf` 用
  `abs(x) > 最大有限值`（避免在常量里写 +inf，IR 的 JSON 序列化会出现
  非标准字面量）；`isfinite = not(isnan or isinf)`。
- `aten.broadcast_tensors.default`（见 5.60）。

**明确不补**（形状依赖数据，静态 IR 无法表达）：`masked_select`、
`nonzero`、`argwhere`、`unique`；`one_hot` / `index_select` 留待有需求时
再评估。

**测试调整**：原 `test_trunc_is_rejected` 的前提已不成立，删除（trunc 由新的
逐元素降解子例覆盖）；`test_unsupported_op_is_rejected` 改用仍未支持的
`torch.erfinv` 继续守住"未知算子必须显式拒绝"这条线。

**验证**：
- 新增 `test_vector_norm_matches_torch`（5 组 ord/dim/keepdim）、
  `test_normalize_matches_torch`、`test_rms_norm_matches_torch`（带/不带
  weight）、`test_elementwise_decompositions_match_torch`（10 个算子）、
  `test_logaddexp_handles_infinities`、`test_hypot_avoids_intermediate_overflow`、
  `test_nan_inf_predicates_match_torch`。
- 全量回归 `4092 tests / OK / 499 skipped`，ruff 通过。

## 5.62 前端降解：group_norm / nan_to_num / one_hot / index_select

**背景**：5.61 的缺口探测列出四个"能纯前端降解"的 aten 目标，本批补齐。

**实现**（`frontend/torch_export.py`）：
- `aten.group_norm.default`：输入 reshape 成 `(N, G, (C/G)·spatial)`，
  组内 two-pass：`mean` → `var = mean((x-mean)²)`（biased，correction=0，
  与 torch 一致）→ `sqrt(var + eps)`；归一化后再 reshape 回原形状，
  `weight` / `bias` reshape 成 `(1, C, 1, ...)` 后 `mul` / `add`。
  要求 `C` 与 `num_groups` 静态且整除、空间维静态；`weight` / `bias`
  缺省时不建常量。`num_groups` 用 `_aten_arg` 读，兼容 kwargs 形态。
- `aten.nan_to_num.default`：先 `where(x > max_finite, pos, x)` 替换 +inf，
  再 `where(x < -max_finite, neg, x)` 替换 -inf，最后
  `where(x != x, nan, x)` 替换 NaN——NaN 不满足 gt/lt，必须放最后。
  默认值是该 dtype 的最大有限值 / 0，`nan` / `posinf` / `neginf` 白名单
  关键字可覆盖。
- `aten.one_hot.default`：`num_classes` 必须是正静态整数（负数需要读数据
  最大值，静态 IR 无法表达）；用 `constant` 建 `(num_classes,)` 的 i32
  类别表，把输入 reshape 成 `shape + (1,)` 后 `eq` 再 `cast` 成 i32。
- `aten.index_select.default`：只接受 1 维索引；把索引 reshape 成
  `(1,...,k,...,1)` 再 `broadcast_to` 到目标形状，交给已有的
  `gather(x, idx, dim)`（gather 要求除 dim 外每维与 x 相同）。
  `dim` / `num_classes` 都从 `_aten_arg` 读，带 None 检查。

**测试**（`tests/test_frontend.py`）：
- `test_group_norm_matches_torch`：4 组（含 G=C、rank-3 输入、带/不带
  weight+bias）。
- `test_nan_to_num_matches_torch`：默认值与自定义 nan/posinf/neginf。
- `test_one_hot_matches_torch`：静态 `num_classes`，并断言图里用 `eq`
  而不是借用设备端内核。
- `test_index_select_matches_torch`：dim=0 / dim=1。

**验证**：定向 4 条通过；全量 `4096 tests / OK / 499 skipped`，ruff 通过。

**仍不补**（形状依赖数据）：`masked_select`、`nonzero`、`argwhere`、`unique`。

## 5.63 前端降解：激活 / 相似度 / 索引 / 重排一批

**背景**：用临时脚本实测 torch 2.13 的导出目标，按"能否只用已有 IR 原语精确表达"
筛选出下列 15 个目标，全部在导出层展开，不新增设备内核。

**新增分支**（`frontend/torch_export.py`）：
- `aten.mish.default`：`x * tanh(softplus(x))`，softplus 复用既有阈值展开。
- `aten.selu.default`：`alpha=1.6732632423543772`、`scale=1.0507009873554805`，
  负半轴用 `exp(x)-1`，`where(x > 0, scale·x, scale·alpha·(exp(x)-1))`。
- `aten.log_sigmoid.default`：`-softplus(-x)`，大负数由 threshold 分支直接返回 x。
- `aten.logit.default`：`log(x) - log1p(-x)`（`x` 接近 1 时保持精度）；
  `eps` 非空时先把 `x` 夹到 `[eps, 1-eps]`。
- `aten.glu.default`：沿 `dim` 切成前后两半，`left * sigmoid(right)`；
  要求该维为偶数静态长度。
- `aten.cosine_similarity.default`：`dot / (max(‖a‖,eps) · max(‖b‖,eps))`，
  三个归约都用 `keepdims=False`，结果直接是去掉 `dim` 的形状。
- `aten.isclose.default`：`|a-b| <= atol + rtol·|b|`；`equal_nan=True` 时
  再 `logical_or` 上"两侧都是 NaN"。
- `aten.tile.default` / `aten.repeat.default`：每维拆成 `(1, size)` → 广播成
  `(repeat, size)` → 合并回 `repeat*size`；短的重复序列左侧补 1，要求静态形状
  且重复次数为正（0 会得到空张量，`broadcast_to` 表达不了，直接拒绝）。
- `aten.atleast_1d/2d/3d.default`：按 torch 规则补维（3d 对一维输入是
  `(1, n, 1)`）；支持张量列表形式返回多输出。
- `aten.hstack.default`：1 维拼 dim 0，其余拼 dim 1；0 维输入先当长度 1。
- `aten.pixel_shuffle.default` / `aten.pixel_unshuffle.default`：
  reshape → `transpose` → reshape。shuffle 是 `(..., C·r², H, W)` →
  `(..., C, r, r, H, W)` 后按 `(C, H, r1, W, r2)` 排；unshuffle 反过来按
  `(C, r1, r2, h, w)` 展开回通道。
- `aten.channel_shuffle.default`：`(N, g, C/g, ...)` 后交换 1、2 维再拼回。
- `aten.movedim.int` / `aten.movedim.intlist`：多维 `source`/`destination`
  按目标位置升序插入，落成一次 `transpose`。

**过程中修的 bug**：
- `pixel_unshuffle` 误用了 shuffle 的"通道能被 r² 整除"检查，实际它要求空间维
  能被 r 整除；已拆分两个分支。
- `channel_shuffle` 的 `perm` 用了 `range(3, len(shape))`（少一维），应为
  `range(3, len(base))`。
- `movedim` 的多维形式导出目标是 `aten.movedim.intlist`，不是 `aten.movedim.int`。

**测试**（`tests/test_frontend.py`，4 条）：
- `test_more_activation_decompositions_match_torch`：mish/selu/log_sigmoid/
  logit(+eps)、glu（dim=-1 与 dim=1）。
- `test_cosine_similarity_and_isclose_match_torch`：cosine、isclose 的
  rtol/atol、`equal_nan`。
- `test_tile_repeat_and_atleast_match_torch`：tile（含短序列）/repeat/
  atleast 1d/2d/3d 各秩。
- `test_hstack_pixel_unshuffle_and_movedim_match_torch`：hstack 1d/2d、
  pixel_shuffle/unshuffle、channel_shuffle、movedim 多维与单维。

**验证**：定向 4 条通过；ruff 通过；全量 `4100 tests / OK / 499 skipped`。


## 5.64 前端降解：erfc / roll / outer / addmv / addbmm / baddbmm

**背景**：继续用临时脚本实测导出目标。`torch.allclose` / `torch.equal` 在
`torch.export` 阶段就抛 `DataDependentOutputException`（输出依赖数据，属于
导出层不可表达），因此**不给它们写降解分支**，避免留下永远走不到的死代码。
其余 6 个目标都只用已有 IR 原语表达，不新增设备内核。

**新增分支**（`frontend/torch_export.py`）：
- `aten.erfc.default` / `aten.special_erfc.default`：`1 - erf(x)`
  （`F.erfc` 不存在，torch 从 `torch.special.erfc` 导出）。
- `aten.roll.default`：新增模块级 `_roll_along`，`shift %= size` 后
  `concat(slice(size-shift, size), slice(0, size-shift), axis=dim)`。
  `dims=None` 时先展平成 `(numel,)` 滚动再 reshape 回去。
- `aten.outer.default`：两个一维静态输入，`(n,1)` × `(1,m)` 逐元素乘。
- `aten.addmv.default`：IR `matmul` 只接受秩 ≥ 2，沿用 `mv` 的补维技巧——
  向量 reshape 成 `(M,1)` 乘完再 reshape 回 `(N,)`。
- `aten.baddbmm.default`：直接 `matmul`（批量维原生支持）。
- `aten.addbmm.default`：`matmul` 后沿 batch 维 `reduce_sum`。
- 三者共用同一套 `beta` / `alpha` 处理：从位置参数 3、4 读；`alpha != 1`
  缩放乘积；`beta == 0` 直接返回乘积（torch 在 `beta=0` 时不读 bias，
  即使 bias 是 NaN 结果也有限，先乘 0 做不到这一点）。

**过程记录**：
- `allclose` / `equal` 的导出失败信息：
  `torch._subclasses.fake_tensor.DataDependentOutputException: aten.allclose.default`
  / `aten.equal.default`。这是 torch.export 的限制，换后端也无解。
- 首版把 addmv 和批量 bmm 混在一个分支里，直接 `matmul(矩阵, 向量)` 触发
  `matmul 需要秩 >= 2，得到 2 与 1`；已按三种形状拆开。

**测试**（`tests/test_frontend.py`，3 条）：
- `test_erfc_and_roll_match_torch`：erfc；roll 的元组 shifts、负 dim、
  超长 shift、负 shift、`dims=None` 展平。
- `test_outer_and_addmv_match_torch`：outer；addmv 默认 / 自定义 beta+alpha /
  `beta=0`（bias 全 NaN）。
- `test_addbmm_baddbmm_match_torch`：baddbmm 与 addbmm 的默认 / 缩放 /
  `beta=0`（bias 全 NaN）。

**验证**：定向 3 条通过；全量 `4103 tests / OK / 499 skipped`；ruff 通过。


## 5.65 前端降解：threshold / celu / heaviside / xlogy / logaddexp2 / frac / fix / nanmean

**背景**：继续实测导出目标。`hardswish` / `hardtanh` / `relu6` / `hardsigmoid`
以及 `softsign` / `tanhshrink` / `normalize` / `adaptive_avg_pool2d` 在现有分支下
已经能导入，无需改动。本轮补 8 个只能显式降解的目标，仍然不新增设备内核。

**新增分支**（`frontend/torch_export.py`）：
- `aten.threshold.default`：`x > threshold` 才保留，等于阈值时换成 `value`。
- `aten.celu.default`：`where(x > 0, x, alpha·(exp(x/alpha)-1))`；IR 没有
  `expm1`，负半轴接近 0 时有一次抵消（f32 下 ~1e-7，测试容差内）。
- `aten.heaviside.default`：`x > 0 → 1`、`x < 0 → 0`、`x == 0 → values`
  （`values` 是第二个输入，含 `-0` 也走这一支）。
- `aten.xlogy.Tensor` / `aten.xlogy.Scalar_Other`：`x == 0` 时直接给 0，
  其余走 `x·log(y)`；`nan·log(0)` 保留 NaN，与 torch 一致。
- `aten.logaddexp2.default`：新增 `_logaddexp2`，`max + log2(1 + 2^(-|a-b|))`，
  `2^(-d)` 与 `log2` 分别用 `exp(-d·ln2)`、`log(z)/ln2` 展开。
- `aten.frac.default`：`x - trunc(x)`；`aten.fix.default` 与 `trunc` 同义。
  新增模块级 `_trunc`，把原来内联在 `aten.trunc` 分支里的 floor/ceil 选择复用出来。
- `aten.nanmean.default`：`NaN` 掩码用 `ne(x, x)`；NaN 位置换 0 求和，
  再除以"非 NaN 个数"（bool 先 `cast` 到浮点再 `reduce_sum`）。`dim=None`
  展开成所有轴；`dim=[]` 显式拒绝（IR 没有零轴归约）。全 NaN 时 `0/0 = NaN`。

**过程记录**：
- `copysign` / `erfinv` / `nanquantile` / `linalg_matrix_norm` / `diagonal` /
  `diag_embed` / `renorm` 未补：`copysign` 需要区分 `±0` 的符号位，IR 的
  `sign`（numpy 语义）做不到；其余要么需要新内核，要么需要数据依赖的输出。
- 一次编辑把 `nanmean` 的错误信息写成 `f"... "零轴归约" ..."`（内层半角引号
  截断了 f-string），已改成中文引号。

**测试**（`tests/test_frontend.py`，3 条）：
- `test_threshold_celu_heaviside_match_torch`：threshold（含等于边界的全 0
  输入）、celu、heaviside（含 `x == 0`）。
- `test_xlogy_logaddexp2_frac_fix_match_torch`：xlogy（含双 0）、
  logaddexp2（含两输入相等）、frac、fix。
- `test_nanmean_match_torch`：全轴 / 单维 / 两维 keepdim / 全 NaN。

**验证**：定向 3 条通过；全量 `4106 tests / OK / 499 skipped`；ruff 通过。


## 5.66 前端降解：addcdiv / addr / kl_div / soft_margin_loss / smooth_l1_loss / l1_loss

**背景**：继续探测损失与组合类算子。`pdist`（3D 输入直接报错）、`cdist`、
`pairwise_distance`、`triplet_margin_loss`、`kron`、`cartesian_prod` 仍是
待办；本轮先做 6 个语义直白的目标。

**新增分支**（`frontend/torch_export.py`）：
- `aten.addcdiv.default`：`self + value·(t1/t2)`；`value` 是 kw-only，位置
  索引 3 只作为 `_aten_arg` 的兜底。
- `aten.addr.default`：两个一维向量 reshape 成 `(N,1)` / `(1,M)` 做外积，
  按 `alpha` 缩放乘积、`beta` 缩放 base；`beta=0` 时不读 base（base 含 NaN
  也得到有限结果）。
- `aten.kl_div.default`：`target·(log(target) - input)`，`target == 0` 的
  位置显式给 0（否则 `0·(-inf) = NaN`）。reduction 支持 none / mean / sum；
  `batchmean` 是 `sum / shape[0]`（不是元素总数）。`log_target=True` 显式拒绝。
- `aten.soft_margin_loss.default`：`softplus(-target·input)`，复用
  `_softplus` 的稳定展开。
- `aten.smooth_l1_loss.default`：`|d| < beta` 时 `0.5·d²/beta`，否则
  `|d| - 0.5·beta`；`beta=0` 按 torch 约定退化成 L1。
- `aten.l1_loss.default`：`|x - target|` + `_loss_reduction`。这是探测
  `smooth_l1_loss(beta=0)` 时发现的：torch 在导出期就把 beta=0 改写成了
  `aten.l1_loss.default`，所以必须同时支持。

**过程记录**：
- `smooth_l1_loss` 的导出图里带 `broadcast_tensors` 与两个 `getitem`
  （weight=None 时的形状对齐），这两类节点已有支持，不需要额外分支。

**测试**（`tests/test_frontend.py`，2 条）：
- `test_addcdiv_addr_match_torch`：addcdiv 默认 / value=2；addr 默认 /
  scaled / `beta=0` + base 全 NaN。
- `test_more_loss_decompositions_match_torch`：kl_div 四种 reduction 与
  target=0；soft_margin mean/sum；smooth_l1 默认 / beta=0.5 / beta=0 /
  none；l1 默认 / sum。

**验证**：定向 2 条通过；全量 `4108 tests / OK / 499 skipped`；ruff 通过。


## 5.67 前端降解：cdist / pairwise_distance / triplet_margin_loss / kron / cartesian_prod

**背景**：补齐 5.66 探测时留下的距离与组合类目标。

**新增分支**（`frontend/torch_export.py`）：
- 新增 `_minkowski_lastdim`：沿最后一维求 p 范数，只展开 `p=1`（等权和）、
  `p=2`（平方和开方）、`p=inf`（取最大）。IR 没有通用标量幂，其它 p 显式拒绝。
- `aten.cdist.default`：把 `(..., P, D)` reshape 成 `(..., P, 1, D)`、
  `(..., R, D)` 成 `(..., 1, R, D)`，广播相减出所有点对再求范数。
  要求两侧同秩、batch 前缀一致、`P/R/D` 静态；`compute_mode` 非默认拒绝。
- `aten.pairwise_distance.default`：`||x1 - x2 + eps||_p`，eps 加在每个差值上
  （不是加在范数结果上）；支持 `keepdim`。
- `aten.triplet_margin_loss.default`：`relu(d(a,p) - d(a,n) + margin)`；
  `swap=True` 需要额外的最小值分支，显式拒绝。
- `aten.kron.default`：两侧左侧补 1 对齐秩，reshape 成 `(a0,1,a1,1,...)` 与
  `(1,b0,1,b1,...)` 相乘，再 reshape 成逐维乘积；要求静态维。
- `aten.cartesian_prod.default`：输入列表从 `args[0]` 取并用 `env.get` 换成
  IR 值；输出是 `(组合数, 输入个数)`，逐步把新输入当最后一列拼上去
  （`broadcast_to` + `concat` + `reshape`）。

**过程记录**：
- 首版把 cartesian_prod 的结果写成一维 `(prod,)`，与 torch 的
  `(prod, num_inputs)` 形状不符（对拍报 `(12,) vs (12,2)`）；已改成逐列拼接。

**测试**（`tests/test_frontend.py`，2 条）：
- `test_cdist_and_pairwise_distance_match_torch`：cdist 的 p=2/1/inf、3D batch；
  pairwise_distance 默认与 p=1+keepdim。
- `test_triplet_kron_cartesian_prod_match_torch`：triplet 默认 / p=1+sum；
  kron 同秩与秩不同；cartesian_prod 两输入与三输入。

**验证**：定向 2 条通过；全量 `4110 tests / OK / 499 skipped`；ruff 通过。


## 5.68 前端降解：flip/rot90/unfold/diagonal/diag/trace/meshgrid/内积/距离/renorm

**背景**：继续补图变换、线性代数与距离类目标；全部由已有 IR 原语组合，不新增内核。

**新增分支**（`frontend/torch_export.py`）：
- 模块级 helper：
  - `_diagonal_view`：两个目标维转置到最后并 reshape 成 `batch + (rows*cols,)`，
    用静态 i32 线性下标 `(i+row0)*cols + (i+col0)` 一次 `gather`；两维必须静态，
    空对角线拒绝。
  - `_diag_embed`：常量 bool 对角掩码 + `where`；offset 用"值整体平移、掩码跟着
    平移"实现（正值补行、负值补列），非对角位置不读输入（NaN 不会漏出）。
  - `_unfold_dim`：目标维转置到最后，逐窗口 `slice` 后 `concat`，reshape 成
    `base + (windows, size)`，再转置成 torch 的输出轴序。
- `aten.fliplr` / `aten.flipud`：单轴 `g.flip`。
- `aten.rot90`：k 取模 4；k=1 是 `flip(transpose)`、k=2 双 flip、k=3 先 flip 再
  transpose。
- `aten.unfold`：`_unfold_dim`。
- `aten.diagonal`：`_diagonal_view`。
- `aten.diag_embed`：只支持对角落在输出最后两维，其余位置先转置、暂拒绝。
- `aten.diag`：1 维走 `_diag_embed`，2 维走 `_diagonal_view`。
- `aten.trace`：要求方阵，取对角后 `reduce_sum`。
- `aten.meshgrid`：ij / xy 两种下标；每个输出是 reshape 成单例维后的 `broadcast_to`，
  返回 tuple。
- `aten.take_along_dim`：`dim=None` 时按静态元素数展平后 `gather`；否则要求两侧
  同秩、除 dim 外每维等长（与 torch 一致）后 `gather`。
- `aten.inner`：把两侧 reshape 成互补的单例维布局后相乘，再归约最后一维。
- `aten.vdot`：按静态元素数展平后相乘求和（torch 本身要求 1 维输入）。
- `aten.tensordot`：收缩维转置到两端，reshape 成 `(A, K)` / `(K, B)` 后 `matmul`，
  再 reshape 回外层维。
- `aten.pdist`：`(n,1,d)` 与 `(1,n,d)` 相减取绝对值，复用 `_minkowski_lastdim`，
  再用常量上三角下标 `gather` 成 1 维。
- `aten.renorm`：风格沿**除 dim 以外**的所有维求范数，只有范数超过 maxnorm 时
  才乘 `maxnorm / (norm + 1e-7)`（与 `torch._refs.renorm` 的分解规则一致）。

**过程记录**：
- `unfold` 的输出轴序与直觉相反：torch 把 dim 维替换成窗口数，并把 `size` 维
  **追加到最后**（`(2,3,4).unfold(1,2,2)` 是 `(2,1,4,2)`，不是 `(2,1,2,4)`），
  首版 perm 维度错了。
- `renorm` 的文档文字与实现相反：`torch.renorm(x, p, dim, maxnorm)` 沿除 dim 外的
  所有维求范数（`torch._refs.renorm` 里 `reduce_dims = 除 dim 外全部`），也就是
  2D 下 dim=0 是"逐行"归一。首版按文档公式实现，导致数值全错；已按 refs 实现。
  同时确认 `torch._refs.renorm` 与 eager 一致，这不是本机 kernel 的偏差。
- IR 的 `reshape` 不支持 `-1` 推断（`元素个数不守恒: 12 -> -1`），展平处必须用
  静态元素数。
- `take_along_dim` 的 indices 在非 dim 维必须与输入**等长**（eager 也拒绝更小的
  形状），删掉了"先裁剪"的多余逻辑；测试里 dim=0 的 indices 相应改成 `(2,4)`。
- 上一批插入测试时误删了 `TestTorchExportOnCuda` 的 `@unittest.skipUnless`，
  导致无 cupy 环境下两个 GPU 测试报错、ruff 报 `CUDA_AVAILABLE` 未使用；已补回。

**测试**（`tests/test_frontend.py`，3 条）：
- `test_flip_rot_unfold_diag_match_torch`：fliplr / flipud / rot90 的 1/2/3/-1；
  unfold 的末尾维与中间维；diagonal 默认 / 正偏移 / 负偏移；diag 1D/2D；
  diag_embed 默认与 offset=1；trace。
- `test_inner_vdot_tensordot_pdist_renorm_match_torch`：inner 3D×1D 与 1D×1D；
  vdot；tensordot 双收缩维与 dims=0；pdist 的 p=2/1/inf；renorm 的 p=2/dim0、
  p=1/dim1 与 maxnorm 大于范数时不缩放。
- `test_meshgrid_take_along_dim_match_torch`：meshgrid ij/xy；take_along_dim
  dim=1 / dim=0 / dim=None。

**验证**：定向 3 条通过；全量 `4113 tests / OK / 499 skipped`；ruff 通过。

## 5.69 前端降解：div 取整模式 / prelu / rrelu / shrink / BCE-logits / 各类损失

**背景**：损失类与带参激活在前端长期缺失，torch.export 图里只能落成 `aten.*`。
本批全部由已有 IR 原语组合，不新增内核。

**新增分支**（`frontend/torch_export.py`，插在 `aten.binary_cross_entropy.default` 之后）：
- `aten.div.Tensor_mode`：mode 为 None / "none" 走 `g.div`；"floor" 取 `g.floor`；
  "trunc" 用 `where(q >= 0, floor(q), ceil(q))`。
- `aten.prelu`：权重长度 1 直接广播；长度等于通道数时 reshape 成
  `(1, C) + (1,)*(rank-2)`；`where(x < 0, x*scale, x)`。
- `aten.rrelu`：只承接 `training=False`（eval 态斜率是 `(lower+upper)/2` 的定值）；
  `training=True` 显式拒绝。
- `aten.hardshrink` / `aten.softshrink`：`lambd` 在位置 1，用 `where` 分段。
- `aten.special_xlog1py`：x=0 时恒为 0（即使 `log1p(y)` 出 -inf）。
- `aten.binary_cross_entropy_with_logits`：`(1-t)·x + log_w·softplus(-x)`，
  `log_w = 1 + (pos_weight-1)·t`；有 `weight` 时逐元素乘，再按 reduction 归约。
- `aten.hinge_embedding_loss`：schema 是 `(self, target, margin, reduction)`。
- `aten.cosine_embedding_loss`：余弦的每个范数分量 `clamp_min(1e-8)`（与 torch 一致）；
  target==1 用 `1-cos`，其余用 `relu(cos-margin)`。
- `aten.margin_ranking_loss`：`relu(margin - t·(x1-x2))`。
- `aten.multi_margin_loss`：`gather` 取目标类得分，`margin + x - picked` 后按 p
  取 `relu(z)` / `relu(z)²`；用 `eq(target, arange(C))` 掩码排除 j==y，求和除以 C，
  可选 `weight[target]` 缩放。p 只展开 1 / 2。
- `aten.huber_loss`：`|d| <= delta` 取 `0.5·d²`，否则 `delta·(|d| - 0.5·delta)`。
- `aten.poisson_nll_loss`：`log_input` 时 `exp(x) - t·x`；否则 `x - t·log(x+eps)`；
  `full` 追加 Stirling 项；`log_input=True && full=True` 显式拒绝（torch 同样拒绝）。

**过程记录**：
- `hinge_embedding_loss` 不是 `relu(margin - t·x)`：torch 的定义是 target==1 时
  **直接取 x**，只有其余 target 才用 `relu(margin - x)`。首版按"hinge"直觉写，
  数值差了近 1.0。
- `poisson_nll_loss` 的 full 项在 `target <= 1` 时被 torch **整体置 0**
  （`torch._refs` 里是 `stirling_term.masked_fill(target <= 1, 0)`）。只按文档公式
  实现会让 target<1 的元素多出 0.1~0.4；探测时表现为"部分元素差、部分不差"。
- 测试里 `torch.rand(...)` 不能写在 `forward`/lambda 内：随机算子无法在导出期折叠，
  会留下 `aten.rand.default` 并报"未支持"。常量张量（如 `torch.tensor([...])`）
  可以，因为 dynamo 会把它折叠成 `get_attr`。

**测试**（`tests/test_frontend.py`，2 条）：
- `test_div_mode_prelu_shrink_match_torch`：div trunc/floor、prelu 逐通道/单通道、
  rrelu 默认/自定义、hardshrink、softshrink、xlog1py（含 x=0、y=-1 边界）。
- `test_embedding_and_nll_losses_match_torch`：bce_logits 的 mean/pos_weight/
  weight+sum、hinge、cosine_embedding、margin_ranking、multi_margin p1 与 p2+weight、
  huber、poisson 的 log_input 与 linear+full+sum。

**验证**：定向 2 条通过；全量 `4115 tests / OK / 499 skipped`；ruff 通过。

**暂缓**：`fmod`（`fmod.Tensor` / `fmod.Scalar`）。组合式 `x - trunc(x/y)·y` 在
`y=inf` 时与 torch 不等价（torch 返回 x，组合式返回 nan），需要新增 IR 原子算子
（ops / vjp / device 内核 / conformance 一整套），留到后续批次。

## 5.70 前端降解：flip / argmin / amin / logsumexp / dist / 对数家族 / cross_entropy

**背景**：IR 里早就有 `log1p` / `log2` / `log10` / `argmin` / `logsumexp` / `atan2` /
`flip` 的原子算子与设备端内核，但前端映射表一直没接。本批只补前端，不碰内核。

**新增分支**（`frontend/torch_export.py`）：
- 一元族加入 `aten.log1p.default` / `aten.log2.default` / `aten.log10.default`，
  并**删掉原来的 `log(1+x)` 组合**：小量上组合会丢相对精度，IR 有原生内核就走原生。
- `aten.sgn.default` → `g.sign`（IR 只有实数）。
- `aten.atan2.default`：`atan2(input, other)` 的 input 是 y，与 IR 顺序一致。
- `aten.isneginf` / `aten.isposinf` → `eq(x, ±inf)`，非浮点输入拒绝（返回 bool）。
- `aten.flip`：IR 只翻单轴，dims 列表逐轴应用；重复轴翻两次等价于不翻。
- `aten.argmin`：dim=None 时按静态元素数摊平再取 axis=0（与 argmax 同构）。
- `aten.amin`：IR 没有 reduce_min，用 `-max(-x)`；`np.max` 与 `torch.amin`
  在 NaN 上都透传，取负不改变这一点。
- `aten.logsumexp`：IR 只承接单轴，多轴显式拒绝。
- `aten.dist`：两输入必须同形状（torch 本身也不广播），对差的全体元素取 p 范数。
- `aten.cross_entropy_loss`：见下。

**cross_entropy 的布局差异（易错）**：
torch 的 `cross_entropy` 把类别维放在 **dim=1**（`(N, C, d1, ...)`），而 IR 的
`cross_entropy` 原子算子放在**最后一维**（`(..., V)`，target 是 `logits.shape[:-1]`）。
rank>2 时必须先 `transpose(perm=(0, 2, 3, ..., 1))` 再调用，否则 IR 会在
infer 阶段报 target 形状不符。rank<=2 时两种布局重合，不用置换。
另外：带 `weight`、`label_smoothing != 0`、非默认 `ignore_index` 一律显式拒绝；
默认 `ignore_index=-100` 时 IR 不跳过该标签，数据里真出现 -100 会在执行器入口
按越界报错（显式失败，不静默给出与 torch 不同的值）。

**测试**（`tests/test_frontend.py`，1 条 22 个 case）：
`test_flip_reduce_and_cross_entropy_match_torch` 覆盖 flip 多轴/负轴、argmin 三种形态、
amin 两种、logsumexp、dist p1/p2、atan2、log1p（1e-6 量级）、log2/log10、sgn、
isneginf/isposinf（含 ±inf 与 0）、cross_entropy 的 mean/sum/none 与 3D 输入。

**踩坑**：cross_entropy 的 ND 用例一开始写成 `(2, 6, 5)` + `(2, 6)`，被 torch 解释成
`(N=2, C=6, d=5)`，target 应为 `(2, 5)`；改成 `(2, 5, 6)` + `(2, 6)` 才对上。

**验证**：定向 1 条通过；全量 `4116 tests / OK / 499 skipped`；ruff 通过。

**剩余候选**（都需要新原语或有数据依赖，先不碰）：`fmod`（新原子算子）、
`median` / `cummax` / `cummin`（NaN 与逐步扫描语义）、`copysign`（-0 符号位）、
`scatter` / `index_add`（散射类新原语）、`embedding_bag`。


## 5.71 前端承接 sort / argsort / linalg_norm / searchsorted / bucketize

**新增分支**（`frontend/torch_export.py`）：
- `aten.sort.default` / `aten.sort.stable`：多输出 `(values, indices)`，同时给出
  `g.sort` 与 `g.argsort`。两者口径一致（axis / descending）。IR 的 argsort 是
  稳定排序：`stable=True` 时与 torch 完全一致；`stable=False` 时 torch 不保证
  并列元素的次序，稳定次序是其中合法的一种（values 完全相同）。
- `aten.argsort.default` / `aten.argsort.stable`：只返回 `g.argsort`。
  注意 `sort.stable` / `argsort.stable` 把 `dim` 放在 **kwargs**（不是位置参数），
  一律走 `_aten_arg` 两端查找。
- `aten.linalg_norm.default` / `aten.linalg_norm.ord_str`：`ord="fro"` 时导出成
  `ord_str` 变体，别只认 default。向量语义（dim 为 int / 长度 1 / None+rank1）
  复用 `_vector_norm`；dim=None 且 `ord=None` 是展平 2 范数（Frobenius）；
  dim 为长度 2（或 dim=None + 2D + 显式 ord）是**矩阵**语义，ord=1/2/inf 分别是
  列和 / 谱范数 / 行和，需要奇异值或逐列归约，显式拒绝；只有 `None` / `"fro"`
  能落成两轴 2 范数。
- `aten.searchsorted.Tensor` / `aten.bucketize.Tensor`：**参数顺序相反**——
  searchsorted 是 `(sorted_sequence, values)`，bucketize 是 `(input, boundaries)`。
  组合式：values 补尾维、boundaries 补前导 1，广播后数 `seq < v`（left）或
  `seq <= v`（right）的个数，先 cast f32 求和再转 i32。只承接 1D boundaries；
  N-D 边界显式拒绝。长度超过 2^24 拒绝（f32 只能精确表示这么多整数）。
  输出 torch 默认 i64，IR 只有 i32 载体（与全局 int64→i32 口径一致）。

**踩坑**：
1. 第一版把 searchsorted 的参数顺序当成 bucketize 的顺序，boundaries 拿到的是
   `(2, 3)` 的待查值，直接在 1D 检查处报错；两者必须分开处理。
2. 条件方向写反：left 是"第一个 >= v"（数 `seq < v`），right 是"第一个 > v"
   （数 `seq <= v`）；写反时只在"值恰等于边界"时差 1，容易漏掉。
3. 多输出测试不能走 `_import_and_run`（它取 `model(...).numpy()`，tuple 没有
   `.numpy()`），且执行结果的键是 `graph.output_names`（别名），不是
   `graph.outputs[i].name`（SSA 名）。

**验证**：定向 1 条通过；全量 `4117 tests / OK / 499 skipped`；ruff 通过。

**剩余候选**（需新原语或语义风险，先不碰）：`median` / `cummax` / `cummin`
（NaN 与逐步扫描）、`instance_norm`（要新的统计路径）、`avg_pool3d`（lrn 的
分解里出现）、`affine_grid` / `grid_sampler`（采样坐标内核）、`fft` /
`polygamma`（新数学内核）、`fmod` / `copysign` / `scatter` / `index_add`。


## 5.72 探测记录（待实现）

批量试探 60+ 常见函数后的缺口清单（`_import_and_run` 之外逐个 `import_exported`）：

**低成本可组合（优先）**：
- `aten.nansum.default`：`isnan(x)` + `where(mask, 0, x)` + `reduce_sum`（带 dtype 时先 cast）。
- `aten.fmod.Tensor`：`x - trunc(x/y) * y`。`y=±inf` 时组合式会得到 NaN，必须
  `where(isinf(y), x, ...)` 修正。整数输入的 div 语义待确认（IR 的 div 是否为整除）。
- `aten.kthvalue.default`：`sort` / `argsort` + `slice` 取静态 `k-1`，还原 indices。
- `aten.median.dim` / `aten.median.default`：升序 sort 取 `(n-1)//2`（torch 偶数取
  较小者）。含 NaN 时 torch 返回 NaN：要 `where(has_nan, nan_const, mid)`，indices
  用 `argmax(isnan)` 找第一个 NaN 位置。
- `aten.repeat_interleave.self_int`：repeats 是静态整数，dim 维插一维 broadcast 后
  reshape 合并。
- `aten.linspace.default`：`start + arange(n) * step`，`step=(end-start)/(n-1)`；
  需要确认 IR 的 arange 是否可带浮点 start/step（否则先补）。
- `aten.cumprod.default`：IR 已有 `cumprod` 内核，**仅缺映射**（cumsum 已在 L3187）。

**通用 bug（优先修）**：
- `aten.view.default` / `aten.reshape.default` / `aten._unsafe_view.default`（L4089）
  直接 `int(d)` 后 reshape，遇到 `-1` 没有推断，报「reshape 元素个数不守恒: 384 -> -48」。
  修复：用 `x.type.numel()` 与已知维乘积推断唯一的 `-1`；多个 -1 或不能整除时显式拒绝。

**中等成本**：
- `aten.instance_norm.default`：reshape `(1, N*C, ...)` + `batch_norm`，per-channel
  weight/bias 需要沿 N 展平或 repeat；eps 透传。
- `aten.upsample_nearest2d.vec`：`mode="nearest"` 且整数 `scale_factor` 时用
  broadcast+reshape 重复像素；`size` / 非整数 scale / bilinear 显式拒绝。

**高风险/暂缓**：`gather` / `index_add` / `bincount`（散射收集类新原语）、
`masked_select` / `unique`（输出形状依赖数据）、`mode`（计数）、`quantile`（动态
取下标）、`tril_indices` / `triu_indices`（需 nonzero）、`cummax` / `cummin`、
`local_response_norm`（torch 分解依赖 avg_pool3d，先修 view(-1) 再看）。

**探测假阳性**：测试闭包里写 `torch.randn` 会被导出成 `aten.randn.default`，
不是真实缺口；随机张量要提到闭包外。


## 5.72 实现记录

**-1 推断**：`aten.view` / `aten.reshape` / `aten._unsafe_view` 在构图期用
`x.type.numel()` 与已知维乘积补出唯一一个 `-1`（与 torch 语义一致）；多个 `-1`、
符号输入形状、已知维乘积为 0 或不能整除时一律 `UnsupportedOperatorError`。
IR 的 `reshape` 仍保持「不收 -1」的约定，推断只发生在前端。

**cumprod**：映射到 IR 已有内核（`g.cumprod(x, axis=dim)`），`dtype` 先 cast；
与 `cumsum` 分支同构。

**nansum**：`ne(x, x)` 取 NaN 掩码，`where(mask, 0, x)` 后 `reduce_sum`；`dim=None`
归约全部轴，bool 输入先 cast 到 i32（torch 的 bool 求和落 int64，IR 只有 i32 载体）。

**kthvalue / median**：都是「升序 sort + 稳定 argsort + 静态下标 slice」。
偶数长度 median 取 `(n-1)//2`（较小者）；含 NaN 时 sort 把 NaN 排末尾，直接取
中间下标会选错，所以用 `reduce_max(cast(isnan)) > 0` 做存在性掩码，值覆盖成 NaN、
indices 覆盖成 `argmax(isnan)`（第一个 NaN），与 torch CPU 一致。`median.default`
先展平成 1D，结果是 0 维。辅助函数 `_take_static_index` 负责 slice + 按需压维。

**repeat_interleave**：只承接 `self_int`（静态整数 repeats）；`dim=None` 按 torch
语义先展平成一维，结果是一维张量。

**linspace**：端点与步数在导出图里都是 Python 标量，整条序列构图期可算，直接落成
`constant` 节点（复用 `_constant_node`，仍受 65536 元素上限约束）；不引入 arange
之外的任何新原语，f32 / f64 与 torch `linspace` 逐元素一致。

**验证**：`test_reshape_infer_cumprod_nansum_repeat_linspace`、
`test_kthvalue_median_match_torch` 定向通过；全量 `4119 tests / OK / 499 skipped`；
ruff 通过。


## 5.73 实现记录

**instance_norm**：torch 的实例统计是每个 `(N, C)` 样本沿空间维的均值 / 有偏方差。
IR 的 `batch_norm` 通道维固定 axis=1，如果 reshape 成 `(1, N*C, ...)` 还要拼
`weight`，节点更多；直接展开成 `reduce_mean` → 中心化 → 平方均值 → `1/sqrt(var+eps)`
→ 通道仿射（`_channel_reshape` 把 `(C,)` 变成 `(1,C,1,...)`）更短，也不受 batch_norm
对通道数静态性的约束。只承接无 running stats 且 `use_input_stats=True` 的形态
（`InstanceNorm*d` 默认即是）；rank < 3、非浮点、只给一侧仿射参数都显式拒绝。

**upsample_nearest2d**：`output_size` 与 `scale_factor` 必须二选一；尺寸必须静态，
scale 转 float 后原样交给 IR 的 `interpolate(mode="nearest")`（输出 `floor(in*scale)`、
坐标取整，与 torch 同口径）。IR 的 `interpolate` 只接受「size 或 scale 其一」，
所以两条分支只写各自的那个属性，不传 `None` 占位。

**fmod**：`x - trunc(x/y) * y`。IR 没有 `trunc` 算子，复用前端的 `_trunc`
（非负 floor、负 ceil）。`y=±inf` 时 `x/y=0`、`0*inf=NaN`，但 torch 对**有限** x
返回 x 本身；`x` 自己也是 ±inf 时 torch 给 NaN。所以掩码是
`isinf(y) && !isinf(x)` 才回填 x，不能只看 y。两侧 dtype 必须一致（IR 不做隐式提升）。

**踩坑**：`g.trunc` 不存在（IR 只有 floor/ceil），前端已有 `_trunc` 辅助函数；
`g.interpolate(size=None, scale_factor=...)` 会被 IR 校验拒绝，必须省略 size 键。

**验证**：`test_instance_norm_upsample_nearest_fmod` 覆盖 InstanceNorm 1/2/3 维、
仿射 / 非仿射、三种插值形态、fmod 的有限 / inf / 0 除数；全量
`4120 tests / OK / 499 skipped`；ruff 通过。


## 5.74 前端承接 aten.gather

**背景**：IR 早有 `gather` 原语（含参考实现与反向），前端只在 `index_select` /
`diagonal` / `cross_entropy` 内部用它，`torch.gather` 本身没有降级分支，导出即拒。

**难点**：两者语义有缺口——
- torch：index 与 input **同秩**；除 dim 外 `index.size(d) <= input.size(d)`；
  输出形状 = index 形状；dim 维长度可大于 input（下标值仍须在范围内）。
- IR：除 dim 外每一维**必须相等**；输出形状 = index 形状。

**做法**（`frontend/torch_export.py`，紧邻 `index_select`）：
1. 校验同秩；dim 用 `_norm_dim` 归一化（支持负 dim）。
2. 对每个非 dim 维：index 更长 → 显式拒绝；更短 → 先用 `slice(start=0, stop=n)`
   把 x 切到 index 的长度。切完后 gather 的输出形状自然等于 index 形状。
3. `sparse_grad=True` 显式拒绝（IR 只有稠密反向）；dim 维不做切片，所以 index
   在该维比 input 长也能直接落成 IR（符合 torch 语义）。
4. 非 dim 维含符号维时显式拒绝（slice 的 stop 必须静态）。

**验证**：`test_gather_matches_torch` 覆盖 dim=0/负 dim/dim 维更长/3 维双维收缩；
`tests.test_frontend` 141 条全过；ruff 通过。
全量（WSL HIP 环境）`4121 tests / 3 failures / 425 skipped`，3 条失败均在
`test_hip_backend`（reduce block 选择与本机 gfx1102 的既有环境差异），与前端降级无关。


## 5.75 MSM 落地三件套：gather_backward VJP / Trainer.keep / SNNSpec.input_scale

**背景**：MQAR 的固定档对比显示 2 层 LIF + 平均发放率读出没有内容寻址记忆
（600 步 acc 0.10，torch base 0.907）。要公平对比，必须先把 MSM 记忆池搬到
AetherFlow 图上；它卡在三处。

**1. `gather_backward` 的 VJP**（`ir/grad_rules.py`）
- 前向就是 `scatter_add`：`out[x_shape]` 沿 `dim` 按 `idx` 累加 `dy`，MSM 的
  `M.scatter_add(1, idx_w, outer)` 完全匹配。
- VJP：对 `dy` 的梯度是 `gather(dout, idx, dim)`，与 `gather` 的 VJP 互为转置，
  二阶导自动闭合。
- 不需要切片：`gather_backward` 自身要求除 `dim` 外各维与 `x_shape` 相等，
  `dout` 与 `idx` 在这些维天然一致。（IR 的 `gather` 比 torch 严，torch 侧
  非 dim 维收缩由前端先 `slice`，见 5.74。）

**2. 训练期状态回填**（`train/loop.py`）
- `step(batch=None, *, weight=None, keep=())`；`self.last_outputs` 存额外输出。
- 用法：状态作为图输入喂进 `batch`、同名图输出放进 `keep` 取回，不需要另造
  状态接口。`keep` 必须都在 `graph.output_names` 里，否则 `ValueError`。
- 返回仍是 `float` 损失，兼容旧调用；未传 `keep` 时每步先清空 `last_outputs`。
- 四条路径都接上：主机整图（按输出别名取）、主机分段（按 SSA 名取，经
  `_output_alias` 换算）、设备整图（`run_device` 后一次 D2H）、设备分段
  （D2H 排在 `_seg_stream` 上，避免读到上一轮缓冲）。`step_async` 不支持
  `keep`（会打断异步流水）。
- 修复：主机分段分支的反向调用把未定义的 `acts` 改为前向结果 `executed`。

**3. `SNNSpec.input_scale`**（`models/snn.py`）
- 纯输入增益，乘在切时间步之前，`build_snn_network` 与 `build_snn_events` 都接。
- 实测坑：one-hot 幅度 1、阈值 1.0 时初期几乎不发放，loss 长期卡在
  `log(num_classes)`；MQAR ×8 才正常起跳。
- `input_scale=1.0` 不加节点（图结构不变）；非有限/非正报 `ValueError`。

**验证**
- 参考后端：`tests.test_ops_extra.TestGather` 用加权有限差分核对 VJP（工单形状
  `x_shape=(4,8,2,3,3)`、`idx=(4,5,2,3,3)`、`dim=1`）；`TestTrainer` 覆盖状态
  跨两步滚动、未知 `keep` 名、分段前向取输出；`TestSnnInputScale` 覆盖 ×8 等价
  于手工放大输入、scale=1 不加节点、非法值报错。三个文件 `354 tests / OK`。
- HIP 实机：VJP 与参考后端逐位一致；设备整图 `s_next=s+1` 连续两步为 1/2；
  设备分段 `pred` 与手工期望最大差 `6e-8`。ruff 通过。


## 5.76 设备态捕获：shared_buffers 只给反向图真正声明的输入

**现象**：`Trainer(device_state=True)`（HIP 默认）在"某个前向输入不进入反向
图"时崩溃：`KeyError: shared_buffers 里这些名字不是图输入: ['src']`。
`device_state=False` 完全正常。

**根因**：反向图在构图后会跑 `backward_pipeline`，DCE 会删掉与任何梯度路径
无关的节点与输入。`gather_backward` 的 VJP 是 `gather(dout, idx)`，不依赖
`src`；当它的输出又只是旁路状态（不喂损失）时，`src` 从 `self._bwd.inputs`
里消失。但 `_prepare_device` 仍把**全部前向输入**塞进
`backend.capture(..., shared_buffers=...)`；HIP / CUDA 的捕获器要求每个共享
名字都是图输入，多一个就整张图拒绝（`sample_inputs` 里的多余键则被忽略）。

**修法**（`train/loop.py`）：
- `_prepare_device`：`bwd_declared = {v.name for v in self._bwd.inputs}`，
  `bwd_inputs`/`shared_buffers` 只保留交集中的名字。缺的输入本来也没有梯度
  可写，不需要共享。
- `_prepare_segments` 同样过滤 `bwd_shared`（段反向图也过 DCE，是同类隐患）。

**测试**：`_FakeDeviceBackend.capture` 补上与真实后端一致的 shared 名校验
（否则无 GPU 机器测不到这类集成 bug）；新增
`TestDeviceStatePrunedInputs`：`src` 只喂旁路输出 `mem`，`device_state`
True/False 各跑两步，损失与参数逐位一致，且 `src` 不在反向捕获计划的缓冲里。

**验证**：`tests.test_train_loop` + `test_ops_extra` + `test_snn` 共
`355 tests / OK`；ruff 通过；HIP 实机同一构图
`device loss=1.547197 / host loss=1.547197`、参数 `max|Δ|=0`；用户保留的
`af_scatter_hip.py` 前向 `max|af-torch|=5.96e-8`、反向 `|Δsrc|=0.1000` 不变。

## 新增算子：conv1d / conv3d、one_hot、einsum（2026-12-06）

**动机**：写模型时不该为了对齐 IR 而绕路。MSM 这类结构需要 1D/3D 卷积与
带方程表达的收缩；one_hot 之前靠 constant+eq+cast 拼，图里多两个节点且越界
行为不明确。

**算子层**（`ir/ops.py`）：
- `conv1d`（NCL）/ `conv3d`（NCDHW）：交叉相关，支持 stride/padding/dilation/
  groups/bias；反向拆成 `conv{1,3}d_input_grad` 与 `conv{1,3}d_weight_grad`
  （散射累加 + crop / per-group einsum），与 conv2d 同一套语义。
- `one_hot`：输入必须是 i32，输出 `(..., num_classes)` i32；越界直接
  `ValueError`（不做 clamp）。VJP 返回 `None`（下标没有梯度）。
- `einsum`：**只支持显式子集**——必须写 `->`、不支持省略号、同一操作数内
  下标不能重复（对角/迹）、输出下标不能重复且必须出现在输入里、1–2 个操作数。
  VJP 用"补尾部 1 维 + transpose + `broadcast_to`"处理被求和轴；双操作数时
  分别对 A/B 写反向方程，只出现在一侧的下标再广播回原形状。
- 设备内核（HIP/CUDA）尚未注册：`GPU_OPS` 不包含这些名字，设备后端会按
  "未声明能力"显式拒绝，主机参考后端可完整执行。

**前端**（`frontend/torch_export.py`）：
- `aten.conv1d/conv2d/conv3d/convolution` 统一走 `_conv2d`，**按输入秩**
  3/4/5 选 IR 算子（同一个 `convolution` 节点可能是 1D/2D/3D，target 看不出
  来）；空间属性用 `_int_spatial` 认 int / 单元素 / rank 元组三种写法。
- `aten.einsum` 的参数顺序是 `(equation, operands)`：equation 是字符串，
  operands 是 FX 节点列表，不能按位置张量取；方程写进 attrs。
- `aten.one_hot` 直接落 `one_hot` 节点，不再展开成 constant+eq+cast。

**测试**：
- `conformance.py` 新增 7 个卷积用例 + one_hot/einsum 用例；unknown-capability
  反例从 `conv3d` 改为不存在的 `conv4d`。
- `test_ops_extra.py`：conv1d/conv3d 与独立 naive 实现对拍 + 中心差分梯度；
  einsum 前向/双操作数梯度/被求和轴广播/单操作数转置/非法式子；one_hot
  前向/越界/下标无梯度。
- `test_frontend.py`：one_hot 断言改为图上只有 `one_hot`；新增 conv1d/conv3d
  按秩降级与 einsum 与 eager 对拍。
- 结果：`test_conformance + test_ops_extra` 247 tests OK（4 skipped）。

## 训练闭环补齐：优化器 / 调度器 / DataLoader（2026-12-06）

**动机**：能不能拿它训真实项目，取决于三件事——优化器够不够用、学习率
曲线能不能表达、数据能不能按样本解码后再组批。

**优化器**（`train/optim.py`）：
- `Adagrad(lr=0.01, eps=1e-10, weight_decay=0, lr_decay=0,
  initial_accumulator_value=0)`：槽位 `sum`；第 t 步（已完成 t 步）的
  `clr = lr / (1 + t * lr_decay)`，与 PyTorch 的 `t-1` 口径对齐。
- `RMSprop(lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0, momentum=0,
  centered=False)`：槽位 `square_avg`，可选 `buf` / `grad_avg`；顺序是
  **先算归一化项、再进动量**，与 PyTorch 一致。
- `Adam(..., amsgrad=False)`：开启时多一个 `vmax` 槽位，分母取历史最大
  二阶矩；**设备融合内核没有这个槽位，开启时自动退回逐元素路径**。
  `hyperparams()` 只在开启时写 `"amsgrad": True`，默认存档与旧版本逐项
  一致；两个方向的存档互加载都会因超参 / 槽位不匹配被拒绝。
- `AdamW` 透传 `amsgrad`。

**调度器**（`train/schedule.py`）：
- `OneCycle(max_lr, total_steps, pct_start=0.3, div_factor=25,
  final_div_factor=1e4, anneal_strategy="cos")`：初始 `max_lr/div_factor`、
  终点 `initial/final_div_factor`；升段线性、降段 cos 或 linear；峰值步数
  至少 1 且不超过 `total_steps - 1`。
- `Plateau(base_lr, factor=0.1, patience=10, threshold=1e-4, min_lr=0,
  mode="min")`：**指标驱动的显式状态机，不是 `lr_at(step)`**——平台期取决
  于验证曲线而非步数，纯函数契约表达不了。`update(metric)` 返回是否衰减；
  NaN/Inf 直接 `ValueError`；`state_dict/load_state_dict` 保存 `lr/best/
  num_bad`。它不能塞进 `Trainer(schedule=...)`，需在 `on_step` 外自行调用。

**DataLoader**（`train/data.py`）：
- 保留原有"对齐数组"默认路径；新增 map-style 旁路：`len` + `__getitem__`
  返回 `dict[str, array]`，配 `collate_fn` 组批。
- 默认 collate 是**严格堆叠**：键集合、顺序、同键形状都必须一致，不齐
  立即报错并提示传 `collate_fn`；框架不猜 pad 的方向与填充值。
- 自定义 collate 的产出仍校验：非空映射、每个值 `ndim >= 1`、第 0 维
  等于本批样本数。
- 存档新增 `"mode"` 字段；旧存档缺该字段时按 `"arrays"` 解释。数组与
  数据集两种模式的位置**不能互相加载**（同一游标指向不同的批）。

**续训接线修复**（`train/loop.py`）：`save_checkpoint` 之前把 loader 状态
逐项 `int()`，新增字符串字段后 `int("arrays")` 会崩；现在只对非字符串
转 int。`test_resume` 的 4 条 error 由此消除。

**数值对拍**（float64、5 步、与 torch.optim 同参）：
- Adagrad（含 wd + lr_decay + 非零初始累加器）最大差 `0`；
- RMSprop `0`，RMSprop（wd + momentum + centered）`2.220e-16`；
- Adam + amsgrad `2.220e-16`。
- OneCycle(1.0, 100, pct_start=0.3) 在 step 0/1/29/30/50/99/100 为
  `[0.04, 0.072, 0.968, 1.0, 0.811746, 0.000507, 4e-06]`。

**验证**：`tests.test_train + tests.test_train_utils + tests.test_resume`
共 117 tests OK；ruff 通过。新增测试覆盖：Adagrad/RMSprop 手算两步、
amsgrad 的手算与存档互斥、OneCycle 端点/升段/降段单调/非法参数、
Plateau 的耐心计数/下限/NaN/存档往返，以及 map-style 的默认与自定义
collate、可复现洗牌、跨轮不同、中途续批、模式互斥与拒绝面。

## 张量并行反向：列并行先归约、行并行本地切（2026-12-06）

**动机**：TP 前向只能证明"切开的权重算得出同一个结果"，能不能训大模型
还要看反向的通信边界对不对——少一次 `all_reduce` 就是 `1/W` 的梯度，
多一次就是白跑一遍集合通信。

**接口**（`train/tensor_parallel.py`）：
- `TensorParallelGraphs(forward=(attn, ff), backward_attn_params,
  backward_attn_norm, backward_ff_params, backward_ff_norm)`；
  `TensorParallelBlock.build_graphs()` 一次构建、可跨步复用。
- `forward(collective, x, params, *, backend=None, graphs=None)`：
  返回 `(y, x1)`，`x1` 是 FF 段之前的残差，反向要接上。
- `backward(collective, dy, x, params, *, x1=None, backend=None,
  graphs=None)`：返回 `(dx, grads)`，`grads` 只有本 rank 的本地分片 /
  完整复制参数，键为 `ln1_g/ln1_b/wq/wk/wv/wo/ln2_g/ln2_b/w1/w2`。
- `all_gather_grads(collective, local_grads)`：复制参数直接取本地值，
  分片参数扁平 `all_gather` 后 reshape 并沿 `shard_axes` 拼接；缺名 /
  多名 / 形状不符都显式 `ValueError`。
- `non_trainable`：非 fused attention 的 `scale` 是图输入但固定为
  `1/sqrt(head_dim)`，不参与求导，也不进梯度汇总。

**通信语义**（与 Megatron 一致）：
1. 每段反向拆两张图——"参数图"对 `w*` 与 LayerNorm 输出求导，得到本地
   参数梯度与**部分和**形式的 `dh`；先 `all_reduce` 这个 `dh`，再以完整
   梯度为种子跑"归一化图"，拿 `dx` 与 `dln_*`。每份共 2 次 `all_reduce`
   （FF 段的 `dh2`、attn 段的 `dh1`）。
2. 行并行层（`wo`/`w2`）的输入 / 权重梯度是本地切片，不通信；列并行层
   （`wq/wk/wv/w1`）的输入梯度是部分和，归约后 LayerNorm 才看得到完整值。
3. IR 里仍然没有 collective 节点；通信全部发生在图与图之间。

**流水重叠**（`train/pipeline.py`）：
- 单进程串行切卡的前提没变（前向 micro-batch 与反向 micro-batch 无法
  并发），重叠的是**拷贝**：最后一段的损失 `to_host_async` 在最后一段
  前向结束时发起，取值推迟到本份反向结束（反向种子是常量，不读损失）；
  各段参数梯度的 D2H 在段反向 `execute` 后立即发起，与更早段反向重叠，
  全部段排完才逐块累加。
- 设备数组由 pending 的第三项持有到取值之后，防止异步拷贝完成前 arena
  回收；没有 `to_host_async` 的后端退回 `to_host`，数值语义不变。
- 段间 `dout` 的传输**不重叠**：下一段 `execute` 必须等主机拿到结果，
  没有可重叠的空间。

**验证**：`tests.test_tensor_parallel` 36 tests OK（world=1/2/4、
fused、缓存图复用、`dx` 与全部参数梯度对拍稠密分析反向、复制参数的
各 rank 本地梯度逐位相同、拒绝面）；`tests.test_pipeline` 27 tests OK
（含 3 条重叠用例：损失拷贝早于首段反向、每段梯度拷贝落在下一段反向
之前、重叠前后参数逐位一致）；`tests.test_zero + test_parallel +
test_train` 127 tests OK；ruff 通过。

## 三维并行 plan：DP×TP×PP 的 rank 布局与组划分（2026-12-06）

**动机**：DP / TP / PP 各自能跑，但同时开时"我是谁、和谁通信"没有唯一答案；
布局错了不会报错，只会少一次归约或多算一份梯度，症状是"训练能跑但不收敛"。

**接口**（`train/parallel_plan.py`，纯函数、不建通信子）：
- `ParallelPlan(dp, tp, pp)`：三维均须 >= 1，`world_size = dp*tp*pp`；
  bool / 浮点 / 字符串 / 0 / 负数在构造期拒绝。
- 布局 `rank = dp_rank*(tp*pp) + tp_rank*pp + pp_rank`（pp 最内、dp 最外）。
- `rank_of(d, t, p)` / `decompose(rank)` 双向映射，坐标或 rank 越界显式报错。
- `dp_group/tp_group/pp_group(rank)`、`group(name, rank)`、`groups(rank)`；
  `ParallelGroup` 带 `members` / `position` / `size`。pp 组连续（段间 P2P 最短），
  tp 组步长 pp，dp 组步长 tp*pp。
- 接线：每个组各自一份 `NcclUniqueId`，用
  `NcclComm(group.position, group.size, uid)` 建通信子；跨机 uid 分发复用
  `train/distributed.py` 的 `UniqueIdServer` / `fetch_unique_id`（已在本机
  localhost 多 rank 验证，不另起模块）。
- 与单进程 `DataParallelTrainer` 的 `ncclCommInitAll` 通信子不是同一套，不能混用。

**验证**：`tests.test_parallel_plan` 17 tests OK（全 rank 映射往返、三组大小/
位置/几何、dp 组分区、world=1 退化、非法维度/坐标/组名/组字段拒绝）；ruff 通过。





## 流水段级并发：concurrent=True（2026-12-06）

**动机**：默认流水路径是单进程串行切卡，收益只在容量，不在吞吐——段 1 在算
micro-batch 1 的前向时，段 0 只能空等。段之间本就没有数据依赖以外的耦合，
缺的只是一个"让不同段同时 execute"的载体。

**接口**（`train/pipeline.py`）：
- `PipelineTrainer(..., concurrent=True)`，默认 False 保持原行为；非 bool 在
  构造期 `TypeError`。
- 每段一个常驻 `ThreadPoolExecutor(max_workers=1)`；调度仍按
  sequential / gpipe / 1f1b 在**每段内部**展开，段 i 的第 k 个动作与串行路径
  同序，因此梯度按 micro-batch 升序累加，数值与串行**逐位一致**。
- 跨段交接用 `_Slot`（`threading.Event` + value/error）：
  - 前向产生段 `to_host` 后 `put`，消费段 `to_array` 后取；
  - 反向 `dout` 同理，从后往前传；
  - 激活也放进槽（`activations[(index, mb)]`），反向 `pop().get()`。
- 失败时 `guarded(action, owners)` 对依赖它的全部槽 `fail(exc)`，等待者
  立即抛同一个异常，不会留下阻塞线程；`step` 收齐所有 future 后抛第一个
  异常，参数不更新。
- 段间只交换**主机数组**，不用 `copy_across_devices`：后者单次调用内切两次
  设备，两个线程并发会把"当前设备"搅在一起。
- 结束后 `executor.shutdown(wait=True)` 并 `set_device(origin)` 还原。

**验证**：`tests.test_pipeline` 32 tests OK，其中 `PipelineConcurrencyTest` 5 条：
- 三种调度 × 3 段 × micro=2 × 2 步，参数与串行逐位 `array_equal`，loss 与
  `last_resident_peak` 相等；
- gpipe 下用 `threading.Barrier` 证明"段 0 第二份前向"与"段 1 第一份前向"
  确实在两个线程同时执行（不是顺序假并发）；
- 工作线程异常原样抛回、参数不变、设备回 0；
- 1f1b 下三块设备都被切到过，结束回 0；
- `concurrent="yes"` → TypeError。
定向跑 `tests.test_pipeline + test_parallel + test_tensor_parallel +
test_parallel_plan` 共 126 tests OK（skip 5）；ruff 通过。

**边界（未实测，别当成已支持）**：
- 只有**参考后端**验证过。本家 CUDA / HIP 后端把当前设备存成进程级一份，
  `set_device` 还会 `_tiered.close()` 丢弃绑在旧卡上的分层池与设备缓存；
  多段共用一个后端对象、两线程切卡会互相踩缓存，**不安全**。
- 真机要用：按段各建一个后端实例（设备号固定、不切卡），或把设备态改成
  线程局部——两种改法都未实测，也未接入 conformance。
- Python GIL 下，收益只在 `execute` 释放 GIL（设备后端 / numpy C 例程）时
  出现；纯 Python 后端上并发只用于验证顺序与异常传播。

## 主机中转 P2P 与 all_to_all（2026-12-06）

**动机**：主机中转此前只会 `all_reduce`。专家并行 / 任意流水切分需要两个更
底层的动作——点对点收发（把一批 token 指定送给某个 rank）和 all_to_all（按
rank 等分互发）。没有这两个，主机路径只能做数据并行，无法在没有 NCCL 的
机器上验证专家路由或自定义切分的通信逻辑。

**协议**（`train/host_collective.py`）：帧头从 `!QQ8s` 扩展为 `!BQQ8sB`：
`(kind, seq, count, dtype, peer)`。`kind` 四条通道：`R` 归约、`A` 全交换、
`S` 发送、`G` 接收；`seq` 对 R/A 是轮次、对 S/G 是 `tag`；`peer` 对 S 是
目的地、对 G 是来源，R/A 填 `0xFF` 哨兵。集合结果按 `(kind, seq)` 分开归组，
避免同一轮号上的不同通道被错误合并。

**语义**：
- `all_to_all(array)`：第 0 维按 `world_size` 等分，rank `r` 的第 `j` 段发给
  rank `j`；输出与输入同形，rank `r` 的第 `j` 段来自源 rank `j` 的第 `r` 段。
- `send(array, dst=..., tag=0)`：服务端按 `(dst, src, tag)` 入收件箱后**立即
  回空确认**，发送方不等对方开始收；确认帧 `count=0`。
- `recv(src=..., shape=..., dtype=..., tag=0)`：在自己的收件箱等
  `(rank, src, tag)`，校验 count/dtype 与请求一致后取走；`src` 必填，不支持
  任意源（否则多来源先后不可预测）。
- tag 不占用集合通信的 `seq`，所以 P2P 与集合调用可以交错；收发双方只要对
  tag 约定一致即可配对。

**验证**：`tests.test_ddp` 42 tests OK（新增 5 条）：两 rank all_to_all 手算
对拍、非整除 / 非浮点 / 标量拒绝；两 rank 非对称 send→recv（不同 tag、不同
形状）对拍；recv shape 与 count 不符由服务端报错；dst 越界 / 自发送 / 负 tag
拒绝。`tests.test_zero` / `tests.test_zero2` 一起跑共 96 tests OK。

**边界**：
- `all_to_all` 只支持等分；专家路由里各专家 token 数不等时，上层先 pad 到
  等长再调用，没有内建变长分段。
- 只做了传输层，没有在此之上实现专家并行调度 / 门控 / 负载均衡（MoE 上层
  仍走参考路径）。
- `peer` 只有一字节，`255` 是广播哨兵，所以 P2P 目的地必须 < 255；握手本身
  也把 world_size 限制在一字节 rank 之内。

## 专家并行 dispatch/combine 参考实现（2026-12-06）

**动机**：`models/moe.py` 的稠密语义把所有 token 送进所有专家，设备数 > 1 时
显式拒绝（`EXPERT_PARALLEL_SUPPORTED = False`）。传输层已有 `all_to_all`，但
缺少"按专家 id 把 token 发到持有该专家的 rank、算完再收回并加权"的上层。
本轮在 `train/expert_parallel.py` 补这条参考路径，用于在没有真机、只有主机
中转时验证专家路由的数值与协议；不改 `models/moe.py` 的拒绝面。

**布局**：专家按 id 连续均分，rank `r` 持有 `[r*per_rank, (r+1)*per_rank)`，
要求 `experts % world_size == 0`；router 每个 rank 一份完整副本（不切分）。

**路由**：`softmax(x @ w_router)` → stable argsort 取 top-k（同值时下标小者
优先，与 IR 的 `_ref_topk_mask` 一致）→ 被选概率按行重新归一化得到 gates。

**容量**：`capacity = batch * top_k`，取上界——每个 token 的每个选中专家各占
一槽，不丢弃 token，因此与 `dense_moe` 数值等价（逐元素容差对拍）。代价是
载荷按 `world_size * capacity` 行分配，显存 / 通信量随它线性增长。

**交换格式**：每次 all_to_all 的行都是 `D+3` 列：
`[x (D) | gate | expert_id | 本地 token 下标]`；空槽的 token 下标为 `-1`。
第一趟 payload 按目标 rank 连续分块，接收侧跳过空槽、校验 `expert` 属于本
rank、算 MLP 并乘 gate 写回同一行。第二趟把结果原样 `all_to_all` 回去，源侧
按自己 payload 里的 token 下标累加到输出（一个 token 的 k 个专家在这里求和）。

**边界**：
- 没有容量因子与丢弃策略，容量恒为上界；batch 很大时通信量不经济。
- 专家只做按 id 连续均分，不支持不均匀放置 / 复制专家 / 动态迁移。
- 元数据（gate / expert / 下标）作为 float32 附加列随载荷传输：expert 与
  token 下标在 float32 下可精确表示（< 2^24），再大需改成独立整型通道。
- 只在参考后端 + 主机中转上验证，未接 `Trainer`，也未替换 MoE 的稠密参考。
- `experts % world_size != 0` 直接报错，不做 pad。

**验证**：`tests.test_expert_parallel` 10 tests OK：路由稳定 top-k 与门控
归一化、单 rank 与两 rank TCP 下均与 `dense_moe` 对拍、以及 spec 非法 /
专家数不整除 / 缺专家 / 多专家 / 权重形状错 / rank 越界六类拒绝。回归：
`tests.test_ddp` 42、`tests.test_zero` + `tests.test_zero2` 54（1 skip）
全过，ruff 通过。

## IR 补齐：`reshape` 的 `-1` 推断与 `irfft`（2026-12-06）

**动机**：前端一直在替 IR 补 `-1`（`test_frontend` 里就写着"IR 的 reshape 不收
-1，前端必须按元素数补出来"），而直接手写图的用户拿不到同样的便利；FFT 侧只有
正向的 `fft` / `rfft`，逆变换要自己绕过 IR 去调 numpy。两处都是主机态可验证、
且不触碰设备内核的缺口，所以本轮只补这两块，设备端的动态形状与 tensor core
不在本轮（没有可用显卡，改了也验不了）。

**`reshape` 的 `-1`**：
- 目标里最多一个 `-1`，由元素总数推断；`[-1]` 这种整体展平同样生效
  （`(2,3,4)` 的 `[-1]` 推成 `(24,)`）。
- 推断要求源与其余目标维都静态：含符号维时元素总数不是常量，推断结果会是一个
  到执行期才可能成立的表达式，而静态维不接受负数占位——与其放一个假形状进
  类型，不如当场拒绝。
- 推断结果**写回 `attrs["shape"]`**：执行计划、序列化与设备端都按属性取目标
  形状，留着 `-1` 会让它们各自再推一遍，推错就是静默的形状错误。
  `loads(dumps(g))` 回读后是具体维。
- 错误面（四种，全部构图期显式报错）：两个 `-1`、不整除、其余维乘积为 0、
  含符号维。

**`irfft`**：
- 语义与 numpy 的 `irfftn` 对齐：`(..., m) -> (..., n)`，`c64 -> f32`、
  `c128 -> f64`；参考实现直接调 `np.fft.irfftn`，`s` 由 `axes` 与 `n` 组装。
- `n` 不给时按 numpy 的偶数口径取 `2*(m-1)`；给了就要求半谱长度
  `m == n//2+1`，不匹配在构图期报错（比 numpy 运行期的下标错更早、更可读）。
- `axes` 与 `fft` / `rfft` 共用同一套"1–3 个末尾连续轴"规则；半谱只压最后一维，
  其余轴按原长还原。
- 不提供 VJP（与 `fft` / `rfft` 一致：复数线性算子的伴随需要共轭转置，IR 里
  还没有 `conj` 算子）。
- 设备端没有实现：CUDA / HIP 的 `capabilities()` 不声明它，一致性套件按
  "未声明算子"拒绝，不静默降级。真要上设备，cuFFT 走 `inverse=True` 的 plan
  即可，但本轮没有显卡可验，留给下一次。

**`einsum` 文档修正**：前向本来就支持任意多个操作数（`_infer_einsum` 按
`len(terms) == n_operands` 校验，3 个操作数一直能跑），但 doc 写的是"1–2 个"。
反向的 VJP 确实只到 1–2（第 3 个操作数会抛 `NoGradientError`），所以文档改成
"前向任意多、反向 1–2"，并补了两条用例（3 操作数前向对拍 numpy、3 操作数反向
显式拒绝），避免"文档比实现窄"被读成"实现就只支持 2 个"。

**验证**（本机无 GPU，全部为参考后端 / 离线用例）：
- `tests.test_fft` 44 tests OK（新增 `irfft` 9 条：rfft→irfft 往返、默认 / 显式
  `n`、多轴 `irfftn`、实数输入 / `n` 类型 / `n` 不匹配拒绝、无 VJP、序列化）。
- `tests.test_boundaries` 25 tests OK（新增 `reshape -1` 6 条：推断 + 写回属性、
  序列化回读、两个 `-1` / 不整除 / 符号维拒绝）。
- `tests.test_ops_extra` 231 tests OK（新增 `einsum` 3 操作数 2 条）。
- `tests.test_conformance` 14 passed / 4 skipped：`irfft` 已进覆盖集，
  `test_covers_all_operators` 仍等价于 `set(OPS)`；参考后端零拒绝。
- 本轮涉及的 7 个测试文件合计 511 passed / 4 skipped / 207 subtests。
- 全量 `pytest tests`：3647 passed / 499 skipped / 408 failed。408 条失败全部落在
  两处、且与本次改动无关：`test_frontend`（本机 torch 2.4.1 不在兼容矩阵
  2.9–2.13，`UnsupportedTorchVersion` 让整组前端用例失败）与
  `test_kernel_registry::test_unknown_operator_rejected`（该用例仍把 `conv3d`
  当未知算子，而 `conv3d` 早已是 IR 合法算子——既有用例与实现漂移）。

**边界**：
- `reshape` 的 `-1` 只推断静态形状；符号批维下的 `(B, -1)` 仍要显式写全。
- `irfft` 只有参考语义；HIP 连 rocFFT 都没有，仍会拒绝。
- `einsum` 的 3+ 操作数不可导；要训练请先拆成两两收缩。

## `einsum` 省略号展开（2026-12-06）

**动机**：文档一直写着"不支持省略号"，但 ``...ij->...ji`` / ``...ij,...jk->...ik``
是 transformer 代码里最常见的两种写法，迁移时几乎必撞。`einsum` 在
`backends/` 里没有任何匹配（只有参考语义），所以改 IR 不会造成"参考能跑、
设备算错"——设备端本来就按能力声明拒绝它。

**做法**：构图期展开（`_expand_einsum_ellipsis`），参考实现仍把带 ``...`` 的
原式交给 numpy。展开规则与 numpy 一致：省略号维数 = 该操作数秩 - 显式下标数，
短的从右对齐、共享同一组隐式字母；输出的 ``...`` 展开成全部隐式字母。展开后
仍是普通显式字母式，形状推导、序列化与设备端不需要为省略号单开分支。

**与 numpy 对齐的三条边界**（都是显式报错，不静默近似）：
- **输出必须保留 ``...``**：numpy 不允许靠输出缺省把省略号维求和掉
  （``...ij->ij`` 直接报 "output has more dimensions..."），IR 同样拒绝；
  要对该维求和请先 reshape 成普通维。合法写法是 ``...ij->...``。
- **省略号维要求各操作数等长**：IR 没有"广播后的维"这种类型，``1`` 维广播
  不做；需要时显式 `broadcast_to`。
- **反向仍拒绝省略号**：`_einsum` 的 VJP 只认显式式，遇到 ``...`` 抛
  `NoGradientError` 并提示先写全下标或拆 batch 维。

**验证**：`tests.test_ops_extra` 239 tests OK（新增 8 条：批量 matmul、短操作数
右对齐、``...ij->...ji`` 转置、``...ij->...`` 求和、省略号维不等长拒绝、
显式下标数超过秩拒绝、输出缺省省略号拒绝、VJP 拒绝）。`tests.test_conformance`
（3 个显式 einsum 用例）/ `test_ir` / `test_autodiff` / `test_boundaries`
共 210 passed / 4 skipped。

**边界**：省略号只在构图期展开，图里存的仍是原式；`einsum` 4 个及以上操作数
的 VJP 也仍不支持（与省略号无关，见上一节）。

## `einsum` 重复下标（对角/迹）前向支持（2026-12-06）

**动机**：`ii->i`（取对角）与 `ii->`（求迹）是 numpy / torch 都支持的写法，IR
此前在解析器里直接拒绝。前向补上之后，`trace` / `diagonal` 类表达不必先 slice
再 transpose。

**做法**：解析器不再拒绝同一操作数内的重复下标；`_infer_einsum` 的 dims 检查
天然要求重复出现的轴等长（`(2,3)` 上的 `ii->i` 会报"两个不同长度"）。参考实现
仍是一次 `np.einsum`，numpy 自己解释对角/迹。

**边界**：反向仍拒绝——对角/迹的梯度要把 dout 放回对角位置，IR 里没有"scatter
到对角"的现成算子；`_einsum` 的 VJP 遇到重复下标抛 `NoGradientError` 并提示
先用 slice/reshape 抽出对角。

**验证**：`tests.test_ops_extra` 243 tests OK（新增 4 条：`ii->i` 对角、`ii->`
求迹、非方阵拒绝、VJP 拒绝）；与省略号、3 操作数、conformance 的显式用例一起
跑 318 passed / 4 skipped。

## tied 权重：`build_llama(tie_weights=True)`（2026-12-06）

**问题**：`build_llama` 一直把 `lm_head` 声明成独立参数，tied 只在**加载时**
把 `embed_tokens` 转置后复制一份（`load_llama_weights` 的 mapping）。于是
Qwen2.5-0.5B 的参数计数是 630.2M（官方 494M，多出一份 136M），训练时两份权重
各自更新、tied 关系在第一步之后就不成立了。

**做法**：`llama_param_shapes(spec, tie_weights=True)` 不再返回
`lm_head.weight`；`build_llama(..., tie_weights=True)` 的输出头改成
`transpose(embed_tokens)`，即 `x @ embed.T`。参数 494.0M（实测），梯度只有
一份，经 transpose 的 VJP 自动累加回 `embed_tokens`。

**加载与导出**：
- `load_llama_weights` 只在 store 真的有 `lm_head.weight` 时才建立映射；tied
  图没有这份参数，文件里多出来的 `lm_head` 张量作为 unused 返回，transpose
  集合也按 store 的实际键过滤。
- `llama_hf_tensors` 的 `_check_complete` 按 store 是否含 `lm_head` 选形状表；
  `_is_tied` 把"缺键"直接判为 tied；`out.pop("lm_head.weight", None)` 对没有
  该键的 tied store 不再 KeyError。

**取舍**：前向多一次 `(V, d) -> (d, V)` 转置。参考后端是零拷贝视图，设备端会
真的搬 136M 元素，所以**默认关**（`tie_weights=False` 保持现状），按模型是否
tied 显式打开。

**验证**：
- `tests.test_llama` 新增 5 条：参数表去掉 lm_head、图输入与 transpose 路径、
  tied/untied 前向逐点一致（untied 的 lm_head 设为 embed.T）、tied 图加载
  （tied 文件）、tied 图加载（完整文件时 lm_head 落在 unused）。
- `tests.test_hf_export` 新增 1 条：tied store 导出不含 lm_head。
- `test_llama` / `test_hf_export` / `test_llama_lora` / `test_lm` 共
  170 passed / 20 subtests。
- 参数计数：`qwen2_5_0_5b` 由 630.2M 降到 494.0M，与官方一致。

**边界**：只覆盖 `llama_param_shapes` / `build_llama` / `load_llama_weights` /
`llama_hf_tensors` 这条链；训练器的 `Trainer` 与 checkpoint 不需要改（tied 图
参数少一个键，`ParameterStore.from_graph` 自然按图取）。设备端没有真机验证
（转置的开销只在设备态才有意义）。

## 图级 `vmap`：批量变换（2026-12-06）

**动机**：与 JAX 对比，本框架此前没有任何批量变换——函数体只能写"一次算一个
batch"的图，per-sample 梯度、集成、多起点这类需求要调用方自己循环。这是
README 差距表里"生态"一格之外、更具体的一处缺口。

**做法**：`ir/vmap.py` 做的是**图变换**，不新增执行机制：把原图重建成一张
"被映射的中间值都多一个前导维"的普通图，仍然交给任何后端执行。规则按 attrs
的键名维护（`axis` / `axes` / `dim` / `perm` / `shape`），而不是逐算子写
batching rule：

- 前插维在最前面，所以逐元素 / 广播、`matmul`（本来就是批量语义）、
  `embedding`（形状是 `ids.shape + table.shape[1:]`）、默认 `axis=-1` 的归约
  与归一化都直接复用 `op.infer`；
- 正轴 +1、负轴不动；
- `transpose.perm` 前插 0 并把其余位置 +1；
- `reshape` / `broadcast_to` 的目标形状前插 batch。

`batch` 必须是显式参数：IR 是静态图，批量维在构图期就要确定。`in_axes` 支持
`0` / `None`（权重广播），其他轴位 v1 显式拒绝。

**不支持的算子**：attention、`rope`、`scan_linear`、`lif_seq`、`fused_*`、
卷积、`dropout_mask`。它们的语义按"整张张量的某个特定维"定义（时间维、头维、
窗口、随机种子），前插一维会改变含义而不是多一层循环；在 `_UNSUPPORTED` 里
显式拒绝并指出节点。

**输出**：`out_axes=0` 要求每个输出真的依赖被映射的输入；不满足时报错，不把
常量悄悄广播成 `(B, ...)`。

**验证**：`tests.test_vmap` 12 tests OK：逐元素 + matmul、rmsnorm（负轴）、
transpose（perm）、concat（正轴）、reshape、embedding + reduce、
`in_axes=None` 的权重广播、以及 **per-sample 梯度**（先 `backward` 再 `vmap`
梯度图，`in_axes=(0, None, 0)`，与逐样本跑梯度图逐位一致）；另有不支持算子 /
输出无 batch / 轴长不符 / batch 非正 / 非 0 轴位五类拒绝。相关回归
（`test_ir` / `test_conformance` / `test_autodiff` / `test_ops_extra` /
`test_llama` / `test_hf_export`）480 passed。

**边界**：
- per-sample 梯度的用法是「先 `backward` 再 `vmap` 梯度图」，种子输入
  （`dloss`）也要标成 `in_axes=0`；已测。
- 只支持「前插 batch 维」（`in_axes=0`），不支持任意轴位。
- 设备态没有真机验证：批量算子的设备实现（matmul / embedding / reduce）已存在，
  但 vmap 产物在这些后端上的行为未跑过。

## 前向模式 AD：`jvp`（2026-12-06）

**动机**：与 JAX 对比，此前只有反向模式（`backward`），前向模式缺席——"输入
少、输出多"和"沿某个方向求导"两类需求只能先把输出缩成标量走反向。这是
README 差距表 vmap/JVP 一格的另一半。

**做法**：与 vmap 同一种做法——图变换，不新增执行机制。原图节点原样重放
（切线要用前向值），再按规则追加切向量节点；新图同时输出原值与切向量
（`d<别名>`）。切线输入是新图的输入，执行时与原输入一起喂。

**规则表**（v1，显式支持面）：
- 线性：`reshape` / `transpose` / `slice` / `pad` / `flip` / `roll` / `tril` /
  `broadcast_to` / `cast`（切向量过同一算子）；
- `embedding`（只对 table 线性，ids 离散）；
- `matmul`（`va @ b + a @ vb`）；
- 一元：`exp` / `log` / `sqrt` / `tanh` / `sigmoid` / `relu` / `abs` / `neg`；
- 二元：`add` / `sub` / `mul` / `div`；
- `reduce_sum` / `reduce_mean` / `softmax`；
- `concat`（要求所有输入带切线，缺的显式拒绝，不偷偷补零）。

**为什么不能复用 VJP**：一元逐元素算子的 JVP 与 VJP 同形（都是 `f'(x)·v`），
但二元是 `∂f/∂a·va + ∂f/∂b·vb`，而 VJP 是 `g·∂f/∂a`；线性算子 JVP 是
`A·v`、VJP 是 `Aᵀ·g`。所以单独维护规则表，按算子类别写。

**验证**：`tests.test_jvp` 10 tests OK，每条都是「解析切向量 == 中心差分」：
exp、matmul（两输入）、mul、relu、reduce_sum、softmax、transpose；以及
"输出不依赖被求导输入时不产生 d 项"、不支持算子拒绝、未知切线名 KeyError。
相关回归（`test_ir` / `test_conformance` / `test_autodiff` / `test_ops_extra` /
`test_vmap` / `test_llama`）472 passed。

**边界**：
- 不支持 `rmsnorm` / `layernorm` / `gelu` / `silu` / 卷积 / attention / scan；
  它们的雅可比不是逐元素形式，需要单独推导（v1 显式拒绝）。
- `concat` 与 `softmax` 的 scale 输入带切线时拒绝。
- 只覆盖浮点 dtype（常量按输入 dtype 生成）。
- 设备态没有真机验证。

## 专家并行：容量因子、token 丢弃与负载均衡（2026-12-11）

**动机**：上一轮的 dispatch/combine 把每段容量定成最坏上界（`batch * top_k`），
不丢弃任何 token，因此无法回答"通信预算不够时丢哪些 token、损失怎么算"。真实
MoE 必须按专家容量裁剪、丢弃溢出 token，并用负载均衡辅助损失约束路由分布；
不做这一层，"专家并行"只是能跑通，不能调。

**做法**：
- `expert_capacity(batch, top_k, experts, factor)`：`factor <= 0` 返回上界（不
  裁剪）；正值 `ceil(batch*top_k/experts*factor)`，至少 1。
- `dispatch_combine(..., capacity_factor=..., return_stats=True)`：每专家容量在
  **接收端**按到达顺序裁剪（源 rank 升序、段内槽位升序），溢出者不计算，combine
  回包保持 0，即该 `(token, choice)` 贡献为 0；**不重新归一化**剩余门控。
- `DispatchStats(capacity, kept, dropped, assigned)`：本 rank 作为接收方的统计。
- `gather_expert_counts(collective, counts, world_size)`：只用 `all_to_all` 把各
  rank 的每专家计数汇总成全局 `(experts,)`（每源复制 W 段，接收端按源求和）。
- `load_balance_aux(probs, counts, experts=, weight=)`：`E*weight*Σ f_e P_e`，
  `f_e` 用丢弃后的实际分配比例；无丢弃时与 `models/moe.py` 的 IR 公式
  （`mask.mean(k)/k`）逐位一致，测试拿它当判据。

**边界**：
- 专家放置：默认按 id 连续均分；`ExpertParallelSpec.placement` 可显式指定
  `placement[e]`，允许不均匀与某个 rank 多拿；`replicas` 可让一个专家被多个
  rank 持有（token 按本地 token 下标轮询选副本，副本参数由调用方同步）；两者
  互斥，长度必须等于专家数、rank 落在 `[0, world_size)` 内，越界在
  `dispatch_combine` 入口拒绝。
- 交换缓冲已改为变长：先跑一趟 `all_to_all` 交换"每 rank 发往每目标的行数"
  （`_exchange_send_counts`，每 rank 复制 W 段、按源拼成 `(W, W)` 矩阵，所有
  rank 拿到的矩阵相同），段长取 `seg = max(行数)`，数据交换按 `W * seg` 行分配。
  均匀路由下 `seg ≈ B*k/W`，通信量降到约 `1/W`。`fixed_buffer=True` 保留旧的
  上界缓冲，用于对照与极端情况。
- 丢弃顺序是"到达顺序"，不做 DeepSpeed 的 position / batch-priority 策略，也
  不做溢出后的重路由。
- `gather_expert_counts` 要求每 rank 的 counts 覆盖全部专家（非本 rank 填 0）。
- `load_balance_aux` 的 `P_e` 是传入 probs 的批均值；多 rank 时调用方需保证传入
  的是全局路由概率（或先汇总）。
- 仍未接 `Trainer`，也未解除 `models/moe.py` 的 devices>1 拒绝面。

**验证**：`tests.test_expert_parallel` 29 tests OK（新增 19 条）：容量端点、显式
不限容量与 `dense_moe` 对拍、大因子不丢、小因子丢弃且输出只含保留专家贡献、丢弃
不重归一化门控、负载均衡与 IR 公式对拍、两 rank 大因子对拍、两 rank 计数汇总、
非法 capacity / counts / weight 的拒绝面；变长路径 4 条：载荷行数从 12 缩到
6（`_Recorder` 记录形状）、`fixed_buffer` 仍与稠密对拍、变长与固定结果一致、三
rank 对拍；复制 3 条：两 rank 全复制与 `dense_moe` 对拍、不均匀复制
（`((0,1),(0,))`）对拍、replicas 的拒绝面。回归 `test_expert_parallel +
test_moe_parallel + test_moe_trainer + test_moe + test_ddp + test_zero +
test_zero2` 158 tests OK（1 skip），ruff 通过。

**备注**：本轮验证在远程研究机（Ubuntu 22.04 / Python 3.10 / 解压的 numpy
1.26.4 wheel）上完成；本机 WSL 不再使用。

## 专家并行的训练闭环：`ParallelMoE`（2026-12-11）

**动机**：`dispatch_combine` 只回答"token 去哪、结果怎么回来"，没有梯度。
`Trainer` 只吃静态图，而 dispatch/combine 是主机侧数据通路，IR 目前没有表达
跨 rank 变长打包的节点，所以专家并行接不进 `Trainer` 的自动微分。要么先设计
IR，要么在训练层补一个主机侧模块；选后者，先把"前向 + 反向 + 优化器"的闭环
跑通，并用 IR 图当判据。

**做法**（`train/moe_parallel.py`）：
- `ParallelMoE(store, spec)`：参数名与 `MoESpec.param_shapes` 一致，可与 IR 的
  `ParameterStore` 共用同一份权重。
- `forward`：`world_size == 1` 时本地全专家计算（与 `dense_moe` 同公式）；
  `world_size > 1` 时走 `dispatch_combine`，做真正的跨 rank 前向。
- `backward(dy)`：解析链式法则。路由是离散的，`topk_mask` 在 IR 里的 VJP 明确
  返回 `None`，所以可微路径只有 `probs → selected → gates → y` 与专家 MLP：
  - `dgate_e = <dy, out_e>`，`dselected = (dgate - Σ dgate*gate) / Σ selected`；
  - `dprobs = dselected * mask`，再过 softmax，`dW_router = xᵀ dlogits`；
  - 专家侧 `dout_e = dy * gate_e`，标准两层 MLP 反向（含各激活的导数）。
- `parameters()` 返回 store 内部字典，直接交给 `train.optim.SGD/Adam` 的 `step`。

**边界**：
- 多 rank 反向：再跑一趟 dispatch（`[x | dy | gate | expert | token]`），接收侧
  算本地专家参数梯度与 `dgate = <dy, out_e>`；`dgate` 走第二趟 `all_to_all` 按
  原行号送回，源侧累加成 `dgate_full[token, expert]` 后走与单 rank 相同的门控 /
  router 反向。返回的梯度只覆盖本 rank 的专家（每 rank 只更新自己那段）；router
  是每 rank 一份副本，多 rank 下它的梯度需要调用方求和。
- 不含负载均衡损失的反向；IR 里的 `aux` 已可微，需要时在调用方另加。
- 只有参考后端 / 主机侧验证，未接 `Trainer`（Trainer 的图入口需要先有 IR 层的
  dispatch 表达，或给 Trainer 加主机模块钩子，属于设计决策）。

**验证**：`tests.test_moe_parallel` 9 tests OK：前向与 `build_moe` 图对拍、反向
与 IR 自动微分的**每个参数**梯度对拍（容差 1e-5）、SGD 30 步损失减半且参数有限、
两 rank 反向与单进程全批量模型逐参数对拍（专家梯度直接比，router 梯度按两 rank
求和后比）、坏 tokens / 缺参数 / 形状错 / 多 rank 无 collective 的拒绝面。回归
`test_moe_parallel + test_expert_parallel + test_moe + test_ddp + test_zero +
test_zero2` 144 tests OK（1 skip），ruff 通过。

## 专家并行的训练循环：`MoEParallelTrainer`（2026-12-11）

**动机**：`ParallelMoE` 有了前向/反向，但训练还差"谁调优化器、谁管学习率、
多 rank 的 router 副本怎么保持同步"。`Trainer` 只吃静态图，不能直接复用；
与其改 `Trainer` 核心，不如把这几件编排写成一个小组件。

**做法**（`train/moe_trainer.py`）：
- `step(tokens, targets)`：`forward → loss_fn → backward → router 归约 →
  schedule → optimizer.step`；`run(batches, epochs)` 遍历 `(tokens, targets)`
  或 `{"x", "y"}`。
- `loss_fn(y, target) -> (loss, dy)`，默认 MSE（`mse_loss_and_grad`）。
- 多 rank：router 每 rank 一份副本，反向只给本 rank batch 的梯度，所以
  `d_w_router` 用 `collective.all_reduce` 求和再除以 `world_size`（全局 batch
  平均）；专家梯度按 rank 本地，不归约。collective 缺 `all_reduce` 时构造期拒绝。
- `sync_experts=True`（默认）：`spec.replicas` 存在时同步副本梯度——同一专家的
  多个副本各算一部分 token 的梯度，更新前用全局 `all_reduce` 求和、除以副本数；
  非持者用零填充参与、只在持有者上写回，所有 rank 按专家 id 顺序参与，不需要
  额外协商。没有复制时什么都不做。
- `schedule` / `grad_hook` 与 `Trainer` 同语义（`grad_hook` 返回 `None` 跳过更新）。

**边界**：
- 只支持 `ParallelMoE`；容量/丢弃仍在 `dispatch_combine` 内部，不另开开关。
- 不与 `Trainer` 的激活重算、设备态、ZeRO、AMP 组合（静态图路径的能力）。
- 要求各 rank 的 batch 大小一致，否则 router 归约的 `world_size` 口径会偏。
- 副本同步用**全局** `all_reduce`（非持有者填零参与），所以通信量按专家数 ×
  全局 world；按副本组省带宽要等组视图那层扩展。

**验证**：`tests.test_moe_trainer` 9 tests OK：单 rank 固定 batch 40 步损失减半、
`grad_hook` 返回 None 时参数与步数都不动、`schedule` 在更新前写 lr、两 rank
训练后 router 副本逐位一致且两 rank loss 都下降、两 rank 全复制训练一步后所有
参数逐位一致（副本梯度已平均），以及 optimizer 参数不匹配 / schedule 非法 /
多 rank 缺 all_reduce / 坏 batch 的拒绝面。回归 `test_moe_trainer +
test_expert_parallel + test_moe_parallel + test_moe + test_ddp + test_zero +
test_zero2` 159 tests OK（1 skip），ruff 通过。

## HF 融合权重拆分：`expand_llama_fused`（2026-12-11）

**动机**：`load_llama_weights` 已经覆盖 HF→IR 的名字、转置与 tied 映射，但有些
权重文件把 q/k/v 拼成一张 `qkv_proj`、把 gate/up 拼成一张 `gate_up_proj`。缺
这一步，这类模型只能手工拆，且"先拆再转置还是先转置再拆"很容易写反——转置是
视图，写反了不会报错，只会训出一个静默错误的模型。

**做法**（`models/hf_fused.py`）：
- `expand_llama_fused(tensors, spec, fused=("qkv", "gate_up"))`：按
  `.qkv_proj.` / `.gate_up_proj.` 拆分，**保持 HF 的 `(out, in)` 布局**；
  拆分点由 `spec.head_dim` / `spec.kv_dim` / `spec.d_ff` 推出，qkv 的 `bias`
  走同一组偏移。
- 拆完直接交给 `load_llama_weights`——转置、tied 与键集校验仍只有一条路，
  不在这里重写。`fused` 可关掉其中一种，遇到未允许的融合名直接报错。

**边界**：
- 只认两种融合名；GPT-2 的 `c_attn`、Falcon 的 `query_key_value` 等不在这张
  表里，会落到"多出的键"报错，不会静默丢弃。
- 未融合张量原样返回（可能是输入数组的引用，调用方只读）。

**验证**：`tests.test_hf_fused` 6 tests OK：IR → HF → 手动融合 → 拆分 → 装回
新 store 的**逐位往返**、qkv bias 拆分、形状不符 / 关闭融合 / 未知融合名的
拒绝面、未融合张量直通。回归 `test_hf_fused + test_llama + test_hf_export +
test_weights + test_llama_lora` 142 tests OK，ruff 通过。

**顺带修正**：README 的"并行策略"一条把张量并行写成"仅前向、无反向通信"，
但 5.240 已经做了反向集合通信（`tests/test_tensor_parallel.py` 有反向 rank
用例）；同一条里的 FSDP 描述也改成"ZeRO-3 已覆盖核心闭环、缺 HSDP 混合分片组"。

## 采样 profiler：`SamplingProfiler`（2026-12-11）

**动机**：已有遥测是**事后**的（整图 wall、逐节点派发耗时），回答不了"慢的
那一步内部卡在哪个函数"；README 也把"无采样 profiler"列在生态缺口里，只有
把遥测导成 Chrome Trace 的离线路径。

**做法**（`runtime/profiler.py`）：
- 后台线程每 `interval` 秒用 `sys._current_frames()` 抓一次**目标线程**的栈，
  按叶子帧累计样本；`report(top)` 给 `(名字, 样本数, 占比)`，`stacks(top)`
  给完整调用链（`"a <- b <- c"`）。
- 采样而非插桩：不设 `sys.settrace`，不改变执行路径、不干扰生成器；1 ms 的
  采样开销对"训练一轮几秒"可忽略。
- `filter_prefix` 只看指定路径（如 `aetherflow/`），`max_depth` 限制栈深；
  支持 `with SamplingProfiler(...) as prof:`。

**边界**：
- 只抓一个线程（`start` 调用者）；多线程数据加载要分别抓。
- 按叶子帧聚合，不是火焰图；完整栈样本保留在 `stacks()`，要画图自行展开。
- `interval` 不要低于 0.5 ms，否则采样本身的开销会显著。

**验证**：`tests.test_profiler` 6 tests OK：忙循环能采到 `_busy`、占比合计为 1、
过滤后为空、完整栈、重复 `start` / 未 `start` 就 `stop` / 非法参数拒绝。回归
`test_profiler + test_telemetry + test_events + test_trace` 80 tests OK（3 skip），
ruff 通过。

## GGUF 三值量化：TQ1_0 / TQ2_0 解码（2026-12-11）

**动机**：GGUF 入口此前只认主流 ggml 块，TQ 系（BitNet b1.58 的 1.58 bit 格式）
与 IQ 系一起被显式拒绝。TQ 的块结构比 IQ 的格点码本小得多，先补这一档；IQ 需要
成体系的码本表，没有可靠来源时宁可不做。

**做法**（`gguf.py`）：
- 类型表加 `TQ1_0 (34, 256, 54)`、`TQ2_0 (35, 256, 66)`，块布局分别是
  `qs[48]+qh[4]+f16` 与 `qs[64]+f16`（导入期的 itemsize 断言自动核对）。
- `_dq_tq2_0`：2 bit 码 `w = d*(code-1)`；`_dq_tq1_0`：定点 base-3 的 trit
  `((byte*3^n mod 256)*3)>>8 - 1`，qs 的 48 字节先按 32 字节组、再按 16 字节组，
  qh 的 4 字节跟同一编码。
- 顺序照抄上游的 **digit-major**：字节 `m` 的 digit `l` 落在
  `128*(m//32)+32*l+(m%32)`，不是相邻位置。按直觉写成相邻位不会报错，只会把
  权重整体打乱——所以解码循环与上游逐行对应，测试也按这个索引手算期望。
- 另补 `IQ4_NL`（IQ 系里唯一小码本类型）：32 元素/块、16 项非线性码本
  `{-127,...,113}`，字节低半字节 → 元素 `j`、高半字节 → `j+16`；类型 id 20
  与块结构由 gguf 规范的 `enum ggml_type` 与 ggml 的 `kvalues_iq4nl` 核对得到。
  其余 IQ 系（IQ2_XXS 等）的码本表太大，没有可靠来源，继续显式拒绝。

**边界**：
- IQ 系（格点码本）仍拒绝；没有拿真实 BitNet / llama.cpp 产物做端到端对拍，
  只有块级逐元素手算。
- TQ1_0 的编码只在测试里用于造块，产品侧只读不写。

**验证**：`tests.test_gguf` 51 tests OK（新增 7 条）：TQ2_0 全正、TQ2_0
digit-major 混排、TQ1_0 全正（0xFF/253 的特判）、TQ1_0 digit-major 混排、块元数据、
IQ4_NL 码本两端、IQ4_NL nibble 顺序。回归 `test_gguf + test_hf_fused + test_llama +
test_weights` 162 tests OK，ruff 通过。

## 训练并行缺口核实：TP 反向与 ZeRO-3 对接（2026-12-11）

**TP 反向已具备**：`train/tensor_parallel.py` 的反向含列并行先 `all_reduce`、行
并行本地切的集合通信（DESIGN 5.240），`tests/test_tensor_parallel.py` 有
`_run_backward_ranks` 的多 rank 前向 + 反向 + 梯度汇总用例。README 的"仅前向、
无反向通信"是过时描述，本轮已改为"前向与反向的集合通信都有"。

**ZeRO-3 与 autograd 图对接已具备**：`Trainer(zero3=...)` 在每段前 `materialize`
只拼回该段参数、执行完 `release`，更新走 `zero3.step`（ReduceScatter 本分片）；
`tests/test_zero3_train.py` 的 6 条用例覆盖两 rank 与普通 Trainer 等价、每步只借
段参数、store 陈旧到 `sync_to_host`、累积 / 钩子、从分片续训一致。跨进程分片存档
由 `zero3.save_shard/load_shard` 与 `shard_io` 覆盖。

**仍缺**：HSDP 式"组内分片 + 组间复制"的混合分片组。`Zero3Rank` 只按全局
`world_size` 分片；子组分片需要一层组内 collective（`all_gather` /
`reduce_scatter` 的子集视图），主机中转目前没有子组抽象，设备侧也没有。这是
明确边界，本轮不做；要做的话先补"子组 collective"这个原语，再谈 HSDP。

**结论**：objective 第 3 项的核实完成，没有需要修的实现缺口；HSDP 记为边界。

## HSDP 参考实现：`GroupCollective` + `HybridShardRank`（2026-12-11）

**动机**：上一轮把 HSDP 记为边界——`Zero3Rank` 只认全局 `world_size`，"组内分片 +
组间复制"没有表达。补完它，"FSDP 等价物"从"缺"变成"有参考实现"。

**做法**：
- `GroupCollective(base, members, rank)`（`train/group_collective.py`）：组视图，
  对外暴露组内 `rank` / `world_size`，让 `Zero3Rank` 以为自己在跑更小的 world。
  组内 `all_gather` 用全局 `all_gather` 后取组成员段；`reduce_scatter` 用全局
  `all_reduce` 求和、乘 `group_size/global_world` 再取本段——乘这个系数是为了抵消
  `Zero3Rank.step` 的 mean 除法，最终得到的正是全局平均。
- `HybridShardRank(params, factory, rank, world_size, shard_size, collective)`
  （`train/hybrid_shard.py`）：按 `rank % shard_size` 分片、`rank // shard_size`
  分复制组，内部用 `Zero3Rank(shard_size)` 复用分片 / AllGather / ReduceScatter /
  存档；对外记录 `shard_id` / `replica_id` 并转发，`load_state` 校验
  `shard_size` / `world_size`。
- 存档沿用 `Zero3Rank.save_shard`：文件名由调用方带 `replica_id`（同 `shard_id`
  的副本内容相同）。

**边界**：
- 组视图用全局集合实现，**带宽按全局 world_size** 而不是组大小；要省这层带宽，
  得让传输层认识"组"。
- `base` 需要 `all_gather` 与 `all_reduce`（`LoopbackWorld` 的 collective、
  `NcclHostCollective` 可以；主机中转 `HostCollective` 没有 `all_gather`，不能
  直接当 base）。
- 没有真机多卡验证，4 rank 的等价性在 `LoopbackWorld` 上跑。

**验证**：`tests.test_hybrid_shard` 6 tests OK：组视图 `all_gather` 只取组员
（[0,2] 组拿到 [1,3]）、`reduce_scatter` 的全局平均口径手算对拍（3.0 / 203.0）、
4 rank（2 副本 × 2 分片）`materialize` 恢复完整参数、四份不同梯度一步更新等于
`params - lr*mean`、同 `shard_id` 的两个副本逐位一致、非法 world / shard / rank
与缺方法的拒绝面。回归 `test_hybrid_shard + test_zero3 + test_zero3_train +
test_zero + test_zero2 + test_sharded + test_shard_io` 154 tests OK（1 skip），
ruff 通过。

## Trainer 的主机模块钩子：`host_module`（2026-12-11）

**动机**：`ParallelMoE` 是主机侧模块，进不了 `Trainer` 的静态图自动微分，此前只能
单开 `MoEParallelTrainer`，训练循环的"累积 / 钩子 / 调度 / 优化器"要写两遍。给
`Trainer` 加一个 `host_module` 钩子，两类训练共用同一套编排。

**做法**（`train/loop.py`）：
- `Trainer(None, store, optimizer, host_module=module)`：`graph` 必须为 `None`；模块
  提供 `train_step(batch) -> (loss, grads)` 与 `parameters()`，名字与形状要和
  `store` 一致。
- `_init_host` 只接必要字段（store / optimizer / grad_hook / schedule / 累积），
  图相关字段置空；`step` 走 `_host_step`，复用 `_update`（累积 → 钩子 → 调度 →
  优化器），`step_async` / `run` 自动沿用。
- `MoEHostModule(moe)`：把 `ParallelMoE` 适配成同一协议（`{"x","y"}` / 元组
  batch、默认 MSE），单 rank 或调用方自己同步时可直接
  `Trainer(None, store, opt, host_module=MoEHostModule(moe))`；多 rank 的 router /
  副本同步仍用 `MoEParallelTrainer`。`models/moe.py` 的 devices>1 拒绝消息也改成
  指向这两个入口（图内仍拒绝，因为 IR 没有跨 rank 变长打包的节点）。
- 图相关能力（后端、设备态、AMP、ZeRO、分段、BN、分桶反向、`snapshot`）在 host
  模式不可用，显式拒绝；`sync_to_host` 是空操作。

**边界**：
- 模块自己完成前向 / 反向 / 损失；`Trainer` 不检查梯度名字与形状（`Optimizer`
  会查）。
- 多 rank 的 router / 副本同步不在 `Trainer` 里，专家并行仍用 `MoEParallelTrainer`。
- host 模式不支持 `snapshot`：参数本来就在主机侧，直接存档 `store` 与
  `optimizer.state_dict()`。

**验证**：`tests.test_host_module` 12 tests OK：单步与手算 SGD 逐参数一致、固定
batch 40 步损失减半、累积窗口未满不更新、`grad_hook` 返回 None 跳过、`schedule`
在更新前写 lr、`graph`/`host_module` 互斥、参数表不一致 / 缺方法 / `snapshot`
拒绝；`MoEHostModule` 另 3 条：与 `MoEParallelTrainer` 单步逐参数一致、
`Trainer(host_module=...)` 40 步损失减半、非 `ParallelMoE` 拒绝。图模式回归
`test_host_module + test_train + test_train_loop + test_train_combinations +
test_zero3_train` 159 tests OK，ruff 通过。

**环境备注**：远端 numpy 1.26.4 上 `test_amp.test_unscale_promotes_to_f32_before_dividing`
失败——0 维 `float32 / float` 在 1.26 里返回 float64（1 维返回 float32），是
`amp.py` 的预存在版本差异，与本轮改动无关，未修改产品代码。

## 设备侧集合通信面补齐 + 双 A800 真机验证（2026-12-12）

**动机**：`NcclDeviceCollective` 之前只有 `all_reduce`，设备态 ZeRO-3 / TP 反向 /
HSDP 缺 `all_gather` / `reduce_scatter` / `broadcast`。

**做法**（`train/zero.py`）：
- `NcclDeviceCollective` 加 `all_gather` / `reduce_scatter` / `broadcast`，模式与
  `all_reduce` 一致：设备数组原地进出、主机数组一次 H2D/D2H；`world_size == 1`
  走直通（不碰 NCCL / 设备）。
- `_as_device` 辅助：设备数组原样返回，主机数组上拷或按形状分配空缓冲。

**验证**：
- `tests.test_nccl` 44 tests OK（+4：world_size=1 的直通与 `op` 拒绝面）。
- **双 A800-SXM4-40GB 真机**（sm_80，driver 550.127，CUDA 12.4 +
  `nvidia-nccl-cu12` + cupy 14.2，两进程各占一卡）：
  `NcclDeviceCollective.from_env` 下四个集合全部与手算期望一致
  （all_reduce `[3,3,3,3]`、all_gather `[1,2]`、reduce_scatter `3`、broadcast `7`）。
- 用法注意：`from_env` 之后要先 `cp.cuda.Device(coll.device).use()` 再建数组，
  否则 rank1 的数组会分配在 device 0 上，NCCL 报 `cudaErrorIllegalAddress`——
  这是调用姿势，不是库的问题（最小实验已单独复现并排除）。

**边界**：P2P（`ncclSend/Recv`）、子组 `ncclCommSplit`、设备态反向重叠仍未做。

## 设备侧 P2P：ncclSend / ncclRecv（2026-12-12）

**动机**：专家并行的 dispatch 需要设备侧点对点；此前只有主机中转的 send/recv
模拟层，设备侧没有。

**做法**：
- `nccl._bind` 注册 `ncclSend/ncclRecv`，`NcclComm` 的 required 列表补上；
  `NcclComm.send/recv(buf, peer)`，peer 越界或等于自己都显式拒绝。
- `NcclDeviceCollective.send(array, dst=)` / `recv(array, src=, sync=True)`：
  设备数组原地、主机数组一次 H2D/D2H；`sync=False` 只登记不等待，供
  `with comm.group():` 内成对调用，组外再 `synchronize()`。
- 语义：P2P 调用必须成对（对端在同一组里发起 recv），否则 NCCL 挂起；文档写清。

**验证**：
- `tests.test_nccl` 45 tests OK（+1 条 world=1 的 send/recv 拒绝面；假库补
  `ncclSend/ncclRecv`，否则 `required` 检查会失败）。
- **双 A800 真机**：两进程各占一卡，`group()` 内 send+recv 交换——rank0 收到
  `[2,2,2,2]`、rank1 收到 `[1,1,1,1]`，与对端发送值一致。

**硬件备注**：这台 A800-SXM4 ×2 的 NVLink 全部 inActive（`nvidia-smi nvlink -s`），
`nvidia-smi topo -m` 显示两卡连接是 `PHB`（PCIe host bridge，Gen4 x16），所以
P2P 走的是 PCIe P2P，不是 NVLink。

## 子组通信：ncclCommSplit（2026-12-12）

**动机**：HSDP 的组视图在主机侧是"全局 all_gather 再取段"，带宽按全局；设备侧
需要真正的组内通信子。

**做法**：
- `nccl._bind` 注册 `ncclCommSplit`（`hasattr` 检查），`NcclComm.split(color, key)`
  用 `_from_handle` 造子 comm，rank / world_size 用 `ncclCommUserRank` /
  `ncclCommCount` 查回。
- `NcclDeviceCollective.split(color, key)` 返回子 collective；world=1 拒绝。

**验证**：
- `tests.test_nccl` 46 tests OK（+1 条 world=1 的 split 拒绝面）。
- 双 A800 真机：两 rank 各以 `color=rank` split，得到 1-rank 子组
  （`child.rank=0 / child.world_size=1`），子组 `all_reduce` 与本地值一致。
  **注意**：真正的分组数学（2+2 两组）需要 4 rank，双卡只能验证接口与
  1-rank 组；主机侧 `GroupCollective` 的 4 rank 分组语义已有测试覆盖。

**边界**：设备侧 HSDP（`Zero3Rank` + 子组 comm）还没有端到端接线；4+ rank 的
split 分组未真机验证。

## 设备侧 Zero3 端到端：`Zero3Rank` 接 NCCL（2026-12-12）

**动机**：`Zero3Rank` 之前只在 `LoopbackWorld` 上验证；设备侧 collective 补齐
后，要在真机 NCCL 上验证"分片 → all_gather → 反向 reduce_scatter → 更新"这条链。

**做法**：不改 `Zero3Rank`——`NcclDeviceCollective` 接受主机数组（内部一次
H2D/D2H），所以 `Zero3Rank(..., collective=coll)` 直接就能在真机跑；设备常驻
（零往返）优化留给后续。

**验证**：新增 `tests/test_nccl_zero3.py`（`skipUnless` NCCL + ≥2 卡）：两个
子进程各占一卡，`Zero3Rank` 的一步与"全局平均梯度"下的全参数 SGD 对拍一致，
`materialize` 拼回完整参数。**双 A800 真机通过**。

**边界**：通信走主机往返（H2D/D2H），不是设备常驻；HSDP 的 replica 组拆分
（`split`）还没接进 `Zero3Rank`。

## Zero3 设备常驻（2026-12-12）

**动机**：上一节的 `Zero3Rank + NcclDeviceCollective` 每次集合都要一次 H2D/D2H；
参数放显存后，集合与优化器都留在设备上。

**做法**（`train/zero3.py`）：
- 用 `_arrays.array_module` 选 `xp`（numpy / cupy / HIP 运行时），`__init__`
  校验全部参数在同一模块上；
- `_shards`、`materialize` 的 AllGather、`step` 的 ReduceScatter、
  `_checked_grads` 全部改用 `self._xp`；
- 存档仍走主机：`shard_state` 用 `to_host`（槽位也转主机）；
- 设备模式下 `load_state` 显式拒绝（槽位装载还没设备化），不静默混用。

**验证**：
- `tests.test_zero3` 23 tests OK（numpy 路径逐位不变）。
- `tests.test_nccl_zero3` 2 tests OK：`test_device_resident` 用
  `AF_ZERO3_DEVICE=1` 让子进程把参数放 cupy，双 A800 真机上一步 SGD 与主机
  期望一致；`test_two_ranks_match_global_mean` 走主机路径仍通过。

**边界**：设备常驻的存档 / 续训未做；HSDP 的 replica 组（`split`）没接进
`Zero3Rank`；设备态反向重叠仍缺。

## HSDP 设备侧：GroupCollective 支持设备数组（2026-12-12）

**动机**：`GroupCollective` 用 `np.asarray` 硬编码，设备参数过不去；HSDP 的组
视图在设备态用不了。

**做法**：`group_collective.py` 的 `all_gather` / `reduce_scatter` 改用
`_arrays.array_module` 选 `xp`，发送与接收缓冲不在同一模块时显式拒绝；
`all_reduce` 仍转发 `base`（组间平均本来就是全局的）。

**验证**：
- `tests.test_hybrid_shard` 6 tests OK（主机路径不变）。
- `tests.test_nccl_zero3` 3 tests OK：新增 `test_hsdp_device`
  （`AF_ZERO3_HSDP=1` + `AF_ZERO3_DEVICE=1`），双 A800 真机上
  `HybridShardRank(shard_size=world)` 的 materialize / step 与主机期望一致。

**边界**：HSDP 的带宽仍按全局（`GroupCollective` 是正确性优先的参考实现，
要省带宽得用 `ncclCommSplit` 的子组 comm）；4+ rank 的 2+2 分组未真机验证。

## HSDP 省带宽：split 子组 + 组间同步（2026-12-12）

**动机**：`GroupCollective` 的全局带宽是参考实现；HSDP 的目标是组内分片只走
组内带宽，组间复制再单独同步。

**做法**：
- `HybridShardRank` 检测 base 是否有 `split`：有就
  `collective.split(color=replica_id, key=shard_id)` 拆出组内子通信子喂
  `Zero3Rank`（带宽按组），没有就退回 `GroupCollective`。
- `Zero3Rank.step` 加 `before_update(local)` 回调（reduce_scatter 之后、优化器
  更新之前）；`HybridShardRank._sync_replicas` 用它跨复制组 `all_reduce` 每个
  分片并除以 `replica_size`，让优化器看到全局平均梯度。

**验证**：
- `tests.test_zero3` + `tests.test_hybrid_shard` 29 tests OK（主机路径不变）。
- `tests.test_nccl_zero3` 3 tests OK：`test_hsdp_device` 在双 A800 上走 split
  子组（此时 `replica_size=1`，组间同步是空操作），一步结果与主机期望一致。

**边界**：`replica_size > 1` 的组间同步代码已写，但双卡（shard=2 / replica=1）
无法真机验证；4+ rank 的 2+2 分组未验证。

**补**：`tests.test_nccl_zero3.test_hsdp_four_ranks` 已写 world=4 用例——
每卡 2 进程（`device=rank % 2`）、`HybridShardRank(shard_size=2)`，期望
"组内分片 + 组间平均"与全局平均梯度一致。它把 2+2 分组的 split 与组间同步
一起验掉，**待双 A800 真机跑**（2026-12-12 当天机器端口不可达，未执行）。

## Zero3 设备存档 / 续训闭环（2026-12-12）

**动机**：设备常驻模式之前 `load_state` 显式拒绝，存档与续训只能回主机。

**做法**：
- `_apply_state` 去掉设备拒绝，参数分片用 `self._xp.asarray` 装载；槽位由
  `Optimizer._prepare_state_dict` 按 `array_module` 转成设备数组（本来就支持）。
- 顺手修一个配套缺口：`shard_state()` 输出补 `layout: "elements"` 与 `plan`，
  否则 `load_state()` 认不出它是分片状态（`save_shard` 写的 npz 元数据一直有
  这两项，直接拿 `shard_state()` 的 dict 却没有）。

**验证**：
- `tests.test_zero3` + `tests.test_hybrid_shard` 29 tests OK。
- `tests.test_nccl_zero3` 4 tests OK：新增 `test_device_save_load`
  （`AF_ZERO3_DEVICE=1` + `AF_ZERO3_RESUME=1`），双 A800 上"存 → 走一步 →
  装回"后参数与存档前逐位一致。

**边界**：存档仍是 D2H 落盘（npz），没有设备直写；跨 world_size 续训仍走
`shard_io.resume_shard`。

## 设备态反向重叠（2026-12-12，真机未通）

**做法**：
- `Trainer.enable_bucket_overlap` 去掉设备态拒绝：`_prepare_device` 里对每桶
  反向图 capture（共享 bwd 输入缓冲），`_step_device_whole` 逐桶 replay，桶一
  算完就回调。
- `DistributedDataParallel(overlap=True)` 放开设备态：`_on_bucket_ready` 在
  设备态直接 `collective.all_reduce(value)`（NCCL 原地、异步提交），
  `_reduce_grads` 只补平均、不再重复归约；`bucket_bytes` 在设备态只用于分桶
  计划，不拼缓冲。

**验证**：
- 主机模拟（`_SimDeviceBackend` + 注册的 `_SimArray`）：设备态分桶与整图参数
  逐位一致、DDP 设备态 overlap 与整图一致。`tests.test_ddp` 44 tests OK。
- **真机（双 A800 + CUDA capture + NCCL）未通**：先试 `overlap=False` 的设备态
  DDP（既有的整图路径），在 `_reduce_device_grads` 的
  `collective.all_reduce(value, op="mean")` → `nccl.synchronize()` 处报
  `cudaErrorIllegalAddress`；rank0 同样无输出。这说明问题**不在本次的分桶改动**，
  而在"设备态 capture 的梯度缓冲 + NCCL 默认流"这条既有路径上（此前从未真机
  验证过）。已排除"没切设备"（脚本里已 `cp.cuda.Device(coll.device).use()`）。
  下一步：单进程 world=1 走 `_LocalComm` 复现不了；需要 world=2 且先确认
  `CudaBackend` 的梯度缓冲是 cupy 数组、其流与 `NcclComm._stream_ptr(None)` 的
  关系，再决定是显式传流还是把 capture/replay 固定到默认流。

**边界**：设备态 overlap 的主机模拟正确，**真机 CUDA 路径未验证**，不能据此
宣称"设备态重叠已可用"；而且真机失败点在既有设备态 DDP 路径上，先修那条。

## 主机态 DDP + NCCL 端到端（2026-12-12）

**动机**：设备态 DDP 的真机路径卡在既有 bug（见上节），先把"主机态 DDP +
真实 NCCL + 反向分桶重叠"这条基线钉住，保证多卡至少有一条真机可用的训练路径。

**验证**：新增 `tests/test_ddp_nccl.py`（`skipUnless` NCCL + 2 卡）与
`tests/_ddp_nccl_worker.py`：两子进程各占一卡，`NcclHostCollective` +
`DistributedDataParallel(overlap=True, bucket_bytes=128)` 跑两步，两 rank 的
参数逐位一致。**双 A800 真机通过**（两 rank 输出 `[-0.27078795, -0.00565807,
0.6387182]`）。

**边界**：主机态每次归约一次 H2D/D2H（`NcclHostCollective` 的语义，正确性
优先）；设备态 DDP 的 CUDA graph 缓冲 + NCCL 问题仍未修，所以"设备态 + 多卡"
目前不可用。

## 设备态 DDP + NCCL 的调研记录（2026-12-12）

网上调研到的同类问题：
- vLLM issue #46253：跨节点 CUDA graph capture 在 `capture_end` 报 illegal
  memory access，根因是 **NCCL 的 host-staged all-reduce 被捕获进 graph 分段**。
- PyTorch 论坛 199366：PyTorch cudagraph + NCCL all_reduce 直接失败。
- 结论：CUDA graph 与 NCCL 有已知兼容性坑——NCCL 集合调用不是"捕获安全"的
  kernel，被 capture 或与 capture 状态交错时会以 illegal address 暴露。

本项目的失败形态（2026-12-12 新证据）：**最小复现把问题从"NCCL 调用"挪到了
`CudaBackend.capture` 本身**。world=2、先 `NcclDeviceCollective.from_env()` 再
capture 一张无关小图（`add(x, x)`）：

- rank0（device 0）：capture 成功，replay 得到 `[2,2,2,2]`；
- rank1（device 1）：在 `backend.py:788 stream.synchronize()`（预热后）报
  `cudaErrorIllegalAddress`，连 `captured` 都没打印。

所以不是 NCCL allreduce 的问题，而是"**device 1 上的 CUDA graph capture**"
本身失败（rank0 成功）。此前所有针对 NCCL 的规避（复制缓冲、capture 后同步）
无效，原因就是它们打错了目标。下一步要查 `CudaBackend.capture` 里 Arena 分配器
是否绑定在"创建时的设备"（如果 `CudaBackend` 在 device 0 上构造、capture 在
device 1 上跑，arena 的中间缓冲会落在 device 0，预热 kernel 在 device 1 上读
就会 illegal）。查法：在 `capture` 前打印 `cp.cuda.Device().id` 与 Arena 的
分配设备，或在 rank1 上单独 capture 一张图（不建 NCCL）确认是否仍崩。

**2026-12-12 追加（关键）**：
- 单进程 `cp.cuda.Device(1).use()` + `CudaBackend.capture` 崩，确认与 NCCL 无关；
- **纯 cupy 在 device 1 上 `begin_capture/end_capture` 正常**（`[0,0,0,0]`），
  所以是项目代码的 device 绑定问题，不是 cupy/驱动。
- 下一步：查 `CudaBackend` 的 `Arena`（`memory.py` 的 `_alloc` 用哪个设备分配）、
  `_resident` 与 `_op_constant` 缓存是否在 device 0 上创建后被 device 1 的
  capture 复用。修法大概率是"capture 前把与设备相关的缓存清掉，或按设备键"。**设备态在非 0 设备上不可用，是"设备态多卡"的真正根因；修好它之前，
设备态 overlap 的真机验证没有意义。**

**2026-12-12 最终定位（关键差异）**：
同一进程、device 1 上，**先 `backend.execute(graph, ...)` 跑一次逐节点执行，
再 `backend.capture(...)` → capture 成功**（`[2,2,2,2]`）。而直接 capture 会在
`backend.py:788 stream.synchronize()` 崩。

所以不是设备绑定/缓存键，而是"**capture 的预热是这条非阻塞流上的首次
kernel 执行**"：kernel 编译加载、cuBLAS workspace、常量 H2D 这些冷启动动作
在捕获流上第一次跑时非法；先在默认流上跑一次（`execute`）就没事。

修法候选（都未实施/未验证）：
1. 把 `capture` 里的预热 `run_device` 从 `with stream:` 挪到默认流，再让捕获流
   等一个事件；
2. 或在 `capture` 开头先做一次"默认流冷启动"（与 `execute` 等价的一轮）；
3. 或按设备键缓存已完成的冷启动状态，多卡时每个设备各自冷启动一次。

**设备态在非 0 设备上依然不可用**；主机态多卡已由 `test_ddp_nccl` /
`test_nccl_zero3` 覆盖。

**修法尝试与失败（2026-12-12，均已回滚）**：
1. 把 capture 的预热从捕获流挪到默认流 → 仍崩（不是"流"本身）；
2. 在 `capture` 开头先调一次 `self.execute(graph, sample_inputs)` 做冷启动 →
   崩点提前到 `execute` 里的 `to_host`（`device_backend.py:802` 的
   `cupy.asnumpy`，D2H）。也就是说"外部先 execute 再 capture"能成功，但
   "capture 内部先 execute"不等价——两者之间还差某个设备上下文状态（可能是
   `to_host` 对设备 1 的绑定，或 `CudaBackend` 构造期在默认设备上的残留）。

下一步建议：不从 capture 内部打补丁，而是**在 Trainer 设备态进入 capture 前，
显式用同一 backend 在目标设备上跑一次 `execute`**（与用户实验等价），并把这个
"冷启动一次"写成设备态训练的前置条件；同时查 `device_backend.to_host` 是否按
`self.cp.cuda.Device()` 当前设备做 D2H。

**2026-12-12 第二层问题**：按上面建议在 `_prepare_device` 的 capture 前加了一轮
`backend.execute` 冷启动（改动已回滚），capture 确实过了，但崩点前移到
`_reduce_device_grads` 的 `collective.all_reduce`——即 **capture 之后的 NCCL
设备数组 allreduce** 仍然 illegal。两条独立的坑：
1. 非 0 设备的 capture 冷启动（先 execute 一次可绕过）；
2. capture/replay 的**非阻塞流**与 NCCL 的默认流之间没有事件同步：replay 在
   `CudaGraphPlan.stream` 上启动，NCCL 在 stream 0 上读写同一批梯度缓冲。

第 2 条的修法：在 `_bwd_plan.run_device` 之后、归约之前，让默认流等捕获流的
事件；或者给 `NcclComm.all_reduce` 显式传 replay 的流（`stream=plan.stream.ptr`）。
两条都未实施/未验证——设备态多卡目前仍不可用，主机态多卡可用且有测试。

**2026-12-12 compute-sanitizer 证据（关键）**：单进程 device 1 直接 capture，
`compute-sanitizer --tool memcheck` 报：

```
Invalid __global__ read of size 4 bytes
    at ew_bin+0x480
    Address 0x7fcc28a00000 is out of bounds
    and is 6,488,064 bytes before the nearest allocation
```

`ew_bin` 是逐元素二元 kernel（`add`）。**输入指针指向了比最近分配低 6.4 MB 的
地址**——不是竞争、不是 NCCL，是 **kernel 的输入/输出指针算错了**。`execute`
（默认分配器）在同设备上正常，只有 `capture`（`set_allocator(Arena)` + 捕获流）
出错，所以嫌疑集中在：
1. `_prepare_plan` / `_shared_view` 的指针偏移计算；
2. `Arena._take` 返回的地址与 `cupy.cuda.MemoryPointer` 的视图；
3. `_functions` 缓存的 module 按设备键问题（若 module 在 device 0 编译、device 1
   launch，参数列表可能错位——但 sanitizer 显示的是越界读而非非法指令）。

下一步就在 `ew_bin` 的 launch 处打印输入指针与 `buffers` 里对应数组的 `.data.ptr`，
看两者是否一致；若不一致，就能直接定位到 `_shared_view`/`Arena` 的地址计算。

**2026-12-12 launch 点定位**：`ew_bin` 的调用在
`backends/device_elementwise.py:614`（`_binary_kernel`）：`lhs/rhs/out` 都是
cupy 数组，`kernel((grid,), (block,), (lhs, rhs, out, np.int64(n)))`，cupy 的
`Function.__call__` 取各自的 `.data.ptr`。其中 `out = cp.empty_like(tensor)`
在**arena 分配器**下分配（capture 期间），`lhs/rhs` 是 shared 缓冲（默认分配器）。
sanitizer 显示**读**越界（不是写），所以嫌疑在 `lhs/rhs` 的指针，而不是 arena
的 `out`。下一步：在 614 行前打印 `lhs.data.ptr/rhs.data.ptr/out.data.ptr` 与
`self._arena` 的 chunk 地址，跑 device 1 的 capture 对比。这需要临时改
`device_elementwise.py`（跑完回滚）。

**2026-12-12 指针实测（结论）**：device 1 上打印出
`lhs=rhs=<shared ptr>`、`out=<arena 区的 ptr>`、`n=4`，**三个指针都有效且
符合预期**，但 kernel 仍 illegal。结合"纯 cupy capture 正常、execute 正常、
只有 capture 的预热崩"，剩余嫌疑收敛到 **kernel module 的设备绑定**：
`CudaBackend._functions` / `_modules` 的缓存键（`backend.py:639-645`）不含
设备 id，而 `cupy.cuda.function.Module` 绑定的是**加载时的设备**。一旦同一
进程先在任何 device 用过同一 kernel（例如 import 期或另一个 rank 的构造），
device 1 上就会拿到 device 0 的 module——参数布局按 device 0 的 module 走，
表现正是"指针有效却读越界"。

**下一步修法**：把 kernel 缓存键加上 `cp.cuda.Device().id`，或给 `_load_module`
显式绑定当前设备（`with cp.cuda.Device():`）。这是低风险改动，做完用
device 1 的 capture 最小脚本验证，再跑双 A800 的设备态 DDP。

**2026-12-12 再试（默认分配器预热，已回滚）**：把预热改成"默认分配器 + 默认流"
（与 `execute` 完全一致）、捕获轮才换 arena。结果**仍崩在预热的
`stream.synchronize`（backend.py:783）**。也就是说 `CudaBackend.capture` 里的
预热 `run_device` 与外部 `execute` 并不等价：外部 execute 正常、capture 里的
run_device 崩，而两者的分配器与流已相同。剩余差异只有 `run_device` 自己的
`_prepare_plan` / `_tiered` / `_resident` 状态。下一步应直接对 `run_device` 的
`_prepare_plan` 输出（计划里的指针/绑定）在 device 1 上做打印对照，而不是再改
预热位置。**设备态多卡仍不可用；所有尝试均已回滚，仓库保持干净。**

## 4-rank 2+2 分组：真机验证（2026-12-12）

**做法**：
- `tests._nccl_zero3_worker` 加 `AF_ZERO3_RANKS4=1`：每卡 2 进程
  （`device=rank % 2`），`HybridShardRank(shard_size=2, world_size=4)`。
- 修正 `_sync_replicas` 的系数：全局 `all_reduce` 会把**每个复制组里的每一份**
  都加起来，而组内 ReduceScatter 已经得到组内平均，所以最后除以的是**全局
  world**（`replica_size × shard_size`），不是 `replica_size`；第一版按
  replica 除，结果整体大 2 倍（梯度 5 而不是 2.5）。
- `Zero3Rank.step` 的 `before_update` 回调现在可以返回新 dict 替换 `local`，
  不依赖数组的原地 `/=语义（诊断时发现切片赋值对 `local` 里的引用不生效）。

**验证**：
- `tests.test_nccl_zero3` 5 tests OK：`test_hsdp_four_ranks` 在双 A800 上
  4 进程、2+2 分组，一步 SGD 与全局平均梯度 `(1+2+3+4)/4` 一致。
- NCCL 2.32 默认禁止多 rank 共用同一 GPU，跑 4 进程必须
  `NCCL_MULTI_RANK_GPU_ENABLE=1`；否则 `ncclCommInitRank` 报 invalid usage。
- 主机回归 `test_zero3 + test_hybrid_shard` 29 OK。

**边界**：每卡 2 进程是共享 GPU 的验证形态（没有 MPS，性能不具参考性）；
真实部署仍是每卡 1 进程。

## NCCL 带宽基准（2026-12-12）

双 A800（PCIe Gen4 x16、无 NVLink）两进程各占一卡，`benchmarks/nccl_bench.py`：

- all_reduce：4 MB/rank 18.1 GB/s → 64 MB 21.4 GB/s
- all_gather：18.8 → 21.8 GB/s
- reduce_scatter：15.3 → 20.2 GB/s
- P2P send+recv：5.5 → 10.8 GB/s

口径与复现命令写进 BENCHMARKS 第 11 节。P2P 低于集合是 PCIe host bridge
（`topo -m` = `PHB`）的预期结果，不是实现问题。

## GGUF 写入：`GGUFWriter` / `write_gguf`（2026-12-11）

**动机**：GGUF 入口此前只读不写，导出侧只能存 HF 目录。补上写入后，
"训练/转换 → GGUF"这条链路在纯 numpy 下闭环。

**做法**（`gguf.py`）：
- `GGUFWriter(alignment=32, version=3)` + `add_metadata` / `add_tensor` /
  `tobytes` / `write`；便捷函数 `write_gguf(path, tensors, metadata)`，
  tensors 的值可以是数组或 `(数组, quantize)`。
- 类型：F32 / F16 无损；Q8_0（`d=amax/127`、码点 round 夹 ±127）与 Q4_0
  （`d=amax/7`、`round(x/d)+8`，前 16 个码点放低半字节、后 16 个放高半字节）
  量化编码；Q6_K（16 个 16 元素子块各一个 int8 缩放 + 一个 f16 全局 d，码点
  `round(x/(d·sc)) + 32`，布局与解码器逐字节对应）；Q4_K（8 个 32 元素子块各
  一个 6 bit 缩放与最小值，`span = amax + |amin|` 决定 `d`，12 字节 scales 是
  `_k4_scale_min` 的逆）；Q5_K（Q4_K 的块结构 + 一位 `qh`，码点 0..31，组内
  low/high 是**交错**排版，与 Q4_K 的前后分段不同）；Q2_K（16 个 16 元素子块，
  4 bit 缩放 + 4 bit 最小值，2 bit 码）；Q3_K（3 bit 有符号码 -4..3 + `hmask`，
  6 bit 缩放按"正侧 /3、负侧 /4"取步长，12 字节 scales 是 `_q3_scales` 的逆）；
  TQ1_0 / TQ2_0（三值，`d = max|x|`，digit-major 编码；TQ1_0 的 qs/qh 用定点
  base-3 打包，与解码器的 `ceil(q·256/243)` 互逆）；IQ4_NL（16 项非线性码本，
  `d = max|x|/127`，每个元素取最近码本项，字节低半字节放前 16 个元素）；
  Q5_0 / Q5_1 / Q8_1（Q5_0 是 `(q-16)*d`、Q5_1 是 `q*d+m`，`qh` 的 uint32
  bit `j` 是元素 `j` 的第 5 位；Q8_1 与 Q8_0 同码点，`s` 写 0）；Q8_K（f32
  缩放 + int8 码点，`bsums` 填每 16 个码点的和）。
- 元数据：bool / u32 / i32 / f32 / string / string 数组 / int 数组；dims 按
  ggml 的 `ne[0]` 序（numpy shape 反转）；数据区与每个张量 offset 按
  alignment 对齐。

**边界**：
- IQ 系除 IQ4_NL 外的**编码器**没写：要成体系的码本表，没有可靠来源不做。
- 只写 v2 / v3，不写 v1。
- 没有和 llama.cpp 的 `gguf` 工具对拍，只有自己读回。

**顺带修正**：`_dq_q5_0` 之前少了 ggml 的 `-16` 偏移（解出的值整体大 `16·d`），
已改为 `(q-16)·d`；`test_q5_0_high_bits` 的期望同步改成 `0 / -16`。

**验证**：`tests.test_gguf_write` 28 tests OK：F32/F16 逐位往返、元数据类型
往返、Q8_0/Q4_0/Q6_K/Q4_K/Q5_K/Q2_K/Q3_K/TQ1_0/TQ2_0/IQ4_NL/Q5_0/Q5_1/Q8_1/
Q8_K 的误差上界、各量化类型的全零块、多维形状、alignment=64、非法类型 /
维度 / 块大小 / 重复名 / 坏 alignment 的拒绝面。回归 `test_gguf +
test_gguf_write + test_weights` 154 tests OK，ruff 通过。

## 专家权重迁移：`migrate_experts`（2026-12-11）

**动机**：`placement` / `replicas` 决定持有者，但训练中途换布局时权重不会自己
搬过去。补上搬迁这一步，专家并行就从"布局是静态的"走到"布局可以改"。

**做法**（`train/expert_migrate.py`）：
- `migrate_experts(collective, local, spec, placement, rank=, world_size=)`：对每个
  持有者变化的专家跑一次 `all_to_all`——源 rank 把 `w1/b1/w2/b2` 拍平放进
  "发往目标 rank"的段，目标拼回四件套；持有者不变的专家直接保留。
- 所有 rank 按专家 id 顺序参与（不迁移的专家跳过），调用序列一致，不需要协商。
- **只搬权重、不改 `spec`**：调用方用 `dataclasses.replace(spec, placement=new)`
  构造新布局，再拿返回的权重继续。
- `migrate_replicated(collective, local, spec, replicas, ...)`：复制布局的增删
  副本。对每个专家取旧持有者里最小的 rank 做源，一次 `all_to_all` 把权重播到
  新集合的每一段；旧集合与新集合相同的专家直接保留。

**边界**：
- 仍没有"迁移期间的路由热切换"：调用方应在一步的边界完成迁移，再切 `spec`。
- 复制布局的迁移不处理"权重不同步的副本"：跑在已经同步的副本之间。

**验证**：`tests.test_expert_parallel` 35 tests OK（+4 迁移）：两 rank 把专家 0
从 rank0 迁到 rank1、权重逐位一致、rank0 迁空后仍能参与 dispatch 并与
`dense_moe` 对拍、replicas 拒绝；复制布局从 `((0,),(1,))` 迁到 `((0,1),(0,))`
（专家 0 增副本、专家 1 换 rank）后 dispatch 与 `dense_moe` 对拍。回归
`test_expert_parallel + test_moe_parallel + test_moe_trainer + test_host_module`
65 tests OK，ruff 通过。






