# AetherFlow

统一深度学习基础设施：**一套语义 IR + 一份参考语义 + 可插拔硬件后端**。

同一张图、同一份权重，换一个后端插件就从 NVIDIA 跑到 AMD（以及将来的其它硬件），
数值对齐由一套跨后端一致性套件判定；支持不了的地方**明确失败**，不静默降级。

当前版本 `v0.2.0`（API 主版本 `1`）：语义 IR、参考执行器、自动微分、训练与推理闭环、
CUDA / HIP 两个真机后端、插件契约与一致性套件均已交付；本版新增 LLM 训练主线
（Llama / Qwen2 结构、从零预训练、全参 SFT、LoRA）与三后端一致性表。规范只有一份，
全部历史与实验结论在 [DESIGN.md](DESIGN.md)；发布说明、环境要求与已知限制在 [REMIND.md](REMIND.md)；
十分钟上手看 [QUICKSTART.md](QUICKSTART.md)，数字与口径看 [BENCHMARKS.md](BENCHMARKS.md)，
参与方式看 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 1. 设计约束

1. **前端与后端之间只有一份契约——IR。** 后端不得读取前端对象；新增硬件只写插件，
   不改 IR / verifier / 前端 / 优化。
2. **每个算子都有一份不依赖加速库的参考语义。** 它是跨后端对齐的唯一真值。
3. **每个节点带可移植性标注。** 跨后端共享的优化路径只允许 `PORTABLE` 节点。
4. **不静默降级。** 能力声明没覆盖到的形状 / 精度 / 算子，构图或执行期显式报错。

## 2. 分层

```
前端            torch.export 子集 / EagerGraph 构图糖 / 动态执行（按形状建图、声明动态轴后一次构图多次重放）
                ↓
高层语义 IR     TensorType（含符号维）/ verifier / JSON 序列化 + 版本治理 + 迁移
                ↓
中层优化 IR     DCE / CSE / 交换律 CSE / simplify / 常量折叠 / 3 条融合 / 逐元素链
                ↓
下层内核        L2 语法级 IR（表达式 + 语句 + C 打印器 + 方言）→ NVRTC / hipRTC
                ↓
后端插件        参考（numpy 语义，唯一真值）/ CUDA / HIP
                库复用：cuBLAS、cuSPARSE、cuFFT、hipBLAS（cuDNN / MIOpen 作对照物）
```

插件契约：必需面 `capabilities` + `execute`；可选契约 `device` / `device_manager` /
`codegen` / `tuning` / `memory` / `stream` / `allocator`。第三方包可用 pip entry point
（组 `aetherflow.backends`）注册，装包即被发现。

## 3. 快速开始

```bash
pip install aetherflow-ai              # 运行期只依赖 numpy；导入名仍是 aetherflow
pip install "aetherflow-ai[cuda]"      # 需要 NVIDIA 后端时（cupy）
pip install "aetherflow-ai[frontend]"  # 需要 torch.export 前端时
```

分发名与导入名不同：PyPI 上的 `aetherflow` 已被另一个无关项目占用，本项目发布为
`aetherflow-ai`，`import aetherflow` 不变。从源码开发用 `pip install -e .`，
再跑 `python demo_transformer_block.py`。

首次用到某个算子时会现场编译内核（NVRTC / hipRTC），产物按「源码 + 编译选项 +
架构 + 工具链版本」落盘到 `~/.cache/aetherflow/kernels`（Windows 在
`%LOCALAPPDATA%\aetherflow\kernels`），之后的进程直接命中缓存；目录可用
`AETHERFLOW_KERNEL_CACHE_DIR` 改写，`AETHERFLOW_KERNEL_CACHE=0` 关闭。缓存只负责
加速，损坏或不可写时自动退回现场编译。

```python
import numpy as np
from aetherflow import Graph, ReferenceBackend, f32, verify

g = Graph("add")
x = g.input("x", f32[2, 3])
y = g.input("y", f32[2, 3])
g.output(g.add(x, y), "sum")

assert not verify(g)                       # verifier 无 issue
out = ReferenceBackend().execute(g, {
    "x": np.ones((2, 3), dtype=np.float32),
    "y": np.full((2, 3), 2.0, dtype=np.float32),
})["sum"]
```

换后端只改装配：`get_backend()` 自动挑可用后端，或 `AETHERFLOW_BACKEND=hip` 显式指定；
图与权重不用改一行。

### 训练与推理

```python
from aetherflow.train import Trainer, DistributedDataParallel, PipelineTrainer
from aetherflow.models import BlockSpec, build_transformer_block, build_mamba_model, build_snn
from aetherflow.models.lm import LMRunner, ServingEngine
from aetherflow.serve import OpenAIService, serve
```

推理服务：`serve(OpenAIService(ServingEngine(backend, params, spec, capacity=4)))`
即得到 OpenAI 兼容的 `/v1/completions` / `/v1/chat/completions`（含 SSE 流式）；
分词与模板默认取 `ByteTokenizer` / `ChatTemplate`，也可注入
`BpeTokenizer.from_pretrained("Qwen2.5-0.5B/")`（读 `tokenizer_config` 的
eos / pad 与 `chat_template`，Qwen2.5 的 `Split` 预分词已支持）、
`WordPieceTokenizer.from_file("vocab.txt")`（BERT 系）或
`UnigramTokenizer.from_file("tokenizer.json")`（T5 系）与外部权重对齐词表。
`api_key="sk-..."` 打开 Bearer 认证（`/healthz` 免认证），
`rate_limit=60, rate_window=60.0` 打开滑动窗口限流（超限 429 + `Retry-After`）。
`stop` 参与调度：命中后取消该请求、腾出槽位，流式会压住可能是 stop 开头的尾部。

支持的可训练构件：MLP、CNN（conv / 转置卷积 / 分组 / depthwise / 池化 / BN）、
RNN（RNN / LSTM / GRU）、多层 Transformer、Mamba block（`scan_linear`）、多层 SNN
（LIF + 替代梯度 + 稀疏事件）、**Llama / Qwen2 系 decoder-only LLM**
（`build_llama` + `LlamaSpec`，含 GQA、RoPE、qkv bias，以及 linear / dynamic /
yarn / llama3 四种长上下文 RoPE 缩放与 HF 导出写回，DESIGN 5.370；
**不做 context parallel**——缺 all-to-all / P2P、IR 里的跨卡 online softmax
累积状态与反向环，理由与将来路线见 5.373；
`LlamaSpec.qwen2_5_0_5b()`
是 Qwen2.5-0.5B 的官方超参，参数名与 HF `state_dict` 同名，DESIGN 5.358）。

优化器提供 `SGD`（动量 / Nesterov）、`Adam` 与 `AdamW`：`Adam` 的
`weight_decay` 是 L2（加进梯度），`AdamW` 是解耦衰减（先
`p *= 1 - lr * weight_decay` 再走零衰减的 Adam），两者存档带 `decoupled`
标记、不能互载，避免静默得到不同的训练轨迹（变更记录见 `REMIND.md` 5.54）。

四个可直接跑的 LLM 示例：`examples/llm/pretrain.py`（字节级从零预训练，
tiny 200 步 loss 5.44 → 2.88，`--save` 存档可接 SFT）、`examples/llm/forward.py`
（默认随机初始化，`--weights DIR` 读真实 Qwen2.5-0.5B 权重）、
`examples/llm/sft.py`（全参 SFT，`mask` 只让回答段算 loss；tiny 20 步回答段
5.93 → 2.82）与 `examples/llm/lora.py`（冻结基座，只训低秩 adapter；tiny
20 步回答段 5.93 → 4.72，训练后逐个基座参数逐位比较不变）。真实权重在 HF、
参考后端、CUDA 后端三路对拍到 1e-4；同结构 0.5B / 15 万词表在 V100 上从零
训练 60 步，loss 11.84 → 7.98，每步 0.20 s；同一份真实权重做 20 步 SFT，
回答段 loss 3.60 → 0.40；再挂 rank8、q/v 的 LoRA（0.09% 可训练）20 步，
回答段 3.47 → 1.03，291 个基座参数一位都没动（DESIGN 5.359 / 5.360 / 5.361）。

### 训练数据与监控

token 流留在文件里，训练时按块 mmap 读取；多篇文档用 eos 拼接后按 `seq + 1` 切块，
不产生 padding（DESIGN 5.367）：

```python
from aetherflow.train import PackedTokenDataset, TrainingMonitor, open_token_stream

tokens = open_token_stream("corpus.u16")            # 也读 .npy；裸 .bin 必须显式 dtype
dataset = PackedTokenDataset(tokens, seq=128, batch=4,
                             vocab_size=151936, shuffle=True, seed=0)
monitor = TrainingMonitor(tokens_per_step=4 * 128, total_steps=1000,
                          log_every=10, path="train.jsonl")
losses = trainer.run(dataset, epochs=1, on_step=monitor)   # 每 10 步一行
```

离线打包走 `write_packed_stream("corpus.u16", documents, seq=128, eos_id=151643)`
（临时文件 + `os.replace` 原子替换；dtype 装不下最大 token 时报错，不回绕）。
续训把 `dataset.state_dict()` 与权重一起存，换配置或换并行度恢复会被拒绝。
DDP 下每个 rank 用 `dataset.shard(rank, world_size)`：同一轮的批号互不重叠、
并集恰好是整轮。洗牌按 `seed + epoch` 重新置换，中途恢复逐位续上。

### 装外部权重

```python
from aetherflow import load_safetensors, load_safetensors_dir, load_into_store

tensors = load_safetensors("model.safetensors")     # 分片目录用 load_safetensors_dir("ckpt/")
unused = load_into_store(
    params, tensors,
    mapping={"w_q": "model.layers.0.self_attn.q_proj.weight"},
    transpose=["w_q"],                              # PyTorch nn.Linear 是 (out, in)
)
```

名字与布局都不猜：没写进 `mapping` 的参数按同名取，需要转置的必须列进 `transpose`。
装填先全量校验再原地写，一个参数对不上就整体不动（DESIGN 5.313）。

GGUF（llama.cpp 系）走单独入口，量化块在 `tensor()` 里按块解成 float32：

```python
from aetherflow import read_gguf

with read_gguf("model-Q4_K_M.gguf") as f:       # v2/v3，mmap 打开，按需解码
    arch = f.metadata["general.architecture"]
    w = f.tensor("blk.0.attn_q.weight")         # Q4_K / Q6_K 等解成 float32
```

支持 F32 / F16 / BF16 / F64、四种整数，以及 Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 /
Q8_1 / Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_K，三值的 TQ1_0 / TQ2_0
（BitNet b1.58 的 1.58 bit 格式，按上游 digit-major 位序解码），以及 IQ4_NL
（16 项非线性码本）；其余 IQ 系（大码本）与 v1 头显式拒绝（DESIGN 5.348）。

### 导出成 HF 目录

```python
from aetherflow.models import LlamaSpec, load_llama_weights, save_pretrained

spec = LlamaSpec.from_hf_config(config, seq=128, qkv_bias=True)
load_llama_weights(spec, params, tensors)
save_pretrained(spec, params, "out/", tokenizer_dir="Qwen2.5-0.5B/")
```

`out/` 下是 `config.json` + `model.safetensors` + tokenizer 文件，
`AutoModelForCausalLM.from_pretrained("out/")` 直接可读。2D 投影按加载时同一张
转置表转回 `(out, in)`；`lm_head` 与 `embed_tokens` 逐位相同时按 tied 导出（文件里
不带 `lm_head.weight`）；`config.json` 的 `attention_bias` / `tie_word_embeddings`
与写出的张量交叉校验。`lora=` 在导出副本上合并增量、不动参数容器；要把 adapter
并入基座存档用 `merge_lora_inplace`（原地改、`lora_b` 清零、可重复调用）。V100 上
Qwen2.5-0.5B 的 290 个张量与官方文件逐位相同，`from_pretrained` 无缺键/多键，
logits 最大绝对差 8.96e-5（DESIGN 5.366）。

### 装外部词表

```python
from aetherflow.models import BpeTokenizer, UnigramTokenizer, WordPieceTokenizer

# eos / pad / chat_template 取自 tokenizer_config.json（也接受 {"content": ...} 写法）
tok = BpeTokenizer.from_pretrained("Qwen2.5-0.5B/")
ids = tok.encode("你好，world")
assert tok.decode(ids) == "你好，world"
prompt = tok.apply_chat_template([("user", "你好")])   # ChatML，末尾补 assistant 前缀
spec = tok.spec(d_model=768, steps=8)            # 与这份词表对齐的 LMSpec

bert = WordPieceTokenizer.from_file("vocab.txt")  # BERT 系：行号即 id，eos 从 [SEP] 推断
assert bert.decode(bert.encode("hello world")) == "hello world"

t5 = UnigramTokenizer.from_file("tokenizer.json")  # T5 系：Viterbi + Metaspace + 字符映射
assert t5.decode(t5.encode("hello world")) == "hello world"
```

`BpeTokenizer` 承接 ByteLevel BPE 谱系，以及 `Sequence[Split, ByteLevel]` 的形态
（Qwen2 / Qwen2.5 与 Llama-3 的 `tokenizer.json`）：`Split.pattern` 按白名单映射到
参数化扫描器（任意非换行前缀、数字逐片或 1～3 位、缩略语大小写、标点后吞换行），
表外的 pattern 显式报错并回显原文。`post_processor` 只接受 ByteLevel，会插
BOS / EOS 的 `TemplateProcessing` 与 `added token` 的 `single_word` 显式拒绝；
`apply_chat_template` 只渲染 ChatML，其它 Jinja 模板显式拒绝。`WordPieceTokenizer`
承接 BERT 系的 `vocab.txt`（也可读 `tokenizer.json` 里 `model.type == "WordPiece"`
的形态）；`UnigramTokenizer` 承接 `model.type == "Unigram"`（Viterbi 切分、
`byte_fallback`、`Metaspace` 预分词与 SentencePiece 的 `precompiled_charsmap`）。
SentencePiece 的 `.model` 二进制与其他自定义组件都会显式报错——忽略它们的切分
规则等于换一份分词器，产出的 id 每个都合法但不是训练时那串
（DESIGN 5.314 / 5.345 / 5.347 / 5.363）。

### 自检

```bash
python -m unittest discover -s tests -t .   # 本地必须用 Python 3.14（3.10 的 torch 会被兼容矩阵拦下）
python verify_cuda.py                       # 有 NVIDIA 卡时验证 CUDA 后端
python -m benchmarks.run --backend ref      # 性能基准（另有 hip / cuda）
python -m benchmarks.framework_compare --device cuda   # 与 torch eager / compile 的同机对照（单算子 + 整图）
```

当前基线：**3984 个用例**，本地 495 跳过（Python 3.14 + torch 2.13）全绿；
V100 真机 3683 个用例 / 81 跳过 / OK；WSL HIP（RX 7650 GRE）3659 个用例 / 468 跳过 /
OK。后两个数取自更早一轮，之后的数据管道、内核缓存与弹性容错用例未在真机上复跑
（RoPE 缩放在 V100 + transformers 4.46.3 上做过专项对拍，worst rel 2.2e-7；
fp8 QAT 的 conformance 与 QAT 小图前向 / 反向也在 V100 上对拍过，DESIGN 5.371）。

跨卡一致性（`run_conformance`，196 个用例 / 127 个算子）：

| 后端 | 真机 | 结果 | 覆盖算子 |
|---|---|---|---|
| 参考 | 本机 CPU（numpy） | 196 executed / 0 refused / 0 failed | 127 |
| CUDA | Tesla V100-SXM2-32GB（sm_70） | 193 / 3 / 0 | 126（FFT 走 cuFFT） |
| HIP | RX 7650 GRE（gfx1100 / ROCm 7.2） | 182 / 10 / 0 | 121（未复测：RoPE 与 fp8 QAT 用例尚未在 HIP 上跑） |

`refused` 是后端能力声明里**没有**的形态，按契约拒绝而不是静默降级：CUDA 的 3 条是
`sort` 两个方向与 f64 的 `relu`；HIP 的 10 条再加 FFT 的 7 条（没有 rocFFT 绑定）。
上表是 2026-11 那一轮的实测结果；5.54 起 `sort` 已有设备内核（bitonic），
5.55 的 `argsort` 复用同一网络（值与索引一起交换，稳定）——下次真机复测时
这 3 条应转为 executed。

## 4. 第一代版本的能力面

| 面 | 已交付 |
|---|---|
| 权重入口 | `safetensors` 读取（自解析，运行期仍只依赖 numpy）：按需取单张量、分片目录合并、bf16 无损展宽为 f32、fp8（e4m3 / e5m2）按位模式解码成 f32 载体（5.318）；`load_into_store` 把外部张量装进参数容器（名字映射 / PyTorch `nn.Linear` 布局转置 / 有损 dtype 需显式同意，先全量校验再原地写，失败不留半装状态，DESIGN 5.313）；`load_quantized_linear` / `QuantizedWeight` 读量化权重（int8 强制、scale 与零点形状 / 值域校验、逐通道与逐组、metadata 自描述一致性，5.317）。GGUF（llama.cpp 系）走 `read_gguf`：v2/v3 容器、mmap 按需解码，F32 / F16 / BF16 / F64 / 整数与 Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q8_1 / Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_K 量化块解成 f32；IQ / TQ 系与 v1 头显式拒绝（DESIGN 5.348）；`save_safetensors` + `save_pretrained` 反向导出成 HF 目录（tied 按张量数值判定、LoRA 合并、`config.json` 与张量交叉校验，V100 上 290 个张量与官方文件逐位相同，5.366） |
| 文本入口 | `BpeTokenizer` 读 HF `tokenizer.json` 的 ByteLevel BPE（GPT-2 / Qwen2 / Qwen3 形态）：256 字节映射、merges 两种写法、added / special token 整体匹配、NFC 系 normalizer、`use_regex` / `add_prefix_space`；解码先把连续字节拼回再解 UTF-8。`WordPieceTokenizer` 读 BERT 系的 `vocab.txt`（行号即 id）与 `model.type == "WordPiece"` 的 `tokenizer.json`：BasicTokenizer + 贪心最长匹配、`##` 续接、`[UNK]` 回退、`[PAD]` / `[SEP]` 推断（DESIGN 5.345）。`UnigramTokenizer` 读 T5 系的 `tokenizer.json`：Viterbi 求整句总分最大的切分、`byte_fallback` 把未知字符拆成 `<0xXX>`、`Metaspace` 预分词、SentencePiece 的 `precompiled_charsmap` 双数组改写（DESIGN 5.347）。`Split` 预分词与 SentencePiece 的 `.model` 二进制显式拒绝，不给近似实现（DESIGN 5.314） |
| 前端 | `torch.export` 导入：卷积 / 池化 / linear / LayerNorm / softmax / SDPA / 归一化 / 索引与切片之外，P7 补上了逐元素数学、激活展开、clamp 与标量运算、dtype 转换、归约（mean / sum / amax / max.dim / argmax）、tril / triu / cumsum / pad、栈与切分、mm / mv / dot / addmm、常量构造（zeros / ones / full / arange 等）；bool 掩码链（比较 / `logical_and` / `logical_or` / `logical_not`，以及 `&`、`~` 与按位或运算符的写法 / `where` / `masked_fill` / `cast` 双向，5.340）；不能精确表达的算子显式拒绝（见第 6 节） |
| 算子 | IR 里 143 个算子；CUDA 承接 140 个（`fft` / `rfft` 走 cuFFT，`irfft` 暂无设备实现），HIP 承接 128 个（不含 FFT，未复测）。其余里：`linear_i8` / `linear_i8_group` 由反量化与 GEMM 组合、`fake_quantize_i8` 由量化与反量化组合、`fake_quantize_i8_lsq` 前向同源、反向为 LSQ，剩下走自研内核；W8A8 的 `linear_i8a8` / `linear_i8a8_zp` 是 int8 读入、int32 累加的专用内核，5.309 / 5.323，后者的 bias 已融进 epilogue，5.329；QAT 假量化见 5.311，LSQ 见 5.312；fp8 的 `fake_quantize_fp8` / `fake_quantize_fp8_lsq` 不新增内核，由 `div` / `clamp` / `cast` / `mul` 组合（前向与 `runtime/fp8.py` 的 QDQ 同源、反向为 STE / LSQ，5.371），GEMM 仍在 f32。非对称零点的四个算子都有设备内核：`quantize_i8_zp` / `dequantize_i8_zp`（5.322）与融合线性层 `linear_i8_zp`（反量化 + GEMM 组合）/ `linear_i8a8_zp`（5.323）；逐组反量化的 2 个 `*_group*` 算子已有设备内核（5.321），`linear_i8_group` 由它们与 GEMM 组合（5.329）；fp8 的逐组反量化 `dequantize_fp8_group` 有专用设备内核，`linear_fp8_group` 由它与 GEMM 组合，`linear_fp8a8_packed` 是两端 1 字节的专用内核（5.342）；4 bit（AWQ / GPTQ 形态）的 `pack_int4` / `unpack_int4` 是逐元素位操作，`dequantize_u4_group` 有专用内核、`linear_u4_group` 由它与 GEMM 组合（5.343）；bool 是完整的一等类型：比较 / `logical_and` / `logical_or` / `logical_not` / `where` / `cast` 双向（5.330）、`reduce_all` / `reduce_any`（5.341），`reduce_sum(bool)` 显式拒绝（计数请先 `cast` 到 f32）；5.349 补了 `sort` / `argmin` / `cumprod` / `flip` / `roll` / `logsumexp` 六个（`argmin` 输出 i32、并列取首个；`logsumexp` 在 f32 里稳定化求值；`sort` 5.54 起由"一 block 一行 + 共享内存 bitonic"承接，补齐位用 NaN 哨兵、升序 NaN 排末尾，f32 轴长超过 8192（48 KiB 共享内存）显式拒绝，不退回 O(n²) 串行实现；5.55 的 `argsort` 复用同一网络但值与索引一起交换，输出 i32 且并列值按下标定序（稳定），共享内存翻倍成 `8*pad`、轴长上限 4096）；5.350 再补 `atan2` / `remainder` / `repeat_interleave`（`remainder` 是 floor 语义，设备侧走自加的 `af_rem`——`fmodf` 截断会导致异号时符号错；`repeat_interleave` 复用扁平搬运，反向是 reshape + 归约），5.351 补 `interpolate`：4D NCHW 的 `nearest` / `bilinear`，坐标走整数分子/分母（不与浮点 scale 的边界抖动纠缠），`align_corners` 两种口径在构图期展开成两套内核，反向用 atomicAdd 累加（缩小与重复采样都会让多个输出格命中同一输入格），f16 / bf16 走同一套读写 helper；5.47 补 `bicubic`：同一套坐标但源坐标**不截断**（`i0 = floor(src)`，负数补 floor 还原），四个 tap 各自夹到 `[0, in-1]`（边界格重复取边界像素），Keys 核 `a=-0.75` 的闭式权重、4x4 共 16 项，输出与 PyTorch `F.interpolate` 逐位一致（含负权重越界值）；5.48 补 `scale_factor`：输出尺寸按 `floor(in * scale)`，坐标用 `1/scale` 直接参与（PyTorch 默认口径，不是复算成 size 再用 in/out），`align_corners=True` 时 PyTorch 忽略 scale、仍走 size 的整数坐标，5.49 补 `recompute_scale_factor=True`（换算成 size 口径，与显式 size 逐位相同）与 size/scale 互斥校验；5.50 补 `antialias`：只接受 `bilinear` / `bicubic`（`nearest` + AA、`align_corners=True` + AA 都显式拒绝），核宽随 `k=max(1/scale,1)` 展宽、tap 取整后按核值归一化（bicubic 的 Keys 参数是 `a=-0.5`，非 AA 是 `-0.75`），上采样时 bilinear 与普通双线性逐位相同、只在下采样时生效；5.51 补 5D（NCDHW）的 `nearest` / `trilinear`：三轴各自取一维最近邻 / 线性坐标，三线性按三轴权重之积展开成 8 个角，`nearest` 的 5D 轴不做"out==in 原样拷贝"（实测 PyTorch 5D nearest 没有这条早退，4D nearest / bilinear 与 5D trilinear 才有，5.51 一并修正了 4D 的这条边界）；5D `bicubic` 与 5D `antialias` 构图期显式拒绝（PyTorch 5D 同样不支持）；5.53 设备端承接 5D：`interpolate_nearest3d` / `interpolate_trilinear` 及其反向共四个内核，size 与 scale 两种口径在编译期各展开一份（scale 口径下 trilinear 的 out==in 轴按 `R=1` 原样拷贝、nearest 不早退），反向按 8 角 `atomicAdd` 累加；`fft` / `rfft` 支持 `axes` 属性做多维变换（1–3 个末尾连续轴，`axes=None` 即原一维语义，5.354）；`sparse_linear` 的 cuSPARSE 可选路径承接 f16 / f32 值与 i32 索引（默认仍是自研核，5.355）；5.357 补 `sin` / `cos` 一元算子，让 RoPE 的位置表由 IR 自己算（不再把整张表当常量喂进来、把图按 seq_len 绑死），参考语义走 `_ieee_math`（`sin(inf)` 按 IEEE 返回 NaN 且宿主不打警告），设备端 `sinf` / `cosf`，反向只组合已有算子；5.56 补 `abs`（设备端 `fabsf`，-0 归一成 +0、NaN 透传；反向 `sign(x)`，零点导数取 0）；5.57 补 `log1p` / `log2` / `log10`（设备端 `log1pf` / `log2f` / `log10f`；`log1p` 在 x 接近 0 时保持相对精度，反向分别 1/(1+x)、1/(x·ln2)、1/(x·ln10)）；5.365 再把 `rotate_half` 的 7 个节点（`slice`×2 + `concat` + `neg` + `mul`×2 + `add`）合成单个 `rope(x, cos, sin)`：内核按扁平下标配对、`cos` / `sin` 必须恰好等于 `x.shape[-2:]`，单层 `(1,14,128,64)` 的静态中间值 1.31 → 0.44 MiB；同一节里 `masked_lm_loss_indexed` 支持按 T 分块算 logsumexp（`chunk_steps`，V=151936 时静态峰值减半，损失逐位不变）；5.58 新增 `square` / `reciprocal` / `rsqrt` 三个一元算子（设备端 `x*x` / `1/x` / `rsqrtf`，反向分别是 `2x`、`-1/x²`、`-0.5/(x·sqrt(x))`）；5.59 新增带参激活 `leaky_relu` / `elu` / `softplus`（参数走内核标量而不是编进源码，`elu` 用 `expm1f`、`softplus` 在 `beta·x > threshold` 时直返 `x`）；5.60 前端补上损失与统计的降解：`mse_loss` / `binary_cross_entropy` / `nll_loss`（含 `nll_loss_nd`）按 reduction 落成已有的 `sub` / `mul` / `log` / `log1p` / `gather` / `neg` + 归约，`var` / `std` 用 two-pass（`sum((x-mean)²)/(n-correction)`）落成已有算子（分母必须为正、归约维必须静态），`aten.broadcast_tensors` 展开成逐个 `broadcast_to`；5.61 前端再补 `rms_norm`（`eps=None` 按 dtype 机器 epsilon）、`linalg_vector_norm`（ord 1/2/inf）、`logaddexp` / `hypot`（稳定式）/ `lerp` / `addcmul` / `trunc` / `exp2` / `floor_divide` / `remainder` / `sinc` / `isnan` / `isinf` / `isfinite` 的降解；5.62 前端再补 `group_norm`（reshape 成 `(N, G, (C/G)·spatial)` 后组内 two-pass 归一，仿射参数 reshape 成可广播形状）、`nan_to_num`（±inf 先换成该 dtype 的最大有限值、NaN 最后处理）、`one_hot`（与常量类别表比较得到 0/1，要求静态 `num_classes`）、`index_select`（1 维索引铺成 `gather` 需要的形状，索引数必须静态）；5.63 前端再补一批只靠已有原语即可承接的算子：`mish` / `selu` / `log_sigmoid` / `logit`（含 `eps` 截断）、`glu`（前后半段相乘）、`cosine_similarity`（点积 / 两侧范数）、`isclose`（含 `equal_nan`）、`tile` / `repeat`（拆维广播再合并）、`atleast_1d/2d/3d`、`hstack`、`pixel_shuffle` / `pixel_unshuffle` / `channel_shuffle`、`movedim`（含多维形式，落成 `transpose`）；5.64 前端再补 `erfc`（`1 - erf`）、`roll`（逐维 slice + concat，`dims=None` 时展平后滚动）、`outer`（reshape 成 `(n,1)` 与 `(1,m)` 后逐元素乘）、`addmv`（复用 mv 的补维技巧）/ `addbmm` / `baddbmm`（`beta=0` 不读 bias，NaN 也不污染结果）；`allclose` / `equal` 因 `torch.export` 判为数据依赖输出而无法导入，明确不在可补范围；5.65 前端再补 `threshold` / `celu` / `heaviside` / `xlogy` / `logaddexp2`（稳定式）/ `frac` / `fix` / `nanmean`（NaN 换 0 求和后除以非 NaN 个数）的降解；5.66 前端再补 `addcdiv` / `addr`（`beta=0` 不读 base）/ `kl_div`（含 batchmean 与 target=0 的 0 贡献）/ `soft_margin_loss` / `smooth_l1_loss`（含 beta=0 退化成 L1）/ `l1_loss`；5.67 前端再补 `cdist` / `pairwise_distance` / `triplet_margin_loss`（p 只展开 1/2/inf）/ `kron`（交错 reshape）/ `cartesian_prod`（输出多列）；5.68 再补 `fliplr` / `flipud` / `rot90`（k 取模 4）/ `unfold`（窗口维替换 dim、size 追加末尾）/ `diagonal` / `diag` / `diag_embed`（常量下标 gather 与对角掩码）/ `trace` / `meshgrid`（ij / xy）/ `take_along_dim` / `inner` / `vdot` / `tensordot` / `pdist`（复用点对展开）/ `renorm`（范数沿除 dim 外所有维求，只有超过上限才收缩）；5.69 再补 `div` 的 `rounding_mode`（trunc / floor）、`prelu`（单通道 / 逐通道）/ `rrelu`（eval 态取上下界均值）/ `hardshrink` / `softshrink` / `special_xlog1py` / `binary_cross_entropy_with_logits`（含 `pos_weight` / `weight` / 三种 reduction）/ `hinge_embedding_loss`（target=1 时直接取 x）/ `cosine_embedding_loss` / `margin_ranking_loss` / `multi_margin_loss`（p 只展开 1/2）/ `huber_loss` / `poisson_nll_loss`（full 的 Stirling 项在 target≤1 时整体置 0）；5.70 补 `flip`（多轴逐轴展开）、`argmin`（含全局摊平）、`amin`（`-max(-x)`）、`logsumexp`（单轴）、`dist`（差的 p 范数）、`atan2`、`sgn`、`isneginf` / `isposinf`、`log1p` / `log2` / `log10`（改走 IR 原生一元算子，`log1p` 不再用 `log(1+x)` 组合，小量上保相对精度）与 `cross_entropy_loss`（类别维从 dim=1 置换到最后一维；带 `weight` / `label_smoothing` / 非默认 `ignore_index` 时显式拒绝）；5.71 补 `sort` / `argsort`（含 `stable` 变体，两个槽位都给 values 与 indices）、`linalg_norm`（向量语义与 `ord=None` / `"fro"` 的 Frobenius；矩阵语义的 ord=1/2/inf 需奇异值/行和/列和，显式拒绝）、`searchsorted` / `bucketize`（仅 1D boundaries，按 `seq < v` / `seq <= v` 计数后落成 i32）；5.72 补 `view` / `reshape` 的 `-1` 推断（构图期按元素数补未知维，多个 -1 或不能整除时拒绝）、`cumprod`（映射 IR 已有内核）、`nansum`（NaN 换 0 后求和，`dim=None` 全归约，bool 先 cast i32）、`kthvalue` / `median`（升序 `sort` + 稳定 `argsort` 取静态下标；median 偶数取较小值、含 NaN 时值与首个 NaN 下标都按 torch 传播）、`repeat_interleave`（静态整数 repeats，`dim=None` 先展平）、`linspace`（端点与步数都是静态标量，构图期落成常量节点）；5.73 补 `instance_norm`（无 running stats 时按 (N,C) 组统计，展开成 reduce_mean/var + 通道仿射，不依赖 batch_norm 的通道维约束）、`upsample_nearest2d`（size 或 scale_factor 落成 IR `interpolate` 的 nearest）、`fmod`（`x - trunc(x/y)*y`，±inf 除数按 torch 语义用掩码只回填有限 x）；参考后端承接全部 |
| 精度 | f32 全覆盖；f16 覆盖除 i8 语义算子（`quantize_*` / `dequantize_*` / `linear_i8*` / `fake_quantize_*`）与整数 `mod` 之外的设备端算子，它们的数据类型由语义决定；attention 为混合精度：存储半精度、累加 float）；**bf16** 覆盖逐元素 / 搬运 / 归约 / softmax / layernorm / matmul（55 个，`backends/cuda/backend.py` 的 `BF16_OPS`），设备侧是**真 16 位存储**——`uint16` 位模式，存取是纯位操作（不依赖 sm_80 的 `cvt`），GEMM 走 cuBLAS `CUDA_R_16BF`（A800 2048³ 实测 90.5 TFLOPS，f32 的 6.6×）；卷积 / 池化 / scan / sparse 的 bf16 尚未验证，明确拒绝；f64 / 复数部分承接；weight-only int8 权重（计算仍在 f32，见下） |
| 自动微分 | 87 条 VJP 规则，反向图是可序列化、可执行的普通图；二阶导、激活重算、反向图裁剪 |
| 训练数据 | `open_token_stream` 把 `.npy` 与裸二进制（`.u8` / `.u16` / `.u32` / `.i32`，`.bin` 必须显式 dtype）映射成 memmap，半截 token 与浮点 dtype 显式拒绝；`iter_packed_blocks` / `write_packed_stream` 按 `seq + 1` 跨文档拼接（eos 分隔、carry 不丢 token、尾部丢弃或 pad 补齐、dtype 装不下时报错而不回绕）；`PackedTokenDataset` 的洗牌按 `seed + epoch` 可复现、逐批校验词表上界与 int32 扁平下标溢出、`state_dict` 续训逐位接上；`WorkerShard` 按步长切分（批号不重叠、并集完整，换并行度拒绝旧存档）；`TrainingMonitor` 打印 EMA / 吞吐 / ETA 并逐条写 JSONL（DESIGN 5.367） |
| 控制流 | `Conditional` / `WhileLoop` 表达为子图关系（每次判定回主机）；`DeviceWhileLoop` / `DeviceConditional` 把条件、分支各捕获一次、状态与输出常驻显存，但每次判定仍要读一次谓词（无 device-side 真分支，且实测不比宿主路径快，见 DESIGN 5.245 / 5.277）；循环级 IR（`LoopIR` / `LoopSplit`，5.332）：单图体的条件 + 体规范形态、循环不变量外提、JSON 往返，嵌套区域仍走 `WhileLoop`；推理解码循环接不进这套形态——判定在主机采样之后（5.278），但 decode 的**状态**可以常驻（5.279） |
| 多卡 | 设备枚举 / 切换、跨卡拷贝、NCCL / RCCL 设备侧集合通信绑定（AllReduce / AllGather / ReduceScatter / Broadcast）、数据并行（5.331 起库可加载时**默认设备侧归约**：单进程多卡自动 `ncclCommInitAll`、每进程一卡自动 `ncclCommInitRank`；库缺失或显式 `collective="host"` 才经主机中转）、ZeRO-1/2/3 分片、GPipe / 1F1B 流水、张量并行（列 / 行并行 + attention 头切分，仅前向） |
| 推理 | 固定块预填充、跨请求图缓存与权重驻留、前缀缓存、批量解码、**设备态解码**（`LMRunner(device_state=True)` / `ServingEngine(device_state=True)`：decode 状态常驻显存、每步只取回 logits，DESIGN 5.279～5.281；空闲 A800 24 层 81.2 → 8.2 ms/token，连续批处理 cap=8 时 66.1 → 491.6 tok/s）、束搜索、连续批处理、分块预填充（`ServingEngine(chunked_prefill=True)`：长 prompt 拆到多个解码步推进，已就绪的请求照常出 token，5.344）、采样面（top-p / 重复惩罚）、分页 KV cache + 增量注意力解码（含换出 / 换入、LRU 调度与共享前缀 `fork` / 写时复制：`PagedCacheManager` / `PagedDecodeScheduler`）、分页 KV 上的贪心生成闭环与自动前缀缓存（`PagedGenerator`：token 进 token 出，5.310 / 5.335）、落盘 / 跨进程前缀缓存（`DiskPrefixCache`，5.337/5.339）、贪心投机解码、OpenAI 兼容 HTTP 接口（`aetherflow.serve`：`/v1/completions`、`/v1/chat/completions`、SSE 流式） |
| 调优 | 与后端无关的参数空间 / 搜索 / 配置库；逐元素 block、归约 block、conv2d 的 tile/roc/cb 与实现选择（tiled / im2col / implicit / winograd / grouped，5.37，实现并作为候选进离线搜索空间 5.41）、matmul 的批量维展开方式（strided / loop，5.38，并作为候选进离线搜索空间 5.39）；roofline 式成本模型（六项分解 + 可行性剪枝）先算再测，按估算排序只测前 N 个；配置库经 `SchedulePolicy` 在**执行期按形状签名命中**（显式 `set_tuning` → 构造参数 → 库 → 自动，5.333）；离线调优脚本与执行期共用 `signature.py` 的同一签名入口（5.40），写进去的键运行时能命中；实现类旋钮按容差对拍（换内核只差舍入，逐位比会误报，5.41） |
| 工程 | conformance 套件、模糊测试、边界值用例、趋势聚合、Chrome Trace 导出（`python -m aetherflow.runtime.trace telemetry.json`）、NHWC 布局传播（`LayoutPropagation`）与设备端原生 NHWC 内核（conv2d 分块直算 + 5.42 分组直算 + 5.44 隐式 GEMM + 5.45 Winograd 四段版 + 5.46 融合版 + 池化前向 / 反向，5.334）、CI 四作业（含 wheel 构建与安装冒烟）、部署包、zip 硬件包 |

## 5. 性能现状（同机口径，不跨机外推）

性能有三种口径，混用会把 PCIe 带宽当成算力（见 [DESIGN 5.251](DESIGN.md)）：

- **端到端**：`execute()`，含输入 H2D 与输出 D2H；
- **设备侧**：`execute_device()`，输出不回传（基准加 `--device-outputs`）；
- **纯算**：输入常驻设备，只计内核。

训练同机对照：`python -m benchmarks.framework_compare --training --graph-mode auto`。
默认使用标准反向优化管线，`--raw-backward` 保留原始图作消融；计时前核对完整
损失、全部参数梯度和一步更新。输出是设备驻留调用的逐轮耗时与中位数，包含
Python 派发、接口内部复制及同步；训练暂不支持 `--compile`。共享卡上的耗时
和比值都可能受干扰。2026-11-21 A800 空闲窗口两批复测：本例优化图普通路径
1.073～1.098 ms、自动图 0.509～0.536 ms，同轮 torch eager 约 0.583～0.597 ms。
这只覆盖两层 MLP，不代表其他模型或 torch.compile（完整口径见 DESIGN 5.288）。

0.5B 规模另走 `benchmarks/lm_train_compare.py`（Qwen2.5-0.5B 结构、630.2M 参数、
seq 128 / batch 1、f32，前向 + 交叉熵 + 反向 + Adam）。V100-SXM2-32GB 上
2026-11-29 实测：AetherFlow 116.7 ms/步（8.57 step/s、1097 tok/s），torch eager
151.4 ms/步（6.61 step/s、846 tok/s）——损失 11.941039 两侧相对差 0、抽检参数
最大绝对差 ≤1.7e-9，算的是同一件事；吞吐这一项 AetherFlow **快 1.30×**
（DESIGN 5.374）。

这个反超不等于"自研内核比 cuBLAS 快"：GEMM 两边跑的是同一份 cuBLAS 的同一批
内核，差别在 torch eager 的逐算子 Python 派发，被 AetherFlow 的图重放压掉了。
更早一版曾在另一台 V100 上得到 AetherFlow 226.4 / torch 128.8 ms（落后 1.76×），
那一版加载到了系统 CUDA 12.4 的 `libcublas`，f32 GEMM 被分派到通用的
`magma_sgemmEx`；现在优先加载 pip wheel 的 12.6，走 `volta_sgemm` 专用内核。
两台实例的 torch 数字本身也不同（128.8 对 151.4），跨机数字不能相除。

A800-SXM4-40GB（CUDA 12.9 / cupy 14.2 / `graph_mode="off"`，单位 ms）：

| 用例 | 端到端 | 设备侧 | 裸 cupy 常驻 |
| --- | --- | --- | --- |
| matmul_1024 | 2.13 | 1.16 | 0.19 |
| maxpool2x2 | 3.50 | 2.49 | — |
| transformer_block | 1.76 | 1.66 | — |
| cnn_lenet | 0.85 | 0.80 | — |
| relu（4M 元素） | 1.98 | — | 0.05 |

单次 `execute` 有约 0.1～1 ms 的固定成本，最大一项是 4 MB 输入的 H2D（实测
8 MB / 0.9 ms ≈ 9 GB/s PCIe）；设备侧口径下 `matmul_1024` 从 2.13 降到 1.16 ms。
纯算内核与裸 cupy 同量级（GEMM 1.16 ms 中 0.19 ms 是 cuBLAS，其余是输入上传）。

卷积的差距要按"稳态 + 驻留输入"口径读（DESIGN 5.253）：5.251 的 3～15× 混进了
每轮 H2D 与 0.08 ms 的单次延迟。修正后低 GFLOP 形状（3x3_c3、1x1_c32、
1x1_c256）与 cuDNN 同量级甚至更快（1x1_c32 是 0.72×），真实差距只在宽通道
3x3/5x5：im2col 稳态为 cuDNN 的 1.4～3.7×（3x3_c64 是 3.71 对 11.92 TFLOPS），
属于内核结构差距而非调度开销。`conv_impl="auto"` 按形状选实现（DESIGN 5.252）：
K 在 (32, 400] 且 im2col 物化缓冲 `n*ho*wo*K` 不超过 3.2M 元素时走隐式 GEMM
（快 7～13%），1 GFLOP 以上交给 cuDNN；A800 上 auto 与同形状最优实现之比为
1.00～1.05（小/中）与 0.99～1.03（大）。隐式核的空间寄存器分块（每线程 2 个
输出位置）在 A800 上 10 个形状无一获益、最差慢 29%，已按实测回退
（DESIGN 5.254）——当前瓶颈不是 shared 带宽。

`conv_impl="winograd"` 是 5.255 的第三条 3x3 路径（F(2x2,3x3)：三次变换 +
16 路批量 GEMM，乘法量降到 4*K），5.256 在其上加了**融合版**：`V` 留共享
内存、`M` 留寄存器，输入变换 + 乘加 + 输出变换压进一次 launch。5.257 再把
权重变换挪出每轮执行：权重来自 IR 的 `constant` 节点时 `U = G g G^T` 随执行
计划驻留；权重是图输入时仍每轮重算（不按指针猜"值没变"）。新机 A800-40GB
上 3x3_c8/c16/c24 的稳态 0.029～0.048 ms，为 cuDNN 9 的 0.45～0.75×
（5.256 时 0.064～0.066、1.00～1.02×）。5.260 又把静态 conv 的解析、线程
铺法与 launch 参数挪到计划期，这一列从 0.050～0.051 再降到 0.029～0.048，
其中 c8/c16 的 20 µs 级框架税被去掉；预热后连跑 20 次，常量权重的权重
变换 0 次、图输入 20 次（`DeviceBackend.conv_weight_transforms`）。数值与
四段版逐位相等，对 cuDNN 归一化误差 ≤ 5.3e-7。auto 的接管面按 `C` 与权重
来源分档（`plan.conv_winograd_fused_preferred`）：8 ≤ C ≤ 24 走融合；权重是
常量时下限放到 C=3（0.028 vs tiled 0.059），否则 C ≤ 7 仍分块直算；C ≥ 32
改走四段版。5.268 在空闲机上按同进程交替重测，`auto` 在 c32/c64 上分别是
cuDNN 9 的 **1.02×/1.36×**（0.0655/0.0887 对 0.0639/0.0654 ms），且是全实现
里最快的；旧表里的 1.80×/4.27× 是显式 `conv_impl="winograd_fused"` 的对照
列（融合版只接管到 C=24），不代表 auto。5.264 把四段版的
launch 也在计划期展开（三段 `grid`/`block`、静态参数、内核句柄一次算好），
c64 单层端到端 0.113 → 0.094 ms（空闲时；共享机上有负载时 `burst` 会到
0.21，稳定可复现的是 `host` / `gpu` / `kernel` 0.062 / 0.088 / 0.042）、
`kernel` 口径 0.085 → 0.042 ms；`U` 也随计划驻留，运行期只做输入变换 +
GEMM + 输出变换
（`benchmarks/overhead_compare.py`）；主机成本已不再与内核同量级，c64 剩下
的 1.36× 在 GEMM 本身（减少乘法量或 TF32 才能再压，见 DESIGN 5.268）。把 `U` 分块进共享内存
试过（5.258），c24 反而慢 1.9 倍、c32/c64 持平——`U` 的重复读本来就被
L1/L2 吸收。5.45 把四段版接到 NHWC：显式 `conv_impl="winograd"` 且
`layout="nhwc"` 时，输入变换按 `((n*H+ih)*W+iw)*C+c` 读、输出变换按
`((n*HO+oh)*WO+ow)*O+o` 写，`U` / `V` / `M` 与 NCHW 完全一致，因此两种布局
的结果逐位相等；5.46 把融合版也接到 NHWC（`conv_impl="winograd_fused"`），
同样只换寻址，与四段版逐位一致。auto 仍不选 Winograd。
复现：`python -m benchmarks.winograd_compare --rounds 3`（前两列是显式融合版，
auto 的实际比值看 `benchmarks.conv_compare`）。

- 层 / 网络级（5.259～5.266）：`conv → mul → add → relu` 叠 8 层，
  `mul+add+relu` 被合成一个内核（64 节点 → 48 组）。5.260 把静态 conv 的
  计划期开销去掉、5.261 把融合链的推导也挪到计划期，8 层 `scalar` 从
  0.919 ms 降到 **0.298 ms**（每层 37 µs：19 µs 卷积 + 18 µs 提交），
  4 层从 0.460 降到 0.157 ms。5.266 修掉了捕获失败：`capture` 在捕获流开始
  之前重建计划、把常量 H2D 留在默认流，`graph_mode="auto"` 现在真正捕获成功
  （与 `off` 逐位一致），8 层 `scalar` 0.338 → **0.201 ms**（1.68×）。5.262 把逐通道
  BN 的 `(1,C,1,1)` / `(C,1,1)` 广播也接进融合链（向量路径按 lane 单独取
  索引），8 层 `channel4d` 从 0.905 降到 **0.303 ms**；5.263 再把常量上的
  `reshape`（BN 参数由 `(C,)` 变 `(1,C,1,1)`）在计划期折成视图，`channel`
  从 1.022 降到 **0.302 ms**。三种形态现在齐平（差 ≤ 2%）；`channel` 形态的
  捕获收益待共享机空闲后与 cuDNN 基准列一起复测。5.267 又把 `clamp` 的上下界
  与 `step` / `spike` 的阈值（都是属性里的编译期常量）内联进链，SSM 的
  `clamp → mul → add` 与 SNN 的 `step → mul` 不再各写一次内存（NaN 仍透传）。
  5.270 再把整条链内联进 conv 输出变换的**写回点**：`conv → mul → add → relu`
  变成一次内核、`Y` 不再落盘（48 → 40 组），8 层 c16 从 0.306 降到
  **0.185 ms**（1.65×）、c32 从 0.607 降到 **0.473 ms**（1.28×）；融合路径与
  "关掉合并"逐位一致。范围是 f32 + Winograd（f16/bf16 需先舍入、im2col/tiled
  没有集中写回点）。复现：`python -m benchmarks.conv_graph_compare --blocks 8 --rounds 3`。
- 图重放：小算子的多节点图收益显著（HIP 上 `transformer_block` 5.90 → 0.83 ms；
  A800 设备侧 1.66 → 0.40 ms，LeNet 常驻 0.59 → 0.14 ms），单节点图无收益；
  默认 `graph_mode="off"`，语义差异需使用者知情。
- cuDNN 快路径的 f32 数学类型锁死为 FMA（关掉 TF32）：此前宽通道卷积会被
  悄悄降到 TF32、与参考语义差 5e-3（DESIGN 5.251）。
- 设备态解码（5.279～5.281）：24 层 Mamba（`d_model=1024`、`vocab=32000`）
  逐 token 解码，空闲 A800 上宿主 81.2 → 设备态 **8.2 ms/token**（9.89×）；
  RX 7650 GRE 上 8 / 12 / 24 层分别为 7.25× / 7.18× / 7.88×，逐 token 输出一致。
  连续批处理按容量扫描（`capacity=1/2/4/8`，32-token prompt、每条 32 token，
  每步状态 3.56～28.50 MiB）：宿主 77.3 / 95.7 / 102.0 / 117.3 ms/步，设备态
  5.5 / 8.2 / 9.5 / 12.1 ms/步，吞吐 12.5 / 20.2 / 38.0 / 66.1 →
  114.3 / 169.0 / 300.3 / **491.6 tok/s**（7.4～9.2×）。宿主每步成本几乎与行数
  无关（被整块状态往返拖住），设备态的边际行成本 0.93 ms，所以解码加速比随容量
  收窄、吞吐加速比稳定。设备路径吃 SM 时钟与同卡其它进程：同一段代码在 91%～
  100% 外部占用下测到 22.8～25.7 ms/token，宿主侧只差 6%，**设备态数字必须在
  空闲卡上取**。省下的是状态往返，留下的是每步 `capacity × 128 KB` logits；
  采样、停止判定与 `ids` 写回仍在主机，所以这不是"设备端全流程"的数字。
  束搜索的**状态重排**也搬到了显存，并进一步并进 decode 图（5.282 / 5.283）：
  状态输入是 `embedding(上一状态, parents)`，每步一次 replay，父行号只有 k 个
  int32 上传。**同机同口径**对照 A800 `num_beams=1/2/4`：14.818 / 21.947 /
  33.164 → **14.010 / 21.032 / 31.662 ms/步**（−5.5% / −4.2% / −4.5%），
  同机宿主为 92.9 / 117.4 / 128.6 ms/步（6.6× / 5.6× / 4.1×）。合并计划的收益
  小于预期，因为成本主体是每个 `embedding` 的越界守卫（每次 replay 后逐个
  `item()`），不是 replay 边界；下一步是汇总守卫。注意 5.282 文档里的宿主列
  （12.98 等）不在这一口径内，跨条目不可横比。HIP 上 5.282 的加速为
  1.09 / 1.08 / 0.98×，`num_beams=4` 当时不该开设备态。
- 调优：多轮采集显示"最优 block"在采集间不可复现，配置库只在同机同卡命中；
  成本模型（5.242）只给排序依据，不是性能预测器。

## 6. 与主流框架的边界

这不是通用训练框架，能力面按"语义 IR + 多后端 + 一致性"这个定位裁剪。追赶
目标限定在**编译与图优化、动态形状、内核性能**三块；**明确不做推理服务**
（vLLM 级的分页注意力内核、多副本调度、投机解码扩展）：现有的 OpenAI 兼容
子集与设备态解码保持现状，不再扩展。相对 PyTorch / JAX / ONNX Runtime /
TVM 的主要差距：

- **集合通信**：NCCL / RCCL 的 ctypes 绑定已接进数据并行路径（5.331）：单进程多卡
  自动 `ncclCommInitAll`，每进程一卡由 `NcclDeviceCollective.from_env()` 在 rank 0
  分发 uid、其余 rank `ncclCommInitRank`；库缺失时显式报错或显式 `collective="host"`，
  不静默退回主机中转。仍无 P2P；主机态梯度已按 `bucket_bytes` 拼桶、桶间线程并发提交
  （200 个 2 KB 参数：65.4 → 28.5 ms/步，2.30×），但设备态**没有**"梯度一就绪就归约"的反向重叠
  （设备态强制 `bucket_bytes=0`、`threads=1`、`overlap=False`；`CollectiveSupport.overlap`
  声明的是设备态重叠，故恒为 False，不等于完全没有重叠，5.338）；
- **并行策略**：有张量并行的切分与对齐（列 / 行并行 + attention 头切分，前向与反向
  的集合通信都有，5.240），也有 HSDP 式"组内分片 + 组间复制"的参考实现
  （`GroupCollective` 组视图 + `HybridShardRank`，组内复用 ZeRO-3 的分片 /
  AllGather / ReduceScatter，但组视图用全局集合实现、带宽按全局而非组大小）；DP × PP
  只验证了"两副本各跑流水 + 参数平均"（SGD 下等价，Adam 下必须 allreduce 梯度），
  TP × PP 只验证了前向；没有真正的 3D 调度器（5.372）；
- **编译**：有循环级 IR（`LoopIR` / `LoopSplit`：单图体的条件 + 体规范形态、
  循环不变量外提、JSON 往返，5.332），但不支持嵌套控制区域，也没有循环融合 /
  分块 / 软件流水；schedule 搜索只有离线的成本模型与按估算排序的串行搜索
  （配置库已能按形状在执行期命中 block、conv2d 分块旋钮与实现选择、matmul 的
  批量维展开方式，5.333 / 5.37 / 5.38；matmul 的 mode 也已作为候选进入离线
  搜索空间，5.39；离线写库与执行期查库自 5.40 起共用同一签名入口，但配置库
  整体仍不参与编译流水线），
  融合是规则表而非通用策略；
- **布局**：有 NHWC 传播 pass（conv / pool 的 `layout` 属性 + 区域边界转置）与后端布局声明；
  设备端自 5.334 起有原生 NHWC 内核（conv2d 分块直算，5.42 起分组 / depthwise
  也有直算核；池化前向与反向均走 5.29 的原生 NHWC；f16 的 auto 仍走 im2col，
  5.43 起显式 `grouped` 可用直算核；5.44 起隐式 GEMM 也有 NHWC 版，分组时
  调用方逐组切片；5.45 起显式 `conv_impl="winograd"` 的四段版也有 NHWC 版，
  只换输入读与输出写的寻址，`U` / `V` / `M` 仍是内部布局；5.46 起融合版
  `winograd_fused` 同样支持 NHWC，与四段版逐位一致）。
  NHWC 的 im2col 是逐 batch GEMM，cuDNN
  与 NHWC 分块核的分组形态仍只有 NCHW；池化反向的原子累加不保证顺序。越界请求在算子入口显式报错，
  也没有 GEMM epilogue；
- **国产卡后端**：天数（Iluvatar CoreX）与沐曦（MetaX C500）两个硬件包已各自
  在真机跑通，实现在独立仓库（`aetherflow_iluvatar` / `aetherflow_metax`），
  不在本仓发布、也不在本仓 CI 里；主仓侧只保证契约——`install_hardware` 能装、
  能识别，无厂商库时 `BackendUnavailableError` 显式拒绝，清单摘要失配即拒绝
  （DESIGN 5.336）；
- **量化推理**：weight-only int8（`quantize_i8` / `dequantize_i8` / `linear_i8`，
  权重驻留 1 字节、GEMM 仍走 f32 反量化）与 W8A8（`linear_i8a8`：int8 激活 ×
  int8 权重在 int32 里累加后再乘两个 scale，CUDA 的内核走 `__dp4a`、HIP 走标量
  乘加，两者累加逐位相同；`quantize_activation` 按 token 量化激活）；
  QAT 到假量化算子（`fake_quantize_i8`：f32 进出，前向等同量化-反量化，
  反向是直通估计器，5.311）与可学步长的 LSQ 版本（`fake_quantize_i8_lsq`：
  前向逐位相同，反向按非饱和区直通、并把 `sum(g * (v_hat - v))` 送给
  scale，5.312）；fp8（e4m3 / e5m2）有参考语义与单字节位模式编解码
  （`cast(dtype="f8e4m3")` + `runtime/fp8.py`，e4m3 无 inf 并饱和到 ±448、
  e5m2 溢出到 inf，5.318），设备端 `cast` 已有量化内核（5.325：载体仍是
  f32、只把值落到格式格点，不省带宽），写侧有带 scale 的逐通道权重 /
  逐 token 激活量化与 `FP8Weight` / `load_fp8_linear` 容器（5.326：载荷每个
  值必须真的落在 fp8 格点上，格式由文件 dtype 推出，支持 HF 的
  `weight_scale` / `input_scale` 命名），线性层有 `linear_fp8`（weight-only）
  与 `linear_fp8a8`（W8A8）两个算子（5.327：反量化后走既有 f32 GEMM，
  累加在浮点里，不承诺 fp8 tensor core），还有把 fp8 真正存成 1 字节的
  `pack_fp8` / `unpack_fp8`（IR 用 i8 位模式承载）与融合内核
  `linear_fp8_packed`（5.328：权重 1 字节驻留、设备端解码后乘 scale 累加，
  读带宽降到 f32 载体的 1/4，但不省算力），主机侧入口是
  `FP8Weight.pack()` 与 `load_fp8_linear(packed=True)`；逐组 scale 有
  `dequantize_fp8_group` / `linear_fp8_group`（`(K/G, N)` 组 scale，组数由
  形状推出，设备端反量化后走既有 f32 GEMM），两端都打包的 W8A8 有
  `linear_fp8a8_packed`（激活与权重各 1 字节、专用内核在寄存器里解码并
  f32 累加，5.342），主机侧入口是 `quantize_weight_fp8_group`；其它算子
  遇到 fp8 仍显式拒绝；没有 fp8 tensor core（解码是标量循环，只降读带宽、
  不省算力），训练侧的 `fake_quantize_fp8` 也只是 QDQ 模拟（5.371）；
  没有 int8 tensor core 级的矩阵乘；非对称零点
  有主机侧语义与构图入口（`quantize_i8_zp` / `dequantize_i8_zp` /
  `linear_i8_zp` / `linear_i8a8_zp`，5.315），四个都已有设备内核
  （量化 / 反量化见 5.322、融合线性层见 5.323）；
  逐组（per-group，GPTQ / AWQ 的 `group_size` 形态）weight-only 反量化有
  `dequantize_i8_group` / `dequantize_i8_group_zp`（组大小由形状推出，5.317），
  设备内核只做反量化、不融合 GEMM（5.321，V100 上 conformance 逐位相同）；
  逐组 scale 的**融合线性层** `linear_i8_group`（权重 i8 + `(K/G, N)` 组
  scale，参考语义是逐组反量化后 f32 GEMM，5.329），主机侧入口是
  `quantize_weight_group` / `build_int8_group_linear`；
  W8A8 的 `linear_i8a8` 反向只对两路 scale 给梯度（int8 码按冻结常量报
  `NoGradientError`），训练期入口是 `build_int8a8_linear_qat`（假量化 STE，
  `learn_scale=True` 走 LSQ），推理期 per-token 动态 scale 用
  `build_int8a8_linear_dynamic`（图内 `reduce_max` 现算，无新增内核）；
  `linear_i8a8_zp` 的 bias 已融进设备内核 epilogue，dp4a 仍未接（5.329）；
- **动态性**：主机态的执行与训练支持符号批维（一次构图跑不同 batch，归约反向的计数在
  运行期按实际形状算）；设备态的捕获计划、分段重算与需要合并维度的广播反向仍要求静态形状；
  控制流每次判定回主机；`DeviceWhileLoop` / `DeviceConditional` 只是把条件、分支
  各捕获一次、状态与输出留在显存，每次判定仍要读一次谓词，没有 device-side 真分支
  或 Graph 条件节点（实测不比宿主路径快，见 DESIGN 5.245 / 5.277）；推理解码的**分支**
  仍接不进这套形态（判定输入是主机采样出的 token，每步还要把它写回 `ids`，
  5.278），但 decode 的**状态**已能常驻：`LMRunner(device_state=True)` /
  `ServingEngine(device_state=True)` 捕获一次 `steps=1` 的 decode 图，每步只取回
  logits（5.279 / 5.280）。它要求 `resident=True` 与静态形状（换 batch 重建计划）；
  空闲 A800 24 层实测 81.2 → 8.2 ms/token（9.89×）、连续批处理 `capacity=8` 时
  66.1 → 491.6 tok/s（7.4×）、RX 7650 GRE 8～24 层 7.2～7.9×；设备态数字受同卡
  其它进程影响（5.281）；束搜索的状态重排已并进 decode 图（5.282 / 5.283，
  A800 同机同口径下 `num_beams=1/2/4` 各快 5.5% / 4.2% / 4.5%；5.282 的 HIP
  `num_beams=4` 打平），投机解码仍走宿主；
- **服务化（不追赶，仅保持现状）**：分页 KV cache 与分页生成闭环（`PagedGenerator`）**未接进 `LMRunner`**
  ——主干是 Mamba，没有随上下文增长的 KV；投机解码已接进 `LMRunner`
  （`generate_speculative`，5.303，只做贪心验收与 batch=1）。分页缓存已有换出 /
  换入与 LRU 调度（`PagedCacheManager` 在容量不足时换出最久未使用且未 pin 的序列、
  访问时自动换回；`PagedDecodeScheduler` 交错解码多序列，`suspend` / `resume` 对应
  解除保护与换入；`fork` 让同前缀的多条序列共享物理页、写入时按页拆分，块级引用
  计数），`PagedGenerator`（5.310）在它之上补了 token→token 的贪心生成闭环，
  并在 `generate` 里做**自动前缀缓存**（5.335：不传 `fork_from` 时挑最长严格
  前缀的驻留序列、fork 后只 prefill 剩余 token，命中数与复用 token 数进
  `stats`），5.337 又把这条判据接到盘上（`DiskPrefixCache`：一条序列一个
  `.npz`，存 token 序列 + 每层 K/V，文件名与 meta 都带 `model_id + tokens` 的
  sha256；指纹 / 形状 / dtype / 页宽失配或盘上文件损坏都当作"没有条目"退回
  prefill，`generate` 结束与 `finish` 释放前把全长落盘，5.339），新进程首次请求即可复用；
  5.353 起池内 K/V 可**按 int8 存储**（`cached_forward` / `PagedDecodeScheduler` /
  `PagedGenerator` 的 `quantize="i8"`：逐 token、逐头对称量化，物理页 4 → 1
  字节/元素、另配 f32 scale，换出副本同样存 int8 不二次量化；解码图用
  `dequantize_i8_group` 读回，要求静态整数 batch，int8 展平放在主机侧——设备
  的 reshape / transpose 不承接 i8；落盘仍是 f32）；但仍是
  主机态组件、无真机 D2H 与拆页实测；已有 OpenAI
  兼容子集（`/v1/completions`、`/v1/chat/completions`、SSE；`logprobs` / `n>1` /
  工具调用显式 400），静态单密钥 Bearer 认证与进程内滑动窗口限流（5.285），
  `stop` 命中后取消请求并腾出槽位；连续批处理可选**分块预填充**
  （`ServingEngine(chunked_prefill=True)`：长 prompt 按 `chunk_size` 拆到多个
  解码步推进、已就绪请求照常出 token，输出与整段预填充逐位相同，5.344；
  与 `device_state` 不组合）；没有多副本与按密钥计量的集群配额；
- **生态**：只吃 `torch.export` 的 aten 子集，无 define-by-run；有采样 profiler
  （`runtime/profiler.py` 的 `SamplingProfiler`，按叶子帧累计样本），另有把已有遥测
  导成 Chrome Trace 的离线路径；
  前端覆盖算子 `torch.export` 的常用面（逐元素数学 / 激活 / 归约 / 形状 / 常量构造 /
  比较 / `where` / `masked_fill` / 取整 / `topk`），
  图内 `clamp` 边界（张量 min / max）落成广播比较 + `where`，NaN 原样透传；
  `pad` 的 `reflect` / `replicate` / `circular` 三种模式落成 `slice` + `flip` +
  `concat`（逐维独立展开，reflect 要求填充量 < 维长、circular <= 维长，与
  torch 的上限一致）；`constant` 模式的非零 `value` 用标量常量块拼接
  （`broadcast_to` + `concat`，`value=0` 仍走单个 `pad` 节点），都不需要新的
  设备内核；
  但 `copy_`、非整数 `pow` 指数都**显式拒绝**，
  不会退化成近似实现；
- **硬件**：NVIDIA sm_75 与 AMD gfx1100 / gfx1102 各一张卡，无 Intel / Apple / 移动端。
  WSL 上的 HIP 需要 `HSA_ENABLE_DXG_DETECTION=1`，否则 `hsa_init` 失败、设备数报 0。

反过来，主流框架没有的差异化能力：**SNN 的替代梯度与事件稀疏**、**SSM 的 scan**、
**跨厂商同一套 IR 的逐项一致性验证**、**IR 的版本治理与跨版本迁移**、**插件契约分层**。

## 7. 仓库结构

```
aetherflow/           包本体
  ir/                 类型、Graph、verifier、序列化与迁移、自动微分、控制流
  passes/             优化 pass 与管线
  lower/              执行计划纯函数、L2 内核 IR、索引 / 布局、方言转译
  backends/           参考 / CUDA / HIP、契约、注册表、硬件包
  runtime/            执行器、图计划、arena、事件池、遥测
  train/  infer/      训练闭环 / 推理会话与服务
  models/             MLP / CNN / RNN / Transformer / Mamba / SNN / Llama 构件
  frontend/           torch.export 适配
benchmarks/           固定用例、基线、趋势
tests/                3984 个用例
DESIGN.md             唯一规范与全部实验结论（含 250 余节实验记录）
REMIND.md             发布说明、环境要求与已知限制
QUICKSTART.md         十分钟上手：安装 → 预训练 → SFT/LoRA → 导出
BENCHMARKS.md         公开基准表：训练 / 推理 / 单算子 / 一致性，含口径与复现命令
CONTRIBUTING.md       开发环境、测试、代码约定与提交流程
docs/                 面向外部读者的文章（为什么写这个框架、取舍与边界）
```

## 8. 许可

[Apache License 2.0](LICENSE)。允许商用与闭源分发；修改、分发需保留版权与许可声明，
并附带 NOTICE（若存在）与许可证全文。许可证含专利授权与商标条款。
