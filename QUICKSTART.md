# 十分钟跑通 AetherFlow

目标：从 `pip install` 到**自己训出一个会背语料的模型**，再到导出成
`transformers` 能直接加载的目录。全部命令都在本仓库根目录执行，CPU 即可，
最后一段换成一张 NVIDIA 卡。

运行期只依赖 numpy：没有 GPU、没装 torch，前面的步骤照样跑。

---

## 0. 安装

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install aetherflow-ai                          # 导入名仍是 aetherflow
```

需要 CUDA 后端（cupy）时：

```bash
pip install "aetherflow-ai[cuda]"
python verify_cuda.py                              # 打印设备、库版本并跑一张图
```

从源码开发：

```bash
pip install -e ".[dev]"
```

## 1. 第一个图（约 30 秒）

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
print(out)      # 每项 3.0
```

这张图换到 CUDA 上不需要改一行：`get_backend()` 会自动挑可用后端，
`AETHERFLOW_BACKEND=cuda` 可以显式指定。

## 2. 从零预训练（CPU，约 9 秒）

`examples/llm/pretrain.py` 是字节级分词 + 两层 Llama 缩略版，语料默认取本仓库的
`DESIGN.md`（约 170 万字节）。20 步只能看到 loss 在动；200 步才有下面这条曲线：

```bash
python examples/llm/pretrain.py --steps 200
```

```
preset=tiny device=cpu params=0.36M seq=64 batch=4 blocks=6577 tokens=1710050
step    1/200  loss 5.8007
...
step  200/200  loss 2.9633
loss 5.4339 -> 2.8572  (下降)
```

示例以**退出码**判定这次训练有没有意义（loss 不降就非零退出），所以它可以直接
放进 CI 或脚本。权重可以存下来，给下一步的 SFT 当起点：

```bash
python examples/llm/pretrain.py --steps 200 --save tiny.npz
```

## 3. 换成真的 0.5B 结构（一张 V100，约 12 秒）

同一份脚本提供 Qwen2.5-0.5B 的官方超参（15 万词表、24 层、GQA）。这一步只验证
**结构能跑、loss 能降**，不承诺训出可用模型：

```bash
python examples/llm/pretrain.py --preset qwen2.5-0.5b --device cuda \
    --seq 128 --batch 1 --steps 60
```

V100-SXM2-32GB 上的参考数字：60 步 11.84 → 7.98，每步约 0.20 s。

## 4. 全参 SFT 与 LoRA（CPU，各约 20 秒）

SFT 的损失只从**回答段**回传（`mask` 覆盖 prompt 之外的部分）：

```bash
python examples/llm/sft.py --steps 20
```

```
byte params=0.36M seq=256 batch=1 pairs=8 lr=0.002 device=cpu
训练前（第 1 批）: 全段 5.8955 / 回答段 5.9346
step   20/20  回答段 loss 2.8210
回答段 loss 5.5599 -> 2.9799  (下降)
```

LoRA 冻结基座，只训 q / v 上的低秩 adapter；结束时逐个比对基座参数，一位都不许变：

```bash
python examples/llm/lora.py --steps 20
```

```
byte base=0.36M adapter=0.01M (1.98% 可训练) rank=8 alpha=16 targets=2
回答段 loss 5.6770 -> 4.9266  (下降)
冻结检查: 21 个基座参数逐位不变
```

真实权重上跑同一条链：`--weights Qwen2.5-0.5B/ --device cuda`
（目录里要有 `config.json` 与 `*.safetensors`）。

## 5. 导出成 HF 目录

```python
from aetherflow.models import LlamaSpec, load_llama_weights, save_pretrained
from aetherflow import load_safetensors_dir

spec = LlamaSpec.from_hf_config(config, seq=128, qkv_bias=True)
load_llama_weights(spec, params, load_safetensors_dir("Qwen2.5-0.5B/"))
save_pretrained(spec, params, "out/", tokenizer_dir="Qwen2.5-0.5B/")
```

`out/` 下是 `config.json` + `model.safetensors` + 词表文件：

```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("out/")
```

本仓库自己的权重（`--save` 产物）也能走同一条路：`save_pretrained` 只认
`LlamaSpec` 与 ParameterStore，不关心权重是从哪来的。

## 6. 数据管道与监控（可选）

真实语料不要整份读进内存：`open_token_stream` 只做 mmap，`PackedTokenDataset`
按 `seq + 1` 跨文档拼块（不产生 padding），`TrainingMonitor` 每 N 步打印 EMA /
吞吐 / ETA 并追加 JSONL：

```python
from aetherflow.train import PackedTokenDataset, TrainingMonitor, open_token_stream

tokens = open_token_stream("corpus.u16")
dataset = PackedTokenDataset(tokens, seq=128, batch=4, vocab_size=151936,
                             shuffle=True, seed=0)
monitor = TrainingMonitor(tokens_per_step=4 * 128, total_steps=1000,
                          log_every=10, path="train.jsonl")
```

DDP 下每个 rank 用 `dataset.shard(rank, world_size)`，批号不重叠、并集是整轮。

## 7. 出问题先看这里

| 现象 | 原因 / 处理 |
|---|---|
| `ModuleNotFoundError: aetherflow` | 装的是旧名 `aetherflow`（PyPI 上被无关项目占用）；应为 `pip install aetherflow-ai` |
| 第一次运行慢、之后快 | 内核按「源码 + 选项 + 架构 + 工具链版本」落盘缓存，位置 `~/.cache/aetherflow/kernels`；`AETHERFLOW_KERNEL_CACHE=0` 可关闭 |
| `BackendUnavailableError` | 没装 cupy 或驱动不可用；先跑 `python verify_cuda.py`，或设 `AETHERFLOW_BACKEND=ref` 用 numpy |
| 前端报 `UnsupportedTorchVersion` | `torch.export` 适配器只声明了 `torch>=2.9,<2.14`，矩阵外不假装支持 |
| `loss ... (未下降)` 且退出码 1 | 步数太少或学习率不对；CPU 上 tiny 至少 200 步 |
| 换 world size 续训报「分片数」不符 | 先用 `train.shard_io.resume_shard(paths, rank=, world_size=, params=)` 重分片，再 `load_state` |

自检与基准：

```bash
python -m unittest discover -s tests -t .      # 全量用例，无 GPU 时相关组自动跳过
python -m benchmarks.run --backend ref         # 单算子基准（另有 cuda / hip）
python -m benchmarks.framework_compare --device cuda   # 与 torch eager / compile 同机对照
```

## 接下来读什么

- [README.md](README.md)：能力面、性能口径、与主流框架的边界
- [DESIGN.md](DESIGN.md)：唯一规范与全部实验结论（每个结论都写了为什么这么做）
- [BENCHMARKS.md](BENCHMARKS.md)：可复现的数字与测量口径
- [REMIND.md](REMIND.md)：发布说明、环境要求与已知限制
- [CONTRIBUTING.md](CONTRIBUTING.md)：怎么提 issue、怎么跑测试
