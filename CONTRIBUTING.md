# 参与 AetherFlow

这个仓库的每一条约束都写在 [DESIGN.md](DESIGN.md) 里，提交之前请先读一下
[QUICKSTART.md](QUICKSTART.md) 与 [BENCHMARKS.md](BENCHMARKS.md) 的前两节，
它们能回答大多数"为什么这么慢 / 为什么被拒绝"的问题。

## 环境

Python 3.10+。运行期只需要 numpy：

```bash
pip install -e ".[dev]"                 # 开发工具：ruff / coverage / build
pip install -e ".[dev,cuda]"            # 加 CUDA 后端（cupy）
pip install -e ".[dev,frontend]"        # 加 torch.export 前端（torch 2.9–2.13）
```

`torch` 与 `cupy` 都是可选的：没有它们时，对应的测试组自动跳过，其余用例
必须全绿。**任何"因为没装依赖而失败"都不是可接受的跳过理由**——该跳过就跳过，
该拒绝就抛带原因的异常。

## 跑测试

```bash
python -m unittest discover -s tests -t .        # 全量
python -m unittest tests.test_zero -q            # 单文件
python -m unittest tests.test_nccl.TestCommValidation -v   # 单个类
```

本地基线见 [REMIND.md](REMIND.md)（数量与跳过数）。判定标准不是"没有 failure"，
而是**没有 error、没有意外的 skip 增长**。新增跳过必须在用例的
`skipUnless` 理由里说清缺少什么。

覆盖率的运行方式与 CI 一致：

```bash
python -m coverage run -m unittest discover -s tests -t .
python -m coverage report
```

## 静态检查

```bash
python -m ruff check .
python -m build && python -m twine check dist/*
```

ruff 只开 `E9` + `F`（语法错误、未定义 / 未使用名），不做风格门禁：风格类规则
会制造大量与正确性无关的改动。想加新的规则请先在 issue 里讨论。

## 代码约定

1. **中文注释，讲"为什么不做"。** 只描述"做了什么"的注释没有价值；真正需要
   记录的是取舍、边界与反例。
2. **错误信息点名具体项。** "不支持的输入"没有用；要写清哪个 dtype、哪个
   形状、哪个算子，以及该走哪条路（例如"跨 world_size 续训请先用
   `resume_shard()` 重分片"）。
3. **不静默降级。** 后端能力表外的输入直接拒绝；有损优化默认关闭。
4. **新能力先有语义，再有优化。** 参考后端是规范的唯一定义，优化后的结果必须
   能与之逐位（或按容差）对上。
5. **测试跟着能力走。** 新算子 → 一致性用例 + 反例；新后端 → `capabilities`
   与拒绝面；性能优化 → 关掉优化的对照用例。
6. **性能数字标口径。** 端到端 / 设备侧 / 纯算必须写清，训练对照要先核对损失
   与梯度，再比时间（见 [BENCHMARKS.md](BENCHMARKS.md) 第 1 节与第 10 节）。

## 提交 issue

用仓库的 issue 模板，并附上：

- `python -c "from aetherflow import get_backend; b = get_backend(); print(type(b).__name__); print(b.capabilities)"`
  的输出（很多"不支持"问题在这里就能定性）；
- 最小可复现样例（一个图或一个模型定义）；
- 完整报错栈，以及它是**第一次**出现还是曾经通过。

安全相关问题不要开公开 issue，也不要在 issue 里贴可利用细节；请先通过仓库
主页的维护者联系方式私下报告。

## Pull Request

- **一个 PR 只做一件事。** 代码与文档可以同 PR，但不要顺带重构无关模块。
- 说明"改了什么 / 为什么 / 怎么验证"，附命令与输出摘要。
- 行为变化必须更新 `DESIGN.md` 的对应小节（编号顺延，写清结论与"为什么"）；
  面向用户的用法变化同步更新 `README.md` / `QUICKSTART.md`。
- 性能类改动必须给同机、同口径的对照；不要只给加速比。
- 新增公开对象（函数 / 类 / 异常）要进 `__all__` 并在模块 docstring 里说明
  边界；删除或改名要说明迁移路径。
- 提交信息用前缀：`feat:` / `fix:` / `docs:` / `test:` / `perf:` / `build:`，
  正文用中文，说清影响面。

## 许可

提交即表示你同意以本仓库的 [LICENSE](LICENSE) 授权你的贡献。
