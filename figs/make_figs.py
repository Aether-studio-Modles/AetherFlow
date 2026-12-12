"""生成 PAPER.md 用的三张图（架构、一致性、性能）。

用法：python figs/make_figs.py（在仓库根目录下）。
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    layers = [
        ("前端", "torch.export 子集 / 构图糖 / 动态执行", 5.1),
        ("高层语义 IR", "张量类型（含符号维）/ verifier / JSON 序列化", 3.9),
        ("中层优化 IR", "DCE / CSE / 简化 / 常量折叠 / 三条融合 / 逐元素链", 2.7),
        ("下层内核", "语法级 IR（表达式 / 语句 / C 打印器 / 方言）→ NVRTC / hipRTC", 1.5),
        ("后端插件", "参考（numpy，唯一真值）/ CUDA / HIP", 0.3),
    ]
    colors = ["#e8f0fe", "#d2e3fc", "#b6d4fe", "#9bc0fb", "#7fb3f7"]
    for (name, desc, y), color in zip(layers, colors):
        box = FancyBboxPatch(
            (0.3, y),
            9.4,
            1.0,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=color,
            ec="#4a7fd4",
            lw=1.2,
        )
        ax.add_patch(box)
        ax.text(0.6, y + 0.5, name, fontsize=12, weight="bold", va="center")
        ax.text(2.9, y + 0.5, desc, fontsize=9.5, va="center")
    plt.tight_layout()
    plt.savefig("figs/architecture.png", dpi=200)
    plt.close(fig)


def conformance() -> None:
    backends = ["参考后端", "CUDA", "HIP"]
    executed = [193, 190, 182]
    refused = [0, 3, 10]
    failed = [0, 0, 0]
    x = np.arange(3)
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x - w, executed, w, label="executed", color="#4a7fd4")
    ax.bar(x, refused, w, label="refused（显式拒绝）", color="#f0a54a")
    ax.bar(x + w, failed, w, label="failed", color="#d9534f")
    ax.set_xticks(x)
    ax.set_xticklabels(backends)
    ax.set_ylabel("用例数")
    ax.set_title("跨后端一致性：executed / refused / failed")
    ax.legend()
    ax.set_ylim(0, 220)
    for i, value in enumerate(executed):
        ax.text(i - w, value + 3, str(value), ha="center", fontsize=9)
    for i, value in enumerate(refused):
        if value:
            ax.text(i, value + 3, str(value), ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("figs/conformance.png", dpi=200)
    plt.close(fig)


def performance() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].bar(["融合前", "融合后"], [0.919, 0.185], color=["#9bc0fb", "#4a7fd4"])
    axes[0].set_title("8 层卷积链（ms）")
    axes[0].set_ylabel("每步耗时（ms）")
    axes[0].text(0, 0.919 + 0.02, "0.919", ha="center", fontsize=9)
    axes[0].text(1, 0.185 + 0.02, "0.185", ha="center", fontsize=9)

    axes[1].bar(["AetherFlow\nWinograd", "cuDNN 9"], [0.029, 0.064],
                color=["#4a7fd4", "#9bc0fb"])
    axes[1].set_title("c8 卷积（ms）")
    axes[1].set_ylabel("每步耗时（ms）")
    axes[1].text(0, 0.029 + 0.002, "0.029", ha="center", fontsize=9)
    axes[1].text(1, 0.064 + 0.002, "0.064", ha="center", fontsize=9)

    axes[2].bar(
        ["HIP 前", "HIP 后", "A800 前", "A800 后"],
        [5.90, 0.83, 1.66, 0.40],
        color=["#9bc0fb", "#4a7fd4", "#9bc0fb", "#4a7fd4"],
    )
    axes[2].set_title("transformer 块图重放（ms）")
    axes[2].set_ylabel("每步耗时（ms）")
    for i, value in enumerate([5.90, 0.83, 1.66, 0.40]):
        axes[2].text(i, value + 0.1, f"{value:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("figs/performance.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    conformance()
    performance()
    print("figs/architecture.png  figs/conformance.png  figs/performance.png")
