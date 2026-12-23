"""Stacked bars of GPU time per kernel kind in one training step. Usage: python scripts/plot_precision.py out/week7/precision.json out.png"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

SURFACE, TEXT, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
# Categorical slots 1-4 of the validated default palette, in fixed order.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
LABELS = ("矩阵乘", "融合 kernel", "逐元素运算和复制", "其他")
FONT = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]


def parts(row):
    ms = row["ms"]
    return [ms["matmul"], ms["fused"], ms["elementwise"] + ms["copy"], ms["softmax"] + ms["reduction"] + ms["attention"] + ms["other"]]


def main():
    report = json.load(open(sys.argv[1]))
    rows = report["kernel_time"]
    names = [f"{'torch.compile' if row['compiled'] else 'eager'}\n{row['precision']}" for row in rows]
    available = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [font for font in FONT if font in available]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    left = [0.0] * len(rows)
    for index, (label, color) in enumerate(zip(LABELS, COLORS)):
        values = [parts(row)[index] for row in rows]
        ax.barh(names, values, left=left, color=color, label=label, height=0.6, edgecolor=SURFACE, linewidth=1.5)
        for position, (value, start) in enumerate(zip(values, left)):
            if value >= 12:
                ax.text(start + value / 2, position, f"{value:.1f}", ha="center", va="center", color="#ffffff", fontsize=9)
        left = [start + value for start, value in zip(left, values)]
    for position, row in enumerate(rows):
        ax.text(row["total_ms"] + 2, position, f"合计 {row['total_ms']:.1f} ms", va="center", color=TEXT, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(row["total_ms"] for row in rows) * 1.16)
    ax.set_xlabel("每个训练步的 GPU 时间 (ms)", color=MUTED)
    ax.set_title("融合与降低精度对各类 kernel 时间的影响", color=TEXT, fontsize=12, loc="left")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(sys.argv[2], facecolor=SURFACE)


if __name__ == "__main__":
    main()
