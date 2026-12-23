"""Plot the measured operators on a Roofline chart. Usage: python scripts/plot_roofline.py roofline.json out.png"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SURFACE, TEXT, MUTED, GRID, REFERENCE = "#ffffff", "#191919", "#666666", "#e6e6e6", "#9c9c9c"
SERIES = (
    ("矩阵乘法，float32", "float32", "matmul", "#257de0"),
    ("矩阵乘法，TF32", "tf32", "matmul", "#f47230"),
    ("逐元素算子", "float32", "elementwise", "#00b894"),
)
# (dtype, operator name) -> (label, horizontal and vertical offset in points, alignment)
LABELS = {
    ("float32", "线性层 512→1536（w1、w3）"): ("线性层 512→1536", (10, 0, "left")),
    ("tf32", "线性层 512→1536（w1、w3）"): ("线性层 512→1536", (10, 0, "left")),
    ("tf32", "线性层 512→128（wk、wv）"): ("线性层 512→128", (9, -2, "left")),
    ("tf32", "注意力分数 q @ kᵀ"): ("注意力分数", (9, -9, "left")),
    ("float32", "softmax"): ("softmax", (9, 0, "left")),
    ("float32", "缩放与因果掩码"): ("缩放与掩码", (0, -14, "center")),
    ("float32", "RMSNorm"): ("RMSNorm", (9, -4, "left")),
    ("float32", "RoPE（q 和 k 各一次）"): ("RoPE", (9, -6, "left")),
    ("float32", "残差相加"): ("残差相加", (-9, 5, "right")),
}
# 交叉熵只搬运 8 MB，耗时由 kernel 启动决定，它的算术强度也没有可靠的算法，不画在图上。
NOT_PLOTTED = ("交叉熵",)


def main():
    report = json.loads(Path(sys.argv[1]).read_text())
    peaks = report["peaks"]
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=170)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    per_byte = peaks["bandwidth"] / 1e12  # TFLOPS for one FLOP/Byte
    x = np.logspace(np.log10(0.003), 3, 600)
    tf32_peak, fp32_peak = peaks["matmul_tf32"] / 1e12, peaks["matmul_fp32"] / 1e12
    ax.plot(x[x * per_byte <= tf32_peak], per_byte * x[x * per_byte <= tf32_peak], color=REFERENCE, lw=2)
    ax.hlines(fp32_peak, fp32_peak / per_byte, 1000, color=REFERENCE, lw=2)
    ax.hlines(tf32_peak, tf32_peak / per_byte, 1000, color=REFERENCE, lw=2)
    ax.text(1500, fp32_peak * 1.5, "float32 算力上限 %.2f TFLOPS" % fp32_peak, ha="right", va="bottom", color=MUTED, fontsize=10)
    ax.text(1500, tf32_peak * 1.5, "TF32 算力上限 %.2f TFLOPS" % tf32_peak, ha="right", va="bottom", color=MUTED, fontsize=10)
    ax.text(0.06, per_byte * 0.06 * 0.62, "带宽上限 %.0f GB/s" % (peaks["bandwidth"] / 1e9), ha="center", va="top", color=MUTED, fontsize=10)
    for peak in (fp32_peak, tf32_peak):
        ridge = peak / per_byte
        ax.vlines(ridge, 0.008, peak, color=GRID, lw=1, linestyles="dotted")
        ax.text(ridge, 0.0093, "脊点 %.1f" % ridge, ha="center", va="bottom", color=MUTED, fontsize=10)

    for label, dtype, group, color in SERIES:
        rows = [r for r in report["operators"] if r["dtype"] == dtype and r["group"] == group]
        ax.scatter([r["intensity"] for r in rows], [r["tflops"] for r in rows], s=75, color=color, edgecolor=SURFACE, linewidth=2, zorder=3, label=label)
        for r in rows:
            if r["name"] in NOT_PLOTTED:
                continue
            if (dtype, r["name"]) in LABELS:
                text, (dx, dy, ha) = LABELS[(dtype, r["name"])]
                ax.annotate(text, (r["intensity"], r["tflops"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", color=TEXT, fontsize=10)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.04, 1500)
    ax.set_ylim(0.008, 60)
    ax.set_xticks([0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(["0.1", "1", "10", "100", "1000"])
    ax.set_yticks([0.01, 0.1, 1, 10])
    ax.set_yticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xlabel("算术强度（FLOP/Byte）", color=TEXT, fontsize=11)
    ax.set_ylabel("实测性能（TFLOPS）", color=TEXT, fontsize=11)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(sys.argv[2], facecolor=SURFACE)


if __name__ == "__main__":
    main()
