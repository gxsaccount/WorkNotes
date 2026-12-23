"""Plot step time against peak memory for the recomputation modes. Usage: python scripts/plot_checkpoint.py activation.json out.png"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

SURFACE, TEXT, MUTED, GRID, SERIES = "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0"
LABELS = {"none": "不重计算", "ffn": "只重算前馈网络", "attention": "只重算注意力", "alternate": "每隔一层重算整层", "full": "每层都重算"}
# Offset in points, so that labels do not overlap where two modes save the same memory.
OFFSETS = {"none": (10, 0), "ffn": (10, 6), "attention": (10, -8), "alternate": (10, 0), "full": (10, 0)}
ORDER = ("none", "ffn", "attention", "alternate", "full")


def main():
    report = json.loads(Path(sys.argv[1]).read_text())
    configs = list(report["modes"])
    fig, axes = plt.subplots(1, len(configs), figsize=(6.2 * len(configs), 5.6), dpi=170, squeeze=False)
    for ax, config in zip(axes[0], configs):
        fig.patch.set_facecolor(SURFACE)
        ax.set_facecolor(SURFACE)
        rows = {row["mode"]: row for row in report["modes"][config]}
        baseline = rows["none"]
        points = [rows[mode] for mode in ORDER if mode in rows and not rows[mode].get("oom")]
        xs = [p["peak_gb"] for p in points]
        ys = [(p["step_ms"] / baseline["step_ms"] - 1) * 100 for p in points]
        ax.scatter(xs, ys, s=80, color=SERIES, edgecolor=SURFACE, linewidth=2, zorder=3)
        for mode, x, y in zip([p["mode"] for p in points], xs, ys):
            ax.annotate(LABELS[mode], (x, y), xytext=OFFSETS[mode], textcoords="offset points", ha="left", va="center", color=TEXT, fontsize=11)
        batch, seq = config.split("x")
        ax.set_title("batch {}，序列长度 {}".format(batch, seq), color=TEXT, fontsize=13, loc="left")
        ax.set_xlabel("峰值显存 (GB)", color=MUTED, fontsize=11)
        ax.set_ylabel("步时间变化", color=MUTED, fontsize=11)
        ax.set_xlim(0, max(xs) * 1.32)
        ax.set_ylim(-3, max(ys) * 1.18)
        ax.yaxis.set_major_formatter(lambda value, _: "{:+.0f}%".format(value))
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    fig.savefig(sys.argv[2], facecolor=SURFACE)
    print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
