"""Week 17 chart: step time of every configuration, and the training loss of the baseline against the final configuration.
Usage on the Mac: uv run --with matplotlib python scripts/plot_project.py out/week17/project.json <out.png>"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

SURFACE, TEXT, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
LABELS = {"baseline": "基线", "fused AdamW": "只用 fused AdamW", "bfloat16": "只用 BF16", "torch.compile": "只用 torch.compile", "all": "全部优化", "all + full recomputation": "全部优化 + 每层重计算"}


def available_fonts():
    names = {font.name for font in font_manager.fontManager.ttflist}
    return [name for name in ("PingFang SC", "Hiragino Sans GB", "Arial Unicode MS") if name in names]


def style():
    plt.rcParams.update({"font.family": available_fonts() or ["Arial"], "axes.unicode_minus": False, "font.size": 11, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": MUTED, "ytick.color": TEXT, "axes.titlecolor": TEXT, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def draw(report, path):
    variants = report["speed"]["variants"]
    names = list(variants)
    base_ms = variants["baseline"]["step_ms"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160, gridspec_kw={"width_ratios": [1.1, 1]})
    positions = range(len(names))
    colours = ["#257de0" if name != "all" else "#f47230" for name in names]
    left.barh(positions, [variants[name]["step_ms"] for name in names], color=colours, height=0.55)
    left.set_yticks(list(positions))
    left.set_yticklabels([LABELS[name] for name in names])
    left.invert_yaxis()
    left.set_xlabel("一步的 GPU 时间（毫秒，越短越好）")
    left.set_title("每个配置的一步耗时")
    left.set_xlim(0, base_ms * 1.22)
    left.xaxis.grid(True, color=GRID)
    left.set_axisbelow(True)
    for spine in left.spines.values():
        spine.set_visible(False)
    for i, name in enumerate(names):
        left.text(variants[name]["step_ms"] + base_ms * 0.02, i, f"{variants[name]['step_ms']:.1f} ms（{variants[name]['tokens_per_s']:.0f} token/s）", va="center", fontsize=10, color=TEXT)
    training = report["training"]
    window = 20
    for name, colour, label, offset in (("baseline", "#257de0", "基线", 0.06), ("all", "#f47230", "全部优化", -0.06)):
        values = training[name]["loss_windows"]
        steps = [(i + 1) * window for i in range(len(values))]
        right.plot(steps, values, color=colour, linewidth=2, marker="o", markersize=5, label=label)
        right.text(steps[-1] + 6, values[-1] + offset, label, color=TEXT, va="center", fontsize=10)
    right.set_ylim(min(training["all"]["loss_windows"] + training["baseline"]["loss_windows"]) - 0.08, max(training["baseline"]["loss_windows"]) + 0.1)
    right.set_xlabel("训练步数（每 20 步取平均）")
    right.set_ylabel("训练损失")
    right.set_title("同样的 200 步、同样的数据：训练损失")
    right.grid(True, color=GRID)
    right.set_axisbelow(True)
    for spine in right.spines.values():
        spine.set_visible(False)
    right.set_xlim(0, report["steps"] * 1.22)
    fig.suptitle(f"第 17 周综合项目：{report['device']}，batch {report['batch']} × 序列 {report['seq_len']}", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)


def main():
    with open(sys.argv[1]) as handle:
        report = json.load(handle)
    style()
    draw(report, sys.argv[2])


if __name__ == "__main__":
    main()
