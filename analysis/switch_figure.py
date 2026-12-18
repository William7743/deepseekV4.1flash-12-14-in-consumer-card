"""Render every first request, preserving the common zero and the 31 t/s target."""

from pathlib import Path
import argparse
from switch_intervals import read_test


def draw(output, zh=False):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.patches import Rectangle

    if zh:
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=r"C:\Windows\Fonts\msyh.ttc"
        ).get_name()
    report = read_test()

    def tr(en, cn):
        return cn if zh else en

    ink, muted, base, live, goal = "#152c45", "#4d6479", "#8398ac", "#087b70", "#a4531d"
    fig = plt.figure(figsize=(12, 5.5), facecolor="white")

    def text(x, y, s, size, color=ink, bold=False, ha="left"):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    text(
        0.04,
        0.93,
        tr("First coding reply after a long conversation", "长对话之后的首个代码请求"),
        19,
        bold=True,
    )
    text(
        0.04,
        0.85,
        tr(
            "One S4000    /    Fresh process per task and build    /    128 tokens generated    /    0 cached input tokens",
            "单张 S4000　·　每道题、每个版本均重启服务　·　实际输出 128 个 token　·　代码输入缓存命中为 0",
        ),
        11,
        muted,
    )
    text(0.04, 0.754, tr("Task", "任务"), 11, ink, True)
    text(
        0.236,
        0.754,
        tr("Mean interval, ms per token    ↓", "平均出字间隔（毫秒）  ↓"),
        11,
        ink,
        True,
    )
    text(
        0.845,
        0.754,
        tr("Before  /  after, tok/s", "原方案 / 新方案（token/s）"),
        10.5,
        ink,
        True,
        "center",
    )
    ax = fig.add_axes([0.236, 0.205, 0.479, 0.486])
    ax.set_xlim(0, 53)
    ax.set_ylim(0, 4)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.tick_params(axis="x", length=0, pad=5, labelsize=9, colors=muted)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5ebf0", lw=0.75)
    ax.axvline(1000 / 31, color=goal, linestyle=(0, (4, 3)), lw=1.15, zorder=4)
    text(
        0.236 + 0.479 * 1000 / 31 / 53,
        0.716,
        tr("31 tok/s = 32.26 ms", "31 token/s = 32.26 毫秒"),
        9,
        goal,
        True,
        "center",
    )
    names = tr(
        ["Python · Transpose", "Rust · Unique char", "Go · Duration", "TypeScript · Group"],
        ["Python · 矩阵转置", "Rust · 首个唯一字符", "Go · 时长解析", "TypeScript · 按首字符分组"],
    )
    for i, (case, name) in enumerate(zip(report["cases"], names)):
        y = 3.5 - i
        f = 0.205 + 0.486 * y / 4
        text(0.04, f, name, 10.5, ink, True)
        for k, color, off in [("base", base, 0.145), ("new", live, -0.145)]:
            z = case[k]["tpot_ms"]
            ax.barh(y + off, z, height=0.22, color=color, linewidth=0)
            ax.text(
                z + 0.65,
                y + off,
                f"{z:.2f}",
                color=muted if k == "base" else live,
                fontsize=9.5,
                fontweight="bold",
                va="center",
            )
        text(0.819, f, f"{case['base']['tokens_s']:.2f}", 12, muted, ha="right")
        text(0.845, f, "→", 12, muted, ha="center")
        text(0.871, f, f"{case['new']['tokens_s']:.2f}", 12, live, True)
    for x, c, t in [
        (0.04, base, tr("Previous", "原方案")),
        (0.18, live, tr("Optimized", "新方案")),
    ]:
        fig.add_artist(
            Rectangle((x, 0.087), 0.014, 0.023, transform=fig.transFigure, facecolor=c, linewidth=0)
        )
        text(x + 0.022, 0.098, t, 10, muted)
    text(
        0.344,
        0.098,
        tr(
            "Each pair matched on input, output, cache hits and draft counts.",
            "逐对核验了输入、输出、缓存命中数和草稿计数。仅测推理性能，未评测代码正确性。",
        ),
        10,
        muted,
    )
    fig.savefig(output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--zh", action="store_true")
    args = p.parse_args()
    draw(args.file, args.zh)
