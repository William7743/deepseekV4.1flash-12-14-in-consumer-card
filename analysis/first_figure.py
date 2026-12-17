"""Generate the paired rate and time-to-answer plot from validated receipts."""

import argparse
from pathlib import Path

from first_report import heldout


def render(result, output):
    if not result["comparable"]:
        raise ValueError("comparison checks failed")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False}
    )
    ink, subtle, line = "#142c43", "#51667b", "#dce4ed"
    colors = {"control": "#71849a", "candidate": "#007b76"}
    fig = plt.figure(figsize=(13, 8.4), facecolor="white")

    def label(x, y, s, sz=10, color=ink, bold=False, align="left"):
        fig.text(
            x,
            y,
            s,
            fontsize=sz,
            color=color,
            ha=align,
            va="center",
            fontweight="bold" if bold else "normal",
        )

    fig.add_artist(
        Rectangle(
            (0.04, 0.914),
            0.005,
            0.053,
            transform=fig.transFigure,
            color=colors["candidate"],
            lw=0,
        )
    )
    label(0.055, 0.946, "First coding request after a long conversation", 20, bold=True)
    label(
        0.055,
        0.899,
        "DeepSeek V4.1 Flash 1214 Q2_K_S    /    1 MTT S4000    /    1 user    /    132,227 input tokens per long continuation",
        10,
        subtle,
    )
    label(0.055, 0.848, "●   Adaptive reference", 10, colors["control"], True)
    label(0.222, 0.848, "●   Balanced placement", 10, colors["candidate"], True)
    label(
        0.958,
        0.848,
        "Highlighted rows start a new process with only long traffic",
        9,
        subtle,
        align="right",
    )
    rows = result["cases"]
    for col, (key, title, unit) in enumerate(
        [
            ("median_decode_tokens_s", "Decode speed", "tokens/s  ·  higher is better"),
            ("median_ttot_s", "Full response time", "seconds  ·  lower is better"),
        ]
    ):
        x = 0.114 if col == 0 else 0.569
        w = 0.365 if col == 0 else 0.387
        label(x, 0.785, title, 13, ink, True)
        label(x + w, 0.785, unit, 9, subtle, align="right")
        ax = fig.add_axes([x, 0.186, w, 0.554])
        high = max(row[arm][key] for row in rows for arm in colors)
        limit = (
            max(33, int(high / 5 + 1.5) * 5) if col == 0 else int(high / 10 + 1.5) * 10
        )
        ax.set_xlim(0, limit)
        ax.set_ylim(11.6, -0.6)
        ax.set_xticks(range(0, limit + 1, 5 if col == 0 else 10))
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=9, length=0, pad=6, colors=subtle)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=line, linewidth=0.7, zorder=1)
        for i in (0, 6):
            ax.axhspan(i - 0.45, i + 0.45, color="#eaf5f4", lw=0, zorder=0)
        ax.axhline(5.5, color="#bccbd6", lw=1.0, zorder=1)
        if col == 0:
            ax.axvline(31, color="#bd5a18", linestyle=(0, (3, 3)), lw=1.3, zorder=2)
            ax.text(
                31,
                -0.73,
                "31 target",
                color="#ac4808",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        for i, row in enumerate(rows):
            if col == 0:
                ax.text(
                    -0.065,
                    i,
                    row["id"].upper(),
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    fontweight="bold",
                    color=ink,
                    fontsize=10,
                )
            a, b = (row[j][key] for j in ("control", "candidate"))
            ax.plot(
                [a, b],
                [i, i],
                color="#9aafbd",
                lw=2.3,
                solid_capstyle="round",
                zorder=2,
            )
            for arm, score, other in (("control", a, b), ("candidate", b, a)):
                right = score > other or (score == other and arm == "candidate")
                ax.scatter(
                    [score],
                    [i],
                    c=colors[arm],
                    s=53,
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=3,
                )
                ax.annotate(
                    f"{score:.1f}",
                    (score, i),
                    textcoords="offset points",
                    xytext=(8 if right else -8, 0),
                    ha="left" if right else "right",
                    va="center",
                    color=colors[arm],
                    fontweight="bold",
                    fontsize=9,
                )
        vals = [result["arms"][j]["coding"][key] for j in ("control", "candidate")]
        label(x, 0.109, "Median across 12 tasks", 10, subtle)
        label(x + w, 0.109, f"{vals[0]:.2f}  →  {vals[1]:.2f}", 13, ink, True, "right")
    label(
        0.055,
        0.044,
        "Each task appears once per system. Full time includes the wait for first text and HTTP completion. The separate slot restore precedes the long pair.",
        9,
        subtle,
    )
    fig.savefig(output, dpi=155, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    render(heldout(), a.output)
