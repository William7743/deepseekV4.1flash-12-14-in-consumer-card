"""Plot the archived stream measurements. Requires Matplotlib."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from async_experts import audit


def render(path):
    trial = audit()
    if not trial["comparable"]:
        raise ValueError("cannot plot mismatched workloads")
    names = ["Python", "Rust", "Go", "TypeScript"]
    ink, color, warm = "#132F45", "#007967", "#AD4626"
    gray, grid = "#506879", "#DDE6EA"
    fig = plt.figure(figsize=(13.5, 6.25), facecolor="white")
    fig.text(.055, .91, "SINGLE USER    /    MTT S4000    /    FIRST UNSEEN CODING REPLY",
             color=color, size=11, weight="bold")
    fig.text(.055, .817, "The replies finished sooner, but pauses grew longer",
             color=ink, size=23, weight="bold")
    fig.text(.055, .752, "Each row compares identical text from two fresh processes after the same long conversation.",
             color=gray, size=12.5)
    axes = [fig.add_axes([a, .215, .32, .39]) for a in (.195, .612)]
    for ax, key, title, tone, lim, unit, digits in (
            (axes[0], "median_http_s", "Time to complete the reply", color, (8.18, 10.36), "s", 2),
            (axes[1], "pooled_p95_gap_ms", "95th percentile of gaps", warm, (194, 223.5), "ms", 1)):
        ax.set_xlim(*lim)
        ax.set_ylim(-.5, 3.5)
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontsize=13.5, pad=11, weight="bold", color=ink)
        for i, data in enumerate(trial["questions"]):
            y = 3 - i
            a, b = data["base"][key], data["new"][key]
            if ax is axes[0]:
                ax.text(-.44, y, names[i], transform=ax.get_yaxis_transform(),
                        va="center", fontsize=13, color=ink, weight="bold")
            ax.plot(lim, [y, y], color=grid, lw=1.1, zorder=0)
            ax.plot([a, b], [y, y], color=tone, lw=3)
            ax.plot(a, y, "o", mfc="white", mec=gray, mew=1.8, ms=9)
            ax.plot(b, y, "o", color=tone, ms=9)
            for x, col, bold in [(a, gray, False), (b, tone, True)]:
                left = x == min(a,b)
                ax.annotate(f"{x:.{digits}f} {unit}", xy=(x,y), xytext=(-9 if left else 9, 0),
                            textcoords="offset points", ha="right" if left else "left", va="center",
                            weight="bold" if bold else "normal", color=col, fontsize=11,
                            bbox={"fc":"white", "ec":"none", "pad":1.8})
    fig.text(.055,.133,"○  Installed build",fontsize=12,color=gray)
    fig.text(.25,.133,"●  Combined candidate",fontsize=12,color=ink,weight="bold")
    fig.text(.55,.133,"Lower is better in both columns.",fontsize=12,color=gray)
    fig.text(.055,.056,"128 output tokens per reply   ·   127 intervals per stream   ·   P95 uses nearest rank   ·   Complete time includes first-text wait",
             fontsize=10.5,color=gray)
    fig.savefig(path,dpi=144,metadata={"Software":"Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    render(Path(__file__).resolve().parents[1] / "docs" / "async-experts.png")
