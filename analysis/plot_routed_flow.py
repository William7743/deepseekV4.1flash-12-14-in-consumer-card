"""Render the controlled comparison from checked receipts, with Matplotlib."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from routed_flow import audit, require


def plot(target):
    results = audit()
    require(results["comparable"], "receipt comparison failed")
    rows = results["cases"]
    labels = ("Python", "Rust", "Go", "TypeScript")
    subjects = ("Merge lists", "Count runs", "Increasing segment", "Group scores")
    navy, teal, red, faint, second = "#102E42", "#007866", "#AC4828", "#DBE5E8", "#526B7C"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig = plt.figure(figsize=(13.6, 7.2), facecolor="white")
    ax = fig.add_axes([0.218, 0.241, .51, .493])
    fig.text(.043, .922, "SINGLE USER    /    MTT S4000    /    132K HISTORY", color=teal, weight="bold", fontsize=12)
    fig.text(.043, .841, "How fast was the first coding reply?", size=25, weight="bold", color=navy)
    fig.text(.043, .785, "Fresh process per question and build. Three long pairs first. No prompt tokens reused for code.", color=second, size=13)
    ax.set_xlim(20, 32)
    ax.set_ylim(-.48, 3.65)
    ax.axvline(31, lw=1.35, color=red, dashes=(4, 3))
    ax.text(31,3.49,"31 target", color=red,size=11, ha="center", weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.5})
    ax.grid(axis="x", color=faint, lw=.8)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.tick_params(axis="x", length=0, pad=8, colors=second)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    def column(x,y,label,color=navy,weight="normal",size=12,align="center"):
        ax.text(x,y,label,ha=align,va="center",color=color,fontweight=weight,fontsize=size,
                transform=ax.get_yaxis_transform(),clip_on=False)
    column(1.13,3.48,"Mean gap",second,"bold",11)
    column(1.34,3.48,"P95 gap",second,"bold",11)
    for i,row in enumerate(rows):
        left,right=row["base"],row["new"]
        a,b=left["median_decode_tokens_s"],right["median_decode_tokens_s"]
        require(20.25 < min(a,b) and max(a,b)<30,"adjust axes")
        y=3-i
        ax.plot([a,b],[y,y],color=teal,lw=3,zorder=2)
        ax.plot(a,y,'o',ms=10,mfc="white",mec=second,mew=2,zorder=3)
        ax.plot(b,y,'o',ms=10,mfc=teal,mec=teal,zorder=3)
        ax.text(a-.21,y,f"{a:.2f}",ha="right",va="center",size=12.5,color=second)
        ax.text(b+.21,y,f"{b:.2f}",ha="left",va="center",size=12.5,color=teal,weight="bold")
        column(-.34,y+.09,labels[i],navy,"bold",13,"left")
        column(-.34,y-.16,subjects[i],second,"normal",10.7,"left")
        column(1.13,y,f"{right['median_itl_ms']:.2f} ms",teal,"bold")
        column(1.34,y,f"{right['pooled_p95_gap_ms']:.1f} ms",navy)
    fig.text(.218,.13,"○  Previous build",color=second,fontsize=12.5)
    fig.text(.388,.13,"●  Candidate",color=teal,weight="bold",fontsize=12.5)
    fig.text(.543,.13,"Decode tokens per second",color=navy,fontsize=12.5)
    fig.text(.043,.049,"DeepSeek V4.1 Flash 1214 Q2_K_S   ·   128 output tokens   ·   Four draft positions   ·   Both gap columns show the candidate.",fontsize=10.4,color=second)
    fig.savefig(target,dpi=160,metadata={"Software":"Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(__file__).resolve().parents[1] / "docs/routed-flow.png")
