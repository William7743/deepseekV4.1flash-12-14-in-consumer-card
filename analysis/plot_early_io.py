"""Chart only the timing arms that produced identical outputs on each prompt."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from early_io import audit


def draw(dst):
    studies = audit()
    for st in studies:
        for key, group in st["comparisons"].items():
            if key.startswith("late_") and group["differences"]:
                raise ValueError("comparison changed")
    data = {x["tag"]:x for s in studies for x in s["records"]}
    series = [
        (7.2, "Python", "Normal", "q1xlate"),
        (6.2, "", "Early", "q1xnew"),
        (4.55, "Rust", "Normal", "q2xlate"),
        (3.55, "", "Early", "q2xnew"),
        (1.9, "Go", "Normal", "r3xlate"),
        (.9, "", "Early", "r3xnew"),
        (-.1, "", "Helpers", "r3xflow"),
    ]
    colors = {"Normal":"#325789", "Early":"#077E74", "Helpers":"#AD5622"}
    ink,sub = "#112E48","#4F6173"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    fig=plt.figure(figsize=(12.9,6.5), facecolor="white")
    fig.text(.045,.925,"When should the server request expert weights?",size=20,color=ink,weight="bold")
    fig.text(.045,.87,"First coding reply following a 132K conversation   /   One S4000   /   128 output tokens",size=12,color=sub)
    left=fig.add_axes([.254,.21,.292,.545])
    right=fig.add_axes([.643,.21,.287,.545])
    for ax,lim,ticks,title,field in (
        (left,(23.5,31.8),[24,26,28,30],"Decode speed  ·  tokens/s","median_decode_tokens_s"),
        (right,(8.,9.6),[8,8.5,9,9.5],"Full reply  ·  seconds","median_http_s")):
        ax.set_title(title,loc="left",fontsize=12,color=ink,weight="bold",pad=13)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_ylim(-.67,7.79)
        ax.set_yticks([])
        ax.tick_params(axis="x",labelsize=10,color="#B8C9D6",labelcolor=sub,length=0,pad=5)
        ax.spines[:].set_visible(False)
        for tick in ticks: ax.axvline(tick,color="#E6EDF3",lw=1,zorder=0)
        for sep in (5.37,2.73):ax.axhline(sep,color="#D8E5ED",lw=1)
        if ax is left:
            ax.axvline(31,color="#A8393E",ls=(0,(4,4)),lw=1.4,zorder=0)
            ax.text(31,7.48,"31 goal",ha="center",va="center",fontsize=10,color="#A8393E",backgroundcolor="white")
        for y,language,kind,tag in series:
            if ax is left:
                if language:
                    ax.text(-.717,y,language,color=ink,fontsize=12,weight="bold",va="center",
                            transform=ax.get_yaxis_transform(),clip_on=False)
                ax.text(-.361,y,kind,color=colors[kind],va="center",ha="left",
                        transform=ax.get_yaxis_transform(),clip_on=False)
            value=data[tag]["coding"][field]
            ax.plot(value,y,"o",color=colors[kind],markersize=9)
            ax.annotate(f"{value:.2f}", (value,y),xytext=(10,0),textcoords="offset points",
                        va="center",color=colors[kind],weight="bold")
    fig.add_artist(Rectangle((.04,.028),.921,.102,transform=fig.transFigure,color="#F2F6FA",lw=0))
    fig.text(.052,.092,"Normal and early use the same candidate build for each question. Helpers submit reads from six extra threads.",size=10.6,color=ink)
    fig.text(.052,.053,"Go was a separate follow-up. Each row is one reply. All compared outputs match. The installed service is excluded.",size=10.3,color=sub)
    fig.savefig(dst,dpi=156)
    plt.close(fig)


if __name__=="__main__":
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"docs/early-io.png")
