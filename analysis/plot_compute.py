"""Visualize only the precommitted first questions for the same-stack comparison."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from compute import audit


def draw(path):
    result = audit()
    compare = result["comparisons"]["control_to_new"]
    if compare["differences"]:
        raise ValueError("Check different outputs before plotting a matched comparison")
    trials={r["tag"]:r for r in result["measurements"]}
    labels = ["Python","Rust","Go"]
    ink,base,main,muted,goal="#132E48","#456391","#007665","#50677A","#9E4117"
    fig=plt.figure(figsize=(13.2,6.65), facecolor="white")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    fig.text(.044,.927,"First coding reply after a 132K conversation",fontsize=20,color=ink,weight="bold")
    fig.text(.044,.865,"DeepSeek V4.1 Flash 1214   /   One MTT S4000   /   128 output tokens per reply   /   Zero cached prompt tokens",
             color=muted,fontsize=11.4)
    axes=[fig.add_axes([.237,.23,.308,.516]),fig.add_axes([.632,.23,.313,.516])]
    rates=[trials[f"k{i}x{tag}"]["code"]["median_decode_tokens_s"] for i in (1,2,3)
           for tag in ("control","new")]
    times=[trials[f"k{i}x{tag}"]["code"]["median_http_s"] for i in (1,2,3)
           for tag in ("control","new")]
    xmin=min(29,int(min(rates))-1)
    xmax=max(33,int(max(rates))+3)
    tmin=min(times)-.24
    tmax=max(times)+.50
    for idx,ax in enumerate(axes):
        if idx==0:
            ax.set_xlim(xmin,xmax)
            ax.set_xticks(range(xmin+1,xmax,2 if xmax-xmin<14 else 3))
            ax.axvline(31,ls=(0,(4,4)),color=goal,lw=1.5,zorder=0)
            ax.text(31,6.54,"31 goal",ha="center",color=goal,fontsize=10,backgroundcolor="white")
            ax.set_title("Decode speed  ·  tokens/s",loc="left",color=ink,pad=15,weight="bold")
        else:
            ax.set_xlim(tmin,tmax)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.set_title("Complete reply  ·  seconds",loc="left",color=ink,pad=15,weight="bold")
        ax.set_ylim(-.15,6.8)
        ax.tick_params(axis="x",labelsize=10,length=0,pad=6,labelcolor=muted)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",color="#E6EDF3",lw=1,zorder=-1)
        for y in (2.13,4.4):ax.axhline(y,color="#D9E5EF",lw=1)
        for i,label in enumerate(labels,1):
            for k,(mode,who,color) in enumerate([("control","Control",base),("new","Optimized",main)]):
                y=5.98-(i-1)*2.27-.9*k
                row=trials[f"k{i}x{mode}"]
                r=row["code"]["median_http_s" if idx else "median_decode_tokens_s"]
                if idx==0:
                    if k==0:
                        ax.text(-.615,y,label,va="center",color=ink,weight="bold",size=12,transform=ax.get_yaxis_transform())
                        ax.text(-.615,y-.82,f'{row["inputs"]} input',va="center",color=muted,size=10,transform=ax.get_yaxis_transform())
                    ax.text(-.368,y,who,va="center",color=color,transform=ax.get_yaxis_transform())
                ax.plot(r,y,"o",color=color,ms=9)
                before = idx==0 and 28.5<r<31
                ax.annotate(f"{r:.2f}",(r,y),xytext=(-10 if before else 10,0),
                            textcoords="offset points",ha="right" if before else "left",
                            color=color,weight="bold",va="center")
    fig.add_artist(Rectangle((.037,.042),.924,.105,transform=fig.transFigure,facecolor="#F2F6FA",edgecolor="none"))
    fig.text(.05,.107,"Each point is one new request in a fresh process. Both arms use the same libraries and draft policy.",color=ink,size=10.8)
    fig.text(.05,.068,"Outputs and draft counts match on all three questions. The installed profile and development question are excluded.",color=muted,size=10.4)
    fig.savefig(path,dpi=162)
    plt.close(fig)


if __name__=="__main__":
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"docs/compute.png")
