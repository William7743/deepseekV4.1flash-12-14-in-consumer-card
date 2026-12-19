"""Paired single-user results. Distinct questions in each intervention."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from rattle_policy import audit as gate_audit
from rattle_reserve import audit as cache_audit

ROOT=Path(__file__).resolve().parents[1]
INK="#102C45"
SUB="#475F73"
OLD="#466687"
NEW="#007969"
GOAL="#A74113"


def render(path):
    gate,cache=gate_audit(),cache_audit()
    fig=plt.figure(figsize=(14,8.35),facecolor="white")
    fig.text(.045,.938,"The first coding request after 132K tokens",size=22,weight="bold",color=INK)
    fig.text(.046,.892,"Single MTT S4000    /    DeepSeek V4.1 Flash 1214 + DSpark    /    128 output tokens    /    One run per configuration",color=SUB,size=12)
    fig.text(.046,.835,"CLIENT DECODE     tokens/s",color=INK,size=11,weight="bold")
    for x,c,label in ((.47,OLD,"Matched control"),(.65,NEW,"Candidate"),(.79,GOAL,"31 tokens/s target")):
        fig.add_artist(plt.Line2D([x,x+.025],[.844,.844],linewidth=2.6,linestyle="--" if c==GOAL else "-",color=c,transform=fig.transFigure))
        fig.text(x+.032,.835,label,color=c,size=11)
    low=min(d["code"]["median_decode_tokens_s"] for t in (gate,cache) for k in ("old","new") for d in t["details"][k])
    high=max(d["code"]["median_decode_tokens_s"] for t in (gate,cache) for k in ("old","new") for d in t["details"][k])
    start=min(20,int(low)-2)
    end=max(35,int(high)+4)
    for j,(data,name,summary) in enumerate([
        (gate,"01   Fifth-token gate","Same cost policy, with the gate off or on"),
        (cache,"02   Host expert cache","Same gate, with standard or expanded buffers")
    ]):
        x=.044+j*.474
        box=FancyBboxPatch((x,.208),.437,.566,boxstyle="round,pad=0.008,rounding_size=.012",
                           transform=fig.transFigure,facecolor="#F5F8FB",edgecolor="#DCE6EE",linewidth=1,zorder=-2)
        fig.add_artist(box)
        fig.text(x+.013,.724,name,size=15,weight="bold",color=INK)
        fig.text(x+.013,.681,summary,color=SUB,size=10.7)
        ax=fig.add_axes([x+.086,.319,.335,.319],facecolor="none")
        ax.set_xlim(start,end)
        ax.set_ylim(-.5,2.58)
        ax.set_xticks(list(range(start,end+1,3)))
        ax.set_yticks([2,1,0],labels=["Python","Rust","Go"])
        ax.tick_params(axis="x",colors=SUB,length=0,pad=6,labelsize=10)
        ax.tick_params(axis="y",colors=INK,length=0,pad=10,labelsize=11)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x",color="#D7E1E9",linewidth=.75,zorder=-1)
        ax.axvline(31,color=GOAL,linestyle=(0,(3,3)),lw=1.7,zorder=1)
        for i in range(3):
            yy=2-i
            a,b=[data["details"][k][i]["code"]["median_decode_tokens_s"] for k in ("old","new")]
            ax.plot([a,b],[yy+.15,yy-.15],lw=1.5,color="#8FA6BA",zorder=2)
            for v,y,c in ((a,yy+.15,OLD),(b,yy-.15,NEW)):
                ax.plot(v,y,"o",color=c,ms=7.5,zorder=3)
                side=-1 if v>start+2 else 1
                ax.annotate(f"{v:.2f}",(v,y),xytext=(side*8,0),textcoords="offset points",
                            ha="right" if side<0 else "left",va="center",color=c,weight="bold",fontsize=10.5,bbox=dict(facecolor="#F5F8FB",edgecolor="none",pad=.65))
        pair=data["comparisons"]["old_to_new"]["code"]
        change=pair.get("rate_change_pct")
        txt=(f"Median change   {change:+.2f}%" if change is not None else "Text mismatch   /   compare with caution")
        fig.text(x+.014,.235,txt,size=11.5,color=INK,weight="bold")
        fig.text(x+.408,.235,f'{data["at_31"]}/3 at target',ha="right",size=11.5,color=GOAL,weight="bold")
    fig.add_artist(Rectangle((.036,.037),.928,.117,transform=fig.transFigure,facecolor="#EAF3F5",edgecolor="none"))
    fig.text(.055,.109,"Compare each candidate with the control in its own panel. Each trial uses different coding problems.",color=INK,size=11.5,weight="bold")
    fig.text(.055,.067,"Speed covers 127 token intervals. It excludes the wait for first text and the time to close the response body.",color=SUB,size=11)
    fig.savefig(path,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    render(ROOT/"docs/rattle.png")
