"""Plot new first replies and their actual verification counts."""
from pathlib import Path
import math
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from spec_policy import audit


def render(path):
    report=audit()
    grouped={(r["workload"],arm):r for arm in ("old","new") for r in report["details"][arm]}
    drift={x[1]for x in report["comparisons"]["old_to_new"]["differences"]if x[0]=="code"}
    ink,sub,before,after,goal="#162F48","#475E72","#41658F","#007D70","#9F3F16"
    fig=plt.figure(figsize=(13.6,6.5),facecolor="white")
    fig.text(.044,.926,"How many DSpark proposals should DeepSeek verify?",color=ink,size=19,weight="bold")
    fig.text(.044,.865,"One S4000    /    132K conversation → first coding request    /    128 output tokens    /    No prompt reuse",color=sub,size=12)
    a=fig.add_axes([.225,.222,.32,.535])
    b=fig.add_axes([.664,.222,.285,.535])
    for ax,number,title in [(a,0,"Decode speed  ·  tokens/s"),(b,1,"Target passes  ·  fewer is better")]:
        vals=[r["code"]["median_decode_tokens_s"] if number==0 else r["counters"]["passes"] for r in grouped.values()]
        lo=int(min(vals+[30] if number==0 else vals))-2
        hi=math.ceil(max(vals+[31] if number==0 else vals))+2
        ax.set_xlim(lo,hi)
        ax.set_ylim(-.38,6.9)
        ax.set_xticks(list(range(lo+1,hi,2 if hi-lo<=16 else 3)))
        ax.set_yticks([])
        ax.tick_params(axis="x",colors=sub,length=0,pad=6,labelsize=10)
        ax.grid(axis="x",color="#E6EDF3",lw=1)
        ax.spines[:].set_visible(False)
        ax.set_title(title,loc="left",size=12,color=ink,weight="bold",pad=14)
        if number==0:
            ax.axvline(31,ls=(0,(3,4)),color=goal,lw=1.55,zorder=1)
            ax.text(31,6.62,"31 goal",ha="center",va="center",color=goal,fontsize=10,backgroundcolor="white")
        for y in (4.36,2.06):ax.axhline(y,color="#D8E5EF",lw=1)
        for i,label in enumerate(("Python","Rust","Go"),1):
            for delta,(arm,tag,tint) in enumerate([("old","Previous",before),("new","New",after)]):
                row=grouped[f"j{i:02}",arm]
                y=5.98-(i-1)*2.30-delta*.91
                if not number:
                    ax.text(-.324,y,tag,transform=ax.get_yaxis_transform(),color=tint,va="center",fontsize=11)
                    if not delta:
                        ax.text(-.565,y,label,transform=ax.get_yaxis_transform(),color=ink,weight="bold",va="center",fontsize=12)
                        ax.text(-.565,y-.86,str(row["inputs"])+" input",transform=ax.get_yaxis_transform(),color=sub,va="center",fontsize=10)
                v=row["code"]["median_decode_tokens_s"] if not number else row["counters"]["passes"]
                left=(not number and 28.6<v<31)
                ax.plot(v,y,marker="o",markersize=9,linestyle="none",color=tint,zorder=2)
                ax.annotate(f"{v:.2f}" if not number else str(v),(v,y),textcoords="offset points",
                            xytext=(-10 if left else 10,0),va="center",ha="right" if left else "left",
                            weight="bold",color=tint,fontsize=11)
    fig.add_artist(Rectangle((.035,.028),.935,.113,transform=fig.transFigure,facecolor="#F0F6F9",edgecolor="none"))
    fig.text(.05,.100,"One observation per prompt and policy. The previous policy is the control on the same compute build.",size=11,color=ink)
    note="Texts match for all three questions. The installed reference and the two development questions are excluded."
    if drift:note="Different output on "+", ".join(["Python","Rust","Go"][i-1] for i in sorted(drift))+". Compare those raw timings with caution."
    fig.text(.05,.058,note,color=sub,size=10.7)
    fig.savefig(path,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    render(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"docs/spec-policy.png")
