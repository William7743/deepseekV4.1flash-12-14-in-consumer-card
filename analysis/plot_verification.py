"""Measured speeds by individual problem, plus matched target-stage costs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from plot_rattle import ROOT, INK, SUB, OLD, NEW, GOAL
from verification_cost import compare_cost, fixed_profile
from verification import audit as verification
from verify_waits import audit as waits


def costs(report,path):
    result=compare_cost(report)
    metrics=result["means"]
    fig=plt.figure(figsize=(13.5,6.45),facecolor="white")
    fig.text(.05,.911,"What changed inside the target pass?",color=INK,size=21,weight="bold")
    fig.text(.051,.843,f'{result["matched"]} paired passes with matching position, width, accepted count and routed workload',color=SUB,size=12.8)
    x=[.05,.466,.625,.779,.949]
    for i,name in enumerate(("MEASURE","CONTROL","OPTIMIZED","CHANGE","FASTER")):
        fig.text(x[i],.735,name,ha="right" if i else "left",color=SUB,size=10.5,weight="bold")
    for j,(key,label) in enumerate([("graph","Whole target graph"),("route","Routed expert stage"),
                                      ("join","Leader collecting results"),("wait","Leader at OpenMP barriers")]):
        m=metrics[key]
        y=.636-.113*j
        if j%2==0:fig.add_artist(Rectangle((.04,y-.036),.919,.095,transform=fig.transFigure,
                                            facecolor="#F0F6F9",edgecolor="none",zorder=-2))
        fig.text(x[0],y,label,color=INK,weight="bold" if j==0 else "normal",size=13)
        for a,k,c in ((1,"control",OLD),(2,"candidate",NEW),(3,"mean_difference",INK)):
            value=m[k]
            label=(f"{value:+.2f}" if a==3 else f"{value:.2f}")+" ms"
            fig.text(x[a],y,label,color=c,weight="bold",size=12.7,ha="right")
        fig.text(x[4],y,f'{m["shorter"]} of {result["matched"]}',size=12.5,ha="right",color=INK)
    fig.text(.05,.144,"The rows overlap. The graph includes routed work, and the leader can wait inside a node.",color=INK,weight="bold",size=11.8)
    fig.text(.05,.084,"These paired timings describe the mechanism. The headline rates include every pass, including unmatched ones.",color=SUB,size=11.1)
    fig.savefig(path,dpi=150)
    plt.close(fig)


def requests(first,second,path):
    overview=fixed_profile()
    frame=plt.figure(figsize=(14,8.3),facecolor="white")
    frame.text(.05,.926,"First coding request after a 132K conversation",color=INK,size=22,weight="bold")
    frame.text(.05,.868,"DeepSeek V4.1 Flash 1214 + DSpark   /   One MTT S4000   /   Single client   /   128 output tokens per reply",color=SUB,size=12.5)
    labels=["Python  ·  dictionary updates","Rust  ·  digit validation","Go  ·  HTTP status classes",
            "Python  ·  split an amount","Rust  ·  Roman numerals","Go  ·  timetable lookup"]
    arms=[]
    for report,key in ((first,"new"),(second,"old")):
        for a,b in zip(report["details"]["base"],report["details"][key],strict=True):
            arms.append((a["code"]["median_decode_tokens_s"],b["code"]["median_decode_tokens_s"],
                         b["code"]["median_itl_ms"]))
    frame.text(.05,.785,"CLIENT DECODE     tokens/s",color=INK,size=11,weight="bold")
    for x,c,label in ((.375,OLD,"Installed"),(.522,NEW,"Optimized"),(.675,GOAL,"31 target")):
        frame.add_artist(plt.Line2D([x,x+.028],[.793,.793],linewidth=2.7,linestyle="--" if c==GOAL else "-",color=c,transform=frame.transFigure))
        frame.text(x+.034,.785,label,color=c,size=11)
    frame.text(.945,.785,"MEAN ITL",ha="right",color=INK,size=11,weight="bold")
    ax=frame.add_axes([.294,.245,.542,.495],facecolor="none")
    ax.set_xlim(19,34.3)
    ax.set_ylim(-.6,5.65)
    ax.set_xticks([20,22,24,26,28,30,32,34])
    ax.set_yticks([])
    ax.tick_params(axis="x",colors=SUB,labelsize=10.8,length=0,pad=7)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.grid(axis="x",linewidth=.8,color="#D9E6EC")
    ax.axvline(31,color=GOAL,lw=1.9,ls=(0,(3,3)))
    for i,(a,b,t) in enumerate(arms):
        y=5-i
        ax.plot([a,b],[y,y],lw=2.1,color="#AFC5CE",zorder=2)
        for v,dx,c in [(a,-10,OLD),(b,10 if b>=31 else -10,NEW)]:
            ax.plot(v,y,marker="o",ms=9,color=c,lw=0,zorder=4)
            ax.annotate(f"{v:.2f}",(v,y),xytext=(dx,0),textcoords="offset points",
                        ha="left" if dx>0 else "right",va="center",color=c,weight="bold",size=11.5,
                        bbox=dict(facecolor="white",edgecolor="none",pad=1))
        yy=.245+.495*(y+.6)/6.25
        frame.text(.049,yy,labels[i],size=12,va="center",color=INK)
        frame.text(.945,yy,f"{t:.2f} ms",va="center",ha="right",size=12,color=INK)
    frame.add_artist(plt.Line2D([.047,.95],[.491,.491],linewidth=1,color="#DCE6EB",transform=frame.transFigure))
    frame.add_artist(Rectangle((.038,.035),.921,.116,transform=frame.transFigure,facecolor="#EAF3F5",edgecolor="none"))
    rate=overview["code"]
    line=(f'Median decode   {rate["base"]["median_decode_tokens_s"]:.2f} → {rate["new"]["median_decode_tokens_s"]:.2f} tokens/s'
          f'       /       {overview["at_31"]} of 6 fresh replies at or above 31')
    frame.text(.052,.105,line,size=12.6,weight="bold",color=INK)
    frame.text(.052,.061,"Same active settings across two builds. Each row is one paired run. The timer-off repeat is excluded.",size=11.1,color=SUB)
    frame.savefig(path,dpi=150)
    plt.close(frame)


if __name__=="__main__":
    a,b=verification(),waits()
    costs(a,ROOT/"docs/verification-cost.png")
    requests(a,b,ROOT/"docs/verification.png")
