"""Draw the paired S4000 timing figure from checked event receipts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pass_cost import DATA, compare, pair

def render(target):
    report=compare()
    if not report["comparable"]:
        raise ValueError("missing matching answers")
    plan=json.loads((DATA/"frozen65.json").read_text())
    tasks=("Python","Rust","Go","TypeScript")
    detail=("Expand groups","Lower bound","Read scores","Event emitter")
    color, muted, fast, slow, line = "#122D43", "#516677", "#007264", "#AA4526", "#DDE6EB"
    fig=plt.figure(figsize=(13.6,6.8),facecolor="white")
    fig.text(.05,.919,"SINGLE USER    /    MTT S4000    /    DEEPSEEK V4.1 FLASH 1214",size=11.5,color=fast,weight="bold")
    fig.text(.05,.835,"Faster coding, slower return to the long conversation",size=22.5,color=color,weight="bold")
    fig.text(.05,.769,"Four new tasks after 132K tokens. Each pair used the same prompt and returned the same text.",size=12.5,color=muted)
    panels=[fig.add_axes([.218,.245,.303,.385]),fig.add_axes([.628,.245,.314,.385])]
    for ax,title,bounds in zip(panels,("Decode tokens/s  •  higher is better","Return time, s  •  lower is better"),
                               ((20.6,28.6),(11.31,13.15))):
        ax.set_xlim(*bounds)
        ax.set_ylim(-.5,3.5)
        ax.set_title(title,loc="left",fontsize=13,color=color,pad=10,weight="bold")
        ax.set_axis_off()
    for i,k in enumerate(report["questions"]):
        y=3-i
        panels[0].text(-.54,y+.08,tasks[i],transform=panels[0].get_yaxis_transform(),
                       size=13.5,color=color,weight="bold",va="center")
        panels[0].text(-.54,y-.205,detail[i],transform=panels[0].get_yaxis_transform(),
                       size=10.5,color=muted,va="center")
        speed=[k[l]["median_decode_tokens_s"] for l in ("base","new")]
        elapsed=[q["through_body_ns"]/1e9 for q in pair(DATA,i+1,plan)["long"][-1]]
        if speed[1]<=speed[0] or elapsed[1]<=elapsed[0]:
            raise ValueError("update the chart interpretation for changed inputs")
        for a,values,mark in zip(panels,(speed,elapsed),(fast,slow)):
            a.plot(a.get_xlim(),(y,y),lw=1,color=line)
            a.plot(values,(y,y),lw=3,color=mark)
            for j,v in enumerate(values):
                accent=mark if j else muted
                a.plot(v,y,"o",ms=9,mec=accent,mfc=accent if j else "white",mew=1.6)
                a.annotate(f"{v:.2f}",(v,y),xytext=(9 if j else -9,0),textcoords="offset points",
                           ha="left" if j else "right",va="center",fontsize=12.1,
                           weight="bold" if j else "normal",color=accent,
                           bbox={"fc":"white","ec":"none","pad":1.7})
    fig.text(.05,.159,"○  Installed",color=muted,size=12,weight="bold")
    fig.text(.208,.159,"●  Candidate decode",color=fast,size=12,weight="bold")
    fig.text(.49,.159,"●  Candidate return",color=slow,size=12,weight="bold")
    fig.text(.05,.077,"Each coding reply contained 128 tokens. Return time covers restoring the snapshot and receiving both long replies.",size=10.9,color=muted)
    fig.savefig(target,dpi=144,metadata={"Software":"Matplotlib"})
    plt.close(fig)

if __name__=="__main__":
    render(Path(__file__).resolve().parents[1]/"docs/pass-cost.png")
