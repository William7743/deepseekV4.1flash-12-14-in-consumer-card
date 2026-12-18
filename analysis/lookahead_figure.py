"""Regenerate the paired six-task chart from fully checked streams."""
import argparse
from pathlib import Path
from lookahead_report import trial


def draw(result, dst, zh=False):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    import numpy as np

    if zh:
        name = font_manager.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc").get_name()
        plt.rcParams.update({"font.family": name, "axes.unicode_minus": False})
    ink, mid, dim = "#132f45", "#495e72", "#768b9e"
    teal, rust, rule = "#007968", "#bc4f27", "#e0e7ed"
    rows = sorted((row for row in result["per_case"] if row["name"].startswith("n")),
                  key=lambda r: r["name"])
    if len(rows) != 6:
        raise ValueError("missing cases")
    labels = (["Python · LRU 缓存", "Rust · 相邻元素对", "TS · 二叉搜索树", "Go · 环形缓冲区",
               "C++ · 任务调度", "Python · 拓扑排序"] if zh else
              ["Python · LRU cache", "Rust · Adjacent pairs", "TS · Search tree",
               "Go · Ring buffer", "C++ · Task scheduler", "Python · Graph order"])
    fig=plt.figure(figsize=(13.4, 6.4), facecolor="white")
    def text(x,y,label,sz,color=ink,strong=False,align="left"):
        fig.text(x,y,label,fontsize=sz,color=color,fontweight="bold" if strong else "normal",
                 ha=align,va="center")
    def local(en,cn):
        return cn if zh else en
    text(.034,.936,local("First coding replies after a 132K conversation",
                          "从 13.2 万 token 的长对话切换到新代码题"),19,ink,True)
    text(.035,.862,local("One S4000  /  DeepSeek V4.1 Flash 1214 Q2_K_S  /  128 output tokens each  /  zero prompt reuse",
                           "单张 S4000　·　DeepSeek V4.1 Flash 1214 Q2_K_S　·　每题输出 128 个 token　·　提示词缓存命中为 0"),11,mid)
    for x,color,en,cn in [(.035,dim,"Previous build","原方案"),(.217,teal,"Candidate faster","新方案更快"),
                          (.405,rust,"Candidate slower","新方案更慢")]:
        text(x,.795,"●",12,color)
        text(x+.018,.795,local(en,cn),10,mid)
    text(.968,.797,local("Values shown as previous  /  candidate","数字按原方案 / 新方案排列"),10,mid,False,"right")
    y=np.arange(len(rows))[::-1]+.5
    low, height=.192,.492
    settings=[
        (.24,.267,"ttft_s",local("Time to first text, s   ↓","首段等待，秒   ↓"),9,2),
        (.626,.262,"tokens_s",local("Decode rate, tokens/s   ↑","解码速度，token/s   ↑"),32,5)]
    text(.035,.724,local("Task and input tokens","任务与输入 token 数"),11,ink,True)
    for i,(row,lab) in enumerate(zip(rows,labels)):
        v=low+y[i]*height/6
        text(.035,v,lab,10.7,ink,True)
        text(.212,v,str(row["input"]),10.5,mid,False,"right")
    for x,w,field,title,hi,step in settings:
        a=fig.add_axes([x,low,w,height])
        text(x,.724,title,11,ink,True)
        vals=[r[key][field] for r in rows for key in ("base","trial")]
        hi=max(hi,(int(max(vals)/step)+1)*step)
        for i,row in enumerate(rows):
            b,t=(row[k][field] for k in ("base","trial"))
            color=teal if (t>b if field=="tokens_s" else t<b) else rust
            a.plot([b,t],[y[i]-.06,y[i]+.06],color="#9aabb8",lw=1.8,zorder=2)
            a.scatter([b],[y[i]-.06],s=54,c=dim,edgecolor="white",lw=.8,zorder=3)
            a.scatter([t],[y[i]+.06],s=63,c=color,edgecolor="white",lw=.8,zorder=4)
            text(x+w+.008,low+y[i]*height/6,f"{b:.2f}",10,mid)
            text(x+w+.042,low+y[i]*height/6,"/",10,dim)
            text(x+w+.054,low+y[i]*height/6,f"{t:.2f}",10,color,True)
        a.set_xlim(0,hi)
        a.set_ylim(0,6)
        a.set_yticks([])
        a.set_xticks(range(0,hi+1,step))
        a.tick_params(colors=mid,axis="x",length=0,labelsize=9,pad=7)
        a.spines[:].set_visible(False)
        a.grid(axis="x",color=rule,zorder=0,lw=.8)
        if field=="tokens_s":
            a.axvline(31,color="#8a6431",ls=(0,(4,3)),lw=1.2)
            a.text(30.3,5.56,local("31 goal","目标 31"),ha="right",va="center",color="#845b27",fontsize=9)
    text(.035,.089,local("Every task followed a long session. Two groups ran in reverse build order, each in fresh processes.",
                           "每题前都运行长对话。两组测试对调方案顺序，每次重启服务。"),10,mid)
    text(.035,.043,local("Rates use the first and last text events. The response hashes matched. Code correctness was outside this test.",
                          "速度按首段到末段文字的时间计算。两版输出哈希一致。本次未检查生成的代码能否运行。"),10,mid)
    fig.savefig(dst,dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--zh",action="store_true")
    args=ap.parse_args()
    draw(trial(),args.output,args.zh)
