"""Compare recommendation repeatability with the separate held-out player test."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clausewitz.llm.route_report import read
from research.switch.games import OUT

INK, TEAL, RED, PAPER = "#142c3c", "#00675a", "#a42b45", "#faf9f3"


def draw(root, output):
    data = read(root/"summary.json")
    test = data["test"]
    fig = plt.figure(figsize=(12,6),facecolor=PAPER)
    ax = fig.add_axes([0,0,1,1])
    ax.axis("off")
    ax.set(xlim=(0,1200),ylim=(600,0))

    def label(x,y,value,size=12,color=INK,weight="normal",align="left"):
        ax.text(x,y,value,fontsize=size,ha=align,va="center",color=color,weight=weight)

    label(36,33,"CLAUSEWITZ  /  QWEN3.5-4B  /  CONTINUAL RL",10,RED,"bold")
    label(36,81,"Can better rewards teach Qwen when to switch?",24,weight="bold")
    label(36,126,"First we measured the strategies on familiar boards. Then we tested the players on new maps.",13)
    label(36,186,"Gain over always keeping center",15,weight="bold")
    label(36,220,f"Fresh games on {data['audit']['positions']} training positions, percentage points",11)
    label(636,186,"Game score against Champion",15,weight="bold")
    label(636,220,"800 new maps, both seats, draws worth half a win",11)

    def panel(x, names, values, baseline, highlight, units):
        estimates = np.array(values)*100
        if baseline:
            radius = max(1, int(np.ceil(np.abs(estimates-baseline).max())))
            low, high = baseline-radius, baseline+radius
        else:
            low,high = min(0,np.floor(estimates.min())),max(1,np.ceil(estimates.max()))
        def scale(v):
            return x+178+(v-low)*244/(high-low)

        for tick in sorted({low, baseline, high, (low+high)/2}):
            ax.plot([scale(tick)]*2,[251,453],color=RED if tick==baseline else "#b5c6c8",lw=1)
            label(scale(tick),472,f"{tick:g}{units}",10,align="center")
        for i,(name,(mid,a,b)) in enumerate(zip(names,estimates,strict=True)):
            y = 251+(i+.5)*202/len(names)
            color,weight = (TEAL,"bold") if i==highlight else (INK,"normal")
            label(x,y,name,12,color,weight)
            ax.plot([scale(a),scale(b)],[y,y],color=color,lw=2)
            ax.scatter(scale(mid),y,zorder=3,s=58,color=color)
            text = f"{mid:.2f}%" if units else f"{mid:+.2f}"
            label(x+523,y,text,12,color,weight,"right")

    audit = data["audit"]["methods"]
    panel(36,["4 pairs","8 pairs","Adaptive"],
          [audit[k]["metrics"]["gain"] for k in ("four","eight","adaptive")],0,2,"")
    panel(636,["Advantage RL","Preference","Frozen Qwen","Keep center","Switch"],
          [test["stats"][k] for k in ("advantage","preference","frozen","keep","switch")],50,0,"%")
    ax.plot([36,1164],[500]*2,color="#bacbc9",lw=1)
    label(36,532,"Lines show 95% intervals from resampling whole maps. Each player’s cutoff was chosen on 80 separate maps.",11)
    label(36,566,f"Adaptive sampling used {audit['adaptive']['pairs']:,} pairs. The four-pair and eight-pair rules used "
                 f"{audit['four']['pairs']:,} and {audit['eight']['pairs']:,} pairs respectively.",11)
    fig.savefig(output,dpi=150,facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=OUT)
    cli.add_argument("--output",type=Path,default=Path("research/data/switch.png"))
    args = cli.parse_args()
    draw(args.root,args.output)
