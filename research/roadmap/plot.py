"""Render estimates from the archived game and checkpoint logs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.routes import route_image
from research.roadmap.matches import OUT
from research.roadmap.panel import panel


def example_figure(root, path):
    case = next(t for t in panel() if t.seed == 92019)
    scores = read(root/"panel"/"champion"/"92019.json")["outcomes"]
    models = [("Frozen","frozen/stage0"), ("After training","priority/stage4")]
    choices = [[r["choice"] for r in read(root/f"arms/{file}.json")
                if r["seed"]==case.seed and r["style"]=="marked"] for _,file in models]
    fig,axes = plt.subplots(1,2,figsize=(9.2,5.9))
    fig.subplots_adjust(top=.80,bottom=.235,left=.035,right=.965,wspace=.09)
    fig.text(.5,.935,"Same position, different crossings",fontsize=18,weight="bold",
             color="#14253b",ha="center")
    fig.text(.5,.882,"Red starts at the top. Choose the center or the right flank.",
             fontsize=11,ha="center",color="#56667d")
    for i,(ax,env) in enumerate(zip(axes,case.worlds())):
        ax.imshow(route_image(env,case.side,"marked"),interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(["Central opening", "Split openings"][i],fontsize=12,color="#14253b")
        for j,(name,_) in enumerate(models):
            k=choices[j][i]
            s=sum(scores[i]["0"][k])
            label=f"{name}   {case.sectors[k].title()}   {s:g}/8"
            ax.text(.5,-.09-.087*j,label,ha="center",fontsize=12,transform=ax.transAxes,
                    weight="bold" if j else "normal",color="#006e80" if j else "#14253b")
    fig.text(.5,.035,"Nebel & Vedettes  ·  Board 92019  ·  Eight paired games per choice",
             ha="center",color="#56667d",fontsize=10)
    fig.savefig(path,dpi=130,bbox_inches="tight",pad_inches=.16)
    plt.close(fig)


def render(root, path):
    matches = read(root/"matches"/"summary.json")
    panel = read(root/"panel_results.json")
    labels = {"incumbent":"Qwen3-4B GRPO", "frozen_map":"Frozen map + text",
              "frozen_route":"Frozen route", "champion":"Champion PPO", "fixed":"Fixed center"}
    arms = {"frozen":"Frozen", "balanced":"Balanced", "ordinary":"Ordinary", "uniform":"Uniform replay",
            "priority":"Priority replay", "anchor":"Stronger KL", "merger":"BF16 merger"}
    ink, gray, blue, rust = "#14253b", "#56667d", "#006e80", "#b04e28"
    with plt.rc_context({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False,"axes.edgecolor":"#bcc7ce","text.color":ink,
                         "xtick.color":gray,"ytick.color":ink,"axes.labelcolor":gray}):
        fig,axes = plt.subplots(1,2,figsize=(13,5.3))
        fig.subplots_adjust(left=.145,bottom=.21,right=.97,top=.78,wspace=.59)
        fig.text(.025,.927,"Seeing the route and winning the game",fontsize=19,weight="bold")
        for ax in axes:
            ax.grid(axis="x",color="#e3e7ea")
            ax.set_axisbelow(True)
            ax.tick_params(axis="y",length=0,pad=8)
        ax = axes[0]
        y = np.arange(len(labels))
        score = np.array([matches[k]["score"] for k in labels])*100
        blind = np.array([matches[k]["gray"][0] for k in labels])*100
        ax.axvline(50,ls="--",color=gray,lw=1.3)
        ax.errorbar(score[:,0],y-.09,xerr=abs(score[:,1:]-score[:,:1]).T,fmt="o",
                    capsize=4,color=blue,label="Correct map",lw=2)
        ax.scatter(blind,y+.15,marker="D",color=rust,s=32,label="Gray")
        ax.set_yticks(y,labels.values())
        ax.set_ylim(len(y)-.46,-.58)
        ax.set_xlim(20,75)
        ax.set_xlabel("Challenger game score (%)")
        ax.set_title("Head-to-head, 16 worlds × both seats",loc="left",fontsize=12,
                     color=ink,weight="bold",pad=16)
        ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.19))
        ax=axes[1]
        y = np.arange(len(arms))
        stats = [panel[k]["champion"]["final"] for k in arms]
        for idx,(metric,label,color,marker) in enumerate((("accuracy","Route accuracy",blue,"o"),
                                                          ("S","Game score",rust,"D"))):
            ax.scatter([s[metric][0]*100 for s in stats], y, color=color,marker=marker,
                       label=label,s=49 if idx==0 else 32,zorder=3)
        ax.set_yticks(y,arms.values())
        ax.set_ylim(len(y)-.46,-.58)
        ax.set_xlim(55,103)
        ax.set_xlabel("Held-out river panel (%)")
        ax.set_title("Route choices vs. score against TacticalBot",loc="left",fontsize=12,
                     color=ink,weight="bold",pad=16)
        ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.19))
        fig.savefig(path,dpi=155,bbox_inches="tight",pad_inches=.22)
        plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUT)
    parser.add_argument("--output",type=Path,default=Path("research/data/roadmap.png"))
    args=parser.parse_args()
    example_figure(args.root,args.output.with_name("route-example.png"))
    render(args.root,args.output)
