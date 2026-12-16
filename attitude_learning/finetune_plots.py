"""Paired phase-6 charts. Each line/point comes from a recorded run."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .closed_loop import reference
from .finetune import ORIGINAL, OUT, LSTMS
from .finetune_eval import STATS
from .phase5_stats import table

FIG=OUT/"figures"
G=["LSTM-5","LSTM-10","LSTM-25"]
COL=["#145f91","#bc4a1f"]
STAGES=["original","tuned"]


def save(fig,k,title,note="Three matched seeds per window   /   points: seeds   /   diamonds: mean ± sample SD"):
    fig.suptitle(title,x=.025,ha="left",weight="bold",fontsize=15)
    fig.supxlabel(note,fontsize=9,color="#4a6574")
    fig.savefig(FIG/(k+".png"),dpi=155)
    plt.close(fig)
    print(k,flush=True)


def traces():
    history={k:np.genfromtxt(OUT/"train"/k/"history.csv",delimiter=",",names=True,
                            dtype=None,encoding="utf8") for k in LSTMS}
    for kind in ("loss","zoom","tail","lr"):
        fig,grid=plt.subplots(3,3,figsize=(13,8.4),layout="constrained")
        for ax,k in zip(grid.flat,LSTMS):
            x=history[k]
            old=np.genfromtxt(ORIGINAL/"train"/k/"history.csv",delimiter=",",names=True)
            i=x["val"].argmin()
            if kind=="loss":
                # Separate segments: the continuation starts from the minimum, not the last epoch.
                ax.plot(old["epoch"],old["train_loss"],color=COL[0],lw=1)
                ax.plot(old["epoch"],old["val_loss"],color=COL[1],lw=1)
                ax.scatter(old["epoch"][old["val_loss"].argmin()],old["val_loss"].min(),s=15,color=COL[1])
                for field,c in zip(["train","val"],COL):
                    ax.plot(x["cycle"]+len(old)+5,x[field],color=c,lw=1)
                ax.axvline(len(old)+2.5,ls=":",color="#333")
                ax.set_yscale("log")
            elif kind=="zoom":
                ax.plot(x["cycle"],100*(x["val"]/x["val"][0]-1),lw=.85,color="#8faac5",label="Validation")
                ax.plot(x["cycle"],100*(x["best_val"]/x["val"][0]-1),color=COL[0],label="Best")
                ax.scatter(i,100*(x["val"][i]/x["val"][0]-1),color=COL[1],s=24,zorder=4)
                ax.axhline(0,ls=":",color="#535353")
                for j in range(100,len(x),100):
                    ax.axvline(j,color="#25857a",alpha=.3,lw=.8)
            elif kind=="tail":
                a=x[-201:]
                ax.plot(a["cycle"],a["val"]*1000,color="#8faac5",lw=.9)
                ax.plot(a["cycle"],a["best_val"]*1000,color=COL[0],lw=1.7)
                ax.axvline(a["cycle"][-101],ls=":",lw=.9,color="#535353")
                if i>=a["cycle"][0]:
                    ax.scatter(i,x["val"][i]*1000,s=25,color=COL[1],zorder=4)
            else:
                ax.step(x["cycle"][1:],x["lr"][1:]*1e5,color=COL[0],where="post")
                ax.set(ylim=(0,10.8),yticks=[1,2.5,5,10])
            ax.set_title(k.replace("_202612","  /  seed "),fontsize=10)
        for ax in grid[-1]:
            ax.set_xlabel("Cycle, original then fine-tune" if kind=="loss" else "Additional validation cycle")
        for ax in grid[:,0]:
            ax.set_ylabel(dict(loss="Standardized MSE",zoom="Change from cycle 0 (%)",tail="Validation MSE × 1000",lr="Learning rate (×10⁻⁵)")[kind])
        if kind=="loss":
            grid[0,0].legend([Line2D([],[],color=c) for c in COL],["Train","Validation"])
        if kind=="zoom":
            grid[0,0].legend(fontsize=8)
        save(fig,kind,dict(loss="Original training and low-rate fine-tuning",zoom="Validation changes near the minimum",
                           tail="Final two validation windows",lr="Learning rates actually used for parameter updates")[kind],
             dict(loss="Dotted divider: fresh Adam from the original validation minimum (orange dot)",
                  zoom="Orange: selected minimum   /   vertical lines every 100 cycles   /   negative = improvement",
                  tail="Light: observed loss    /    dark: historical best    /    orange: selected checkpoint",
                  lr="ReduceLROnPlateau   /   initial 0.0001   /   floor 0.00001   /   patience 40")[kind])


def compare():
    closed=table(STATS/"closed.csv")
    off=[r for r in table(STATS/"offline.csv") if r["partition"]=="all" and r["method"]=="bounded" and r["axis"]=="all"]
    serial=table(STATS/"serial.csv")
    charts=[
        ("offline","Offline action errors",[(off,"test","rmse","RMSE (ΔPWM)"),(off,"test","p95","Absolute P95 (ΔPWM)"),(off,"test","max_abs","Maximum |error| (ΔPWM)")]),
        ("closed","Tracking on the fixed benchmark",[(closed,"ID","rmse","Overall RMSE (°)"),(closed,"ID_static","transient","First 200 ms RMSE (°)"),(closed,"ID_static","steady","Last 200 ms RMSE (°)")]),
        ("general","38 known generalization cases",[(closed,"G","success_pct","Passed (%)"),(closed,"G","complete_pct","Completed (%)")]),
        ("recovery","Pulse recovery under the two limits",[(closed,a,"recovered_pct",b) for a,b in
             zip(["strict_2s","relaxed_2s","relaxed_5s"],["45° / 2 s (%)","75° / 2 s (%)","75° / 5 s (%)"])]),
        ("noise","Highest combined noise level",[(closed,"noise_N3_3","steady","Tail RMSE (°)"),(closed,"noise_N3_3","delta_u","RMS change (ΔPWM)"),(closed,"noise_N3_3","clip_pct","Clipped frames (%)")]),
        ("timing","Serial CPU measurement",[(serial,None,"infer_mean_us","Mean inference (µs)"),(serial,None,"control_mean_us","Mean control (µs)"),
                                          (serial,None,"control_p99_us","Control P99 (µs)")])]
    for file,title,panels in charts:
        fig,grid=plt.subplots(1,len(panels),figsize=(4.2*len(panels)+.8,4.5),layout="constrained")
        for ax,(data,label,metric,ylabel) in zip(grid,panels):
            for i,g in enumerate(G):
                get=lambda stage:sorted([r for r in data if r["group"]==g and r["stage"]==stage and (label is None or r["label"]==label)],key=lambda r:r["seed"])
                v=np.array([[float(r[metric]) for r in get(s)] for s in STAGES])
                assert v.shape==(2,3)
                for j,offset in enumerate([-.05,0,.05]):
                    ax.plot([i-.15+offset,i+.15+offset],v[:,j],color="#aeb9c4",lw=.85,zorder=1)
                for j,c in enumerate(COL):
                    pos=i-.15+j*.30
                    ax.scatter(pos+np.array([-.05,0,.05]),v[j],s=16,color=c,alpha=.6)
                    ax.errorbar(pos,v[j].mean(),yerr=v[j].std(ddof=1),fmt="D",ms=5,color=c,capsize=4,zorder=3)
            ax.set_xticks(range(3),G)
            ax.grid(False,axis="x")
            ax.set_ylabel(ylabel)
            ax.margins(x=.12,y=.18)
            if metric.endswith("_pct"):
                ax.set_ylim(0,110)
        grid[0].legend([Line2D([],[],color=c,marker="D") for c in COL],["Original","Fine-tuned"],
                       loc="lower left",bbox_to_anchor=(0,1),ncol=2)
        save(fig,file,title)
    fig,grid=plt.subplots(1,3,figsize=(12,4.2),layout="constrained")
    for ax,field,lab,metric in zip(grid,["Action RMSE (ΔPWM)","ID RMSE (°)","5 s recovery (%)"],["test","ID","relaxed_5s"],["rmse","rmse","recovered_pct"]):
        data=off if lab=="test" else closed
        for i,g in enumerate(G):
            a=np.array([float(r[metric]) for r in data if r["stage"]=="tuned" and r["group"]==g and r["label"]==lab])
            ax.scatter(i+np.linspace(-.08,.08,3),a,color="#629a91")
            ax.errorbar(i,a.mean(),yerr=a.std(ddof=1),color="#105961",fmt="D",capsize=4)
        ax.set_xticks(range(3),["5","10","25"])
        ax.set(xlabel="Frames",ylabel=field)
        ax.margins(x=.2,y=.16)
        ax.grid(False,axis="x")
    save(fig,"windows","Selected models at fixed size  /  5,603 parameters")


def responses():
    for case,seed,tag,title in [("fixed_47_0",14,"success","Multi-axis step tracking"),("fixed_5007_0",16,"failure","Large commands and the roll limit"),("fixed_5023_0",16,"initial","A newly failed recovery from a large initial offset"),("fixed_5026_0",16,"reverse","Reversed commands at the highest amplitude"),("relaxed_5011_1.9",15,"height","Recovery after a 1.90 mN·m pulse")]:
        key=f"LSTM-25_202612{seed}"
        fig,grid=plt.subplots(3,1,figsize=(10,6),layout="constrained",sharex=True)
        spec=next(s for s in json.loads((ORIGINAL/"protocol.json").read_text())["cases"] if s["code"]==case)
        length=spec["steps"]
        for src,c,name in zip([ORIGINAL,OUT],COL,["Original","Fine-tuned"]):
            with np.load(src/"runs"/key/(case+".npz")) as f:
                t=f["time_s"]+1/240
                nxt=f["next_state"]
                for j,ax in enumerate(grid):
                    height=j==2 and tag=="height"
                    y=nxt[:,2] if height else np.rad2deg(nxt[:,7+j])
                    if src==ORIGINAL and not height:
                        ax.step(np.arange(length)/240,np.rad2deg(reference(spec)[1][:,j]),where="post",lw=.9,color="#7c8990",label="Reference")
                    ax.plot(t,y,color=c,ls="--" if src==OUT else "-",lw=1.5,label=name)
                    if len(t)<length:
                        ax.scatter(t[-1],y[-1],color=c,marker="x",s=35,zorder=4)
                    ax.set_ylabel("Height (m)" if height else ["Roll (°)","Pitch (°)","Yaw (°)"][j])
        if tag=="height":
            grid[2].axhline(.2,ls=":",color="#333")
        if tag in ("failure","reverse"):
            grid[0].axhline(45,ls=":",color="#333")
        if tag=="failure":
            grid[-1].set_xlim(0,.75)
        if tag=="initial":
            grid[1].axhline(-45,ls=":",color="#333")
        grid[0].legend(ncol=3,loc="lower left",bbox_to_anchor=(0,1))
        grid[-1].set_xlabel("Simulation time (s)")
        save(fig,tag,title+"   /   "+case.split("_")[1],key+"   /   240 Hz post-step state   /   × marks early termination")


if __name__=="__main__":
    FIG.mkdir()
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.18,
                         "font.size":9,"legend.frameon":False,"text.color":"#193147","axes.edgecolor":"#bac6cf","axes.axisbelow":True})
    traces()
    compare()
    responses()
