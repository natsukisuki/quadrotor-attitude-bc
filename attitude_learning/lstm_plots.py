"""Phase-6 plots from actual predictions, timings and independent closed-loop traces."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .ablation import SEEDS
from .lstm import ROOT, LENGTHS
from .lstm_run import folder, labels
from .phase5_stats import table

ST=ROOT/"stats"
FIG=ROOT/"figures"
L=[f"LSTM-{h}" for h in LENGTHS]
MLP=["D100-240","D100-600","H5-S1-240","H5-S1-600"]
ALL=["PID",*MLP,*L]
MAIN=["PID","D100-600","H5-S1-600",*L]
COL=dict(zip(ALL,["#22324a","#8bb4d3","#246394","#d7a561","#a95a19","#00806c","#8056ad","#ce385e"]))


def finish(fig,key,title,note="Mean ± sample SD over 3 training seeds per network   /   PID: one reference"):
    fig.suptitle(title,x=.02,ha="left",weight="bold",fontsize=15)
    fig.supxlabel(note,fontsize=9,color="#465976")
    fig.savefig(FIG/(key+".png"),dpi=155)
    plt.close(fig)
    print(key,flush=True)


def data(source,**where):
    return [r for r in table(ST/(source+".csv")) if all(r[k]==v for k,v in where.items())]


def values(rows,g,k):
    return np.array([float(r[k]) for r in rows if r["group"]==g and r.get(k)])


def points(ax,groups,rows,k,label):
    for j,g in enumerate(groups):
        a=values(rows,g,k)
        if not len(a):
            continue
        if len(a)>1:
            ax.scatter(j+np.linspace(-.12,.12,len(a)),a,alpha=.5,s=21,color=COL[g])
        ax.errorbar(j,a.mean(),yerr=a.std(ddof=1) if len(a)>1 else None,
                    color=COL[g],fmt="D",ms=5,capsize=4)
    ax.set_ylabel(label)
    ax.set_xticks(range(len(groups)),groups,rotation=27,ha="right")
    ax.grid(False,axis="x")
    ax.margins(x=.09,y=.16)


def convergence():
    fig,grid=plt.subplots(2,3,figsize=(13,6),layout="constrained",sharex=True,sharey="row")
    for col,g in enumerate(L):
        hist=[np.genfromtxt(ROOT/"train"/f"{g}_{s}"/"history.csv",names=True,delimiter=",") for s in SEEDS]
        for ax,key in zip(grid[:,col],["train_loss","val_loss"]):
            for s,h in zip(SEEDS,hist):
                line,=ax.plot(h["epoch"],h[key],label=str(s)[-2:],lw=1.1)
                if key=="val_loss":
                    best=h[h[key].argmin()]
                    ax.scatter(best["epoch"],best[key],color=line.get_color(),s=20)
            ax.set_yscale("log")
        grid[0,col].set_title(g)
        grid[1,col].set_xlabel("Validation cycle")
    grid[0,0].legend(ncol=3,title="Seed suffix")
    grid[0,0].set_ylabel("Training MSE")
    grid[1,0].set_ylabel("Validation MSE")
    finish(fig,"loss","Standardized action loss over training","All 9 runs   /   dots: minimum validation MSE   /   no extrapolation after stopping")


def models():
    off=data("offline",partition="all",method="bounded",axis="all")
    fig,grid=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,k in zip(grid,["rmse","p95"]):
        points(ax,ALL[1:],off,k,"Action RMSE (ΔPWM)" if k=="rmse" else "Absolute error P95 (ΔPWM)")
    finish(fig,"offline","Action prediction on recorded expert states","21,960 test frames   /   3 seeds per group, mean ± SD   /   after clipping")
    fig,grid=plt.subplots(1,3,figsize=(14,4.6),layout="constrained")
    for ax,k,label in zip(grid,["rmse","transient","steady"],["Tracking RMSE (°)","Transient RMSE (°)","Tail RMSE (°)"]):
        points(ax,ALL,data("closed",label="ID" if k=="rmse" else "ID_static"),k,label)
    finish(fig,"closed","Closed-loop tracking on the fixed benchmark","Jointly complete cases only   /   first and last 200 ms of constant commands   /   mean ± SD, n=3")
    fig,grid=plt.subplots(1,3,figsize=(11,4.1),layout="constrained")
    points(grid[0],L,off,"rmse","Action RMSE (ΔPWM)")
    points(grid[1],L,data("closed",label="ID"),"rmse","Tracking RMSE (°)")
    points(grid[2],L,data("closed",label="G"),"success_pct","G benchmark pass rate (%)")
    grid[2].set_ylim(0,105)
    finish(fig,"windows","Longer windows at constant model size","5,603 parameters   /   16.7, 37.5 and 100 ms history   /   3 seeds, mean ± SD")
    fig,grid=plt.subplots(1,3,figsize=(14,4.7),layout="constrained")
    for ax,k,txt in zip(grid,["parameters","infer_mean_us","control_p99_us"],
                         ["Parameters","Mean inference (µs)","P99 control (µs)"]):
        points(ax,ALL[1:],data("serial"),k,txt)
    finish(fig,"timing","Serial CPU cost with the same observation sequence","32 warm-up steps, then 2,160 timed calls per checkpoint   /   1 thread   /   3 seeds, mean ± SD")


def stress():
    rows=data("closed")
    fig,grid=plt.subplots(1,2,figsize=(14,4.8),layout="constrained",sharey=True)
    for ax,k,title in zip(grid,["success_pct","complete_pct"],["Performance pass (%)","Complete run (%)"]):
        labels=["G01","G02","G03","G04","G05","G06","G07","G"]
        mat=np.array([[values([r for r in rows if r["label"]==q],g,k).mean() for q in labels] for g in ALL])
        ax.grid(False)
        ax.imshow(mat,aspect="auto",cmap="YlGnBu",vmin=0,vmax=100)
        ax.set_yticks(range(len(ALL)),ALL)
        ax.set_xticks(range(8),[*labels[:7],"All"])
        ax.set_title(title)
        for (i,j),v in np.ndenumerate(mat):
            ax.text(j,i,f"{v:.1f}",ha="center",va="center",color="white" if v>64 else "#203048",fontsize=8)
    finish(fig,"general","38 fixed generalization cases","Initial / step / sine / hold / pulse / inertia / noise   •   PID once, networks averaged over 3 seeds")
    fig,grid=plt.subplots(1,3,figsize=(12.5,4.6),layout="constrained")
    for ax,lab in zip(grid,["strict_2s","relaxed_2s","relaxed_5s"]):
        points(ax,MAIN,[r for r in rows if r["label"]==lab],"recovered_pct","Recovered (%)")
        ax.set(ylim=(-3,110),title={"strict_2s":"45°  /  2 s","relaxed_2s":"75°  /  2 s","relaxed_5s":"75°  /  5 s"}[lab])
    finish(fig,"recovery","Pulse recovery and the observation horizon","16 trials per controller   /   early stops counted as failures   /   mean ± SD, n=3")
    for key,titles,labels,quantities,xt in [
        ("step",["Pass rate (%)","Worst tail error (°)"],["step_0.75","step_1","step_1.25","step_1.5"],["success_pct","tail_peak"],["0.75","1.00","1.25","1.50"]),
        ("noise",["RMS change in ΔPWM","Axis clipping (%)"],["noise_N0_0","noise_N1_3","noise_N2_3","noise_N3_3"],
         ["delta_u","clip_pct"],["Clean","Angles","Rates","Both"]),
        ("sine",["Tracking RMSE (°)","Yaw amplitude ratio"],["sine_"+k for k in ["1.25","1.35","1.45","1.55","1.65","2.1"]],
         ["rmse","gain_yaw"],["1.25","1.35","1.45","1.55","1.65","2.10"])]:
        fig,grid=plt.subplots(1,2,figsize=(11.5,4.4),layout="constrained")
        for ax,k,title in zip(grid,quantities,titles):
            for j,g in enumerate(MAIN):
                vals=[values([r for r in rows if r["label"]==lab],g,k) for lab in labels]
                means=[a.mean() if len(a) else np.nan for a in vals]
                sd=[a.std(ddof=1) if len(a)>1 else 0 for a in vals]
                ax.errorbar(np.arange(len(labels))+.022*(j-2.5),means,yerr=sd,label=g,color=COL[g],lw=1.4,marker="o",ms=4,capsize=2)
            ax.set_xticks(range(len(xt)),xt)
            ax.set_ylabel(title)
            ax.set_xlabel(dict(step="Time per command (s)",sine="Sine frequency (Hz)",noise="Measured channels with added noise")[key])
        if key=="step":grid[1].axhline(1,ls=":",color="#222")
        if key=="sine":grid[0].axhline(5,ls=":",color="#222")
        grid[1].legend(loc="upper left",bbox_to_anchor=(1,1))
        finish(fig,key,dict(step="Large commands and residual tracking errors",noise="Control variation at the highest noise level",sine="Sine frequency response")[key],
               "Discrete conditions   /   mean ± SD for 3 seeds   /   offsets for readability   /   errors on matched complete runs")


def traces():
    for code,name,title in [("fixed_47_0","tracking","Multi-axis step tracking"),("fixed_5007_0","failure","Out-of-range steps at the highest amplitude"),
                            ("fixed_5007_0","early","Roll limit violation before the first switch"),
                            ("relaxed_5011_2.0","pulse","Strong pulse at 2.00 mN·m and subsequent altitude change"),
                            ("relaxed_5011_1.9","drop","Leveling and height loss after a 1.90 mN·m pulse")]:
        with np.load(folder("PID")/(code+".npz")) as f:
            ref=np.rad2deg(f["target"])
            time=f["time_s"]
        fig,grid=plt.subplots(3,1,figsize=(10,6.3),layout="constrained",sharex=True)
        pulse=name in ("pulse","drop")
        for j,ax in enumerate(grid):
            if not pulse:
                ax.step(time,ref[:,j],where="post",color="#899098",lw=1.4,label="Target")
            else:
                ax.axvspan(.5,136/240,color="#e9b150",alpha=.18)
            ax.set_ylabel((["Roll (°)","Pitch (°)","Height (m)"] if pulse else ["Roll (°)","Pitch (°)","Yaw (°)"])[j])
        seed=20261216 if name=="early" else 20261215 if pulse else 20261214
        for key in ["PID",*[f"{g}_{seed}" for g in ["new_D100","new_H5-S1",*L]]]:
            g=labels(key)["group"]
            with np.load(folder(key)/(code+".npz")) as f:
                y=f["next_state"]
            t=(np.arange(len(y))+1)/240
            for j,ax in enumerate(grid):
                val=y[:,2] if pulse and j==2 else np.rad2deg(y[:,7+j])
                ax.plot(t,val,color=COL[g],lw=1.25,label=g,ls="--" if g in L else "-")
                if len(y)<len(time):
                    ax.scatter(t[-1],val[-1],color=COL[g],s=28,marker="x")
        grid[0].legend(loc="lower left",bbox_to_anchor=(0,1),ncol=7,fontsize=8)
        if name=="early":
            grid[0].set_xlim(0,.75)
            grid[0].axhline(45,ls=":",color="#555")
        if pulse:
            grid[-1].axhline(.2,ls=":",color="#555")
        grid[-1].set_xlabel("Simulation time (s)")
        finish(fig,name,title+"   /   "+code.split("_")[1],f"Seed {seed}   /   true post-step observations at 240 Hz   /   × if stopped early")


if __name__=="__main__":
    FIG.mkdir()
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.2,
                         "font.size":9,"legend.frameon":False,"text.color":"#193147","axes.edgecolor":"#b5c5cd","axes.axisbelow":True})
    convergence()
    models()
    stress()
    traces()
