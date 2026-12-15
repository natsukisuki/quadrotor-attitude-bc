"""Supplementary report figures. Run after extra_score and extra_audit."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from .ablation import GROUPS, SEEDS, paths
from .extra_protocol import DURATIONS, FREQ, NAMES, PULSES
from .extra_train import OUT,MAIN
from .extra_run import RUN
from .phase5_stats import table

COLOR = dict(zip(NAMES+["RatePID"], ["#152e44","#77a6c8","#115c96","#e99458","#b23e20","#00836d"]))
COLS=["#6085a5","#bd4726"]
DEST=OUT/"figures"


def finish(fig,name,title,note="PID: one reference    /    MLP: 3 paired seeds per group    /    bars: sample SD"):
    fig.suptitle(title, x=.02, ha="left", fontsize=15, weight="bold")
    fig.supxlabel(note, fontsize=9, color="#455769")
    fig.savefig(DEST/(name+".png"),dpi=160)
    plt.close(fig)
    print(name,flush=True)


def plot_training(groups):
    hist={}
    for g in groups:
        for seed in SEEDS:
            key=f"{g}_{seed}"
            for b,folder in [(240,paths(key)[0]),(600,OUT/"train"/key)]:
                hist[g,b,seed]=np.genfromtxt(folder/"history.csv",names=True,delimiter=",")
    for chunk,fn in [(MAIN,"loss"),(tuple(g for g in groups if g not in MAIN),"additional_loss")]:
        if not chunk:
            continue
        fig,grid=plt.subplots(len(chunk),2,figsize=(11,2.45*len(chunk)+1),layout="constrained",sharex=True)
        for line,g in zip(grid,chunk):
            for ax,k in zip(line,["train_loss","val_loss"]):
                for b,color in zip([240,600],COLS):
                    ys=[hist[g,b,s][k] for s in SEEDS]
                    for a in ys:
                        ax.plot(np.arange(1,len(a)+1),a,color=color,alpha=.42,lw=.8)
                    n=min(map(len,ys))
                    y=np.stack([a[:n] for a in ys])
                    x=np.arange(1,n+1)
                    ax.fill_between(x,y.mean(0)-y.std(0,ddof=1),y.mean(0)+y.std(0,ddof=1),color=color,alpha=.12)
                    ax.plot(x,y.mean(0),color=color,lw=1.8,label=str(b)+" budget")
                ax.set(yscale="log",ylabel=g+"   /   normalized MSE")
        for ax,title in zip(grid[0],["Training","Validation"]):
            ax.set_title(title)
            ax.legend()
        for ax in grid[-1]:
            ax.set_xlabel("Validation cycle  /  172 updates per cycle")
        finish(fig,fn,"Matched training budgets and early stopping",
               "Thin lines: all runs    /    heavy lines and shaded SD: common range of 3 seeds, no extrapolation")


def budget(stats,groups):
    train=table(stats/"offline.csv")
    test=table(stats/"individual.csv")
    for name,title,metrics in [
        ("offline","Offline action error at the selected checkpoint",["rmse","mae"]),
        ("closed","Fixed benchmark tracking and step response",["rmse","transient","steady"])]:
        fig,grid=plt.subplots(1,len(metrics),figsize=(6*len(metrics),4.6),layout="constrained")
        for ax,m in zip(grid,metrics):
            for j,color in enumerate(COLS):
                if name=="offline":
                    a=[[float(r[["old_","new_"][j]+m]) for r in train if r["group"]==g] for g in groups]
                    ax.set_ylabel("Action "+m.upper()+" (ΔPWM)")
                else:
                    a=[[float(r[m]) for r in test if r["group"]==g+["-240","-600"][j] and
                        r["label"]==("ID" if m=="rmse" else "ID_static")] for g in groups]
                    ax.set_ylabel({"rmse":"All 30 cases","transient":"First 200 ms","steady":"Final 200 ms"}[m]+" RMSE (°)")
                means=np.mean(a,axis=1)
                x=np.arange(len(a))+.17*(2*j-1)
                ax.errorbar(x,means,yerr=np.std(a,axis=1,ddof=1),fmt="o",color=color,
                            label=["240","600"][j],capsize=4,ms=5)
                for i,points in zip(x,a):
                    ax.scatter(i+np.linspace(-.05,.05,3),points,s=12,color=color,alpha=.55)
            ax.set_xticks(range(len(groups)),groups,rotation=22)
            ax.margins(y=.25)
            ax.grid(False,axis="x")
            ax.legend(ncol=2,loc="upper right")
        finish(fig,name,title,"3 seeds per model   /   dots: individual results and mean ± SD   /   transient and tail: constant targets only")
    fig,grid=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    pairs=table(stats/"paired.csv")
    for j,ax in enumerate(grid):
        for i,g in enumerate(groups):
            a=[float(r["rmse"]) for r in pairs if r["model"]==g and r["label"]==["ID","G"][j]]
            ax.scatter(i+np.linspace(-.1,.1,3),a,s=20,color=COLS[0])
            ax.errorbar(i,np.mean(a),yerr=np.std(a,ddof=1),fmt="D",color=COLS[1],capsize=4)
        ax.set_xticks(range(len(groups)),groups,rotation=20)
        ax.set_title(["30 fixed ID cases","Complete matched G cases"][j])
        ax.set_ylabel("Δ attitude RMSE (°)")
        ax.axhline(0,ls="--",color="#41576a")
    finish(fig,"pairs","Paired changes in tracking error  /  600 minus 240",
           "Negative means lower error    /    blue: 3 paired seeds    /    red: mean ± sample SD")


def trends(cell):
    def series(ax,g,labels,k,offset=0,positions=None):
        means=[float(cell[g,a][k+"_mean"]) for a in labels]
        sd=[float(cell[g,a][k+"_sd"]) for a in labels] if g not in ("PID","RatePID") else None
        ax.errorbar((np.arange(len(labels)) if positions is None else np.array(positions))+offset,means,yerr=sd,color=COLOR[g],marker="o",ms=4,
                    lw=1.4,capsize=2.4,label=g,ls="--" if g.endswith("240") else "-")
    for title,key,unit in [("Largest tilt reached","tilt_max","Peak tilt (°)"),
                           ("Time to re-enter and stay within ±1°","recovery_s","Time from pulse end (s)")]:
        fig,grid=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
        for ax,prefix,caption in zip(grid,["strict_2s","relaxed_5s"],["45° limit  /  2 s","75° limit  /  5 s"]):
            labels=[f"{prefix}_{a:g}" for a in PULSES]
            for g in NAMES:
                means=[];sd=[]
                for a in labels:
                    r=cell[g,a]
                    ok=key=="tilt_max" or float(r["recovered_pct_mean"])==100.
                    means.append(float(r[key+"_mean"]) if ok else np.nan)
                    sd.append(float(r.get(key+"_sd") or 0) if ok else np.nan)
                ax.errorbar(PULSES,means,yerr=sd,color=COLOR[g],marker="o",ms=4,capsize=2.5,
                            label=g,ls="--" if g.endswith("240") else "-")
            ax.set_xticks(PULSES,PULSES,rotation=25)
            ax.set(xlabel="Torque (mN·m)",ylabel=unit,title=caption)
        grid[-1].legend(loc="upper left",bbox_to_anchor=(1,1))
        finish(fig,key,title,("Observed maxima across directions, including stopped runs" if key=="tilt_max" else
               "Only levels with all directions and seeds recovered are shown")+"    /    MLP mean ± SD, n=3")
    for suite,grid_x,quantities,titles,base in [
        ("step",DURATIONS,["success_pct","tail_peak"],["Pass rate (%)","Worst tail error (°)"],"Step duration (s)"),
        ("sine",FREQ,["rmse","gain_yaw","lag_deg_yaw"],["Tracking RMSE (°)","Yaw amplitude ratio","Yaw phase lag (°)"],"Frequency (Hz)")]:
        fig,grid=plt.subplots(1,len(quantities),figsize=(5*len(quantities)+1.2,4.5),layout="constrained")
        labels=[f"{suite}_{a:g}" for a in grid_x]
        for ax,k,title in zip(grid,quantities,titles):
            for i,g in enumerate(NAMES):
                series(ax,g,labels,k,.003*(i-2),grid_x)
            ax.set_xticks(grid_x,grid_x)
            ax.set(xlabel=base,ylabel=title)
        if suite=="sine":
            grid[0].axhline(5,color="#444",ls=":")
        else:
            grid[1].axhline(1,color="#444",ls=":")
        grid[-1].legend(loc="upper left",bbox_to_anchor=(1,1))
        finish(fig,suite,["Sine tracking and yaw response","More time between large command changes"][suite=="step"],
               "Discrete grid (horizontal offsets for readability)   /   3 MLP seeds, mean ± SD   /   PID once")
    labels=["noise_N0_0","noise_N1_3","noise_N2_3","noise_N3_3"]
    fig,grid=plt.subplots(1,3,figsize=(14,4.6),layout="constrained")
    for ax,k,title in zip(grid,["rmse","clip_pct","delta_u"],["Tracking RMSE (°)","Any axis clipped (%)","RMS of successive ΔPWM changes"]):
        for j,g in enumerate(NAMES+["RatePID"]):
            series(ax,g,labels,k,.024*(j-2.5))
        ax.set_xticks(range(4),["Clean","Angle","Rate","Both"])
        ax.set_ylabel(title)
    grid[-1].legend(loc="upper left",bbox_to_anchor=(1,1))
    finish(fig,"noise","Separating feedback noise at the highest level",
           "0.30° attitude SD   /   0.15 rad/s rate SD   /   2 reference variants per cell   /   MLP mean ± SD, n=3")
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    for j,(k,txt,c) in enumerate([("success_pct","Pass","#0a796a"),("complete_pct","Complete","#2669a1"),
                                 ("end_early_pct","Early stop","#bd4726")]):
        vals=[float(cell[g,"G"][k+"_mean"]) for g in NAMES]
        bars=ax.bar(np.arange(len(NAMES))+(j-1)*.25,vals,width=.23,color=c,label=txt)
        ax.bar_label(bars,fmt="%.1f",padding=3)
    ax.set_xticks(range(len(NAMES)),NAMES)
    ax.set(ylabel="Percent of 38 cases",ylim=(0,115),yticks=range(0,101,20))
    ax.legend(loc="upper center",ncol=3)
    ax.grid(False,axis="x")
    finish(fig,"classification","Fixed G benchmark  /  completion is separate from performance",
           "PID once   /   MLP means over 3 seeds   /   completion and early stops sum to 100%")


def recovery():
    fig,grid=plt.subplots(3,1,figsize=(10,7.3),layout="constrained",sharex=True)
    for g in NAMES:
        for j,seed in enumerate([0] if g=="PID" else SEEDS):
            name="PID" if g=="PID" else ("old_" if g.endswith("240") else "new_")+g.rsplit("-",1)[0]+"_"+str(seed)
            with np.load(RUN/name/"relaxed_5011_2.0.npz") as f:
                y=f["next_state"]
            t=np.arange(1,len(y)+1)/240
            for ax,val in zip(grid,[np.rad2deg(y[:,7]),np.rad2deg(Rotation.from_quat(y[:,3:7]).magnitude()),y[:,2]]):
                ax.plot(t,val,lw=1.2,color=COLOR[g],ls="--" if g.endswith("240") else "-",label=g if not j else None)
                if len(y)<1200:
                    ax.plot(t[-1],val[-1],"x",color=COLOR[g])
    grid[0].legend(ncol=5,bbox_to_anchor=(0,1),loc="lower left")
    for ax,title,threshold in zip(grid,["Roll (°)","Rotation error (°)","Height (m)"],[45,1,.2]):
        ax.axhline(threshold,color="#555",ls=":",lw=1)
        ax.axvspan(.5,136/240,color="#fbce7b",alpha=.5)
        ax.set_ylabel(title)
    grid[-1].set_xlabel("Simulation time (s)")
    finish(fig,"recovery","After crossing 45°  /  +X pulse at 2.00 mN·m",
           "75° limit, 5 seconds    /    3 traces per MLP group    /    × marks termination    /    shading: pulse")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=["diagnostics","training","all"],default="all")
    args=p.parse_args()
    plt.rcParams.update({"axes.grid":True,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.axisbelow":True,"grid.alpha":.18,"legend.frameon":False,
                         "font.size":9,"text.color":"#1d3449","axes.edgecolor":"#b5c6d2"})
    DEST.mkdir(exist_ok=True)
    if args.part!="training":
        trends({(r["group"],r["label"]):r for r in table(OUT/"primary/groups.csv")})
        recovery()
    if args.part!="diagnostics":
        groups=list(GROUPS) if len(table(OUT/"training.csv"))>6 else list(MAIN)
        plot_training(groups)
        budget(OUT/"stats",groups)
