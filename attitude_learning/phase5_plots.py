"""Render phase-5 figures from measured results. No model or environment execution."""
import matplotlib.pyplot as plt
import numpy as np

from .ablation import GROUPS, OUT, paths, SEEDS
from .phase5_run import RUN
from .phase5_stats import table

GROUP = list(GROUPS)
ALL = ["PID", *GROUP]
DATA = GROUP[:3]
HIST = GROUP[2:]
COLORS = dict(zip(ALL, ["#253449","#ac4935","#c38b19","#12669b","#007969","#784fac","#c33e79","#656f79"]))
ST = OUT/"stats"
DEST = OUT/"figures"


def save(fig, key, title, note="MLP groups: 3 seeds, mean ± sample SD   /   PID: one reference"):
    fig.suptitle(title, x=.02, ha="left", weight="bold",fontsize=15)
    fig.supxlabel(note, color="#47596c", fontsize=9)
    fig.savefig(DEST/(key+".png"),dpi=160)
    plt.close(fig)
    print(key)


def rows(name,group):
    return [r for r in table(ST/(name+".csv")) if r["group"]==group]


def values(name,g,k,**conditions):
    return np.array([float(r[k]) for r in rows(name,g) if all(r[a]==str(b) for a,b in conditions.items())])


def scatter_means(ax,groups,name,metric,label,**where):
    for i,g in enumerate(groups):
        x=values(name,g,metric,**where)
        ax.scatter(i+np.linspace(-.11,.11,len(x)),x,color=COLORS[g],alpha=.5,s=21)
        ax.errorbar(i,x.mean(),yerr=x.std(ddof=1),fmt="D",color=COLORS[g],ms=6,capsize=5,lw=2)
    ax.set_xticks(range(len(groups)),groups,rotation=16 if len(groups)>4 else 0)
    ax.margins(x=.12,y=.17)
    ax.set_ylabel(label)
    ax.grid(False,axis="x")


def ablations():
    fig,grid=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for g in DATA:
        histories=[table(paths(f"{g}_{s}")[0]/"history.csv") for s in SEEDS]
        n=min(map(len,histories))
        for ax,k in zip(grid,["train_loss","val_loss"]):
            traces=[np.array([float(r[k]) for r in h]) for h in histories]
            for y in traces:
                ax.plot(np.arange(1,len(y)+1)*.172,y,color=COLORS[g],lw=.75,alpha=.42)
            y=np.stack([v[:n] for v in traces])
            x=np.arange(1,n+1)*.172
            ax.plot(x,y.mean(0),lw=1.9,color=COLORS[g],label=g)
            ax.fill_between(x,y.mean(0)-y.std(0,ddof=1),y.mean(0)+y.std(0,ddof=1),color=COLORS[g],alpha=.13)
    for ax,title in zip(grid,["Training","Validation"]):
        ax.set(yscale="log",xlabel="Gradient updates (thousands)",ylabel="Standardized MSE",title=title)
        ax.legend()
    save(fig,"loss","Convergence at matched update counts",
         "3 seeds   /   thick line and ±1 SD until the first stop in each group   /   thin lines show every run")
    fig,grid=plt.subplots(1,2,figsize=(9,4.3),layout="constrained")
    scatter_means(grid[0],DATA,"training","offline_rmse","Offline action RMSE (ΔPWM)")
    scatter_means(grid[1],DATA,"scores","rmse","Closed-loop attitude RMSE (°)",family="ID")
    save(fig,"data","More expert trajectories: offline and closed-loop error",
         "60 / 120 / 240 training episodes   •   30 fixed test trajectories   •   dots: seeds, diamonds: mean ± SD")
    fig,grid=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    scatter_means(grid[0],HIST,"training","offline_rmse","Action RMSE (ΔPWM)")
    scatter_means(grid[1],HIST,"scores","rmse","Attitude RMSE (°)",family="ID")
    scatter_means(grid[2],HIST,"diagnostics","gap_rmse","Attitude gap to PID (° RMS)")
    save(fig,"history","History spacing with full training data",
         "D100 = H1   /   H5 spans 16.7, 83.3 or 166.7 ms   /   Repeat = current frame ×5   /   mean ± SD, n=3")
    fig,grid=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for g in GROUP:
        x=values("training",g,"offline_rmse")
        for ax,y in zip(grid,[values("scores",g,"rmse",family="ID"),values("diagnostics",g,"gap_rmse")]):
            ax.scatter(x,y,label=g,color=COLORS[g],s=42,alpha=.9,edgecolors="white",linewidths=.5)
            ax.set_xlabel("Offline action RMSE (ΔPWM)")
    grid[0].set_ylabel("Tracking RMSE (°)")
    grid[1].set_ylabel("Attitude gap to PID (° RMS)")
    grid[1].legend(loc="upper left",bbox_to_anchor=(1,1))
    save(fig,"relationship","Does a closer action fit translate to closer tracking?",
         "One dot per checkpoint   /   21 MLPs   /   30 fixed trajectories each")
    fig,grid=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    scatter_means(grid[0],GROUP,"training","parameters","Trainable parameters")
    scatter_means(grid[1],GROUP,"serial","infer_mean_us","Inference with history (µs)")
    save(fig,"latency","Model size and serial inference time",
         "Same recorded inputs   /   2,160 calls per checkpoint after warm-up   /   mean ± SD over 3 seeds")


def heatmaps():
    for key,cols,labels,title in [
            ("id_pass",["settle","single","multi","sine","random","ID","hold"],
             ["Settle","Single","Multi","Sine","Random","All 30","Hold"],"Fixed benchmark  /  pass rate (%)"),
            ("general",["G0"+str(i) for i in range(1,8)]+["G"],
             ["Initial","Step","Frequency","Hold","Pulse","Inertia","Noise","All 38"],"Generalization  /  pass rate (%)")]:
        fig,ax=plt.subplots(figsize=(10,4.9),layout="constrained")
        v=[[values("scores",g,"pass_pct",family=k) for k in cols] for g in ALL]
        avg=np.array([[a.mean() for a in line] for line in v])
        ax.imshow(avg,cmap="YlGnBu",vmin=0,vmax=100,aspect="auto")
        for j,line in enumerate(v):
            for i,a in enumerate(line):
                label=f"{a.mean():.1f}"
                if len(a)>1 and a.std()>1e-8:
                    label+=f" ±{a.std(ddof=1):.1f}"
                ax.text(i,j,label,ha="center",va="center",fontsize=9,color="white" if a.mean()>63 else "#173249")
        ax.set_xticks(range(len(cols)),labels)
        ax.set_yticks(range(len(ALL)),ALL)
        ax.grid(False)
        save(fig,key,title,"MLP: mean of 3 seeds (± SD if nonzero)   /   PID: 1 reference   /   early stops count as failures")
    fig,grid=plt.subplots(1,3,figsize=(12,4.3),layout="constrained")
    for ax,k,metric,label,xt in zip(grid,["G03","G06","G07"],["rmse","rmse","clip_pct"],
          ["Attitude RMSE (°)","Attitude RMSE (°)","Axis clipping (% frames)"],
          [("Sine frequency (Hz)",[1.25,1.65,2.1]),("Inertia multiplier",[.65,1.5,2.2]),
           ("Angle noise SD (°)",[.02,.1,.3])]):
        for g in ALL:
            y=np.array([values("levels",g,metric,family=k,level=l) for l in (1,2,3)])
            ax.errorbar(range(3),y.mean(1),yerr=y.std(1,ddof=1) if g!="PID" else None,
                        label=g,color=COLORS[g],marker="o",ms=4,lw=1.4,capsize=3)
        ax.set_xticks(range(3),xt[1])
        ax.set(xlabel=xt[0],ylabel=label)
    grid[0].axhline(5,ls=":",color="#666666")
    grid[-1].legend(loc="upper left",bbox_to_anchor=(1,1))
    save(fig,"levels","Frequency, inertia and sensor noise",
         "2 cases per level   /   3 seeds per MLP, mean ± SD   /   rate noise SD: 0.01, 0.05, 0.15 rad/s")


def traces():
    def load(key,i):
        with np.load(RUN/key/f"{i}.npz") as f:
            return dict(f)
    for eid,label in [(47,"Multi-axis tracking"),(5004,"Large initial offset"),(5013,"Strong pulse and early termination")]:
        ref=load("PID",eid)
        fig,grid=plt.subplots(3,1,figsize=(9,6),layout="constrained",sharex=True)
        for k,ax in enumerate(grid):
            ax.set_ylabel(("Roll","Pitch","Yaw")[k]+" (°)")
            if eid==5013:
                ax.axvspan(.5,136/240,color="#ffd28d",alpha=.5)
                ax.set_xlim(.47,.69)
            else:
                ax.plot(ref["time_s"],np.rad2deg(ref["target"][:,k]),lw=1.2,color="#808080",label="Reference")
        for g in ["PID","D25","D100","H5-S1","H5-S10"]:
            for seed in ([None] if g=="PID" else SEEDS):
                a=load(g if seed is None else f"{g}_{seed}",eid)
                t=a["time_s"]+1/240
                y=np.rad2deg(a["next_state"][:,7:10])
                for k,ax in enumerate(grid):
                    ax.plot(t,y[:,k],color=COLORS[g],lw=1.2,ls="--" if g.startswith("H") else "-",alpha=.85,
                            label=g if seed is None or seed==SEEDS[0] else None)
                    if eid==5013:
                        ax.plot(t[-1],y[-1,k],"o",color=COLORS[g],ms=3)
        if eid==5013:
            grid[0].axhline(45,ls=":",color="#a64027")
        grid[0].legend(ncol=6,loc="lower left",bbox_to_anchor=(0,1))
        grid[-1].set_xlabel("Simulation time (s)")
        save(fig,f"case{eid}",label+f"  /  ID {eid}",
             "Post-step response   /   3 individual runs per MLP group   /   PID once"+("   /   dots: last step" if eid==5013 else ""))


if __name__=="__main__":
    DEST.mkdir()
    plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,"axes.grid":True,
                         "axes.axisbelow":True,"grid.alpha":.18,"text.color":"#18334a","font.size":9,
                         "legend.frameon":False,"axes.edgecolor":"#b7c5d2"})
    ablations()
    heatmaps()
    traces()
