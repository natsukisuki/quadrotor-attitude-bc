"""Trace-based diagnostics for the three prespecified boundary experiments."""
import numpy as np
import matplotlib.pyplot as plt

from .closed_metrics import error, csv_save
from .extra_plots import COLOR, finish, RUN
from .extra_protocol import read_plan, PULSES
from .extra_score import load
from .extra_train import OUT
from .phase5_stats import table


def steps():
    configs={s["code"]:s for s in read_plan()["cases"]}
    result=[]
    for r in table(OUT/"primary/cases.csv"):
        if r["suite"]!="step":
            continue
        spec=configs[r["code"]]
        d=load(r["controller"],spec)
        assert len(d["state"])==spec["steps"]
        for j,a in enumerate(np.split(error(d),4)):
            tail=a[-48:]
            axis=int(np.argmax(abs(tail.mean(0))))
            result.append(dict(controller=r["controller"],code=r["code"],segment=j,
                               tail_max=abs(tail).max(),passed=int(abs(tail).max()<=1),
                               worst_mean_axis=["roll","pitch","yaw"][axis],
                               bias=tail[:,axis].mean(),sd=tail[:,axis].std(),
                               peak_to_peak=np.ptp(tail[:,axis])))
    csv_save(OUT/"step_tails.csv",result)


def figures():
    plt.rcParams.update({"axes.grid":True,"grid.alpha":.18,"font.size":9,"legend.frameon":False,
                        "axes.spines.right":False,"axes.spines.top":False,"text.color":"#143049"})
    grid_data=table(OUT/"pulse_endpoints.csv")
    fig,grid=plt.subplots(1,3,figsize=(14,5),sharey=True,layout="constrained")
    names=list(dict.fromkeys(a["controller"] for a in grid_data))
    names.sort(key=lambda x:(0 if x=="PID" else 1,x.split("_")[1] if x!="PID" else "",
                             x.startswith("new"),x))
    labels=[("PID" if k=="PID" else k.split("_")[1]+(" · 600" if k.startswith("new") else " · 240")+
             " · "+k[-2:]) for k in names]
    for ax,(mode,h) in zip(grid,[("strict","2"),("relaxed","2"),("relaxed","5")]):
        mat=np.zeros((len(names),len(PULSES)))
        for r in grid_data:
            if r["mode"]==mode and r["horizon"]==h:
                mat[names.index(r["controller"]),PULSES.index(float(r["strength"]))]+=int(r["recovered"])
        ax.grid(False)
        ax.imshow(mat,aspect="auto",vmin=0,vmax=2,cmap="YlGnBu")
        for (i,j),v in np.ndenumerate(mat):
            ax.text(j,i,int(v),ha="center",va="center",color="white" if v==2 else "#112637")
        ax.set_xticks(range(len(PULSES)),PULSES)
        ax.set_yticks(range(len(names)),labels)
        ax.set(xlabel="Torque (mN·m)",title=("45°" if mode=="strict" else "75°")+" roll / pitch  ·  "+h+" s")
    finish(fig,"recovered_counts","Recovery by controller, seed and direction",
           "Number of successful directions out of 2 (+X, −Y)    /    14, 15, 16 denote seed suffixes")
    fig,grid=plt.subplots(2,2,figsize=(11,5.3),layout="constrained",sharex=True)
    for col,noise in enumerate(["N1","N2"]):
        for name,g in [("PID","PID"),("RatePID","RatePID"),("new_D100_20261214","D100-600"),
                       ("new_H5-S1_20261214","H5-S1-600")]:
            with np.load(RUN/name/f"noise_5019_{noise}.npz") as f:
                t=f["time_s"]
                grid[0,col].plot(t,f["u"][:,0],color=COLOR[g],label=g,lw=1.1)
                grid[1,col].plot(t,np.rad2deg(f["state"][:,7]-f["target"][:,0]),color=COLOR[g],lw=1.5)
        grid[0,col].set_title("Angle noise only" if col==0 else "Rate noise only")
        grid[0,col].set(xlim=(.5,.745),ylim=(-3600,3600),ylabel="Roll (ΔPWM)")
        grid[1,col].set(xlabel="Time (s)",ylabel="Roll error (°)",ylim=(-2.5,1))
    grid[0,1].legend(loc="upper left",bbox_to_anchor=(1,1))
    finish(fig,"noise_trace","Control variation near the end of a step",
           "ID 5019    /    highest noise level    /    MLP seed 20261214    /    true attitude error")
    fig,grid=plt.subplots(2,1,figsize=(10,5.3),layout="constrained",sharex=True)
    for name,g in [("PID","PID"),("old_D100_20261216","D100-240"),("new_D100_20261216","D100-600"),
                   ("new_H5-S1_20261215","H5-S1-600")]:
        with np.load(RUN/name/"step_5026_1.5.npz") as f:
            t=f["time_s"]
            e=np.rad2deg(f["state"][:,7:10]-f["target"])
            grid[0].plot(t,e[:,0],color=COLOR[g],label=g,lw=1.3)
            grid[1].plot(t,e[:,2],color=COLOR[g],lw=1.3)
    for ax,axis in zip(grid,["Roll","Yaw"]):
        ax.set(ylim=(-3.5,3.5),xlim=(0,6),ylabel=axis+" error (°)")
        ax.axhspan(-1,1,alpha=.07,color="green")
        for t in (1.5,3,4.5,6):
            ax.axvspan(t-.2,t,alpha=.10,color="#bd4726")
    grid[0].legend(ncol=4,loc="lower left",bbox_to_anchor=(0,1))
    grid[1].set_xlabel("Time (s)")
    finish(fig,"step_tail","Persistent errors at the largest command amplitude",
           "ID 5026    /    ±3.5° detail    /    shaded final 200 ms    /    D100 seed 16, H5 seed 15")


if __name__=="__main__":
    steps()
    figures()
