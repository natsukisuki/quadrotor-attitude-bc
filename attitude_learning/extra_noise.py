"""Post hoc removal contrasts: all noise modes share a reference and normalized random stream."""
import numpy as np
from .closed_metrics import csv_save,rmse
from .extra_protocol import read_plan
from .extra_score import numeric,grouped,load
from .extra_train import OUT
from .phase5_stats import table
from .pid_controller import DT


def run():
    cfg=read_plan()
    specs={s["code"]:s for s in cfg["cases"] if s["suite"]=="noise"}
    records=[numeric(r) for r in table(OUT/"primary/cases.csv") if r["suite"]=="noise"]
    rates=[]
    for r in records:
        name=r["controller"]
        if name not in ("PID","RatePID"):
            continue
        d=load(name,specs[r["code"]])
        measured=d["measurement"][:,:3]
        delta=(measured-d["state"][:,7:10])
        # Identical motion on both sides of this subtraction, so this isolates the noise contribution.
        amplified=rmse(np.diff(delta,axis=0)/DT)
        w=d["measurement"][:,3:]-d["state"][:,13:16]
        used=d["measured_rpy_rates"] if name=="RatePID" else (measured-d["last_rpy"])/DT
        rates.append(dict(name=name,code=r["code"],level=int(r["level"]),mode=r["setting"],
                          variant=int(r["variant"]),angle_diff_noise=amplified,
                          world_rate_noise=rmse(w),derivative_feedback_rms=rmse(used)))
    csv_save(OUT/"noise_channels.csv",rates)
    contrasts=[]
    idx={(r["controller"],r["setting"],r["level"],r["variant"]):r for r in records}
    for r in records:
        if r["setting"]=="N0":
            continue
        name,mode,level,v = r["controller"],r["setting"],r["level"],r["variant"]
        controls=[idx[name,"N0",0,v]]
        if mode=="N3":
            controls.extend(idx[name,k,level,v] for k in ("N1","N2"))
        if name=="RatePID":
            controls.append(idx["PID",mode,level,v])
        for b in controls:
            entry=dict(controller=name,group=r["group"],seed=r["seed"],level=level,variant=v,
                       contrast=mode+"-"+b["setting"] if name==b["controller"] else mode+"_Rate-PID")
            for k in ("rmse","steady","delta_u","clip_pct","success"):
                entry[k]=r[k]-b[k]
            contrasts.append(entry)
    csv_save(OUT/"noise_contrasts.csv",contrasts)
    # Pair within variant first. Average both variants before estimating the between-seed SD.
    per_seed=[]
    for r in contrasts:
        if r["variant"]!=0:
            continue
        twin=next(b for b in contrasts if b["controller"]==r["controller"] and b["contrast"]==r["contrast"]
                  and b["level"]==r["level"] and b["variant"]==1)
        z=dict(r)
        del z["variant"]
        for k in ("rmse","steady","delta_u","clip_pct","success"):
            z[k]=(r[k]+twin[k])/2
        per_seed.append(z)
    csv_save(OUT/"noise_contrast_groups.csv",list(grouped(per_seed,["group","contrast","level"])))
    print("noise comparisons",len(contrasts),"channel checks",len(rates))


if __name__=="__main__":
    run()
