"""Seed-paired scores on one global complete-case set, with all failures retained."""
from collections import defaultdict
import json
import numpy as np

from .closed_metrics import csv_save
from .collect_data import write_json
from .extra_score import grouped, numeric, selections
from .finetune import decision, ORIGINAL, OUT, LSTMS, CK
from .finetune_eval import STATS
from .lstm_run import ALL, labels,folder
from .lstm_score import pool
from .phase5_stats import table


def groups(stem,rows,ids):
    csv_save(STATS/(stem+".csv"),rows)
    csv_save(STATS/(stem+"_groups.csv"),list(grouped(rows,["stage","group",*ids])))


def paired(stem,rows,ids,metrics):
    def index(r):
        return tuple(r[k] for k in ["controller",*ids])
    before={index(r):r for r in rows if r["stage"]=="original"}
    pairs=[]
    for r in rows:
        if r["stage"]!="tuned":
            continue
        old=before[index(r)]
        delta={k:r[k]-old[k] for k in metrics if k in r and k in old}
        if "recovery_s" in delta and not (r["recovery_n"]==r["cases"]==old["recovery_n"]):
            del delta["recovery_s"]
        pairs.append(dict(**labels(r["controller"]),**{k:r[k] for k in ids},**delta))
    csv_save(STATS/(stem+"_deltas.csv"),pairs)
    csv_save(STATS/(stem+"_delta_groups.csv"),list(grouped(pairs,["group",*ids])))


def convergence():
    summaries=[]
    windows=[]
    changes=[]
    for key in LSTMS:
        path=OUT/"train"/key
        s=json.loads((path/"summary.json").read_text())
        h=[numeric(r) for r in table(path/"history.csv")]
        assert len(h)==s["cycles"]+1 and min(r["val"] for r in h)==s["best_val"]
        for i,r in enumerate(h):
            assert r["cycle"]==i and r["updates"]==i*172 and r["grad_finite"]
            check=decision(h[:i+1])
            assert check["stop"]==r.get("stop","")
            if i and i%100==0:
                assert r["window_gain"]==check["window_gain"]
                windows.append(dict(controller=key,cycle=i,before=h[i-100]["best_val"],best=r["best_val"],
                                    gain=r["window_gain"],floor_cycles=r["floor_cycles"]))
            if r["lr"]!=r["next_lr"]:
                changes.append(dict(controller=key,after=i,lr=r["lr"],next_lr=r["next_lr"]))
        summaries.append(dict(**labels(key),**s,initial_train=h[0]["train"],grad_max=max(r["grad_max"] for r in h),
                        new_best_count=sum(r["improved"] for r in h),lr_changes=sum(r["lr"]!=r["next_lr"] for r in h)))
    csv_save(STATS/"training.csv",summaries)
    csv_save(STATS/"windows.csv",windows)
    csv_save(STATS/"lr_changes.csv",changes)


def combine():
    STATS.mkdir(exist_ok=True)
    convergence()
    cases,offline,first=[],[],[]
    for stage,models,root in (("original",ALL,ORIGINAL),("tuned",LSTMS,OUT)):
        for key in models:
            name=dict(stage=stage,**labels(key))
            rows=[numeric(r) for r in table(root/"scored"/key/"scores.csv")]
            assert len(rows)==176
            cases.extend(dict(r,stage=stage) for r in rows)
            if key=="PID":
                continue
            for r in table(root/"offline"/key/"metrics.csv"):
                if r["method"]=="zero":
                    continue
                offline.append(dict(**name,partition=r.pop("group"),**numeric(r)))
            with np.load(root/"offline"/key/"predictions.npz") as p:
                i=np.flatnonzero((p["episode_id"]==194)&(p["step"]==0)).item()
                j,k=np.unravel_index(abs(p["error"]).argmax(),p["error"].shape)
                first.append(dict(**name,expert=p["u"][i,1],pitch=p["bounded"][i,1],
                         pitch_abs=abs(p["error"][i,1]),opposite=int(p["bounded"][i,1]*p["u"][i,1]<0),
                         initial_rmse=np.sqrt((p["error"][p["step"]==0]**2).mean()),
                         worst_id=p["episode_id"][j],worst_step=p["step"][j],worst_axis=int(k),worst=abs(p["error"][j,k])))
    excluded={(r["code"],r["horizon"]) for r in cases if not r["complete"]}
    previous={tuple(a) for a in json.loads((ORIGINAL/"stats/excluded.json").read_text())}
    assert previous<=excluded
    write_json(STATS/"excluded.json",dict(previous=sorted(previous),new=sorted(excluded-previous),joint=sorted(excluded)))
    csv_save(STATS/"cases.csv",cases)
    csv_save(STATS/"failures.csv",[r for r in cases if not r["success"]])
    bins=defaultdict(list)
    for r in cases:
        for tag in selections(r):
            bins[r["stage"],r["controller"],tag].append(r)
    cells=[dict(**labels(k),stage=stage,label=tag,**pool(records,excluded))
           for (stage,k,tag),records in bins.items()]
    groups("closed",cells,["label"])
    paired("closed",cells,["label"],["rmse","rmse_roll","rmse_pitch","rmse_yaw","mae","steady","transient",
            "tail_peak","abs_bias","settle_s","success_pct","complete_pct","clip_pct","delta_u","recovered_pct",
            "recovery_s","beyond45_pct","beyond75_pct","end_early_pct","tilt_max"])
    ids=["partition","label","method","axis"]
    groups("offline",offline,ids)
    paired("offline",offline,ids,["rmse","normalized_mse","mae","p95","p99","max_abs"])
    csv_save(STATS/"initial.csv",first)
    paired("initial",first,[],["pitch","pitch_abs","initial_rmse","worst"])
    def ident(r):
        return r["controller"],r["code"],r["horizon"]
    old={ident(r):r for r in cases if r["stage"]=="original"}
    checks=[]
    for r in cases:
        if r["stage"]!="tuned":
            continue
        b=old[ident(r)]
        ok=r["complete"] and b["complete"]
        checks.append(dict(**labels(r["controller"]),code=r["code"],horizon=r["horizon"],
                  old_complete=b["complete"],new_complete=r["complete"],old_pass=b["success"],new_pass=r["success"],
                  old_duration=b["actual_s"],new_duration=r["actual_s"],rmse_delta=r["rmse"]-b["rmse"] if ok else None,
                  old_height=b["z_end_m"],new_height=r["z_end_m"],
                  recovery_delta=r["recovery_s"]-b["recovery_s"] if r.get("recovered") and b.get("recovered") else None))
    csv_save(STATS/"case_pairs.csv",checks)
    print("scores",len(cases),"joint exclusions",sorted(excluded),"new exclusions",sorted(excluded-previous))


def pulses():
    info=[]
    for stage,root in (("original",ORIGINAL),("tuned",OUT)):
        for key in LSTMS:
            for r in table(root/"scored"/key/"scores.csv"):
                if r["suite"] not in ("strict","relaxed"):
                    continue
                n=int(float(r["horizon"])*240)
                with np.load(root/"runs"/key/(r["code"]+".npz")) as d:
                    a=d["next_state"][:n]
                band=np.abs(np.rad2deg(a[135:,7:10])).max(1)<=1
                hits=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(band,48).all(1)) if len(band)>=48 else []
                assert int(r["recovered"])==int(r["complete"]=="True" and len(band)>=48 and band[-48:].all())
                info.append(dict(stage=stage,**labels(key),suite=r["suite"],horizon=r["horizon"],code=r["code"],
                            duration=len(a)/240,peak=r["tilt_max"],first_dwell=hits[0]/240 if len(hits) else None,
                            recovered=r["recovered"],recovery_s=r["recovery_s"],z_end=a[-1,2],
                            final_error=abs(np.rad2deg(a[-1,7:10])).max(),height_stop=r["low_z"],over75=r["beyond75"]))
    csv_save(STATS/"pulse.csv",info)


if __name__=="__main__":
    combine()
    pulses()
