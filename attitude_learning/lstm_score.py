"""Rescore the fixed suites without merging denominators or treating frames as trials."""
import argparse
import json
from collections import defaultdict

import numpy as np
import torch

from .ablation import SEEDS
from .closed_metrics import AXES, csv_save, segments, timing
from .closed_loop import NeuralControl
from .collect_data import sha256, write_json
from .extra_metrics import evaluate
from .extra_protocol import read_plan
from .extra_run import checkpoints
from .extra_score import selections, aggregate, grouped, numeric
from .lstm import ROOT, LENGTHS
from .lstm_run import ALL, BASE, LSTMS, audit, labels, folder, weights, load
from .mlp_data import FORMAL, load_split
from .phase5_scenarios import History, TimedExpert
from .phase5_stats import table

CACHE=ROOT/"scored"
STATS=ROOT/"stats"


def score_one(name,protocol,ranges,*,src=None,net=None,cache=CACHE):
    src=folder(name) if src is None else src
    records=[json.loads(l) for l in (src/"runs.jsonl").read_text().splitlines()]
    assert len(records)==len(protocol["cases"])
    meta=json.loads((src/"meta.json").read_text())
    assert meta["protocol"]==sha256(ROOT/"protocol.json")
    if net is None and name not in BASE:
        net=load(name)
    scored,parts=[],[]
    frames=0
    worst=0.
    times=defaultdict(list)
    for s,r in zip(protocol["cases"],records):
        file=src/(s["code"]+".npz")
        assert s["code"]==r["code"] and sha256(file)==r["sha256"]
        with np.load(file) as f:
            d=dict(f)
        n=len(d["state"])
        assert n==r["actual"]
        frames+=n
        if net is not None:
            worst=max(worst,audit(d,net,s))
            if s["suite"]=="relaxed":
                with np.load(src/(s["code"].replace("relaxed","strict")+".npz")) as a:
                    for k in ("state","next_state","u","rpm"):
                        np.testing.assert_array_equal(a[k],d[k][:len(a[k])])
            if s["suite"]=="fixed" and s["family"] in ("ID","hold"):
                for k in ("infer_us","control_us"):
                    times[k].append(d[k])
        for row in evaluate(name,s,d,ranges):
            row.update(labels(name))
            if row["complete"] and "pulse" not in s and s["kind"] in ("single","multi","settle","hold"):
                levels=segments(d,s["kind"])
                for level in levels:
                    parts.append(dict(**labels(name),code=s["code"],family=s["family"],suite=s["suite"],**level))
                bias=[abs(a["tail_bias_"+k]) for a in levels for k in AXES]
                over=[a["overshoot_"+k] for a in levels for k in AXES if a["overshoot_"+k] is not None]
                row["abs_bias"]=np.mean(bias)
                row["overshoot_count"]=len(over)
                if over:
                    row["overshoot"]=np.mean(over)
                    row["max_overshoot"]=max(over)
            scored.append(row)
    dest=cache/name
    dest.mkdir(parents=True)
    csv_save(dest/"scores.csv",scored)
    csv_save(dest/"segments.csv",parts)
    summary=dict(cases=len(records),frames=frames,score_rows=len(scored),max_batch_delta=worst,
                 live={k:timing(np.concatenate(v)) for k,v in times.items()})
    write_json(dest/"audit.json",summary)
    print(name,summary,flush=True)


def score(names):
    torch.set_num_threads(1)
    protocol=read_plan()
    if not (ROOT/"protocol.json").exists():
        write_json(ROOT/"protocol.json",protocol)
    assert json.loads((ROOT/"protocol.json").read_text())==protocol
    a=load_split(FORMAL,"train")["x"][:,:3]
    for name in names:
        if not (CACHE/name/"audit.json").exists():
            score_one(name,protocol,[a.min(0),a.max(0)])


def pool(rows,excluded):
    out=aggregate(rows,excluded)
    full=[r for r in rows if (r["code"],r["horizon"]) not in excluded]
    for k in ("abs_bias","settle_s","overshoot","max_overshoot","clip_pct_roll","clip_pct_pitch","clip_pct_yaw"):
        v=[r for r in full if k in r]
        if not v:
            continue
        w=[r["overshoot_count"] if k=="overshoot" else r["frames"] if k.startswith("clip") else r.get("segments",1) for r in v]
        out[k]=max(r[k] for r in v) if k=="max_overshoot" else np.average([r[k] for r in v],weights=w)
    for k in ("low_z","env_done"):
        out[k+"_pct"]=np.mean([r[k] for r in rows])*100
    return out


def serial():
    torch.set_num_threads(1)
    with np.load("results/phase5/runs/PID/47.npz") as f:
        states,targets=f["state"],f["target"]
    results=[]
    for name in ALL:
        net=load(name) if name!="PID" else None
        def controller():
            if net is None:
                return TimedExpert(states[0])
            return NeuralControl(net if net.width==9 else History(net),states[0])
        warm=controller()
        for s,t in zip(states[:32],targets[:32]):
            warm.act(s,t)
        actions=[]
        for _ in range(3):
            m=controller()
            actions.extend(m.act(s,t) for s,t in zip(states,targets))
        info=labels(name)
        if net is not None:
            info.update(parameters=net.config["parameters"],bytes=weights(name).stat().st_size)
        for field in ("infer","control"):
            if field+"_us" in actions[0]:
                v=timing(np.array([a[field+"_us"] for a in actions]))
                info.update({field+"_"+k:z for k,z in v.items()})
        results.append(info)
        print(name,info,flush=True)
    save("serial",results,["group"])


def save(stem,rows,fields):
    csv_save(STATS/(stem+".csv"),rows)
    csv_save(STATS/(stem+"_groups.csv"),list(grouped(rows,fields)))


def combine():
    STATS.mkdir(exist_ok=True)
    allrows=[numeric(r) for k in ALL for r in table(CACHE/k/"scores.csv")]
    exclude={(r["code"],r["horizon"]) for r in allrows if not r["complete"]}
    write_json(STATS/"excluded.json",sorted(exclude))
    csv_save(STATS/"cases.csv",allrows)
    csv_save(STATS/"failures.csv",[r for r in allrows if not r["success"]])
    bins=defaultdict(list)
    for r in allrows:
        for label in selections(r):
            bins[r["controller"],label].append(r)
    cells=[dict(**labels(k),label=label,**pool(v,exclude)) for (k,label),v in bins.items()]
    save("closed",cells,["group","label"])
    offline=[]
    training=[]
    for k in ALL[1:]:
        for row in table(ROOT/"offline"/k/"metrics.csv"):
            if row["method"]=="zero":
                continue
            info={p:float(v) for p,v in row.items() if p not in ("group","method","label","axis")}
            offline.append(dict(**labels(k),partition=row["group"],label=row["label"],method=row["method"],axis=row["axis"],**info))
        src=checkpoints(k)[0] if k in BASE else ROOT/"train"/k
        s=json.loads((src/"summary.json").read_text())
        hist=table(src/"history.csv")
        b=min(hist,key=lambda z:float(z["val_loss"]))
        assert float(b["val_loss"])==s["best_val"] and int(b["epoch"])==s["best_epoch"]
        training.append(dict(**labels(k),epochs=s["epochs"],updates=s["epochs"]*172,best_epoch=s["best_epoch"],
                             val=s["best_val"],train=s["best_train"],last_val=float(hist[-1]["val_loss"]),
                             loop_seconds=s["loop_seconds"],total_seconds=s["total_seconds"],
                             parameters=load(k).config["parameters"],bytes=weights(k).stat().st_size,
                             checkpoint_sha256=sha256(weights(k))))
    save("training",training,["group"])
    save("offline",offline,["group","partition","label","method","axis"])
    lookup={(r["controller"],r["label"]):r for r in cells}
    off={r["controller"]:r["rmse"] for r in offline if r["method"]=="bounded" and r["partition"]=="all" and r["axis"]=="all"}
    paired=[]
    for name in LSTMS:
        for ref in ("new_H5-S1","new_D100","LSTM-5"):
            other=ref+"_"+name.split("_")[1]
            if name==other:
                continue
            for a in cells:
                if a["controller"]!=name:
                    continue
                b=lookup[other,a["label"]]
                diff={k:a[k]-b[k] for k in ("rmse","transient","steady","success_pct","complete_pct","recovered_pct","clip_pct","delta_u")
                      if k in a and k in b}
                paired.append(dict(**labels(name),reference=labels(other)["group"],label=a["label"],
                                   offline_rmse=off[name]-off[other],**diff))
    save("paired",paired,["group","reference","label"])
    print("models",len(ALL),"rows",len(allrows),"excluded",sorted(exclude))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["archive","5","10","25","combine","serial"])
    stage=ap.parse_args().stage
    if stage=="serial":
        serial()
    elif stage=="combine":
        combine()
    else:
        score(BASE if stage=="archive" else [f"LSTM-{stage}_{s}" for s in SEEDS])
