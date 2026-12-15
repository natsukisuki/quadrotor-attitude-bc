"""Rescore raw records. Use identical cases in paired cells, including full-length misses."""
import argparse
import json
from collections import defaultdict

import numpy as np

from .ablation import GROUPS
from .closed_metrics import csv_save
from .collect_data import sha256,write_json
from .extra_metrics import evaluate
from .extra_protocol import ORIG,read_plan
from .extra_run import OLD,RUN
from .extra_train import OUT,MAIN,keys,compare
from .mlp_data import load_split,FORMAL
from .phase5_stats import table

CACHE=OUT/"scored"


def numeric(row):
    result={}
    for k,v in row.items():
        if v=="":
            continue
        if v in ("True","False"):
            v=int(v=="True")
        else:
            try:
                v=float(v)
            except ValueError:
                pass
        result[k]=v
    return result


def labels(name):
    if name in ("PID","RatePID"):
        return dict(group=name,model=name,seed=0)
    era,group,seed=name.split("_")
    return dict(group=group+("-240" if era=="old" else "-600"),model=group,seed=int(seed))


def load(name,spec):
    archive=name.startswith("old_") and name not in OLD
    file=ORIG/"runs"/name[4:]/(str(spec["id"])+".npz") if archive else RUN/name/(spec["code"]+".npz")
    with np.load(file) as f:
        return dict(f)


def score_models(names):
    CACHE.mkdir(exist_ok=True)
    cfg=read_plan()
    pending=[name for name in names if not (CACHE/(name+".csv")).exists()]
    if not pending:
        return
    x=load_split(FORMAL,"train")["x"][:,:3]
    ranges=[x.min(0),x.max(0)]
    for name in pending:
        archive=name.startswith("old_") and name not in OLD
        if not archive:
            manifest=[json.loads(l) for l in (RUN/name/"runs.jsonl").read_text().splitlines()]
            meta=json.loads((RUN/name/"meta.json").read_text())
            assert meta["protocol"]==sha256(OUT/"protocol.json")
        entries=[]
        for s in cfg["cases"]:
            if name=="RatePID" and s["suite"]!="noise":
                continue
            if name.split("_",1)[-1] not in cfg["main"] and name not in ("PID","RatePID") and s["suite"]!="fixed":
                continue
            log=load(name,s)
            if not archive:
                line=next(r for r in manifest if r["code"]==s["code"])
                assert line["sha256"]==sha256(RUN/name/(s["code"]+".npz"))
                assert len(log["state"])==line["actual"]
            for row in evaluate(name,s,log,ranges):
                entries.append(dict(**labels(name),**row))
        csv_save(CACHE/(name+".csv"),entries)
        print("scored",name,len(entries),flush=True)


def selections(r):
    suite=r["suite"]
    if suite=="fixed":
        yield r["family"]
        if r["family"]=="ID":
            yield "ID_"+r["kind"]
            if r["kind"] in ("single","multi","settle"):
                yield "ID_static"
        if r["family"].startswith("G"):
            yield "G"
    elif suite=="noise":
        yield f"noise_{r['setting']}_{int(r['level'])}"
    elif suite in ("step","sine"):
        yield f"{suite}_{r['setting']:g}"
        if suite=="step":
            yield f"step_{r['setting']:g}_L{int(r['level'])}"
    else:
        yield f"{suite}_{int(r['horizon'])}s_{r['setting']:g}"
        yield f"{suite}_{int(r['horizon'])}s"


def aggregate(rows,excluded):
    full=[r for r in rows if (r["code"],r["horizon"]) not in excluded]
    a=dict(cases=len(rows),matched=len(full),passed=sum(r["success"] for r in rows),
           complete_count=sum(r["complete"] for r in rows))
    for k in ("complete","success","end_early","original_violation","beyond45","beyond75",
              "outside_train","contact","recovered"):
        if k in rows[0]:
            a[k+"_pct"]=100*np.mean([r[k] for r in rows])
    a["duration"]=sum(r["actual_s"] for r in rows)
    # Peaks for terminated cases are maxima observed before the stop, not full-horizon estimates.
    for k in ("geo_max","tilt_max","max_roll_pitch","pulse_peak","after_peak"):
        if k in rows[0]:
            a[k]=max(r[k] for r in rows)
    for k in ("rmse","rmse_roll","rmse_pitch","rmse_yaw","mae","clip_pct","pwm_clip_pct","rpm_clip_pct",
              "delta_u","transient","steady","tail_peak","settle_s","recovery_s",
              "gain_roll","gain_pitch","gain_yaw","lag_deg_roll","lag_deg_pitch","lag_deg_yaw",
              "lag_ms_roll","lag_ms_pitch","lag_ms_yaw"):
        matched=[r for r in full if k in r]
        if k=="recovery_s":
            matched=[r for r in rows if k in r]
            a["recovery_n"]=len(matched)
        if not matched:
            continue
        vals=np.array([r[k] for r in matched])
        w=[r["frames"] for r in matched]
        if k.startswith("rmse"):
            a[k]=np.sqrt(np.average(vals**2,weights=w))
        elif k in ("transient","steady"):
            a[k]=np.sqrt(np.average(vals**2,weights=[r["segments"] for r in matched]))
        elif k=="delta_u":
            a[k]=np.sqrt(np.average(vals**2,weights=np.array(w)-1))
        elif k=="mae" or k.endswith("clip_pct"):
            a[k]=np.average(vals,weights=w)
        elif k=="tail_peak":
            a[k]=max(vals)
        else:
            a[k]=np.mean(vals)
    return a


def grouped(rows,by):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in by)].append(row)
    for fields,items in groups.items():
        r=dict(zip(by,fields),n=len(items))
        for k in dict.fromkeys(k for a in items for k in a):
            if k in by or k in ("seed","id","controller","model","group","label"):
                continue
            values=[a[k] for a in items if k in a]
            if not values or not all(isinstance(v,(float,int,np.number)) for v in values):
                continue
            r[k+"_mean"]=np.mean(values)
            if len(values)>1:
                r[k+"_sd"]=np.std(values,ddof=1)
            if len(values)!=len(items):
                r[k+"_n"]=len(values)
        yield r


def deltas(rows,case=False):
    def ident(r):
        return (r["controller"],r["code"],r["horizon"]) if case else (r["controller"],r["label"])
    lookup={ident(r):r for r in rows}
    for r in rows:
        if not r["controller"].startswith("new_"):
            continue
        other=lookup[("old_"+r["controller"][4:],*ident(r)[1:])]
        info=dict(model=r["model"],seed=r["seed"])
        if case:
            info.update(code=r["code"],horizon=r["horizon"],both_complete=int(r["complete"] and other["complete"]))
        else:
            info.update(label=r["label"])
        for k,v in r.items():
            if k not in other or k in ("seed","id","variant","level","setting","horizon","planned_s"):
                continue
            if case and not info["both_complete"] and k not in ("actual_s","success","complete","end_early","beyond45","beyond75","recovered"):
                continue
            if k=="recovery_s" and not case and r["recovery_n"]!=r["cases"]:
                continue
            if k=="recovery_s" and not case and other["recovery_n"]!=r["cases"]:
                continue
            if isinstance(v,(int,float,np.number)):
                info[k]=v-other[k]
        yield info


def combine(names,out):
    records=[numeric(r) for name in names for r in table(CACHE/(name+".csv"))]
    excluded={(r["code"],r["horizon"]) for r in records if not r["complete"]}
    out.mkdir()
    csv_save(out/"cases.csv",records)
    csv_save(out/"failures.csv",[r for r in records if not r["success"]])
    write_json(out/"excluded.json",sorted(excluded))
    bins=defaultdict(list)
    for r in records:
        for label in selections(r):
            bins[r["controller"],label].append(r)
    cells=[dict(controller=name,**labels(name),label=label,**aggregate(v,excluded))
           for (name,label),v in bins.items()]
    csv_save(out/"individual.csv",cells)
    csv_save(out/"groups.csv",list(grouped(cells,["group","label"])))
    # Fixed old controls vs extended versions, matched by seed and condition.
    paired=list(deltas(cells))
    csv_save(out/"paired.csv",paired)
    csv_save(out/"paired_groups.csv",list(grouped(paired,["model","label"])))
    csv_save(out/"paired_cases.csv",list(deltas(records,True)))
    training=[]
    for r in (compare(n[4:]) for n in names if n.startswith("new_")):
        key=r["model"]
        old=ORIG/"runs"/key/"meta.json"
        if (RUN/("old_"+key)).exists():
            old=RUN/("old_"+key)/"meta.json"
        a=json.loads(old.read_text())["offline"]
        b=json.loads((RUN/("new_"+key)/"meta.json").read_text())["offline"]
        t=numeric(r)
        for k in ("rmse","mae","rmse_roll","rmse_pitch","rmse_yaw","initial_rmse","pitch194"):
            t.update({"old_"+k:a[k],"new_"+k:b[k],"delta_"+k:b[k]-a[k]})
        training.append(t)
    csv_save(out/"offline.csv",training)
    csv_save(out/"offline_groups.csv",list(grouped(training,["group"])))
    print("models",len(names),"scores incl. relaxed 2s cuts",len(records),"excluded",sorted(excluded))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["old","primary","all"])
    args=parser.parse_args()
    groups=GROUPS if args.stage=="all" and json.loads((OUT/"decision.json").read_text())["extend"] else MAIN
    names=["PID","RatePID"]+[a+"_"+k for a in ("old","new") for k in keys(groups)]
    score_models(OLD if args.stage=="old" else names)
    if args.stage!="old":
        combine(names,OUT/("stats" if args.stage=="all" else "primary"))
