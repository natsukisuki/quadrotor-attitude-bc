"""Aggregate case-level metrics. The experimental unit is a trained seed, not a frame."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .ablation import GROUPS, OUT, paths
from .closed_metrics import AXES, csv_save
from .collect_data import write_json
from .phase5_protocol import locked
from .phase5_run import RUN


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(rows, fields):
    result = []
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in fields)].append(row)
    for values, records in groups.items():
        summary = dict(zip(fields,values), n=len(records))
        for key in records[0]:
            if key in fields or key in ("controller","seed"):
                continue
            vals = [r[key] for r in records if r[key] is not None]
            if not vals:
                continue
            summary[key+"_mean"] = np.mean(vals)
            summary[key+"_sd"] = np.std(vals, ddof=1) if len(vals)>1 else None
        result.append(summary)
    return result


def pool(records, exclude):
    matched = [r for r in records if int(r["id"]) not in exclude]
    n = len(records)
    result = dict(cases=n, passed=sum(r["success"]=="True" for r in records),
                  aborts=sum(r["complete"]!="True" for r in records), matched=len(matched))
    result["pass_pct"] = 100*result["passed"]/n
    result["duration_s"] = sum(float(r["actual_s"]) for r in records)
    if matched:
        weights = [int(r["frames"]) for r in matched]
        for metric in ("rmse","mae","clip_pct","pwm_clip_pct","rpm_clip_pct"):
            for suffix in ([""] if metric in ("pwm_clip_pct","rpm_clip_pct") else ["",*["_"+a for a in AXES]]):
                k = metric+suffix
                v = np.array([float(r[k]) for r in matched])
                result[k] = (np.sqrt(np.average(v**2,weights=weights)) if metric=="rmse"
                             else np.average(v,weights=weights))
        result["max_abs"] = max(float(r["peak"]) for r in matched)
    return result


def training(key):
    group, seed = key.split("_")
    folder, ckpt = paths(key)
    m = json.loads((RUN/key/"meta.json").read_text())
    log = m["training"]
    cfg = json.loads((ckpt/"config.json").read_text())
    history = table(folder/"history.csv")
    assert float(min(history,key=lambda r:float(r["val_loss"]))["val_loss"])==log["best_val"]
    assert len(history)==log["epochs"]
    passes = cfg.get("sampling",{}).get("passes",1)
    return dict(group=group,seed=int(seed),controller=key,parameters=cfg["parameters"],
                train_samples=cfg["train_samples"], epochs=len(history)*passes,
                validations=len(history), updates=log.get("updates",172*len(history)),
                best_check=log["best_epoch"], best_updates=172*log["best_epoch"],
                best_train=log["best_train"], best_val=log["best_val"], last_val=float(history[-1]["val_loss"]),
                loop_s=log["loop_seconds"], total_s=log["total_seconds"],
                **{"offline_"+k:v for k,v in m["offline"].items()})


def transients(rows):
    def values(column):
        return [float(r[column]) for r in rows if r[column]]
    times = values("settling_s")
    overshoot = sum([values("overshoot_"+a) for a in AXES],[])
    return dict(segments=len(rows), settled=len(times), mean_settle_s=np.mean(times) if times else None,
                tail_mae=np.mean(values("tail_mae")) if rows else None,
                worst_tail=max(values("tail_max"),default=None), overshoot=np.mean(overshoot) if overshoot else None,
                peak_overshoot=max(overshoot, default=None))


def analyze(out):
    cfg = locked()
    keys = cfg["models"]
    ids = [s["id"] for s in cfg["cases"]]
    by_key = {key:table(RUN/key/"episodes.csv") for key in keys}
    exclude = set()
    failures = []
    for key, rows in by_key.items():
        assert [int(r["id"]) for r in rows]==ids
        exclude.update(int(r["id"]) for r in rows if r["complete"]!="True")
        failures.extend(r for r in rows if r["success"]!="True")
    out.mkdir()
    csv_save(out/"failures.csv",failures)
    write_json(out/"excluded_from_pooled_rmse.json",sorted(exclude))
    tr = [training(k) for k in keys if k!="PID"]
    csv_save(out/"training.csv",tr)
    csv_save(out/"training_groups.csv",summarize(tr,["group"]))
    groups, steps, levels, special, pairs = [], [], [], [], []
    for key,rows in by_key.items():
        fields = dict(controller=key,group=key.split("_")[0])
        seg = table(RUN/key/"segments.csv")
        subsets = defaultdict(list)
        graded = defaultdict(list)
        for r in rows:
            family = r["family"]
            subsets[family].append(r)
            if family=="ID":
                subsets[r["kind"]].append(r)
                if r["kind"]!="settle":
                    subsets["tracking"].append(r)
            if family.startswith("G"):
                subsets["G"].append(r)
                graded[(family,int(r["level"]))].append(r)
        for family, records in subsets.items():
            groups.append(dict(**fields,family=family,**pool(records,exclude)))
            if family in ("settle","single","multi","hold","G01","G02","G05","G06","G07"):
                selection = {r["id"] for r in records if int(r["id"]) not in exclude}
                steps.append(dict(**fields,family=family,**transients([a for a in seg if a["id"] in selection])))
        for (family,level), records in graded.items():
            levels.append(dict(**fields,family=family,level=level,**pool(records,exclude)))
        def load(i):
            with np.load(RUN/key/f"{i}.npz") as f:
                return dict(f)
        d = load(194)
        p = load(-1)
        with np.load(RUN/"PID"/"194.npz") as pid:
            n=min(len(d["state"]),len(pid["state"]))
            diff = abs(np.rad2deg(d["state"][:n,8]-pid["state"][:n,8]))
        times = {k:[] for k in (["control_us"] if key=="PID" else ["control_us","infer_us"])}
        gaps = []
        for r in subsets["ID"]+subsets["hold"]:
            with np.load(RUN/key/(r["id"]+".npz")) as f:
                for k in times:
                    times[k].append(f[k])
                if r["family"]=="ID" and int(r["id"]) not in exclude:
                    with np.load(RUN/"PID"/(r["id"]+".npz")) as ref:
                        gaps.append(np.rad2deg(f["state"][:,7:10]-ref["state"][:,7:10]))
        timing = {}
        for k, lst in times.items():
            a = np.concatenate(lst)
            timing.update({k:np.mean(a),k+"_p99":np.percentile(a,99),k+"_max":a.max(),
                           k+"_late":int((a>1e6/240).sum())})
        special.append(dict(**fields,pitch194=d["u"][0,1],pitch194_gap_max=diff.max(),
                            pitch194_positive=int(d["u"][0,1]>0),gap_rmse=np.sqrt(np.mean(np.concatenate(gaps)**2)),
                            hold_peak=abs(np.rad2deg(p["state"][:,7:10])).max(),**timing))
    for name,records,criteria in [("scores",groups,["group","family"]),("response",steps,["group","family"]),
                                   ("levels",levels,["group","family","level"]),("diagnostics",special,["group"])]:
        csv_save(out/(name+".csv"),records)
        csv_save(out/(name+"_groups.csv"),summarize(records,criteria))
    for r in tr:
        key = r["controller"]
        def subset(name):
            return next(s for s in groups if s["controller"]==key and s["family"]==name)
        pairs.append(dict(controller=key,offline=r["offline_rmse"],id_rmse=subset("ID")["rmse"],
                          id_pass=subset("ID")["pass_pct"],g_pass=subset("G")["pass_pct"],
                          gap=next(s["gap_rmse"] for s in special if s["controller"]==key)))
    csv_save(out/"relationship.csv",pairs)
    print("Models",len(keys),"recorded",sum(map(len,by_key.values())),"performance failures",len(failures),
          "aborted",sum(r["complete"]!="True" for r in failures),"excluded IDs",sorted(exclude))
    for k in ("id_rmse","gap","g_pass"):
        x = [p["offline"] for p in pairs]
        y = [p[k] for p in pairs]
        print("offline vs", k, np.corrcoef(x,y)[0,1] if np.ptp(x) and np.ptp(y)
              else "undefined (constant observations)")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT/"stats")
    analyze(parser.parse_args().output)
