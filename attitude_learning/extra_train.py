"""Validation-only comparison and conditional extension of the phase-5 budget."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from .ablation import SEEDS, GROUPS, paths
from .closed_metrics import csv_save
from .collect_data import sha256, write_json
from .phase5_stats import table
from .train import train, PARAMS, FORMAL

OUT = Path("results/phase5_extra")
CK = Path("checkpoints/phase5_extra")
MAIN = ("D100","H5-S1")
RULE = dict(groups=list(MAIN), seeds=list(SEEDS), training=dict(PARAMS,epochs=600,patience=60),
            per_check=172, max_updates=103200, threshold=.10, window=60, plateau=.01,
            require="both groups, each median gain >= threshold, >=2 positive and >=2 plateau")
RULE["training"].pop("seed")


def keys(groups):
    return [f"{g}_{s}" for s in SEEDS for g in groups]


def train_one(key):
    group, seed = key.split("_")
    subset, length, stride = GROUPS[group]
    train(FORMAL, OUT/"train"/key, CK/key, length, subset=subset, stride=stride, seed=int(seed),
          epochs=RULE["training"]["epochs"], patience=RULE["training"]["patience"])


def launch(key):
    summary = OUT/"train"/key/"summary.json"
    if not summary.exists():
        with (OUT/"train"/(key+".log")).open("x") as log:
            subprocess.run([sys.executable,"-u","-m","attitude_learning.extra_train","--job",key],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    info = json.loads(summary.read_text())
    assert info["checkpoint_sha256"] == sha256(CK/key/"best.pt")
    return info


def compare(key):
    old = json.loads((paths(key)[0]/"summary.json").read_text())
    src = OUT/"train"/key
    new = json.loads((src/"summary.json").read_text())
    history = table(src/"history.csv")
    val = np.array([float(r["val_loss"]) for r in history])
    assert val.argmin()+1 == new["best_epoch"] and val.min()==new["best_val"]
    assert new["updates"]==len(val)*172 <= RULE["max_updates"]
    config = json.loads((CK/key/"config.json").read_text())
    orig = json.loads((paths(key)[1]/"config.json").read_text())
    for attr in ("normalization","model","data_sha256","parameters"):
        assert config[attr]==orig[attr]
    before = val[:-RULE["window"]].min()
    gain = 1-new["best_val"]/old["best_val"]
    tail = 1-val.min()/before
    return dict(model=key,group=key.split("_")[0],old_val=old["best_val"],new_val=new["best_val"],
                gain=gain,tail_gain=tail,plateau=bool(tail<RULE["plateau"]),
                best_check=new["best_epoch"],best_train=new["best_train"],
                checks=len(val),updates=new["updates"],early_stop=len(val)<600,
                final_train=float(history[-1]["train_loss"]),final_val=val[-1],
                seconds=new["loop_seconds"],total_seconds=new["total_seconds"])


def decide():
    rows = [compare(k) for k in keys(MAIN)]
    result = {}
    for g in MAIN:
        a = [r for r in rows if r["group"]==g]
        gains = np.array([r["gain"] for r in a])
        result[g] = dict(median=float(np.median(gains)),positive=int((gains>0).sum()),
                         stable=sum(r["plateau"] for r in a))
    extend = all(v["median"]>=RULE["threshold"] and v["positive"]>=2 and v["stable"]>=2
                 for v in result.values())
    return dict(groups=result,extend=extend,rule_hash=sha256(OUT/"training_rule.json"))


def main(workers):
    (OUT/"train").mkdir(parents=True,exist_ok=True)
    path = OUT/"training_rule.json"
    if not path.exists():
        write_json(path,RULE)
    assert json.loads(path.read_text())==RULE
    def batch(names):
        with ThreadPoolExecutor(workers) as pool:
            for k,info in zip(names,pool.map(launch,names)):
                print(datetime.now().isoformat(),k,info,flush=True)
    print(datetime.now().isoformat(),RULE,flush=True)
    batch(keys(MAIN))
    gate = decide()
    if not (OUT/"decision.json").exists():
        write_json(OUT/"decision.json",gate)
    assert json.loads((OUT/"decision.json").read_text())==gate
    print("validation decision",gate,flush=True)
    if gate["extend"]:
        batch(keys([g for g in GROUPS if g not in MAIN]))
    csv_save(OUT/"training.csv",[compare(k) for k in keys(GROUPS if gate["extend"] else MAIN)])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--job",choices=keys(GROUPS))
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    if args.job:
        train_one(args.job)
    else:
        main(args.workers)
