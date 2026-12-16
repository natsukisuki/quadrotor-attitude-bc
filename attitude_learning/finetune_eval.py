"""Run the frozen retest, including unchanged original candidates, in fresh simulations."""
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .closed_loop import NeuralControl, stop_reason
from .closed_metrics import csv_save, timing
from .collect_data import sha256, write_json
from .extra_control import simulate
from .extra_protocol import read_plan
from .extra_score import grouped
from .finetune import OUT, CK, ORIGINAL, LSTMS
from .lstm import LSTMPredictor
from .lstm_run import weights, folder, labels, ALL, offline
from .lstm_score import score_one
from .mlp_data import FORMAL, load_split
from .phase5_scenarios import History
from .phase5_stats import table

STATS=OUT/"stats"


def load(key,tuned):
    if tuned:
        f=CK/key/"best.pt"
        summary=json.loads((OUT/"train"/key/"summary.json").read_text())
        assert sha256(f)==summary["checkpoint_sha256"]
    else:
        f=weights(key)
    net=LSTMPredictor(f)
    assert net.config==json.loads((f.parent/"config.json").read_text())
    return net,f


def protocol():
    cfg=read_plan()
    digest=sha256(ORIGINAL/"protocol.json")
    assert json.loads((ORIGINAL/"protocol.json").read_text())==cfg
    assert json.loads((OUT/"protocol.json").read_text())["evaluation"]==digest
    return cfg,digest


def verify_archive():
    cfg,digest=protocol()
    validation=[]
    for key in ALL:
        src=folder(key)
        meta=json.loads((src/"meta.json").read_text())
        assert meta["protocol"]==digest
        if key!="PID":
            assert sha256(weights(key))==meta["sha256"]
        manifest=[json.loads(line) for line in (src/"runs.jsonl").read_text().splitlines()]
        assert len(manifest)==160
        for s,r in zip(cfg["cases"],manifest):
            assert s["code"]==r["code"] and sha256(src/(s["code"]+".npz"))==r["sha256"]
        scores=table(ORIGINAL/"scored"/key/"scores.csv")
        assert len(scores)==176
        validation.append(dict(controller=key,raw=len(manifest),scores=len(scores),protocol=digest))
        print(key,"verified",flush=True)
    csv_save(OUT/"archive.csv",validation)


def run(key):
    cfg,digest=protocol()
    net,path=load(key,True)
    dest=OUT/"runs"/key
    dest.mkdir(parents=True)
    offline(key,net,root=OUT)
    write_json(dest/"meta.json",dict(protocol=digest,weight=str(path),sha256=sha256(path)))
    with (dest/"runs.jsonl").open("x") as f:
        for s in cfg["cases"]:
            d,phy=simulate(s,net)
            p=dest/(s["code"]+".npz")
            with p.open("xb") as stream:
                np.savez_compressed(stream,**d)
            row=dict(code=s["code"],actual=len(d["step"]),stop=stop_reason(d,s["steps"]),sha256=sha256(p),**phy)
            print(json.dumps(row),file=f,flush=True)
            print(key,row["code"],row["actual"],row["stop"],flush=True)
    x=load_split(FORMAL,"train")["x"][:,:3]
    score_one(key,cfg,[x.min(0),x.max(0)],src=dest,net=net,cache=OUT/"scored")


def launch(key):
    if not (OUT/"scored"/key/"audit.json").exists():
        with (OUT/"runs"/(key+".log")).open("x") as f:
            subprocess.run([sys.executable,"-u","-m","attitude_learning.finetune_eval","--key",key],
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    print(key,"complete",flush=True)


def serial():
    """Phase 6 procedure, alternating the measurement order of each seed pair."""
    with np.load("results/phase5/runs/PID/47.npz") as f:
        x,t=f["state"],f["target"]
    rows=[]
    for i,key in enumerate(LSTMS):
        for tuned in ((False,True) if i%2==0 else (True,False)):
            net,p=load(key,tuned)
            def new():
                return NeuralControl(History(net),x[0])
            m=new()
            for s,target in zip(x[:32],t[:32]):
                m.act(s,target)
            actions=[]
            for _ in range(3):
                m=new()
                actions.extend(m.act(s,target) for s,target in zip(x,t))
            row=dict(**labels(key),stage="tuned" if tuned else "original",
                     parameters=sum(z.numel() for z in net.model.parameters()),bytes=p.stat().st_size)
            for k in ("infer","control"):
                row.update({k+"_"+n:v for n,v in timing(np.array([a[k+"_us"] for a in actions])).items()})
            rows.append(row)
            print(row,flush=True)
    csv_save(STATS/"serial.csv",rows)
    csv_save(STATS/"serial_groups.csv",list(grouped(rows,["stage","group"])))


def live():
    read_plan_cached=read_plan()["cases"]
    rows=[]
    for key in LSTMS:
        for stage,src in (("original",ORIGINAL),("tuned",OUT)):
            groups=defaultdict(list)
            for s in read_plan_cached:
                with np.load(src/"runs"/key/(s["code"]+".npz")) as d:
                    for k in ("infer_us","control_us"):
                        suite=s["suite"] if s["suite"]!="fixed" else s["family"]
                        for tag in ("all",suite):
                            groups[tag,k].append(d[k])
            for (tag,k),v in groups.items():
                rows.append(dict(**labels(key),stage=stage,suite=tag,field=k,**timing(np.concatenate(v))))
    csv_save(STATS/"live.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--key",choices=LSTMS)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--timing",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.verify:
        verify_archive()
    elif args.key:
        run(args.key)
    elif args.timing:
        STATS.mkdir(exist_ok=True)
        serial()
        live()
    else:
        (OUT/"runs").mkdir(exist_ok=True)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(launch,LSTMS))
