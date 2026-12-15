"""Run independent fresh simulations using a read-only protocol and selected checkpoints."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from .ablation import GROUPS,paths
from .closed_loop import stop_reason
from .collect_data import sha256,write_json
from .extra_control import simulate
from .extra_protocol import read_plan
from .extra_train import MAIN, OUT, CK, keys, decide
from .models import Predictor
from .phase5_run import offline

RUN = OUT/"runs"
OLD = ["PID","RatePID"]+["old_"+k for k in keys(MAIN)]


def checkpoints(name):
    era,key=name.split("_",1)
    return paths(key) if era=="old" else (OUT/"train"/key,CK/key)


def job(name):
    torch.set_num_threads(1)
    cfg=read_plan()
    dest=RUN/name
    dest.mkdir(parents=True)
    meta=dict(name=name, protocol=sha256(OUT/"protocol.json"))
    net=None
    secondary=False
    if name not in ("PID","RatePID"):
        folder,ckpt=checkpoints(name)
        summary=json.loads((folder/"summary.json").read_text())
        weight=ckpt/"best.pt"
        net=Predictor(weight)
        net.model.requires_grad_(False)
        if sha256(weight)!=summary["checkpoint_sha256"] or net.config!=json.loads((ckpt/"config.json").read_text()):
            raise ValueError(name)
        secondary=name.split("_",1)[1] not in cfg["main"]
        meta.update(weight=str(weight),sha256=sha256(weight),offline=offline(net,dest))
    write_json(dest/"meta.json",meta)
    with (dest/"runs.jsonl").open("x") as f:
        for s in cfg["cases"]:
            if (name=="RatePID" and s["suite"]!="noise") or (secondary and s["suite"]!="fixed"):
                continue
            d,phy=simulate(s,net,name=="RatePID")
            path=dest/(s["code"]+".npz")
            with path.open("xb") as file:
                np.savez_compressed(file,**d)
            row=dict(code=s["code"],actual=len(d["state"]),stop=stop_reason(d,s["steps"]),
                     sha256=sha256(path),**phy)
            print(json.dumps(row),file=f,flush=True)
            print(name,s["code"],row["actual"],row["stop"],flush=True)
    print("FINISHED",name)


def launch(name):
    log=RUN/(name+".log")
    if log.exists() and log.read_text().rstrip().endswith("FINISHED "+name):
        return name
    with log.open("x") as stream:
        subprocess.run([sys.executable,"-u","-m","attitude_learning.extra_run","--job",name],
                       stdout=stream,stderr=subprocess.STDOUT,check=True)
    return name


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job")
    p.add_argument("--stage",choices=["old","primary","secondary"],default="old")
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.job:
        job(args.job)
    else:
        RUN.mkdir(exist_ok=True)
        names=OLD
        if args.stage!="old":
            gate=json.loads((OUT/"decision.json").read_text())
            if gate!=decide():
                raise ValueError("Changed budget decision")
            if args.stage=="primary":
                names=["new_"+k for k in keys(MAIN)]
            else:
                names=["new_"+k for k in keys(GROUPS) if k not in keys(MAIN)] if gate["extend"] else []
        print(names,flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            for name in pool.map(launch,names):
                print("complete",name,flush=True)
