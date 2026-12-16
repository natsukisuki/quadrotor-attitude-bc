"""Evaluate each frozen LSTM in the unchanged phase-5 supplementary protocol."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .ablation import SEEDS
from .closed_loop import cases, reference, stop_reason
from .closed_metrics import csv_save
from .collect_data import sha256, write_json
from .evaluate import rows
from .extra_control import simulate
from .extra_protocol import read_plan
from .extra_run import RUN as ARCHIVE
from .extra_score import labels as mlp_labels
from .lstm import ROOT, WEIGHTS, LENGTHS, LSTMPredictor
from .mlp_data import FORMAL, fingerprint, load_split
from .models import Predictor
from .pid_controller import Expert, DSLPIDControl, LIMIT, common_pwm, mix

RUN = ROOT/"runs"
BASE = ["PID"] + [f"{era}_{group}_{seed}" for era in ("old","new")
                   for group in ("D100","H5-S1") for seed in SEEDS]
LSTMS = [f"LSTM-{h}_{seed}" for h in LENGTHS for seed in SEEDS]
ALL = BASE + LSTMS


def labels(name):
    if name in BASE:
        a=mlp_labels(name)
        return dict(group=a["group"], seed=a["seed"], controller=name)
    group,seed=name.split("_")
    return dict(group=group,seed=int(seed),controller=name)


def folder(name):
    return (ARCHIVE if name in BASE else RUN)/name


def weights(name):
    if name in BASE:
        meta=json.loads((ARCHIVE/name/"meta.json").read_text())
        path=Path(meta["weight"])
        digest=meta["sha256"]
    else:
        path=WEIGHTS/name/"best.pt"
        digest=json.loads((ROOT/"train"/name/"summary.json").read_text())["checkpoint_sha256"]
    if digest!=sha256(path):
        raise ValueError(name)
    return path


def load(name):
    path=weights(name)
    net=(Predictor if name in BASE else LSTMPredictor)(path)
    if net.config["data_sha256"]!=fingerprint(FORMAL):
        raise ValueError("Changed dataset")
    net.model.requires_grad_(False)
    return net


def offline(name,net,*,root=ROOT):
    dest=root/"offline"/name
    dest.mkdir(parents=True)
    h=net.config["model"]["history_len"]
    data=load_split(FORMAL,"test",h,stride=1)
    x=data.pop("x")
    assert x.shape==(21960,9*h)
    data["raw"]=net.raw(x)
    data["bounded"]=np.clip(data["raw"],-LIMIT,LIMIT)
    data["error"]=data["bounded"]-data["u"]
    data["attitude_deg"]=np.max(abs(np.rad2deg(x[:,-9:-6]-x[:,-3:])),axis=1)
    data["amplitude_pwm"]=abs(data["u"]).max(1)
    if name in BASE:
        with np.load(ARCHIVE/name/"offline.npz") as ref:
            np.testing.assert_array_equal(data["bounded"],ref["prediction"])
    np.savez_compressed(dest/"predictions.npz",**data)
    data_rows=list(rows(data,np.array(net.stats["u"]["std"])))
    csv_save(dest/"metrics.csv",data_rows)
    print(name,"offline",data_rows[0],flush=True)


def audit(log,net,spec,check_all=False):
    state=log["state"]
    n=len(state)
    same=np.testing.assert_array_equal
    assert all(np.isfinite(v).all() for v in log.values())
    same(log["step"],np.arange(n))
    same(state[1:],log["next_state"][:-1])
    same(log["target"],reference(spec)[1][:n])
    same(log["next_state"][:,16:], log["rpm"])
    same(log["u"],np.clip(log["u_raw"],-LIMIT,LIMIT))
    obs=state[:,[7,8,9,13,14,15]]
    if "noise" in spec:
        deg,rate=spec["noise"]
        obs+=np.random.default_rng(spec["noise_seed"]).normal(size=(n,6))*([np.deg2rad(deg)]*3+[rate]*3)
        same(obs,log["measurement"])
    x=np.c_[obs,log["target"]]
    same(log["x"],x)
    length=net.config["model"]["history_len"]
    seq=np.stack([x[np.maximum(0,np.arange(n)-j)] for j in reversed(range(length))],axis=1)
    err=abs(net.predict(seq)-log["u"]).max()
    if err>.1:
        raise AssertionError(f"online vs batch {err}")
    m=Expert(state[0]).pid
    for i in (range(n) if check_all else [0,n//2,n-1]):
        u=net.predict(seq[i])
        np.testing.assert_allclose(u,log["u"][i],atol=.01,rtol=0)
        _,pwm,_,rpm=mix(m,common_pwm(m,x[i,:3]),log["u"][i])
        same(log["pwm"][i],pwm)
        same(log["rpm_cmd"][i],rpm)
    return err


def smoke(length):
    probes=cases("smoke",0)+[dict(kind="sine",id=-7,seed=7300,steps=480,initial_deg=[0,0,0],
            hz=[.5,.7,.4],amplitude_deg=[5,4,7],phase_rad=[0,.2,.1])]
    out=ROOT/"smoke" if length==5 else ROOT/f"smoke{length}"
    out.mkdir()
    write_json(out/"cases.json",probes)
    for seed in SEEDS:
        name=f"LSTM-{length}_{seed}"
        net=load(name)
        with patch.object(Expert,"act",side_effect=AssertionError("hidden PID")), \
             patch.object(DSLPIDControl,"_dslPIDAttitudeControl",side_effect=AssertionError("inner PID")), \
             patch.object(DSLPIDControl,"computeControl",side_effect=AssertionError("outer PID")):
            for spec in probes:
                log,_=simulate(dict(spec,suite="smoke"),net)
                np.savez_compressed(out/f"{name}_{spec['kind']}.npz",**log)
                difference=audit(log,net,spec,True)
                print(name,spec["kind"],len(log["step"]),stop_reason(log,spec["steps"]),
                      "max batch delta",difference,"final deg",np.rad2deg(log["next_state"][-1,7:10]),flush=True)
    (out/"PASS").write_text("PASS causal feedback, independent inference and mixer checks\n")


def run(name):
    net=load(name)
    h=net.config["model"]["history_len"]
    if name in BASE:
        offline(name,net)
        return
    check=ROOT/("smoke" if h==5 else f"smoke{h}")/"PASS"
    if not check.exists():
        raise ValueError("Run the interface check before formal simulation")
    cfg=read_plan()
    dest=RUN/name
    dest.mkdir(parents=True)
    offline(name,net)
    write_json(dest/"meta.json",dict(name=name,weight=str(weights(name)),sha256=sha256(weights(name)),
              protocol=sha256(ARCHIVE.parent/"protocol.json"),epoch=net.config["best_epoch"]))
    with (dest/"runs.jsonl").open("x") as stream:
        for spec in cfg["cases"]:
            d,phy=simulate(spec,net)
            path=dest/(spec["code"]+".npz")
            with path.open("xb") as file:
                np.savez_compressed(file,**d)
            row=dict(code=spec["code"],actual=len(d["state"]),stop=stop_reason(d,spec["steps"]),
                     sha256=sha256(path),**phy)
            print(json.dumps(row),file=stream,flush=True)
            print(name,spec["code"],row["actual"],row["stop"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["smoke","run","mlp"])
    ap.add_argument("key",nargs="?")
    args=ap.parse_args()
    torch.set_num_threads(1)
    if args.action=="smoke":
        smoke(int(args.key))
    elif args.action=="mlp":
        for model in BASE[1:]:
            run(model)
    else:
        run(args.key)
