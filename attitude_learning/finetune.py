"""Validation-only, zero-state LSTM fine tuning. All training choices locked before fitting."""
import argparse
import copy
import csv
from datetime import datetime
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from .collect_data import sha256, write_json
from .extra_protocol import read_plan
from .lstm import ROOT as ORIGINAL, LSTMPredictor
from .lstm_run import weights, LSTMS
from .lstm_train import outputs
from .mlp_data import FORMAL, load_split, fit_stats, fingerprint
from .train import tensors

OUT = Path("results/phase6_extra")
CK = Path("checkpoints/phase6_extra")
SCHEDULE = dict(mode="min",factor=.5,patience=40,threshold=.001,threshold_mode="rel",
                cooldown=0,min_lr=1e-5,eps=1e-8)
RULES = dict(max_cycles=600,updates_per_validation=172,batch_size=1024,lr=1e-4,
             adam=dict(betas=[.9,.999],eps=1e-8,weight_decay=0,amsgrad=False),
             optimizer="Adam reset",scheduler="ReduceLROnPlateau",schedule=SCHEDULE,
             device="cpu",threads=2,dtype="float32",loss="standardized MSE before clipping",
             initial="cycle 0 is candidate and scheduler reference", selection="strict lowest validation",
             window=100,small_gain=.005,min_floor_cycles=40,
             plateau="at multiples of 100, two consecutive small gains plus >=40 cycles at min_lr",
             overfit_block=25,overfit_change=.01,
             overfit="at multiples of 25, no best in last 75, three block means strictly train down and val up, first-to-last >=1% in both",
             priority=["overfit","plateau","budget"],baseline_atol=1e-8,
             input="phase6 per-position stats, stride 1, repeat first, zero h0 and c0 per window")


def data_for(key):
    source=weights(key)
    net=LSTMPredictor(source)
    cfg=net.config
    h=cfg["model"]["history_len"]
    assert cfg["data_sha256"]==fingerprint(FORMAL)
    assert sum(w.numel() for w in net.model.parameters())==5603
    def partition(part):
        d=load_split(FORMAL,part,h,stride=1)
        if part=="train":
            assert fit_stats(d)==net.stats
        x,y=tensors(d,net.stats)
        return x.view(-1,h,9),y
    return net,partition("train"),partition("val")


def metrics(model,train,val):
    model.eval()
    return tuple(torch.nn.functional.mse_loss(outputs(model,x),y).item() for x,y in (train,val))


def preflight():
    OUT.mkdir(exist_ok=True,parents=True)
    assert read_plan()==json.loads((ORIGINAL/"protocol.json").read_text())
    cfg=dict(rules=RULES,torch=str(torch.__version__),data_sha256=fingerprint(FORMAL),
             evaluation=sha256(ORIGINAL/"protocol.json"),models={})
    for key in LSTMS:
        path=weights(key)
        d=torch.load(path,map_location="cpu",weights_only=True)
        assert set(d)=={"state_dict","config"}
        cfg["models"][key]=dict(source=str(path),sha256=sha256(path),seed=d["config"]["training"]["seed"],
                                 original_best_cycle=d["config"]["best_epoch"],arch=d["config"]["model"])
    write_json(OUT/"protocol.json",cfg)
    results={}
    for key in LSTMS:
        net,x,v=data_for(key)
        tr,val=metrics(net.model,x,v)
        ref=json.loads((ORIGINAL/"train"/key/"summary.json").read_text())
        results[key]=dict(train=tr,val=val,train_delta=tr-ref["best_train"],val_delta=val-ref["best_val"])
        print(key,results[key],flush=True)
        np.testing.assert_allclose([tr,val],[ref["best_train"],ref["best_val"]],rtol=0,atol=RULES["baseline_atol"])
        del net,x,v
    write_json(OUT/"initial.json",results)
    write_json(OUT/"lock.json",{p:sha256(OUT/p) for p in ("initial.json","protocol.json")})


def decision(history):
    """history includes cycle zero. Only full blocks of fresh training count."""
    t=len(history)-1
    b=RULES["overfit_block"]
    w=RULES["window"]
    floor=sum(r["lr"]==SCHEDULE["min_lr"] for r in history[1:])
    gain=1-history[-1]["best_val"]/history[-1-w]["best_val"] if t and t%w==0 else None
    overfit=False
    if t>=3*b and t%b==0 and t-history[-1]["best_cycle"]>=3*b:
        tr,va=[np.array([r[k] for r in history[-3*b:]]).reshape(3,b).mean(1) for k in ("train","val")]
        c=RULES["overfit_change"]
        overfit=tr[0]>tr[1]>tr[2] and va[0]<va[1]<va[2] and tr[2]<=tr[0]*(1-c) and va[2]>=va[0]*(1+c)
    plateau=(gain is not None and t>=2*w and floor>=RULES["min_floor_cycles"] and
             max(gain,1-history[t-w]["best_val"]/history[t-2*w]["best_val"])<RULES["small_gain"])
    reason="overfit" if overfit else "plateau" if plateau else "budget" if t==RULES["max_cycles"] else ""
    return dict(window_gain=gain,floor_cycles=floor,stop=reason)


def fit(key):
    lock=json.loads((OUT/"lock.json").read_text())
    for name,digest in lock.items():
        assert sha256(OUT/name)==digest
    protocol=json.loads((OUT/"protocol.json").read_text())
    old=protocol["models"][key]
    assert protocol["rules"]==RULES and sha256(weights(key))==old["sha256"]
    dest=OUT/"train"/key
    ck=CK/key
    dest.mkdir(parents=True,exist_ok=True)
    ck.mkdir(parents=True,exist_ok=True)
    seed=old["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net,(x,y),(vx,vy)=data_for(key)
    model=net.model.requires_grad_(True)
    tr,val=metrics(model,(x,y),(vx,vy))
    initial=json.loads((OUT/"initial.json").read_text())[key]
    assert (tr,val)==(initial["train"],initial["val"])
    opt=torch.optim.Adam(model.parameters(),lr=RULES["lr"],**RULES["adam"])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**SCHEDULE)
    scheduler.step(val)
    state=copy.deepcopy(model.state_dict())
    best,best_cycle=val,0
    history=[]
    start=perf_counter()
    updates=0
    recovery=ck/"progress.pt"
    first=0
    if recovery.exists():
        snap=torch.load(recovery,weights_only=True,map_location="cpu")
        assert snap["source"]==old and snap["lock"]==lock
        model.load_state_dict(snap["model"])
        opt.load_state_dict(snap["optimizer"])
        scheduler.load_state_dict(snap["scheduler"])
        torch.set_rng_state(snap["rng"])
        history,state=snap["history"],snap["best"]
        first=len(history)
        row=history[-1]
        t=row["cycle"]
        assert first==t+1
        updates,best,best_cycle=row["updates"],row["best_val"],row["best_cycle"]
        tr,val,lr=row["train"],row["val"],row["lr"]
        start-=snap["elapsed"]
        print("restored cycle",t,flush=True)
    if (dest/"history.csv").exists():
        (dest/"history.csv").rename(dest/("history-"+datetime.now().strftime("%Y%m%d-%H%M%S")+".csv"))
    with (dest/"history.csv").open("x",newline="") as f:
        if history:
            writer=csv.DictWriter(f,fieldnames=list(row),lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
        for t in range(first,first if history and row["stop"] else RULES["max_cycles"]+1):
            tic=perf_counter()
            peak=0.
            lr=opt.param_groups[0]["lr"]
            if t:
                model.train()
                for idx in torch.randperm(len(x)).split(RULES["batch_size"]):
                    opt.zero_grad(set_to_none=True)
                    loss=torch.nn.functional.mse_loss(model(x.index_select(0,idx)),y.index_select(0,idx))
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True)
                    peak=max(peak,norm.item())
                    opt.step()
                    updates+=1
                tr,val=metrics(model,(x,y),(vx,vy))
                assert np.isfinite([tr,val]).all() and updates==172*t
                scheduler.step(val)
            improved=val<best
            if improved:
                best,best_cycle=val,t
                state=copy.deepcopy(model.state_dict())
            row=dict(cycle=t,updates=updates,train=tr,val=val,lr=lr,next_lr=opt.param_groups[0]["lr"],
                     grad_max=peak,grad_finite=True,improved=improved,best_cycle=best_cycle,best_val=best,
                     bad_epochs=scheduler.num_bad_epochs,seconds=perf_counter()-tic)
            history.append(row)
            row.update(decision(history))
            if not t:
                writer=csv.DictWriter(f,fieldnames=list(row),lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            temp=ck/"progress.tmp"
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                            best=state,history=history,rng=torch.get_rng_state(),source=old,
                            lock=lock,elapsed=perf_counter()-start),temp)
            temp.replace(recovery)
            print(datetime.now().isoformat(),key,t,tr,val,lr,best_cycle,row["stop"],flush=True)
            if row["stop"]:
                break
    seconds=perf_counter()-start
    config=dict(net.config, best_epoch=best_cycle,best_val=best,training=dict(RULES,seed=seed),
                fine_tuning_source=old,protocol_hash=lock["protocol.json"])
    path=ck/"best.pt"
    torch.save(dict(config=config,state_dict=state),path)
    write_json(ck/"config.json",config)
    # Keep the last training state separate from the selected evaluation weights.
    torch.save(dict(cycle=t,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                    torch_rng=torch.get_rng_state()),ck/"last_training_state.pt")
    restored=LSTMPredictor(path)
    btrain,bval=metrics(restored.model,(x,y),(vx,vy))
    assert bval==best and btrain==history[best_cycle]["train"] and bval<=initial["val"]
    summary=dict(model=key,cycles=t,updates=updates,stop=row["stop"],best_cycle=best_cycle,
                 original_val=initial["val"],best_val=best,rel_gain=1-best/initial["val"],
                 best_train=btrain,final_train=tr,final_val=val,lr=lr,floor_cycles=row["floor_cycles"],
                 seconds=seconds,checkpoint_sha256=sha256(path),bytes=path.stat().st_size)
    write_json(dest/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("key",choices=["preflight",*LSTMS])
    args=parser.parse_args()
    torch.set_num_threads(RULES["threads"])
    torch.use_deterministic_algorithms(True)
    preflight() if args.key=="preflight" else fit(args.key)
