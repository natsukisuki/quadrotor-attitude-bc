"""Independent validation of the stopping policy and saved supplemental experiment."""
import json

import numpy as np
import pytest
import torch

from attitude_learning.collect_data import sha256
from attitude_learning.finetune import OUT, CK, SCHEDULE, ORIGINAL, LSTMS, decision
from attitude_learning.finetune_eval import STATS
from attitude_learning.phase5_stats import table


def test_scheduler_relative_threshold_and_patience():
    opt=torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))],lr=.0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**SCHEDULE)
    sched.step(1.)
    for _ in range(40):
        sched.step(.9995)
    assert opt.param_groups[0]["lr"]==.0001
    sched.step(.9995)
    assert opt.param_groups[0]["lr"]==.00005
    for _ in range(123):
        sched.step(.9995)
    assert opt.param_groups[0]["lr"]==.00001


def test_stop_windows_and_floor():
    rows=[dict(lr=1e-4,train=1,val=1,best_val=1,best_cycle=0) for _ in range(201)]
    assert not decision(rows)["stop"]
    for r in rows[-40:]:
        r["lr"]=1e-5
    assert decision(rows)["stop"]=="plateau"
    rows[-1].update(best_val=.99,best_cycle=200)
    assert not decision(rows)["stop"]
    improving=[dict(lr=1e-4,train=1,val=1-i*.0002,best_val=1-i*.0002,best_cycle=i) for i in range(601)]
    assert decision(improving)["stop"]=="budget"


def test_overfit_requires_consecutive_blocks():
    rows=[dict(train=1-i*.001,val=1+i*.001,best_val=1,best_cycle=0,lr=1e-4) for i in range(76)]
    assert decision(rows)["stop"]=="overfit"
    rows[-1]["best_cycle"]=45
    assert not decision(rows)["stop"]


required=pytest.mark.skipif(not (STATS/"live.csv").exists(),reason="supplementary run not yet scored")


@required
@pytest.mark.parametrize("model",LSTMS)
def test_final_artifacts(model):
    history=table(OUT/"train"/model/"history.csv")
    s=json.loads((OUT/"train"/model/"summary.json").read_text())
    best=min(history,key=lambda r:float(r["val"]))
    assert int(best["cycle"])==s["best_cycle"]
    assert s["best_val"]<=s["original_val"] and len(history)==s["cycles"]+1
    assert s["updates"]==172*s["cycles"] and s["cycles"]<=600
    assert all(np.isfinite([float(r[k]) for k in ("grad_max","train","val","lr")]).all() for r in history)
    final=torch.load(CK/model/"best.pt",weights_only=True,map_location="cpu")
    base=torch.load("checkpoints/phase6/"+model+"/best.pt",weights_only=True,map_location="cpu")
    assert sha256(CK/model/"best.pt")==s["checkpoint_sha256"]
    for key in ("normalization","sampling","model","contract","data_sha256"):
        assert final["config"][key]==base["config"][key]
    assert sum(x.numel() for x in final["state_dict"].values())==5603
    if s["best_cycle"]==0:
        for k in final["state_dict"]:
            assert torch.equal(final["state_dict"][k],base["state_dict"][k])
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(
        torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))],lr=.0001),**SCHEDULE)
    for r in history:
        assert sched.optimizer.param_groups[0]["lr"]==float(r["lr"])
        sched.step(float(r["val"]))
        assert sched.optimizer.param_groups[0]["lr"]==float(r["next_lr"])
    with np.load(ORIGINAL/"offline"/model/"predictions.npz") as a, np.load(OUT/"offline"/model/"predictions.npz") as b:
        for k in ("u","episode_id","step","kind","axis_clip"):
            np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(np.clip(b["raw"],-3200,3200),b["bounded"])


@required
def test_joint_denominators():
    records=table(STATS/"cases.csv")
    assert len(records)==31*176
    excluded={(r["code"],float(r["horizon"])) for r in records if not int(r["complete"])}
    assert excluded==set(map(tuple,json.loads((STATS/"excluded.json").read_text())["joint"]))
    for row in table(STATS/"closed.csv"):
        if row["label"] not in ("ID","G"):
            continue
        subset=[r for r in records if r["stage"]==row["stage"] and r["controller"]==row["controller"]
                and r["suite"]=="fixed" and r["family"].startswith(row["label"])]
        assert len(subset)==(30 if row["label"]=="ID" else 38)
        assert int(row["passed"])==sum(int(r["success"]) for r in subset)
        full=[r for r in subset if (r["code"],float(r["horizon"])) not in excluded]
        assert int(row["matched"])==len(full)
        mse=sum(float(r["rmse"])**2*float(r["frames"]) for r in full)/sum(float(r["frames"]) for r in full)
        assert float(row["rmse"])==pytest.approx(np.sqrt(mse))


@required
def test_progress_and_log_reproduction():
    for key in LSTMS:
        dest=OUT/"train"/key
        h=table(dest/"history.csv")
        previous=OUT/"interrupted_20261215"/"train"/key/"history.csv"
        if previous.exists():
            old=table(previous)
            assert len(old)<=len(h)
            for a,b in zip(old,h):
                for k in ("train","val","lr","updates","best_cycle"):
                    assert a[k]==b[k]
        p=torch.load(CK/key/"progress.pt",map_location="cpu",weights_only=True)
        best=torch.load(CK/key/"best.pt",map_location="cpu",weights_only=True)
        last=torch.load(CK/key/"last_training_state.pt",map_location="cpu",weights_only=True)
        assert p["history"][-1]["cycle"]==last["cycle"]==len(h)-1
        assert p["optimizer"]["state"] and p["scheduler"]==last["scheduler"]
        assert torch.equal(p["rng"],last["torch_rng"])
        for k in p["best"]:
            assert torch.equal(p["best"][k],best["state_dict"][k])
            assert torch.equal(p["model"][k],last["model"][k])


@required
def test_paired_accounting():
    cases=table(STATS/"case_pairs.csv")
    assert len(cases)==9*176
    for r in cases:
        assert bool(r["rmse_delta"])==bool(int(r["old_complete"])*int(r["new_complete"]))
    for key in LSTMS:
        m=table(OUT/"scored"/key/"scores.csv")
        assert len(m)==176
        assert len({r["code"] for r in m})==160
        actual=sum(int(r["frames"]) for r in m if not (r["suite"]=="relaxed" and float(r["horizon"])==2))
        t=next(r for r in table(STATS/"live.csv") if r["controller"]==key and r["stage"]=="tuned"
               and r["suite"]=="all" and r["field"]=="control_us")
        assert actual==int(t["n"])
        for row in m:
            if row["recovered"]:
                assert int(row["recovered"])==int(row["complete"]=="True" and float(row["post_tail_peak"])<=1)
