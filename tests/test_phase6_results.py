"""Compare saved phase-6 artifacts independently against source data and traces."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch

from attitude_learning.lstm import ROOT, WEIGHTS
from attitude_learning.lstm_run import load,LSTMS,ALL,folder
from attitude_learning.mlp_data import FORMAL
from attitude_learning.phase5_stats import table

ST=ROOT/"stats"
RESULTS=pytest.mark.skipif(not (ST/"serial.csv").is_file(),reason="requires completed local phase-6 archives")


@RESULTS
def test_training_normalization_and_labels():
    ids=json.loads((FORMAL/"index/splits.json").read_text())
    assert sorted(ids['train']+ids['val']+ids['test'])==list(range(300))
    def arrays(i):
        with np.load(FORMAL/f"ep_{i:04d}.npz") as d:
            return np.c_[d["state"][:,7:10], d["state"][:,13:16], d["target"]],d["u"]
    train=[arrays(i) for i in ids["train"]]
    test_y=np.concatenate([arrays(i)[1] for i in ids["test"]])
    stats={}
    for lag in range(25):
        z=np.concatenate([a[np.maximum(0,np.arange(len(a))-lag)] for a,b in train])
        stats[lag]=(z.mean(0),z.std(0))
    y=np.concatenate([b for a,b in train])
    for name in LSTMS:
        cfg=json.loads((WEIGHTS/name/"config.json").read_text())
        h=cfg["model"]["history_len"]
        for idx,k in enumerate(("mean","std")):
            a=np.concatenate([stats[j][idx] for j in reversed(range(h))])
            np.testing.assert_allclose(cfg["normalization"]["x"][k],a,rtol=0,atol=1e-12)
            np.testing.assert_allclose(cfg["normalization"]["u"][k],(y.mean(0),y.std(0))[idx])
        with np.load(ROOT/"offline"/name/"predictions.npz") as out:
            np.testing.assert_array_equal(test_y,out["u"])
            np.testing.assert_array_equal(out["bounded"], np.clip(out["raw"],-3200,3200))
            assert len(out["u"])==21960


@RESULTS
@pytest.mark.parametrize("key",LSTMS)
def test_selection_and_causal_reset(key):
    torch.set_num_threads(1)
    net=load(key)
    h=net.width//9
    hist=np.genfromtxt(ROOT/"train"/key/"history.csv",names=True,delimiter=",")
    assert hist["val_loss"].argmin()+1==net.config["best_epoch"]
    assert hist["updates"][-1]==len(hist)*172
    assert np.isfinite(hist.tolist()).all()
    with np.load(folder(key)/"fixed_47_0.npz") as f:
        x=f["x"]
        u=f["u"]
        net.predict(x[-h:])
        np.testing.assert_allclose(net.predict(np.tile(x[0],(h,1))),u[0],atol=.01,rtol=0)
        np.testing.assert_allclose(net.predict(x[7:7+h]),u[6+h],atol=.01,rtol=0)
    for bad in [np.zeros((h-1,9)),np.full((h,9),np.nan),np.full((h,9),np.inf)]:
        with pytest.raises(ValueError):
            net.raw(bad)


@RESULTS
def test_fixed_scoring():
    specs=json.loads((ROOT/"protocol.json").read_text())["cases"]
    rows=table(ST/"closed.csv")
    for key in ALL:
        for label,n in (("ID",30),("G",38),("hold",1)):
            subset=[s for s in specs if s["suite"]=="fixed" and s["family"].startswith(label)]
            assert len(subset)==n
            passes=complete=0
            for s in subset:
                with np.load(folder(key)/(s["code"]+".npz")) as f:
                    if len(f["state"])!=s["steps"] or any(f[k].any() for k in ("contact","unsafe","done")):
                        continue
                    e=abs(np.rad2deg(f["state"][:,7:10]-f["target"]))
                complete+=1
                if s["kind"]=="hold":
                    passes+=int(e.max()<=1)
                elif s["kind"] in ("sine","random"):
                    passes+=int(np.linalg.norm(e)/np.sqrt(e.size)<=5)
                else:
                    passes+=int(e.reshape(1 if s["kind"]=="settle" else 4,-1,3)[:,-48:].max()<=1)
            row=next(r for r in rows if r["controller"]==key and r["label"]==label)
            assert (passes,complete)==(int(float(row["passed"])),int(float(row["complete_count"])))
