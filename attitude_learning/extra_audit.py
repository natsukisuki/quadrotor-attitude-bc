"""Independent record checks and physical endpoints for the supplemental trials."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .ablation import GROUPS
from .closed_loop import reference
from .closed_metrics import csv_save
from .collect_data import sha256
from .extra_protocol import ORIG, read_plan, PULSES
from .extra_train import OUT, MAIN, keys
from .extra_run import OLD, RUN
from .extra_score import load,labels,grouped
from .models import Predictor
from .phase5_stats import table
from .pid_controller import HZ


def audit(name,cfg):
    meta=json.loads((RUN/name/"meta.json").read_text())
    net=None
    if "weight" in meta:
        assert sha256(Path(meta["weight"]))==meta["sha256"]
        net=Predictor(meta["weight"])
    primary=name in ("PID","RatePID") or name.split("_",1)[1] in cfg["main"]
    assert (RUN/(name+".log")).read_text().strip().endswith("FINISHED "+name)
    matched=0
    peak=0.
    count=0
    frames=0
    for s in cfg["cases"]:
        if name=="RatePID" and s["suite"]!="noise" or not primary and s["suite"]!="fixed":
            continue
        d=load(name,s)
        count+=1
        n=len(d["state"])
        frames+=n
        assert all(np.isfinite(a).all() for a in d.values())
        np.testing.assert_array_equal(d["state"][1:],d["next_state"][:-1])
        np.testing.assert_array_equal(d["rpm"],d["next_state"][:,16:])
        np.testing.assert_array_equal(d["u"],np.clip(d["u_raw"],-3200,3200))
        np.testing.assert_array_equal(d["target"],reference(s)[1][:n])
        a=np.abs(np.rad2deg(d["next_state"][:,7:10]))
        caps=[75,75,np.inf] if s["suite"]=="relaxed" else [45,45,90]
        stop=(a>caps).any(1)|(d["next_state"][:,2]<.2)
        np.testing.assert_array_equal(stop,d["unsafe"])
        flags=stop|d["done"]|d["contact"]
        assert not flags[:-1].any() and (n==s["steps"] or flags[-1])
        if "pulse" in s:
            expected=np.zeros((n,3))
            expected[120:136]=s["pulse"][2]
            np.testing.assert_array_equal(d["torque_nm"],expected)
        obs=d["state"][:,[7,8,9,13,14,15]]
        if "noise" in s:
            angle,rate=s["noise"]
            obs+=np.random.default_rng(s["noise_seed"]).normal(size=(n,6))*([np.deg2rad(angle)]*3+[rate]*3)
            np.testing.assert_array_equal(d["measurement"],obs)
        if net is not None:
            x=np.column_stack([obs,d["target"]])
            np.testing.assert_array_equal(x,d["x"])
            _,length,stride=GROUPS[name.split("_")[1]]
            features=np.column_stack([x[np.maximum(0,np.arange(n)-j*stride)] for j in reversed(range(length))])
            peak=max(peak,abs(net.predict(features)-d["u"]).max())
        if s["suite"]=="fixed" and name in OLD:
            key=name.removeprefix("old_")
            with np.load(ORIG/"runs"/key/(str(s["id"])+".npz")) as ref:
                for k in ref.files:
                    if not k.endswith("_us"):
                        np.testing.assert_array_equal(ref[k],d[k])
            matched+=1
        if s["suite"]=="relaxed":
            with np.load(RUN/name/(s["code"].replace("relaxed","strict")+".npz")) as strict:
                for k in ("next_state","u","rpm"):
                    np.testing.assert_array_equal(strict[k],d[k][:len(strict[k])])
        if s["suite"]=="noise" and name=="PID" and s["setting"] in ("N2","N3"):
            code=s["code"].replace("N3","N1") if s["setting"]=="N3" else f"noise_{5017+19*s['variant']}_N0"
            with np.load(RUN/name/(code+".npz")) as ref:
                for k in ("next_state","u","rpm"):
                    np.testing.assert_array_equal(ref[k],d[k])
    print(name,"cases",count,"frames",frames,"exact archive matches",matched,"max batch diff",peak,flush=True)
    assert peak < .05
    return count,frames


def pulse_table(names,cfg,out):
    records=[]
    for name in names:
        if name=="RatePID":
            continue
        for spec in cfg["cases"]:
            if spec["suite"] not in ("strict","relaxed"):
                continue
            d=load(name,spec)
            for seconds in ([2,5] if spec["suite"]=="relaxed" else [2]):
                state=d["next_state"][:seconds*HZ]
                q=np.abs(np.rad2deg(state[:,7:10]))
                band=q[135:].max(1)<=1.
                hits=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(band,48).all(1)) if len(band)>=48 else []
                finish=len(state)==seconds*HZ and not any(d[k][:len(state)].any() for k in ("done","contact","unsafe"))
                at=np.flatnonzero(~band)
                t=int(at[-1])+1 if len(at) else 0
                recovered=finish and t+48<=len(band)
                records.append(dict(controller=name,**labels(name),mode=spec["suite"],horizon=seconds,
                     strength=spec["setting"],direction=["X","-Y"][spec["variant"]],duration=len(state)/HZ,
                     complete=int(finish),over45=int(q[:,:2].max()>45),over75=int(q[:,:2].max()>75),
                     max_tilt=np.rad2deg(np.arccos(np.clip(1-2*(state[:,3]**2+state[:,4]**2),-1,1))).max(),
                     first_dwell_s=hits[0]/HZ if len(hits) else "",recovered=int(recovered),
                     recovery_s=t/HZ if recovered else "",end_error=q[-1].max(),z_end=state[-1,2],
                     min_z=state[:,2].min(),low=int(state[:,2].min()<.2)))
    csv_save(out/"pulse_endpoints.csv",records)
    bounds=[]
    for name in names:
        if name=="RatePID":
            continue
        for mode,horizon in [("strict",2),("relaxed",2),("relaxed",5)]:
            rows=[r for r in records if r["controller"]==name and r["mode"]==mode and r["horizon"]==horizon]
            def successes(direction):
                return {r["strength"] for r in rows if r["direction"]==direction and r["recovered"]}
            both=successes("X") & successes("-Y")
            prefix=[]
            for level in PULSES:
                if level not in both:
                    break
                prefix.append(level)
            bounds.append(dict(controller=name,**labels(name),mode=mode,horizon=horizon,
                               max_x=max(successes("X"),default=None),max_minus_y=max(successes("-Y"),default=None),
                               max_both=max(both,default=None),continuous_to=max(prefix,default=None),
                               over45=sum(r["over45"] for r in rows),over75=sum(r["over75"] for r in rows),
                               recovered=sum(r["recovered"] for r in rows),complete=sum(r["complete"] for r in rows)))
    csv_save(out/"bounds.csv",bounds)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["old","new","secondary"])
    opt=parser.parse_args()
    torch.set_num_threads(1)
    cfg=read_plan()
    names=OLD if opt.stage=="old" else ["new_"+k for k in keys(GROUPS) if (k in cfg["main"])==(opt.stage=="new")]
    print("PASS total cases,frames",np.sum([audit(name,cfg) for name in names],axis=0))
    if opt.stage=="new":
        pulse_table([*OLD,*names],cfg,OUT)
