"""Retain per-model diagnostics, including safety stops and recovery denominators."""
from collections import Counter

import numpy as np
from .closed_metrics import csv_save
from .extra_protocol import read_plan, PULSES
from .extra_score import numeric
from .lstm import ROOT
from .lstm_run import ALL, LSTMS, labels, folder
from .lstm_score import STATS,save
from .phase5_stats import table


def details():
    rows=[numeric(r) for r in table(STATS/"cases.csv")]
    pulse=[]
    limits=[]
    first=[]
    for key in ALL:
        runs=[a for a in rows if a["controller"]==key]
        assert len(runs)==176
        for mode,horizon in (("strict",2),("relaxed",2),("relaxed",5)):
            group=[r for r in runs if r["suite"]==mode and r["horizon"]==horizon]
            assert len(group)==16
            both=set(PULSES)
            for v in (0,1):
                both &= {r["setting"] for r in group if r["variant"]==v and r["recovered"]}
            stable=[]
            for level in PULSES:
                if level not in both:
                    break
                stable.append(level)
            for r in group:
                with np.load(folder(key)/(r["code"]+".npz")) as f:
                    a=f["next_state"][:240*horizon]
                band=abs(np.rad2deg(a[135:,7:10])).max(1)<=1
                hits=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(band,48).all(1)) if len(band)>=48 else []
                assert r["recovered"]==int(r["complete"] and len(band)>=48 and band[-48:].all())
                pulse.append(dict(**labels(key),mode=mode,horizon=horizon,strength=r["setting"],
                       axis=["+X","-Y"][int(r["variant"])],above45=r["beyond45"],above75=r["beyond75"],
                       z_min=a[:,2].min(),z_end=a[-1,2],height_stop=r["low_z"],duration=r["actual_s"],
                       contact=r["contact"],complete=r["complete"],peak_tilt=r["tilt_max"],
                       first_dwell=hits[0]/240 if len(hits) else None,recovered=r["recovered"],
                       recovery=r.get("recovery_s"),final_error=abs(np.rad2deg(a[-1,7:10])).max()))
            limits.append(dict(**labels(key),mode=mode,horizon=horizon,highest_both=max(both,default=0),
                    continuous_to=max(stable,default=0),trials=len(group),
                    **{k:sum(r[k] for r in group) for k in ("complete","recovered","low_z","contact","beyond45","beyond75")},
                    after45=sum(r["recovered"]*r["beyond45"] for r in group)))
        with np.load(folder(key)/"fixed_194_0.npz") as f:
            pitch=f["u"][0,1]
            state=f["state"]
        with np.load(folder("PID")/"fixed_194_0.npz") as f:
            n=min(len(state),len(f["state"]))
            gap=abs(np.rad2deg(state[:n,8]-f["state"][:n,8]))
        first.append(dict(**labels(key),pitch=pitch,opposite=int(pitch>0),max_gap=gap.max(),frames=n))
    csv_save(STATS/"pulse.csv",pulse)
    save("bounds",limits,["group","mode","horizon"])
    save("case194",first,["group"])
    for name in LSTMS:
        primary=[r for r in rows if r["controller"]==name and r["suite"]=="fixed"]
        print(name,"fixed misses",[(r["code"],r["reason"]) for r in primary if not r["success"]])
    print("Failures counted by protocol and horizon",Counter((r["suite"],r["horizon"]) for r in rows if not r["success"]))
    gui=ROOT/"gui/lstm_47.npz"
    with np.load(gui) as a,np.load(folder(LSTMS[0])/"fixed_47_0.npz") as b:
        for k in b.files:
            if not k.endswith("_us"):
                np.testing.assert_array_equal(a[k],b[k])
    print("PASS GUI matches headless on all arrays except timing")


if __name__=="__main__":
    details()
