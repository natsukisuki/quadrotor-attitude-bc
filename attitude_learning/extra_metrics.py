"""Supplementary scoring. All attitudes and safety flags use the true simulated state."""
import numpy as np
from scipy.spatial.transform import Rotation

from .closed_metrics import AXES, axes, error, score, rmse, settle
from .closed_loop import stop_reason
from .pid_controller import HZ


def angular_diagnostics(d, ranges):
    ranges = np.asarray(ranges)
    state = d["next_state"]
    q = Rotation.from_quat(state[:,3:7])
    rel = Rotation.from_euler("xyz", d["target"]).inv() * q
    geodesic = np.rad2deg(rel.magnitude())
    tilt = np.rad2deg(np.arccos(np.clip(q.as_matrix()[:,2,2],-1,1)))
    angles = state[:,7:10]
    deg = np.abs(np.rad2deg(angles))
    outside = ((angles<ranges[0]-1e-10)|(angles>ranges[1]+1e-10)).any(1)
    return dict(geo_max=geodesic.max(),tilt_max=tilt.max(),max_roll_pitch=deg[:,:2].max(),
                max_pitch=deg[:,1].max(), yaw_wrap=int((abs(np.diff(angles[:,2]))>np.pi).sum()),
                beyond45=int(deg[:,:2].max()>45), beyond75=int(deg[:,:2].max()>75),
                original_violation=int(deg[:,:2].max()>45 or deg[:,2].max()>90),
                outside_train=int(outside.any()),outside_pct=100*outside.mean(),
                contact=int(d["contact"].any()),env_done=int(d["done"].any()),
                low_z=int((state[:,2]<.2).any()))


def sine_fit(d, spec):
    # Known-frequency harmonic regression, removing the first 0.5 s and fitting an intercept.
    t=d["time_s"][120:]
    result={}
    for j,axis in enumerate(AXES):
        hz=spec["hz"][j]
        phase=2*np.pi*hz*t+spec["phase_rad"][j]
        y=np.rad2deg(d["state"][120:,7+j])
        a,b,_=np.linalg.lstsq(np.c_[np.sin(phase),np.cos(phase),np.ones(len(t))],y,rcond=None)[0]
        lag=-np.arctan2(b,a)
        result.update({f"gain_{axis}":np.hypot(a,b)/spec["amplitude_deg"][j],
                       f"lag_deg_{axis}":np.rad2deg(lag), f"lag_ms_{axis}":lag*1000/(2*np.pi*hz)})
    return result


def evaluate(name,spec,log,ranges):
    suite=spec["suite"]
    horizons=[int(spec["steps"])]
    if suite=="relaxed":
        horizons.insert(0,2*HZ)
    for limit in horizons:
        d={k:v[:limit] for k,v in log.items()}
        n=len(d["state"])
        r=dict(id=spec["id"], kind=spec["kind"],controller=name,planned=limit,actual=n,
               stop=stop_reason(d,limit))
        row,parts=score(d,r)
        row.update(code=spec["code"], suite=suite, family=spec["family"],level=spec["level"],
                   variant=spec["variant"],setting=spec["setting"], horizon=limit/HZ,
                   end_early=int(n<limit),**angular_diagnostics(d,ranges))
        u=d["u"]
        row.update(delta_u=rmse(np.diff(u,axis=0)), **axes("delta_u",np.sqrt(np.mean(np.diff(u,axis=0)**2,axis=0))))
        if parts and spec["kind"] in ("settle","single","multi") and "pulse" not in spec:
            blocks=np.stack(np.split(error(d),len(parts)))
            row.update(transient=rmse(blocks[:,:48]),steady=rmse(blocks[:,-48:]),
                       tail_peak=abs(blocks[:,-48:]).max(),segments=len(parts),
                       settled=sum(p["settling_s"] is not None for p in parts))
            if row["settled"]==len(parts):
                row["settle_s"]=np.mean([p["settling_s"] for p in parts])
        if spec["kind"]=="sine" and row["complete"]:
            row.update(sine_fit(d,spec))
        if "pulse" in spec:
            start,end,_=spec["pulse"]
            # Index end-1 is the state at the end of the last forced step.
            y=np.rad2deg(d["next_state"][:,7:10])
            peak=abs(y[start:]).max()
            tail=abs(y[end-1:]).max(axis=1)
            sec=settle(tail) if row["complete"] else None
            row.update(pulse_peak=peak,after_peak=tail.max(),recovered=int(sec is not None),
                       recovery_s=sec,post_tail_peak=abs(y[-48:]).max() if row["complete"] else None)
        yield row
