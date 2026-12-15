"""Coordinate and zero-noise validation prior to the formal supplementary simulations."""
import numpy as np
from scipy.spatial.transform import Rotation
from attitude_learning.extra_control import simulate, world_to_rpy_rates
from attitude_learning.extra_protocol import read_plan
from attitude_learning.pid_controller import DT, Expert, mix
from attitude_learning.closed_metrics import error,rmse,segments


def test_jacobian():
    rng=np.random.default_rng(814)
    worst=0
    for _ in range(200):
        rpy=rng.uniform([-1.3,-1.3,-2.8],[1.3,1.3,2.8])
        w=rng.normal(size=3)
        q=Rotation.from_euler("xyz",rpy)
        def moved(t):
            return (Rotation.from_rotvec(w*t)*q).as_euler("xyz")
        fd=(moved(1e-6)-moved(-1e-6))/2e-6
        worst=max(worst,abs(fd-world_to_rpy_rates(rpy,w)).max())
    print("200 world-frame Jacobian probes, worst rad/s",worst)
    assert worst<1e-7


def test_clean():
    m=Expert(np.zeros(20)).pid
    for spec in read_plan()["cases"]:
        if spec["setting"]!="N0":
            continue
        a,_=simulate(spec)
        b,_=simulate(spec,rate=True)
        for d in (a,b):
            assert len(d["state"])==720 and not d["unsafe"].any()
            # Check orientation change by left multiplication, in world frame.
            q=Rotation.from_quat(d["state"][:,3:7])
            nq=Rotation.from_quat(d["next_state"][:,3:7])
            left=(nq*q.inv()).as_rotvec()/DT
            np.testing.assert_allclose(left,d["next_state"][:,13:16],atol=1e-8)
        fd=(b["state"][:,7:10]-b["last_rpy"])/DT
        np.testing.assert_allclose(fd,b["measured_rpy_rates"],atol=1e-10)
        rates=np.diff(b["state"][:,7:10],axis=0,prepend=b["state"][:1,7:10])/DT
        alt=Expert(b["state"][0])
        for j,(state,target) in enumerate(zip(b["state"],b["target"])):
            ref=alt.act(state,target)
            np.testing.assert_allclose(ref["integral_after"],b["integral_after"][j],atol=1e-12)
            expected=ref["u_raw"]+m.D_COEFF_TOR*(rates[j]-fd[j])
            np.testing.assert_allclose(expected,b["u_raw"][j],atol=1e-7)
            np.testing.assert_allclose(mix(m,ref["base_pwm"],expected)[3],b["rpm"][j],atol=1e-7)
        print("N0",spec["variant"],"PID and rate RMSE",rmse(error(a)),rmse(error(b)),
              "tail peaks",*[max(s["tail_max"] for s in segments(d,"multi")) for d in (a,b)],
              "rate vs finite difference RMS rad/s",rmse(rates-fd))


def test_direct_noise_controls():
    for variant in (0,1):
        probes=[s for s in read_plan()["cases"] if s["suite"]=="noise" and s["variant"]==variant
                and (s["level"]==3 or s["setting"]=="N0")]
        d={s["setting"]:simulate(s)[0] for s in probes}
        for a,b in [("N0","N2"),("N1","N3")]:
            for k in ("state","u","rpm"):
                np.testing.assert_array_equal(d[a][k],d[b][k])
            assert not np.array_equal(d[a]["measurement"][:,3:],d[b]["measurement"][:,3:])


def test_strict_and_relaxed_prefix():
    specs=[s for s in read_plan()["cases"] if s["suite"] in ("strict","relaxed")
           and s["setting"]==2 and s["variant"]==0]
    d={s["suite"]:simulate(s)[0] for s in specs}
    a,b=d["strict"],d["relaxed"]
    assert a["unsafe"][-1] and not b["unsafe"].any()
    assert len(b["state"])==1200
    np.testing.assert_array_equal(a["next_state"],b["next_state"][:len(a["state"])])
    from attitude_learning.extra_metrics import evaluate
    ranges=([-1,-1,-1],[1,1,1])
    rows=list(evaluate("PID",specs[-1],b,ranges))
    assert [r["horizon"] for r in rows]==[2.,5.]
    for r in rows:
        assert r["recovered"] and r["beyond45"] and not r["beyond75"]
        assert r["recovery_s"]>0 and abs(r["geo_max"]-r["tilt_max"])<1e-6


def test_pulse_censoring():
    from attitude_learning.extra_metrics import evaluate
    s=next(s for s in read_plan()["cases"] if s["suite"]=="relaxed" and s["setting"]==.35)
    d,_=simulate(s)
    # Deliberate synthetic truncation well after leveling, never saved as a simulation.
    d={k:a[:800].copy() for k,a in d.items()}
    d["unsafe"][-1]=True
    d["next_state"][-1,2]=.19
    a,b=evaluate("PID",s,d,([-1,-1,-1],[1,1,1]))
    assert a["complete"] and a["recovered"]
    assert b["end_early"] and b["low_z"] and not b["recovered"] and b["recovery_s"] is None


def test_window_stats():
    from attitude_learning.extra_metrics import evaluate
    s=next(s for s in read_plan()["cases"] if s["suite"]=="step")
    d,_=simulate(s)
    r,=evaluate("PID",s,d,([-1,-1,-1],[1,1,1]))
    a=error(d)
    i=np.arange(len(a))%180
    assert np.isclose(r["transient"],rmse(a[i<48]))
    assert np.isclose(r["steady"],rmse(a[i>=132]))


def test_sine_phase():
    from attitude_learning.extra_metrics import sine_fit
    t=np.arange(960)/240
    hz=np.array([1.25,1.35,1.55])
    phase=np.array([.1,1.2,-.6])
    s=dict(hz=hz,phase_rad=phase,amplitude_deg=[8,7,14])
    y=.8*np.asarray(s["amplitude_deg"])*np.sin(2*np.pi*hz*(t[:,None]-.08)+phase)
    state=np.zeros((len(t),20))
    state[:,7:10]=np.deg2rad(y)
    results=sine_fit(dict(time_s=t,state=state),s)
    for axis in ["roll","pitch","yaw"]:
        assert np.isclose(results["lag_ms_"+axis],80)
        assert np.isclose(results["gain_"+axis],.8)
