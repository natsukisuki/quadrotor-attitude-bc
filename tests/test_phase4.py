"""Audit live feedback, actuator mapping, independent PID runs and the metric definitions."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch

from attitude_learning.closed_loop import NeuralControl, WEIGHTS, reference
from attitude_learning.collect_data import sha256
from attitude_learning.dataset import read_episode, xy
from attitude_learning.flight import run_episode
from attitude_learning.mlp_data import FORMAL
from attitude_learning.models import Predictor
from attitude_learning.pid_controller import Expert, HZ, LIMIT, DSLPIDControl

OUT = Path("results/phase4")


@pytest.fixture(scope="module")
def policy():
    torch.set_num_threads(1)
    return Predictor(WEIGHTS)


def test_no_pid(monkeypatch, policy):
    def forbidden(*args, **kwargs):
        raise AssertionError("MLP invoked PID")
    monkeypatch.setattr(Expert, "act", forbidden)
    monkeypatch.setattr(DSLPIDControl, "_dslPIDAttitudeControl", forbidden)
    monkeypatch.setattr(DSLPIDControl, "computeControl", forbidden)
    log = run_episode(-9, 0, np.zeros(3), np.tile([.05, -.05, .1], (24, 1)),
                      controller_factory=lambda s: NeuralControl(policy, s))
    assert len(log["state"]) == 24 and np.any(log["state"][-1, 7:10])


@pytest.mark.parametrize("directory", ["smoke", "formal", "gui_pid", "gui_mlp"])
def test_feedback(directory, policy):
    root = OUT / directory
    config = json.loads((root / "config.json").read_text())
    assert sha256(WEIGHTS) == config["sha256"]
    rows = [json.loads(line) for line in (root / "runs.jsonl").read_text().splitlines()]
    specs = {s["id"]: s for s in config["cases"]}
    assert len(rows) == len(specs) * len(config["controllers"])
    if directory == "formal":
        assert list(specs) == json.loads((FORMAL / "index/splits.json").read_text())["test"] + [-1]
    m = Expert(np.zeros(20)).pid
    total = 0
    for row in rows:
        eid = row["id"]
        s = specs[eid]
        initial, ref = reference(s)
        assert sha256(root / row["file"]) == row["sha256"]
        with np.load(root / row["file"]) as f:
            d = dict(f)
        n = len(d["state"])
        total += n
        assert n == row["actual"] and (row["stop"] or n == s["steps"])
        np.testing.assert_array_equal(d["state"][1:], d["next_state"][:-1])
        np.testing.assert_array_equal(d["next_state"][:, 16:], d["rpm"])
        np.testing.assert_array_equal(d["target"], ref[:n])
        np.testing.assert_allclose(d["state"][0, 7:10], initial, atol=1e-14)
        np.testing.assert_array_equal(d["state"][0, 10:], np.zeros(10))
        np.testing.assert_array_equal(d["step"], np.arange(n))
        np.testing.assert_allclose(d["time_s"], np.arange(n)/HZ)
        x, u = xy(d)
        np.testing.assert_array_equal(u, np.clip(d["u_raw"], -LIMIT, LIMIT))
        np.testing.assert_array_equal(d["axis_clip"], abs(d["u_raw"]) > LIMIT)
        base = (np.sqrt(m.GRAVITY/(4*m.KF*np.maximum(.7, np.cos(x[:,0])*np.cos(x[:,1]))))
                - m.PWM2RPM_CONST)/m.PWM2RPM_SCALE
        np.testing.assert_allclose(d["base_pwm"], base, atol=1e-8, rtol=0)
        pwm = np.clip(base[:, None]+u @ m.MIXER_MATRIX.T, m.MIN_PWM, m.MAX_PWM)
        np.testing.assert_allclose(d["pwm"], pwm, atol=1e-8, rtol=0)
        np.testing.assert_allclose(d["rpm_cmd"], pwm*m.PWM2RPM_SCALE+m.PWM2RPM_CONST, atol=1e-7, rtol=0)
        np.testing.assert_array_equal(d["rpm"], np.clip(d["rpm_cmd"], 0, np.sqrt(2.25*m.GRAVITY/(4*m.KF))))
        if row["controller"] == "mlp":
            np.testing.assert_array_equal(d["x"], x)
            np.testing.assert_allclose(policy.predict(x), u, atol=.02, rtol=0)
            if directory == "smoke":
                tail = n if eid == -1 else 48
                print(s["kind"], n, "tail max deg", abs(np.rad2deg(x[-tail:,:3]-ref[-tail:])).max())
        elif eid >= 0:
            old = read_episode(FORMAL, eid)
            for key in old:
                np.testing.assert_array_equal(d[key], old[key])
        if directory.startswith("gui"):
            with np.load(OUT / "formal" / row["file"]) as headless:
                for k in d:
                    if not k.endswith("_us"):
                        np.testing.assert_array_equal(d[k], headless[k])
    print(directory, "trajectories", len(rows), "verified frames", total)


def test_settling_band_and_overshoot():
    from attitude_learning.closed_metrics import segments, settle
    assert settle(np.r_[2., 0., -1.01, np.ones(48)]) == 3/HZ
    assert settle(np.r_[2., np.zeros(47)]) is None
    assert settle(np.ones(48)) == 0.
    s = np.zeros((54, 20))
    s[:3, 7] = np.deg2rad([4, -2, 1])
    s[:3, 8] = np.deg2rad([-3, 1.5, 0])
    d = dict(state=s, target=np.zeros((len(s), 3)))
    row, = segments(d, "settle")
    assert row["overshoot_roll"] == pytest.approx(2)
    assert row["overshoot_pitch"] == pytest.approx(1.5)
    assert row["overshoot_yaw"] is None
    assert row["settling_s"] == 2/HZ
    assert not segments(d, "random") and not segments(d, "sine")


def test_short_record_is_failure_even_with_zero_error():
    from attitude_learning.closed_metrics import score
    with np.load(OUT / "formal/pid_-1.npz") as f:
        partial = {k: f[k][:60] for k in f.files}
    partial["contact"][-1] = True
    row, parts = score(partial, dict(id=-1, controller="pid", kind="hold",
                                     planned=960, actual=60, stop="contact,early"))
    assert row["rmse"] == 0 and row["actual_s"] == .25
    assert not row["complete"] and not row["success"] and not parts


def test_metrics_independent_reduction():
    import csv
    with (OUT/"metrics/summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    config = json.loads((OUT/"formal/config.json").read_text())
    for controller in ("pid", "mlp"):
        errors = []
        passed = []
        for spec in config["cases"]:
            i = spec["id"]
            if i == -1:
                continue
            with np.load(OUT/"formal"/f"{controller}_{i}.npz") as data:
                err = np.degrees(data["target"] - data["state"][:,7:10])
                errors.append(err)
                assert not any(data[key].any() for key in ("contact","done","unsafe"))
            if spec["kind"] in ("random", "sine"):
                ok = np.linalg.norm(err)/np.sqrt(err.size) <= 5
            else:
                intervals = err.reshape(1 if spec["kind"] == "settle" else 4,-1,3)
                ok = abs(intervals[:,-48:]).max() <= 1
            if ok:
                passed.append(i)
        row = next(r for r in rows if r["kind"]=="test" and r["controller"]==controller)
        a = np.concatenate(errors)
        assert len(a) == int(row["frames"]) == 21960
        assert len(passed) == int(row["passed"]) == 29 and 168 not in passed
        for k, v in zip(("", "_roll","_pitch","_yaw"), [a, *a.T]):
            assert np.linalg.norm(v)/np.sqrt(v.size) == pytest.approx(float(row["rmse"+k]))
            assert abs(v).mean() == pytest.approx(float(row["mae"+k]))
            assert abs(v).max() == pytest.approx(float(row["peak"+k]))
