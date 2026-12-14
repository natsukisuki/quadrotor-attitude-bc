"""Regression checks against the retained phase-2 runs. No training."""
from pathlib import Path
import json
import numpy as np
import pytest
from attitude_learning.dataset import read_episode, xy, check_episode, make_splits
from attitude_learning.commands import references, KINDS
from attitude_learning.flight import run_episode
from attitude_learning.pid_controller import Expert, mix

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "datasets/phase2/formal"
SPECS = json.loads((FORMAL / "episodes.json").read_text())
CFG = json.loads((FORMAL / "config.json").read_text())


def test_demo_paths_agree():
    root = ROOT / "results/phase2"
    with np.load(root / "gui/flight.npz") as a, np.load(root / "headless/flight.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("i", range(len(KINDS)))
def test_replay(i):
    spec = SPECS[i]
    log = run_episode(i, spec["seed"], *references(spec))
    saved = read_episode(FORMAL, i)
    for key, value in log.items():
        np.testing.assert_allclose(value, saved[key], rtol=0, atol=1e-9)


@pytest.mark.parametrize("field", ["state", "target", "u", "last_rpy", "integral_before", "rpm"])
def test_reject_shift(field):
    d = read_episode(FORMAL, 2)
    d[field] = np.roll(d[field], -1, axis=0)
    with pytest.raises(AssertionError):
        check_episode(d, SPECS[2], CFG["constants"])


def test_actuator_boundaries():
    # Isolated numeric limits only. These synthetic inputs never enter the dataset.
    m = Expert(np.zeros(20)).pid
    for base in (m.MAX_PWM, m.MIN_PWM):
        u, pwm, mask, rpm = mix(m, base, np.array([0., 0., 1e5]))
        np.testing.assert_array_equal(u, [0., 0., 3200.])
        assert mask.sum() == 2
        assert np.all((pwm >= m.MIN_PWM) & (pwm <= m.MAX_PWM))
        np.testing.assert_allclose(rpm, m.PWM2RPM_SCALE * pwm + m.PWM2RPM_CONST)


def test_splits_and_history():
    splits = json.loads((FORMAL / "index/splits.json").read_text())
    assert splits == make_splits(SPECS, splits["seed"])
    for key in ("train", "val", "test", "train25", "train50"):
        for i in splits[key]:
            d = read_episode(FORMAL, i)
            x, y = xy(d)
            for h in (1, 3, 5, 10):
                windows = np.lib.stride_tricks.sliding_window_view(x, h, axis=0).swapaxes(1, 2)
                assert windows.shape == (len(y[h-1:]), h, 9)
                np.testing.assert_array_equal(windows[:, -1, :], x[h-1:])
                assert np.all(d["episode_id"] == i)


def test_official_local_labels():
    """Observe upstream locals on return, only in this test, never during collection."""
    import sys
    from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
    captured = []
    code = DSLPIDControl._dslPIDAttitudeControl.__code__

    def capture(frame, event, arg):
        if event == "return" and frame.f_code is code:
            captured.append(frame.f_locals["target_torques"].copy())

    # Include the two resume boundaries and each excitation type.
    for eid in (0, 1, 2, 3, 4, 182, 183, 296, 297, 299):
        d = read_episode(FORMAL, eid)
        controller = Expert(d["state"][0])
        captured.clear()
        previous = sys.getprofile()
        try:
            sys.setprofile(capture)
            for state, target in zip(d["state"], d["target"]):
                controller.act(state, target)
        finally:
            sys.setprofile(previous)
        np.testing.assert_allclose(captured, d["u"], atol=1e-7, rtol=0)
