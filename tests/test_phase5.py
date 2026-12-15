"""Small independent probes run before locking the phase-5 matrix."""
from types import SimpleNamespace
import numpy as np
import pytest
from attitude_learning.closed_loop import WEIGHTS
from attitude_learning.mlp_data import padded_windows
from attitude_learning.models import Predictor
from attitude_learning.phase5_scenarios import History, simulate

@pytest.mark.parametrize("stride", [0, 1, 5, 10])
def test_padding(stride):
    net = SimpleNamespace(config=dict(model=dict(history_len=5), sampling=dict(stride=stride,padding="first")))
    for start in (0, 900):
        history = History(net)
        x = np.arange(70*9).reshape(70,9)+start
        expected = [x[[max(0,i-j*stride) for j in range(4,-1,-1)]].ravel() for i in range(len(x))]
        np.testing.assert_array_equal(padded_windows(x,5,stride), expected)
        np.testing.assert_array_equal([history.push(a) for a in x], expected)


def test_interfaces():
    cfg = dict(id=990, kind="settle", seed=9341, steps=32, initial_deg=[0.]*3)
    zero, phy = simulate(cfg, None)
    print("nominal", phy)
    pulse = dict(cfg, pulse=[5, 7, [.0001,0,0]])
    a, _ = simulate(pulse, None)
    b, props = simulate(dict(pulse, inertia=2.), None)
    np.testing.assert_array_equal(a["state"][:6], zero["state"][:6])
    assert a["state"][6,13] > 0
    assert a["state"][6,13]/b["state"][6,13] == pytest.approx(2.)
    print("inertia probe",props,"omega_x",a["state"][6,13],b["state"][6,13])
    noisy = dict(cfg, noise=[.01,.02], noise_seed=90283)
    pid, _ = simulate(noisy, None)
    mlp, _ = simulate(noisy, Predictor(WEIGHTS))
    def diff(d):
        return d["measurement"]-d["state"][:,[7,8,9,13,14,15]]
    np.testing.assert_allclose(diff(pid), diff(mlp), atol=1e-14)
    np.testing.assert_array_equal(pid["last_rpy"][0], pid["measurement"][0,:3])
    np.testing.assert_array_equal(mlp["x"][:,:6], mlp["measurement"])
    assert diff(mlp).std() > 0 and not np.any(pid["state"][0,7:10])
    print("noise matched and true state preserved")
