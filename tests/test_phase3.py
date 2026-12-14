"""Offline checks against the retained phase-3 checkpoint and original phase-2 data."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from attitude_learning.collect_data import sha256
from attitude_learning.dataset import read_episode
from attitude_learning.mlp_data import FORMAL, fingerprint, windows
from attitude_learning.models import MLP, Predictor
from attitude_learning.pid_controller import Expert, LIMIT, common_pwm, mix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / FORMAL
OUT = ROOT / "results/phase3"
BEST = ROOT / "checkpoints/phase3/best.pt"
IDS = json.loads((DATA / "index/splits.json").read_text())


@pytest.fixture(scope="module")
def net():
    torch.set_num_threads(1)
    return Predictor(BEST)


@pytest.fixture(scope="module")
def pred():
    with np.load(OUT / "test/predictions.npz", allow_pickle=False) as f:
        return dict(f)


def independent_xy(i):
    d = read_episode(DATA, i)
    state = d["state"]
    x = np.c_[state[:, 7:10], state[:, 13:16], d["target"]]
    return x, d["u"]


def test_split_and_training_only_statistics(net):
    assert [len(IDS[k]) for k in ("train", "val", "test")] == [240, 30, 30]
    assert sorted(IDS["train"] + IDS["val"] + IDS["test"]) == list(range(300))
    assert net.config["data_sha256"] == fingerprint(DATA)
    train = [independent_xy(i) for i in IDS["train"]]
    for index, key in enumerate(("x", "u")):
        a = np.concatenate([pair[index] for pair in train])
        assert a.shape == (175680, 9 if key == "x" else 3)
        np.testing.assert_array_equal(a.mean(0), net.stats[key]["mean"])
        np.testing.assert_array_equal(a.std(0), net.stats[key]["std"])


def test_checkpoint_and_selection(net):
    assert sum(w.numel() for w in net.model.parameters()) == 4995
    assert net.config == json.loads(BEST.with_name("config.json").read_text())
    history = np.genfromtxt(OUT / "train/history.csv", delimiter=",", names=True)
    assert np.isfinite(history.tolist()).all()
    best = history[history["val_loss"].argmin()]
    assert best["epoch"] == net.config["best_epoch"]
    assert best["val_loss"] == net.config["best_val"]
    for name in ("train/summary.json", "test/diagnostics.json"):
        assert sha256(BEST) == json.loads((OUT / name).read_text())["checkpoint_sha256"]
    val = [independent_xy(i) for i in IDS["val"]]
    x, u = [np.concatenate(entries) for entries in zip(*val)]
    assert len(x) == 21960
    loss = np.mean(((net.raw(x) - u) / net.stats["u"]["std"]) ** 2)
    assert loss == pytest.approx(best["val_loss"], rel=1e-6)


def test_saved_test_alignment(pred):
    assert pred["x"].shape == (21960, 9)
    for i in IDS["test"]:
        x, y = independent_xy(i)
        keep = pred["episode_id"] == i
        np.testing.assert_array_equal(pred["step"][keep], np.arange(len(x)))
        np.testing.assert_array_equal(pred["x"][keep], x)
        np.testing.assert_array_equal(pred["u"][keep], y)
    np.testing.assert_array_equal(pred["bounded"] - pred["u"], pred["error"])


def test_inference_and_shared_execution(net, pred):
    raw = net.raw(pred["x"])
    y = net.predict(pred["x"])
    assert y.shape == (21960, 3)
    np.testing.assert_array_equal(raw, pred["raw"])
    np.testing.assert_array_equal(y, np.clip(raw, -LIMIT, LIMIT))
    np.testing.assert_array_equal(y, pred["bounded"])
    assert np.any(raw > LIMIT) and np.any(raw < -LIMIT)
    m = Expert(np.zeros(20)).pid  # constants only, no call to Expert.act or simulator
    peak = 0.
    motor_clips = 0
    for x, batch in zip(pred["x"], y):
        single = net.predict(x)
        assert single.shape == (3,) and np.abs(single).max() <= LIMIT
        peak = max(peak, np.abs(single - batch).max())
        u, pwm, mask, rpm = mix(m, common_pwm(m, x[:3]), single)
        assert np.array_equal(u, single)
        assert pwm.min() >= m.MIN_PWM and pwm.max() <= m.MAX_PWM
        assert rpm.shape == (4,) and np.isfinite(rpm).all()
        motor_clips += int(mask.any())
    print(f"Checked {len(y)} single + batched commands, max delta={peak:.9f} PWM, "
          f"motor_clip_frames={motor_clips}, model_clip_frames={np.any(raw!=y, axis=1).sum()}")
    assert peak < .01


@pytest.mark.parametrize("x", [np.zeros(8), np.zeros((2, 10)), np.zeros((1, 1, 9)),
                               np.full(9, np.nan), np.full(9, np.inf)])
def test_invalid_inputs(net, x):
    with pytest.raises(ValueError):
        net.predict(x)


def test_history_order_and_boundaries():
    x = np.arange(45).reshape(5, 9)
    np.testing.assert_array_equal(windows(x, 1), x)
    np.testing.assert_array_equal(windows(x, 3), [x[i:i+3].ravel() for i in range(3)])
    assert MLP(history_len=3)(torch.zeros(2, 27)).shape == (2, 3)
    with pytest.raises(ValueError):
        windows(x, 6)


def test_group_counts_and_metrics(pred):
    with (OUT / "test/metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    for method in ("raw", "bounded", "zero"):
        overall = [r for r in rows if r["method"] == method and r["axis"] == "all"]
        for group in ("kind", "attitude_deg", "expert_clip", "amplitude_pwm", "step_phase"):
            assert sum(int(r["frames"]) for r in overall if r["group"] == group) == (
                8640 if group == "step_phase" else 21960)
        e = (0 if method == "zero" else pred[method]) - pred["u"]
        for axis, a in zip(("all", "Roll", "Pitch", "Yaw"), [e, *e.T]):
            row = next(r for r in rows if r["group"] == "all" and r["axis"] == axis
                       and r["method"] == method)
            for key, value in dict(mse=(a*a).mean(), rmse=np.sqrt((a*a).mean()),
                                   mae=abs(a).mean(), p99=np.percentile(abs(a), 99),
                                   max_abs=abs(a).max()).items():
                assert float(row[key]) == pytest.approx(value)
    for label, mask in [(">=10deg", pred["attitude_deg"] >= 10), ("expert_clip", pred["axis_clip"].any(1))]:
        share = np.square(pred["error"][mask]).sum() / np.square(pred["error"]).sum()
        print(f"{label}: frames={mask.sum()}, frame fraction={mask.mean():.6f}, SSE share={share:.6f}")
