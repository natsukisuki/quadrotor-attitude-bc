"""Offline evaluation of a frozen MLP on the held-out phase-2 test trajectories."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .collect_data import sha256, write_json
from .commands import KINDS, STEPS
from .mlp_data import FORMAL, fingerprint, load_split
from .models import Predictor
from .pid_controller import HZ, LIMIT

AXES = ("Roll", "Pitch", "Yaw")
EDGES = {"attitude_deg": [0, 1, 5, 10], "amplitude_pwm": [0, 10, 100, 500, 1500, 3200]}


def groups(data):
    kind = data["kind"]
    yield "all", "test", np.ones(len(kind), dtype=bool)
    for k in KINDS:
        yield "kind", k, kind == k
    for key, edges in EDGES.items():
        values = data[key]
        for low, high in zip(edges, edges[1:] + [np.inf]):
            yield key, f"[{low},{high})", (values >= low) & (values < high)
    clipped = data["axis_clip"].any(1)
    yield "expert_clip", "yes", clipped
    yield "expert_clip", "no", ~clipped
    # Phase 2 single/multi commands contain four equal plateaus, including initial onset.
    steps = np.isin(kind, ["single", "multi"])
    age = data["step"] % (STEPS["single"] // 4)
    yield "step_phase", "first_100ms", steps & (age < HZ // 10)
    yield "step_phase", "remaining", steps & (age >= HZ // 10)
    yield "step_onset", "first_frame", steps & (age == 0)


def metrics(error, std):
    mse = np.mean(error**2)
    q = np.percentile(abs(error), [50, 90, 95, 99, 100])
    return dict(mse=mse, rmse=np.sqrt(mse), mae=np.mean(abs(error)), bias=error.mean(),
                normalized_mse=np.mean((error/std)**2), p50=q[0], p90=q[1], p95=q[2],
                p99=q[3], max_abs=q[4])


def rows(data, std):
    for group, label, mask in groups(data):
        if not mask.any():
            print("No samples:", group, label)
            continue
        for method in ("bounded", "raw", "zero"):
            prediction = 0. if method == "zero" else data[method][mask]
            err = prediction - data["u"][mask]
            for axis in ("all", *AXES):
                idx = slice(None) if axis == "all" else AXES.index(axis)
                yield dict(group=group, label=label, method=method, axis=axis, frames=len(err),
                           **metrics(err[:, idx], std[idx]))


def evaluate(root, path, output):
    net = Predictor(path)
    cfg = net.config
    torch.set_num_threads(cfg["training"]["threads"])
    if cfg["data_sha256"] != fingerprint(root):
        raise ValueError("Phase-2 manifests differ from training")
    output.mkdir(parents=True)
    data = load_split(root, "test", cfg["model"]["history_len"])
    x = data["x"]
    data["raw"] = net.raw(x)
    data["bounded"] = net.predict(x)
    np.testing.assert_array_equal(data["bounded"], np.clip(data["raw"], -LIMIT, LIMIT))
    data["error"] = data["bounded"] - data["u"]
    data["attitude_deg"] = np.max(np.abs(np.rad2deg(x[:, -9:-6] - x[:, -3:])), axis=1)
    data["amplitude_pwm"] = np.max(abs(data["u"]), axis=1)
    np.savez_compressed(output / "predictions.npz", **data)
    table = list(rows(data, np.asarray(net.stats["u"]["std"])))
    with (output / "metrics.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    for r in table:
        if (r["axis"] == "all" and r["method"] == "bounded") or r["group"] == "all":
            print(f"{r['group']} {r['label']} {r['method']} {r['axis']} n={r['frames']} "
                  f"MSE={r['mse']:.3f} RMSE={r['rmse']:.3f} MAE={r['mae']:.3f} "
                  f"p95={r['p95']:.3f} max={r['max_abs']:.3f} zMSE={r['normalized_mse']:.8f}")
    delta = abs(data["bounded"]-data["raw"])
    frame, axis = np.unravel_index(abs(data["error"]).argmax(), data["error"].shape)
    worst = dict(episode=int(data["episode_id"][frame]), step=int(data["step"][frame]),
                 kind=str(data["kind"][frame]), axis=AXES[axis], attitude_deg=data["attitude_deg"][frame],
                 expert=data["u"][frame].tolist(), prediction=data["bounded"][frame].tolist())
    summary = dict(checkpoint_sha256=sha256(path), best_epoch=cfg["best_epoch"],
                   frames=len(x), episodes=len(np.unique(data["episode_id"])),
                   model_clip_frames=int(delta.any(1).sum()), model_clip_by_axis=(delta>0).sum(0).tolist(),
                   expert_clip_frames=int(data["axis_clip"].any(1).sum()),
                   model_clip_without_expert_frame=int((delta.any(1) & ~data["axis_clip"].any(1)).sum()),
                   max_clip_change=delta.max(), mean_abs_clip_change=delta.mean(),
                   worst=worst, at_origin=net.predict(np.zeros(x.shape[1])).tolist())
    write_json(output / "diagnostics.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=FORMAL)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/phase3/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/phase3/test"))
    args = parser.parse_args()
    evaluate(args.root, args.checkpoint, args.output)
