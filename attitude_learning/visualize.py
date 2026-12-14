"""Render phase-3 figures from saved offline results, without another model call."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .evaluate import AXES
from .pid_controller import LIMIT

BLUE, RUST, GREEN = "#145989", "#c64a21", "#007869"
COLORS = (BLUE, RUST, GREEN)
DARK = "#162f46"


def plot(root):
    output = root / "figures"
    summary = json.loads((root / "train/summary.json").read_text())
    diag = json.loads((root / "test/diagnostics.json").read_text())
    if summary["checkpoint_sha256"] != diag["checkpoint_sha256"]:
        raise ValueError("Different training and test checkpoints")
    history = np.genfromtxt(root / "train/history.csv", delimiter=",", names=True)
    with np.load(root / "test/predictions.npz") as archive:
        d = dict(archive)
    with (root / "test/metrics.csv").open() as f:
        table = list(csv.DictReader(f))
    output.mkdir()
    best = summary["best_epoch"]
    plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#b7c7d1", "text.color": DARK, "axes.labelcolor": DARK,
                         "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": .18,
                         "axes.axisbelow": True, "legend.frameon": False, "font.size": 10})

    def save(fig, name, title, context=None):
        if context is None:
            context = f"Test set  /  {len(d['u']):,} frames  /  bounded predictions"
        fig.suptitle(title, x=.02, ha="left", fontsize=16, weight="bold")
        fig.supxlabel(f"Offline    •    MLP  {d['x'].shape[1]}–64–64–3    •    epoch {best}    •    {context}",
                      fontsize=10, color="#476276")
        fig.savefig(output / f"{name}.png", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    for key, name, color in (("train_loss", "Train", BLUE), ("val_loss", "Validation", RUST)):
        ax.plot(history["epoch"], history[key], color=color, label=name)
    ax.axvline(best, color=GREEN, ls="--", label=f"Best validation  {summary['best_val']:.5f}")
    ax.scatter(best, summary["best_val"], color=GREEN, zorder=4)
    ax.set(xlabel="Epoch", ylabel="Standardized MSE (log scale)", yscale="log")
    ax.legend()
    save(fig, "loss", "Learning curves", "Adam  /  batch 1024  /  before output clipping")

    for name, eid in (("commands", d["episode_id"][d["kind"] == "multi"][0]),
                      ("worst", diag["worst"]["episode"])):
        mask = d["episode_id"] == eid
        if name == "worst":
            mask &= abs(d["step"]-diag["worst"]["step"]) <= 48
        fig, axes = plt.subplots(3, 1, figsize=(10, 6.3), layout="constrained", sharex=True)
        for j, ax in enumerate(axes):
            for key, label, color, ls in (("u", "Expert PID", BLUE, "-"),
                                          ("bounded", "MLP (bounded)", RUST, "--")):
                ax.plot(d["time_s"][mask], d[key][mask, j], ls, color=color, lw=1.6, label=label)
            ax.set(ylabel=f"{AXES[j]} (ΔPWM)", ylim=(-3550, 3550), yticks=[-3200, 0, 3200])
        axes[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.32))
        axes[-1].set_xlabel("Time on recorded expert trajectory (s)")
        title = "Multi-axis steps" if name == "commands" else "Largest absolute prediction error"
        save(fig, name, title, f"Test episode {eid}  /  {d['kind'][mask][0]}  /  240 Hz")

    fig, axes = plt.subplots(1, 3, figsize=(11, 5.2), layout="constrained", sharey=True)
    for j, ax in enumerate(axes):
        ax.scatter(d["u"][:, j], d["bounded"][:, j], s=4, alpha=.21, color=COLORS[j], linewidths=0)
        ax.plot([-LIMIT, LIMIT], [-LIMIT, LIMIT], ls="--", lw=1, color=DARK, label="Ideal")
        ax.set(title=AXES[j], xlabel="Expert (ΔPWM)", aspect="equal",
               xticks=[-3200, 0, 3200], yticks=[-3200, 0, 3200])
        ax.legend(loc="upper left")
    axes[0].set_ylabel("MLP (ΔPWM)")
    save(fig, "scatter", "Expert labels and MLP predictions")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    bins = np.linspace(-LIMIT, LIMIT, 161)
    for j, color in enumerate(COLORS):
        ax.hist(d["error"][:, j], bins=bins, histtype="step", color=color, label=AXES[j], lw=1.5)
    ax.legend()
    ax.set(xlabel="MLP − expert (ΔPWM)", ylabel="Frames per 40 ΔPWM bin (log scale)", yscale="log")
    save(fig, "errors", "Signed residuals across all test trajectories")

    for key, labels, title in [
        ("kind", ["Settle", "Single step", "Multi step", "Sine", "Random"], "Error by excitation type"),
        ("attitude_deg", ["[0°, 1°)", "[1°, 5°)", "[5°, 10°)", "≥ 10°"],
         "Error by largest absolute attitude error before action")]:
        fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
        subset = [r for r in table if r["method"] == "bounded" and r["group"] == key]
        pos = np.arange(len(labels))
        for j, axis in enumerate(AXES):
            values = [float(r["rmse"]) for r in subset if r["axis"] == axis]
            bars = ax.bar(pos + (j-1)*.25, values, width=.23, color=COLORS[j], label=axis)
            ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
        counts = [int(r["frames"]) for r in subset if r["axis"] == "all"]
        ax.set_xticks(pos, [f"{s}\nn = {n:,}" for s, n in zip(labels, counts)])
        ax.set_ylabel("RMSE (ΔPWM)")
        ax.margins(y=.22)
        ax.grid(False, axis="x")
        ax.legend(ncol=3, loc="upper left")
        save(fig, key, title)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/phase3"))
    plot(parser.parse_args().root)
    print("Saved seven offline figures")
