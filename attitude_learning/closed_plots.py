"""Plot phase-4 simulated responses and matched controller differences."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .closed_metrics import NAMES, error, read
from .commands import KINDS

PID, MLP, GAP, REF = "#156199", "#CD501D", "#007465", "#47556B"
AXES = ("Roll", "Pitch", "Yaw")
LABELS = ("Settle", "Single step", "Multi step", "Sine", "Random")


def finish(fig, out, key, title, subtitle):
    fig.suptitle(title, weight="bold", fontsize=15, x=.02, ha="left")
    fig.supxlabel("CF2X   /   240 Hz   /   MLP epoch 211     •     "+subtitle, fontsize=9, color=REF)
    fig.savefig(out / f"{key}.png", dpi=155)
    plt.close(fig)


def overlay(ax, d, values, label, reference=None):
    if reference is not None:
        ax.plot(d[0]["time_s"], reference, color=REF, lw=1.3, alpha=.8, label="Reference")
    for log, v, name, color, style in zip(d, values, NAMES, [PID, MLP], ["-", "--"]):
        ax.plot(log["time_s"], v, style, lw=1.6, color=color, label=name.upper())
    ax.set_ylabel(label)


def response(src, out, eid, key, title, residual=False):
    d = [read(src, n, eid) for n in NAMES]
    fig, grid = plt.subplots(3, 2, figsize=(11, 6.3), layout="constrained", sharex=True,
                             width_ratios=[2.3, 1])
    y = [error(a) if residual else np.rad2deg(a["state"][:, 7:10]) for a in d]
    for k, (ax, delta) in enumerate(grid):
        ref = None if residual else np.rad2deg(d[0]["target"][:, k])
        overlay(ax, d, [a[:, k] for a in y], AXES[k]+(" error" if residual else "")+" (°)", ref)
        size = min(map(len, y))
        delta.axhline(0, color=REF, alpha=.5, lw=.8)
        delta.plot(d[0]["time_s"][:size], y[1][:size,k]-y[0][:size,k], color=GAP, lw=1.2)
        delta.set_ylabel("Δ (°)")
    grid[0,0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0)
    grid[0,1].set_title("MLP − PID", fontsize=10, color=GAP)
    for ax in grid[-1]:
        ax.set_xlabel("Simulation time (s)")
    finish(fig, out, key, title, f"Test ID {eid}   /   "+("actual − reference" if residual else "closed-loop attitude"))


def plots(root):
    out, src = root/"figures", root/"formal"
    out.mkdir()
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False, "axes.grid":True,
                        "grid.alpha":.18, "axes.edgecolor":"#BBCAD5", "axes.axisbelow":True,
                        "legend.frameon":False, "font.size":9, "text.color":"#143049"})
    with (root/"metrics/paired.csv").open() as f:
        pairs = list(csv.DictReader(f))
    # Closest to median MLP RMSE, break ties by ID.
    for k, title in zip(KINDS, LABELS):
        cases = [r for r in pairs if r["kind"] == k]
        median = np.median([float(r["mlp_rmse"]) for r in cases])
        i = min(cases, key=lambda r:(round(abs(float(r["mlp_rmse"])-median), 10), int(r["id"])))
        print(k, i["id"])
        response(src, out, int(i["id"]), k, title+"  /  representative response")
    response(src, out, 80, "large", "Recovery from the largest initial offset")
    response(src, out, 168, "failure", "Sine tracking  /  both controllers exceed the 5° RMSE criterion")
    response(src, out, 122, "errors", "Multi-axis step errors  /  largest inter-controller gap", True)
    d = [read(src, n, 122) for n in NAMES]
    fig, grid = plt.subplots(4, 2, figsize=(11, 7.3), layout="constrained", sharex=True)
    for k, (left, right) in enumerate(grid):
        if k < 3:
            overlay(left, d, [a["u"][:, k] for a in d], AXES[k]+" (ΔPWM)")
        else:
            overlay(left, d, [a["base_pwm"] for a in d], "Base PWM")
        overlay(right, d, [a["rpm"][:, k] for a in d], f"Motor {k} (RPM)")
    grid[0,0].legend(ncol=2, loc="lower left", bbox_to_anchor=(0,1))
    for ax in grid[-1]:
        ax.set_xlabel("Simulation time (s)")
    finish(fig, out, "actions", "Attitude commands and applied motor speeds", "Test ID 122   /   after clipping")
    fig, grid = plt.subplots(3, 1, figsize=(9,6.2), layout="constrained", sharex=True)
    d = [read(src, n, 194) for n in NAMES]
    overlay(grid[0], d, [a["u"][:,1] for a in d], "Pitch (ΔPWM)")
    overlay(grid[1], d, [np.rad2deg(a["state"][:,8]) for a in d], "Pitch (°)", np.rad2deg(d[0]["target"][:,1]))
    grid[1].legend(ncol=3, loc="upper right")
    grid[2].plot(d[0]["time_s"], error(d[1])[:,1]-error(d[0])[:,1], color=GAP, label="MLP − PID")
    grid[2].set(xlim=(0,.25), xlabel="Simulation time (s)", ylabel="Pitch gap (°)")
    grid[2].legend()
    finish(fig, out, "case194", "Opposite initial pitch commands and short-term recovery", "Test ID 194   /   first 250 ms")
    d = [read(src, n, -1) for n in NAMES]
    fig, grid = plt.subplots(3, 2, figsize=(10,5.5), layout="constrained", sharex=True)
    for k, (left, right) in enumerate(grid):
        overlay(left, d, [1000*error(a)[:,k] for a in d], AXES[k]+" (mdeg)")
        overlay(right, d, [a["u"][:,k] for a in d], AXES[k]+" (ΔPWM)")
    grid[0,0].legend(ncol=2, loc="lower left", bbox_to_anchor=(0,1))
    for ax in grid[-1]:
        ax.set_xlabel("Simulation time (s)")
    finish(fig, out, "hold", "Level hold  /  residual angles and commands", "4 seconds   /   1 mdeg = 0.001°")
    with (root/"metrics/summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(9,4.6), layout="constrained")
    for j, (name, color) in enumerate(zip(NAMES, (PID, MLP))):
        vals = [float(r["rmse"]) for r in rows if r["kind"] in KINDS and r["controller"]==name]
        bars = ax.bar(np.arange(5)+(j-.5)*.38, vals, .36, label=name.upper(), color=color)
        ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.margins(y=.2)
    ax.set_xticks(range(5), LABELS)
    ax.set_ylabel("Attitude RMSE (°)")
    ax.grid(False, axis="x")
    ax.legend(ncol=2, loc="upper left")
    finish(fig, out, "groups", "Tracking error by excitation", "6 matched runs per type   /   all axes pooled")
    fig, grid = plt.subplots(1,2, figsize=(10,4.6), layout="constrained")
    for k, label, color in zip(KINDS, LABELS, [PID, MLP, GAP, "#8D59AD", "#927122"]):
        a = [r for r in pairs if r["kind"] == k]
        x = [float(r["offline_rmse_pwm"]) for r in a]
        for ax, y in zip(grid, [[float(r["gap_rmse"]) for r in a],
                                [float(r["mlp_rmse"])-float(r["pid_rmse"]) for r in a]]):
            ax.scatter(x, y, color=color, s=32, alpha=.86, label=label)
            ax.set_xlabel("Offline action RMSE (ΔPWM)")
    grid[0].legend(loc="upper left")
    grid[0].set_ylabel("RMSE between attitudes (°)")
    grid[1].set_ylabel("Tracking RMSE difference (°)")
    grid[1].axhline(0, color=REF, lw=.8)
    finish(fig, out, "offline", "Offline action error and closed-loop outcomes", "30 matched pairs   /   right: MLP − PID")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    plots(parser.parse_args().root)
