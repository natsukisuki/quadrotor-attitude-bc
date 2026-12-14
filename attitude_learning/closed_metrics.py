"""Score observed frames and aggregate only matched full-duration simulations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .closed_loop import RULES, stop_reason
from .collect_data import sha256, write_json
from .commands import KINDS
from .pid_controller import HZ

AXES = ("roll", "pitch", "yaw")
NAMES = ("pid", "mlp")


def csv_save(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def axes(name, values):
    return {name+"_"+axis: value for axis, value in zip(AXES, values)}


def rmse(e):
    return np.sqrt(np.mean(e**2))


def error(d):
    return np.rad2deg(d["state"][:, 7:10] - d["target"])


def measures(e):
    return dict(rmse=rmse(e), mae=abs(e).mean(), peak=abs(e).max(),
                **axes("rmse", np.sqrt(np.mean(e**2, axis=0))),
                **axes("mae", abs(e).mean(0)), **axes("peak", abs(e).max(0)))


def settle(e):
    outside = np.flatnonzero(abs(e) > RULES["band_deg"])
    start = outside[-1]+1 if len(outside) else 0
    return float(start/HZ) if len(e)-start >= RULES["tail_frames"] else None


def segments(d, kind):
    """Constant-level intervals. Assess all axes, overshoot only on commanded axes."""
    if kind in ("sine", "random"):
        return []
    e = error(d)
    rows = []
    for j, indices in enumerate(np.split(np.arange(len(e)), 4 if kind in ("single", "multi") else 1)):
        start = indices[0]
        before = d["target"][start-1] if start else d["state"][0, 7:10]
        delta = np.rad2deg(d["target"][start]-before)
        part = e[indices]
        tail = part[-RULES["tail_frames"]:]
        duration = settle(abs(part).max(1))
        rows.append(dict(segment=j, start_s=start/HZ, settling_s=duration,
                         tail_max=abs(tail).max(), tail_mae=abs(tail).mean(),
                         **axes("delta", delta), **axes("tail_bias", tail.mean(0)),
                         **axes("tail_pp", np.ptp(tail, axis=0)),
                         **axes("settling_s", [settle(a) for a in part.T]),
                         **axes("overshoot", [max(0., float((np.sign(v)*a).max())) if abs(v)>1e-8 else None
                                               for v, a in zip(delta, part.T)])))
    return rows


def rates(d):
    return dict(clip_pct=100*d["axis_clip"].any(1).mean(),
                **axes("clip_pct", 100*d["axis_clip"].mean(0)),
                pwm_clip_pct=100*d["motor_clip"].any(1).mean(),
                rpm_clip_pct=100*d["env_clip"].any(1).mean())


def score(d, run):
    n = len(d["state"])
    reason = stop_reason(d, run["planned"])
    if n != run["actual"] or reason != run["stop"]:
        raise ValueError("Inconsistent duration or stop flags")
    kind = run["kind"]
    e = error(d)
    end = d["next_state"][:, :3]
    valid = not reason and n == run["planned"]
    parts = segments(d, kind) if valid else []
    if kind == "hold":
        passed = valid and abs(e).max() <= RULES["band_deg"]
    elif kind in ("sine", "random"):
        passed = valid and rmse(e) <= RULES["continuous_rmse_deg"]
    else:
        passed = valid and all(p["settling_s"] is not None for p in parts)
    key = {k:run[k] for k in ("id", "kind", "controller")}
    row = dict(**key, planned_s=run["planned"]/HZ, actual_s=n/HZ, frames=n,
               complete=valid, success=bool(passed), reason=reason or ("" if passed else "tracking"),
               **measures(e), **rates(d), xy_max_m=np.linalg.norm(end[:, :2], axis=1).max(),
               xy_end_m=np.linalg.norm(end[-1, :2]), z_min_m=end[:, 2].min(), z_max_m=end[:, 2].max(),
               z_end_m=end[-1, 2])
    return row, [dict(**key, **p) for p in parts]


def timing(t):
    return dict(n=len(t), mean_us=t.mean(), median_us=np.median(t), p95_us=np.percentile(t, 95),
                p99_us=np.percentile(t, 99), max_us=t.max(), over_period=int((t>1e6/HZ).sum()))


def read(root, name, eid):
    with np.load(root/f"{name}_{eid}.npz", allow_pickle=False) as f:
        return dict(f)


def analyze(root):
    src = root / "formal"
    cfg = json.loads((src/"config.json").read_text())
    runs = [json.loads(line) for line in (src/"runs.jsonl").read_text().splitlines()]
    expected = [(s["id"], n) for s in cfg["cases"] for n in NAMES]
    if cfg["rules"] != RULES or [(r["id"], r["controller"]) for r in runs] != expected:
        raise ValueError("Unexpected protocol or missing run")
    out = root / "metrics"
    out.mkdir()
    trajectories, responses, summary, logs = [], [], [], {}
    for r in runs:
        if sha256(src/r["file"]) != r["sha256"]:
            raise ValueError(r["file"])
        d = read(src, r["controller"], r["id"])
        logs[r["controller"], r["id"]] = d
        row, parts = score(d, r)
        trajectories.append(row)
        responses.extend(parts)
    csv_save(out/"episodes.csv", trajectories)
    csv_save(out/"segments.csv", responses)
    write_json(out/"failures.json", [r for r in trajectories if not r["success"]])
    for kind in (*KINDS, "test", "hold"):
        group = [r for r in trajectories if (r["id"] >= 0 if kind=="test" else r["kind"]==kind)]
        excluded = {r["id"] for r in group if not r["complete"]}
        for name in NAMES:
            rows = [r for r in group if r["controller"] == name]
            paired = [r for r in rows if r["id"] not in excluded]
            s = dict(kind=kind, controller=name, cases=len(rows), passed=sum(r["success"] for r in rows),
                     success_pct=100*np.mean([r["success"] for r in rows]), paired=len(paired),
                     frames=sum(r["frames"] for r in paired))
            if paired:
                arrays = [logs[name, r["id"]] for r in paired]
                joined = {k:np.concatenate([a[k] for a in arrays]) for k in
                          ("state","target","axis_clip","motor_clip","env_clip")}
                s.update(**measures(error(joined)), **rates(joined),
                         max_xy_m=max(r["xy_max_m"] for r in paired),
                         z_min_m=min(r["z_min_m"] for r in paired), z_max_m=max(r["z_max_m"] for r in paired))
            print(kind, name, s["passed"], "/", s["cases"], "paired", len(paired), "RMSE", s.get("rmse"))
            summary.append(s)
    csv_save(out/"summary.csv", summary)
    timers = {k:timing(np.concatenate([d[k] for (name, i), d in logs.items() if name=="mlp"]))
              for k in ("infer_us", "control_us")}
    write_json(out/"timing.json", timers)
    print(timers)
    diagnose(logs, out, trajectories, cfg)


def diagnose(logs, out, trajectories, cfg):
    """Only now join the phase-3 offline errors to already completed runs."""
    offline = Path("results/phase3/test")
    if json.loads((offline/"diagnostics.json").read_text())["checkpoint_sha256"] != cfg["sha256"]:
        raise ValueError("Offline predictions from different model")
    pairs = []
    with np.load(offline/"predictions.npz") as f:
        ids, errors = f["episode_id"], f["error"]
    for r in trajectories:
        i = r["id"]
        if r["controller"] != "mlp" or i < 0:
            continue
        p, m = logs["pid", i], logs["mlp", i]
        n = min(len(m["state"]), len(p["state"]))
        gap = np.rad2deg(m["state"][:n,7:10] - p["state"][:n,7:10])
        np.testing.assert_array_equal(m["state"][0], p["state"][0])
        np.testing.assert_array_equal(m["target"][:n], p["target"][:n])
        pairs.append(dict(id=i, kind=r["kind"], common_frames=n, offline_rmse_pwm=rmse(errors[ids==i]),
                          pid_rmse=rmse(error(p)[:n]), mlp_rmse=rmse(error(m)[:n]),
                          gap_rmse=rmse(gap), gap_max=abs(gap).max(),
                          first_100ms_gap=rmse(gap[:24]), last_200ms_gap=rmse(gap[-48:])))
    csv_save(out/"paired.csv", pairs)
    results = {}
    for name in NAMES:
        h = logs[name, -1]
        a = error(h)[-HZ:]
        d = logs[name, 194]
        e = error(d)[:, 1]
        results[name] = dict(hold_last_second_mean=a.mean(0).tolist(), hold_last_second_pp=np.ptp(a,0).tolist(),
                             hold_first_u=h["u"][0].tolist(), hold_last_second_max_u=abs(h["u"][-HZ:]).max(),
                             pitch194_first_u=d["u"][0,1], pitch194_first_error=e[0],
                             pitch194_first_delta=np.rad2deg(d["next_state"][0,8]-d["state"][0,8]),
                             pitch194_tail_max=abs(e[-48:]).max())
    write_json(out/"diagnostics.json", results)
    d = [logs[name, 194] for name in NAMES]
    csv_save(out/"case194.csv", [dict(step=i, time_s=i/HZ, target_pitch=np.rad2deg(d[0]["target"][i,1]),
             **{name+"_"+suffix:val for name, a in zip(NAMES, d) for suffix,val in [
                 ("pitch",np.rad2deg(a["state"][i,8])), ("u_pitch",a["u"][i,1]),
                 ("pitch_error",np.rad2deg(a["state"][i,8]-a["target"][i,1]))]})
             for i in range(min(len(a["state"]) for a in d))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
