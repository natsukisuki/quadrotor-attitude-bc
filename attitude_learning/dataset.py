"""Read and audit raw episodes. Split only whole trajectories, without normalizing."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .collect_data import sha256, write_json
from .commands import references, KINDS, STEPS
from .flight import MAX_RPY_DEG, MIN_Z, START_Z
from .pid_controller import DT, HZ, LIMIT, MIN_VERTICAL

WIDTH = {**dict.fromkeys("episode_id step time_s dt base_pwm rpm_check_error contact unsafe done".split(), 1),
         **dict.fromkeys("target last_rpy integral_before integral_after target_rates u_raw u axis_clip".split(), 3),
         **dict.fromkeys("pwm motor_clip rpm_cmd rpm env_clip".split(), 4), "state": 20, "next_state": 20}
FLAGS = {"contact", "unsafe", "done", "axis_clip", "motor_clip", "env_clip"}


def read_episode(root, eid):
    with np.load(Path(root) / f"ep_{eid:04d}.npz", allow_pickle=False) as f:
        return dict(f)


def xy(d):
    return np.column_stack([d["state"][:, 7:10], d["state"][:, 13:16], d["target"]]), d["u"]


def check_episode(d, spec, c):
    n = STEPS[spec["kind"]]
    if set(d) != set(WIDTH):
        raise ValueError("Bad schema")
    for key, width in WIDTH.items():
        x = d[key]
        dtype = bool if key in FLAGS else np.int64 if key in ("episode_id", "step") else np.float64
        shape = (n,) if width == 1 else (n, width)
        if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key}: {x.shape}, {x.dtype}")
    same = np.testing.assert_array_equal
    def close(a, b, tol=1e-10):
        np.testing.assert_allclose(a, b, atol=tol, rtol=0)

    initial, ref = references(spec)
    same(d["episode_id"], spec["id"])
    same(d["step"], np.arange(n))
    same(d["dt"], DT)
    close(d["time_s"], np.arange(n) / HZ)
    close(d["target"], ref)
    same(d["target_rates"], 0.)
    s, nxt = d["state"], d["next_state"]
    same(s[1:], nxt[:-1])
    same(nxt[:, 16:], d["rpm"])
    close(s[0, :3], [0., 0., START_Z])
    close(s[0, 7:10], initial)
    close(s[0, 10:], np.zeros(10))
    close(d["last_rpy"], s[np.maximum(np.arange(n)-1, 0), 7:10])
    same(d["integral_before"][0], np.zeros(3))
    same(d["integral_before"][1:], d["integral_after"][:-1])
    # Independent vectorised replay from saved observations and commands.
    rpy = s[:, 7:10]
    current = Rotation.from_quat(s[:, 3:7])
    close(current.as_euler("xyz"), rpy)
    rel = (Rotation.from_euler("xyz", ref).inv() * current).as_matrix()
    err = (rel - rel.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]]
    cap = np.array([1., 1., 1500.])
    integ = np.clip(d["integral_before"] - DT * err, -cap, cap)
    close(integ, d["integral_after"])
    raw = (-err * c["P_COEFF_TOR"] + integ * c["I_COEFF_TOR"]
           - np.diff(rpy, axis=0, prepend=rpy[:1]) * HZ * c["D_COEFF_TOR"])
    close(d["u_raw"], raw, 1e-7)
    u = np.clip(raw, -LIMIT, LIMIT)
    close(d["u"], u, 1e-7)
    same(d["axis_clip"], np.abs(d["u_raw"]) > LIMIT)
    tilt = np.maximum(MIN_VERTICAL, current.as_matrix()[:, 2, 2])
    hover = np.sqrt(c["GRAVITY"] / (4 * c["KF"] * tilt))
    base = (hover - c["PWM2RPM_CONST"]) / c["PWM2RPM_SCALE"]
    close(d["base_pwm"], base)
    requested = base[:, None] + u @ np.asarray(c["MIXER_MATRIX"]).T
    pwm = np.clip(requested, c["MIN_PWM"], c["MAX_PWM"])
    close(d["pwm"], pwm, 1e-7)
    same(d["motor_clip"], requested != pwm)
    rpm = c["PWM2RPM_SCALE"] * pwm + c["PWM2RPM_CONST"]
    close(d["rpm_cmd"], rpm, 1e-7)
    maximum = np.sqrt(2.25 * c["GRAVITY"] / (4 * c["KF"]))  # pinned CF2X URDF
    close(d["rpm"], np.clip(rpm, 0., maximum), 1e-7)
    same(d["env_clip"], d["rpm_cmd"] != d["rpm"])
    if (d["rpm_check_error"].max() > 1e-7 or any(d[k].any() for k in ("contact","unsafe","done"))
            or np.any(nxt[:, 2] < MIN_Z) or np.any(np.abs(np.rad2deg(nxt[:, 7:10])) > MAX_RPY_DEG)):
        raise ValueError(f"Abnormal episode {spec['id']}, raw data retained")


def make_splits(specs, seed):
    rng = np.random.default_rng(seed)
    result = {key: [] for key in ("train", "val", "test", "train25", "train50")}
    for kind in KINDS:
        group = [s for s in specs if s["kind"] == kind]
        for axis in (range(3) if kind == "single" else [None]):
            ids = [s["id"] for s in group if s.get("axis") == axis]
            if not ids or len(ids) % 10:
                raise ValueError("Need multiples of 30 per kind for stratified 80/10/10")
            rng.shuffle(ids)
            k = len(ids) // 10
            result["train"].extend(ids[:8*k])
            result["val"].extend(ids[8*k:9*k])
            result["test"].extend(ids[9*k:])
            result["train25"].extend(ids[:2*k])
            result["train50"].extend(ids[:4*k])
    merged = sum((result[k] for k in ("train","val","test")), [])
    if (sorted(merged) != list(range(len(specs))) or
            not set(result["train25"]) < set(result["train50"]) < set(result["train"])):
        raise ValueError("Split overlap, missing IDs or invalid subsets")
    return {"seed": seed, **result}


def audit(root, output, split_seed):
    output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((root / "config.json").read_text())
    specs = json.loads((root / "episodes.json").read_text())
    rows = [json.loads(x) for x in (root / "runs.jsonl").read_text().splitlines()]
    if (len(rows) != len(specs) or len(specs) != cfg["per_kind"] * len(KINDS)
            or len(list(root.glob("ep_*.npz"))) != len(rows)
            or len({s["seed"] for s in specs}) != len(specs)
            or cfg["control_hz"] != HZ or cfg["physics_hz"] != HZ):
        raise ValueError("Manifest or clock mismatch")
    series = []
    worst = 0.
    events = dict(contact=0, unsafe=0, done=0, nonfinite=0)
    for i, (spec, row) in enumerate(zip(specs, rows)):
        if (i != spec["id"] or row["id"] != i or row["kind"] != spec["kind"]
                or row["samples"] != spec["steps"] or row["abnormal"]
                or row["sha256"] != sha256(root / f"ep_{i:04d}.npz")):
            raise ValueError(f"Invalid run {i}")
        d = read_episode(root, i)
        for name in ("contact", "unsafe", "done"):
            events[name] += int(d[name].sum())
        events["nonfinite"] += sum(int((~np.isfinite(v)).sum()) for v in d.values())
        check_episode(d, spec, cfg["constants"])
        x, y = xy(d)
        series.append(np.column_stack([x, y, d["axis_clip"], d["motor_clip"].any(1),
                                       d["env_clip"].any(1), d["next_state"][:, 2], d["rpm"]]))
        worst = max(worst, d["rpm_check_error"].max())
    a = np.concatenate(series)
    errors = np.max(np.abs(np.rad2deg(a[:, :3] - a[:, 6:9])), axis=1)
    clip = a[:, 12:15].any(axis=1)
    summary = dict(episodes=len(specs), samples=len(a), rpm_error_max=float(worst),
                   axis_clip_steps=int(clip.sum()), axis_counts=a[:, 12:15].sum(0).astype(int).tolist(),
                   motor_clip_steps=int(a[:, 15].sum()), env_clip_steps=int(a[:, 16].sum()),
                   z_m=[a[:,17].min(), a[:,17].max()], rpm=[a[:,18:].min(), a[:,18:].max()],
                   **events,
                   error_bins_deg_0_1_5_10_inf=np.histogram(errors,[0,1,5,10,np.inf])[0].tolist(),
                   groups={}, distribution={})
    for j, key in enumerate(["rpy_deg", "omega_world_rad_s", "target_deg", "u"]):
        v = a[:, 3*j:3*j+3]
        if j in (0, 2):
            v = np.rad2deg(v)
        summary["distribution"][key] = {name: vals.tolist() for name, vals in
            zip(("min","p05","median","p95","max"), np.percentile(v,[0,5,50,95,100],axis=0))}
    for kind in KINDS:
        group = [series[s["id"]] for s in specs if s["kind"] == kind]
        if len(group) != cfg["per_kind"]:
            raise ValueError(kind)
        g = np.concatenate(group)
        summary["groups"][kind] = dict(episodes=len(group), samples=len(g),
            clipped=int(g[:, 12:15].any(1).sum()),
            max_error_deg=float(np.abs(np.rad2deg(g[:, :3]-g[:, 6:9])).max()))
    if not all(summary["error_bins_deg_0_1_5_10_inf"]) or not np.all(
            (a[:,9:12].min(0) < 0) & (a[:,9:12].max(0) > 0)):
        raise ValueError("Insufficient error or sign coverage")
    if split_seed is not None:
        splits = make_splits(specs, split_seed)
        summary["splits"] = {k: [len(v), sum(specs[i]["steps"] for i in v)]
                             for k,v in splits.items() if k != "seed"}
        write_json(output / "splits.json", splits)
    write_json(output / "quality.json", summary)
    print(json.dumps(summary, indent=2))
    plot(a, errors, output)
    print("PASS shapes, finite, history, alignment, control replay, limits, coverage and manifests")


def plot(a, errors, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    for j, (ax, title) in enumerate(zip(axes.flat, ["Attitude (deg)", "World angular velocity (rad/s)",
                                                  "Reference (deg)", "Expert command (PWM increment)"])):
        v = a[:, 3*j:3*j+3]
        if j in (0, 2):
            v = np.rad2deg(v)
        bins = np.linspace(v.min(), v.max(), 72)
        for i, color in enumerate(["#08769e", "#c14b12", "#6c599f"]):
            ax.hist(v[:, i], bins=bins, histtype="step", lw=1.4, color=color,
                    label=(["X","Y","Z"] if j == 1 else ["Roll","Pitch","Yaw"])[i])
        ax.set(title=title, yscale="log", ylabel="Samples (log)")
        ax.legend(fontsize=8)
        ax.grid(alpha=.16)
    fig.suptitle(f"CF2X expert dataset  /  {len(errors):,} control steps")
    fig.savefig(output / "distribution.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split-seed", type=int)
    args = parser.parse_args()
    audit(args.root, args.output, args.split_seed)
