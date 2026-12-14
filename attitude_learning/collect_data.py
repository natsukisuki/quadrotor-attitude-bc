"""Generate a new DIRECT dataset, keeping all trials, including incomplete ones."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import numpy as np
from .commands import design, references, KINDS, MAX_DEG
from .flight import run_episode, START_Z, MIN_Z, MAX_RPY_DEG
from .pid_controller import HZ, LIMIT, MIN_VERTICAL, Expert

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upstream_commit():
    """Identify the pinned simulator independently of the project's HEAD."""
    git = ["git", "-C", ROOT / "gym-pybullet-drones"]
    tree = subprocess.check_output([*git, "rev-parse", "HEAD:./"], text=True).strip()
    changes = subprocess.check_output([*git, "status", "--porcelain", "--", "."])
    if tree != "b439cf2312aa88dde1c32b021ea5fe6cbaf22b56" or changes:
        raise ValueError("Simulator differs from the pinned gym-pybullet-drones source")
    return "e712698a05a80728b06572819dcf044596707754"


def collect(out, count, seed):
    upstream = upstream_commit()
    out.mkdir(parents=True, exist_ok=False)
    model = Expert(np.zeros(20)).pid
    config = dict(seed=seed, per_kind=count, physics="pyb", drone="cf2x", start_z_m=START_Z,
                  physics_hz=HZ, control_hz=HZ, min_z_m=MIN_Z, max_abs_deg=MAX_RPY_DEG.tolist(),
                  max_reference_deg=MAX_DEG.tolist(), target_rates=[0, 0, 0],
                  base="hover / sqrt(max(min_vertical, cos(roll)*cos(pitch))) in RPM",
                  min_vertical=MIN_VERTICAL, command_limit=LIMIT, last_rpy_init="initial measured RPY",
                  upstream=upstream,
                  python=sys.version.split()[0],
                  versions={k: version(k) for k in ["gym-pybullet-drones","pybullet","numpy","scipy"]},
                  source_sha256={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")
                                 if p.stem in ("commands","pid_controller","flight","collect_data")},
                  constants={k: np.asarray(getattr(model, k)).tolist() for k in (
                      "P_COEFF_TOR", "I_COEFF_TOR", "D_COEFF_TOR", "MIXER_MATRIX", "KF", "GRAVITY",
                      "PWM2RPM_SCALE", "PWM2RPM_CONST", "MIN_PWM", "MAX_PWM")})
    specs = []
    for i in range(count):
        for kind in KINDS:
            eid = len(specs)
            specs.append(dict(id=eid, **design(kind, i, seed + eid)))
    write_json(out / "config.json", config)
    write_json(out / "episodes.json", specs)
    run_batch(out, specs, 0)


def resume(out):
    """Only resume after a clean episode boundary with identical physics and references."""
    cfg = json.loads((out / "config.json").read_text())
    specs = json.loads((out / "episodes.json").read_text())
    completed = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    for name, digest in cfg["source_sha256"].items():
        if name != "collect_data.py" and sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError(f"Changed source {name}")
    if any(version(k) != v for k, v in cfg["versions"].items()):
        raise ValueError("Changed dependency")
    if upstream_commit() != cfg["upstream"] or len(specs) != cfg["per_kind"] * len(KINDS):
        raise ValueError("Incompatible version or manifest")
    for i, spec in enumerate(specs):
        expected = design(KINDS[i % len(KINDS)], i // len(KINDS), cfg["seed"] + i)
        if spec != dict(id=i, **expected):
            raise ValueError(f"Changed episode spec {i}")
    if len(list(out.glob("ep_*.npz"))) != len(completed):
        raise ValueError("Incomplete file found. Preserve and inspect before continuing.")
    for i, row in enumerate(completed):
        if (row["id"] != i or row["samples"] != specs[i]["steps"] or row["abnormal"]
                or sha256(out / f"ep_{i:04d}.npz") != row["sha256"]):
            raise ValueError(f"Cannot resume after invalid run {i}")
    print("resuming after verified episodes", len(completed), "collector sha256", sha256(Path(__file__)))
    run_batch(out, specs, len(completed))


def run_batch(out, specs, start):
    failed = []
    with (out / "runs.jsonl").open("a" if start else "x") as runs:
        for spec in specs[start:]:
            eid = spec["id"]
            log = run_episode(eid, spec["seed"], *references(spec))
            path = out / f"ep_{eid:04d}.npz"
            with path.open("xb") as file:
                np.savez_compressed(file, **log)
            abnormal = [k for k in ("contact","unsafe","done") if log[k].any()]
            if abnormal or len(log["step"]) != spec["steps"]:
                failed.append(eid)
            row = dict(id=eid, kind=spec["kind"], samples=len(log["step"]), abnormal=abnormal,
                       axis_clip_steps=int(log["axis_clip"].any(axis=1).sum()), sha256=sha256(path))
            print(json.dumps(row), file=runs, flush=True)
            print(row, flush=True)
    print("episodes", len(specs), "abnormal", failed)
    if failed:
        raise RuntimeError("Raw failures retained. Inspect before splitting.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-kind", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and args.seed is None and args.per_kind is None:
        resume(args.out)
    elif not args.resume and args.per_kind and args.per_kind > 0 and args.seed is not None:
        collect(args.out, args.per_kind, args.seed)
    else:
        parser.error("Provide --per-kind N --seed S for a new run or --resume alone")
