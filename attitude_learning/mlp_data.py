"""Read only the requested phase-2 partition. No simulator steps or data writes."""
import json
from pathlib import Path

import numpy as np

from .collect_data import sha256
from .dataset import check_episode, make_splits, read_episode, xy
from .pid_controller import HZ, LIMIT

FORMAL = Path("datasets/phase2/formal")
MANIFEST = ("config.json", "episodes.json", "runs.jsonl", "index/splits.json")


def fingerprint(root):
    return {name: sha256(root / name) for name in MANIFEST}


def windows(x, history_len):
    """Oldest first, ending at the current frame, within one episode only."""
    if not 1 <= history_len <= len(x):
        raise ValueError("Invalid history length")
    blocks = np.lib.stride_tricks.sliding_window_view(x, history_len, axis=0)
    return blocks.swapaxes(1, 2).reshape(len(blocks), -1)


def offsets(history_len, stride):
    """Oldest to current. A zero stride is the repeated-current control."""
    if history_len < 1 or stride < 0:
        raise ValueError("Invalid history")
    return np.arange(history_len - 1, -1, -1) * stride


def padded_windows(x, history_len, stride):
    index = np.arange(len(x))[:, None] - offsets(history_len, stride)
    return x[index.clip(min=0)].reshape(len(x), -1)


def load_split(root, name, history_len=1, *, stride=None):
    cfg, specs, splits = [json.loads((root / p).read_text())
                          for p in ("config.json", "episodes.json", "index/splits.json")]
    rows = [json.loads(s) for s in (root / "runs.jsonl").read_text().splitlines()]
    if (len(rows) != len(specs) or splits != make_splits(specs, splits["seed"])
            or cfg["command_limit"] != LIMIT or cfg["control_hz"] != HZ
            or cfg["physics_hz"] != HZ or len(list(root.glob("ep_*.npz"))) != len(rows)):
        raise ValueError("Invalid split, file count or control parameters")
    parts = []
    for i in splits[name]:
        spec, row = specs[i], rows[i]
        if (row["id"] != i or spec["id"] != i or row["kind"] != spec["kind"]
                or row["abnormal"] or row["samples"] != spec["steps"]
                or row["sha256"] != sha256(root / f"ep_{i:04d}.npz")):
            raise ValueError(f"Invalid episode {i}")
        d = read_episode(root, i)
        check_episode(d, spec, cfg["constants"])
        x, u = xy(d)
        if x.shape != (row["samples"], 9) or u.shape != (len(x), 3):
            raise ValueError("Invalid feature or label shape")
        start = history_len - 1 if stride is None else 0
        features = windows(x, history_len) if stride is None else padded_windows(x, history_len, stride)
        part = dict(x=features, u=u[start:],
                    kind=np.full(len(x)-start, spec["kind"]))
        for field in ("episode_id", "step", "time_s", "axis_clip"):
            part[field] = d[field][start:]
        parts.append(part)
    data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    print(f"{name}: verified {len(parts)} episodes, x={data['x'].shape}, u={data['u'].shape}, "
          f"expert clipped frames={data['axis_clip'].any(1).sum()}")
    return data


def fit_stats(train):
    stats = {}
    for key in ("x", "u"):
        a = train[key]
        mean, std = a.mean(0), a.std(0)
        if not np.isfinite([mean, std]).all() or np.any(std <= 0):
            raise ValueError(f"Invalid training distribution for {key}")
        stats[key] = dict(mean=mean.tolist(), std=std.tolist())
    return stats
