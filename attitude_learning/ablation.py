"""Predefined phase-5 groups. One training job per model, no test-set access."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .collect_data import sha256, write_json
from .mlp_data import FORMAL
from .train import PARAMS, train

OUT = Path("results/phase5")
CK = Path("checkpoints/phase5")
SEEDS = (20261214, 20261215, 20261216)
GROUPS = {"D25": ("train25",1,1), "D50": ("train50",1,1), "D100": ("train",1,1),
          "H5-S1": ("train",5,1), "H5-S5": ("train",5,5), "H5-S10": ("train",5,10),
          "H5-Repeat": ("train",5,0)}
BASE = "D100_20261214"


def paths(key):
    if key == BASE:
        return Path("results/phase3/train"), Path("checkpoints/phase3")
    return OUT/"train"/key, CK/key


def jobs():
    return [f"{g}_{s}" for s in SEEDS for g in GROUPS]


def launch(key):
    folder, weights = paths(key)
    if key != BASE and not (folder/"summary.json").exists():
        with (OUT/"train"/(key+".log")).open("x") as log:
            subprocess.run([sys.executable, "-u", "-m", "attitude_learning.ablation", "--job", key],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((folder/"summary.json").read_text())
    assert summary["checkpoint_sha256"] == sha256(weights/"best.pt")
    print(key, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", choices=jobs())
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.job:
        group, seed = args.job.split("_")
        subset, length, stride = GROUPS[group]
        train(FORMAL, *paths(args.job), length, subset=subset, stride=stride, seed=int(seed))
    else:
        (OUT/"train").mkdir(parents=True, exist_ok=True)
        protocol = dict(groups=GROUPS, seeds=SEEDS, original=BASE, params=PARAMS,
                        updates_per_validation=172, padding="first", budget=41280)
        assert json.loads((paths(BASE)[1]/"config.json").read_text())["training"] == PARAMS
        lock = OUT/"training.json"
        if not lock.exists():
            write_json(lock, protocol)
        assert json.loads(lock.read_text()) == json.loads(json.dumps(protocol))
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(launch, jobs()))
