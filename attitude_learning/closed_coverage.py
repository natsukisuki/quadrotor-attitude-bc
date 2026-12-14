"""Post-run coverage check in frozen, standardized nine-feature space."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from .closed_metrics import NAMES, read
from .dataset import xy
from .mlp_data import FORMAL, load_split
from .models import Predictor


def coverage(root):
    src = root / "formal"
    config = json.loads((src / "config.json").read_text())
    stats = Predictor(config["checkpoint"]).stats["x"]
    train = load_split(FORMAL, "train")["x"]

    def standardize(x):
        return (x - stats["mean"]) / stats["std"]

    def large(x):
        return np.max(abs(np.rad2deg(x[:, :3]-x[:, 6:])), axis=1) >= 10

    tree = cKDTree(standardize(train))
    print("train", len(train), ">=10 deg", large(train).sum())
    for name in NAMES:
        frames = [xy(read(src, name, s["id"]))[0] for s in config["cases"] if s["id"] >= 0]
        x = np.concatenate(frames)
        dist = tree.query(standardize(x))[0]
        print(name, "test frames", len(x), ">=10 deg", large(x).sum())
        for label, a in (("all",dist),(">=10deg",dist[large(x)]),("<10deg",dist[~large(x)])):
            print(label, "nearest train distance median, p95, max", np.percentile(a, [50,95,100]))
        first = xy(read(src, name, 194))[0][0]
        print("194 initial distance", tree.query(standardize(first))[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    coverage(parser.parse_args().root)
