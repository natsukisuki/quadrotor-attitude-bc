"""Evaluate frozen checkpoints only, using a hash-locked case list."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .ablation import OUT, paths
from .closed_loop import stop_reason
from .closed_metrics import measures, score, timing, csv_save
from .collect_data import sha256, write_json
from .mlp_data import FORMAL, load_split
from .models import Predictor
from .phase5_protocol import locked
from .phase5_scenarios import simulate

RUN = OUT/"runs"


def offline(net, dest):
    length = net.config["model"]["history_len"]
    stride = net.config.get("sampling", {}).get("stride", 1)
    a = load_split(FORMAL,"test",length,stride=stride)
    prediction = net.predict(a["x"])
    err = prediction-a["u"]
    i = (a["episode_id"]==194) & (a["step"]==0)
    first = a["step"]==0
    np.savez_compressed(dest/"offline.npz", prediction=prediction, u=a["u"],
                        episode_id=a["episode_id"],step=a["step"])
    return dict(**measures(err), initial_rmse=np.sqrt(np.mean(err[first]**2)),
                pitch194=prediction[i,1].item(), expert194=a["u"][i,1].item())


def evaluate(key):
    torch.set_num_threads(1)
    cfg = locked()
    net = None
    meta = dict(key=key, protocol=sha256(OUT/"protocol.json"))
    dest = RUN/key
    dest.mkdir(parents=True)
    if key != "PID":
        folder, ckpt = paths(key)
        path = ckpt/"best.pt"
        summary = json.loads((folder/"summary.json").read_text())
        net = Predictor(path)
        net.model.requires_grad_(False)
        if (net.config["data_sha256"] != cfg["data"] or sha256(path)!=summary["checkpoint_sha256"]
                or net.config != json.loads((ckpt/"config.json").read_text())):
            raise ValueError(key)
        meta.update(weights=str(path), training=summary, offline=offline(net,dest))
    write_json(dest/"meta.json",meta)
    segments, records = [], []
    with (dest/"manifest.jsonl").open("x") as f:
        for spec in cfg["cases"]:
            d, physics = simulate(spec,net)
            file = dest/f"{spec['id']}.npz"
            with file.open("xb") as stream:
                np.savez_compressed(stream, **d)
            run = dict(controller=key, id=spec["id"], kind=spec["kind"], planned=spec["steps"],
                       actual=len(d["state"]), stop=stop_reason(d,spec["steps"]))
            print(json.dumps(dict(**run, **physics, sha256=sha256(file))),file=f,flush=True)
            row, parts = score(d, run)
            row.update({k:spec[k] for k in ("family","level","variant")})
            for label in ("infer","control"):
                if label+"_us" in d:
                    row.update({label+"_"+k:v for k,v in timing(d[label+"_us"]).items()})
            records.append(row)
            segments.extend(parts)
            print(key, spec["family"], spec["id"], run["actual"], row["reason"] or "pass",
                  round(row["rmse"],5),flush=True)
    csv_save(dest/"segments.csv",segments)
    csv_save(dest/"episodes.csv",records)
    write_json(dest/"failures.json",[row for row in records if not row["success"]])


def launch(key):
    if not (RUN/key/"failures.json").exists():
        with (RUN/(key+".log")).open("x") as log:
            subprocess.run([sys.executable,"-u","-m","attitude_learning.phase5_run","--job",key],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    print("complete",key,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--ready",action="store_true",help="only models already frozen")
    args = parser.parse_args()
    keys = locked()["models"]
    if args.job:
        if args.job not in keys:
            parser.error(args.job)
        evaluate(args.job)
    else:
        RUN.mkdir(exist_ok=True)
        if args.ready:
            keys = [k for k in keys if k=="PID" or (paths(k)[0]/"summary.json").exists()]
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(launch,keys))
