"""Independent offline checks of archived phase-5 runs, including early stops."""
import json
from pathlib import Path

import numpy as np
import torch

from .ablation import GROUPS, OUT, paths, BASE
from .closed_loop import reference
from .collect_data import sha256
from .mlp_data import FORMAL, load_split, fit_stats
from .models import Predictor
from .phase5_protocol import locked
from .phase5_run import RUN
from .phase5_stats import table


def audit():
    torch.set_num_threads(1)
    cfg = locked()
    same = np.testing.assert_array_equal
    total = 0
    train_stats = {}
    for key in cfg["models"]:
        folder = RUN/key
        meta = json.loads((folder/"meta.json").read_text())
        assert meta["protocol"]==sha256(OUT/"protocol.json")
        net = None
        if key!="PID":
            group = key.split("_")[0]
            subset,h,stride = GROUPS[group]
            net = Predictor(paths(key)[1]/"best.pt")
            assert meta["training"]["checkpoint_sha256"]==sha256(paths(key)[1]/"best.pt")
            if group not in train_stats:
                train_stats[group] = fit_stats(load_split(FORMAL,subset,h,stride=stride))
            assert net.stats==train_stats[group]
            assert net.config["training"]["seed"]==int(key.split("_")[1])
            assert net.config["parameters"]==4995+576*(h-1)
            with np.load(folder/"offline.npz") as offline:
                assert offline["prediction"].shape==(21960,3)
                assert set(offline["episode_id"])=={s["id"] for s in cfg["cases"] if s["family"]=="ID"}
                assert np.max(abs(offline["prediction"]))<=3200
        manifest = [json.loads(r) for r in (folder/"manifest.jsonl").read_text().splitlines()]
        rows = table(folder/"episodes.csv")
        assert len(rows)==len(manifest)==len(cfg["cases"])
        peak = 0.
        for spec,run,row in zip(cfg["cases"],manifest,rows):
            i = spec["id"]
            path = folder/f"{i}.npz"
            assert sha256(path)==run["sha256"] and i==run["id"]==int(row["id"])
            with np.load(path) as f:
                d = dict(f)
            initial,ref = reference(spec)
            state = d["state"]
            n = len(state)
            total += n
            assert n==run["actual"] and all(np.isfinite(v).all() for v in d.values())
            same(state[1:],d["next_state"][:-1])
            same(d["step"],np.arange(n))
            same(d["target"],ref[:n])
            same(d["rpm"],d["next_state"][:,16:])
            same(np.clip(d["u_raw"],-3200,3200),d["u"])
            np.testing.assert_allclose(state[0,7:10],initial,atol=1e-14)
            np.testing.assert_allclose(run["actual_inertia"],np.array(run["nominal_inertia"])*spec.get("inertia",1.))
            if "pulse" in spec:
                begin,end,tau = spec["pulse"]
                expected = np.zeros((n,3))
                expected[begin:end] = tau
                same(expected,d["torque_nm"])
            measured = state[:,[7,8,9,13,14,15]]
            if "noise" in spec:
                deg,rate = spec["noise"]
                eps = np.random.default_rng(spec["noise_seed"]).normal(size=(n,6))*([np.deg2rad(deg)]*3+[rate]*3)
                measured += eps
                same(measured,d["measurement"])
            if net is not None:
                x = np.column_stack([measured,d["target"]])
                same(x,d["x"])
                frames = np.column_stack([x[np.maximum(0,np.arange(n)-j*stride)] for j in reversed(range(h))])
                peak = max(peak,abs(net.predict(frames)-d["u"]).max())
                assert peak < .03
            if key in ("PID",BASE) and i<300:
                name = "pid" if key=="PID" else "mlp"
                with np.load(Path("results/phase4/formal")/f"{name}_{i}.npz") as old:
                    for k in old:
                        if not k.endswith("_us"):
                            same(old[k],d[k])
            e = abs(np.rad2deg(state[:,7:10]-ref[:n]))
            assert np.isclose(np.linalg.norm(e)/np.sqrt(e.size),float(row["rmse"]))
            complete = n==spec["steps"] and not any(d[k].any() for k in ("unsafe","done","contact"))
            if not complete:
                passed = False
                assert d["unsafe"][-1] or d["done"][-1] or d["contact"][-1]
            elif spec["kind"] in ("random","sine"):
                passed = (e**2).mean()<=25.
            elif spec["kind"]=="hold":
                passed = e.max()<=1.
            else:
                passed = e.reshape(4 if spec["kind"] in ("multi","single") else 1,-1,3)[:,-48:].max()<=1.
            assert passed==(row["success"]=="True")
        print(key,len(rows),"passed checks, max batch vs online PWM difference",peak,flush=True)
    print("PASS",len(cfg["models"])*len(cfg["cases"]),"trajectories",total,"frames")


if __name__=="__main__":
    audit()
