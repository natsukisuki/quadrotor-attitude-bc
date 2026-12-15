"""Generate the fixed ID, control and G01–G07 cases before evaluation."""
import json

from .ablation import OUT, jobs, paths, BASE
from .closed_loop import RULES, cases
from .collect_data import sha256, write_json, upstream_commit
from .mlp_data import FORMAL, fingerprint
from .pid_controller import HZ


def matrix():
    rows = [dict(s, family="ID" if s["id"]>=0 else "hold", level=0, variant=0)
            for s in cases("formal", 0)]

    def add(family, level, variant, kind, steps, **params):
        eid = 5000 + len(rows)-31
        rows.append(dict(id=eid, seed=81000+eid, family=family, level=level, variant=variant,
                         kind=kind, steps=steps, **dict({"initial_deg":[0,0,0]}, **params)))

    def levels(a, b, c, sign):
        return [[sign*a,-sign*b,sign*c], [-sign*a,sign*b,-sign*c],
                [sign*a,sign*b,-sign*c], [0]*3]

    add("C05", 0, 0, "settle", 2*HZ)
    for v, sign in enumerate((1,-1)):
        matched = dict(levels_deg=levels(7,6,12,sign))
        add("C67", 0, v, "multi", 720, **matched)
        for j, (a,b,c) in enumerate(((20,19,35),(25,23,45),(32,28,60)),1):
            initial = [sign*a, -sign*b, sign*c] if v==0 else [-b, a, -c]
            add("G01", j, v, "settle", 300, initial_deg=initial)
        for j, amp in enumerate(((16,15,29),(19,18,35),(23,21,42)),1):
            add("G02", j, v, "multi", 720, levels_deg=levels(*amp,sign))
        for j, f in enumerate((1.25,1.65,2.1),1):
            add("G03", j, v, "sine", 960, amplitude_deg=[8,7,14], hz=[f]*3,
                phase_rad=[.1,1.2,-.6] if v==0 else [1.9,-.3,.7])
        for j, moment in enumerate((.00035,.0009,.002),1):
            torque = [moment,0.,0.] if v==0 else [0.,-moment,0.]
            add("G05", j, v, "settle", 2*HZ, pulse=[120,136,torque])
        for j, factor in enumerate((.65,1.5,2.2),1):
            add("G06", j, v, "multi", 720, inertia=factor, **matched)
        for j, pair in enumerate(([.02,.01],[.1,.05],[.3,.15]),1):
            add("G07", j, v, "multi", 720, noise=pair, noise_seed=92000+v, **matched)
    for j, seconds in enumerate((10,20),1):
        add("G04", j, 0, "hold", HZ*seconds, command_deg=[0]*3)
    return rows


def protocol():
    return dict(models=["PID",*jobs()], original=BASE, cases=matrix(), criteria=RULES, hz=HZ,
                upstream=upstream_commit(), original_sha256=sha256(paths(BASE)[1]/"best.pt"),
                data=fingerprint(FORMAL), training=sha256(OUT/"training.json"),
                evaluation="all cases for success; only globally matched complete cases for pooled RMSE",
                timing="per call including history in inference; no physics, recording or observation noise synthesis")


def locked():
    path = OUT/"protocol.json"
    if sha256(path) != (OUT/"protocol.sha256").read_text().strip():
        raise ValueError("Protocol changed")
    cfg = json.loads(path.read_text())
    if cfg != protocol():
        raise ValueError("Inputs differ from protocol")
    return cfg


if __name__ == "__main__":
    cfg = protocol()
    assert len(cfg["cases"])==len({s["id"] for s in cfg["cases"]})==72
    assert json.loads((OUT/"../phase4/formal/config.json").read_text())["cases"] == cases("formal",0)
    path = OUT/"protocol.json"
    write_json(path, cfg)
    with (OUT/"protocol.sha256").open("x") as file:
        print(sha256(path), file=file)
    print(len(locked()["cases"]), "cases", len(cfg["models"]), "controllers", sha256(path))
