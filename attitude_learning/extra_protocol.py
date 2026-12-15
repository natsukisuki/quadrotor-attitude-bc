"""Immutable supplementary benchmarks. The old matrix is read-only."""
import json
from pathlib import Path

from .collect_data import sha256, write_json
from .extra_train import OUT, MAIN, keys
from .phase5_protocol import locked

ORIG = Path("results/phase5")
PULSES = (.35,.90,1.10,1.30,1.50,1.70,1.90,2.00)
FREQ = (1.25,1.35,1.45,1.55,1.65,2.10)
DURATIONS = (.75,1.,1.25,1.5)
NAMES = ["PID","D100-240","D100-600","H5-S1-240","H5-S1-600"]


def plan():
    baseline = locked()
    cases = []
    def add(s, suite, setting, **kw):
        cases.append(dict(s, **kw, suite=suite, setting=setting,
                          code=f"{suite}_{s['id']}_{setting}"))
    for s in baseline["cases"]:
        family, level = s["family"], s["level"]
        add(s, "fixed", 0)
        if family == "G02":
            for sec in DURATIONS:
                add(s,"step",sec,steps=int(4*240*sec))
        if family == "G03" and level == 1:
            for freq in FREQ:
                add(s,"sine",freq,hz=[freq]*3)
        if family == "G05" and level == 1:
            for m in PULSES:
                torque = [m/1000,0.,0.] if s["variant"]==0 else [0.,-m/1000,0.]
                for suite,seconds in [("strict",2),("relaxed",5)]:
                    add(s,suite,m,pulse=[120,136,torque],steps=240*seconds)
        if family=="G07":
            a,w = s["noise"]
            for mode,noise in [("N1",[a,0.]),("N2",[0.,w]),("N3",[a,w])]:
                add(s,"noise",mode,noise=noise)
            if level==1:
                add(s,"noise","N0",noise=[0.,0.],level=0)
    assert len(cases)==len({s["code"] for s in cases})==160
    return dict(original_protocol=sha256(ORIG/"protocol.json"),training_rule=sha256(OUT/"training_rule.json"),
                main=keys(MAIN), secondary="new expanded models: fixed only; old fixed from archive",
                reference="PID all; RatePID noise only", cases=cases, rules=baseline["criteria"],
                sample="true pre-action for tracking, post-step for physical limits and pulse diagnostics",
                transient_frames=48,steady_frames=48,sine_skip=120,
                pulse=dict(first_step=120, end_exclusive=136, strict=[45,45,90],relaxed=[75,75,None],
                           horizons_s=[2,5], recovery="from pulse end, enter all axes <=1 deg through end, >=48 samples, completed",
                           paired_rmse="all compared models must finish the case; failed time windows never fill with zeros"),
                noise_delta="RMS of successive bounded u differences, all axes")


def read_plan():
    f=OUT/"protocol.json"
    if sha256(f)!=(OUT/"protocol.sha256").read_text().strip():
        raise ValueError("Changed protocol")
    cfg=json.loads(f.read_text())
    if cfg!=plan():
        raise ValueError("Protocol or baseline differs")
    return cfg


if __name__=="__main__":
    cfg=plan()
    write_json(OUT/"protocol.json",cfg)
    with (OUT/"protocol.sha256").open("x") as f:
        print(sha256(OUT/"protocol.json"),file=f)
    print(len(read_plan()["cases"]),sha256(OUT/"protocol.json"))
