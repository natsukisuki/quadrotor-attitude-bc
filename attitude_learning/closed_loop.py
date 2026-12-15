"""Frozen phase-3 policy vs phase-2 expert. Run from the project root."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .collect_data import sha256, upstream_commit, write_json
from .commands import references
from .flight import MAX_RPY_DEG, MIN_Z, START_Z, run_episode
from .mlp_data import FORMAL, fingerprint
from .models import Predictor
from .pid_controller import Expert, HZ, LIMIT, common_pwm, mix

WEIGHTS = Path("checkpoints/phase3/best.pt")
RULES = dict(tail_frames=48, band_deg=1., continuous_rmse_deg=5.,
             min_z_m=MIN_Z, max_rpy_deg=MAX_RPY_DEG.tolist(),
             abort=["contact", "unsafe", "done"], error="actual_before_action - current_target")
HOLD = dict(id=-1, seed=43000, steps=4*HZ, kind="hold", initial_deg=[0]*3, command_deg=[0]*3)


class NeuralControl:
    def __init__(self, predictor, initial_state):
        self.net = predictor
        self.constants = Expert(initial_state).pid  # physical parameters and mixer only

    def act(self, state, target):
        start = perf_counter_ns()
        x = np.concatenate((state[7:10], state[13:16], target))
        t = perf_counter_ns()
        raw = self.net.raw(x)
        infer_us = (perf_counter_ns() - t) / 1000
        base = common_pwm(self.constants, state[7:10])
        u, pwm, clipped, rpm = mix(self.constants, base, raw)
        control_us = (perf_counter_ns() - start) / 1000
        return dict(x=x, infer_us=infer_us, control_us=control_us, base_pwm=base,
                    u_raw=raw, u=u, axis_clip=raw != u, pwm=pwm, motor_clip=clipped, rpm_cmd=rpm)


def reference(spec):
    if "command_deg" not in spec:
        return references(spec)
    targets = np.tile(np.deg2rad(spec["command_deg"]), (spec["steps"], 1))
    return np.deg2rad(spec["initial_deg"]), targets


def cases(mode, episode):
    if mode == "smoke":
        return [HOLD] + [dict(id=-i, seed=43000+i, steps=HZ, kind=k, initial_deg=s, command_deg=t)
                         for i, (k, s, t) in enumerate([
                             ("settle", [3, -3, 5], [0]*3), ("roll", [0]*3, [5, 0, 0]),
                             ("pitch", [0]*3, [0, -5, 0]), ("yaw", [0]*3, [0, 0, 8]),
                             ("combined", [0]*3, [4, -4, 6])], 2)]
    specs = json.loads((FORMAL / "episodes.json").read_text())
    ids = json.loads((FORMAL / "index/splits.json").read_text())["test"]
    tests = [specs[i] for i in ids] + [HOLD]
    if mode == "demo":
        return [next(s for s in tests if s["id"] == episode)]
    return tests


def stop_reason(log, steps):
    events = [key for key in RULES["abort"] if log[key].any()]
    if len(log["state"]) < steps:
        events.append("early")
    return ",".join(events)


def run(output, mode, controller, episode, gui, lstm_checkpoint=None):
    torch.set_num_threads(1)
    if controller == "lstm":
        from .lstm import DEFAULT, LSTMPredictor
        from .phase5_scenarios import History
        checkpoint = lstm_checkpoint or DEFAULT
        net = LSTMPredictor(checkpoint)
    else:
        checkpoint = WEIGHTS
        net = Predictor(checkpoint)
    digest = sha256(checkpoint)
    net.model.requires_grad_(False)
    data = json.loads((FORMAL / "config.json").read_text())
    if controller != "lstm" and (
            digest != json.loads(Path("results/phase3/train/summary.json").read_text())["checkpoint_sha256"]
            or net.config["best_epoch"] != 211 or net.width != 9):
        raise ValueError("Unexpected phase-3 checkpoint")
    if (net.config["data_sha256"] != fingerprint(FORMAL)
            or upstream_commit() != data["upstream"] or data["command_limit"] != LIMIT
            or data["physics_hz"] != HZ or data["control_hz"] != HZ or data["start_z_m"] != START_Z):
        raise ValueError("Incompatible phase-2 data, simulator or checkpoint")
    params = Expert(np.zeros(20)).pid
    for key, value in data["constants"].items():
        np.testing.assert_array_equal(getattr(params, key), value)
    specs = cases(mode, episode)
    controllers = {"smoke": ["mlp"], "formal": ["pid", "mlp"], "demo": [controller]}[mode]
    output.mkdir(parents=True)
    files = ["closed_loop", "flight", "models", "commands", "pid_controller"]
    if controller == "lstm":
        files.extend(["lstm", "phase5_scenarios"])
    write_json(output / "config.json", dict(mode=mode, gui=gui, controllers=controllers, cases=specs,
               rules=RULES, phase2=data, checkpoint=str(checkpoint), sha256=digest, epoch=net.config["best_epoch"],
               manifests=net.config["data_sha256"], threads=torch.get_num_threads(),
               code_sha256={k: sha256(Path(__file__).with_name(k+".py")) for k in files}))
    print(mode, controllers, "gui", gui, "checkpoint", digest, "rules", RULES)
    with (output / "runs.jsonl").open("x") as stream:
        for spec in specs:
            eid = spec["id"]
            for name in controllers:
                factory = Expert if name == "pid" else lambda s: NeuralControl(net, s)
                if name == "lstm":
                    factory = lambda s: NeuralControl(History(net), s)
                log = run_episode(eid, spec["seed"], *reference(spec), gui=gui, controller_factory=factory)
                path = output / f"{name}_{eid}.npz"
                with path.open("xb") as f:
                    np.savez_compressed(f, **log)
                row = dict(controller=name, id=eid, kind=spec["kind"], planned=spec["steps"],
                           actual=len(log["state"]), stop=stop_reason(log, spec["steps"]),
                           file=path.name, sha256=sha256(path))
                print(json.dumps(row), file=stream, flush=True)
                print(row, "final RPY (deg)", np.rad2deg(log["next_state"][-1, 7:10]), flush=True)
    if sha256(checkpoint) != digest:
        raise RuntimeError("Weight file changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "formal", "demo"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--controller", choices=("pid", "mlp", "lstm"), default="mlp")
    parser.add_argument("--lstm-checkpoint", type=Path)
    parser.add_argument("--episode", type=int, default=47, help="test ID or -1 for level hold")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    if (args.controller=="lstm" and args.mode!="demo") or (args.lstm_checkpoint and args.controller!="lstm"):
        parser.error("Use demo --controller lstm to select an LSTM checkpoint")
    if args.mode != "demo" and args.gui:
        parser.error("Use demo for GUI")
    run(**vars(args))
