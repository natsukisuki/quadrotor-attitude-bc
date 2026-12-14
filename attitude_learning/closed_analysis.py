"""Additional paired diagnostics computed after the runs, with no action feedback."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .closed_metrics import AXES, NAMES, error, read, rmse
from .collect_data import write_json
from .pid_controller import HZ


def analyze(root):
    src, out = root/"formal", root/"metrics"
    cases = {s["id"]: s for s in json.loads((src/"config.json").read_text())["cases"]}
    with (out/"segments.csv").open() as f:
        segments = list(csv.DictReader(f))
    with (out/"paired.csv").open() as f:
        pairs = list(csv.DictReader(f))
    if any(int(r["common_frames"]) != cases[int(r["id"])]["steps"] for r in pairs):
        raise ValueError("This supplementary analysis requires complete pairs")
    results = {}
    for name in NAMES:
        res = {}
        for kind in ("settle", "single", "multi"):
            rows = [r for r in segments if r["kind"] == kind and r["controller"] == name]
            overshoot = [float(r["overshoot_"+a]) for r in rows for a in AXES if r["overshoot_"+a]]
            times = [float(r["settling_s"]) for r in rows if r["settling_s"]]
            res[kind] = dict(n=len(rows), settled=len(times), mean_s=np.mean(times), max_s=max(times),
                             tail_mae=np.mean([float(r["tail_mae"]) for r in rows]),
                             tail_max=max(float(r["tail_max"]) for r in rows),
                             mean_overshoot=np.mean(overshoot), max_overshoot=max(overshoot))
        # Independent sinusoidal fits after 0.5 s, using the prescribed frequencies.
        d = read(src, name, 168)
        t = d["time_s"][HZ//2:]
        fit = {}
        for k, a in enumerate(AXES):
            hz = cases[168]["hz"][k]
            phase = 2*np.pi*hz*t+cases[168]["phase_rad"][k]
            y = np.rad2deg(d["state"][HZ//2:,7+k])
            design = np.c_[np.sin(phase), np.cos(phase), np.ones(len(t))]
            s, c, _ = np.linalg.lstsq(design, y, rcond=None)[0]
            fit[a] = dict(hz=hz, reference_deg=cases[168]["amplitude_deg"][k],
                          fitted_deg=np.hypot(s,c), phase_delay_ms=-1000*np.arctan2(c,s)/(2*np.pi*hz))
        res["sine168"] = fit
        d = read(src, name, 194)
        res["random194"] = dict(initial_target_deg=np.rad2deg(d["target"][0]).tolist(),
                                initial_actual_deg=np.rad2deg(d["state"][0,7:10]).tolist(),
                                first_u=d["u"][0].tolist(), tail_max_deg=abs(error(d)[-48:]).max())
        results[name] = res
    gap = []
    for r in pairs:
        eid = int(r["id"])
        pid, mlp = [read(src, name, eid) for name in NAMES]
        delta = error(mlp)-error(pid)
        if eid == 194:
            p = abs(delta[:,1])
            peak = int(np.argmax(p[:HZ//2]))
            results["pitch194"] = dict(peak_first_half_second=p[peak], peak_step=peak,
                                      gap_at_100ms=p[24], gap_at_200ms=p[48], gap_at_500ms=p[120],
                                      first_below_005_after_peak=int(np.flatnonzero(p[peak:]<.05)[0]+peak))
        if r["kind"] == "multi":
            gap.extend(np.split(delta, 4))
    gap = np.array(gap)
    offline = np.array([float(r["offline_rmse_pwm"]) for r in pairs])
    excess = np.array([float(r["mlp_rmse"])-float(r["pid_rmse"]) for r in pairs])
    results["multi"] = dict(gap_first100_rmse=rmse(gap[:,:24]), gap_tail200_rmse=rmse(gap[:,-48:]),
                            peak_gap=abs(gap).max(), gap_by_segment=[rmse(gap[j::4]) for j in range(4)])
    results["pairs"] = dict(offline_vs_gap_pearson=np.corrcoef(offline,[float(r["gap_rmse"]) for r in pairs])[0,1],
                            offline_vs_excess_pearson=np.corrcoef(offline,excess)[0,1],
                            min_excess=excess.min(), max_excess=excess.max(), mlp_higher=int((excess>0).sum()))
    write_json(out/"analysis.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
