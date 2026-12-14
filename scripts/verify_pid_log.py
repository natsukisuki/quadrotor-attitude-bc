"""Check one single-CF2X official pid.py output folder and its console log."""

import argparse
import re
from pathlib import Path

import numpy as np


def verify(folder, seconds, control_hz, physics_hz):
    if physics_hz % control_hz:
        raise ValueError("Expected an integer number of substeps")
    steps = seconds * control_hz
    log = (folder / "run.log").read_text()
    counters = [int(n) for n in re.findall(r"BaseAviary\.render\(\).*? it (\d+)", log)]
    np.testing.assert_array_equal(counters, np.arange(1, steps + 1) * (physics_hz // control_hz))
    if "exit_code=0" not in log.splitlines():
        raise RuntimeError("Missing successful process exit")
    # Logger.save uses np.savez with a .npy filename. Expect one run per folder.
    path, = folder.glob("save-flight-*.npy")
    with np.load(path, allow_pickle=False) as data:
        t, s, ref = (data[k] for k in ("timestamps", "states", "controls"))
    for array, shape in ((t, (1, steps)), (s, (1, 16, steps)), (ref, (1, 12, steps))):
        np.testing.assert_equal(array.shape, shape)
        if not np.isfinite(array).all():
            raise ValueError("Non-finite flight log")
    np.testing.assert_allclose(t[0], np.arange(steps) / control_hz)
    rpm = s[0, 12:16]
    np.testing.assert_equal(rpm[:, 0], np.zeros(4))
    active = rpm[:, 1:]
    if active.min() <= 0 or np.ptp(active) == 0 or np.ptp(s[0, 0]) == 0:
        raise ValueError("Expected positive, changing RPM and motion along X")
    print(path)
    print(f"control_steps={steps} physics_steps={counters[-1]} simulated_s={seconds} "
          f"logger_time_s=[{t.min():.6f}, {t.max():.6f}]")
    print(f"finite timestamps={t.shape} states={s.shape} controls(reference)={ref.shape}")
    print("first_xyz_m=", s[0, :3, 0], "last_xyz_m=", s[0, :3, -1])
    print(f"initial_rpm={rpm[:, 0]} subsequent_rpm=[{active.min():.6f}, {active.max():.6f}]")
    print("PASS official PID output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seconds", type=int, default=3)
    parser.add_argument("--control-hz", type=int, default=48)
    parser.add_argument("--physics-hz", type=int, default=240)
    args = parser.parse_args()
    verify(args.folder, args.seconds, args.control_hz, args.physics_hz)
