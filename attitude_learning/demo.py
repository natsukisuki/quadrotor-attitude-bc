"""Three single-axis commands, combined attitude and returns to level."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from .flight import run_episode
from .pid_controller import HZ, DT

SEGMENTS = np.array([[0, 0, 0], [10, 0, 0], [0, 0, 0], [0, -9, 0],
                     [0, 0, 0], [0, 0, 18], [0, 0, 0], [-8, 7, -14], [0, 0, 0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    targets = np.repeat(np.deg2rad(SEGMENTS), HZ, axis=0)
    log = run_episode(0, 0, np.zeros(3), targets, args.gui)
    np.savez_compressed(args.out / "flight.npz", **log)
    measured = np.rad2deg(log["next_state"][:, 7:10])
    ref = np.rad2deg(log["target"])
    t = log["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True, layout="constrained")
    for j, ax in enumerate(axes):
        ax.step(t, ref[:, j], where="post", ls="--", color="#bb4b19", label="Command")
        ax.plot(t + DT, measured[:, j], color="#006595", label="Official PID")
        ax.set_ylabel(["Roll", "Pitch", "Yaw"][j] + " (deg)")
        ax.grid(alpha=.22)
    axes[0].legend(ncol=2)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.suptitle("CF2X  /  Independent attitude commands  /  " + ("GUI" if args.gui else "DIRECT"))
    fig.savefig(args.out / "response.png", dpi=150)
    plt.close(fig)
    print(f"gui={args.gui} steps={len(t)} dt={DT} z_min={log['next_state'][:,2].min():.6f} "
          f"rpm_error_max={log['rpm_check_error'].max():.3g}")
    if len(t) != len(targets) or any(log[k].any() for k in ('contact', 'unsafe', 'done')):
        raise RuntimeError("Incomplete or abnormal demo")
    tail = np.abs(measured - ref).reshape(-1, HZ, 3)[:, -HZ//5:]
    for i, command in enumerate(SEGMENTS):
        print(i+1, "target_deg", command, "end_deg", measured[(i+1)*HZ-1].round(4),
              "last_200ms_max_abs_error_deg", round(tail[i].max(), 5))
    if not np.isfinite(tail).all() or tail.max() > 1.0:
        raise RuntimeError("Tracking error above one degree")
    print("PASS all segments including recovery")


if __name__ == "__main__":
    main()
