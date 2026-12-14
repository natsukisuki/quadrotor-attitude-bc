"""Phase 2 excitation. Store all realised parameters in degrees, simulation in radians."""
import numpy as np
from .pid_controller import HZ

KINDS = ("settle", "single", "multi", "sine", "random")
STEPS = dict(settle=300, single=720, multi=720, sine=960, random=960)
MAX_DEG = np.array([14., 14., 26.])


def design(kind, index, seed):
    rng = np.random.default_rng(seed)
    axis = index % 3
    initial = rng.uniform(-2., 2., 3)
    spec = dict(kind=kind, seed=seed, steps=STEPS[kind])
    if kind == "settle":
        initial = rng.uniform(.2, 1., 3) * [18, 18, 32] * rng.choice([-1, 1], 3)
    elif kind in ("single", "multi"):
        values = rng.uniform(.2, 1., (3, 3)) * MAX_DEG
        values *= rng.choice([-1, 1], 3) * np.array([[1], [-1], [1]])
        if kind == "single":
            values[:, np.arange(3) != axis] = 0.
            initial[:] = 0.
            spec["axis"] = axis
        spec["levels_deg"] = np.vstack([values, np.zeros(3)]).tolist()
    elif kind == "sine":
        spec.update(amplitude_deg=(rng.uniform(.25, .9, 3) * MAX_DEG).tolist(),
                    hz=rng.uniform(.25, 1.15, 3).tolist(),
                    phase_rad=rng.uniform(-np.pi, np.pi, 3).tolist())
    elif kind == "random":
        # Randomly spaced, linearly connected knots with a final recovery.
        knots = [0]
        while knots[-1] < 800:
            knots.append(knots[-1] + int(rng.integers(36, 121)))
        points = rng.uniform(-MAX_DEG, MAX_DEG, (len(knots), 3))
        points[-1] = 0.
        spec.update(knots=knots, levels_deg=points.tolist())
    spec["initial_deg"] = initial.tolist()
    return spec


def references(spec):
    k = np.arange(spec["steps"])
    kind = spec["kind"]
    if kind == "settle":
        angles = np.zeros((len(k), 3))
    elif kind in ("single", "multi"):
        angles = np.repeat(spec["levels_deg"], len(k) // 4, axis=0)
    elif kind == "sine":
        arg = 2*np.pi*k[:, None]/HZ * spec["hz"] + spec["phase_rad"]
        angles = spec["amplitude_deg"] * np.sin(arg)
    elif kind == "random":
        angles = np.column_stack([np.interp(k, spec["knots"], y)
                                  for y in np.asarray(spec["levels_deg"]).T])
    else:
        raise ValueError(kind)
    return np.deg2rad(spec["initial_deg"]), np.deg2rad(angles)
