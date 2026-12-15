"""Causal online input and reproducible, simulation-only changes to CF2X."""
from collections import deque
from time import perf_counter_ns

import numpy as np
import pybullet as p

from .closed_loop import NeuralControl, reference
from .flight import run_episode
from .mlp_data import offsets
from .pid_controller import Expert


class History:
    """One instance per reset. Predictor.raw expects an already flattened complete input."""
    def __init__(self, net):
        length = net.config["model"]["history_len"]
        sampling = net.config.get("sampling", {})
        if length > 1 and sampling.get("padding") != "first":
            raise ValueError("Expected a padded phase-5 checkpoint")
        self.net = net
        self.lags = offsets(length, sampling.get("stride", 1)).tolist()
        self.cache = deque(maxlen=self.lags[0]+1)

    def push(self, x):
        self.cache.appendleft(x)
        return np.concatenate([self.cache[min(k, len(self.cache)-1)] for k in self.lags])

    def raw(self, x):
        return self.net.raw(self.push(x))


class TimedExpert(Expert):
    def act(self, state, target):
        start = perf_counter_ns()
        action = super().act(state, target)
        action["control_us"] = (perf_counter_ns()-start)/1000
        return action


class Scenario:
    def __init__(self, spec):
        self.spec = spec
        self.noise = None
        if "noise" in spec:
            deg, rate = spec["noise"]
            scale = [np.deg2rad(deg)]*3 + [rate]*3
            self.noise = np.random.default_rng(spec["noise_seed"]).normal(size=(spec["steps"],6))*scale

    def setup(self, client, drone):
        self.client, self.drone = client, drone
        def properties():
            return p.getDynamicsInfo(drone, -1, physicsClientId=client)
        mass, _, inertia = properties()[:3]
        scale = self.spec.get("inertia", 1.)
        expected = scale*np.array(inertia)
        if scale != 1:
            p.changeDynamics(drone, -1, localInertiaDiagonal=expected.tolist(), physicsClientId=client)
        current = properties()
        np.testing.assert_allclose(current[2], expected, rtol=1e-10, atol=0.)
        if current[0] != mass:
            raise RuntimeError("Unexpected change of mass")
        self.physical = dict(mass=mass, nominal_inertia=inertia, actual_inertia=current[2])

    def observe(self, state, step):
        if self.noise is None:
            return state
        measured = state.copy()
        measured[7:10] += self.noise[step,:3]
        measured[13:16] += self.noise[step,3:]
        measured[3:7] = p.getQuaternionFromEuler(measured[7:10])
        return measured

    def before_step(self, step, feedback):
        extra = {}
        if self.noise is not None:
            extra["measurement"] = np.r_[feedback[7:10], feedback[13:16]]
        if "pulse" in self.spec:
            begin, end, torque = self.spec["pulse"]
            active = begin <= step < end
            extra["torque_nm"] = torque if active else [0.]*3
            if active:
                p.applyExternalTorque(self.drone, -1, torque, p.WORLD_FRAME, physicsClientId=self.client)
        return extra


def simulate(spec, net):
    scenario = Scenario(spec)

    def factory(initial):
        if net is None:
            return TimedExpert(initial)
        return NeuralControl(net if net.width == 9 else History(net), initial)

    log = run_episode(spec["id"], spec["seed"], *reference(spec),
                      controller_factory=factory, scenario=scenario)
    return log, scenario.physical
