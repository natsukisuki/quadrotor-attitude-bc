"""Auxiliary rate feedback for the noise experiment and the common flight interface."""
import numpy as np
from .closed_loop import NeuralControl, reference
from .flight import run_episode, MAX_RPY_DEG
from .phase5_scenarios import Scenario, History, TimedExpert
from .pid_controller import DT


def world_to_rpy_rates(rpy, w):
    """Invert the world angular velocity Jacobian for Rz(yaw) Ry(pitch) Rx(roll)."""
    _, pitch, yaw = rpy
    if abs(np.cos(pitch)) < 1e-6:
        raise ValueError("Euler singularity")
    roll_rate = (np.cos(yaw)*w[0]+np.sin(yaw)*w[1])/np.cos(pitch)
    pitch_rate = -np.sin(yaw)*w[0]+np.cos(yaw)*w[1]
    return np.array([roll_rate, pitch_rate, w[2]+np.sin(pitch)*roll_rate])


class RateExpert(TimedExpert):
    """Supply the desired derivative via the official difference operand, without changing gains."""
    def act(self,state,target):
        rates = world_to_rpy_rates(state[7:10],state[13:16])
        self.pid.last_rpy = state[7:10] - DT*rates
        return dict(**super().act(state,target), measured_rpy_rates=rates)


def simulate(spec,net=None,rate=False):
    if rate and (net is not None or spec["suite"]!="noise"):
        raise ValueError("Rate comparator is for noise only")
    scenario = Scenario(spec)
    def factory(s):
        if net is None:
            return RateExpert(s) if rate else TimedExpert(s)
        return NeuralControl(net if net.width==9 else History(net),s)
    limits = np.array([75.,75.,np.inf]) if spec["suite"]=="relaxed" else MAX_RPY_DEG
    d=run_episode(spec["id"],spec["seed"],*reference(spec),controller_factory=factory,
                  scenario=scenario,max_rpy_deg=limits)
    return d, scenario.physical
