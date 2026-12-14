"""Adapter for learnsyslab/gym-pybullet-drones e712698 (MIT, Jacopo Panerati).
The unmodified official attitude method produces the RPM submitted to the simulator.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel

HZ = 240
DT = 1.0 / HZ
LIMIT = 3200.
MIN_VERTICAL = 0.7


def common_pwm(model, rpy):
    """Equal hover thrust corrected for current tilt. No position feedback."""
    vertical = max(MIN_VERTICAL, np.cos(rpy[0]) * np.cos(rpy[1]))
    hover = np.sqrt(model.GRAVITY / (4 * model.KF * vertical))
    return (hover - model.PWM2RPM_CONST) / model.PWM2RPM_SCALE


def mix(model, base_pwm, command):
    """Shared execution path for a three-channel PWM-domain command."""
    u = np.clip(command, -LIMIT, LIMIT)
    candidate = base_pwm + model.MIXER_MATRIX @ u
    pwm = np.clip(candidate, model.MIN_PWM, model.MAX_PWM)
    return u, pwm, candidate != pwm, model.PWM2RPM_SCALE * pwm + model.PWM2RPM_CONST


class Expert:
    def __init__(self, initial_state):
        self.pid = DSLPIDControl(drone_model=DroneModel.CF2X)
        # All episodes start at rest. Avoid a fictitious first derivative from zero.
        self.pid.last_rpy = initial_state[7:10].copy()

    def act(self, state, target):
        m = self.pid
        prev = m.last_rpy.copy()
        integral = m.integral_rpy_e.copy()
        base = common_pwm(m, state[7:10])
        rates = np.zeros(3)
        desired = Rotation.from_euler("xyz", target)
        rpm = m._dslPIDAttitudeControl(DT, base, state[3:7], desired.as_euler("XYZ"), rates)

        # The upstream return value omits the label. Reconstruct diagnostics only,
        # using its updated integral and the pre-call history. Never invert clipped RPM.
        relative = desired.as_matrix().T @ Rotation.from_quat(state[3:7]).as_matrix()
        skew = relative - relative.T
        error = skew[[2, 0, 1], [1, 2, 0]]
        raw = (-m.P_COEFF_TOR * error + m.D_COEFF_TOR * (rates - (state[7:10] - prev) / DT)
               + m.I_COEFF_TOR * m.integral_rpy_e)
        u, pwm, clipped, check = mix(m, base, raw)
        delta = float(np.max(np.abs(check - rpm)))
        if not np.isfinite(delta) or delta > 1e-7:
            raise RuntimeError(f"Official RPM mismatch: {delta}")
        return dict(last_rpy=prev, integral_before=integral, integral_after=m.integral_rpy_e.copy(),
                    target_rates=rates, base_pwm=base, u_raw=raw, u=u, axis_clip=u != raw,
                    pwm=pwm, motor_clip=clipped, rpm_cmd=rpm, rpm_check_error=delta)
