"""Phase 1. Verify imports, CPU autograd and the installed CtrlAviary API."""

import platform
import sys
from importlib import import_module
from importlib.metadata import version


def check_cpu():
    import torch

    x = torch.tensor([1., -2., 3.], device="cpu", requires_grad=True)
    y = x.square().sum()
    y.backward()
    if torch.version.cuda is not None or y.device.type != "cpu":
        raise RuntimeError("Expected a CPU build and CPU execution")
    if x.grad is None or not torch.isfinite(y) or not torch.isfinite(x.grad).all():
        raise RuntimeError("Missing gradient or non-finite result")
    torch.testing.assert_close(y, torch.tensor(14.))
    torch.testing.assert_close(x.grad, 2 * x.detach())
    print(f"torch device={y.device} cuda_build={torch.version.cuda} "
          f"sum(x**2)={y.item()} grad={x.grad.tolist()}")


def check_state():
    import numpy as np
    import pybullet as p
    from scipy.spatial.transform import Rotation
    from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
    from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary

    # Non-aligned pose distinguishes world angular velocity from body rates.
    rpy = np.array([[0.2, -0.3, 0.7]])
    env = CtrlAviary(initial_rpys=rpy, pyb_freq=240, ctrl_freq=240, gui=False)
    try:
        pid = DSLPIDControl(drone_model=env.DRONE_MODEL)
        initial, _ = env.reset(seed=0)
        print(f"model={env.DRONE_MODEL.value} obs={env.observation_space.shape} "
              f"action={env.action_space.shape} Box={env.observation_space.dtype} "
              f"returned={initial.dtype} MAX_RPM={env.MAX_RPM:.6f} "
              f"HOVER_RPM={env.HOVER_RPM:.6f}")
        limits = np.array([pid.MIN_PWM, pid.MAX_PWM])
        print("PID RPM bounds:", pid.PWM2RPM_SCALE * limits + pid.PWM2RPM_CONST)
        np.testing.assert_equal(initial.shape, (1, 20))
        np.testing.assert_equal(env.action_space.shape, (1, 4))
        np.testing.assert_allclose(initial[:, 7:10], rpy, atol=1e-10)
        before = Rotation.from_quat(initial[0, 3:7])
        np.testing.assert_allclose(before.as_matrix(),
                                   Rotation.from_euler("xyz", rpy[0]).as_matrix(), atol=1e-10)
        p.resetBaseVelocity(int(env.getDroneIds()[0]), angularVelocity=[1., 0.4, -0.2],
                            physicsClientId=env.getPyBulletClient())
        obs, _, terminated, truncated, _ = env.step(np.zeros((1, 4)))
        after = Rotation.from_quat(obs[0, 3:7])
        world = (after * before.inv()).as_rotvec() / env.CTRL_TIMESTEP
        body = (before.inv() * after).as_rotvec() / env.CTRL_TIMESTEP
        omega = obs[0, 13:16]
        print(f"omega={omega} world_delta/dt={world} body_delta/dt={body}")
        np.testing.assert_allclose(omega, world, atol=1e-6, rtol=0)
        if np.allclose(omega, body) or terminated or truncated or not np.isfinite(obs).all():
            raise RuntimeError("Unexpected step result or inconclusive frame check")
        reset_obs, _ = env.reset(seed=0)
        np.testing.assert_allclose(reset_obs, initial, atol=1e-10)
        np.testing.assert_equal(env.step_counter, 0)
    finally:
        env.close()


if __name__ == "__main__":
    print(platform.freedesktop_os_release()["PRETTY_NAME"], platform.machine())
    print(sys.executable, sys.version, "prefix=", sys.prefix)
    for name in ("pybullet", "gym_pybullet_drones", "torch", "numpy", "matplotlib",
                 "scipy", "gymnasium", "transforms3d", "control", "PIL", "stable_baselines3"):
        module = import_module(name)
        print(name, version("pillow" if name == "PIL" else name), module.__file__)
    check_cpu()
    check_state()
    print("PASS imports, CPU autograd, reset, step, frames, close")
