"""One physical step per sample, same simulation for GUI and DIRECT."""
import time
import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from .pid_controller import DT, HZ, Expert

START_Z = 2.0
MAX_RPY_DEG = np.array([45., 45., 90.])
MIN_Z = 0.2


def run_episode(episode_id, seed, initial, targets, gui=False, *, controller_factory=Expert, scenario=None,
                max_rpy_deg=MAX_RPY_DEG):
    env = CtrlAviary(drone_model=DroneModel.CF2X, physics=Physics.PYB,
                     initial_xyzs=np.array([[0., 0., START_Z]]), initial_rpys=initial[None],
                     pyb_freq=HZ, ctrl_freq=HZ, gui=gui, user_debug_gui=False)
    records = []
    try:
        state = env.reset(seed=seed)[0][0]
        client, drone = env.getPyBulletClient(), int(env.getDroneIds()[0])
        if scenario is not None:
            scenario.setup(client, drone)
        controller = controller_factory(state if scenario is None else scenario.observe(state, 0))
        start = time.monotonic()
        for step, target in enumerate(targets):
            feedback = state if scenario is None else scenario.observe(state, step)
            action = controller.act(feedback, target)
            if scenario is not None:
                action.update(scenario.before_step(step, feedback))
            if not np.isfinite(action["rpm_cmd"]).all():
                raise FloatingPointError(f"Invalid RPM at step {step}")
            obs, _, term, trunc, _ = env.step(action["rpm_cmd"][None])
            nxt = obs[0]
            contact = bool(p.getContactPoints(bodyA=drone, physicsClientId=client))
            unsafe = (not np.isfinite(nxt).all() or nxt[2] < MIN_Z
                      or np.any(np.abs(np.rad2deg(nxt[7:10])) > max_rpy_deg))
            records.append(dict(episode_id=episode_id, step=step, time_s=step * DT, dt=DT,
                                state=state, target=target, next_state=nxt, **action,
                                rpm=nxt[16:20], env_clip=nxt[16:20] != action["rpm_cmd"],
                                contact=contact, unsafe=bool(unsafe), done=term or trunc))
            if contact or unsafe or term or trunc:
                break
            state = nxt
            if gui:
                if step % 4 == 0:
                    p.resetDebugVisualizerCamera(.52, 35, -24, state[:3], physicsClientId=client)
                time.sleep(max(0., start + (step + 1) * DT - time.monotonic()))
        if env.step_counter != len(records):
            raise RuntimeError("Physics count mismatch")
        return {key: np.asarray([r[key] for r in records]) for key in records[0]}
    finally:
        env.close()
