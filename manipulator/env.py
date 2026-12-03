"""Position-regulation task for the elbow manipulator, with the PD controller removed.

The DDPG agent outputs the joint torques directly. Physics runs at the MATLAB step
time (1 ms); the agent picks a new torque every FRAME_SKIP physics steps (10 ms) and
holds it in between (zero-order hold), so one 2 s episode = 200 decisions.
"""
import numpy as np

import robot

FRAME_SKIP = 10                       # physics steps per agent action -> 100 Hz control
MAX_TORQUE = np.array([60.0, 20.0])   # Nm. Gravity alone needs up to 39.7 / 7.8 Nm
                                      # (arm horizontal), and 14.0 / -3.3 Nm at q_ref.
TOLERANCE = 0.01                      # rad, "at target" band for logging (~0.57 deg)


class ElbowRegulationEnv:
    """Gym-style env: reset() -> obs, step(action in [-1, 1]^2) -> obs, reward, done, info."""

    obs_dim = 6
    act_dim = 2

    def __init__(self, q_ref=robot.Q_REF, stop_time=robot.STOP_TIME, init_noise=0.0,
                 w_vel=0.01, w_tau=0.001, reward='quad', seed=None):
        # reward='quad': -|e|^2, gradient vanishes near the target.
        # reward='l1':   -(|e1| + |e2|), same push per radian however close it is.
        assert reward in ('quad', 'l1')
        self.reward_kind = reward
        self.q_ref = np.asarray(q_ref, dtype=float)
        self.n_steps = int(round(stop_time / (robot.STEP_TIME * FRAME_SKIP)))
        self.init_noise = init_noise     # std of random start offset (rad); 0 = parat.m start
        self.w_vel, self.w_tau = w_vel, w_tau
        self.rng = np.random.default_rng(seed)
        self.trace = None                # set to a list to record every physics step

    def _obs(self):
        e = self.q_ref - self.q
        return np.concatenate([self.q, e, 0.2 * self.q_dot]).astype(np.float32)

    def reset(self):
        self.q = robot.Q0 + self.init_noise * self.rng.standard_normal(2)
        self.q_dot = robot.Q_DOT0.copy()
        self.t = 0
        return self._obs()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0)
        tau = action * MAX_TORQUE
        for _ in range(FRAME_SKIP):
            self.q, self.q_dot, p_tool, F_E = robot.step(self.q, self.q_dot, tau)
            if self.trace is not None:           # 1 ms log, same signals as pd_tester
                self.trace.append((*self.q, *p_tool, *F_E, *tau))
        self.t += 1
        e = self.q_ref - self.q
        err_cost = np.abs(e).sum() if self.reward_kind == 'l1' else e @ e
        reward = -float(err_cost + self.w_vel * self.q_dot @ self.q_dot
                        + self.w_tau * action @ action)
        done = self.t >= self.n_steps     # time limit only (never a true terminal state)
        info = {'tau': tau, 'error': e, 'p_tool': p_tool, 'F_E': F_E,
                'at_target': bool(np.all(np.abs(e) < TOLERANCE))}
        return self._obs(), reward, done, info
