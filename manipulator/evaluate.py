"""Run a trained DDPG policy on the parat.m scenario and compare it with the PD baseline.

    python manipulator/evaluate.py manipulator/runs/seed0            # best checkpoint
    python manipulator/evaluate.py manipulator/runs/seed0 --last     # final weights
    python manipulator/evaluate.py manipulator/runs/seed0 --time 5   # hold for longer

Writes eval_joints.png, eval_torques.png, eval_forces.png and eval_summary.txt into
the run directory. Start is q = [0, 0], q_dot = 0, no exploration noise.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddpg_torch import ActorNetwork   # noqa: E402
import pd_tester                      # noqa: E402
import robot                          # noqa: E402
from env import ElbowRegulationEnv, TOLERANCE   # noqa: E402

KEYS = ('q1', 'q2', 'x', 'y', 'Fx', 'Fy', 'tau1', 'tau2')


def load_actor(run_dir, last=False):
    actor = ActorNetwork(1e-4, (ElbowRegulationEnv.obs_dim,), 400, 300,
                         n_actions=ElbowRegulationEnv.act_dim, name='Actor',
                         chkpt_dir=os.path.join(run_dir, 'ckpt'))
    path = os.path.join(run_dir, 'last', 'actor.pt') if last else actor.checkpoint_file
    actor.load_state_dict(T.load(path, map_location='cpu'))
    actor.eval()
    return actor


def rollout(actor, stop_time):
    env = ElbowRegulationEnv(stop_time=stop_time)
    env.trace = []
    obs, done = env.reset(), False
    with T.no_grad():
        while not done:
            act = actor(T.tensor(obs, dtype=T.float)).numpy()
            obs, _, done, _ = env.step(act)
    tr = np.array(env.trace)
    log = {k: tr[:, i] for i, k in enumerate(KEYS)}
    log['time'] = np.arange(len(tr)) * robot.STEP_TIME
    return log


def metrics(log):
    err = np.abs(np.stack([robot.Q_REF[0] - log['q1'], robot.Q_REF[1] - log['q2']], 1))
    inside = np.all(err < TOLERANCE, axis=1)
    # settling time: first instant after which the error never leaves the band
    outside = np.where(~inside)[0]
    if len(outside) == 0:
        settle = 0.0
    elif outside[-1] == len(inside) - 1:
        settle = None
    else:
        settle = log['time'][outside[-1] + 1]
    return {
        'final_err_rad': err[-1],
        'mean_err_last_0.5s_rad': err[-500:].mean(axis=0),
        'settling_time_s': settle,
        'peak_abs_tau_Nm': np.array([np.abs(log['tau1']).max(), np.abs(log['tau2']).max()]),
        'final_tau_Nm': np.array([log['tau1'][-1], log['tau2'][-1]]),
        'peak_overshoot_rad': np.array([max(0, log['q1'].max() - robot.Q_REF[0]),
                                        max(0, log['q2'].max() - robot.Q_REF[1])]),
    }


def fmt(m):
    out = []
    for k, v in m.items():
        if v is None:
            out.append(f'  {k:<24} not settled (band {TOLERANCE} rad)')
        elif np.ndim(v):
            out.append(f'  {k:<24} [{v[0]:.5f}, {v[1]:.5f}]')
        else:
            out.append(f'  {k:<24} {v:.3f}')
    return '\n'.join(out)


def plot(ddpg, pd, out_dir):
    ref = robot.Q_REF
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
    for ax, k, r in zip(axes, ('q1', 'q2'), ref):
        ax.plot(ddpg['time'], ddpg[k], label='DDPG')
        ax.plot(pd['time'], pd[k], '--', label='PD (parat.m)', alpha=0.7)
        ax.axhline(r, color='k', lw=0.8, ls=':', label='q_ref')
        ax.set_ylabel(f'{k} [rad]')
        ax.grid(True)
    axes[0].legend()
    axes[-1].set_xlabel('time [s]')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'eval_joints.png'), dpi=120)
    plt.close(fig)

    g_ref = robot.g_computation(ref)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
    for ax, k, g in zip(axes, ('tau1', 'tau2'), g_ref):
        ax.plot(ddpg['time'], ddpg[k], label='DDPG')
        ax.axhline(g, color='k', lw=0.8, ls=':', label='gravity torque at q_ref')
        ax.set_ylabel(f'{k} [Nm]')
        ax.grid(True)
    axes[0].legend()
    axes[-1].set_xlabel('time [s]')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'eval_torques.png'), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, sharex=True)      # result_plotter.m figure 2
    for ax, k in zip(axes, ('Fx', 'Fy')):
        ax.plot(ddpg['time'], ddpg[k])
        ax.set_ylabel(k)
        ax.grid(True)
    axes[-1].set_xlabel('time [s]')
    fig.savefig(os.path.join(out_dir, 'eval_forces.png'), dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run_dir')
    p.add_argument('--last', action='store_true', help='use final weights, not best eval')
    p.add_argument('--time', type=float, default=robot.STOP_TIME)
    args = p.parse_args()

    ddpg = rollout(load_actor(args.run_dir, args.last), args.time)
    pd = pd_tester.simulate()
    plot(ddpg, pd, args.run_dir)
    text = (f'checkpoint: {"last" if args.last else "best eval"}, {args.time} s from q=[0,0]\n'
            f'DDPG:\n{fmt(metrics(ddpg))}\nPD (parat.m, 2 s):\n{fmt(metrics(pd))}\n'
            f'gravity torque at q_ref: {robot.g_computation(robot.Q_REF)} Nm\n')
    print(text)
    with open(os.path.join(args.run_dir, 'eval_summary.txt'), 'w') as f:
        f.write(text)
