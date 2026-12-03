"""Compare all trained runs (quad vs L1 reward, 3 seeds) with each other and with PD.

    python manipulator/compare_runs.py              # reads manipulator/runs/{quad,l1}/seed*

Every policy is run noise-free from the parat.m start for 4 s (training episodes were 2 s).
Writes into manipulator/results/ddpg/: summary.md, learning_curves.png, errors.png.
"""
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pd_tester                                  # noqa: E402
import robot                                      # noqa: E402
from env import TOLERANCE                         # noqa: E402
from evaluate import load_actor, rollout          # noqa: E402

RUNS, OUT = 'manipulator/runs', 'manipulator/results/ddpg'
REWARDS, SEEDS, HORIZON = ('quad', 'l1'), (0, 1, 2), 4.0
COLORS = ('#00a86b', '#0b0b0b', '#c92a62')
DT = robot.STEP_TIME


def window(log, t0, t1):
    """Mean |error| per joint (deg) and fraction of time in the band, between t0 and t1."""
    i0, i1 = int(round(t0 / DT)), int(round(t1 / DT))
    e = np.abs(np.stack([robot.Q_REF[0] - log['q1'][i0:i1], robot.Q_REF[1] - log['q2'][i0:i1]], 1))
    return np.degrees(e.mean(0)), np.all(e < TOLERANCE, axis=1).mean()


def stats(log):
    e2, in2 = window(log, 1.5, 2.0)      # end of a training-length episode
    e4, in4 = window(log, 3.5, 4.0)      # twice as long as training
    peak = max(np.abs(log['tau1']).max(), np.abs(log['tau2']).max())
    return {'e2': e2, 'in2': in2, 'e4': e4, 'in4': in4, 'peak': peak}


def pd_log(stop_time):
    """PD baseline over the same horizon (pd_tester.simulate is fixed to 2 s)."""
    q, qd = robot.Q0.copy(), robot.Q_DOT0.copy()
    n = int(round(stop_time / DT))
    log = {k: np.zeros(n) for k in ('q1', 'q2', 'tau1', 'tau2')}
    for k in range(n):
        tau = pd_tester.KP @ (robot.Q_REF - q) - pd_tester.KD @ qd
        q, qd, _, _ = robot.step(q, qd, tau)
        log['q1'][k], log['q2'][k] = q
        log['tau1'][k], log['tau2'][k] = tau
    log['time'] = np.arange(n) * DT
    return log


def curve(path):
    pts = []
    for line in open(path):
        m = re.search(r'^episode (\d+) .*\| eval .*final_err_deg ([\d.]+) ([\d.]+)', line)
        if m:
            pts.append((int(m[1]), (float(m[2]) + float(m[3])) / 2))
    return np.array(pts)


def fmt(s):
    return (f'{s["e2"][0]:.2f} / {s["e2"][1]:.2f} | {100 * s["in2"]:.0f}% | '
            f'{s["e4"][0]:.2f} / {s["e4"][1]:.2f} | {100 * s["in4"]:.0f}% | {s["peak"]:.1f}')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rows, logs = [], {}
    head = ('| run | weights | error q1 / q2 [deg], 1.5–2 s | in band, 1.5–2 s | '
            'error q1 / q2 [deg], 3.5–4 s | in band, 3.5–4 s | peak torque [Nm] |\n'
            '|---|---|---|---|---|---|---|')
    pd = pd_log(HORIZON)
    rows.append(f'| PD (parat.m) | – | {fmt(stats(pd))} |')
    for r in REWARDS:
        for s in SEEDS:
            run = os.path.join(RUNS, r, f'seed{s}')
            for last in (False, True):
                log = rollout(load_actor(run, last), HORIZON)
                logs[(r, s, last)] = log
                rows.append(f'| {r} seed {s} | {"last" if last else "best"} | {fmt(stats(log))} |')
    table = head + '\n' + '\n'.join(rows)
    note = (f'Noise-free rollouts from q = [0, 0] for {HORIZON:.0f} s (training episodes: 2 s). '
            f'Band = both joints within {TOLERANCE} rad ({np.degrees(TOLERANCE):.2f} deg). '
            '"best" = checkpoint with the best eval score during training, "last" = weights after episode 399.')
    with open(os.path.join(OUT, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(table + '\n\n' + note + '\n')
    print(table)

    # learning curves: mean joint error of the eval policy over training
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4))
    for ax, r in zip(axes, REWARDS):
        for s, c in zip(SEEDS, COLORS):
            pts = curve(os.path.join(RUNS, r, f'seed{s}', 'train.log'))
            ax.plot(pts[:, 0], pts[:, 1], color=c, lw=1.4, label=f'seed {s}')
        ax.axhline(np.degrees(TOLERANCE), color='grey', ls='--', lw=1, label='band 0.57°')
        ax.set_yscale('log')
        ax.set_title({'quad': 'reward −‖e‖²', 'l1': 'reward −(|e1| + |e2|)'}[r])
        ax.set_xlabel('episode')
        ax.grid(True, which='both', alpha=.3)
    axes[0].set_ylabel('eval: mean joint error, last 0.5 s [deg]')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'learning_curves.png'), dpi=120)
    plt.close(fig)

    # joint errors over time, best checkpoints vs PD (symlog: start and hold both visible)
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10, 6))
    for col, r in enumerate(REWARDS):
        for row, (k, ref) in enumerate((('q1', robot.Q_REF[0]), ('q2', robot.Q_REF[1]))):
            ax = axes[row, col]
            for s, c in zip(SEEDS, COLORS):
                log = logs[(r, s, False)]
                ax.plot(log['time'], np.degrees(ref - log[k]), color=c, lw=1.3, label=f'seed {s} (best)')
            ax.plot(pd['time'], np.degrees(ref - pd[k]), color='grey', ls='--', lw=1.3, label='PD')
            ax.axvline(2.0, color='grey', lw=.8, alpha=.5)
            ax.set_yscale('symlog', linthresh=1)
            ax.grid(True, alpha=.3)
            if col == 0:
                ax.set_ylabel(f'{k} error [deg]')
            if row == 0:
                ax.set_title({'quad': 'reward −‖e‖²', 'l1': 'reward −(|e1| + |e2|)'}[r])
    for ax in axes[1]:
        ax.set_xlabel('time [s]  (training episodes end at 2 s)')
    axes[1, 1].legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'errors.png'), dpi=120)
    plt.close(fig)
    print('plots ->', OUT)
