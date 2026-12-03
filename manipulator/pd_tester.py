"""Python port of parat.m + pd_tester.m + result_plotter.m (the original PD baseline).

    python manipulator/pd_tester.py                       # simulate + plot
    python manipulator/pd_tester.py --compare manipulator/matlab/parat_reference.csv

--compare checks the trajectory against one exported from MATLAB by
matlab/export_reference.m and prints the largest difference per signal.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import robot

# controller parameters (parat.m)
KP = np.array([[8000.0, 0.0], [0.0, 5000.0]])
KD = np.array([[200.0, 0.0], [0.0, 100.0]])


def simulate():
    n, dt = robot.NO_OF_ITERATIONS, robot.STEP_TIME
    q, q_dot = robot.Q0.copy(), robot.Q_DOT0.copy()
    q_ref = robot.Q_REF.copy()
    q_ref_old = robot.Q_REF.copy()
    log = {k: np.zeros(n) for k in ('time', 'q1', 'q2', 'x', 'y', 'Fx', 'Fy', 'tau1', 'tau2')}
    for k in range(n):
        error = q_ref - q
        error_dot = (q_ref - q_ref_old) / dt - q_dot
        tau = KP @ error + KD @ error_dot
        q, q_dot, p_tool, F_E = robot.step(q, q_dot, tau, dt)
        # MATLAB logs q after the update, p_tool / F_E from before it
        log['time'][k] = k * dt
        log['q1'][k], log['q2'][k] = q
        log['x'][k], log['y'][k] = p_tool
        log['Fx'][k], log['Fy'][k] = F_E
        log['tau1'][k], log['tau2'][k] = tau
        q_ref_old = q_ref
    return log


def plot(log, out_dir):
    """Same two figures as result_plotter.m."""
    os.makedirs(out_dir, exist_ok=True)
    for name, (a, b) in {'pd_joints.png': ('q1', 'q2'), 'pd_forces.png': ('Fx', 'Fy')}.items():
        fig, axes = plt.subplots(2, 1, sharex=True)
        for ax, key in zip(axes, (a, b)):
            ax.plot(log['time'], log[key])
            ax.set_ylabel(key)
            ax.grid(True)
        axes[-1].set_xlabel('time [s]')
        fig.savefig(os.path.join(out_dir, name), dpi=120)
        plt.close(fig)


def compare(log, csv_path):
    ref = np.genfromtxt(csv_path, delimiter=',', names=True)
    worst = 0.0
    for key in ('time', 'q1', 'q2', 'x', 'y', 'Fx', 'Fy'):
        diff = np.max(np.abs(log[key] - ref[key]))
        worst = max(worst, diff)
        print(f'{key:>4}: max |python - matlab| = {diff:.3e}')
    return worst


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='manipulator/results/pd')
    p.add_argument('--compare', default=None, help='CSV from matlab/export_reference.m')
    args = p.parse_args()
    log = simulate()
    plot(log, args.out)
    print(f'final q = [{log["q1"][-1]:.6f} {log["q2"][-1]:.6f}]  (q_ref = {robot.Q_REF})')
    print(f'peak |tau| = [{np.abs(log["tau1"]).max():.1f} {np.abs(log["tau2"]).max():.1f}] Nm')
    if args.compare:
        compare(log, args.compare)
