# Stage 2: planar elbow manipulator, position regulation with DDPG

Task: port the MATLAB elbow-manipulator simulation (`matlab/`, entry point `parat.m`)
to Python, remove the PD controller, and get position regulation with DDPG instead.

## Files

| File | What it is |
|---|---|
| `matlab/*.m` | The original MATLAB files, unchanged (`.m.txt` renamed to `.m`). |
| `matlab/export_reference.m` | Runs `parat` unchanged and saves its trajectory to `parat_reference.csv`. |
| `robot.py` | Python port of the model: `D`, `C`, `g`, `J`, forward/inverse kinematics, wall force, and one `pd_tester.m` integration step. Parameters are copied from `parat.m`. |
| `pd_tester.py` | Python port of `parat.m` + `pd_tester.m` + `result_plotter.m` (the PD baseline), with a `--compare` check against the MATLAB CSV. |
| `env.py` | Regulation task with **no PD controller**: the agent's action is the joint torque. |
| `train_ddpg.py` | DDPG training. Reuses `Agent` from `../ddpg_torch.py` (the pendulum project) with 2 actions. |
| `evaluate.py` | Runs a trained policy from the `parat.m` start and compares it with PD (plots + metrics). |
| `compare_runs.py` | Evaluates every run (best and last weights, 4 s) against PD; writes `results/ddpg/`. |
| `live_view.py` | Pygame window: the policy in real time next to a PD ghost, with torque vs gravity bars; SPACE pushes the arm. |
| `explainer.html` | Turkish walkthrough of this stage, with an interactive arm that replays the PD and DDPG runs. |

## 1. The port matches MATLAB

```bash
cd manipulator/matlab && matlab -batch export_reference && cd ../..
python manipulator/pd_tester.py --compare manipulator/matlab/parat_reference.csv
```

Running both with the PD controller gives the same trajectory down to floating-point rounding:

```
time: max |python - matlab| = 2.220e-16
  q1: max |python - matlab| = 5.107e-15
  q2: max |python - matlab| = 4.885e-15
   x: max |python - matlab| = 5.412e-16
   y: max |python - matlab| = 5.551e-16
  Fx: max |python - matlab| = 0.000e+00
  Fy: max |python - matlab| = 0.000e+00
```

The integration is the same semi-implicit Euler as `pd_tester.m`, at the same 1 ms step,
with the same 2 s run, start (`q = [0, 0]`), and reference (`q_ref = [1, 1]` rad).

Two things worth knowing about the model as given:
- **The wall is never touched.** The arm's reach is `l1 + l2 = 0.9 m` and the wall is at
  `x_wall = 1 m`, so `F_E` is always zero (both in MATLAB and in Python). The wall code is
  ported anyway so the model is complete.
- **PD has a small steady-state error from gravity**: `e1 ≈ g1(q_ref)/Kp1 = 13.96/8000 ≈ 0.0017 rad`.
  It also commands very large torques at the start (peak ≈ 9870 Nm on joint 1).

## 2. DDPG setup (PD removed)

| | |
|---|---|
| Action | `tau = a * [60, 20] Nm`, `a ∈ [-1, 1]²` from the actor's tanh. Gravity alone needs up to 39.7 / 7.8 Nm (arm horizontal) and 13.96 / −3.27 Nm at `q_ref`, so these limits leave room to accelerate while staying far below PD's peaks. |
| Control rate | The physics runs at 1 ms (as in MATLAB); the agent picks a torque every 10 ms and holds it (zero-order hold). One 2 s episode = 200 decisions. |
| Observation | `[q1, q2, e1, e2, 0.2·q̇1, 0.2·q̇2]`, with `e = q_ref − q`. |
| Reward | `−(err + 0.01‖q̇‖² + 0.001‖a‖²)` per step, where `err` is `‖e‖²` (`--reward quad`) or `|e1| + |e2|` (`--reward l1`, the default). Near the target the quadratic term's slope goes to zero, so a few degrees of error cost almost nothing; L1 pushes equally hard at every distance. |
| Episodes | Training starts at `[0, 0] + N(0, 0.1²)` rad so the policy also sees nearby starts; evaluation uses the exact `parat.m` start. Episodes only end on the time limit, so the bootstrap is never cut. |
| Agent | The pendulum project's DDPG (400–300 MLPs, LayerNorm), actor lr 1e-4, critic lr 1e-3, γ = 0.99, τ = 0.005, batch 64, Gaussian exploration noise σ = 0.1, 1000 random-action warm-up steps. |
| Checkpoint | Every 5 episodes the noise-free policy is run from `[0, 0]`; the best one is kept in `ckpt/`, the last one in `last/`. |

```bash
python manipulator/train_ddpg.py --episodes 400 --seed 0 --reward l1 --out manipulator/runs/l1/seed0
python manipulator/evaluate.py manipulator/runs/l1/seed0
```

## 3. Results

Quadratic vs L1 error reward, 3 seeds each, 400 episodes. Every policy is run noise-free
from `q = [0, 0]` for **4 s**, twice the 2 s training episode, to check that it keeps holding.
Band = both joints within 0.01 rad (0.57°).

```bash
python manipulator/compare_runs.py
python manipulator/live_view.py manipulator/runs/l1/seed1          # watch it (--last for final weights)
```

| run | weights | error q1 / q2 [deg], 1.5–2 s | in band | error q1 / q2 [deg], 3.5–4 s | in band | peak torque [Nm] |
|---|---|---|---|---|---|---|
| PD (parat.m) | – | 0.10 / 0.04 | 100% | 0.10 / 0.04 | 100% | 9870.3 |
| quad seed 0 | best | 7.51 / 2.18 | 0% | 9.29 / 5.02 | 0% | 60.0 |
| quad seed 0 | last | 23.54 / 3.97 | 0% | 23.54 / 3.96 | 0% | 60.0 |
| quad seed 1 | best | 2.87 / 12.67 | 0% | 1.24 / 17.59 | 0% | 60.0 |
| quad seed 1 | last | 7.97 / 19.54 | 0% | 7.53 / 19.78 | 0% | 60.0 |
| quad seed 2 | best | 0.65 / 3.26 | 0% | 0.69 / 2.75 | 0% | 60.0 |
| quad seed 2 | last | 9.61 / 9.08 | 0% | 8.29 / 8.65 | 0% | 60.0 |
| l1 seed 0 | best | 0.77 / 0.11 | 0% | 0.77 / 0.11 | 0% | 60.0 |
| l1 seed 0 | last | 1.39 / 1.58 | 0% | 1.38 / 1.58 | 0% | 60.0 |
| **l1 seed 1** | **best** | **0.22 / 0.16** | **100%** | **0.22 / 0.16** | **100%** | 60.0 |
| l1 seed 1 | last | 2.29 / 2.77 | 0% | 2.30 / 2.79 | 0% | 60.0 |
| l1 seed 2 | best | 2.88 / 0.61 | 0% | 2.60 / 0.51 | 0% | 60.0 |
| l1 seed 2 | last | 5.70 / 8.50 | 0% | 7.23 / 10.75 | 0% | 60.0 |

"best" = the checkpoint with the best eval score during training; "last" = weights after
episode 399. Plots: [`learning_curves.png`](results/ddpg/learning_curves.png),
[`errors.png`](results/ddpg/errors.png), and for L1 seed 1
[`joints`](results/ddpg/l1_seed1_best_joints.png) / [`torques`](results/ddpg/l1_seed1_best_torques.png).
Training logs are in `results/ddpg/logs/`; checkpoints stay local (not in Git).

What this shows:

1. **DDPG regulates the arm with the PD controller removed.** The best policy (L1, seed 1)
   enters the band at 0.74 s with no overshoot and holds 0.22° / 0.16° through 4 s.
   Its holding torque at the target is [14.11, −3.22] Nm against a gravity torque of
   [13.96, −3.27] Nm: it learned gravity compensation from the reward alone.
2. **The L1 reward works much better than the quadratic one.** Worst-joint error of the best
   checkpoints: 0.77 / 0.22 / 2.88° (L1) vs 7.51 / 12.67 / 3.26° (quadratic). Still, only
   1 of the 6 runs reaches the band.
3. **The final weights are worse than the best checkpoint in all six runs** (L1 seed 1:
   0.22 / 0.16° → 2.29 / 2.77°). The eval error keeps jumping during training
   (`learning_curves.png`), so keeping the best checkpoint matters.
4. **The policies settle to a constant offset and hold it**: the errors at 1.5–2 s and
   3.5–4 s are the same, so there is no drift or oscillation, but there is a steady-state error.
5. **PD is still more precise (0.10 / 0.04°) and faster (0.11 s)**, but it uses up to 9870 Nm,
   while DDPG is capped at 60 / 20 Nm. This is not a torque-fair comparison; a PD with the
   same limits would be the fair baseline.

Caveats: 3 seeds and 400 episodes per reward; the "best" checkpoint is picked on the same
start state it is evaluated on.

**History.** A first attempt with the quadratic reward was cut off at episode 172 when the
app closed (logs in `results/ddpg/logs/interrupted_quad/`); it was then 15–26° from the target.
