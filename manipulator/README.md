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

**In progress.** A first attempt with the quadratic reward (3 seeds) was cut off at
episode 172 when the app closed; by then the noise-free policy was still 15–26° from the
target on average and improving slowly. The current comparison is the quadratic vs the L1
reward, 3 seeds each, 400 episodes. Results and plots will be added here when it finishes.

`explainer.html` is a Turkish walkthrough of this stage (MATLAB files, PD baseline, port
check, DDPG setup), with an interactive arm that replays the PD run.
