"""Train DDPG to regulate the elbow manipulator to q_ref (no PD controller).

    python manipulator/train_ddpg.py --episodes 300 --out manipulator/runs/default

Reuses the Agent from the pendulum project (../ddpg_torch.py) with 2 actions.
Every --eval-every episodes the noise-free policy is run from the parat.m start
(q = [0, 0]); the best such policy is kept in <out>/ckpt, the last one in <out>/last.
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddpg_torch import Agent          # noqa: E402
from env import ElbowRegulationEnv    # noqa: E402


def run_episode(env, agent, train, warmup_left=0):
    obs = env.reset()
    done, score, at_target, first_hit = False, 0.0, 0, None
    errors, speeds, losses = [], [], []
    while not done:
        if train and warmup_left > 0:
            act = np.random.uniform(-1, 1, size=2)
            warmup_left -= 1
        else:
            act = agent.choose_action(obs, evaluate=not train)
        new_obs, reward, done, info = env.step(act)
        if train:
            # time-limit end only: never cut the bootstrap (terminal flag = 0)
            agent.remember(obs, act, reward, new_obs, 0)
            agent.learn()
            if agent.last_critic_loss is not None:
                losses.append(agent.last_critic_loss)
        score += reward
        at_target += info['at_target']
        if info['at_target'] and first_hit is None:
            first_hit = env.t
        errors.append(np.abs(info['error']))
        speeds.append(np.abs(env.q_dot))
        obs = new_obs
    final_err = np.degrees(np.mean(errors[-50:], axis=0))   # last 0.5 s, per joint
    final_speed = np.mean(speeds[-50:], axis=0)               # rad/s, last 0.5 s
    return score, at_target, first_hit, final_err, final_speed, losses, warmup_left


def save_actor(agent, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    T.save(agent.actor.state_dict(), path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--noise', type=float, default=0.1, help='Gaussian action noise std')
    p.add_argument('--init-noise', type=float, default=0.1,
                   help='std (rad) of random start offset during training')
    p.add_argument('--warmup', type=int, default=1000, help='random-action steps first')
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--reward', choices=['quad', 'l1'], default='l1',
                   help="error term: 'quad' = -|e|^2, 'l1' = -(|e1|+|e2|)")
    p.add_argument('--out', default='manipulator/runs/default')
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    T.manual_seed(args.seed)
    T.set_num_threads(2)

    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, 'train.log'), 'w')
    print(f'# {vars(args)}', file=log, flush=True)

    env = ElbowRegulationEnv(init_noise=args.init_noise, reward=args.reward, seed=args.seed)
    eval_env = ElbowRegulationEnv(init_noise=0.0, reward=args.reward)   # exact parat.m start
    n = env.n_steps
    agent = Agent(alpha=1e-4, beta=1e-3, input_dims=(env.obs_dim,), tau=0.005, env=None,
                  gamma=0.99, batch_size=64, layer1_size=400, layer2_size=300,
                  n_actions=env.act_dim, noise=args.noise,
                  chkpt_dir=os.path.join(args.out, 'ckpt'))
    os.makedirs(os.path.join(args.out, 'ckpt'), exist_ok=True)

    best, warmup_left, t0 = -np.inf, args.warmup, time.time()
    for i in range(args.episodes):
        score, hits, first, err, spd, losses, warmup_left = run_episode(env, agent, True, warmup_left)
        line = (f'episode {i} score {score:.2f} at_target {hits}/{n} '
                f'first_hit {first if first is not None else n} '
                f'final_err_deg {err[0]:.3f} {err[1]:.3f} '
                f'closs {np.mean(losses) if losses else 0:.4f}')
        if i % args.eval_every == 0 or i == args.episodes - 1:
            e_score, e_hits, e_first, e_err, e_spd, _, _ = run_episode(eval_env, agent, False)
            line += (f' | eval score {e_score:.2f} at_target {e_hits}/{n} '
                     f'first_hit {e_first if e_first is not None else n} '
                     f'final_err_deg {e_err[0]:.3f} {e_err[1]:.3f} '
                     f'final_speed {e_spd[0]:.3f} {e_spd[1]:.3f}')
            if e_score > best:
                best = e_score
                agent.save_models()
                line += ' *best*'
        print(line + f' t {time.time() - t0:.0f}s', file=log, flush=True)

    save_actor(agent, os.path.join(args.out, 'last', 'actor.pt'))
    print(f'# done, best eval score {best:.2f}', file=log, flush=True)
