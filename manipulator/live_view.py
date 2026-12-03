"""Pygame window: watch a trained DDPG policy regulate the elbow arm, next to the PD baseline.

    python manipulator/live_view.py manipulator/runs/l1/seed1          # best checkpoint
    python manipulator/live_view.py manipulator/runs/l1/seed1 --last   # final weights

Each episode starts at q = [0, 0] (the parat.m start) and runs --time seconds in real
time, then restarts. The checkpoint is reloaded at each restart if the file changed,
so a run that is still training shows its newest best policy.

Keys: SPACE push the arm (velocity kick)   R restart   P show/hide PD ghost   ESC quit
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings('ignore', category=UserWarning)   # pygame's pkg_resources notice
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import numpy as np
import pygame
import torch as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pd_tester                          # noqa: E402
import robot                              # noqa: E402
from env import ElbowRegulationEnv, MAX_TORQUE, TOLERANCE   # noqa: E402
from evaluate import load_actor           # noqa: E402

W, H = 1000, 680
ORIGIN, SCALE = (330, 370), 300           # pixels for the base, pixels per metre
BG, INK, MUTE = (255, 255, 255), (11, 11, 11), (110, 116, 112)
EM, PINK, ROSE, GREY = (0, 168, 107), (255, 214, 224), (201, 42, 98), (190, 194, 192)
KICK = np.array([3.0, -3.0])              # rad/s added to q_dot when SPACE is pressed


def px(x, y):
    return int(ORIGIN[0] + SCALE * x), int(ORIGIN[1] - SCALE * y)


def draw_arm(surf, q, colour, w1=24, w2=14, joints=True):
    e = px(robot.l1 * np.cos(q[0]), robot.l1 * np.sin(q[0]))
    t = px(*robot.forward_kinematics(q))
    for a, b, w in ((ORIGIN, e, w1), (e, t, w2)):
        pygame.draw.line(surf, colour, a, b, w)
        pygame.draw.circle(surf, colour, a, w // 2)
        pygame.draw.circle(surf, colour, b, w // 2)
    if joints:
        for p, r in ((ORIGIN, 8), (e, 7), (t, 5)):
            pygame.draw.circle(surf, INK, p, r)
    return t


def dashed_circle(surf, colour, centre, radius, n=72):
    for k in range(0, n, 2):
        a0, a1 = 2 * np.pi * k / n, 2 * np.pi * (k + 1) / n
        pygame.draw.line(surf, colour, (centre[0] + radius * np.cos(a0), centre[1] - radius * np.sin(a0)),
                         (centre[0] + radius * np.cos(a1), centre[1] - radius * np.sin(a1)), 1)


def torque_bar(surf, font, x, y, label, tau, limit, hold):
    """Horizontal bar from the centre: commanded torque, with the gravity torque as a tick."""
    w = 250
    pygame.draw.rect(surf, (241, 248, 244), (x, y + 24, w, 16))
    pygame.draw.rect(surf, INK, (x, y + 24, w, 16), 1)
    mid = x + w // 2
    end = mid + int(np.clip(tau / limit, -1, 1) * w / 2)
    pygame.draw.rect(surf, EM, (min(mid, end), y + 25, abs(end - mid), 14))
    g = mid + int(np.clip(hold / limit, -1, 1) * w / 2)
    pygame.draw.line(surf, ROSE, (g, y + 20), (g, y + 44), 3)
    surf.blit(font.render(f'{label} = {tau:6.2f} Nm   (gravity {hold:6.2f})', True, INK), (x, y))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', nargs='?', default='manipulator/runs/l1/seed1')
    p.add_argument('--last', action='store_true', help='final weights instead of best eval')
    p.add_argument('--time', type=float, default=4.0, help='seconds per episode')
    args = p.parse_args()

    ckpt = os.path.join(args.run_dir, 'last', 'actor.pt') if args.last else \
        os.path.join(args.run_dir, 'ckpt', 'Actor_ddpg')
    T.set_num_threads(1)
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f'Elbow arm DDPG - {args.run_dir}')
    font, big = pygame.font.SysFont('segoeui', 18), pygame.font.SysFont('segoeui', 26, bold=True)
    clock = pygame.time.Clock()

    actor, mtime, show_pd, episode = None, None, True, 0
    env = ElbowRegulationEnv(stop_time=args.time)
    running = True
    while running:
        # (re)load the checkpoint if it is new
        if os.path.getmtime(ckpt) != mtime:
            try:
                actor = load_actor(args.run_dir, args.last)
                mtime = os.path.getmtime(ckpt)
            except Exception:                    # file mid-write by training: keep the old one
                if actor is None:
                    raise
        obs = env.reset()
        q_pd, qd_pd = robot.Q0.copy(), robot.Q_DOT0.copy()
        trail, tau, kicks, done, restart = [], np.zeros(2), 0, False, False
        episode += 1
        while running and not done and not restart:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    running = False
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                    restart = True
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_p:
                    show_pd = not show_pd
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                    env.q_dot = env.q_dot + KICK
                    kicks += 1
            with T.no_grad():
                act = actor(T.tensor(obs, dtype=T.float)).numpy()
            obs, _, done, info = env.step(act)
            tau = info['tau']
            for _ in range(10):                  # PD baseline, same 10 ms of physics
                e = robot.Q_REF - q_pd
                q_pd, qd_pd, _, _ = robot.step(q_pd, qd_pd, pd_tester.KP @ e - pd_tester.KD @ qd_pd)
            trail.append(px(*robot.forward_kinematics(env.q)))

            screen.fill(BG)
            wall_x = px(robot.X_WALL, 0)[0]
            pygame.draw.rect(screen, PINK, (wall_x, 0, 22, H))
            pygame.draw.line(screen, ROSE, (wall_x, 0), (wall_x, H), 2)
            dashed_circle(screen, MUTE, ORIGIN, int(0.9 * SCALE))
            draw_arm(screen, robot.Q_REF, PINK, joints=False)              # target
            if show_pd:
                draw_arm(screen, q_pd, GREY, 10, 6, joints=False)         # PD ghost
            if len(trail) > 1:
                pygame.draw.lines(screen, EM, False, trail, 2)
            draw_arm(screen, env.q, EM)
            pygame.draw.rect(screen, INK, (ORIGIN[0] - 30, ORIGIN[1] + 8, 60, 14))
            pygame.draw.line(screen, INK, (60, 40), (60, 100), 3)
            pygame.draw.polygon(screen, INK, ((52, 96), (68, 96), (60, 110)))
            screen.blit(font.render('g', True, INK), (70, 50))
            tip = px(*robot.forward_kinematics(robot.Q_REF))
            screen.blit(font.render('target [1, 1]', True, ROSE), (tip[0] - 45, tip[1] - 38))
            screen.blit(font.render('wall x = 1 m', True, ROSE), (wall_x - 110, H - 34))

            err = robot.Q_REF - env.q
            inside = bool(np.all(np.abs(err) < TOLERANCE))
            g = robot.g_computation(env.q)
            x0, y = 690, 24
            screen.blit(big.render('DDPG vs PD (grey)' if show_pd else 'DDPG', True, INK), (x0, y))
            name = os.path.relpath(args.run_dir, 'manipulator/runs') if 'runs' in args.run_dir else args.run_dir
            lines = [f'run {name} - {"last" if args.last else "best"} checkpoint',
                     f'episode {episode}   t = {env.t * 0.01:4.2f} / {args.time:.1f} s',
                     '',
                     f'q1 = {env.q[0]:.4f} rad   error {np.degrees(err[0]):+7.3f} deg',
                     f'q2 = {env.q[1]:.4f} rad   error {np.degrees(err[1]):+7.3f} deg',
                     f'PD:  error {np.degrees(robot.Q_REF[0] - q_pd[0]):+7.3f} / '
                     f'{np.degrees(robot.Q_REF[1] - q_pd[1]):+7.3f} deg']
            for i, s in enumerate(lines):
                screen.blit(font.render(s, True, INK if i != 5 else MUTE), (x0, y + 44 + 24 * i))
            status = 'in target band (0.57 deg)' if inside else 'moving to target'
            pygame.draw.rect(screen, EM if inside else PINK, (x0, y + 200, 290, 30))
            screen.blit(font.render(status, True, INK), (x0 + 10, y + 203))
            torque_bar(screen, font, x0, y + 250, 'tau1', tau[0], MAX_TORQUE[0], g[0])
            torque_bar(screen, font, x0, y + 310, 'tau2', tau[1], MAX_TORQUE[1], g[1])
            screen.blit(font.render('green = DDPG torque, red tick = gravity', True, MUTE), (x0, y + 370))
            screen.blit(font.render(f'kicks this episode: {kicks}', True, MUTE), (x0, y + 396))
            for i, s in enumerate(['SPACE  push the arm', 'R  restart', 'P  PD ghost on/off', 'ESC  quit']):
                screen.blit(font.render(s, True, MUTE), (x0, H - 120 + 24 * i))
            pygame.display.flip()
            clock.tick(100)                      # one agent step = 10 ms: real time
        if running and done:
            pygame.time.wait(800)
    pygame.quit()


if __name__ == '__main__':
    main()
