"""Render one episode to a video (side and front view, real time).

    python src/render.py push.mp4 --force 300 --direction forward
    python src/render.py pose.mp4 --pose-seed 2000005 --no-rl
"""
import argparse

import imageio.v2 as imageio
import mujoco
import numpy as np

from analyze_strategy import DIRECTIONS
from policy import load_policy
from standing_env import POLICY, StandingEnv

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--force", type=float, default=0.0, help="push in N, applied at 1.5 s")
    p.add_argument("--direction", choices=DIRECTIONS, default="forward")
    p.add_argument("--pose-seed", type=int, help="random start pose instead of the standard one")
    p.add_argument("--no-rl", action="store_true")
    p.add_argument("--seconds", type=float, default=6)
    a = p.parse_args()
    env = StandingEnv(horizon=int(a.seconds * 100))
    policy = load_policy("none" if a.no_rl else POLICY)
    options = {"seed": 2800000 if a.pose_seed is None else a.pose_seed, "tp": 150,
               "p": 0.0 if a.pose_seed is None else 0.2,
               "push": a.force * np.array(DIRECTIONS[a.direction], float)}
    renderer, cameras = mujoco.Renderer(env.M, 480, 480), []
    for azimuth in (0, 90):
        c = mujoco.MjvCamera()
        c.type, c.distance, c.azimuth, c.elevation = mujoco.mjtCamera.mjCAMERA_FREE, 3.4, azimuth, -8
        c.lookat[:] = [0, 0.1, 0.85]
        cameras.append(c)
    obs, done, frames = env.reset(options=options)[0], False, []
    while not done:  # one frame per decision: 20 frames per second
        views = []
        for c in cameras:
            renderer.update_scene(env.D, c)
            views.append(renderer.render().copy())
        frames.append(np.concatenate(views, 1))
        obs, _, fell, timeout, info = env.step(policy(obs))
        done = fell or timeout
    imageio.mimsave(a.out, frames, fps=20, quality=7)
    print("fell at" if fell else "stood for", f"{info['n']/100:.2f} s")
