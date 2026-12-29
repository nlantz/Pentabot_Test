"""Residual PPO on top of a frozen gait. Automatic plateau detection and resumable rounds."""

from pathlib import Path
import argparse
import json
import time
import gymnasium as gym
import numpy as np
from workbench.design import save
from workbench.driver import Command
from .plant import Plant
from .pilot import settings
from .residual import Residual
from scipy.spatial.transform import Rotation


class Tracking(gym.Env):
    def __init__(self, base):
        self.plant = Plant()
        self.config = dict(base, ppo=[])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (15,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (99,), np.float32)
        self.stage = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        w = self.plant.w
        inv = r.random() < 0.2
        self.plant.reset(
            self.config,
            pose=w.neutral + r.uniform(-0.016, 0.016, 15),
            xy=r.uniform(-0.35, 0.35, 2),
            orientation=Rotation.from_euler(
                "ZYX", [r.uniform(-np.pi, np.pi), r.uniform(-0.04, 0.04), np.pi * inv]
            ).as_quat()[[3, 0, 1, 2]],
        )
        self.driver = self.plant.driver
        self.time = 0
        for i in range(37 if inv else 14):
            self.plant.act(Command(i * 0.02))
            self.time += 1
        self.left = 90
        self.change = 0
        return self.observe(), {}

    def observe(self):
        r = self.np_random
        if self.change <= 0:
            a = r.uniform(-np.pi, np.pi)
            yaw = int(r.choice([-1, 0, 0, 0, 1]))
            speed = r.uniform(0.09, [0.34, 0.65, 1.0, 1.0][self.stage])
            if yaw and r.random() < 0.45:
                speed = 0.0
            if self.stage == 3:
                yaw = 0 if r.random() < 0.8 else yaw
                speed = 1.0 if r.random() < 0.6 else r.uniform(0.48, 1.0)
            self.cmd = (tuple(speed * np.array([np.cos(a), np.sin(a)])), yaw)
            self.change = int(r.integers(23, 80))
        d = self.driver
        # Look at the current samples. The driver will commit this history once on act().
        old = d.residual.old
        x = d.residual.observe(d.gait, *self.cmd, self.plant.w.sensors.inspect())
        d.residual.old = old
        return x

    def step(self, action):
        self.driver.residual.command = action
        self.plant.act(Command(0.02 * self.time, *self.cmd))
        v, yaw = self.cmd
        trace = self.plant.summary[2:62].reshape(-1, 3)
        error = (trace - [*v, yaw]) / [0.17, 0.17, 0.35]
        yaw_peak = np.max(np.abs(error[:, 2]))
        wobble = np.linalg.norm(self.plant.w.data.qvel[3:5])
        reward = (
            1
            - 0.28 * np.mean(np.minimum(error**2, 6))
            - 0.20 * min(3.0, yaw_peak)
            - 0.12 * float(yaw_peak > 1)
            - 0.04 * wobble
            - 0.025 * np.mean(action**2)
        )
        if self.stage == 3:
            reward -= 0.37 * self.plant.summary[63:122:3].mean()
            reward -= 0.15 * np.linalg.norm(error.mean(axis=0))
        self.time += 1
        self.change -= 1
        self.left -= 1
        return self.observe(), float(reward), self.left <= 0, False, {}


def export(model):
    from torch import nn

    p = model.policy
    return [
        [layer.weight.detach().tolist(), layer.bias.detach().tolist()]
        for layer in [*p.mlp_extractor.policy_net, p.action_net]
        if isinstance(layer, nn.Linear)
    ]


def test(env, params):
    result = []
    for i in range(10):
        obs, _ = env.reset(seed=1810000 + i)
        net = Residual(params)
        total = 0
        while True:
            net.act(obs)
            obs, r, end, _, _ = env.step(net.previous)
            total += r
            if end:
                break
        result.append(total / 90)
    return float(np.mean(result))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("name")
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--stage", type=int, default=0, choices=range(4))
    args = p.parse_args()
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    directory = Path("runs/mobility/ppo") / args.name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "progress.json"
    base = settings(args.base)
    env = Tracking(base)
    probe = Tracking(base)
    env.stage = probe.stage = args.stage
    if path.exists():
        state = json.loads(path.read_text())
        if state["base"] != base or state["stage"] != args.stage:
            raise ValueError("Different initial conditions")
        model = PPO.load(directory / f"policy-{state['round']}.zip", env=env)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=0.0003,
            n_steps=512,
            batch_size=128,
            n_epochs=5,
            seed=1104899,
            policy_kwargs=dict(net_arch=dict(pi=[96, 64], vf=[96, 64]), log_std_init=-1.25),
            device="cpu",
        )
        before = test(probe, None)
        state = dict(
            base=base, stage=args.stage, initial=before, best=before, round=0, best_round=0, history=[]
        )
        print("reference", before, flush=True)
    for i in range(state["round"] + 1, args.rounds + 1):
        start = time.monotonic()
        model.set_random_seed(1104900 + i)
        model.learn(args.steps, reset_num_timesteps=False)
        weights = export(model)
        result = test(probe, weights)
        model.save(directory / f"policy-{i}.zip")
        if result > state["best"] + 0.0001:
            state.update(best=result, best_round=i)
            save(directory / "best.json", dict(base, ppo=weights))
        row = dict(score=result, seconds=time.monotonic() - start, steps=model.num_timesteps)
        state.update(round=i)
        state["history"].append(row)
        save(path, state)
        print(i, row, flush=True)
        if i - state["best_round"] >= args.patience:
            break


if __name__ == "__main__":
    main()
