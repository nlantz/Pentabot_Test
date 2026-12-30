"""PPO with a tied leg actor and a centralized value function."""

import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
from torch import nn
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from scipy.spatial.transform import Rotation
from workbench.design import save
from workbench.driver import Command
from .shared import WIDTH, LocalActor
from .pilot import settings
from .plant import Plant


class RepeatedActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(WIDTH, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 3)
        )
        nn.init.orthogonal_(self.local[-1].weight, gain=0.01)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, z):
        return self.local(z.reshape(-1, 5, WIDTH)).flatten(1)

    def export(self):
        return [
            [layer.weight.detach().tolist(), layer.bias.detach().tolist()]
            for layer in self.local
            if isinstance(layer, nn.Linear)
        ]


class Policy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = RepeatedActor()
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )


class Env(gym.Env):
    def __init__(self, base, mode="shared"):
        self.plant = Plant()
        self.mode = mode
        self.config = {**base, mode: []}
        self.ceiling = 0.70
        self.action_space = gym.spaces.Box(-1.0, 1.0, (15,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (WIDTH * 5,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        inv = rng.random() < 0.19
        ori = Rotation.from_euler(
            "ZYX",
            [
                rng.uniform(-np.pi, np.pi),
                rng.uniform(-0.023, 0.023),
                np.pi * inv + rng.uniform(-0.023, 0.023),
            ],
        )
        self.plant.reset(
            self.config,
            pose=self.plant.w.neutral + rng.uniform(-0.017, 0.017, 15),
            orientation=ori.as_quat()[[3, 0, 1, 2]],
            xy=rng.uniform(-0.23, 0.23, 2),
            clearance=rng.uniform(0.002, 0.009),
        )
        self.d = self.plant.driver
        self.streak = 0
        self.n = 0
        self.t = 0
        self.remaining = 0
        for i in range(36 if inv else 14):
            self.plant.act(Command(self.t * 0.02))
            self.t += 1
        return self.observe(), {}

    def observe(self):
        if self.remaining <= 0:
            r = self.np_random
            theta = r.uniform(-np.pi, np.pi)
            self.axis = np.array([np.cos(theta), np.sin(theta)])
            if self.mode == "feet":
                self.speed = r.uniform(0.405, self.ceiling)
            else:
                self.speed = 1.0 if r.random() < 0.6 else r.uniform(0.65, 1.0)
            if self.mode == "race":
                self.speed = max(0.79, self.speed)
            self.move = tuple(self.axis * self.speed)
            self.yaw = r.uniform(-1.0, 1.0) if r.random() < 0.17 else 0.0
            self.remaining = int(r.integers(35, 113))
        return (
            getattr(self.d, self.mode)
            .features(self.d, self.move, self.yaw, self.plant.w.sensors.inspect())
            .ravel()
        )

    def step(self, action):
        getattr(self.d, self.mode).command = action
        self.plant.act(Command(0.02 * self.t, self.move, self.yaw))
        x = self.plant.summary[2:62].reshape(-1, 3)
        along = (x[:, :2] @ self.axis - self.speed) / 0.2
        side = x[:, :2] @ (-self.axis[1], self.axis[0]) / 0.18
        err = (x[:, 2] - self.yaw) / 0.35
        gap = self.plant.summary[63::3]
        good = (abs(along) < 1.0) & (abs(side) < 1.0) & (abs(err) < 1.0) & (gap == 0)
        value = (
            0.55 * good.mean()
            + 0.25 * good.all()
            - 0.34 * gap.mean()
            - 0.08 * gap.max()
            - 0.14 * min(abs(along.mean()), 3)
            - 0.10 * min(abs(side.mean()), 3)
            - 0.22 * min(abs(err.mean()), 4)
            - 0.05 * min(4.0, max(abs(err)))
            - 0.07 * np.linalg.norm(self.plant.w.data.qvel[3:5])
            - 0.03 * np.mean(action**2)
        )
        if self.mode == "feet":
            stable = (abs(along) < 0.75) & (abs(side) < 0.88) & (abs(err) < 0.94) & (gap == 0.0)
            self.streak = min(28, self.streak + 1) if stable.all() else 0
            value += (
                0.20 * stable.all()
                + 0.015 * self.streak
                - 0.09 * min(abs(err).max() ** 2, 4.0)
                - 0.18 * gap.max()
            )
        if self.mode == "race":
            self.streak = min(25, self.streak + 1) if good.all() else 0
            value += (
                0.045 * self.streak
                - 0.3 * gap.mean()
                - 0.24 * gap.max()
                - 0.09 * min(abs(err).max() ** 2, 4.0)
                - 0.08 * min(2.0, abs(self.plant.w.data.qvel[2]) * 10.0)
            )
        self.remaining -= 1
        self.n += 1
        self.t += 1
        return self.observe(), float(value), self.n >= 95, False, {}


def check(env, weights):
    actor = LocalActor(weights)
    scores = []
    for j in range(18):
        obs, _ = env.reset(seed=1873000 + j)
        total = 0.0
        while True:
            obs, reward, done, _, _ = env.step(actor.predict(obs.reshape(5, WIDTH)).ravel())
            total += reward
            if done:
                break
        scores.append(total / 95)
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("name")
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--mode", choices=["shared", "feet", "race"], default="shared")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path("runs/mobility/ppo") / args.name
    root.mkdir(parents=True, exist_ok=True)
    path = root / "progress.json"
    base = settings(args.base)
    env = Env(base, args.mode)
    probe = Env(base, args.mode)
    if path.exists():
        state = json.loads(path.read_text())
        if state["base"] != base or state["stage"] != args.mode:
            raise ValueError("Unexpected base gait")
        model = PPO.load(root / f"policy-{state['round']}.zip", env=env, device="cpu")
    else:
        model = PPO(
            Policy,
            env,
            device="cpu",
            learning_rate=0.00045,
            n_steps=1024,
            n_epochs=5,
            batch_size=128,
            seed=1101254,
            policy_kwargs=dict(net_arch=dict(pi=[], vf=[128, 96]), log_std_init=-1.35),
        )
        before = check(probe, [])
        state = dict(
            base=base, stage=args.mode, initial=before, best=before, round=0, best_round=0, history=[]
        )
        print("reference", before, flush=True)
    for j in range(state["round"] + 1, args.rounds + 1):
        if args.mode == "feet":
            env.ceiling = min(0.70, 0.54 + 0.005 * j)
        t = time.monotonic()
        model.set_random_seed(1101254 + j)
        model.learn(args.steps, reset_num_timesteps=False)
        w = model.policy.action_net.export()
        obs, _ = probe.reset(seed=1847000)
        np.testing.assert_allclose(
            model.predict(obs, deterministic=True)[0],
            LocalActor(w).predict(obs.reshape(5, WIDTH)).ravel(),
            atol=1.0e-6,
        )
        score = check(probe, w)
        model.save(root / f"policy-{j}.zip")
        if score > state["best"] + 0.0005:
            state.update(best=score, best_round=j)
            save(root / "best.json", {**base, args.mode: w})
        data = dict(steps=model.num_timesteps, score=score, seconds=time.monotonic() - t)
        state["history"].append(data)
        state["round"] = j
        save(path, state)
        print(j, data, "best", state["best"], flush=True)
        if j - state["best_round"] >= args.patience:
            break


if __name__ == "__main__":
    main()
