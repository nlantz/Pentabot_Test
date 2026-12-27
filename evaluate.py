"""Deterministic CPU evaluation, baselines, traces and learning curves."""

import argparse
import csv
import json
from pathlib import Path

from directional import DirectionalPolicy
from locomotion import Locomotion, PERIOD

import numpy as np


class Controller:
    def __init__(self, checkpoint: Path, baseline="policy", *, robot=None):
        self.run = json.loads((checkpoint / "run.json").read_text())
        config = self.run["config"].copy()
        if baseline != "policy":
            # Baselines must not inherit any trained component.
            config.pop("coordination", None)
        self.env = Locomotion(self.run["stage"], config, robot=robot)
        self.baseline = baseline
        if baseline == "hold":
            return
        self.directional = None
        if baseline == "policy" and "directional" in self.run:
            self.directional = DirectionalPolicy(self.env, self.run["directional"])
            return
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        torch.set_num_threads(1)
        base = DummyVecEnv([lambda: self.env])
        if baseline == "policy":
            self.norm = VecNormalize.load(str(checkpoint / "normalization.pkl"), base)
            self.policy = PPO.load(checkpoint / "policy.zip", device="cpu")
        else:
            self.norm = VecNormalize(base, norm_reward=False)
            self.policy = PPO("MlpPolicy", self.norm, seed=self.run["seed"], device="cpu",
                              policy_kwargs=dict(log_std_init=-1.0))
        self.norm.training = False

    def action(self):
        if self.baseline == "hold":
            return np.zeros(15)
        if self.directional is not None:
            return self.directional.action(self.env.observe(), self.env.steps)
        obs = self.norm.normalize_obs(self.env.observe())
        return self.policy.predict(obs, deterministic=True)[0]


def summarize(commands, motion, body, config, event=0):
    # Score non-overlapping 0.5 s averages to allow individual strides.
    width = round(.5 / PERIOD)
    diff = (motion - commands).reshape(-1, width, 3).mean(axis=1)
    translation = np.linalg.norm(diff[:, :2], axis=1)
    yaw = np.abs(diff[:, 2])
    clear = ~body.reshape(-1, width).any(axis=1)
    good = ((translation <= config["translation_tolerance"]) &
            (yaw <= config["yaw_tolerance"]) & clear)
    consecutive = longest = 0
    for hit in body:
        consecutive = consecutive + 1 if hit else 0
        longest = max(consecutive, longest)
    start = event // width
    recovery = next(((i-start)*.5 for i in range(start, len(good)-1)
                     if good[i] and good[i+1]), None)
    passed = (good.mean() >= config["pass_fraction"] and
              longest * PERIOD < config["sustained_body_seconds"] and
              recovery is not None and recovery <= config["recovery_seconds"])
    return dict(translation_error=float(translation.mean()), yaw_error=float(yaw.mean()),
                body_fraction=float(body.mean()), longest_body_s=longest*PERIOD,
                tracking_fraction=float(good.mean()), recovery_s=recovery, passed=bool(passed))


def scenario(stage, seed, cfg):
    rng = np.random.default_rng(seed)
    speed = cfg["speed_mps"][min(stage, 5) - 1]
    sign = -1 if seed % 2 else 1
    command = np.array([sign * speed, 0., 0.])
    sequence = np.tile(command, (cfg["episode_steps"], 1))
    options = {}
    change = cfg["change_steps"]
    if stage == 1:
        # Small, repeatable deviations from the nominal translation command.
        sequence[:, 0] *= rng.uniform(.9, 1.1)
    elif stage in (2, 3):
        yaw = cfg["yaw_rad_s"] if stage == 3 else 0.
        angle = rng.uniform(-np.pi, np.pi)
        sequence[:change] = [speed*np.cos(angle), speed*np.sin(angle), yaw/2]
        sequence[change:2*change] = [0., sign*speed*.7, -yaw/2]
        sequence[2*change:3*change] = [0., 0., sign*yaw]
        sequence[3*change:] = 0.
    elif stage == 4:
        if seed % 3 == 0:
            options["collapsed"] = True
        elif seed % 3 == 1:
            options["inverted"] = True
        else:
            q = rng.normal(size=4)
            options["orientation"] = q/np.linalg.norm(q)
    elif stage == 6:
        sequence[:] = [3., 0., 0.]
    return sequence, options


def trial(controller, stage, seed, output):
    env = controller.env
    cfg = env.config
    commands, options = scenario(stage, seed, cfg)
    env.reset(seed=seed, options=dict(command=commands[0], **options))
    event = cfg["push_step"] if stage == 5 else 0
    frames, info = [], []
    for i, command in enumerate(commands):
        env.command = command
        if event and i == event:
            env.robot.push(cfg["force_n"] * (-1 if seed % 2 else 1))
        _, _, _, _, record = env.step(controller.action())
        frames.append(env.robot.data.qpos.copy())
        info.append(record)
    motion = np.array([s["velocity"] for s in info])
    body = np.array([s["body"] for s in info])
    report = summarize(commands, motion, body, cfg, event)
    for name in ("effort", "power_w", "force_nm", "speed_rad_s"):
        values = [record[name] for record in info]
        report[f"mean_{name}"] = float(np.mean(values))
        report[f"max_{name}"] = float(np.max(values))
    traces = []
    if seed == cfg["evaluation_seeds"][0]:
        traces.append(f"{controller.baseline}-{stage}")
    if stage == 4 and controller.baseline == "policy":
        # Keep an example of each recovery, including the upside-down start.
        traces.append(f"policy-4-{next(iter(options))}")
    for name in traces:
        np.savez_compressed(output / f"{name}.npz", qpos=frames, commands=commands,
                            velocity=motion, body=body, push_step=event)
    return dict(controller=controller.baseline, stage=stage, seed=seed, **report)


def criteria_met(rows, stage, cfg):
    for required in range(1, stage + 1):
        trials = [r for r in rows if r["controller"] == "policy" and r["stage"] == required]
        if sorted(r["seed"] for r in trials) != sorted(cfg["evaluation_seeds"]):
            return False
        if np.mean([r["passed"] for r in trials]) < cfg["pass_fraction"]:
            return False
    return True


def evaluate(checkpoint: Path) -> bool:
    output = checkpoint / "evaluation"
    output.mkdir(exist_ok=True)
    results = []
    for name in ("hold", "untrained", "policy"):
        controller = Controller(checkpoint, name)
        cfg = controller.env.config
        for stage in [*range(1, controller.env.stage + 1), 6]:
            seeds = cfg["evaluation_seeds"] if stage != 6 else cfg["evaluation_seeds"][:1]
            rows = [trial(controller, stage, seed, output) for seed in seeds]
            results.extend(rows)
            print(name, stage if stage < 6 else "stress", "passes", sum(r["passed"] for r in rows),
                  "/", len(rows), "translation MAE", np.mean([r["translation_error"] for r in rows]),
                  flush=True)
    (output / "results.json").write_text(json.dumps(results, indent=2))
    advance = criteria_met(results, controller.env.stage, cfg)
    print("Criteria met" if advance else "Stay at current stage", flush=True)
    return advance


def plot(run: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (run / "progress.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream)
                if r.get("rollout/ep_rew_mean") or r.get("selection_cost")]
    if not rows:
        raise ValueError("No complete episodes logged yet")
    if "selection_cost" in rows[0]:
        groups = list(dict.fromkeys(r["checkpoint"] for r in rows))
        fig, axes = plt.subplots(len(groups), 1, squeeze=False, figsize=(8, 2.4*len(groups)))
        for name, ax in zip(groups, axes[:, 0]):
            series = [r for r in rows if r["checkpoint"] == name]
            x = [int(r["generation"]) for r in series]
            for column in ("population_cost", "selection_cost"):
                ax.plot(x, [float(r[column]) for r in series], label=column.replace("_", " "))
            ax.set(xlabel="Generation", ylabel="Cost (lower is better)", title=name)
            ax.legend()
    else:
        fig, ax = plt.subplots()
        ax.plot([int(r["time/total_timesteps"]) for r in rows],
                [float(r["rollout/ep_rew_mean"]) for r in rows])
        ax.set(xlabel="Control steps", ylabel="Mean episode return", title=run.name)
    fig.tight_layout()
    fig.savefig(run / "learning.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    evaluate(args.checkpoint)
    if (args.checkpoint.parent / "progress.csv").is_file():
        plot(args.checkpoint.parent)
