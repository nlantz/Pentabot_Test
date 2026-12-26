"""Headless CPU PPO training. Use Ctrl+C for a checkpoint at the next rollout boundary."""

import argparse
import json
from pathlib import Path
import signal
from time import perf_counter

from locomotion import CONFIG, Locomotion

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, VecMonitor


def workers(count, stage, config):
    def make():
        if count > 1:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        return Locomotion(stage, config)
    factories = [make] * count
    return VecMonitor(DummyVecEnv(factories) if count == 1 else
                      SubprocVecEnv(factories, start_method="fork"))


def benchmark():
    for n in (1, 2, 4):
        env = workers(n, 1, CONFIG)
        env.seed(42)
        env.reset()
        random = np.random.default_rng(42)
        start = perf_counter()
        for _ in range(1000):
            env.step(random.uniform(-1, 1, size=(n, 15)))
        print(f"{n} workers: {1000*n/(perf_counter()-start):.0f} control steps/s", flush=True)
        env.close()


def initialize_residual(policy: PPO) -> None:
    # Preserve learned features and the critic, but the final layer used to
    # predict increments. Its new output is a position correction.
    with torch.no_grad():
        for parameter in policy.policy.action_net.parameters():
            parameter.zero_()
        policy.policy.log_std.fill_(np.log(.04))
    policy.policy.optimizer.state.clear()
    # Do not mix pre-conversion episode returns into this run's rolling mean.
    if policy.ep_info_buffer is not None:
        policy.ep_info_buffer.clear()


def train(args):
    previous = args.resume
    config = CONFIG
    if previous:
        run = json.loads((previous / "run.json").read_text())
        if "directional" in run:
            raise ValueError("Use curriculum.py --resume CHECKPOINT --out NEW_PATH for directional policies")
        config = run["config"]
        if args.stage is None:
            args.stage = run["stage"]
        if args.stage not in (run["stage"], run["stage"] + 1):
            raise ValueError("Resume the same stage or advance one stage")
        args.seed = run["seed"]
    elif args.stage not in (None, 1):
        raise ValueError("Start at stage 1 or supply --resume CHECKPOINT")
    stage = args.stage or 1
    if previous is None and not args.plain and args.coordination is None:
        args.coordination = Path(__file__).parent / "examples" / "translation.json"
    if args.coordination and (stage != 1 or "coordination" in config):
        raise ValueError("Initialize coordination only once, in stage 1")
    if args.coordination:
        config = {**config, "coordination": json.loads(args.coordination.read_text())}
    # Validate the artifact before starting any subprocesses.
    if "coordination" in config:
        Locomotion(stage, config)
        print("Using learned coordination with PPO corrections", flush=True)
    else:
        print("Using the original incremental PPO controller", flush=True)
    path = args.out
    path.mkdir(parents=True, exist_ok=False)
    meta = dict(stage=stage, seed=args.seed, workers=args.workers, config=config,
                previous=str(previous) if previous else None)
    (path / "run.json").write_text(json.dumps(meta, indent=2))
    base = workers(args.workers, stage, config)
    # Limit update size around a good solution. Saved PPO settings survive resume.
    tuning = dict(learning_rate=3e-5, target_kl=.01) if args.coordination else {}
    if previous:
        env = VecNormalize.load(str(previous / "normalization.pkl"), base)
        policy = PPO.load(previous / "policy.zip", env=env, device="cpu", **tuning)
        policy.set_random_seed(args.seed + policy.num_timesteps)
    else:
        env = VecNormalize(base, norm_reward=False)
        policy = PPO("MlpPolicy", env, device="cpu", seed=args.seed, n_steps=256,
                     batch_size=128, n_epochs=5, gamma=.985,
                     policy_kwargs=dict(log_std_init=-1.0), **tuning)
    if args.coordination:
        initialize_residual(policy)
    policy.set_logger(configure(str(path), ["csv"]))
    stopping = False

    def pause(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, pause)
    goal = policy.num_timesteps + args.steps
    last_save = policy.num_timesteps
    try:
        while policy.num_timesteps < goal and not stopping:
            policy.learn(policy.n_steps * args.workers, reset_num_timesteps=False)
            n = policy.num_timesteps
            if n >= goal or stopping or n - last_save >= args.interval:
                checkpoint = path / f"step-{n:09d}"
                checkpoint.mkdir()
                policy.save(checkpoint / "policy.zip")
                env.save(str(checkpoint / "normalization.pkl"))
                (checkpoint / "run.json").write_text(json.dumps(meta, indent=2))
                print(f"Saved {checkpoint}", flush=True)
                last_save = n
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--coordination", type=Path, help="Initialize PPO corrections from learned stage 1 weights")
    mode.add_argument("--plain", action="store_true", help="Start a new run without learned coordination")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/first"))
    parser.add_argument("--workers", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--stage", type=int, choices=range(1, 6))
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--interval", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.plain and args.resume:
        parser.error("Resume preserves the checkpoint controller. Use --plain only on new runs.")
    if args.steps <= 0 or args.interval <= 0:
        parser.error("steps and interval must be positive")
    torch.set_num_threads(1)
    if args.benchmark:
        benchmark()
    else:
        train(args)
