"""Search one locomotion stage at a time and stop after all five pass."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path
import signal
from time import perf_counter

import numpy as np

from directional import DirectionalPolicy
from evaluate import criteria_met, evaluate, plot
from locomotion import Locomotion, PERIOD
from pentabot import LEGS


def next_stage(checkpoint: Path) -> int | None:
    run = json.loads((checkpoint / "run.json").read_text())
    stage = run["stage"]
    path = checkpoint / "evaluation" / "results.json"
    if not path.exists() or not criteria_met(json.loads(path.read_text()), stage, run["config"]):
        return stage
    return stage + 1 if stage < 5 else None


def initialize(run):
    if "directional" in run:
        return np.array(run["directional"])
    # Transfer the phase of each shoulder pitch and the frequency parameter
    # of the learned positive translation component. Refit all gains.
    old = np.asarray(run["config"]["coordination"])[1]
    sine, cosine = old[:-1].reshape(2, LEGS, 3)
    return np.r_[np.arctan2(-sine[:, 1], cosine[:, 1]), old[-1], np.zeros(8)]


@lru_cache(maxsize=1)
def environment(stage, config_json):
    return Locomotion(stage, json.loads(config_json))


def score(job):
    stage, config_json, weights, cases = job
    env = environment(stage, config_json)
    policy = DirectionalPolicy(env, weights)
    costs = []
    for command, options, push, steps in cases:
        obs, _ = env.reset(options=dict(options, command=command))
        velocity = np.empty((steps, 3))
        hits = effort = 0.
        for i in range(steps):
            if push and i == push[0]:
                env.robot.push(push[1])
            obs, _, _, _, record = env.step(policy.action(obs, i))
            velocity[i] = record["velocity"]
            hits += record["body"]
            effort += record["effort"]
        # Score overlapping windows, independent of the evaluation bins.
        width = round(.5 / PERIOD)
        summed = velocity.cumsum(axis=0)
        motion = (summed[width-1:] - np.vstack([np.zeros(3), summed[:-width]])) / width
        error = np.linalg.norm((motion - command) * [1., 1., .32], axis=1)
        costs.append(error.mean() + .25 * error.std() + (.4 * hits + .02 * effort) / steps)
    return np.mean(costs)


def scenarios(stage, rng, cfg, generation=None):
    # Each generation shares commands across candidates. The independent
    # selection set covers eight bearings and never uses evaluation seeds.
    check = generation is None
    early = stage == 2 and generation is not None and generation < 28
    speed = cfg["speed_mps"][stage-1]
    if check:
        angles = np.arange(8) * np.pi / 4
        speeds = np.full(8, speed)
    else:
        angles = rng.uniform(0, 2*np.pi, size=1 if early else 2)
        speeds = rng.uniform(cfg["speed_mps"][0], speed + .01, len(angles))
    cases = []
    for i, (a, v) in enumerate(zip(angles, speeds)):
        yaw = 0.
        push = None
        options = {}
        steps = 130 if check else (65 if early else 90)
        if stage == 3:
            yaw = rng.uniform(-1., 1.) * cfg["yaw_rad_s"]
            if rng.random() < .3:
                v = 0.
        if stage == 4:
            kind = i % 4 if check else rng.integers(4)
            if kind < 2:
                options = {"inverted": True}
            elif kind == 2:
                q = rng.normal(size=4)
                options = {"orientation": q / np.linalg.norm(q)}
            else:
                options = {"collapsed": True}
        if stage == 5:
            push = (rng.integers(25, 55), rng.choice([-1, 1]) * cfg["force_n"])
            steps = 150
        cases.append(([v*np.cos(a), v*np.sin(a), yaw], options, push, steps))
    return cases


def search(pool, run, initial, path, log, stopping):
    from cmaes import CMA

    stage, seed, cfg = run["stage"], run["seed"], run["config"]
    serialized = json.dumps(cfg)
    rng = np.random.default_rng(seed)
    if stage == 4 and len(initial) == LEGS + 9:
        initial = np.r_[initial, 0., 0.]
    # Preserve learned planar coordination while fitting recovery feedback.
    active = slice(-2, None) if stage == 4 else slice(None)
    sigma = {2: .8, 3: .06, 4: .55, 5: .025}[stage]
    generations = {2: 100, 3: 20, 4: 15, 5: 15}[stage]
    optimizer = CMA(mean=initial[active], sigma=sigma, seed=seed+10, population_size=12)
    selection = scenarios(stage, np.random.default_rng(seed+1000), cfg)
    steps = 0
    start = perf_counter()

    def validate(weights):
        nonlocal steps
        steps += sum(case[-1] for case in selection)
        return np.mean(list(pool.map(score, [(stage, serialized, weights, [case])
                                             for case in selection])))

    best = validate(initial)
    winner = initial.copy()
    for generation in range(generations):
        cases = scenarios(stage, rng, cfg, generation)
        population = [optimizer.ask() for _ in range(optimizer.population_size)]
        candidates = np.tile(initial, (len(population), 1))
        candidates[:, active] = population
        scores = list(pool.map(score, [(stage, serialized, w, cases) for w in candidates]))
        optimizer.tell(list(zip(population, scores)))
        steps += sum(case[-1] for case in cases) * len(population)
        if (generation+1) % 5 == 0 or stopping():
            candidate = initial.copy()
            candidate[active] = optimizer.mean
            cost = validate(candidate)
            if cost < best:
                best, winner = cost, candidate
            print(f"{path} generation {generation+1}/{generations} selection cost {best:.5f}",
                  flush=True)
        run.update(directional=winner.tolist(), generation=generation+1,
                   steps=steps, selection_cost=float(best))
        pending = path / "run.tmp"
        pending.write_text(json.dumps(run, indent=2))
        pending.replace(path / "run.json")
        writer = csv.writer(log)
        writer.writerow([path.name, stage, generation+1, steps, int(steps/(perf_counter()-start)),
                         np.mean(scores), best])
        log.flush()
        if stopping():
            return


def ignore_interrupt():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def train(resume, out, workers, seed):
    previous = json.loads((resume / "run.json").read_text())
    stage = next_stage(resume)
    if stage is None:
        print(f"Stage 5 already complete at {resume}")
        return
    if stage < 2 or ("directional" not in previous and
                     (stage != 2 or "coordination" not in previous["config"])):
        raise ValueError("Resume a passing coordinated stage 1, a coordinated stage 2 or a directional run")
    config = previous["config"].copy()
    config.pop("coordination", None)
    config["action_rad"] = .11
    out.mkdir(parents=True, exist_ok=False)
    paused = False

    def pause(*_):
        nonlocal paused
        paused = True

    signal.signal(signal.SIGINT, pause)
    with (out / "progress.csv").open("w") as log, ProcessPoolExecutor(
            max_workers=workers, initializer=ignore_interrupt) as pool:
        csv.writer(log).writerow(["checkpoint", "stage", "generation", "time/total_timesteps",
                                  "time/fps", "population_cost", "selection_cost"])
        attempt = 1
        while stage is not None and not paused:
            path = out / f"stage-{stage}-try-{attempt}"
            path.mkdir()
            run = dict(stage=stage, seed=seed, workers=workers, config=config, previous=str(resume))
            print(f"Training {path} from {resume}", flush=True)
            search(pool, run, initialize(previous), path, log, lambda: paused)
            plot(out)
            if paused:
                print("Paused at", path)
                return
            passed = evaluate(path)
            previous, resume = run, path
            seed += 1
            if passed:
                stage = next_stage(path)
                attempt = 1
            else:
                attempt += 1
        if stage is None:
            print(f"Stage 5 complete. View with .venv/bin/python simulate.py --policy {resume}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--seed", type=int, default=123)
    train(**vars(parser.parse_args()))
