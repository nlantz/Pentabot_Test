"""Refine live keyboard steering on changing commands with the arena motors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

from cmaes import CMA
import numpy as np

from directional import DirectionalPolicy
from locomotion import Locomotion
from physics import Cage, Robot
from wall_skill import MOTORS

WALK = json.loads((Path(__file__).parent/"examples/walking/run.json").read_text())


@lru_cache(maxsize=2)
def environment(profile):
    return Locomotion(5, WALK["config"], robot=Robot(servo=MOTORS[profile], cage=Cage()))


def drive_cost(job):
    weights, seed, profile = job
    rng = np.random.default_rng(seed)
    env = environment(profile)
    policy = DirectionalPolicy(env, weights)
    env.reset(options=dict(inverted=bool(seed % 2), command=np.zeros(3)))
    # Include turns while translating, pure turns, braking and reversals.
    phase = int(rng.integers(100))
    errors = []
    body = 0
    for segment in range(4):
        angle = rng.integers(8) * np.pi/4
        speed = .30 if segment != 2 else 0.
        turn = rng.choice([-1, 1]) * .7 if segment in (1, 2) else 0.
        env.command = np.array([speed*np.cos(angle), speed*np.sin(angle), turn])
        velocity = []
        for _ in range(25):
            record = env.step(policy.action(env.observe(), phase))[-1]
            phase += 1
            body += record["body"]
            velocity.append(record["velocity"])
        diff = np.asarray(velocity) - env.command
        # Integrate short blocks so leg vibration cannot dominate tracking.
        for window in (diff, diff[10:]):
            errors.append(np.linalg.norm(window.mean(axis=0) * [1., 1., .255]))
    return float(np.mean(errors) + body*.004)


def train(out, workers, seed, patience, profile):
    if min(workers, patience) < 1:
        raise ValueError("Workers and patience must be positive")
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    champion = np.asarray(WALK["directional"])
    with ProcessPoolExecutor(workers) as pool:
        def validate(w):
            return float(np.mean(list(pool.map(drive_cost, [(w, s, profile) for s in range(3100, 3116)]))))

        best = validate(champion)
        print("initial", best, flush=True)
        (out/"drive.json").write_text(json.dumps(champion.tolist(), indent=2)+"\n")
        for sigma in (.06, .025):
            opt = CMA(mean=champion, sigma=sigma, population_size=12, seed=seed)
            stale = generation = 0
            while stale < patience:
                generation += 1
                pop = [opt.ask() for _ in range(12)]
                seeds = rng.integers(10000, 99999, 2)
                costs = list(pool.map(drive_cost, [(w, s, profile) for w in pop for s in seeds]))
                opt.tell(list(zip(pop, np.reshape(costs, (12, 2)).mean(axis=1))))
                if generation % 5:
                    continue
                cost = validate(opt.mean)
                stale += 1
                if cost < best * .995:
                    best, champion, stale = cost, opt.mean.copy(), 0
                    (out/"drive.json").write_text(json.dumps(champion.tolist(), indent=2)+"\n")
                print(sigma, generation, cost, best, stale, flush=True)
        for label, weights in (("original", WALK["directional"]), ("trained", champion)):
            errors = list(pool.map(drive_cost, [(weights, s, profile) for s in range(5170, 5202)]))
            print(label, "held-out", np.mean(errors), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=713)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--profile", choices=("extreme", "boost"), default="extreme")
    train(**vars(parser.parse_args()))
