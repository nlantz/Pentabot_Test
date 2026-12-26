"""Learn a time-dependent policy component via CPU search on training commands."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json

import numpy as np

from locomotion import Locomotion, PERIOD


@lru_cache
def _environment(config_json):
    return Locomotion(config=json.loads(config_json))


def _fitness(job):
    weights, direction, steps, config_json, refine = job
    env = _environment(config_json)
    speed = direction * env.config["speed_mps"][0]
    env.reset(options={"command": [speed, 0., 0.]})
    env.coordination = np.stack([weights, weights])
    velocities = np.empty((steps, 3))
    contacts = total = 0.
    residual = np.zeros(env.action_space.shape)
    for i in range(steps):
        _, reward, _, _, info = env.step(residual)
        velocities[i] = info["velocity"]
        contacts += info["body"]
        total += reward
    # Overlapping windows avoid depending on the evaluator's bin boundaries.
    width = round((.5 if refine else .4) / PERIOD)
    summed = velocities.cumsum(axis=0)
    motion = (summed[width:] - summed[:-width]) / width
    error = np.linalg.norm((motion - env.command) * [1., 1., .3], axis=1)
    if refine:
        # Penalize bursts of drift even when they cancel in the overall mean.
        error = error + .7 * np.quantile(error, .90)
    return float(error.mean() + (.3 * contacts - .025 * total) / steps)


def search(config: dict, seed: int, workers: int, path: Path, initial: Path | None = None) -> list:
    from cmaes import CMA

    config_json = json.dumps(config)
    prior = np.asarray(json.loads(initial.read_text())) if initial else None
    refine = prior is not None
    generations = 20 if refine else 50
    winners = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for direction in (-1, 1):
            # Two temporal features per actuator plus a learned frequency.
            dimensions = 2 * Locomotion().robot.model.nu + 1
            mean = np.zeros(dimensions) if prior is None else prior[int(direction > 0)]
            optimizer = CMA(mean=mean, sigma=.09 if refine else 1., seed=seed+direction,
                            population_size=12)
            candidates = [mean] if refine else []
            for gen in range(generations):
                steps = 150 if refine else (100 if gen < 28 else 200)
                population = [optimizer.ask() for _ in range(optimizer.population_size)]
                scores = list(pool.map(_fitness, [(w, direction, steps, config_json, refine)
                                                  for w in population]))
                optimizer.tell(list(zip(population, scores)))
                candidates.append(population[int(np.argmin(scores))])
                if (gen+1) % 10 == 0:
                    print(f"Search {direction:+d}X {gen+1}/{generations}, cost {min(scores):.4f}", flush=True)
            # Recheck every generation winner for the full eight seconds.
            full = list(pool.map(_fitness, [(w, direction, config["episode_steps"], config_json, refine)
                                            for w in candidates]))
            winners.append(candidates[int(np.argmin(full))].tolist())
    path.write_text(json.dumps(winners))
    return winners


if __name__ == "__main__":
    import argparse
    from locomotion import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refine", type=Path, help="Start local search at a previous solution")
    parser.add_argument("--workers", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--seed", type=int, default=321)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    search(CONFIG, args.seed, args.workers, args.out, args.refine)
