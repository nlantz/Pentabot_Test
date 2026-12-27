"""Train one mirrored jump skill in the same MuJoCo environment as walking."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path
from shutil import copyfile
from typing import NamedTuple

import numpy as np
from cmaes import CMA

from evaluate import Controller, evaluate
from jump import Jump, takeoff, RELIABILITY
from locomotion import PERIOD


class Stage(NamedTuple):
    name: str
    generations: int
    sigma: float
    sides: tuple[bool, ...] = (False,)
    warmup: bool = False
    walking: bool = False


class Trial(NamedTuple):
    checkpoint: Path
    weights: np.ndarray
    stage: int
    inverted: bool
    seed: int


BOTH = (False, True)
STAGES = {
    1: Stage("takeoff", 15, .55),
    2: Stage("landing", 25, .28, warmup=True),
    3: Stage("inversion", 15, .15, BOTH, warmup=True),
    4: Stage("height", 100, .18, BOTH),
    5: Stage("integration", 15, .04, BOTH, warmup=True, walking=True),
}


def passes(stage, report):
    if stage == 1:
        return takeoff(report["clearance_m"], report["airtime_s"], report["com_rise_m"])
    return report["passed"] and (not STAGES[stage].walking or report["resumed"])


@lru_cache(maxsize=1)
def load_controller(path):
    controller = Controller(path)
    if controller.directional is None:
        raise ValueError("Use a directional walking checkpoint")
    return controller


def trial(job: Trial):
    path, weights, stage, inverted, seed = job
    c = load_controller(path)
    env = c.env
    rng = np.random.default_rng(seed)
    # Rotate around world Z and optionally flip the body through 180 degrees.
    half = rng.uniform(-np.pi, np.pi) / 2
    a, b = np.cos(half), np.sin(half)
    rotation = [0, a, b, 0] if inverted else [a, 0, 0, b]
    env.reset(seed=seed, options=dict(command=np.zeros(3), orientation=rotation))
    jump = Jump(c, weights)
    command = np.zeros(3)
    if STAGES[stage].warmup:
        if STAGES[stage].walking:
            # Exercise nonzero travel on both sides of the interruption.
            angle = rng.uniform(-np.pi, np.pi)
            speed = rng.uniform(.12, max(env.config["speed_mps"]))
            command = np.array([speed*np.cos(angle), speed*np.sin(angle),
                                rng.uniform(-.5, .5)*env.config["yaw_rad_s"]])
        for _ in range(rng.integers(10, 36) + (40 if inverted else 0)):
            jump.step(command)
    jump.request()
    while jump.busy:
        jump.step(command)
    result = jump.result().copy()
    if STAGES[stage].walking:
        width = round(.5 / PERIOD)
        records = [jump.step(command) for _ in range(2*width)]
        diff = np.mean([r["velocity"] for r in records[-width:]], axis=0) - command
        result.update(command=command.tolist(),
                      resumed=bool(np.linalg.norm(diff[:2]) <= env.config["translation_tolerance"]
                                   and abs(diff[2]) <= env.config["yaw_tolerance"]
                                   and not any(r["body"] for r in records)))
    result.update(seed=seed, inverted=inverted, stage_passed=passes(stage, result))
    return result


def fitness(stage, report):
    if "clearance_m" not in report:
        return -1.
    # Clearance alone could reward folding legs up under a falling body.
    height = report["clearance_m"] + report["com_rise_m"]
    if stage == 1:
        return height + .1 * report["airtime_s"] - report["body_s"]
    quality = (.35 * passes(stage, report) - .1 * abs(report["jumps"] - 1)
               - report["body_s"] - min(.1, report["drift_m"])
               - 12 * max(0., report["penetration_m"] - .001))
    return height + quality - .02 * (report["recovery_s"] or 1.)


def validate(pool, checkpoint, weights, stage):
    checks = []
    for inverted in STAGES[stage].sides:
        jobs = [Trial(checkpoint, weights, stage, inverted, seed) for seed in range(8000, 8020)]
        rows = list(pool.map(trial, jobs))
        checks.extend(rows)
        count = sum(r["stage_passed"] for r in rows)
        height = np.mean([r.get("clearance_m", 0.) for r in rows])
        print(f"Stage {stage} {'inverted' if inverted else 'normal'} {count}/{len(rows)} "
              f"mean clearance {height*1000:.1f} mm", flush=True)
        if count / len(rows) < RELIABILITY:
            raise RuntimeError(f"Stage {stage} missed the reliability gate")
    return checks


def train(checkpoint, out, seed, workers):
    if load_controller(checkpoint).env.stage != 5:
        raise ValueError("Start from a Stage 5 directional walking checkpoint")
    out.mkdir(parents=True, exist_ok=False)
    copyfile(checkpoint / "run.json", out / "run.json")
    weights = np.zeros((8, 2))
    with ProcessPoolExecutor(max_workers=workers) as pool, (out / "progress.csv").open("w") as log:
        writer = csv.writer(log)
        writer.writerow(["stage", "generation", "population_mean", "selection_score", "clearance_mm"])
        for stage, settings in STAGES.items():
            name, generations = settings.name, settings.generations
            print(f"Stage {stage} {name}", flush=True)
            if stage == 4:
                # Double the temporal resolution without changing the starting motion.
                weights = np.repeat(weights, 2, axis=0)
            bounds = np.tile([-1., 1.], (weights.size, 1)) if stage < 4 else None
            optimizer = CMA(mean=weights.ravel().copy(), sigma=settings.sigma, seed=seed+stage,
                            population_size=12, bounds=bounds)

            def select(candidate):
                jobs = [Trial(checkpoint, candidate, stage, inv, 5000+j)
                        for j, inv in enumerate(settings.sides)]
                results = list(pool.map(trial, jobs))
                return (min(fitness(stage, r) for r in results),
                        min(r.get("clearance_m", 0.) for r in results))

            best, height = select(weights)
            for generation in range(1, generations+1):
                population = [optimizer.ask() for _ in range(optimizer.population_size)]
                inverted = settings.sides[generation % len(settings.sides)]
                # Allow saturation during refinement, always enforcing the
                # same bounded target increments in the simulator.
                candidates = np.clip(population, -1., 1.).reshape(len(population), -1, 2)
                jobs = [Trial(checkpoint, w, stage, inverted, seed+generation) for w in candidates]
                scores = [fitness(stage, r) for r in pool.map(trial, jobs)]
                optimizer.tell([(w, -s) for w, s in zip(population, scores)])
                candidate = candidates[int(np.argmax(scores))]
                score, gap = select(candidate)
                if score > best:
                    weights, best, height = candidate, score, gap
                writer.writerow([stage, generation, np.mean(scores), best, height*1000])
                log.flush()
                if generation % 5 == 0:
                    print(f"{name} {generation}/{generations}, selected clearance {height*1000:.1f} mm",
                          flush=True)
            policy = dict(stage=stage, name=name, weights=weights.tolist(), seed=seed)
            (out / f"stage-{stage}.json").write_text(json.dumps(policy, indent=2))
            rows = validate(pool, checkpoint, weights, stage)
            (out / f"trials-{stage}.json").write_text(json.dumps(rows, indent=2))
    if not evaluate(out):
        raise RuntimeError("Walking retention failed")
    (out / "jump.json").write_text(json.dumps(policy, indent=2) + "\n")
    print(f"Jump training complete. Run .venv/bin/python simulate.py --policy {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("examples/walking"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--workers", type=int, choices=[1, 2, 4], default=4)
    train(**vars(parser.parse_args()))
