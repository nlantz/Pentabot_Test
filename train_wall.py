"""Search physical arena approaches, launches and wall transfers with Sep-CMA."""

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from cmaes import SepCMA

from directional import DirectionalPolicy
from locomotion import Locomotion
from physics import Cage, Robot
from wall_skill import MOVES, MOTORS, STRIDES, WALL_COUNT, approach, departure, rollout

BASE = Path(__file__).parent / "examples" / "walking"
KNOTS = 12
CAGE = Cage()
HALF = np.array([CAGE.width, CAGE.depth])/2
REFERENCE = np.array([.33, .34])
SCALE = .06


@lru_cache(maxsize=12)
def setup(profile, kind, variant=0):
    run = json.loads((BASE / "run.json").read_text())
    robot = Robot(cage=CAGE, servo=MOTORS[profile])
    env = Locomotion(5, run["config"], robot=robot)
    walk = DirectionalPolicy(env, run["directional"])
    xy = np.random.default_rng(variant).uniform(-1., 1., 2) if variant else np.zeros(2)
    obs, _ = env.reset(options={"command": np.zeros(3), "xy": xy})
    for i in range(20+variant%3):
        obs, *_ = env.step(walk.action(obs, i))
    env.command = approach(kind)
    for i in range(STRIDES):
        env.step(walk.action(env.observe(), i))
    return env, walk, copy.copy(robot.data)


def decode(kind, params):
    distances = REFERENCE + SCALE*params[:2]
    distances[WALL_COUNT[kind]:] = HALF[WALL_COUNT[kind]:]
    return distances, np.clip(params[2:].reshape(-1, 15), -1., 1.)


def valid_launch(distances):
    return np.all((distances >= .288) & (distances <= HALF))


def initial(profile, kind, source):
    if source:
        if source.suffix == ".npy":
            return np.load(source)
        bundle = json.loads(source.read_text())
        skill = bundle.get(profile, {}).get(kind, bundle["extreme"][kind])
        position = (np.array(skill["launch_m"])-REFERENCE)/SCALE
        return np.r_[position, np.array(skill["weights"]).ravel()]
    prior = json.loads((BASE / "jump.json").read_text())
    weights = np.zeros((KNOTS, 15))
    legs = np.array(prior["weights"])
    weights[:4, 1::3] = .72 * legs[:4, :1]
    weights[:4, 2::3] = .35 * legs[:4, 1:]
    return np.r_[0., 0., weights.ravel()]


def evaluate(job):
    profile, kind, params, variant, offset, full = job
    env, walk, saved = setup(profile, kind, variant)
    r = env.robot
    # Flat ground is translation invariant. Reuse the physical run-up and
    # vary its start position relative to the walls, before any wall contact.
    distances, weights = decode(kind, params)
    if not valid_launch(distances):
        return dict(score=-1., passed=False)
    r.data = copy.copy(saved)
    d = r.data
    d.qpos[:2] = HALF - distances - offset
    result = rollout(env, walk, kind, weights, departure(kind), full=full)
    if profile == "boost":
        # Keep the original contact gates and reward height beyond 380 mm.
        result["score"] += (5 * result["peak_m"] + 1.5 * result["passed"]
                            - .02 * result["body_ms"])
        if kind == "triple" and len(result["contacts"]) == 3:
            # Discourage brushing the first panel while still on the second.
            _, middle, last = result["contacts"]
            gap = last["first_ms"] - middle["last_ms"] - 1
            result["score"] += min(2., gap / 12.) + min(1., last["impulse_ns"])
    return result


def export(profile, kind, winners, checks, out):
    """Require a full physical approach before publishing new weights."""
    from arena import Arena, EXAMPLES, verify
    arena = Arena(profile)
    bundle = json.loads((EXAMPLES / "arena.json").read_text())
    _, _, saved = setup(profile, kind)
    order = sorted(range(len(winners)), key=lambda i: (
        checks[i].get("validation_height_m", 0.), checks[i]["score"]), reverse=True)
    for idx in order:
        distance, weights = decode(kind, winners[idx])
        if not valid_launch(distance):
            continue
        skill = dict(launch_m=distance.tolist(), start_m=(distance+saved.qpos[:2]).tolist(),
                     weights=weights.tolist())
        arena.skills[kind] = skill
        live = verify(arena, kind)
        if live["passed"]:
            if profile == "boost":
                # The predictor tests alternatives at the actual launch pose.
                backups = [i for i in order if i != idx and checks[i]["passed"]]
                skill["alternatives"] = [decode(kind, winners[i])[1].tolist() for i in backups[:12]]
            bundle.setdefault(profile, {})[kind] = skill
            (out/"arena.json").write_text(json.dumps(bundle, indent=1)+"\n")
            (out/"live.json").write_text(json.dumps(live, indent=2))
            print(f"Verified generation {idx+1} in {out}/arena.json")
            return
    raise SystemExit("No candidate passed the complete live trial. Search data saved.")


def search(profile, kind, out, generations=50, seed=11, workers=4, prior=None,
           sigma=.32, variations=1, patience=0, scale=1.):
    if min(generations, workers, variations, scale, sigma) <= 0 or patience < 0:
        raise ValueError("Use positive search parameters and nonnegative patience")
    mean = initial(profile, kind, prior)
    mean[2:] *= scale
    rng = np.random.default_rng(seed)
    opt = SepCMA(mean=mean, sigma=sigma, seed=seed, population_size=16)
    out.mkdir(exist_ok=False, parents=True)
    start = perf_counter()
    best = -10.
    winners = []
    validation = []
    high = -1.
    last = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for g in range(generations):
            pop = [opt.ask() for _ in range(opt.population_size)]
            trials = [(0, np.zeros(2))]
            if variations > 1:
                trials = [((g*variations+i) % 11, rng.uniform(-.002, .002, 2))
                          for i in range(variations)]
            jobs = [(profile, kind, p, v, off, False) for p in pop for v, off in trials]
            rows = list(pool.map(evaluate, jobs))
            scores = np.array([r["score"] for r in rows]).reshape(len(pop), variations).mean(axis=1)
            opt.tell([(p, -s) for p, s in zip(pop, scores)])
            idx = int(np.argmax(scores))
            winners.append(pop[idx])
            if scores[idx] > best:
                best = scores[idx]
                np.save(out / 'best', pop[idx])
                print(g, round(perf_counter()-start,1), rows[idx*variations], flush=True)
            if patience:
                checks = list(pool.map(evaluate, [(profile, kind, pop[idx], v, 0., True)
                                                  for v in (0, 3, 6, 9)]))
                height = np.mean([r["peak_m"] if r["passed"] else 0. for r in checks])
                validation.append(float(height))
                if height > high + .005:
                    high, last = height, g
                    np.save(out / "height", pop[idx])
                    print("validated", g+1, round(high, 4), flush=True)
                elif g - last >= patience:
                    print("plateau", g+1, round(high, 4), flush=True)
                    break
            if g%10 == 9:
                print('generation', g+1, round(perf_counter()-start, 1), 'passes',
                      sum(r['passed'] for r in rows), flush=True)
                np.save(out / 'candidates', winners)
        np.save(out / 'candidates', winners)
        checks = list(pool.map(evaluate, [(profile, kind, p, 0, 0., True) for p in winners]))
        for result, height in zip(checks, validation):
            result["validation_height_m"] = height
        (out/'results.json').write_text(json.dumps(checks, indent=2))
        print('full passes',sum(r['passed'] for r in checks),flush=True)
    export(profile, kind, winners, checks, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=MOVES)
    parser.add_argument("--profile", choices=MOTORS, default="extreme")
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--variations", type=int, default=1)
    parser.add_argument("--scale", type=float, default=1.)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--sigma", type=float, default=.32)
    search(**vars(parser.parse_args()))
