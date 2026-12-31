"""Search the servo trajectory using only train seeds. Resume at generation boundaries."""

import argparse
from copy import deepcopy
import json
from multiprocessing import get_context
from pathlib import Path
import pickle
from time import monotonic
import numpy as np
from cmaes import CMA
from .model import profile
from .plant import episode, backend


def first(mask, default):
    k = np.flatnonzero(mask)
    return int(k[0]) if len(k) else default


def screen(p, key, i, on_press=None):
    samples = []
    history = []
    push = []
    t = None
    time = 0
    for stage, c, sim in episode(p, key, i):
        if c.jump and t is None:
            if on_press:
                on_press(sim.d)
            t = time
            direction = sim.w.data.xmat[1].reshape(3, 3)[:2, :2] @ np.asarray(c.move)
            direction = direction / max(np.linalg.norm(direction), 1e-8)
        samples.append(sim.trace.copy())
        history.append(sim.w.data.qpos[7:].copy())
        push.append(sim.d.active == "wall")
        time += 20
        if t and time >= t + 1280:
            break
    r = np.vstack(samples)
    floor = r[:, 6] == 0
    k = t + first(floor[t - 1 : -1] & ~floor[t:] & (r[t:, 7] > 0), len(r) - t - 1)
    z = k + first(floor[k:], len(r) - k)
    air = r[k : max(k + 1, z)]
    rise = max(0, air[:, 5].max() - r[k - 1, 5])
    height = air[:, 7].max()
    speed = r[t:, 2:4]
    slip = np.linalg.norm(r[max(k, z - 1), 10:12] - r[t, 10:12])
    tilt = np.arccos(np.clip(air[:, 9].min(), 0, 1))
    rate = r[-80:, 15].mean()
    depth = r[:, 1].max()
    jerk = np.sqrt(np.sum(np.diff(np.array(history), n=2, axis=0) ** 2) / (15 * 110))
    energy = r[:, 0].sum() * 0.001
    stable = bool(
        floor[-1]
        and rate < 0.8
        and np.abs(r[-1, 14]) < 0.25
        and np.linalg.norm(speed[-1]) < 0.2
        and abs(r[-1, 4]) < 0.35
    )
    if any(c.move) or c.yaw:
        stable = bool(
            floor[-1]
            and rate < 1
            and np.abs(r[-1, 14]) < 0.25
            and np.linalg.norm(speed[-1] - 2 * np.asarray(c.move)) < 0.2
            and abs(r[-1, 4] - c.yaw) < 0.35
        )
    safety = (
        max(0, depth * 1000 - 5.4) * 0.7
        + max(0, jerk - 0.08) * 50
        + max(0, energy - 150) * 0.018
        + int(r[:, 8].max() > 1.214) * 3
    )
    bad = bool(np.any(r[k:, 18]))
    score = (
        4 * min(1, (z - k) / 80)
        + 2.5 * min(1, rise / 0.012)
        + 4 * stable
        - 4 * bad
        - 1.8 * tilt
        - safety
    )
    passed = bool(
        stable
        and not bad
        and z - k >= 60
        and rise >= 0.01
        and k - t <= 340
        and depth <= 0.006
        and jerk < 0.085
        and energy < 172
        and r[:, 8].max() <= 1.22
    )
    wall = wall_stats(r, floor, push)
    if key in ("standing", "inverted_jump", "turn_jump"):
        score -= 20 * max(0, slip - 0.05)
        passed &= slip < 0.09
    if "wall" in key:
        score = (
            2 * min(1, (z - k) / 60) + 1.4 * stable - 1.5 * bad - 0.35 * tilt - 0.6 * safety + wall[0]
        )
        passed = bool(
            z - k >= 60 and stable and wall[1] and depth < 0.006 and jerk < 0.085 and energy < 184
        )
    elif key in (
        "directional",
        "inverted_directional",
        "walking_jump",
        "arc_jump",
        "running",
        "landing_drive",
        "run_landing",
        "inverted_landing",
    ):
        delta = r[max(k, z - 1), 10:12] - r[t, 10:12]
        along = direction @ delta
        side = abs(direction[0] * delta[1] - direction[1] * delta[0])
        score += 3 * np.clip(along / 0.20, -1, 1) - 6 * side
        passed &= bool(along >= 0.008 and side < 0.4)
        slip = along
    return np.array(
        [
            score,
            passed,
            rise,
            height,
            z - k,
            tilt,
            slip,
            depth * 1000,
            jerk,
            energy,
            stable,
            bad,
            *wall[2:],
        ],
        float,
    )


def wall_stats(r, floor, push):
    if not any(push):
        return (0, False, 0, 0, 0)
    ok = np.repeat(push, 20) & ~floor
    best = (0, False, 0, 0, 0)
    for w in range(4):
        f = r[:, 24 + w]
        mask = ok & (f > 0)
        if not mask.any():
            continue
        spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        a, b = spans[np.argmax(spans[:, 1] - spans[:, 0])]
        release = b + first(f[b:] <= 0, len(f) - b - 1)
        out = (1 if w >= 2 else -1) * r[release, 12 + w % 2]
        impulse = f[a:b].sum() / 1000
        work = r[a:b, 28 + w].sum()
        landed = not floor[release] and not r[a:, 18].any()
        good = landed and impulse >= 0.2 and work >= 0.02 and out >= 0.12 and b - a >= 4
        s = (
            1
            + min(1, (b - a) / 4)
            + min(1, impulse / 0.2)
            + np.clip(work / 0.02, -0.3, 1)
            + np.clip(out / 0.12, -0.3, 1)
            + landed
            + 2 * good
        )
        best = max(best, (s, good, impulse, work, out))
    return best


def sample(args):
    p, key, i, *metrics = args
    try:
        if metrics and metrics[0] == "impulse":
            from .wallstudy import measure

            code, r = measure((p, key, i))
            onset, air, hold, impulse, work, out = r[7], r[8], r[13], r[14], r[15], r[16]
            score = (
                2 * min(1.0, air / 80.0)
                + 1.3 * min(1.0, hold / 7.0)
                + np.clip(impulse / 0.39, 0.0, 1.0)
            )
            score += (
                np.clip(work / 0.14, -0.5, 1.0)
                + np.clip(out / 0.24, -0.5, 1.0)
                - 3 * r[17]
                - 0.16 * r[11]
            )
            score -= abs(min(air, 350.0) - 310.0) * 0.003
            return np.array(
                [
                    score,
                    code == "ok",
                    r[9],
                    r[10],
                    air,
                    onset,
                    hold,
                    impulse,
                    work,
                    out,
                    r[17],
                    r[11],
                    r[0],
                    r[1],
                    r[2],
                ],
                float,
            )
        if metrics and metrics[0] == "ground":
            from .ground import measure

            return measure(p, key, i)
        if metrics and metrics[0] == "walk":
            from .inversion import measure

            return measure(p, key, i)
        if metrics and metrics[0] in ("tempo", "moving"):
            from .tempo import measure

            return measure(p, key, i, metrics[0] == "moving")
        if metrics and metrics[0] == "recovery":
            from .recovery import measure

            return measure(p, key, i)
        if metrics and metrics[0] == "clearance":
            from .clearance import measure

            return measure(p, key, i)
        if metrics and metrics[0] in ("takeoff", "couple", "press", "ready"):
            from .launch_screen import measure

            return measure(
                p,
                key,
                i,
                approach=metrics[0] in ("couple", "ready"),
                strike=metrics[0] == "press",
                ready=metrics[0] == "ready",
            )
        if key in ("sprint", "inverted_sprint", "run", "inverted_run", "meter", "inverted_meter"):
            from .run import measure

            pace = metrics[0] if metrics and metrics[0] in ("jog", "pace", "varied", "brisk") else None
            return measure(p, key, i, pace, bool(metrics and metrics[0] == "approach"))
        row = screen(p, key, i)
        if metrics and metrics[0] == "walltime" and "wall" in key:
            from .scenarios import schedule, seed_for
            from .model import robot

            delay = schedule(robot(p), key, seed_for("train", key, i))[2][2][1]
            row[0] += 2 * min(1.0, row[4] / 305.0) - 4 * max(0.0, row[2] - 0.22)
            if delay >= 12:
                row[0] += 10 * row[1] - 4 * (1 - row[1])
        if metrics and metrics[0] == "running":
            row[0] += 2 * min(0.3, row[6]) - 0.4 * min(1.0, row[3]) - row[5]
        if metrics and metrics[0] == "range":
            row[0] += 8 * min(1.0, row[6]) - 5 * max(0, row[6] - 1.05) - 1.5 * row[5]
        return row
    except FloatingPointError:
        return np.array([-60] + [0] * 14, float)


def optimize(args):
    folder = Path("runs/powerdrive/search") / args.name
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "state.pkl"
    recipe = json.loads(Path(args.recipe).read_text())
    p = deepcopy(profile(recipe["parent"]))
    p.update(recipe.get("setup", {}))
    section = recipe["section"]
    if "inherit" in recipe:
        p[section] = deepcopy(p[recipe["inherit"]])
    g = p[section]
    g.update(recipe.get("initial", {}))
    names = list(recipe["ranges"])
    mid, sd, low, high = np.array(list(recipe["ranges"].values()), float).T
    rng = np.random.default_rng(recipe["seed"])
    pop = recipe["population"]
    count = recipe["batch"]
    keys = recipe["cases"]
    if recipe.get("revisit"):
        from .revisit import failures

        pool_indices = failures(recipe["revisit"], keys, recipe["groups"])

    def candidate(x):
        q = deepcopy(p)
        for n, v in zip(names, np.clip(mid + sd * x, low, high)):
            q[section][n] = round(float(v)) if n in ("prep", "ticks") else float(v)
        return q

    optimizer = CMA(mean=np.zeros(len(mid)), sigma=1.0, seed=recipe["seed"], population_size=pop)
    start = 0
    elite = np.zeros(len(mid))
    seconds = 0
    if cache.exists():
        prior, optimizer, rng, start, elite, seconds = pickle.loads(cache.read_bytes())
        if prior.get("setup") == {"tracking_screen": True}:
            del prior["setup"]
        assert prior == recipe

    def write(name, data):
        tmp = folder / (name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(folder / name)

    write("recipe.json", recipe)
    backend()
    with get_context("fork").Pool(args.workers) as pool:

        def evaluate(xs, n):
            trials = [(keys[i % len(keys)], int(rng.integers(100000))) for i in range(n)]
            if recipe.get("revisit"):
                # A randomized subset of the original iid inputs revisits
                # difficult starts. Controllers cannot see this schedule.
                for idx in rng.choice(n, size=round(n * recipe["share"]), replace=False):
                    key, _ = trials[idx]
                    trials[idx] = (key, int(rng.choice(pool_indices[key])))
            if recipe.get("axial"):
                from .scenarios import schedule, seed_for
                from .model import robot

                spec = robot(p)
                for idx, (key, i) in enumerate(trials):
                    while True:
                        fields = schedule(spec, key, seed_for("train", key, i))[2][2][2]
                        angle = np.arctan2(*fields["move"][::-1])
                        if np.cos(angle * 5) > 0.02:
                            break
                        i = int(rng.integers(100000))
                    trials[idx] = (key, i)
            if recipe.get("short_push"):
                from .scenarios import schedule, seed_for
                from .model import robot

                spec = robot(p)
                for idx in range(0, n, 2):
                    key, i = trials[idx]
                    while schedule(spec, key, seed_for("train", key, i))[2][2][1] > 9:
                        i = int(rng.integers(100000))
                    trials[idx] = (key, i)
            scores = np.array(
                pool.map(
                    sample,
                    [
                        (candidate(x), key, i, recipe.get("screen_type"))
                        for x in xs
                        for key, i in trials
                    ],
                    1,
                )
            ).reshape(len(xs), n, -1)
            vals = (
                scores[:, :, 0]
                + recipe.get("height", 0) * scores[:, :, 3]
                + recipe.get("bonus", 1.5) * scores[:, :, 1]
            )
            return vals.mean(axis=1) - recipe.get("risk", 0.25) * vals.std(axis=1), scores.mean(axis=1)

        for step in range(start, args.generations):
            now = monotonic()
            xs = [optimizer.ask() for _ in range(pop)]
            scores, stats = evaluate(xs, count)
            optimizer.tell([(x, -s) for x, s in zip(xs, scores)])
            selected = stats[scores.argmax()]
            if step % 5 == 0 or step + 1 == args.generations:
                choices = [elite, xs[scores.argmax()], optimizer.mean]
                s, summary = evaluate(choices, recipe.get("screen", 20))
                elite = choices[np.argmax(s)]
                selected = summary[np.argmax(s)]
                write(f"g{step:04}.json", candidate(elite))
                write("best.json", candidate(elite))
            seconds += monotonic() - now
            line = [
                step,
                round(seconds, 2),
                round(float(scores.max()), 4),
                *np.round(selected, 5).tolist(),
            ]
            print(*line, flush=True)
            with (folder / "history.jsonl").open("a") as f:
                f.write(json.dumps(line) + "\n")
            tmp = cache.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps((recipe, optimizer, rng, step + 1, elite, seconds)))
            tmp.replace(cache)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("recipe")
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--generations", type=int, default=120)
    optimize(cli.parse_args())
