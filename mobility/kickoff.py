"""End an explicitly requested wall stroke in time to unload and land."""

import numpy as np
from .benchmark import SPEC
from .pilot import settings
from .plant import Plant
from .suite import seed_for, plan
from .search import optimize, options
from .sequence import intervals
from workbench.driver import Command


def catch(d, sign):
    g = d.gait
    p = d.params["unload"]
    t = d.time - d.pushed
    direction = np.asarray(d.direction) / max(0.01, np.linalg.norm(d.direction))
    forward = g.radial @ direction
    front = forward > d.params["rebound"]["facing"]
    push = t < round(p["press_ticks"]) * 0.02 - 1.0e-6
    radius = d.params["radius"]
    xy = radius * g.radial
    imu = d.samples["imu"]["value"]
    z = np.full(5, p["up"] if push else p["land"])
    if push:
        xy[front] += p["align"] * radius * (direction - g.radial[front])
        xy[front] += p["span"] * direction
        z[front] = p["push_z"]
    else:
        xy[front] -= p["off"] * direction
    # The IMU provides the gravity projection, so foot height can be
    # chosen relative to the horizontal even while turning on release.
    z -= p["level"] * (xy @ np.array(imu[:2]))
    z = np.clip(z, -0.075, 0.125)
    return g.ik(xy, z, sign)


def init():
    global plant, base
    plant = Plant()
    base = settings("rebound2")


def make(r, n):
    return [(int(r.integers(0, 10000)), r.choice(["wall", "wall_drive"])) for j in range(n)]


def score(code, e):
    index, key = e
    seed = seed_for("train", key, index)
    _, spawn, stages = plan(SPEC, key, seed)
    plant.reset(
        code,
        pose=plant.w.neutral + np.random.default_rng(seed + 7000000).uniform(-0.018, 0.018, 15),
        **spawn
    )
    tr = []
    t = 0
    for stage, n, fields in stages:
        if stage == "landing":
            break
        if stage == "jump":
            start = t * 20
        for j in range(n):
            plant.act(Command(0.02 * t, **dict(fields, jump=j == 0 and fields.get("jump", False))))
            t += 1
            d = plant.w.data
            tr.append(
                (
                    plant.summary[62:].copy().reshape(20, 3),
                    plant.walls.copy(),
                    plant.driver.active,
                    d.qvel[:2].copy(),
                    d.qpos[2],
                    np.linalg.norm(d.qvel[3:5]),
                )
            )
    z = np.vstack([r[0] for r in tr])
    air = z[:, 1] > 0
    first = next(((a, b) for a, b in intervals(air) if a >= start and z[a, 2] > 0), None)
    if not first or first[1] - first[0] < 60:
        return 0.0
    force, slip, work = np.vstack([r[1] for r in tr]).transpose(2, 0, 1)
    active = np.repeat([r[2] for r in tr], 20)
    good = (active == "wall") & air
    scores = []
    for k in range(4):
        touching = force[:, k] > 0
        for i, j in intervals(touching & good):
            end = next((s for s in range(j, len(z)) if not touching[s]), None)
            if end is None:
                continue
            out = tr[end // 20][3][k % 2] * (1 if k >= 2 else -1)
            impulse = force[i:j, k].sum() * 0.001
            energy = work[i:j, k].sum()
            height = min(row[4] for row in tr[i // 20 :])
            rate = max(row[5] for row in tr[i // 20 :])
            stable = height > 0.05 and air[end]
            passing = stable and j - i >= 4 and impulse >= 0.2 and energy >= 0.02 and out >= 0.12
            metric = (
                np.clip(energy / 0.02, 0, 1)
                + min(1.0, impulse / 0.2)
                + min(1.0, (j - i) / 4)
                + np.clip(out / 0.12, 0, 1)
            )
            cost = (
                max(0, 0.055 - height) * 75
                + min(1.0, rate * 0.08)
                + max(0, plant.summary[1] - 0.004) * 1000
            )
            scores.append(metric * 0.22 + 0.9 * float(stable) + 1.2 * float(passing) - cost)
    return -max(scores, default=0.0)


def evaluate(job):
    p, items = job
    policy = dict(base, unload=p)
    return float(np.mean([score(policy, x) for x in items]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        press_ticks=(1.0, 5.7),
        align=(0.22, 0.99),
        span=(0.062, 0.148),
        up=(0.013, 0.08),
        land=(0.061, 0.099),
        off=(0.001, 0.04),
        push_z=(-0.062, 0.048),
        level=(-0.42, 1.1),
    )
    optimize(args, bounds, [2.4, 0.76, 0.109, 0.047, 0.079, 0.017, -0.011, 0.56], evaluate, make, init)
