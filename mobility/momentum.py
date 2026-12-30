"""Jump from a fast stride by coordinating the remaining sweep with extension."""

import numpy as np
from .search import options, optimize
from .pilot import settings
from .plant import Plant
from .sequence import intervals
from workbench.driver import Command


def jump(d, age, sign):
    p = d.params["momentum"]
    g = d.gait
    h = d.params["height"]
    r = d.params["radius"]
    v = d.move_at_press
    a = age + 1
    wind = round(p["recover"])
    length = round(p["power"])
    t = np.clip(a / wind, 0.0, 1.0)
    steps = max(0, a - wind)
    if a == 1:
        q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
        d.push_anchor = d.reference.reshape(5, 3).copy()
        d.push_pace = dq.copy()
        d.push_pos = q.copy()
        d.push_stance = np.asarray(d.samples["switches"]["value"])
    if steps > length:
        return g.ik(r * g.radial + p["catch"] * v, p["tuck"], sign)
    if steps == 0:
        # Finish part of the existing yaw sweep. Take up pitch and
        # knee backlash with both the lifted and loaded feet.
        move = (1 - t) * g.velocity[:2]
        gait = g.target(move, (1 - t) * g.velocity[2], d.samples).reshape(5, 3)
        coast = (
            d.push_pos
            + d.push_pace * p["coast"] * t * (2.0 - t)
            + p["lag"] * (d.push_anchor - d.push_pos)
        )
        anchor = coast + (gait - coast) * p["gait"]
        tilt = g.radial @ np.asarray(d.samples["imu"]["value"][:2])
        height = h + p["squat"] - p["level"] * tilt
        grounded = g.ik(r * g.radial - v * p["travel"] * t, height, sign).reshape(5, 3)
        weight = p["keep"] * d.push_stance + p["free"] * (1.0 - d.push_stance)
        fade = np.clip((1.0 - t ** p["taper"]) + weight * t, 0.0, 1.0)
        pose = grounded + (anchor - grounded) * fade[:, None]
        pose[:, 1] += sign * np.sin(np.pi * t) * (p["load"] + p["rear"] * (g.radial @ v))
        if "absorb" in d.params:
            from .absorb import absorb

            pose = absorb(d, pose, age, sign)
        delta = pose - d.reference.reshape(5, 3)
        scale = np.minimum(1.0, d.config["slew"] / np.maximum(1.0e-7, abs(delta).max(axis=1)))
        d.push_ready = d.reference.reshape(5, 3) + delta * (1.0 - p["sync"] * (1.0 - scale[:, None]))
        return d.push_ready.ravel()
    pose = d.push_ready.copy()
    pose[:, 0] -= p["kick"] * steps * (g.tangent @ v)
    pose[:, 1] += (
        sign * steps * (p["pitch"] + p["ramp"] * (steps / length - 0.5) + p["balance"] * (g.radial @ v))
    )
    pose[:, 2] += sign * steps * p["knee"]
    return pose.ravel()


def init():
    global plant, base
    plant = Plant()
    base = settings("drive1")


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.choice([1.0, 1.0, r.uniform(0.75, 1.0)]),
            int(r.integers(19, 52)),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(-0.15, 0.15),
        )
        for _ in range(n)
    ]


def trial(code, e):
    a, speed, steps, noise, turn = e
    plant.reset(code, pose=plant.w.neutral + noise)
    u = np.array([np.cos(a), np.sin(a)])
    v = tuple(speed * u)
    data = plant.w.data
    events = []
    for t in range(-steps - 14, 36):
        velocity = v if -steps <= t < 16 else (0.0, 0.0)
        plant.act(Command(0.02 * (t + steps + 14), velocity, turn if t < 0 else 0.0, jump=t == 0))
        if t >= -1:
            events.append(
                (
                    plant.summary[62:].reshape(-1, 3).copy(),
                    data.qpos[2],
                    np.linalg.norm(data.qvel[3:5]),
                    data.qpos[:2].copy(),
                )
            )
    z = np.vstack([x[0] for x in events])[19:]
    score = []
    for a, b in intervals(z[:, 1] > 0):
        if not a or z[a, 2] <= 0 or a > 340:
            continue
        rise = z[a:b, 0].max() - z[a - 1, 0]
        distance = (events[b // 20][3] - events[0][3]) @ u
        value = min(1.4, (b - a) / 110.0) + min(1.6, max(0.0, rise) / 0.011) + min(0.6, distance * 4.0)
        value += min(0.6, z[a:b, 2].max() * 20.0)
        score.append(value)
    # Keep pressure on the very first support loss even for a run
    # containing many separate contacts. Also train for a controlled
    # hop in the requested direction. Only the benchmark grants credit.
    cost = -max(score, default=0.0) - (score[0] if score else 0.0)
    cost += np.mean([x[2] for x in events]) * 0.23 + max(0.0, 0.06 - min(x[1] for x in events)) * 140.0
    cost += max(0.0, plant.summary[1] - 0.004) * 1000.0
    return float(cost)


def evaluate(job):
    p, items = job
    code = dict(base, momentum=p)
    scores = [trial(code, e) for e in items]
    return float(0.8 * np.mean(scores) + 0.2 * np.quantile(scores, 0.88))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        recover=(2.5, 8.0),
        power=(2.5, 5.4),
        catch=(0.008, 0.065),
        tuck=(0.05, 0.081),
        coast=(-0.01, 0.044),
        lag=(0.4, 1.0),
        gait=(0.0, 1.0),
        level=(-0.02, 0.37),
        squat=(-0.006, 0.013),
        travel=(-0.014, 0.035),
        keep=(0.0, 0.63),
        free=(0.0, 0.51),
        taper=(0.6, 2.6),
        load=(-0.02, 0.07),
        rear=(-0.065, 0.038),
        sync=(0.0, 1.0),
        kick=(-0.02, 0.059),
        pitch=(0.092, 0.119),
        ramp=(-0.013, 0.016),
        balance=(-0.021, 0.021),
        knee=(-0.098, -0.064),
    )
    mean = [
        7.0,
        4.0,
        0.028,
        0.069,
        0.019,
        0.9,
        0.4,
        0.12,
        0.002,
        0.01,
        0.08,
        0.03,
        1.4,
        0.02,
        -0.014,
        0.52,
        0.012,
        0.108,
        0.002,
        0.0,
        -0.079,
    ]
    optimize(args, bounds, mean, evaluate, make, init)
