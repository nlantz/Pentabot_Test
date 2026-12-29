"""Study whether a smoother elbow-to-foot transfer permits an inverted launch."""

import numpy as np
from scipy.spatial.transform import Rotation
from workbench.driver import Command
from .plant import Plant
from .pilot import settings
from .search import optimize, options


def turn_over(g, q, p):
    # Decelerate each knee on approach to tip loading. The pitch servo
    # then rolls the hip over the loaded foot as the knee passes straight.
    k = q[:, 2]
    delta = np.exp(-(((k - p["impact"]) / p["width"]) ** 2))
    amount = p["speed"] + delta * (p["cushion"] - p["speed"])
    knee = k - amount
    mean = np.maximum(0.48, np.cos(0.5 * k))
    elbow = -p["elbow"]
    hip = -np.arcsin(p["depth"] / mean) - 0.5 * (k - p["lead"])
    hip = np.maximum(elbow, hip)
    hip += p["pair"] * np.cos(2 * g.angle) * delta
    return np.stack((k * 0.0, hip, knee), axis=1).ravel()


def extend(d, q, age):
    p = d.params["pivot"]
    progress = age + 1
    wind = round(p["wind"])
    length = round(p["duration"])
    extension = min(length, max(0, progress - wind))
    pull = max(0, progress - wind - length)
    target = q.copy()
    target[:, 2] -= p["continue"] * min(wind, progress) + extension * p["knee"] + pull * 0.12
    reference = q[:, 1] + 0.5 * q[:, 2]
    bias = min(1.0, progress / max(1.0, wind)) if wind else 0.0
    theta = reference * (1.0 - bias) - p["depth"] * bias
    theta -= extension * (p["slope"] + p["ramp"] * (extension / length - 0.5))
    theta = np.minimum(theta + p["retract"] * pull, -p["catch"])
    target[:, 1] = theta - 0.5 * target[:, 2]
    return target.ravel()


def init():
    global base, plant
    base = settings("puppet7")
    plant = Plant()


def make(r, n):
    return [
        (
            r.uniform(-0.025, 0.025, 2),
            int(r.integers(15, 25)),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(0.002, 0.009),
        )
        for _ in range(n)
    ]


def measure(config, item):
    tilt, ticks, noise, clearance = item
    quat = Rotation.from_euler("ZYX", [0.0, tilt[0], np.pi + tilt[1]]).as_quat()[[3, 0, 1, 2]]
    plant.reset(config, pose=plant.w.neutral + noise, orientation=quat, clearance=clearance)
    tr = []
    data = plant.w.data
    for i in range(-ticks, 32):
        plant.act(Command(0.02 * (ticks + i), jump=i == 0))
        if i == 0 and plant.driver.active != "launch":
            return 5.0
        tr.append(
            (plant.summary[62:].reshape(-1, 3).copy(), data.qpos[2], np.linalg.norm(data.qvel[3:5]))
        )
    z = np.vstack([r[0] for r in tr])
    first = ticks * 20
    floor = z[:, 1] == 0
    points = np.flatnonzero(floor[:-1] & ~floor[1:] & (z[1:, 2] > 0)) + 1
    starts = points[points >= first]
    if not len(starts):
        return 4.8
    a = starts[0]
    b = next((i for i in range(a + 1, len(z)) if floor[i]), len(z))
    rise = z[a:b, 0].max() - z[a - 1, 0]
    loss = max(0.012 - rise, 0) * 95 + max(0.0, 85 - b + a) * 0.016 - min(0.035, rise) * 12
    # A smooth transfer avoids a gap before upward momentum has built up.
    loss += max(0.0, 75 - a + first) * 0.009 + min(0.4, np.sum(~floor[first - 60 : first]) * 0.015)
    loss += max(0.055 - min(r[1] for r in tr), 0.0) * 90 + np.mean([r[2] for r in tr]) * 0.064
    loss += max(0, plant.summary[1] - 0.004) * 1000
    return float(loss)


def evaluate(job):
    p, batch = job
    config = dict(base, pivot=p)
    losses = [measure(config, s) for s in batch]
    return float(np.mean(losses) + 0.1 * np.max(losses))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        speed=(0.17, 0.37),
        cushion=(0.08, 0.27),
        impact=(0.29, 0.73),
        width=(0.12, 0.57),
        depth=(0.249, 0.348),
        lead=(-0.038, 0.19),
        elbow=(0.365, 0.515),
        pair=(-0.05, 0.05),
        wind=(0.0, 3.2),
        duration=(2.0, 5.2),
        slope=(0.055, 0.152),
        ramp=(-0.06, 0.1),
        knee=(-0.024, 0.116),
        retract=(0.074, 0.18),
        catch=(0.185, 0.301),
    )
    bounds["continue"] = (0.05, 0.12)
    mean = [
        0.32,
        0.16,
        0.49,
        0.28,
        0.29,
        0.1,
        0.414,
        0.01,
        1.0,
        4.0,
        0.117,
        -0.02,
        0.05,
        0.143,
        0.26,
        0.095,
    ]
    optimize(args, bounds, mean, evaluate, make, init)
