"""Load an inverted leg through knee reversal, then pulse and catch relative to the encoders."""

import numpy as np
from .pilot import settings
from .plant import Plant
from .search import optimize, options
from .pivot import make
from . import rest


def press(d, q, age, v):
    p = d.params["rollout"]
    measured, speed = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    phase = age + 1
    t = phase / round(p["drive"])
    if age == 0:
        d.press_origin = measured.copy()
        d.press_rate = speed.copy()
    origin = d.press_origin
    # A partly rolled-over leg has a low moment arm in the radial
    # direction. Move the hip during the knee sweep to hold the tip down.
    k = origin[:, 2]
    middle = origin[:, 1] + 0.5 * k
    contact = np.asarray(d.samples["switches"]["value"])
    tilt = d.gait.radial @ np.array(d.samples["imu"]["value"][:2])
    q = q.copy()
    weight = min(1.0, t)
    rate = d.press_rate[:, 2]
    q[:, 2] = k + p["follow"] * rate * 0.02 * min(phase, 3) + p["curl"] * min(phase, round(p["drive"]))
    theta = middle - p["preload"] - p["stroke"] * weight ** p["exponent"]
    theta += p["offset"] * np.cos(2 * d.gait.angle) * np.sin(np.pi * weight)
    theta += p["level"] * tilt
    theta += p["load"] * (contact - 1.0)
    q[:, 1] = theta - 0.5 * q[:, 2]
    q[:, 0] -= p["sweep"] * weight * (d.gait.tangent @ v)
    if t > 1:
        fold = phase - round(p["drive"])
        q[:, 2] -= p["bend"] * fold
        q[:, 1] = np.minimum(theta + p["retract"] * fold, -p["catch"]) - 0.5 * q[:, 2]
    return q.ravel()


def init():
    rest.plant = Plant()
    rest.base = settings("puppet9")


def evaluate(job):
    p, batch = job
    code = dict(rest.base, rollout=p)
    values = [rest.measure(code, item) for item in batch]
    return float(0.85 * np.mean(values) + 0.15 * np.quantile(values, 0.86))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        drive=(3.0, 9.0),
        follow=(0.0, 1.8),
        curl=(-0.094, 0.025),
        preload=(0.012, 0.106),
        stroke=(0.085, 0.394),
        exponent=(0.65, 2.7),
        offset=(-0.057, 0.057),
        level=(-0.47, 1.2),
        load=(-0.06, 0.045),
        sweep=(0.04, 0.19),
        bend=(0.043, 0.152),
        retract=(0.05, 0.185),
        catch=(0.194, 0.32),
    )
    mean = [5.0, 0.78, -0.025, 0.05, 0.205, 1.7, 0.009, 0.35, -0.012, 0.12, 0.11, 0.094, 0.249]
    optimize(args, bounds, mean, evaluate, make, init)
