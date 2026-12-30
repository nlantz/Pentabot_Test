"""Transfer from a stride into a driver-directed jump with little pause."""

from . import planting
from .pilot import settings
from .search import options, optimize
from .plant import Plant
import numpy as np


def extend(d, age, sign, v):
    g = d.gait
    p = d.params["spring"]
    r = d.params["radius"]
    h = d.params["height"]
    if not age:
        q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
        d.spring_anchor = d.reference.reshape(5, 3).copy()
        d.spring_delta = d.spring_anchor - q
        d.spring_contact = np.asarray(d.samples["switches"]["value"])
        d.spring_rate = dq.copy()
    t = age + 1
    wind = round(p["wind"])
    length = round(p["extend"])
    if t > wind + length:
        return g.ik(g.radial * r + p["reach"] * v, p["catch"], sign)
    # Keep the loaded feet travelling with the approach. Return the
    # unloaded feet to a neutral stance over the first part of the push.
    contact = d.spring_contact
    u = min(1.0, t / max(1.0, wind))
    z = max(0.0, (t - wind) / length)
    follow = np.clip(
        (contact * p["planted"] + (1.0 - contact) * p["free"]) * u + z * p["release"], 0.0, 1.0
    )
    travel = (g.velocity[:2] + g.tangent * g.velocity[2] * r) * p["brake"]
    demand = g.ik(r * g.radial - travel * u - p["sweep"] * v * z, h + p["drop"], sign).reshape(5, 3)
    origin = d.spring_anchor - p["lag"] * d.spring_delta
    origin += d.spring_rate * min(2.0, t) * p["rate"] * 0.02
    pose = origin + (demand - origin) * follow[:, None]
    pose[:, 1] += sign * (
        p["pre"] * u
        + p["pressure"] * contact * (1.0 - z)
        + length * z * (p["hip"] + p["accel"] * (z - 0.5))
    )
    pose[:, 2] += sign * (p["knee"] * length * z + p["load"] * u)
    return pose.ravel()


def init():
    planting.plant = Plant()
    planting.base = settings("rebound2")


def make(r, n):
    samples = []
    for i in range(n):
        a = r.uniform(-np.pi, np.pi)
        v = r.uniform(0.17, 0.5)
        turn = r.uniform(-1.0, 1.0) if i % 4 == 0 else 0.0
        samples.append(
            (
                a,
                v,
                turn,
                int(r.integers(10, 52)),
                r.uniform(-0.018, 0.018, 15),
                r.uniform(-0.025, 0.025, 3),
                r.uniform(0.20, 0.71),
            )
        )
    return samples


def evaluate(job):
    p, items = job
    code = dict(planting.base, spring=p)
    return float(np.mean([planting.episode(code, item) for item in items]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        wind=(0.1, 5.2),
        extend=(2.0, 5.0),
        reach=(0.018, 0.072),
        catch=(0.061, 0.088),
        planted=(0.0, 0.64),
        free=(0.26, 1.0),
        release=(-0.21, 0.55),
        brake=(-0.025, 0.076),
        sweep=(0.003, 0.045),
        drop=(0.003, 0.028),
        lag=(-0.3, 0.52),
        rate=(-0.21, 0.82),
        pre=(0.0, 0.059),
        pressure=(-0.04, 0.037),
        hip=(0.078, 0.119),
        accel=(-0.021, 0.035),
        knee=(-0.104, -0.051),
        load=(-0.044, 0.02),
    )
    mean = [
        2.0,
        3.0,
        0.034,
        0.071,
        0.24,
        0.68,
        0.1,
        0.024,
        0.015,
        0.018,
        0.18,
        0.35,
        0.031,
        0.001,
        0.101,
        0.009,
        -0.082,
        -0.009,
    ]
    optimize(args, bounds, mean, evaluate, make, init)
