"""Rounded stroke reversals with a shorter, double-cadence fore/aft leg."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from . import overlap


def relay(g, p, v, omega, phase, sign):
    a = p["relay"]
    axis = v / np.linalg.norm(v)
    fore = g.radial @ axis
    side = g.tangent @ axis
    nearest = int(np.argmax(abs(fore)))
    last = getattr(g, "spare", nearest)
    if abs(fore[last]) + 0.025 >= abs(fore[nearest]):
        nearest = last
    g.spare = nearest
    order = (np.arange(5) - nearest) % 5
    # Interleave the short sweep with the slower diagonal pairs.
    time = phase + 0.5 * (order % 2) + a["lag"] * (order > 2)
    time[nearest] = phase * 2 + a["step"]
    angle = (time - 0.25) * 2 * np.pi
    rate = np.full(5, p["freq"])
    rate[nearest] *= 2.0
    # A rounded triangle has unit center velocity in stance. Its
    # derivatives remain finite at swing reversal.
    shape = a["sharp"]
    path = -np.arcsin(shape * np.sin(angle)) / (2 * np.pi * shape * rate)
    path[nearest] *= a["short"]
    swivel = -np.arctan2(fore, abs(side)) * np.sign(side) * a["rotate"]
    swivel[nearest] = 0.0
    normal = g.radial * np.cos(swivel[:, None]) + g.tangent * np.sin(swivel[:, None])
    center = g.mount * g.radial + (p["radius"] - g.mount) * normal
    travel = path[:, None] * (p["gain"] * v + omega * center[:, ::-1] * [-1, 1])
    radial = np.sum(normal * travel, axis=1)
    travel -= a["relax"] * radial[:, None] * normal
    # Compensate some of the servo deflection toward the load-bearing
    # part of the step. Only the existing pitch and knee targets change.
    cycle = angle + a["advance"]
    swing = 0.5 * (1.0 - np.tanh(a["slope"] * (np.cos(cycle) + a["width"])))
    down = p["height"] - p["lift"] * swing + a["load"] * np.sin(angle)
    down[nearest] = p["height"] - a["relief"] - a["tip"] * swing[nearest]
    down += a["trim"] * fore + a["common"] * np.cos(phase * 4 * np.pi + a["phase"])
    return g.ik(center + travel, down, sign)


def compose(p):
    fast = {k: p[k] for k in ("height", "lift", "gain", "gyro", "feed", "radius")}
    fast["freq"] = 50 / round(p["ticks"])
    return dict(settings("puppet9"), fast=fast, relay=p, speed_balance=[0.0] * 10)


def score(job):
    p, batch = job
    config = compose(p)
    losses = np.array([overlap.trial(config, sample) for sample in batch])
    return float(0.85 * losses.mean() + 0.15 * np.quantile(losses, 0.9))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        ticks=(12.0, 22.0),
        height=(0.079, 0.114),
        lift=(0.006, 0.03),
        gain=(0.95, 1.34),
        gyro=(-0.05, 0.185),
        feed=(0.05, 0.64),
        radius=(0.245, 0.28),
        sharp=(0.81, 0.9999),
        lag=(-0.13, 0.13),
        step=(0.0, 1.0),
        short=(0.37, 1.08),
        rotate=(0.4, 1.0),
        relax=(-0.03, 0.45),
        advance=(-0.81, 0.33),
        slope=(0.83, 5.0),
        width=(-0.44, 0.54),
        load=(-0.008, 0.008),
        relief=(-0.008, 0.013),
        tip=(0.003, 0.022),
        trim=(-0.004, 0.004),
        common=(-0.004, 0.004),
        phase=(-3.14, 3.14),
    )
    mean = [
        16.0,
        0.094,
        0.018,
        1.08,
        0.047,
        0.41,
        0.266,
        0.987,
        0.0,
        0.75,
        0.71,
        0.80,
        0.025,
        -0.32,
        2.0,
        0.03,
        0.0,
        0.003,
        0.012,
        0.0,
        0.002,
        0.0,
    ]
    optimize(args, bounds, mean, score, overlap.make, overlap.init)
