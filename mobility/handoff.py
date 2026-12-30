"""Separate desired speed from the time needed to change footfall patterns."""

import numpy as np
from .pilot import settings
from .search import options, optimize
from .plant import Plant
from . import middle


def transition(g, p, speed):
    control = p["handoff"]
    high = getattr(g, "trotting", False)
    g.trotting = speed > control["entry"] - (control["band"] if high else 0.0)
    old = getattr(g, "enter", 0.0)
    if g.trotting:
        g.enter = min(1.0, old + control["up"])
    else:
        g.enter = max(0.0, old - control["down"]) if speed > 0.365 else 0.0
    if speed <= 0.365:
        return p, 0.0, 0.0
    # Interpolate the gait parameters for the walking phase pattern,
    # then transition in time to the distinct alternating-pairs pattern.
    ratio = g.enter
    weight = min(1.0, (speed - 0.365) / control["width"])
    mid = p["middle"]
    q = p.copy()
    for k, x in mid["gait"].items():
        start = p.get(k, 0.125 if k == "stride" else 0.0)
        q[k] = start + weight * (x - start)
    q["balance"] = np.asarray(p["balance"]) + weight * (np.asarray(mid["balance"]) - p["balance"])
    if "walk_params" in q:
        q["walk_params"] = {k: x * (1.0 - weight) for k, x in p["walk_params"].items()}
    if "jog" in p and speed > 0.49:
        from .jog import blend

        blend(q, speed)
    if ratio:
        lower = min(1.0, max(0.0, (0.97 - speed) / 0.24))
        for k, x in p["fast"].items():
            if "cruise" in p and k in p["cruise"]:
                x += lower * (p["cruise"][k] - x)
            start = q.get(k, x)
            q[k] = start + ratio * (x - start)
        q["balance"] += ratio * (np.asarray(p["speed_balance"]) - q["balance"])
    return q, ratio, min(1.0, (speed - 0.365) / 0.29)


def compose(base, p=None):
    cfg = dict(entry=0.57, band=0.024, up=0.5, down=0.55, width=0.124)
    if p is not None:
        p = p.copy()
        cfg["width"] = p.pop("width")
        b = [p.pop(x) for x in ("c2", "s2", "c3", "s3", "c7", "s7", "c8", "s8")]
        coef = b[:4] + [0.0, 0.0] + b[4:]
        base = dict(base, middle=dict(gait=p, balance=coef))
    return dict(base, handoff=cfg)


def init():
    middle.base = settings("puppet9")
    middle.plant = Plant()


def make(r, n):
    return [
        (r.uniform(-np.pi, np.pi), r.uniform(0.385, 0.56), r.uniform(-0.018, 0.018, 15))
        for _ in range(n)
    ]


def score(job):
    p, items = job
    code = compose(middle.base, p)
    values = [middle.episode(code, e) for e in items]
    return float(np.mean(values) + 0.17 * np.quantile(values, 0.87))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        freq=(2.41, 3.25),
        lift=(0.009, 0.021),
        height=(0.074, 0.091),
        radius=(0.228, 0.254),
        gyro=(-0.024, 0.064),
        gain=(0.977, 1.18),
        duty=(0.504, 0.668),
        lead=(-0.063, 0.003),
        margin=(0.018, 0.082),
        curve=(0.77, 1.5),
        feed=(0.0, 0.31),
        blend=(0.05, 0.52),
        stride=(0.099, 0.148),
        skew=(-0.027, 0.008),
        c2=(-0.0035, 0.001),
        s2=(-0.008, -0.003),
        c3=(-0.001, 0.004),
        s3=(-0.0035, 0.002),
        c7=(-0.001, 0.003),
        s7=(-0.002, 0.002),
        c8=(-0.002, 0.001),
        s8=(-0.001, 0.003),
        width=(0.06, 0.20),
    )
    start = dict(settings("mid1"), width=0.13, c7=0.001, s7=0.0, c8=-0.0005, s8=0.00083)
    optimize(args, bounds, [start[k] for k in bounds], score, make, init)
