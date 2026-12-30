"""Counter the fast gait's body spin using a shared shoulder correction."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from .plant import Plant
from . import support


def correct(g, p, samples):
    rate = samples["imu"]["value"][5] - g.velocity[2]
    error = np.clip(rate, -1.35, 1.35)
    weight = np.clip((np.linalg.norm(g.velocity[:2]) - 0.56) / 0.23, 0.0, 1.0)
    last = getattr(g, "prior_error", 0.0)
    g.prior_error = error
    g.slow = getattr(g, "slow", 0.0) * (1.0 - p["band"]) + p["band"] * error
    g.actuated = getattr(g, "actuated", 0.0) * p["memory"] + error * 0.02
    local = np.asarray(samples["switches"]["value"])
    stiff = p["base"] + local * p["ground"]
    angle = stiff * error + p["trend"] * (error - last) + p["smooth"] * g.slow + p["trim"] * g.actuated
    return weight * np.clip(angle, -0.022, 0.022)


def init():
    support.plant = Plant()
    support.base = settings("ripple4")


def cost(job):
    p, items = job
    code = dict(support.base, damping=p)
    loss = [support.trial(code, x) for x in items]
    return float(np.mean(loss) + 0.17 * np.quantile(loss, 0.87))


if __name__ == "__main__":
    bounds = dict(
        band=(0.12, 0.79),
        memory=(0.43, 0.989),
        base=(-0.012, 0.019),
        ground=(-0.015, 0.015),
        trend=(-0.009, 0.009),
        smooth=(-0.014, 0.023),
        trim=(-0.16, 0.24),
    )
    optimize(options(), bounds, [0.37, 0.87, 0.002, 0.0, 0.0, 0.003, 0.022], cost, support.make, init)
