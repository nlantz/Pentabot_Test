"""A double-rate load-bearing sweep between the transverse pairs."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from .plant import Plant
from .support import wave
from . import support


def compose(base, p=None):
    src = settings("flowing")
    code = dict(base, **{k: src[k] for k in ("pressure", "fast", "speed_balance", "supports")})
    if p is not None:
        code["bridge_swing"] = p
    return code


def exchange(g, p, axis, timing, near, phase, fore, xy, down):
    # At the transfer between the two crossing pairs, shorten the
    # longitudinal stride and add an independent support on the radial leg.
    a = p["bridge_swing"]
    x = 2.0 * phase
    along = wave(a, "s", 7, x)
    bias = wave(a, "d", 7, x)
    height = wave(a, "h", 7, x)
    # Alternate left-right pressure with the orientation of the support pair.
    down += wave(a, "p", 7, timing) * fore + wave(a, "k", 7, timing)
    xy[near] = p["radius"] * g.radial[near] + axis * along
    down[near] = p["height"] + height + fore[near] * bias
    return xy, down


def init():
    support.plant = Plant()
    support.base = compose(settings("drive1"))


def score(job):
    p, items = job
    code = dict(support.base, bridge_swing=p)
    values = [support.trial(code, e) for e in items]
    return float(np.mean(values) + 0.18 * np.quantile(values, 0.85))


if __name__ == "__main__":
    bounds = {
        key + str(i): (-width, width)
        for key, width in (("s", 0.042), ("d", 0.005), ("h", 0.016), ("p", 0.003), ("k", 0.003))
        for i in range(7)
    }
    mean = (
        [0.021, 0.012, -0.001, -0.015, -0.023, -0.01, 0.014]
        + [0.0] * 7
        + [-0.003, -0.003, -0.002, -0.003, -0.009, -0.011, -0.009]
        + [0.0] * 14
    )
    optimize(options(), bounds, mean, score, support.make, init)
