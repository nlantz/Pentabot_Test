"""Match elbow extension with knee flexion from a loaded inverted rest."""

import numpy as np
from . import rest
from .search import optimize, options
from .pilot import settings
from .plant import Plant
from .pivot import make


def extend(d, age, v):
    from .perch import crouch

    p = d.params["perch"]
    q = crouch(d.gait, p).reshape(5, 3)
    t = age + 1
    n = round(p["period"])
    if t > n:
        return q.ravel()
    x = t / n
    # The lower link can remain close to horizontal while the elbow
    # depresses. The toe and elbow use the same stock actuators.
    hip = p["press"] * t + p["preload"] + p["rise"] * x * x
    angle = p["bias"] + p["slope"] * x + p["arch"] * np.sin(x * np.pi)
    wave = np.cos(d.gait.angle * 2.0) * p["pair"] * x
    q[:, 1] -= hip + wave
    q[:, 2] += hip + angle
    q[:, 0] -= p["sweep"] * x * (d.gait.tangent @ v)
    return q.ravel()


def init():
    rest.plant = Plant()
    rest.base = settings("drive1")


def evaluate(job):
    p, batch = job
    code = dict(rest.base, perch=p)
    loss = [rest.measure(code, x) for x in batch]
    return float(np.mean(loss) + 0.13 * np.quantile(loss, 0.86))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        elbow=(0.395, 0.66),
        angle=(0.032, 0.143),
        period=(3.1, 7.6),
        press=(0.053, 0.12),
        preload=(-0.054, 0.031),
        rise=(-0.095, 0.086),
        bias=(-0.068, 0.017),
        slope=(-0.195, 0.051),
        arch=(-0.052, 0.064),
        pair=(-0.035, 0.035),
        sweep=(0.056, 0.128),
    )
    optimize(
        args,
        bounds,
        [0.495, 0.076, 4.0, 0.1, -0.018, 0.01, -0.013, -0.07, -0.025, 0.013, 0.104],
        evaluate,
        make,
        init,
    )
