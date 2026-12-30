"""A short, deliberate second press with front extension and unloading."""

import numpy as np
from .search import options, optimize
from . import kickoff
from .plant import Plant
from .pilot import settings


def extend(d, sign):
    from .maneuver import unit

    p = d.params["spring_wall"]
    g = d.gait
    u = unit(d.direction)
    radius = d.params["radius"]
    facing = g.radial @ u
    leading = facing > d.params["rebound"]["facing"]
    age = round((d.time - d.pushed) / 0.02)
    pitch = np.full(5, p["back"])
    xy = radius * g.radial
    if age < round(p["stroke"]):
        xy[leading] += p["align"] * radius * (u - g.radial[leading])
        xy[leading] += p["distance"] * u
        pitch[leading] = p["front"] + p["slope"] * age
    else:
        xy[leading] -= p["withdraw"] * u
        pitch[:] = p["catch"]
    pitch -= p["level"] * (xy @ np.array(d.samples["imu"]["value"][:2]))
    if d.params.get("elevated_reach") and sign < 0 and not getattr(g, "stood_up", False):
        from .high import inverse

        pitch[~leading] = d.params["high"]["height"]
        q = inverse(g, xy, np.clip(pitch, -0.10, 0.19))
        sign = 1
    else:
        q = g.ik(xy, np.clip(pitch, -0.10, 0.13), sign)
    # Let the true servo limit each extension. Advance the knee on
    # the pressing side to start unfolding before shoulder alignment.
    if age < round(p["stroke"]):
        q[2::3][leading] -= sign * p["open"]
    return q


def init():
    kickoff.plant = Plant()
    kickoff.base = settings("press1")


def score(job):
    p, batch = job
    code = dict(kickoff.base, spring_wall=p)
    return float(np.mean([kickoff.score(code, x) for x in batch]))


if __name__ == "__main__":
    bounds = dict(
        distance=(0.05, 0.155),
        align=(0.38, 0.99),
        front=(-0.067, 0.056),
        back=(0.008, 0.086),
        stroke=(1.5, 5.9),
        withdraw=(-0.025, 0.058),
        catch=(0.048, 0.092),
        level=(-0.32, 1.06),
        slope=(-0.026, 0.027),
        open=(-0.074, 0.19),
    )
    optimize(
        options(),
        bounds,
        [0.106, 0.76, -0.011, 0.052, 4.0, 0.0, 0.071, 0.22, 0.0, 0.024],
        score,
        kickoff.make,
        init,
    )
