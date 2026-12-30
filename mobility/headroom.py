"""Allocate steering effort to shoulders with available torque at their current speed."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from . import support
from .plant import Plant


def adjust(d, target):
    p = d.params["headroom"]
    g = d.gait
    weight = np.clip((np.linalg.norm(g.velocity[:2]) - 0.565) / 0.20, 0.0, 1.0)
    if not weight:
        return
    q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    ref = d.reference[::3]
    requested = target[::3] - ref
    speed = dq[:, 0]
    # Estimate remaining yaw torque from the servo's own reference.
    raw = 35.0 * (ref + np.clip(requested, -0.12, 0.12) - q[:, 0]) - 0.65 * speed
    limit = 2.5 * (1.0 - np.clip(np.sign(raw) * speed / 6.0, 0.0, 1.0))
    excess = (raw - np.clip(raw, -limit, limit)) / 35.0
    loaded = np.asarray(d.samples["switches"]["value"])
    share = np.maximum(0.05, 1.0 - abs(speed) / 6.0) * (1.0 + p["pressure"] * loaded)
    share /= share.sum()
    # Preserve the requested turn while redistributing the effort.
    gyro = d.samples["imu"]["value"][5] - g.velocity[2]
    correction = excess * (p["free"] + loaded * p["grip"])
    net = correction.sum() * p["share"] + p["rate"] * np.clip(gyro, -1.0, 1.0)
    rate = speed - getattr(g, "shoulders", speed)
    g.shoulders = speed.copy()
    trim = share * net - correction + rate * p["anticipate"]
    target[::3] += weight * np.clip(trim, -0.03, 0.03)


def init():
    support.plant = Plant()
    support.base = settings("drive10")


def score(job):
    p, items = job
    code = dict(support.base, headroom=p)
    vals = [support.trial(code, x) for x in items]
    return float(np.mean(vals) + 0.13 * np.quantile(vals, 0.9))


if __name__ == "__main__":
    bounds = dict(
        free=(-0.22, 0.65),
        grip=(-0.45, 0.36),
        pressure=(-0.91, 2.0),
        share=(0.03, 1.25),
        rate=(-0.015, 0.057),
        anticipate=(-0.002, 0.002),
    )
    optimize(options(), bounds, [0.08, 0.01, 0.3, 0.85, 0.005, 0.0], score, support.make, init)
