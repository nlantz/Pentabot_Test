"""Coordinate the planted and returning legs through deceleration after a jump press."""

import numpy as np
from . import coast
from .search import optimize, options


def push(d, age, sign):
    p = d.params["gather"]
    g = d.gait
    h = d.params["height"]
    r = d.params["radius"]
    k = round(p["period"])
    u = min(1.0, (age + 1.0) / k)
    t = max(0, age + 1 - k)
    if age == 0:
        q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
        d.release_origin = d.reference.reshape(5, 3).copy()
        d.release_contact = np.asarray(d.samples["switches"]["value"])
        d.release_residual = d.release_origin - q
        d.release_rate = dq.copy()
        d.release_velocity = g.velocity.copy()
    if t > 3:
        return g.ik(r * g.radial, p["catch"], sign)
    if not t:
        # Hermite return starts in the current motion and ends with
        # all feet stationary. The brakes on each leg share a slew budget.
        trim = p["keep"] * d.release_velocity[:2]
        steady = g.ik(r * g.radial - trim, h + p["bend"], sign).reshape(5, 3)
        start = d.release_origin - p["lag"] * d.release_residual
        w = u * u * (3.0 - 2.0 * u)
        gap = u * (1.0 - u) ** 2 * k * 0.02
        rate = d.release_rate * gap
        hold = (p["speed"] * d.release_contact + p["swing"] * (1.0 - d.release_contact))[:, None]
        target = start * (1.0 - w) + steady * w + hold * rate
        level = g.radial @ np.array(d.samples["imu"]["value"][:2])
        target[:, 1] += (
            sign * (p["down"] + p["ground"] * d.release_contact + p["tilt"] * level) * np.sin(np.pi * u)
        )
        delta = target - d.reference.reshape(5, 3)
        scale = np.minimum(1.0, d.config["slew"] / np.maximum(1.0e-6, np.max(abs(delta), axis=1)))
        d.gathered = d.reference.reshape(5, 3) + delta * scale[:, None]
        return d.gathered.ravel()
    pose = d.gathered.copy()
    pose[:, 1] += sign * t * (p["pitch"] + p["slope"] * (t - 2.0))
    pose[:, 2] += sign * t * p["knee"]
    return pose.ravel()


def score(job):
    p, batch = job
    code = dict(coast.base, gather=p)
    costs = [coast.trial(code, item) for item in batch]
    return float(np.mean(costs))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        period=(5.0, 8.45),
        keep=(-0.026, 0.035),
        bend=(-0.004, 0.011),
        lag=(-0.2, 0.37),
        speed=(0.35, 1.25),
        swing=(-0.1, 0.88),
        down=(-0.008, 0.047),
        ground=(-0.015, 0.03),
        tilt=(-0.55, 0.73),
        pitch=(0.089, 0.114),
        slope=(-0.009, 0.009),
        knee=(-0.089, -0.052),
        catch=(0.065, 0.084),
    )
    mean = [8.0, 0.0, 0.002, 0.0, 1.0, 0.5, 0.008, 0.002, 0.0, 0.103, 0.003, -0.076, 0.075]
    optimize(args, bounds, mean, score, coast.make, coast.init)
