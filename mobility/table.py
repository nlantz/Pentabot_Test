"""Brake on the current footprint and transfer weight vertically before liftoff."""

import numpy as np
from .search import options, optimize
from . import coast
from .pilot import settings
from .plant import Plant


def transfer(d, age, sign, params=None):
    g = d.gait
    p = d.params["table"] if params is None else params
    r = d.params["radius"]
    imu = np.asarray(d.samples["imu"]["value"])
    if not age:
        q = np.asarray(d.samples["encoders"]["value"][:15]).reshape(5, 3)
        yaw, hip, knee = q.T
        direction = g.radial * np.cos(yaw[:, None]) + g.tangent * np.sin(yaw[:, None])
        arm = 0.15 * (np.cos(hip) + np.cos(hip + knee))
        down = 0.15 * sign * (np.sin(hip) + np.sin(hip + knee))
        d.last_xy = g.radial * g.mount + direction * arm[:, None]
        d.last_down = down.copy()
        d.planted = np.asarray(d.samples["switches"]["value"])
        d.clearance = np.clip(np.max(d.last_xy @ imu[:2] + down * abs(imu[2])), 0.06, 0.10)
        d.begin_pose = d.reference.reshape(5, 3).copy()
    t = age + 1
    length = round(p["load"])
    extension = round(p["power"])
    u = min(1.0, t / length)
    impulse = max(0, t - length)
    if impulse > extension:
        return g.ik(r * g.radial, p["catch"], sign)
    if not impulse:
        velocity = g.velocity[:2] + d.last_xy[:, ::-1] * [-1.0, 1.0] * g.velocity[2]
        keep = d.planted * p["stance"] + (1.0 - d.planted) * p["swing"]
        xy = d.last_xy + u * (1.0 - keep[:, None]) * (r * g.radial - d.last_xy)
        xy -= velocity * p["brake"] * (2.0 - u) * u
        # Gravity projection and link dimensions estimate where each
        # unloaded tip would meet the plane through the current supports.
        down = d.clearance + p["bias"] - p["level"] * (xy @ imu[:2])
        down += p["preload"] * d.planted * (1.0 - u)
        fraction = np.minimum(1.0, u * p["fall"])
        down = d.last_down * (1.0 - fraction) + down * fraction
        pose = g.ik(xy, down, sign).reshape(5, 3)
        pose += (1.0 - u) * p["spring"] * (d.begin_pose - pose)
        # Preserve the path if one joint would outrun the others.
        now = d.reference.reshape(5, 3)
        delta = pose - now
        scale = np.minimum(1.0, d.config["slew"] / np.maximum(np.max(abs(delta), axis=1), 1.0e-6))
        d.ready = now + delta * scale[:, None]
        return d.ready.ravel()
    pose = d.ready.copy()
    x = impulse / extension - 0.5
    pose[:, 1] += sign * impulse * (p["hip"] + p["accel"] * x)
    pose[:, 2] += sign * impulse * (p["knee"] + p["curve"] * x)
    return pose.ravel()


def init():
    coast.base = settings("return1")
    coast.plant = Plant()


def score(job):
    p, batch = job
    policy = dict(coast.base, table=p)
    values = [coast.trial(policy, item) for item in batch]
    return float(np.mean(values))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        load=(3.2, 8.3),
        power=(2.2, 4.4),
        catch=(0.061, 0.086),
        stance=(0.48, 1.09),
        swing=(0.05, 1.0),
        brake=(0.002, 0.058),
        bias=(0.001, 0.013),
        level=(-0.32, 1.15),
        preload=(0.0, 0.014),
        fall=(0.77, 3.2),
        spring=(-0.07, 0.86),
        hip=(0.09, 0.115),
        accel=(-0.019, 0.024),
        knee=(-0.1, -0.058),
        curve=(-0.041, 0.017),
    )
    mean = [
        6.0,
        3.0,
        0.074,
        0.98,
        0.53,
        0.023,
        0.004,
        0.77,
        0.003,
        2.3,
        0.23,
        0.106,
        0.003,
        -0.078,
        -0.016,
    ]
    optimize(args, bounds, mean, score, coast.make, init)
