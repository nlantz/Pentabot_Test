"""Stagger a full stance stroke on each leg, using the successful slow walk as a prior."""

import numpy as np


def paths(d, p, v, omega):
    g = d.gait
    phase = (g.phase + np.arange(5) * 0.4) % 1.0
    duty = p["duty"]
    swing = np.clip((phase - duty) / (1.0 - duty), 0.0, 1.0)
    swing += p["blend"] * swing * (1.0 - swing) * (2 * swing - 1.0)
    along = (0.5 * duty - phase + swing) / p["freq"]
    u = v / np.linalg.norm(v)
    fore = g.radial @ u
    side = g.tangent @ u
    angle = -p["splay"] * fore * side
    normal = g.radial * np.cos(angle[:, None]) + g.tangent * np.sin(angle[:, None])
    center = g.mount * g.radial + (p["radius"] - g.mount) * normal
    speed = v * p["gain"] + omega * center[:, ::-1] * [-1.0, 1.0]
    dist = speed * along[:, None]
    xy = center + dist - p["radial"] * (dist * normal).sum(axis=1)[:, None] * normal
    width = 1.0 - duty + 2 * p["margin"]
    x = (phase - duty + p["margin"] + p["lead"]) % 1.0
    lift = np.sin(np.pi * np.minimum(1.0, x / width)) ** p["curve"]
    z = p["height"] - p["lift"] * lift + p["front"] * fore
    a = 2 * np.pi * phase
    z += p["bend"] * np.cos(a) + p["bend2"] * np.sin(a)
    z += p["see"] * np.cos(a) * fore
    if "bridge_sin" in p:
        imu = np.asarray(d.samples["imu"]["value"])
        tilt = xy @ imu[:2]
        rate = xy[:, 1] * imu[3] - xy[:, 0] * imu[4]
        z += np.clip(p["plane"] * tilt + p["angular"] * rate, -0.004, 0.004)
        # Five legs, five handovers. The body motion repeats more
        # frequently than any individual leg trajectory.
        z += p["bridge_sin"] * np.sin(5 * a) + p["bridge_cos"] * np.cos(5 * a)
        z += p["outside"] * np.sin(a) * side
        xy += p["align"] * np.sin(a[:, None]) * g.tangent
    return xy, z


def blend(p, speed):
    # Mix the two five-leg gaits continuously across stick magnitudes.
    if "meter" in p and speed > 0.80 + 1e-8:
        a = min(1.0, (speed - 0.80) / 0.20)
        if a >= 1.0 - 1.0e-8:
            return p["meter"]
        return {k: p["brisk"].get(k, 0.0) * (1 - a) + v * a for k, v in p["meter"].items()}
    a = np.clip((speed - 0.60) / 0.20, 0.0, 1.0)
    if a <= 1.0e-8:
        return p["jog"]
    if a >= 1.0 - 1.0e-8:
        return p["brisk"]
    return {k: v + a * (p["brisk"][k] - v) for k, v in p["jog"].items()}
