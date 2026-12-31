"""Shorten only the longitudinal span of the walking stance."""

import numpy as np


def shorten(d, action, settings):
    g = d.gait
    v = g.velocity[:2]
    speed = np.linalg.norm(v)
    if speed < 1e-5:
        return action
    pitch = d.reference[1::3] + d.config["slew"] * action[1::3]
    knee = d.reference[2::3] + d.config["slew"] * action[2::3]
    fore = g.radial @ (v / speed)
    weight = np.clip(speed / 0.206, 0, 1) * (1 - min(abs(g.velocity[2]), 1))
    offset = (
        settings["front"] * np.maximum(0.0, fore) ** settings["shape"]
        + settings["back"] * np.maximum(0.0, -fore) ** settings["shape"]
    ) * weight
    # Inverse planar Jacobian. Preserve depth as a foot retracts.
    denom = 0.15 * np.maximum(0.44, np.sin(knee))
    dp = -np.cos(pitch + knee) * offset / denom
    dk = (np.cos(pitch + knee) + np.cos(pitch)) * offset / denom
    q = (d.reference + action * d.config["slew"]).reshape(5, 3)
    q[:, 1] += dp
    q[:, 2] += dk
    desired = np.clip(q.ravel(), *d.limits.T)
    d.previous = np.clip((desired - d.reference) / d.config["slew"], -1, 1)
    return d.previous.copy()
