"""Two alternating diagonal pairs chosen relative to the requested motion."""

import numpy as np


def paired(g, p, v, omega, phase, strength):
    axis = v / np.linalg.norm(v)
    fore = g.radial @ axis
    side = g.tangent @ axis
    near = int(np.argmax(np.abs(fore)))
    # Keep the support assignment through small steering changes.
    last = getattr(g, "spare", near)
    if abs(fore[last]) + 0.025 >= abs(fore[near]):
        near = last
    g.spare = near
    order = (np.arange(5) - near) % 5
    timing = (phase + 0.5 * (order % 2) + p["split"] * (order >= 3)) % 1.0
    duty = p["duty"]
    swing = np.clip((timing - duty) / (1 - duty), 0.0, 1.0)
    along = (duty * 0.5 - timing + swing) / p["freq"]
    # Rotate each stroke plane toward transverse. The fifth leg has
    # the weakest yaw leverage and uses a shorter radial stroke.
    rot = -np.arctan2(fore, abs(side)) * np.sign(side) * p["splay"]
    rot[near] = 0.0
    normal = g.radial * np.cos(rot[:, None]) + g.tangent * np.sin(rot[:, None])
    neutral = g.mount * g.radial + (p["radius"] - g.mount) * normal
    d = (timing - duty + p["margin"] + p["lead"]) % 1.0
    lift = np.sin(np.pi * np.minimum(d / (1 - duty + 2 * p["margin"]), 1.0)) ** p["curve"]
    delta = along[:, None] * (p["gain"] * v + omega * neutral[:, ::-1] * [-1.0, 1.0])
    delta[near] *= p["shorten"]
    down = p["height"] - lift * p["lift"]
    down[near] -= p["tuck"]
    if "bounce_sin" in p:
        # Counter the vertical oscillation measured twice per cycle.
        down += p["bounce_sin"] * np.sin(4 * np.pi * phase) + p["bounce_cos"] * np.cos(
            4 * np.pi * phase
        )
        down += p["load_shift"] * fore * np.cos(2 * np.pi * timing)
        down[near] = (
            p["height"]
            - p["tuck"]
            - p["extra_lift"]
            * np.sin(np.pi * min(1.0, ((timing[near] - p["extra_phase"]) % 1) / 0.44)) ** 2
        )
    return neutral + delta, down
