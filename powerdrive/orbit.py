"""Four phased elliptical foot paths with a flattened stance velocity."""

import numpy as np


def paths(g, p, v, omega):
    speed = np.linalg.norm(v)
    u = v / speed
    normal = np.array([-u[1], u[0]])
    fore = g.radial @ u
    port = g.radial @ normal
    near = int(np.argmax(abs(fore)))
    old = getattr(g, "spare", near)
    if abs(fore[old]) + 0.016 >= abs(fore[near]):
        near = old
    g.spare = near
    order = (np.arange(5) - near) % 5
    phase = np.array([0.0, 0.0, 0.5, p["offset"], p["offset"] + 0.5])[order]
    phi = (phase + g.phase) * 2 * np.pi
    travel = -np.sin(phi) * (1 + p["flat"] * (1.0 - np.cos(phi))) / (2 * np.pi * p["freq"])
    center = (np.sign(fore) * p["length"])[:, None] * u + (np.sign(port) * p["width"])[:, None] * normal
    blend = p["orbit"] * min(1.0, speed / 0.85)
    center = (1 - blend) * g.radial * p["radius"] + center * blend
    center[near] = g.radial[near] * p["radius"]
    vel = p["gain"] * v + omega * center[:, ::-1] * [-1, 1]
    xy = center + travel[:, None] * vel
    xy[near] = center[near] + p["shorten"] * travel[near] * vel[near]
    h = 0.5 * (1 - np.cos(phi + p["angle"]))
    z = p["height"] - p["lift"] * h ** p["curve"]
    z += p["preload"] * np.sin(2 * phi) + p["react"] * np.cos(2 * phi)
    z[near] = p["height"] - p["tuck"]
    return xy, z
