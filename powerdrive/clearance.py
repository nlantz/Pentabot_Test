"""Estimate available clearance on ordinary directional launches, offline only."""

import numpy as np
from .learn import first
from .plant import episode


def measure(p, key, i):
    frames = []
    history = []
    t = None
    projected = []
    for _, cmd, sim in episode(p, key, i):
        w = sim.w
        if cmd.jump:
            t = len(frames) * 20
            unit = w.data.xmat[1].reshape(3, 3)[:2, :2] @ np.asarray(cmd.move)
            unit /= np.linalg.norm(unit)
            origin = w.data.xpos[1, :2] - sim.trace[-1, 12:14] * 0.019
            ids = w.player
            sizes = w.model.geom_size[ids]
        if t is not None:
            pos = (w.data.geom_xpos[ids, :2] - origin) @ unit
            size = sizes[:, 0] + abs(w.data.geom_xmat[ids, 2:6:3] @ unit) * sizes[:, 1]
            projected.append(((pos - size).min(), (pos + size).max()))
        frames.append(sim.trace.copy())
        history.append(w.data.qpos[7:].copy())
        if t and len(frames) * 20 >= t + 1340:
            break
    r = np.vstack(frames)
    floor = r[:, 6] == 0
    k = t + first(floor[t - 1 : -1] & ~floor[t:] & (r[t:, 7] > 0), len(r) - t - 1)
    z = k + first(floor[k:], len(r) - k)
    low = r[t:, 7].reshape(-1, 20).min(axis=1)
    left, right = np.array(projected).T
    # Score the worst point as the entire footprint moves through a
    # range of distances. This is never credited as an obstacle pass.
    scores = []
    for x in [0.45, 0.5, 0.55]:
        edge = np.maximum(x - 0.04 - right, left - x - 0.04)
        margin = np.max(np.stack((low - 1.0, 2 * edge)), axis=0)
        scores.append(np.min(margin))
    air = r[k : max(z, k + 1)]
    rise = air[:, 5].max() - r[k - 1, 5]
    height = air[:, 7].max()
    tilt = np.arccos(np.clip(air[:, 9].min(), 0, 1))
    travel = (r[z - 1, 10:12] - origin) @ unit
    depth = r[:, 1].max() * 1000
    power = r[:, 0].sum() * 0.001
    jerk = np.sqrt(np.mean(np.diff(history, n=2, axis=0) ** 2) * len(history) / 110)
    stable = floor[-1] and np.linalg.norm(r[-1, 12:14]) < 0.2 and r[-1, 15] < 1 and abs(r[-1, 4]) < 0.35
    fine = (
        stable
        and depth < 6
        and power < 173
        and r[:, 8].max() < 1.22
        and jerk < 0.085
        and not np.any(r[k:, 18])
    )
    score = 10 * np.mean(scores) + 3 * min(1.0, travel) + 3 * height - 4 * abs(travel - 1) - tilt
    score += 1.5 * stable + 2 * fine + 2 * (z - k > 100)
    score -= (
        3 * (r[:, 8].max() > 1.218)
        + 0.038 * max(0, power - 157)
        + max(0, depth - 5.6)
        + 55 * max(0, jerk - 0.083)
    )
    if "level_tuck" in p["aim"]:
        # Favor clearance over distance once a full forward jump is possible.
        width = right - left
        peak = int(np.argmax(low))
        score = (
            31 * np.mean(scores)
            + 14 * min(scores)
            + 5 * height
            - 4 * abs(travel - 1.0)
            - 3 * tilt
            - 5 * width[peak]
            + 1.5 * stable
            + 1.8 * fine
            + 2 * (z - k > 100)
        )
        score -= (
            5 * (r[:, 8].max() > 1.219)
            + 0.059 * max(0, power - 155)
            + max(0, depth - 5.6)
            + 100 * max(0, jerk - 0.082)
        )
    if "pinch" in p["aim"]:
        # Compare approach and exit relative to the original desired
        # direction, on a free jump. No barrier position enters the pilot.
        rising = np.minimum(right[: peak + 1] - 0.417, 1 - low[: peak + 1])
        falling = np.minimum(0.602 - left[peak:], 1 - low[peak:])
        score -= 24 * max(0, rising.max()) + 24 * max(0, falling.max())
        score -= 19 * max(0.0, 0.96 - height) + 3 * (r[:, 8].max() > 1.216)
        score += 2 * fine + 2 * stable
    if "yaw_match" in p["aim"]:
        # Distinguish the approach and descent ends of the crossing.
        approach = right[: peak + 1]
        departure = left[peak:]
        rising = low[: peak + 1]
        falling = low[peak:]
        before = np.max(np.minimum(approach - 0.415, 1.0 - rising))
        after = np.max(np.minimum(0.60 - departure, 1.0 - falling))
        score -= 15 * max(0, before) + 14 * max(0, after)
    return np.array(
        [
            score,
            fine,
            rise,
            height,
            z - k,
            tilt,
            travel,
            depth,
            jerk,
            power,
            stable,
            r[:, 8].max(),
            *scores,
        ],
        float,
    )
