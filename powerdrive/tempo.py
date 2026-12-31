"""Quick returns to support, with randomized intervals on training seeds."""

import numpy as np
from .plant import episode
from .learn import first
from mobility.check import sustained


def measure(p, key, i, moving=False):
    delay = np.random.default_rng(i + 7354724).integers(41, 58)
    tr = []
    angles = []
    t = None
    for name, c, s in episode(p, key, i, lead_in=moving):
        if c.jump:
            t = len(tr)
        tr.append(s.trace.copy())
        angles.append(s.w.data.qpos[7:].copy())
        if t is not None and len(tr) >= t + delay:
            break
    r = np.vstack(tr)
    t *= 20
    floor = r[:, 6] == 0
    k = t + first(floor[t - 1 : -1] & ~floor[t:] & (r[t:, 7] > 0), len(r) - t - 1)
    z = k + first(floor[k:], len(r) - k)
    air = r[k : max(z, k + 1)]
    rise = air[:, 5].max() - r[k - 1, 5]
    height = air[:, 7].max()
    drift = np.linalg.norm(air[-1, 10:12] - r[t, 10:12])
    tilt = np.arccos(np.clip(air[:, 9].min(), 0, 1))
    depth = 1000 * r[:, 1].max()
    jerk = np.sqrt(np.mean(np.diff(angles, n=2, axis=0) ** 2))
    joules = r[:, 0].sum() * 0.001
    good = (
        floor
        & (np.linalg.norm(r[:, 2:4], axis=1) < 0.18)
        & (abs(r[:, 4]) < 0.35)
        & (abs(r[:, 14]) < 0.25)
        & (r[:, 15] < 1)
    )
    duration = sustained(good[z:]) if z < len(r) else 0
    bad = r[k:, 18].any() or r[:, 8].max() >= 1.22
    passed = (
        not bad
        and good[-1]
        and duration >= 160
        and rise > 0.01
        and z - k >= 60
        and k - t <= 340
        and drift < 0.09
        and depth < 6
        and jerk < 0.085
        and joules < 80 * len(r) * 0.001
    )
    score = (
        min(1, (z - k) / 160)
        + min(1, rise / 0.05)
        + 2 * good[-1]
        + 4 * min(1, duration / 215)
        - 6 * bad
        - 12 * drift
        - tilt
        - 3 * max(0, depth - 5.5)
        - 80 * max(0, jerk - 0.08)
        - 0.04 * max(0, joules - 91)
    )
    return np.array(
        [
            score,
            passed,
            rise,
            height,
            z - k,
            tilt,
            drift,
            depth,
            jerk,
            joules,
            good[-1],
            bad,
            duration,
            k - t,
            delay,
        ],
        float,
    )
