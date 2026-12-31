"""Train for a stable handoff to live driving using post-action motion traces."""

import numpy as np
from .plant import episode
from .learn import first
from mobility.check import sustained


def measure(p, key, i, detail=False):
    traces = []
    angles = []
    t = None
    landing = None
    for name, c, s in episode(p, key, i):
        if c.jump and t is None:
            t = len(traces) * 20
            direction = s.w.data.xmat[1].reshape(3, 3)[:2, :2] @ np.asarray(c.move)
            direction /= max(np.linalg.norm(direction), 1e-8)
        if name == "landing" and landing is None:
            landing = len(traces) * 20
        traces.append(s.trace.copy())
        angles.append(s.w.data.qpos[7:].copy())
    r = np.vstack(traces)
    floor = r[:, 6] == 0
    k = t + first(floor[t - 1 : -1] & ~floor[t:] & (r[t:, 7] > 0), len(r) - t - 1)
    z = k + first(floor[k:], len(r) - k)
    air = r[k : max(k + 1, z)]
    duration = z - k
    rise = max(0, air[:, 5].max() - r[k - 1, 5])
    height = air[:, 7].max()
    delta = air[-1, 10:12] - r[t, 10:12]
    progress = direction @ delta
    drift = abs(direction[0] * delta[1] - direction[1] * delta[0])
    tilt = np.arccos(np.clip(air[:, 9].min(), 0, 1))
    depth = r[:, 1].max() * 1000
    jerk = np.sqrt(np.mean(np.diff(angles, n=2, axis=0) ** 2))
    watts = r[:, 0].mean()
    bad = r[k:, 18].any() or r[:, 8].max() > 1.219
    command = 2 * np.asarray(c.move)
    speed = np.linalg.norm(command)
    axis = command / speed if speed else np.array([1.0, 0.0])
    vx = r[:, 2:4] @ axis
    lateral = np.abs(r[:, 2:4] @ [-axis[1], axis[0]])
    yaw = np.abs(r[:, 4] - c.yaw)
    tracking = floor & (np.abs(vx - speed) <= 0.2) & (lateral <= 0.18) & (yaw <= 0.35)
    stable = tracking & (abs(r[:, 14]) < 0.25) & (r[:, 15] < 1.0)
    a = max(landing, z)
    starts = np.flatnonzero(np.diff(np.r_[False, stable[a:], False])).reshape(-1, 2)
    hold = latency = 0
    if len(starts):
        lengths = starts[:, 1] - starts[:, 0]
        hold = lengths.max()
        latency = a + starts[lengths.argmax(), 0] - z
    else:
        latency = 2000
    m = slice(landing + 500, None)
    drive = True
    if speed:
        drive = (
            sustained(tracking[landing:]) >= 500
            and abs(vx[m].mean() - speed) <= min(0.2, 0.24 * speed)
            and lateral[m].mean() <= 0.085
            and yaw[m].mean() <= 0.23
            and latency <= 450
        )
    safe = not bad and depth <= 6 and jerk <= 0.085 and watts <= 80
    launch = duration >= 60 and rise >= 0.01 and k - t <= 340 and progress >= 0.008 and drift <= 0.4
    passed = bool(safe and drive and launch and hold >= 160 and stable[-1])
    if detail:
        return [
            bool((r[:, 24:28] > 0).any()),
            launch,
            drive,
            stable[-1],
            passed,
            progress,
            hold,
            latency,
            vx[m].mean(),
            yaw[m].mean(),
            lateral[m].mean(),
            np.max(np.abs(r[landing:, 10:12])),
        ]
    score = (
        3 * min(1, duration / 75)
        + min(1, rise / 0.012)
        + min(1, progress / 0.06)
        - tilt
        - 4 * drift
        - 4 * bad
        + 2 * stable[-1]
        + 2 * min(1, hold / 200)
        + 2 * min(1, sustained(tracking[landing:]) / 500)
        - 3 * min(1, max(0, latency - 275) / 300)
        - max(0, depth - 5.4)
        - 65 * max(0, jerk - 0.078)
        - 0.05 * max(0, watts - 74)
    )
    return np.array(
        [
            score,
            passed,
            rise,
            height,
            duration,
            tilt,
            progress,
            depth,
            jerk,
            watts,
            drive,
            bad,
            hold,
            latency,
            stable[-1],
        ],
        float,
    )
