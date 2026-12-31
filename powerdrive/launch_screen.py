"""Short-horizon training signal to isolate clean support-to-flight transitions."""

import numpy as np
from .plant import episode
from .learn import first


def measure(p, key, i, observe=None, approach=False, strike=False, ready=False):
    buf = []
    poses = []
    triggered = False
    t = None
    for _, cmd, s in episode(p, key, i):
        if not triggered and cmd.jump:
            if observe:
                observe(s.d)
            local = np.asarray(cmd.move)
            local = local / np.linalg.norm(local)
            triggered = True
            t = len(buf) * 20
            direction = s.w.data.xmat[1].reshape(3, 3)[:2, :2] @ np.array(cmd.move)
            direction /= np.linalg.norm(direction)
        if ready and not triggered and any(cmd.move):
            poses.append(s.w.data.qpos[7:].copy())
        buf.append(s.trace.copy())
        if triggered and len(buf) * 20 >= t + 460:
            break
    r = np.vstack(buf)
    floor = r[:, 6] == 0
    k = t + first(floor[t - 1 : -1] & ~floor[t:] & (r[t:, 7] > 0), len(r) - t - 1)
    z = k + first(floor[k:], len(r) - k)
    air = r[k : max(k + 1, z)]
    rise = max(0, air[:, 5].max() - r[k - 1, 5])
    height = air[:, 7].max()
    delta = r[t + 136, 10:12] - r[t, 10:12]
    travel = direction @ delta
    side = abs(direction[0] * delta[1] - direction[1] * delta[0])
    tilt = np.arccos(np.clip(r[t : t + 165, 9].min(), 0, 1))
    rate = r[t + 90 : t + 145, 15].mean()
    depth = r[:, 1].max() * 1000
    energy = r[:, 0].sum() * 0.001
    early = (r[t : t + 132, 24:28].sum()) * 0.001
    score = (
        5 * min(1, (z - k) / 80)
        + 2 * min(1, rise / 0.04)
        + 1.5 * min(1, (z - k) / 250)
        - 2 * tilt
        - 0.28 * rate
        - 2 * max(0, depth - 5.5)
        - 0.7 * early
        - 10 * side
        - 20 * abs(travel - 0.022)
        - 14 * max(0, rise - 0.17)
        - 0.02 * max(0, energy - 55)
    )
    if key in ("running", "run_landing"):
        score = (
            6 * min(1, (z - k) / 90)
            + 3 * min(1, rise / 0.055)
            + 2 * min(1, travel / 0.22)
            - 4 * tilt
            - 0.42 * rate
            - 3 * max(0, depth - 5.5)
            - 4 * side
            - 3 * max(0, rise - 0.3)
            - 0.04 * max(0, energy - 90)
        )
    if "catch_velocity" in p.get("running", {}) and key in ("running", "run_landing"):
        score += 4 * min(1, max(0, k - t) / 37) - 2 * max(0, k - t - 56) / 10
        score -= 0.5 * rate + 1.5 * tilt + 12 * max(0, 0.15 - travel)
    passed = z - k >= 60 and rise > 0.012 and k - t <= 160 and depth <= 6
    if strike:
        # Through the first 25 ms the goal is one continuous load from
        # first contact until launch. Early gaps cannot count as flight.
        pressure = np.minimum(1.0, r[t : t + 40, 19:24].sum(axis=1) / 18.0)
        score += 0.2 * pressure.sum() - 2.5 * (k - t < 25)
        score -= 2 * max(0.0, 0.12 - travel) + 0.015 * max(0.0, energy - 80.0)
    if approach:
        # Couple the sprint to an arbitrary press. Require the approach
        # itself to track before awarding credit for a successful flight.
        v = local
        forward = r[t - 170 : t, 2:4] @ v
        speed = forward[-100:].mean()
        yaw = np.abs(r[t - 170 : t, 4]).mean()
        side = np.abs(r[t - 170 : t, 2:4] @ [-v[1], v[0]]).mean()
        air = r[t - 170 : t, 6].mean()
        ok = passed and speed >= 1.8 and speed <= 2.2
        score += 7 * passed - 17 * abs(speed - 2.0) - 4 * yaw - 7 * side - 2 * air
        if ready:
            # Score the whole approach, across the control clock,
            # including inability to hold support between decisions.
            period = r[t - 20 * len(poses) : t]
            jitter = np.sqrt(np.mean(np.diff(poses, n=2, axis=0) ** 2))
            power = period[:, 0].mean()
            track = period[280:]
            fast = track[:, 2:4] @ v
            wrong = abs(track[:, 2:4] @ [-v[1], v[0]])
            turn = abs(track[:, 4])
            holds = (abs(fast - 2) < 0.20) & (wrong < 0.18) & (turn < 0.35) & (track[:, 6] == 0)
            score += 5 * holds.mean() - 3 * turn.mean() - 3 * wrong.mean() - 4 * abs(fast - 2).mean()
            score -= 3 * track[:, 6].mean() + 340 * max(0, jitter - 0.073) + 0.16 * max(0, power - 73)
            score -= 2 * (k - t < 14) + max(0.0, 2.8 * (tilt - 0.29))
            ok = ok and jitter <= 0.085 and power < 80
            if "match" in p["race"]:
                # Penalize contact chatter and body motion throughout
                # the approach without assuming a future button time.
                gaps = np.diff(track[:, 6])
                score -= 0.13 * np.sum(abs(gaps)) + 5 * abs(track[:, 14]).mean()
                score += 3 * (1 - track[:, 6].mean()) - 13 * abs(speed - 2)
            energy = power
            rate = jitter
        return np.array(
            [
                score,
                ok,
                rise,
                height,
                z - k,
                tilt,
                travel,
                depth,
                side,
                energy,
                rate,
                yaw,
                k - t,
                speed,
                air,
            ],
            float,
        )
    return np.array(
        [
            score,
            passed,
            rise,
            height,
            z - k,
            tilt,
            travel,
            depth,
            side,
            energy,
            rate,
            early,
            k - t,
            0,
            0,
        ],
        float,
    )
