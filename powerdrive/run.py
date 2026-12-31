"""Pair diagonal supports and vary their stride continuously with driver input."""

import numpy as np
from mobility.trot import paired
from mobility.check import sustained
from .plant import episode


def stride(d, p):
    g = d.gait
    imu = d.samples["imu"]["value"]
    if not p.get("elbows") and imu[2] > 0 and np.mean(d.samples["encoders"]["value"][2:15:3]) > -0.97:
        d.power(1)
        from mobility.pilot import Puppet

        return Puppet.apply(d, {})
    if not getattr(d, "racing", False):
        if "start_phase" in p:
            g.phase = (g.phase + p["start_phase"]) % 1.0
        d.racing = True
        d.prev_run = None
        d.prev_action = None
        d.shift_weight = 0.0
        d.rate = 0.0
        d.error = 0.0
    if "change" in d.p and not p.get("march"):
        from .load import blend

        p = blend(d, p, np.asarray(d.input.move))
    d.power(p["voltage"], p["kp"], p["kd"])
    d.reaching = False
    goal = np.array([*d.input.move, d.input.yaw])
    shift = goal - g.velocity
    g.velocity += shift * min(p["filter"], p["accel"] / max(1e-6, np.linalg.norm(shift[:2])))
    v = g.velocity[:2]
    if np.linalg.norm(v) < 1.0e-6:
        v = 0.001 * np.array(d.input.move)
    error = g.velocity[2] - imu[5]
    d.rate += p["smooth"] * (error - d.rate)
    d.error = np.clip(0.95 * d.error + p["ki"] * error, -0.5, 0.5)
    omega = p["gyro"] * d.rate + d.error + g.velocity[2]
    if "catch_up" in p:
        from .rolling import roll

        return roll(d, p, v, omega, 1 if imu[2] < 0 else -1)
    if "march" in p:
        from .march import paths

        xy, z = paths(d, p, v, omega)
    elif "orbit" in p:
        from .orbit import paths

        xy, z = paths(g, p, v, omega)
    else:
        xy, z = paired(g, p, v, omega, g.phase, np.linalg.norm(v))
    if "sweep_adjust" in p:
        # Load each diagonal pair throughout the change of support.
        near = g.spare
        order = (np.arange(5) - near) % 5
        period = (g.phase + 0.5 * (order % 2)) * 2 * np.pi
        lead = g.radial @ (v / np.linalg.norm(v))
        exchange = np.cos(period)
        load = np.sin(period)
        z += (p["force_sin"] * load + p["force_cos"] * exchange) * (order != 0)
        z += lead * (p["level_sin"] * load + p["level_cos"] * exchange)
        xy += v * (p["sweep_adjust"] * load + p["sweep_phase"] * exchange)[:, None]
    g.phase = (g.phase + 0.02 * p["freq"]) % 1
    q = g.ik(xy, z, 1 if imu[2] < 0 else -1)
    if p.get("elbows"):
        q[1::3] += q[2::3]
        q[2::3] *= -1
    target = q if d.prev_run is None else q + p["feed"] * (q - d.prev_run)
    d.prev_run = q
    desired = np.clip(target, *d.limits.T)
    d.previous = np.clip((desired - d.reference) / d.config["slew"], -1.0, 1.0)
    if "match" in p:
        from .continuity import smooth

        return smooth(d, p, d.previous)
    return d.previous.copy()


def measure(p, key, i, pace=None, approach=False):
    poses = []
    data = []
    scale = 1.0
    if pace:
        # Independent train-only requests, from easy tracking to one m/s.
        scale = {
            "jog": 0.3,
            "pace": 0.5,
            "brisk": 0.4,
            "varied": np.random.default_rng(i + 173355).uniform(0.27, 0.53),
        }[pace]
    for name, c, s in episode(p, key, i, scale):
        if name == "settle":
            continue
        poses.append(s.w.data.qpos[7:].copy())
        data.append(s.trace.copy())
    r = np.vstack(data)
    direction = np.asarray(c.move)
    target = 2 * np.linalg.norm(direction)
    unit = direction / np.linalg.norm(direction)
    forward = r[:, 2:4] @ unit
    yaw = np.abs(r[:, 4])
    lateral = np.abs(r[:, 2:4] @ [-unit[1], unit[0]])
    error = abs(forward - target)
    ground = (r[:, 6] == 0) & (r[:, 18] == 0)
    good = (yaw <= 0.35) & (lateral <= 0.18) & (error <= 0.2) & ground
    n = sustained(good)
    w = r[:, 0].mean()
    jerk = np.sqrt(np.mean(np.diff(poses, n=2, axis=0) ** 2))
    depth = r[:, 1].max() * 1000
    a = slice(425, None)
    mean = np.mean(forward[a])
    spin = yaw[a].mean()
    side = lateral[a].mean()
    air = 1 - ground[a].mean()
    wobble = r[a, 15].mean()
    score = 10 * mean - 11 * error[a].mean() - 3 * spin - 4 * side - 2 * air - 1.25 * wobble
    score += 5 * good[a].mean() + 0.01 * min(500, n)
    score -= 0.035 * max(0, w - 80) + 55 * max(0, jerk - 0.085) + 0.6 * max(0, depth - 5.5)
    if "bridge" in p["race"]:
        # Separate tracking and floor support so the optimizer still
        # receives a gradient when a single brief contact is missed.
        missing = 1 - np.mean((yaw[a] <= 0.35) & (lateral[a] <= 0.18) & (error[a] <= 0.2))
        score = (
            6 * min(mean, target) - 17 * error[a].mean() - 6 * spin - 6 * side - 7 * air - 0.8 * wobble
        )
        score += 6 * good[a].mean() + 0.025 * min(500, n) - 2 * missing
        score -= 0.049 * max(0, w - 74) + 85 * max(0, jerk - 0.08) + 0.7 * max(0, depth - 5.5)
    if "catch_up" in p["race"]:
        score += (
            7 * ground[a].mean()
            + 3 * good[a].mean()
            - 4 * np.abs(r[a, 14]).mean()
            - 1.2 * wobble
            - 2 * spin
        )
        score -= 35 * max(0, jerk - 0.08) + 0.04 * max(0, w - 75)
    if "ripple" in p["race"] and not pace:
        score += 10 * ground[a].mean() - 3 * np.abs(r[a, 14]).mean() - 3 * spin - 0.025 * max(0, w - 80)
    if pace:
        steady = (np.abs(r[:, 14]) < 0.245) & (r[:, 15] < 0.99) & good
        hold = sustained(steady)
        loss = 110 * max(0, jerk - 0.08) + max(0, depth - 5.5) + 0.1 * max(0, w - 70)
        load = (r[:, 19:24].sum(axis=0) / max(1.0, r[:, 19:24].sum()) > 0.03).sum()
        score = (
            5 * good[a].mean()
            + 5 * steady[a].mean()
            + 0.013 * min(500, n)
            + 0.014 * min(200, hold)
            - 12 * spin
            - 11 * side
            - 27 * error[a].mean()
            - 9 * air
            - 2 * wobble
            - loss
            - 1.4 * max(0, 4 - load)
        )
    if "meter" in p and pace:
        score += 0.011 * min(500, n) + 4 * good[a].mean() + 1.8 * min(1.0, hold / 160)
        score -= 0.53 * np.count_nonzero(np.diff(ground[a])) + 4 * np.quantile(yaw[a], 0.985)
        score -= 6 * np.mean(abs(r[a, 14])) + 19 * air
    if approach:
        # Reward a fast, consistent approach throughout the run, including
        # during the transition into steady tracking.
        avg = np.convolve(forward, np.ones(100) / 100.0, mode="valid")[300:]
        err = np.abs(avg - target)
        short = np.maximum(0, err - 0.13)
        score = (
            6 * good[a].mean()
            + 4 * ground[a].mean()
            + 5 * (err < 0.18).mean()
            - 21 * err.mean()
            - 10 * short.max()
            - 4 * side
            - 4 * spin
            - 1.1 * wobble
            - 110 * max(0, jerk - 0.081)
            - 0.085 * max(0, w - 75)
            - max(0, depth - 5.4)
        )
    passed = (
        n >= 500
        and abs(mean - target) <= 0.2
        and spin <= 0.23
        and side <= 0.085
        and w < 80
        and jerk < 0.085
        and depth < 6
    )
    return np.array(
        [
            score,
            passed,
            mean,
            side,
            spin,
            n,
            good[a].mean(),
            depth,
            jerk,
            w,
            air,
            wobble,
            forward[-100:].mean(),
            forward.max(),
            r[:, 0].max(),
        ],
        float,
    )
