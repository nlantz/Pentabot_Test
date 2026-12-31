"""Generate a continuous foot cycle and 20 slew-limited updates per driver tick."""

import numpy as np

# Extra samples provide central differences at both boundaries. This
# extrapolates a constant command. It never reads the next driver input.
TIME = np.arange(-1, 22)[:, None] * 0.001


def roll(d, p, v, omega, sign):
    g = d.gait
    u = v / np.linalg.norm(v)
    n = np.array([-u[1], u[0]])
    fore = g.radial @ u
    side = g.radial @ n
    spare = int(np.argmax(abs(fore)))
    last = getattr(g, "spare", spare)
    if abs(fore[last]) + 0.028 >= abs(fore[spare]):
        spare = last
    g.spare = spare
    order = (np.arange(5) - spare) % 5
    if "ripple" in p:
        foot, depth = ripple(d, p, v, omega, fore, order)
    else:
        # Legs on each side swing in opposition. Opposite sides can be
        # staggered to exchange support without losing ground contact.
        a = p["offset"]
        phase = np.array([p["delay"], 0.0, 0.5, a, 0.5 + a])[order]
        phi = 2 * np.pi * (phase + g.phase + TIME * p["freq"])
        wave = np.sin(phi)
        crest = 1.0 - np.cos(phi)
        x = -wave * (1 + p["flat"] * crest) / (2 * np.pi * p["freq"])
        x[:, spare] *= p["shorten"]
        lead = np.sign(g.radial[spare] @ u) * np.array([0, 1, -1, -1, 1])[order]
        base = (lead * p["length"])[:, None] * u + (np.sign(side) * p["width"])[:, None] * n
        base = p["orbit"] * base + (1 - p["orbit"]) * g.radial * p["radius"]
        base[spare] = g.radial[spare] * p["radius"]
        vel = p["gain"] * v + omega * base[:, ::-1] * [-1.0, 1.0]
        foot = base + x[:, :, None] * vel
        depth = p["height"] - p["lift"] * (0.5 - 0.5 * np.cos(phi + p["angle"])) ** p["curve"]
        depth += p["preload"] * np.sin(2 * phi) + p["react"] * np.cos(2 * phi)
        depth[:, spare] -= p["tuck"]
    radial = np.sum(foot * g.radial, axis=2) - g.mount
    lateral = np.sum(foot * g.tangent, axis=2)
    span = np.hypot(radial, lateral)
    knee = 2 * np.arccos(np.clip(np.hypot(span, depth) / 0.30, 0.512, 1))
    hip = np.arctan2(depth, span) - 0.5 * knee
    q = np.stack((np.arctan2(lateral, radial), sign * hip, sign * knee), axis=2).reshape(len(TIME), 15)
    if p.get("elbows"):
        q[:, 1::3] += q[:, 2::3]
        q[:, 2::3] *= -1
    # Command the reference needed to overcome passive damping, servo
    # damping and estimated leg inertia while following the path.
    dq = (q[2:] - q[:-2]) * 500.0
    ddq = np.diff(q, n=2, axis=0) * 1e6
    inertia = np.tile([0.004, 0.004, 0.0016], 5)
    ref = q[1:-1] + (p["feed"] * (p["kd"] + 0.025) * dq + p["mass"] * inertia * ddq) / p["kp"]
    target = np.clip(ref, *d.limits.T)
    # Ramp the discontinuity from command changes over the whole tick.
    delta = np.diff(target, axis=0) + (target[0] - d.reference) * p["catch_up"] / 20.0
    slew = d.config["slew"]
    increments = np.clip(delta / slew, -0.05, 0.05)
    goal = np.clip(d.reference + np.cumsum(increments, axis=0) * slew, *d.limits.T)
    d.path = np.diff(goal, axis=0, prepend=d.reference[None, :]) / slew
    d.previous = d.path.sum(axis=0)
    g.phase = (g.phase + 0.02 * p["freq"]) % 1.0
    return d.previous.copy()


def ripple(d, p, v, omega, fore, order):
    """All five feet contribute to a travelling wave around the chassis."""
    g = d.gait
    speed = np.linalg.norm(v)
    u = v / speed
    side = g.tangent @ u
    phase = 0.4 * order + p["stagger"] * fore + p["skew"] * side
    phi = 2 * np.pi * (g.phase + phase + TIME * p["freq"])
    c = np.cos(phi)
    x = -np.sin(phi) * (1 + p["flat"] * (1 - c)) / (2 * np.pi * p["freq"])
    # Splay shoulders farther apart when motion is nearly radial.
    rot = -p["ripple"] * np.arctan2(fore, np.abs(side)) * np.sign(side)
    normal = g.radial * np.cos(rot[:, None]) + g.tangent * np.sin(rot[:, None])
    radius = p["radius"] + p["length"] * fore**2
    neutral = g.mount * g.radial + (radius[:, None] - g.mount) * normal
    velocity = p["gain"] * v + omega * neutral[:, ::-1] * [-1.0, 1.0]
    # Shorten the extreme positions more than the nearly linear
    # center of each stance, preserving the no-slip velocity.
    along = velocity - (p["relax"] * (velocity * normal).sum(axis=1))[:, None] * normal
    foot = neutral + x[:, :, None] * (
        velocity[None, :, :] + (1.0 - c[:, :, None]) * (along - velocity)[None, :, :]
    )
    lift = (0.5 - 0.5 * np.cos(phi + p["angle"])) ** p["curve"]
    depth = p["height"] - p["lift"] * lift
    depth += p["preload"] * np.sin(2 * phi) + p["react"] * np.cos(2 * phi)
    depth += p["bias_z"] * fore + p["trim"] * fore**2
    imu = np.asarray(d.samples["imu"]["value"])
    tilt = neutral @ imu[:2]
    tilt_rate = neutral[:, 1] * imu[3] - neutral[:, 0] * imu[4]
    depth += np.clip(p["level"] * tilt + p["balance"] * tilt_rate, -0.008, 0.008)
    return foot, depth
