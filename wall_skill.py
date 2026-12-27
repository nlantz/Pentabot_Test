"""Wall contact diagnostics and learned actions in a local two-wall frame."""

import mujoco as mj
import numpy as np

from physics import BEARINGS, DT, MM, Servo

MOTORS = {"stock": Servo(), "agile": Servo(5., 12.), "extreme": Servo(10., 24.),
          "boost": Servo(16., 36.)}
WALL_COUNT = dict(running=0, single=1, double=2, corner=2, triple=2)
MOVES = tuple(WALL_COUNT)
EXIT_STEPS = 65
TRACK_FROM = EXIT_STEPS - 25
STRIDES = 22
HOLD = 2


def approach(kind):
    return np.array([.3, 0., 0.] if WALL_COUNT[kind] < 2 else [.24, .18, 0.])


def impact_score(kind, impulse, work, center, hits=None):
    """Score a single interval free of floor support in the two-wall frame."""
    if hits is None:
        hits = impulse > 0
    first, second = (np.flatnonzero(hits[:, i]) for i in (0, 1))
    if kind == "running":
        return 0., not hits.any(), []
    if kind == "single":
        groups = [(0, first)]
    elif kind == "triple" and len(second):
        groups = [(0, first[first < second[0]]), (1, second), (0, first[first > second[-1]])]
    else:
        groups = [(0, first), (1, second)]

    score, previous = 0., -1
    valid = not (kind == 'single' and len(second))
    details = []
    for wall, group in groups:
        if not len(group):
            return score, False, details
        start, end = int(group[0]), int(group[-1])
        gap = start - previous - 1
        if wall == 1 and kind == "corner":
            overlap = int((impulse > 0).all(axis=1).sum())
            valid &= overlap >= 3 and start >= 12
            score += .4 * min(1., overlap / 12)
        else:
            valid &= gap >= 12
            score += .3 * min(1., gap / 35)
        previous = max(previous, end)
        normal = float(impulse[group, wall].sum())
        energy = float(work[group, wall].sum())
        # Project the COM motion immediately after release onto the inward normal.
        # A corner must leave both walls diagonally at the same instant.
        release = int(max(first[-1], second[-1])) if kind == "corner" and len(second) else end
        after = min(len(center)-1, release+12)
        speed = float(center[release, wall]-center[after, wall]) / (max(1, after-release)*DT)
        details.append(dict(wall=wall, first_ms=start, last_ms=end, impulse_ns=normal,
                            motor_j=energy, exit_mps=speed, release_ms=len(center)-1-end))
        valid &= normal >= .30 and energy >= .05 and speed >= .15 and np.count_nonzero(impulse[group, wall]) >= 4
        score += (.3 + .4*min(normal, 1.5) + .5*np.clip(energy, -.3, 1.)
                  + .45*np.clip(speed, -.5, 1.) + .15*min(1., len(group)/15))
    if len(details) != {"single": 1, "double": 2, "corner": 2, "triple": 3}[kind]:
        valid = False
    if kind == "triple" and len(second):
        valid &= not hits[second[0]:second[-1]+1, 0].any()
    post = len(center)-1-previous
    valid &= post >= 50
    score += .35*min(1., post/100)
    return float(score), bool(valid), details


class FlightLog:
    """Read MuJoCo's solved contacts at 1 kHz. Never applies a force."""

    def __init__(self, robot, walls=(0, 1), capacity=2000):
        self.robot = robot
        self.walls = walls
        self.axes = BEARINGS[list(walls), :2]
        self.center = np.empty((capacity, 3))
        self.floor = np.zeros(capacity, dtype=bool)
        self.body = np.empty(capacity)
        self.impulse = np.zeros((capacity, 2))
        self.work = np.zeros_like(self.impulse)
        self.touch = np.zeros_like(self.impulse, dtype=bool)
        self.ticks = 0
        self.force = np.zeros(6)
        self.penetration = 0.
        self.other = False

    def sample(self):
        r = self.robot
        d = r.data
        i = self.ticks
        self.ticks += 1
        self.center[i] = d.subtree_com[1]
        self.body[i] = d.xpos[1, 2]
        loaded = set()
        for k, contact in enumerate(d.contact):
            a, b = contact.geom
            if a == r.floor or b == r.floor:
                self.floor[i] = True
                self.penetration = max(self.penetration, -contact.dist)
                continue
            if b in r.walls:
                a, b = b, a
            if a not in r.walls:
                continue
            self.penetration = max(self.penetration, -contact.dist)
            if r.walls[a] not in self.walls:
                self.other = True
                continue
            wall = self.walls.index(r.walls[a])
            self.touch[i, wall] = True
            if b not in r.lower:
                continue
            mj.mj_contactForce(r.model, d, k, self.force)
            self.impulse[i, wall] += self.force[0]*DT
            # Count each loaded leg once even if multiple contacts occur.
            # Body and upper link impacts earn no power credit.
            if b not in loaded and self.force[0] > 0:
                loaded.add(b)
                j = 3*r.lower[b]
                self.work[i, wall] += DT * (d.actuator_force[j:j+3] @ d.actuator_velocity[j:j+3])

    def measure(self, kind):
        n = self.ticks
        ground = np.flatnonzero(self.floor[:n])
        contacts = np.flatnonzero(self.touch[:n].any(axis=1))
        edges = np.r_[-1, ground, n]
        index = int(np.argmax(np.diff(edges)))
        lo, hi = int(edges[index]+1), int(edges[index+1])
        center = self.center[lo:hi].copy()
        center[:, :2] = center[:, :2] @ self.axes.T
        score, valid, details = impact_score(kind, self.impulse[lo:hi], self.work[lo:hi],
                                             center, self.touch[lo:hi])
        clean = not len(contacts) or (contacts[0] >= lo and contacts[-1] < hi)
        body = self.body[:n]
        peak = float(body[lo:hi].max()) if hi > lo else 0.
        drift = (self.center[hi-1, :2] - self.center[lo, :2]) @ self.axes.T if hi > lo else np.zeros(2)
        score += min(.40, (hi-lo)*.002) + min(.3, peak-.08)
        score -= max(0., self.penetration-.002)*40
        if not clean:
            score -= .5
        if kind == "running":
            score += min(.9, drift[0])*2 - abs(drift[1])*3
            valid &= drift[0] >= .06
        valid &= (clean and not self.other and hi-lo >= 80 and lo > 0 and hi < n
                  and self.penetration < .006 and peak >= .12)
        return dict(score=float(score), flight=bool(valid), contacts=details,
                    overlap_ms=int((self.impulse[lo:hi] > 0).all(axis=1).sum()),
                    body_ms=int(np.sum(body <= self.robot.design.body_radius*MM)),
                    takeoff_ms=lo, touchdown_ms=hi, peak_m=peak, distance_m=drift.tolist(),
                    penetration_mm=float(self.penetration*1000))


def actions(robot, weights):
    """Expand learned increments to servo targets, respecting geometric stops."""
    slew = .11 * robot.servo.speed / MOTORS['stock'].speed
    limits = robot.model.jnt_range[1:].T
    target = robot.data.ctrl
    for delta in np.repeat(weights, HOLD, axis=0):
        target = np.clip(target + slew*delta, *limits)
        yield target


def departure(kind):
    if kind == "running":
        return np.array([.3, 0., 0.])
    if kind == "single":
        return np.array([-.3, 0., 0.])
    return np.array([-.21, -.21, 0.])


def grade(log, kind, tracking=None):
    report = log.measure(kind)
    report["score"] += .65*report["flight"]
    report["passed"] = report["flight"]
    if tracking is not None:
        diff = np.mean(tracking, axis=0)
        report.update(error=float(np.linalg.norm(diff[:2])), yaw=float(abs(diff[2])))
        report["passed"] = bool(report["flight"] and report["error"] <= .08 and
                                report["yaw"] <= .25 and report["body_ms"] < 100)
    return report


def rollout(env, walk, kind, weights, command, walls=(0, 1), *, full=True, screen=False):
    """Trial from an independent run-up snapshot. Supports training and prediction."""
    r = env.robot
    log = FlightLog(r, walls)
    for target in actions(r, weights):
        r.data.ctrl[:] = target
        r.step(sample=log.sample)
    env.command = command
    tracking = []
    # A boosted flight can last beyond the old 760 ms prediction window.
    screen_steps = 19 if r.servo == MOTORS["boost"] else 14
    recovery = EXIT_STEPS if full else screen_steps
    if not full and kind != "triple" and r.servo != MOTORS["boost"]:
        recovery = 5
    for i in range(recovery):
        record = env.step(walk.action(env.observe(), i), sample=log.sample)[-1]
        if screen and i+1 == screen_steps:
            quick = grade(log, kind)
            if not quick["flight"]:
                return quick
        if i >= TRACK_FROM:
            tracking.append(record["velocity"] - command)
    return grade(log, kind, tracking if full else None)
