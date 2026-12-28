"""Substep evidence and pure task verdicts. Never imported by the controller."""

from dataclasses import dataclass, field
import math
import numpy as np

from physics import BEARINGS
from .design import PERIOD


@dataclass
class Sample:
    t: float
    floor: bool = False
    low: float = 0.0
    x: float = 0.0
    left: float = 0.0
    right: float = 0.0
    over: bool = False
    z: float = 0.0
    com: float = 0.0
    vertical: float = 0.0
    takeoff_com: float | None = None
    launch: bool = False
    stable: bool = False
    tracking: bool = False
    clip: bool = False
    roof: bool = False
    bad: bool = False
    drag: bool = False
    forward: float = 0.0
    requested: float = 0.0
    lateral: float = 0.0
    yaw_error: float = 0.0
    progress: float = 0.0
    drift: float = 0.0
    walls: dict = field(default_factory=dict)
    push: bool = False
    hold: str = ""
    attack: bool = False
    hazard: bool = False
    outgoing: tuple = ()
    spike_touch: bool = False


class Meter:
    def __init__(self, w):
        self.w = w
        self.rows = []
        self.events = []
        self.axes = {
            tip: np.array([axis.split(".")[0] == tip.split(".")[0] for axis in w.axes])
            for tip in w.tips
        }
        self.origin = w.data.qpos[:2].copy()
        self.heading = np.array([1.0, 0.0])
        self.launch_time = None
        self.takeoff_com = None

    def start(self, cmd, driver):
        self.cmd, self.driver = cmd, driver
        self.first = True
        direction = np.asarray(cmd.move, dtype=float)
        self.magnitude = np.linalg.norm(direction)
        self.unit = direction / self.magnitude if self.magnitude else np.array([1.0, 0.0])
        if cmd.jump and driver.active == "launch":
            self.heading = self.w.data.xmat[1].reshape(3, 3)[:2, :2] @ self.unit
            self.origin = self.w.data.qpos[:2].copy()

    def sample(self):
        w, d = self.w, self.w.data
        target = w.spec["targets"]["drive"]
        R = d.xmat[1].reshape(3, 3)
        # A vertical drop with a pitched body is not planar travel.
        v = R[:2, :2].T @ d.qvel[:2]
        forward = float(v @ self.unit)
        lateral = float(v[1] * self.unit[0] - v[0] * self.unit[1])
        yaw = float(d.qvel[5] - self.cmd.yaw)
        requested = self.magnitude * target["speed"]
        tracking = (
            abs(forward - requested) <= target["error"]
            and abs(lateral) <= target["lateral"]
            and abs(yaw) <= target["yaw"]
        )
        low, high = w.bounds()
        span = w.spec["arena"]["obstacle"]["span"]
        delta = d.xpos[1, :2] - self.origin
        r = Sample(
            t=self.cmd.t + (0 if self.first else self.offset * w.dt),
            low=float(low[:, 2].min()),
            left=float(low[:, 0].min()),
            right=float(high[:, 0].max()),
            over=bool(low[:, 1].min() > -span / 2 and high[:, 1].max() < span / 2),
            x=float(d.xpos[1, 0]),
            z=float(d.xpos[1, 2]),
            com=float(d.subtree_com[1, 2]),
            launch=self.first and self.cmd.jump and self.driver.active == "launch",
            forward=forward,
            lateral=lateral,
            requested=requested,
            yaw_error=yaw,
            tracking=tracking,
            progress=float(delta @ self.heading),
            drift=float(delta[1] * self.heading[0] - delta[0] * self.heading[1]),
            push=self.driver.active == "wall",
            hold=self.driver.held or "",
            attack=self.first and self.cmd.attack,
            outgoing=tuple(-BEARINGS @ d.qvel[:3]),
        )
        self.offset = 1 if self.first else self.offset + 1
        self.first = False
        for e in w.contacts:
            if e["phase"] == "end":
                continue
            role, other = e["roles"]
            r.floor |= other == "floor"
            r.drag |= role == "body" and other == "floor"
            r.roof |= other == "roof"
            r.clip |= other == "obstacle"
            r.hazard |= other == "weapon"
            r.bad |= e["depth"] > 0.006 or role == "body" and other in ("floor", "wall")
            r.spike_touch |= role == "spike" and other == "chassis"
            if other == "wall" and role in ("rubber", "spike"):
                tip, key = e["ids"]
                mask = self.axes[tip]
                work = float((w.bus.applied[mask] @ w.bus.speed[mask]) * w.dt)
                force, slip, j, _ = r.walls.get(key, (0, 0, 0, 0))
                r.walls[key] = (
                    force + e["force"],
                    max(slip, e["slip"]),
                    j + work,
                    r.outgoing[int(key[-1])],
                )
        r.stable = bool(
            r.floor and not r.bad and abs(d.qvel[2]) < 0.25 and np.linalg.norm(d.qvel[3:5]) < 1.0
        )
        previous = self.rows[-1] if self.rows else None
        if previous:
            r.vertical = (r.com - previous.com) / w.dt
        if r.launch:
            self.launch_time = r.t
            self.takeoff_com = None
        if self.launch_time is not None:
            if r.t - self.launch_time > w.spec["control"]["launch_s"] + 0.1:
                self.launch_time = None
            elif previous and previous.floor and not r.floor and r.low > 0:
                self.takeoff_com = previous.com
                self.launch_time = None
        if r.floor:
            self.takeoff_com = None
        r.takeoff_com = self.takeoff_com
        self.rows.append(r)


def longest(rows, predicate):
    best = (0, 0)
    start = 0
    for i, r in enumerate(rows):
        if not predicate(r):
            start = i + 1
        elif i - start + 1 > best[1] - best[0]:
            best = (start, i + 1)
    return rows[best[0] : best[1]]


def drive_terms(rows, goal):
    """Signed progress up to the stick request, with a separate tracking cost."""
    progress = error = 0.0
    for r in rows:
        if r.requested and r.floor and not (r.bad or r.drag):
            progress += max(-goal["speed"], min(r.forward, r.requested))
        excess = max(0.0, r.forward - r.requested) if r.requested else abs(r.forward)
        error += (excess + 0.4 * abs(r.lateral)) / goal["speed"] + 0.08 * abs(r.yaw_error)
    return progress / (len(rows) * goal["speed"]), min(1.0, error / len(rows))


def loaded_faces(r, goal):
    return {
        int(key[-1]) % 2
        for key, (force, slip, _, _) in r.walls.items()
        if force >= goal["force"] and slip <= goal["slip"]
    }


def holding(r, skill, goal):
    return not r.floor and r.hold == skill and len(loaded_faces(r, goal)) == 2


def flight(s, rows, dt):
    goal = s["targets"]["launch"]
    b = s["arena"]["obstacle"]
    first = next((i for i, r in enumerate(rows) if r.launch), None)
    if first is None:
        return dict(passed=False, reason="no launch request")
    # Ignore the initial drop. Examine one continuous departure only.
    start = next(
        (
            i
            for i in range(max(1, first), len(rows))
            if rows[i - 1].floor and not rows[i].floor and rows[i].low > 0
        ),
        None,
    )
    if start is None or rows[start].t - rows[first].t > s["control"]["launch_s"] + 0.1:
        return dict(passed=False, reason="no supported takeoff")
    end = next((i for i in range(start, len(rows)) if rows[i].floor), len(rows))
    air = rows[start:end]
    after = rows[end:]
    stable = longest(after, lambda r: r.stable and r.tracking)
    settled = bool(
        len(stable) * dt >= goal["settle_s"]
        and after
        and not any(r.bad or r.roof for r in after)
        and after[-1].stable
        and after[-1].tracking
    )
    near, far = b["x"] - b["width"] / 2, b["x"] + b["width"] / 2
    above = [r for r in air if r.right >= near and r.left <= far]
    clean = bool(
        above
        and after
        and air[0].right < near
        and min(r.left for r in after) > far
        and all(r.over and r.low >= goal["height"] for r in above)
        and not any(r.clip for r in rows)
    )
    rise = max(r.com for r in air) - rows[start - 1].com
    result = dict(
        clearance=max(r.low for r in air),
        com=rise,
        body=max(r.z for r in air),
        obstacle=min((r.low for r in above), default=0.0),
        crossed=clean,
        air_s=len(air) * dt,
        progress=air[-1].progress,
        drift=max(abs(r.drift) for r in air),
        takeoff_s=rows[start].t - rows[first].t,
        landed=settled,
        recovery_s=stable[0].t - after[0].t if stable else None,
    )
    valid = (
        settled
        and rise > 1e-4
        and result["air_s"] >= goal["air_s"]
        and result["drift"] <= goal["lateral"]
        and not any(r.roof or r.bad or r.clip or r.low < -0.001 for r in air)
    )
    metric = goal["metric"]
    met = clean if metric == "obstacle" else result[metric] >= goal["height"]
    return dict(
        result,
        passed=bool(valid and met),
        reason="controlled" if valid else "invalid flight or landing",
    )


def verdict(s, skill, rows, events=(), variant=""):
    if len(rows) < 2:
        return dict(passed=False, reason="missing trial")
    dt = rows[1].t - rows[0].t
    t = s["targets"]
    g = t[skill]
    drag = sum(r.drag for r in rows) * dt
    stable = longest(rows, lambda r: r.stable and r.tracking)
    if skill == "launch":
        result = flight(s, rows, dt)
        onset = next((r.t for r in rows if r.launch), None)
        if onset is not None:
            result["loaded_upward_m_s"] = max(
                (
                    max(0.0, r.vertical)
                    for r in rows
                    if onset <= r.t < onset + s["control"]["launch_s"] and r.floor and not r.bad
                ),
                default=0.0,
            )
        return result
    if skill == "drive":

        def good(r):
            return (
                r.floor
                and abs(r.lateral) <= g["lateral"]
                and abs(r.yaw_error) <= g["yaw"]
                and abs(r.forward - r.requested) <= g["error"]
                and r.requested >= g["speed"] * 0.99
            )

        sustained = longest(rows, good)
        ok = len(sustained) * dt >= g["duration"] and drag <= g["drag_s"]
        if variant == "recovery":
            ok = bool(stable and stable[0].t <= g["recovery_s"] and len(stable) * dt >= 0.1)
        if variant == "reversal":
            ok &= all(
                any(good(r) if r.requested else r.tracking for r in part)
                for part in (rows[: len(rows) // 3], rows[len(rows) * 2 // 3 :])
            )
            ok &= any(not r.requested and r.tracking for r in rows)
        progress, error = drive_terms(rows, g)
        moving = [r.forward for r in rows if r.requested]
        return dict(
            passed=bool(ok),
            mean_forward=sum(moving) / max(1, len(moving)),
            quality=progress - error - sum(r.bad or r.drag for r in rows) / len(rows),
            drag_s=drag,
            sustained_s=len(sustained) * dt,
            sustained=min((r.forward for r in sustained), default=0.0),
            peak=max(r.forward for r in rows),
            tracking=sum(r.tracking for r in rows) / len(rows),
            recovery_s=stable[0].t if stable else None,
        )
    if skill == "attack":
        counts = {k: sum(name == k for _, name in events) for k in ("hit", "received", "trade", "jam")}
        onset = next((r.t for r in rows if r.attack), None)
        first = next((time for time, name in events if name == "hit"), None)
        recovered = bool(rows[-1].stable and rows[-1].tracking)
        aerial = any(
            not r.floor
            and r.low > 0.005
            and r.spike_touch
            and any(name == "hit" and abs(time - r.t) < dt for time, name in events)
            for r in rows
        )
        ok = (
            counts["hit"] >= g["hits"]
            and counts["received"] <= g["received"]
            and recovered
            and (variant != "air" or aerial)
        )
        return dict(
            counts,
            passed=bool(ok),
            miss=not counts["hit"],
            recovered=recovered,
            false_activations=sum(r.spike_touch and onset is None for r in rows),
            tracking=sum(r.tracking for r in rows) / len(rows),
            aerial=aerial,
            time_to_hit=first - onset if first is not None and onset is not None else None,
        )
    if skill == "wall":
        attempts = []
        for i in range(4):
            key = f"wall{i}"
            loaded = longest(rows, lambda r: key in r.walls and r.push and not r.floor)
            if not loaded:
                continue
            impulse = sum(r.walls[key][0] for r in loaded) * dt
            work = sum(r.walls[key][2] for r in loaded)
            release = next((r for r in rows if r.t > loaded[-1].t and key not in r.walls), None)
            out = float(release.outgoing[i]) if release and release.outgoing else 0.0
            landed = bool(
                release
                and not release.floor
                and rows[-1].stable
                and rows[-1].tracking
                and not any(r.bad or r.roof for r in rows if r.t >= loaded[0].t)
            )
            ok = (
                landed
                and impulse >= g["impulse"]
                and work >= g["work"]
                and out >= g["outgoing"]
                and len(loaded) * dt >= g["load_s"]
            )
            attempts.append(
                dict(
                    passed=bool(ok),
                    wall=key,
                    impulse=impulse,
                    work=work,
                    outgoing=out,
                    approach=float(loaded[0].walls[key][3]),
                    slip=max(r.walls[key][1] for r in loaded),
                    loaded_s=len(loaded) * dt,
                    release=release.t if release else None,
                    landed=landed,
                )
            )
        return max(
            attempts,
            key=lambda a: (a["passed"], a["impulse"]),
            default=dict(passed=False, reason="no commanded loaded contact"),
        )
    b = t["brace"]

    held = longest(rows, lambda r: holding(r, skill, b))
    rise = held[-1].com - held[0].com if held else 0.0
    ok = len(held) * dt >= b["hold_s"]
    if skill == "climb":
        ok &= rise >= g["rise"] and rows[-1].stable and rows[-1].tracking
    return dict(
        passed=bool(ok),
        hold_s=len(held) * dt,
        support_s=len(
            longest(
                rows, lambda r: not r.floor and not r.bad and r.hold == skill and loaded_faces(r, b)
            )
        )
        * dt,
        rise=rise,
        floor_s=sum(r.floor for r in rows) * dt,
        peak_slip=max((v[1] for r in held for v in r.walls.values()), default=0.0),
    )


def interval(k, n):
    if not n:
        return [0.0, 1.0]
    p, z = k / n, 1.96
    mid = p + z * z / (2 * n)
    r = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [max(0, (mid - r) / (1 + z * z / n)), min(1, (mid + r) / (1 + z * z / n))]
