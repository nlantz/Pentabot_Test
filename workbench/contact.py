"""Resolved cage materials, opponent dynamics and substep evidence."""

from collections import Counter
from xml.etree.ElementTree import SubElement as add

import mujoco as mj
import numpy as np

from physics import Cage
from .design import check

SPINNERS = ("vertical", "horizontal", "shell")
SCENES = ("empty", "obstacle", "target", *SPINNERS)


def build(w, world, contact):
    a = w.spec["arena"]
    check(w.scene in SCENES, "scene")
    cage = Cage(a["width"], a["depth"], a["height"])
    cage.build(world)
    for i in range(4):
        w.parts[f"wall{i}"] = ("arena", "wall", f"wall{i}")
    if a["roof"]:
        add(
            world,
            "geom",
            name="roof",
            type="box",
            pos=f"0 0 {cage.height+.025}",
            size=f"{cage.width/2} {cage.depth/2} .025",
            rgba=".66 .86 1 .09",
        )
        w.parts["roof"] = ("arena", "roof", "roof")
    if w.scene == "obstacle":
        b = a["obstacle"]
        h = w.spec["targets"]["launch"]["height"]
        add(
            world,
            "geom",
            name="obstacle",
            type="box",
            size=f'{b["width"]/2} {b["span"]/2} {h/2}',
            pos=f'{b["x"]} 0 {h/2}',
            rgba=".94 .6 .2 1",
        )
        w.parts["obstacle"] = ("arena", "obstacle", "obstacle")
    w.enemy = w.scene in SPINNERS
    if w.enemy or w.scene == "target":
        o = a["opponent"]
        base = add(world, "body", name="opponent", pos=f'{o["x"]} {o["y"]} .09')
        if w.enemy:
            for k, axis in zip(("x", "y", "yaw"), ("1 0 0", "0 1 0", "0 0 1")):
                add(
                    base, "joint", name="enemy." + k, axis=axis, type="hinge" if k == "yaw" else "slide"
                )
        add(
            base,
            "geom",
            name="chassis",
            type="cylinder",
            size=".125 .085",
            mass="2",
            rgba=".88 .71 .22 1",
        )
        w.parts["chassis"] = ("enemy", "chassis", "enemy")
        if w.enemy:
            rotor = add(base, "body", name="rotor")
            vertical = w.scene == "vertical"
            add(rotor, "joint", name="spin", axis="0 1 0" if vertical else "0 0 1")
            # The red physical solid itself is the hazard, even when stalled.
            if w.scene == "shell":
                shape = dict(type="cylinder", size=".19 .088")
            elif vertical:
                # Short vertical paddle on the nose, high enough to clear the floor.
                rotor.set("pos", "-.165 0 0")
                shape = dict(type="box", size=".07 .054 .018")
            else:
                shape = dict(type="box", size=".206 .034 .021")
            add(rotor, "geom", name="hazard", mass=".18", rgba=".99 .13 .18 1", **shape)
            add(
                rotor,
                "site",
                name="index",
                pos=".055 0 .02" if vertical else ".16 0 .09",
                size=".012",
                rgba="1 1 .8 1",
            )
            w.parts["hazard"] = ("enemy", "weapon", "enemy")
    for name, (owner, role, material) in w.parts.items():
        if owner != "player" or role == "pivot":
            continue
        for surface, (other, _, key) in w.parts.items():
            if other != "player":
                mu = a["pairs"][material][key]
                add(
                    contact,
                    "pair",
                    name=name + "-" + surface,
                    geom1=name,
                    geom2=surface,
                    friction=f"{mu} {mu} .0001 .00001 .00001",
                    solref=".002 1",
                    solimp=".98 .995 .001",
                )


def drive_opponent(w):
    d = w.data
    o = w.spec["arena"]["opponent"]
    angle = d.qpos[-2]
    desired = w.patrol
    if o["behavior"] == "approach":
        desired = np.arctan2(*(d.xpos[1, :2] - d.body("opponent").xpos[:2])[::-1])
    elif o["behavior"] == "patrol":
        desired += np.pi * (int(d.time / 1.5) % 2)
    # The paddle is mounted on local -X. Wrap the yaw error so the
    # chassis also turns when its initial bearing is exactly opposite.
    delta = (desired - angle) % (2 * np.pi) - np.pi
    velocity = -o["speed"] * np.array([np.cos(angle), np.sin(angle)])
    if o["behavior"] == "idle":
        velocity *= 0
        delta = 0
    d.qfrc_applied[-4:-2] = np.clip(18 * (velocity - d.qvel[-4:-2]), -9, 9)
    d.qfrc_applied[-2] = np.clip(0.4 * delta - 0.09 * d.qvel[-2], -0.4, 0.4)
    d.qfrc_applied[-1] = np.clip(0.1 * (o["spin"] - d.qvel[-1]), -0.5, 0.5)


def velocity(w, gid, point):
    bid = w.model.geom_bodyid[gid]
    if not bid:
        return np.zeros(3)
    d = w.data
    v = d.cvel[bid]
    # Fixed-size 3D cross product for the contact log. Avoid generic
    # broadcasting and axis normalization at every sampled foot contact.
    x, y, z = point - d.subtree_com[w.model.body_rootid[bid]]
    a, b, c = v[:3]
    return v[3:] + np.array([b * z - c * y, c * x - a * z, a * y - b * x])


class Contacts:
    """Track raw pairs independently from engagement-level attack/receive credit."""

    def __init__(self, w):
        self.parts = {w.model.geom(k).id: (k, *v) for k, v in w.parts.items()}
        self.active = {}
        self.clear_at = {}
        self.counts = Counter()
        self.last = {}
        self.timeline = []
        self.origin = 0.0

    def score(self, w, rows):
        t = max(0.0, w.data.time - w.dt - self.origin)
        cfg = w.spec["control"]
        current = {}
        for e in rows:
            key = tuple(e["ids"])
            old = self.active.get(key)
            e.update(
                t=t,
                phase="continue" if old else "begin",
                hit=False,
                jam=False,
                received=False,
                trade=False,
            )
            role, other = e["roles"]
            if other == "weapon" and not old and t >= self.clear_at.get("weapon", 0):
                e["received"] = True
                self.clear_at["weapon"] = float("inf")
            if role == "spike" and other == "chassis":
                directed = (
                    w.attack
                    and e.get("aimed", True)
                    and min(e["closing"], e["own"]) >= cfg["closing"]
                    and e["axial"] > 0.5
                )
                e["armed"] = bool(w.attack and (old["armed"] if old else directed))
                e["press"] = (
                    (old["press"] if old else 0) + w.dt
                    if e["armed"] and e["force"] * e["axial"] >= cfg["jam_n"]
                    else 0
                )
                e["impact"] = (old["impact"] if old else 0) + e["impulse"]
                if e["armed"]:
                    for flag, ok in (
                        ("hit", e["impact"] >= cfg["impact_ns"]),
                        ("jam", e["press"] >= cfg["jam_s"]),
                    ):
                        if ok and t >= self.clear_at.get(flag, 0):
                            e[flag] = True
                            self.clear_at[flag] = float("inf")
            current[key] = e
        for key, old in self.active.items():
            if key not in current:
                rows.append(
                    dict(
                        old,
                        t=t,
                        phase="end",
                        impulse=0.0,
                        force=0.0,
                        received=False,
                        hit=False,
                        jam=False,
                        trade=False,
                    )
                )
        for flag, role in (("weapon", "weapon"), ("hit", "chassis"), ("jam", "chassis")):
            if any(
                e["roles"][1] == role and (flag == "weapon" or e["roles"][0] == "spike")
                for e in self.active.values()
            ) and not any(
                e["roles"][1] == role and (flag == "weapon" or e["roles"][0] == "spike")
                for e in current.values()
            ):
                if flag in self.clear_at:
                    self.clear_at[flag] = t + 0.012
        self.active = current
        for e in rows:
            for flag in ("received", "hit", "jam"):
                if e[flag]:
                    self.last[flag] = t
                    self.counts[flag] += 1
                    self.timeline.append([t, flag])
            if (e["hit"] or e["received"]) and all(
                t - self.last.get(k, -1) < 0.02 for k in ("hit", "received")
            ):
                e["trade"] = True
                self.counts["trade"] += 1
                self.timeline.append([t, "trade"])
                self.last.clear()
        return rows

    def sample(self, w):
        m, d = w.model, w.data
        found = {}
        for i, c in enumerate(d.contact):
            g, h = map(int, c.geom)
            sign = 1
            if self.parts[g][1] != "player":
                g, h, sign = h, g, -1
            if self.parts[g][1] != "player":
                continue
            f = np.empty(6)
            mj.mj_contactForce(m, d, i, f)
            if f[0] <= 1e-8:
                continue
            if (g, h) in found:
                row = found[g, h]
                row["force"] += float(f[0])
                row["impulse"] += float(f[0]) * w.dt
                continue
            name, _, role, _ = self.parts[g]
            other, _, kind, _ = self.parts[h]
            normal = c.frame[:3] * sign
            own = velocity(w, g, c.pos)
            v = own - velocity(w, h, c.pos)
            axial = 0
            if role == "spike":
                body, axis = w.tips[name]
                axial = float(normal @ d.body(body).xmat.reshape(3, 3) @ axis)
            aimed = True
            if role == "spike" and w.attack:
                aim = d.xmat[1].reshape(3, 3)[:, :2] @ w.aim
                aimed = bool(normal @ aim > 0.5 * np.linalg.norm(aim))
            found[g, h] = dict(
                aimed=aimed,
                ids=[name, other],
                roles=[role, kind],
                point=c.pos.tolist(),
                closing=float(v @ normal),
                own=float(own @ normal),
                axial=axial,
                slip=float(np.linalg.norm(v - (v @ normal) * normal)),
                normal=normal.tolist(),
                vector=(-sign * (f[:3] @ c.frame.reshape(3, 3))).tolist(),
                force=float(f[0]),
                impulse=float(f[0]) * w.dt,
                depth=float(-c.dist),
                active=bool(kind == "weapon" and abs(d.qvel[-1]) > 0.1),
            )
        return self.score(w, list(found.values()))
