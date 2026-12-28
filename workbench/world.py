"""One model for inspection, learning, measurement and live control."""

from xml.etree.ElementTree import Element, SubElement as add, tostring

import mujoco as mj
import numpy as np

from physics import Robot
from . import contact as contacts
from .sensors import Sensors
from .power import Bus, profile
from .design import PERIOD, legs, vector, check


def xyz(values):
    return " ".join(map(str, values))


class World(Robot):
    def __init__(self, spec, scene="empty"):
        self.spec, self.scene = spec, scene
        self.dt = spec["control"]["dt"]
        check(
            0.0001 <= self.dt <= 0.002 and abs(PERIOD / self.dt - round(PERIOD / self.dt)) < 1e-8,
            "control.dt",
            "must divide 20 ms",
        )
        motors = []
        power = spec["power"]
        check(power["watts"] >= 0, "power.watts")
        for name in power["profiles"]:
            profile(power, name)
        self.steps = round(PERIOD / self.dt)
        self.axes, self.motors, neutral = [], [], []
        self.parts = {}
        self.tips = {}
        root = Element("mujoco")
        add(root, "compiler", angle="radian", inertiagrouprange="0 3")
        add(root, "option", timestep=str(self.dt), integrator="implicitfast", cone="elliptic")
        default = add(root, "default")
        add(default, "geom", solref=".002 1", solimp=".98 .995 .001")
        add(default, "joint", solreflimit=".003 1")
        world = add(root, "worldbody")
        add(world, "light", pos="0 0 2", dir="0 0 -1", castshadow="false", ambient=".44 .44 .44")
        assets = add(root, "asset")
        add(
            assets,
            "texture",
            type="2d",
            name="grid",
            builtin="checker",
            width="128",
            height="128",
            rgb1=".26 .32 .41",
            rgb2=".21 .27 .34",
        )
        add(
            assets,
            "material",
            name="ground",
            texture="grid",
            texuniform="true",
            texrepeat="2 2",
            specular="0",
        )
        add(world, "geom", name="floor", type="plane", size="0 0 .05", material="ground")
        self.parts["floor"] = ("arena", "floor", "floor")
        contact = add(root, "contact")
        actuators = add(root, "actuator")
        r = spec["robot"]
        base = add(world, "body", name="Body")
        add(base, "freejoint")
        add(
            base,
            "geom",
            name="Body",
            type="sphere",
            size=str(0.001 * r["radius"]),
            mass=str(r["mass"]),
            rgba=".85 .91 1 1",
        )
        self.parts["Body"] = ("player", "body", "frame")
        for limb, pos, rot, leg in legs(spec):
            parent = base
            prev = None
            for i, b in enumerate(leg["stations"]):
                name = limb + "." + b["id"]
                body = add(parent, "body", name=name, pos=xyz(pos), euler=xyz(rot))
                for a in b["axes"]:
                    axis = limb + "." + a["id"]
                    motor = profile(power, a["actuator"], axis)
                    motors.append(motor)
                    if not r["includes_motors"] and motor.mass:
                        add(
                            body,
                            "geom",
                            type="sphere",
                            size=".008",
                            mass=str(motor.mass),
                            contype="0",
                            conaffinity="0",
                            rgba="0 0 0 0",
                        )
                    self.axes.append(axis)
                    self.motors.append(a["actuator"])
                    neutral.append(np.deg2rad(a["neutral"]))
                    add(
                        body,
                        "joint",
                        name=axis,
                        axis=xyz(a["axis"]),
                        range=xyz(np.deg2rad(a["range"])),
                        damping=str(motor.damping),
                        armature=str(motor.armature),
                    )
                    add(actuators, "motor", name=axis, joint=axis)
                length, rad = 0.001 * b["length"], 0.001 * b["radius"]
                end = np.array([length, 0.0, 0.0])
                # Infer inertia from the complete link, independently of contact subdivisions.
                add(
                    body,
                    "geom",
                    type="capsule",
                    fromto=xyz([0, 0, 0, *end]),
                    size=str(rad),
                    mass=str(b["mass"]),
                    contype="0",
                    conaffinity="0",
                    rgba="0 0 0 0",
                )

                def segment(key, start, stop, radius, role, material, color, mass=0, **kw):
                    self.parts[key] = ("player", role, material)
                    add(
                        body,
                        "geom",
                        name=key,
                        type="capsule",
                        fromto=xyz([*start, *stop]),
                        size=str(radius),
                        mass=str(mass),
                        rgba=color,
                        **kw
                    )

                cut = end.copy()
                if i == len(leg["stations"]) - 1:
                    tip = leg["tip"]
                    role = tip["type"]
                    site = end + 0.001 * tip["reach"] * vector(tip["axis"], "tip", True)
                    if not tip["reach"]:
                        cut[0] -= min(2 * rad, length * 0.3)
                    key = limb + ".tip"
                    self.tips[key] = (name, vector(tip["axis"], "tip", True))
                    segment(
                        key,
                        cut,
                        site,
                        0.001 * tip["radius"],
                        role,
                        role,
                        ".98 .31 .16 1" if role == "spike" else ".46 .97 .39 1",
                        tip["mass"],
                    )
                    add(body, "site", name=key, pos=xyz(site), size=".002", rgba="0 0 0 0")
                segment(
                    name,
                    [0, 0, 0],
                    cut,
                    rad,
                    "shaft",
                    "frame",
                    ".15 .81 .72 1" if i % 2 == 0 else ".32 .63 1 1",
                )
                if prev is None:
                    add(contact, "pair", geom1="Body", geom2=name, friction=".05 .05 .0001 .0001 .0001")
                else:
                    # Only adjacent links lose automatic contacts. Test their lengths
                    # outside a two-radius pivot region using explicit collision pairs.
                    last, span, radius = prev
                    gap = radius + rad
                    check(gap < min(length, span), name, "insufficient space around pivot")
                    for node, key, lo, hi, size in [
                        (parent, last + ".distal", 0, span - gap, radius),
                        (body, name + ".proximal", gap, length, rad),
                    ]:
                        add(
                            node,
                            "geom",
                            name=key,
                            type="capsule",
                            fromto=xyz([lo, 0, 0, hi, 0, 0]),
                            size=str(size),
                            mass="0",
                            contype="0",
                            conaffinity="0",
                            rgba="0 0 0 0",
                        )
                        self.parts[key] = ("player", "pivot", "frame")
                    add(contact, "pair", geom1=last + ".distal", geom2=name + ".proximal")
                    if i == len(leg["stations"]) - 1:
                        add(contact, "pair", geom1=last, geom2=limb + ".tip")
                pos, rot, parent, prev = end, (0, 0, 0), body, (name, length, rad)
        contacts.build(self, world, contact)
        self.model = m = mj.MjModel.from_xml_string(tostring(root, encoding="unicode"))
        self.data = mj.MjData(m)
        self.floor, self.body = m.geom("floor").id, m.geom("Body").id
        self.player = np.array(
            [
                m.geom(k).id
                for k, (owner, role, _) in self.parts.items()
                if owner == "player" and role != "pivot"
            ]
        )
        self.mass = float(m.body_subtreemass[1])
        self.neutral = np.array(neutral)
        self.limits = m.jnt_range[1 : 1 + len(neutral)]
        self.bus = Bus(self.axes, motors, power["watts"], self.dt)
        self.sensors = Sensors(self)
        for k, (owner, _, _) in self.parts.items():
            if owner != "player":
                m.geom_group[m.geom(k).id] = 1
        self.reset()
        check(
            not self.interference(0.001),
            "robot.leg",
            "interference at neutral pose " + str(self.interference(0.001)),
        )
        self.footprint = np.ptp(self.bounds().reshape(-1, 3), axis=0)
        self.travel = np.diff(self.limits).ravel()
        # Cache geometry once at the design's neutral pose, before any spawn.
        # No runtime pose, world velocity or contacts enter this mapping.
        self.feet = self.data.site_xpos[: len(self.tips)] - self.data.xpos[1]
        self.leg_index = np.array([list(self.tips).index(k.split(".")[0] + ".tip") for k in self.axes])
        joints = slice(1, 1 + len(self.axes))
        jac = np.cross(
            self.data.xaxis[joints],
            self.data.site_xpos[self.leg_index] - self.data.xanchor[joints],
        )
        self.foot_inverse = np.zeros_like(jac)
        for i in range(len(self.tips)):
            mask = self.leg_index == i
            columns = jac[mask]
            # Damped inverse also works for legs with fewer than three axes.
            self.foot_inverse[mask] = columns @ np.linalg.inv(
                columns.T @ columns + 0.025**2 * np.eye(3)
            )

    def interference(self, tolerance=1e-6):
        return [
            [self.model.geom(g).name for g in c.geom]
            for c in self.data.contact
            if c.dist < -tolerance
            and all(self.parts[self.model.geom(g).name][0] == "player" for g in c.geom)
        ]

    def bounds(self):
        d, ids = self.data, self.player
        sizes = self.model.geom_size[ids]
        extent = sizes[:, :1] + np.abs(d.geom_xmat[ids, 2::3]) * sizes[:, 1:2]
        return np.array([d.geom_xpos[ids] - extent, d.geom_xpos[ids] + extent])

    def clearance(self):
        return self.bounds()[0, :, 2].min()

    def reset(self, pose=None, *, orientation=(1, 0, 0, 0), xy=(0, 0), clearance=0.005, seed=0):
        m, d = self.model, self.data
        self.bus.clear()
        self.attack = False
        self.aim = (1.0, 0.0)
        self.enabled = np.ones(len(self.axes), bool)
        self.log = contacts.Contacts(self)
        self.events = []
        self.patrol = np.random.default_rng(seed).uniform(-np.pi, np.pi)
        mj.mj_resetData(m, d)
        self.target = self.neutral.copy() if pose is None else np.asarray(pose).copy()
        d.qpos[:2], d.qpos[3:7] = xy, orientation
        d.qpos[7 : 7 + len(self.axes)] = self.target
        mj.mj_forward(m, d)
        d.qpos[2] = clearance - self.clearance()
        mj.mj_forward(m, d)
        self.contacts = []
        self.sensors.reset(self, seed)

    def step(self, action=None, sample=None, count=None):
        if action is not None:
            self.target = np.clip(
                self.target + self.spec["control"]["slew"] * np.clip(action, -1, 1), *self.limits.T
            )
        self.events = []
        for _ in range(count or self.steps):
            if self.enemy:
                contacts.drive_opponent(self)
            self.bus.demand(self.target, self.data)
            self.data.ctrl[: len(self.axes)] *= self.enabled
            mj.mj_step(self.model, self.data)
            self.bus.measure(self.data)
            self.contacts = self.log.sample(self)
            self.events.extend(self.contacts)
            self.sensors.tick(self)
            if sample:
                sample()
