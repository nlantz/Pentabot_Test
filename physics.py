"""Floating Pentabot in MuJoCo. The boundary converts CAD mm and degrees to SI."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, degrees, isfinite
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from pentabot import Angles, Design, LEGS, LIMITS, RESET

MM = 0.001
DT = 0.001
CONTROL_STEPS = 20


@dataclass(frozen=True)
class Servo:
    torque: float = 2.5  # N m
    speed: float = 6.0   # rad/s, maximum driven speed
    kp: float = 35.0
    kv: float = 0.65

    def __post_init__(self):
        if any(not isfinite(x) or x <= 0 for x in vars(self).values()):
            raise ValueError("Servo settings must be finite and positive")


def radians(angles: Sequence[Angles]) -> np.ndarray:
    return np.deg2rad([getattr(a, name) for a in angles for name in LIMITS])


def _model(design: Design, servo: Servo) -> mj.MjModel:
    straight = design.pose([Angles()] * LEGS)
    root = ET.Element("mujoco", model="Pentabot")
    ET.SubElement(root, "option", timestep=str(DT), integrator="implicitfast",
                  cone="elliptic", gravity="0 0 -9.81")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction="0.9 0.005 0.0001", solref="0.002 1", solimp=".98 .995 .001")
    ET.SubElement(default, "joint", armature="0.001", damping="0.025", solreflimit="0.003 1")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 2", dir="0 0 -1")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .05", rgba=".22 .28 .34 1")
    base = ET.SubElement(world, "body", name="Body")
    ET.SubElement(base, "freejoint")
    ET.SubElement(base, "geom", name="Body", type="sphere", size=str(straight.body.radius * MM),
                  mass=str(straight.body.mass), rgba=".85 .9 1 1")
    contact = ET.SubElement(root, "contact")
    actuators = ET.SubElement(root, "actuator")
    for i, leg in enumerate(straight.legs, 1):
        shoulder = leg.upper.start
        azimuth = degrees(atan2(shoulder.Y, shoulder.X))
        upper = ET.SubElement(base, "body", name=leg.upper.name,
                              pos=" ".join(str(x * MM) for x in shoulder), euler=f"0 0 {azimuth}")
        length = (leg.upper.end - shoulder).length * MM
        lower = ET.SubElement(upper, "body", name=leg.lower.name, pos=f"{length} 0 0")
        for joint, limit in LIMITS.items():
            name = f"L{i} {joint}"
            body = lower if joint == "knee" else upper
            stop = min(limit, leg.knee_clearance_deg) if joint == "knee" else limit
            ET.SubElement(body, "joint", name=name, type="hinge", range=f"{-stop} {stop}",
                          axis="0 0 1" if joint == "yaw" else "0 1 0")
            target = np.deg2rad(limit)
            ET.SubElement(actuators, "position", name=name, joint=name,
                          kp=str(servo.kp), kv=str(servo.kv),
                          ctrlrange=f"{-target} {target}", forcerange=f"{-servo.torque} {servo.torque}")
        for body, part, color in [(upper, leg.upper, ".1 .8 .7 1"), (lower, leg.lower, ".4 .65 1 1")]:
            span = (part.end - part.start).length * MM
            ET.SubElement(body, "geom", name=part.name, type="capsule",
                          fromto=f"0 0 0 {span} 0 0", size=str(part.radius * MM),
                          mass=str(part.mass), rgba=color)
        ET.SubElement(lower, "site", name=f"L{i} foot", pos=f"{design.lower_length * MM} 0 0",
                      size=".002", rgba="0 0 0 0")
        # Restore parent-child body contact. The knee instead has a geometric
        # fold stop because its two capsule caps always share a pivot volume.
        ET.SubElement(contact, "pair", geom1="Body", geom2=leg.upper.name,
                      friction=".05 .05 .0001 .0001 .0001", solref="0.002 1", solimp=".98 .995 .001")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Robot:
    def __init__(self, design: Design = Design(), servo: Servo = Servo()):
        self.design = design
        self.servo = servo
        self.model = _model(design, servo)
        self.data = mj.MjData(self.model)
        self.floor = self.model.geom("floor").id
        self.body = self.model.geom("Body").id
        self.lower = {self.model.geom(f"L{i+1} lower").id: i for i in range(LEGS)}
        self.reset()

    def reset(self, angles: Sequence[Angles] = RESET, *, clearance: float = 0.005,
              orientation=(1., 0., 0., 0.)) -> None:
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        self.push_until = 0.
        d.qpos[3:7] = orientation
        d.qpos[7:] = d.ctrl[:] = radians(angles)
        mj.mj_forward(m, d)
        # Capsule bottom is the lowest end centre minus its radius.
        d.qpos[2] = clearance - min(
            d.geom_xpos[i, 2] - m.geom_size[i, 0] - abs(d.geom_xmat[i, 8]) * m.geom_size[i, 1]
            for i in range(1, m.ngeom)
        )
        mj.mj_forward(m, d)

    def push(self, force: float, duration: float = .1) -> None:
        """Apply a horizontal force at the body centre for a bounded time."""
        self.data.xfrc_applied[1, 0] = force
        self.push_until = self.data.time + duration

    def step(self, count: int = CONTROL_STEPS) -> None:
        m, d, servo = self.model, self.data, self.servo
        target = d.ctrl.copy()
        # Limit the position error so kp*error - kv*velocity always brakes
        # beyond the no-load speed. Impacts can still back-drive the joint.
        lead = servo.speed * servo.kv / servo.kp
        for _ in range(count):
            if d.time >= self.push_until:
                d.xfrc_applied[1, 0] = 0
            q = d.qpos[7:]
            d.ctrl[:] = np.clip(target, q - lead, q + lead)
            mj.mj_step(m, d)
        d.ctrl[:] = target

    def feet(self) -> np.ndarray:
        flags = np.zeros(LEGS, dtype=bool)
        for contact in self.data.contact:
            if self.floor in contact.geom:
                index = self.lower.get(int(contact.geom.sum() - self.floor))
                if index is not None:
                    tip = self.data.site_xpos[index]
                    if np.linalg.norm(contact.pos - tip) <= self.design.link_radius * MM + .0005:
                        flags[index] = True
        return flags

    def dragging(self) -> bool:
        return any(self.floor in c.geom and self.body in c.geom for c in self.data.contact)
