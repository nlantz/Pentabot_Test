"""Floating Pentabot in MuJoCo. The boundary converts CAD mm and degrees to SI."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from pentabot import Angles, Design, LEGS, LIMITS, RESET

MM = 0.001
DT = 0.001
CONTROL_STEPS = 20
BEARINGS = np.array([[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.]])
WALL_GROUP = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)


@dataclass(frozen=True)
class Cage:
    """Inside dimensions in metres. Panel friction overrides the robot default."""
    width: float = 4.88
    depth: float = 4.88
    height: float = 1.22
    friction: float = .55

    def __post_init__(self):
        if any(not isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError("Cage dimensions and friction must be positive")

    def build(self, world):
        x, y, z = self.width/2, self.depth/2, self.height/2
        for i, (dx, dy, _) in enumerate(BEARINGS):
            size = (.025, y, z) if dx else (x, .025, z)
            ET.SubElement(world, "geom", name=f"wall{i}", type="box", group="1",
                          pos=f"{dx*(x+.025)} {dy*(y+.025)} {z}", priority="1",
                          size=" ".join(map(str, size)), friction=f"{self.friction} .005 .0001",
                          rgba=".32 .68 .88 .26" if dx else ".96 .64 .24 .26")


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


def _model(design: Design, servo: Servo, cage: Cage | None = None) -> mj.MjModel:
    root = ET.Element("mujoco", model="Pentabot")
    ET.SubElement(root, "option", timestep=str(DT), integrator="implicitfast",
                  cone="elliptic", gravity="0 0 -9.81")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction="0.9 0.005 0.0001", solref="0.002 1", solimp=".98 .995 .001")
    ET.SubElement(default, "joint", armature="0.001", damping="0.025", solreflimit="0.003 1")
    # A fixed ground pattern makes translation visible in the following camera.
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "texture", name="tiles", type="2d", builtin="checker",
                  width="128", height="128", rgb1=".19 .25 .31", rgb2=".23 .30 .36")
    ET.SubElement(assets, "material", name="ground", texture="tiles", texuniform="true",
                  texrepeat="2.5 2.5", specular="0")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 2", dir="0 0 -1")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .05", material="ground")
    if cage:
        cage.build(world)
    base = ET.SubElement(world, "body", name="Body")
    ET.SubElement(base, "freejoint")
    ET.SubElement(base, "geom", name="Body", type="sphere", size=str(design.body_radius * MM),
                  mass=str(design.body_mass), rgba=".85 .9 1 1")
    contact = ET.SubElement(root, "contact")
    actuators = ET.SubElement(root, "actuator")
    for i, (azimuth, shoulder) in enumerate(design.mounts(), 1):
        upper = ET.SubElement(base, "body", name=f"L{i} upper",
                              pos=" ".join(str(x * MM) for x in shoulder), euler=f"0 0 {azimuth}")
        length = design.upper_length * MM
        lower = ET.SubElement(upper, "body", name=f"L{i} lower", pos=f"{length} 0 0")
        for joint, limit in LIMITS.items():
            name = f"L{i} {joint}"
            body = lower if joint == "knee" else upper
            stop = min(limit, design.knee_clearance_deg) if joint == "knee" else limit
            ET.SubElement(body, "joint", name=name, type="hinge", range=f"{-stop} {stop}",
                          axis="0 0 1" if joint == "yaw" else "0 1 0")
            target = np.deg2rad(limit)
            ET.SubElement(actuators, "position", name=name, joint=name,
                          kp=str(servo.kp), kv=str(servo.kv),
                          ctrlrange=f"{-target} {target}", forcerange=f"{-servo.torque} {servo.torque}")
        for body, span, color in [(upper, design.upper_length, ".1 .8 .7 1"),
                                  (lower, design.lower_length, ".4 .65 1 1")]:
            ET.SubElement(body, "geom", name=body.attrib["name"], type="capsule",
                          fromto=f"0 0 0 {span * MM} 0 0", size=str(design.link_radius * MM),
                          mass=str(design.link_mass), rgba=color)
        ET.SubElement(lower, "site", name=f"L{i} foot", pos=f"{design.lower_length * MM} 0 0",
                      size=".002", rgba="0 0 0 0")
        # Restore parent-child body contact. The knee instead has a geometric
        # fold stop because its two capsule caps always share a pivot volume.
        ET.SubElement(contact, "pair", geom1="Body", geom2=f"L{i} upper",
                      friction=".05 .05 .0001 .0001 .0001", solref="0.002 1", solimp=".98 .995 .001")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Robot:
    def __init__(self, design: Design = Design(), servo: Servo = Servo(), cage: Cage | None = None):
        self.design = design
        self.servo = servo
        self.cage = cage
        self.model = _model(design, servo, cage)
        self.data = mj.MjData(self.model)
        self.floor = self.model.geom("floor").id
        self.body = self.model.geom("Body").id
        self.walls = {self.model.geom(f"wall{i}").id: i for i in range(4)} if cage else {}
        self.lower = {self.model.geom(f"L{i+1} lower").id: i for i in range(LEGS)}
        self.reset()

    def reset(self, angles: Sequence[Angles] = RESET, *, clearance: float = 0.005,
              orientation=(1., 0., 0., 0.), xy=(0., 0.)) -> None:
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        self.push_steps = 0
        d.qpos[:2] = xy
        d.qpos[3:7] = orientation
        d.qpos[7:] = d.ctrl[:] = radians(angles)
        mj.mj_forward(m, d)
        d.qpos[2] = clearance - self.clearance()
        mj.mj_forward(m, d)

    def clearance(self) -> float:
        """Signed distance from the lowest sphere or capsule to the floor."""
        d = self.data
        sizes = self.model.geom_size[self.body:]
        return float(np.min(d.geom_xpos[self.body:, 2] - sizes[:, 0] -
                            np.abs(d.geom_xmat[self.body:, 8]) * sizes[:, 1]))

    def ranges(self):
        """Ideal heading-stabilized proximity rays in +X, +Y, -X, -Y order."""
        d = self.data
        hits = np.array([mj.mj_ray(self.model, d, d.qpos[:3], direction,
                                   WALL_GROUP, True, -1, None) for direction in BEARINGS])
        return np.where(hits < 0., np.inf, hits)

    def wall_contacts(self):
        return [self.walls[int(g)] for c in self.data.contact for g in c.geom if g in self.walls]

    def push(self, force: float, duration: float = .1) -> None:
        """Apply a horizontal force at the body centre for a bounded time."""
        self.push_force = force
        self.push_steps = round(duration / DT)

    def step(self, count: int = CONTROL_STEPS, *, sample: Callable[[], None] | None = None) -> None:
        m, d, servo = self.model, self.data, self.servo
        target = d.ctrl.copy()
        # Limit the position error so kp*error - kv*velocity always brakes
        # beyond the no-load speed. Impacts can still back-drive the joint.
        lead = servo.speed * servo.kv / servo.kp
        # The viewer owns xfrc_applied for mouse interactions. The free
        # joint's X coordinate applies an independent force at the origin.
        external = d.qfrc_applied[0]
        for _ in range(count):
            if self.push_steps > 0:
                d.qfrc_applied[0] = external + self.push_force
                self.push_steps -= 1
            else:
                d.qfrc_applied[0] = external
            q = d.qpos[7:]
            d.ctrl[:] = np.clip(target, q - lead, q + lead)
            mj.mj_step(m, d)
            if sample is not None:
                # Contacts, Cartesian positions and subtree COM all describe
                # the same pre-integration instant of this physics step.
                sample()
        d.qfrc_applied[0] = external
        d.ctrl[:] = target

    def feet(self) -> np.ndarray:
        flags: np.ndarray = np.zeros(LEGS, dtype=bool)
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
