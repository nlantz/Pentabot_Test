"""Pentabot mechanical model. Positions in mm, masses in kg, angles in degrees."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import acos, cos, degrees, isfinite, pi, radians, sin, sqrt
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from build123d import Compound, Plane, Solid, Vector

TOLERANCE_MM = 1e-7
LEGS = 5
LIMITS = {"yaw": 90, "pitch": 120, "knee": 150}


@dataclass(frozen=True)
class Angles:
    yaw: float = 0
    pitch: float = 0
    knee: float = 0

    def __post_init__(self) -> None:
        for name, limit in LIMITS.items():
            if not -limit <= getattr(self, name) <= limit:
                raise ValueError(f"{name} must be within ±{limit}°")


RESET = (Angles(0, -25, 90),) * LEGS


@lru_cache
def _blank(radius: float, length: float) -> Solid:
    """Capsule along local Z, with end cap centres on the pivots."""
    from build123d import Plane, Solid

    base = Solid.make_sphere(radius)
    if length == 0:
        return base
    return Solid.make_cylinder(radius, length).fuse(
        base, Solid.make_sphere(radius, Plane((0, 0, length)))
    )


@dataclass(frozen=True)
class Component:
    name: str
    start: Vector
    end: Vector
    radius: float
    mass: float

    @property
    def frame(self) -> Plane:
        """Placement of the local Z-aligned solid in the body frame."""
        from build123d import Plane

        delta = self.end - self.start
        return Plane(self.start, z_dir=delta if delta.length else (0, 0, 1))

    @property
    def solid(self) -> Solid:
        length = round((self.end - self.start).length, 10)
        shape = _blank(self.radius, length).moved(self.frame.location)
        shape.label = self.name
        return shape


@dataclass(frozen=True)
class Leg:
    upper: Component
    lower: Component

    knee_clearance_deg: float

    def overlaps_beyond_knee(self) -> bool:
        upper = self.upper.end - self.upper.start
        lower = self.lower.end - self.lower.start
        return upper.get_angle(lower) > self.knee_clearance_deg + degrees(TOLERANCE_MM / self.upper.radius)


@dataclass(frozen=True)
class Pose:
    body: Component
    legs: tuple[Leg, ...]

    @property
    def parts(self) -> tuple[Component, ...]:
        return (self.body, *(p for leg in self.legs for p in (leg.upper, leg.lower)))

    @property
    def mass(self) -> float:
        return sum(p.mass for p in self.parts)

    @property
    def assembly(self) -> Compound:
        from build123d import Compound

        return Compound(label="Pentabot", children=[p.solid for p in self.parts])

    def interferences(self) -> list[tuple[str, str]]:
        """Return penetrating component pairs. Tangency is clear."""
        from build123d import Edge, Vertex

        parts = self.parts
        axes = [Vertex(p.start) if p == self.body else Edge.make_line(p.start, p.end)
                for p in parts]
        knees = {(leg.upper, leg.lower): leg for leg in self.legs}
        hits = []
        for i, j in combinations(range(len(parts)), 2):
            a, b = parts[i], parts[j]
            if (a, b) in knees:
                overlap = knees[a, b].overlaps_beyond_knee()
            else:
                overlap = axes[i].distance_to(axes[j]) < a.radius + b.radius - TOLERANCE_MM
            if overlap:
                hits.append((a.name, b.name))
        return hits

    def export_step(self, path: str | Path) -> None:
        from build123d import Compound, export_step

        # STEP stores names on shape definitions. Give each occurrence its own.
        assembly = Compound(label="Pentabot", children=[deepcopy(p.solid) for p in self.parts])
        if not export_step(assembly, path):
            raise OSError(f"Could not write {path}")


@dataclass(frozen=True)
class Design:
    body_radius: float = 50
    shoulder_offset: float = 7.5
    link_radius: float = 7.5
    upper_length: float = 150
    lower_length: float = 150
    body_mass: float = 1
    link_mass: float = 0.1

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isfinite(value) or value < 0 or (value == 0 and name != "shoulder_offset"):
                raise ValueError(f"Invalid {name}: {value}")

    @property
    def knee_clearance_deg(self) -> float:
        """Largest fold without interference outside the pivot sphere."""
        # An axis and its radius-r capsule cut a circular patch on the
        # radius-2r sphere around the knee. Normally its half-angle is 30°.
        # For very short links the end cap limits the patch instead.
        r = self.link_radius

        def half_angle(length: float) -> float:
            if length >= sqrt(3) * r:
                return pi / 6
            return acos((length**2 + 3 * r**2) / (4 * r * length))

        if min(self.upper_length, self.lower_length) <= r:
            return 180
        return 180 - degrees(half_angle(self.upper_length) + half_angle(self.lower_length))

    def mounts(self) -> Iterator[tuple[float, tuple[float, float, float]]]:
        """Shoulder azimuth in degrees and pivot in body-frame millimetres."""
        radius = self.body_radius + self.shoulder_offset
        for i in range(LEGS):
            bearing = i * 360 / LEGS
            angle = radians(bearing)
            yield bearing, (radius * cos(angle), radius * sin(angle), 0.)

    def pose(self, angles: Sequence[Angles] = RESET) -> Pose:
        from build123d import Axis, Vector

        if len(angles) != LEGS:
            raise ValueError(f"Expected {LEGS} angle triples")
        body = Component("Body", Vector(), Vector(), self.body_radius, self.body_mass)
        legs = []
        for i, (joint, (bearing, mount)) in enumerate(zip(angles, self.mounts())):
            shoulder = Vector(mount)
            heading = bearing + joint.yaw
            upper = Vector(self.upper_length, 0, 0).rotate(Axis.Y, joint.pitch)
            lower = Vector(self.lower_length, 0, 0).rotate(Axis.Y, joint.pitch + joint.knee)
            knee = shoulder + upper.rotate(Axis.Z, heading)
            foot = knee + lower.rotate(Axis.Z, heading)
            legs.append(Leg(
                Component(f"L{i+1} upper", shoulder, knee, self.link_radius, self.link_mass),
                Component(f"L{i+1} lower", knee, foot, self.link_radius, self.link_mass),
                self.knee_clearance_deg,
            ))
        return Pose(body, tuple(legs))
