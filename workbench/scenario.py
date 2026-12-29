"""Seeded driver scenarios, separate from policy dispatch."""

from dataclasses import dataclass
import numpy as np

from .design import PERIOD
from .driver import Command
from .world import World
from .contact import SPINNERS

CASES = dict(
    drive=["run", "reversal", "recovery"],
    launch=["running", "standing"],
    wall=["second", "no_press", "late"],
    brace=["corner"],
    climb=["corner"],
    attack=["ground", "air", "bad_aim", "absent"],
)
PROBES = {"no_press", "late", "bad_aim", "absent"}
DRIVE_SCALES = (0.35, 0.65, 1.0)

# Keep the evaluation suite balanced. Spend more of the training budget
# driving, requesting a push, or attempting a strike than observing probes.
PRACTICE = {
    **CASES,
    "drive": ("run", "run", "reversal", "run", "run", "recovery"),
    "wall": ("second", "no_press", "late", "second", "second", "second"),
    "attack": ("ground", "air", "ground", "bad_aim", "air", "absent"),
}


@dataclass
class Scenario:
    skill: str
    variant: str
    seed: int
    scene: str
    face: int
    xy: tuple
    orientation: tuple
    velocity: tuple
    commands: list
    local: bool
    perturb: float

    def start(self, s):
        w = World(s, self.scene)
        rng = np.random.default_rng(self.seed)
        q = np.clip(w.neutral + rng.uniform(-0.025, 0.025, len(w.axes)), *w.limits.T)
        w.reset(
            q,
            xy=self.xy,
            orientation=self.orientation,
            seed=self.seed,
            clearance=0.07 if self.local and self.skill in ("wall", "brace", "climb") else 0.004,
        )
        # Only scenario initialization may set velocity. Warm the actual sensors
        # and contacts. The motor reference is independent of the hidden pose.
        w.target = w.neutral.copy()
        w.data.qvel[:3] = self.velocity
        w.step(count=int(rng.integers(1, 3)) * w.steps)
        w.bus.clear()
        w.log.counts.clear()
        w.log.timeline.clear()
        w.log.origin = w.data.time
        return w


def scenario(
    s, skill, variant, seed, *, local=False, training=False, perturb=0.0, opponent=None, drive_scale=1.0
):
    rng = np.random.default_rng(seed)
    a, e = s["arena"], s["evaluation"]
    count = max(2, round(e["duration"] / PERIOD))
    face = seed % 4
    rot = rng.uniform(-0.18, 0.18) + perturb
    angle = rng.uniform(-np.pi, np.pi)
    xy = rng.uniform(-0.08, 0.08, 2)
    velocity = np.zeros(3)
    scene = "empty"
    magnitude = rng.uniform(*e["magnitude"]) if training or skill != "drive" else 1.0
    yaw = rng.uniform(-e["yaw"], e["yaw"]) if skill == "drive" else 0.0
    inverted = e["adverse"] and ((seed % 2 == 0 if variant == "recovery" else seed % 3 == 1))
    if training and skill == "drive":
        # Include the top of the analog range exactly. A continuous uniform
        # sample almost never reaches the full-speed part of the drive gate.
        if rng.random() < 0.7:
            magnitude = e["magnitude"][1]
        magnitude *= drive_scale
        # Rehearse the four keyboard directions alongside continuous stick bearings.
        if rng.random() < 0.35:
            angle = rng.integers(4) * np.pi / 2
            yaw = 0.0
        if local:
            if variant != "recovery":
                inverted = False
            if rng.random() < 0.7:
                yaw = 0.0
    onset = int(rng.uniform(*e["timing"]) / PERIOD)
    if local:
        onset = int(rng.integers(0, 3))
    aim = np.zeros(2)
    if skill == "launch":
        angle = 0.0
        scene = "obstacle" if s["targets"]["launch"]["metric"] == "obstacle" else "empty"
        if variant == "standing":
            scene = "empty"
    if skill in ("wall", "brace", "climb"):
        u = np.array([np.cos(face * np.pi / 2), np.sin(face * np.pi / 2)])
        if skill != "wall":
            u += np.array([-u[1], u[0]])
        sep = rng.uniform(0.34, 0.41) if local else rng.uniform(0.58, 1.14)
        xy = u * (np.array([a["width"], a["depth"]]) / 2 - sep) + rng.uniform(-0.02, 0.02, 2)
        rot += np.arctan2(u[1], u[0])
        angle = rng.uniform(-0.3, 0.3)
        if local:
            velocity[:2] = u * rng.uniform(0.55, 1.05)
            velocity[2] = rng.uniform(0.45, 0.9)
    if skill == "attack":
        scene = opponent or (
            "target" if local or variant in PROBES else ("target", *SPINNERS)[seed % 4]
        )
        angle = 0.0
        if local:
            xy += [a["opponent"]["x"] - 0.53, a["opponent"]["y"]]
        bearing = rng.uniform(-0.35, 0.35) + (np.pi if variant == "bad_aim" else 0)
        aim = np.array([np.cos(bearing), np.sin(bearing)])
    if skill == "drive" and variant == "recovery":
        velocity[:2] = rng.uniform(-0.45, 0.45, 2)
    q = (np.cos(rot / 2), 0.0, 0.0, np.sin(rot / 2))
    if inverted:
        q = (0.0, q[0], q[3], 0.0)
        angle = -angle
    move = np.array([np.cos(angle), np.sin(angle)]) * magnitude
    follow = onset + (int(rng.integers(3, 8)) if local else round(rng.uniform(*e["followup"]) / PERIOD))
    if variant == "late":
        follow = min(count - 1, onset + 39)
    release = follow + int(rng.uniform(0.35, 0.9) / PERIOD)
    interrupt = training and skill != "drive" and rng.random() < 0.15
    if local and training and skill != "drive":
        # Include the consequences of the command and time for recovery.
        # Longer approaches and complete trials remain in the broader mix.
        control = s["control"]
        end = onset + round((control["launch_s"] + control["flight_s"]) / PERIOD)
        if skill == "wall":
            end = follow + round(control["push_s"] / PERIOD)
        if skill in ("brace", "climb"):
            end = release
        if skill == "attack":
            end = (follow if variant == "air" else onset) + round(control["attack_s"] / PERIOD)
        count = min(count, end + round((0.25 + control["recover_s"]) / PERIOD))
    commands = []
    for i in range(count):
        v = move.copy()
        jump = i == onset and (skill in ("launch", "wall", "brace", "climb") or variant == "air")
        if variant == "standing" or variant == "recovery":
            v *= 0
        if variant == "reversal":
            v *= 1 if i < count // 3 else 0 if i < 2 * count // 3 else -1
        if skill == "wall" and i >= follow:
            v *= -1
            jump |= i == follow and variant != "no_press"
        held = follow <= i < release
        attack = (
            skill == "attack" and variant != "absent" and i == (follow if variant == "air" else onset)
        )
        if skill in ("brace", "climb") and i >= follow:
            v *= 0
        commands.append(
            Command(
                i * PERIOD,
                tuple(v),
                yaw if any(v) or not training or (variant == "recovery" and not local) else 0.0,
                tuple(aim),
                jump,
                attack,
                held and skill == "brace",
                held and skill == "climb",
                interrupt and i == follow + 2,
            )
        )
    return Scenario(
        skill, variant, seed, scene, face, tuple(xy), q, tuple(velocity), commands, local, perturb
    )
