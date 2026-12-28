"""Body-frame human intent. No simulator, reward or scenario access in dispatch."""

from dataclasses import dataclass
import numpy as np

from .design import SKILLS
from .drive import Drive

CLOCKS = (2, 3)

COMMAND = [
    "forward",
    "left",
    "yaw",
    "aim_forward",
    "aim_left",
    "jump",
    "attack",
    "brace",
    "climb",
    "cancel",
    "jump_forward",
    "jump_left",
    "age_jump",
    "age_attack",
    *(
        f"{hz}Hz_{wave}_{axis}"
        for hz in CLOCKS
        for wave in ("sin", "cos")
        for axis in ("movement", "forward", "left", "yaw")
    ),
    *SKILLS,
]


def observation_size(w):
    return len(w.sensors.vector()) + len(COMMAND) + 3 * len(w.axes)


def action_mask(obs, skill, axes):
    """Select the commanded joint outputs in a batched policy observation."""
    if skill == "attack":
        end = -axes - len(COMMAND)
        return obs[:, end - axes : end]
    index = SKILLS.index(skill) - len(SKILLS) - axes
    return obs[:, index : index + 1]


@dataclass(frozen=True)
class Command:
    t: float
    move: tuple = (0.0, 0.0)
    yaw: float = 0.0
    aim: tuple = (0.0, 0.0)
    jump: bool = False
    attack: bool = False
    brace: bool = False
    climb: bool = False
    cancel: bool = False
    pause: bool = False
    reset: bool = False


class Controller:
    def __init__(self, w, available):
        self.config = w.spec["control"]
        self.available = set(available)
        self.previous = np.zeros(len(w.axes))
        self.neutral = w.neutral.copy()
        self.reference = self.neutral.copy()
        self.limits = w.limits.copy()
        mirrored = []
        self.active = "drive"
        self.jumped = self.attacked = -10.0
        self.direction = (0.0, 0.0)
        self.striking = False
        self.history = []
        self.pushed = -10.0
        self.held = None
        self.touched = False
        self.spikes = {}
        # Static limb axes at the configured neutral pose, independent of spawn.
        self.extension = []
        from .design import legs
        from scipy.spatial.transform import Rotation

        for limb, _, angles, leg in legs(w.spec):
            R = Rotation.from_euler("XYZ", angles)
            for b in leg["stations"]:
                for a in b["axes"]:
                    axis = np.array(a["axis"], float)
                    axis /= np.linalg.norm(axis)
                    mirrored.append(abs(axis[2]) < 1e-6)
                    R *= Rotation.from_rotvec(axis * np.deg2rad(a["neutral"]))
                    self.extension.append(R.apply(np.cross(axis, [1.0, 0.0, 0.0]))[:2])
            if leg["tip"]["type"] == "spike":
                self.spikes[limb] = (
                    R.apply(leg["tip"]["axis"])[:2],
                    np.array([a.startswith(limb + ".") for a in w.axes]),
                )
        self.aim = (0.0, 0.0)
        self.extension = np.asarray(self.extension)
        self.drive = Drive(w, mirrored)
        self.push_open = False
        self.airborne = False
        self.last_time = -1.0
        self.reason = ""

    def request(self, cmd, sensors):
        t = cmd.t
        if t < self.last_time:
            raise ValueError("driver clock moved backwards")
        self.last_time = t
        self.reason = ""
        cfg = self.config

        def log(skill, why="", duration=None):
            self.history.append(
                dict(
                    t=t,
                    skill=skill,
                    status="rejected" if why else "accepted",
                    reason=why,
                    expiry=t + duration if duration else None,
                )
            )
            if why:
                self.reason = why
            return not why

        def allowed(skill, reason="", duration=None):
            return log(skill, reason if skill in self.available else "unavailable " + skill, duration)

        values = sensors.inspect()
        self.support = any(
            row["valid"] and np.max(np.abs(row["value"])) > 0.5
            for k, row in values.items()
            if k in ("switches", "force")
        )
        if self.push_open and not self.support:
            self.push_open = False
        previous = self.active
        self.time = t
        self.window = cfg["launch_s"] + cfg["flight_s"]
        if cmd.cancel:
            self.jumped = self.attacked = self.pushed = -10.0
            self.direction = self.aim = (0.0, 0.0)
            self.held = None
            log("cancel")
            cmd = Command(t, cancel=True)
        if cmd.jump:
            elapsed = t - self.jumped
            if elapsed < self.window:
                why = (
                    "early press"
                    if elapsed < 0.06 or t - self.pushed < cfg["push_s"]
                    else "" if self.support else "no sensed support"
                )
                if allowed("wall", why, cfg["push_s"]):
                    self.pushed, self.direction = t, cmd.move
                    self.push_open = True
            elif allowed("launch", duration=cfg["launch_s"]):
                self.jumped, self.direction = t, cmd.move
                self.touched = False
                self.airborne = False
        if cmd.attack:
            why = "no spike" if not self.spikes else "no aim" if not any(cmd.aim) else ""
            if allowed("attack", why, cfg["attack_s"]):
                self.attacked, self.aim = t, cmd.aim
                self.limb = max(self.spikes.values(), key=lambda item: item[0] @ self.aim)[1]
        if self.striking and t - self.attacked >= cfg["attack_s"]:
            self.history.append(dict(t=t, skill="attack", status="expired"))
        self.striking = t - self.attacked < cfg["attack_s"]
        held = "climb" if cmd.climb else "brace" if cmd.brace else None
        if held != self.held and held:
            allowed(held)
        self.held = held
        age = t - self.jumped
        # End the launch upon losing sensed support. A new compression now
        # cannot extend a powered launch without a second edge.
        if (
            0.04 <= age < self.window
            and not self.support
            and any(k in values and values[k]["valid"] for k in ("switches", "force"))
        ):
            self.airborne = True
        if held in self.available:
            self.active = held
        elif self.push_open and t - self.pushed < cfg["push_s"] and self.support:
            self.active = "wall"
        elif age < cfg["launch_s"] and self.pushed < self.jumped and not self.airborne:
            self.active = "launch"
        elif age < self.window:
            self.active = "flight"
            self.touched |= self.support
        else:
            self.active = "drive"
        if self.active == "drive" and previous != "drive":
            self.history.append(dict(t=t, skill=previous, status="returned", elapsed=t - self.jumped))
            self.direction = (0.0, 0.0)
        if previous != self.active:
            self.history.append(dict(t=t, skill=self.active, status="active", ended=previous))
        aim = self.aim if self.striking else cmd.aim
        self.move, self.yaw = np.asarray(cmd.move), cmd.yaw
        self.samples = values
        # The policy can use shared clocks for coordination. No clock
        # directly drives a motor or assigns a phase to a leg.
        phase = 2 * np.pi * t * np.asarray(CLOCKS)
        waves = np.column_stack((np.sin(phase), np.cos(phase))).ravel()
        motion = [min(1, np.linalg.norm(self.move) + abs(cmd.yaw)), *cmd.move, cmd.yaw]
        inputs = [
            *cmd.move,
            cmd.yaw,
            *aim,
            cmd.jump,
            cmd.attack,
            cmd.brace,
            cmd.climb,
            cmd.cancel,
            *self.direction,
            min(1.0, t - self.jumped),
            min(1.0, t - self.attacked),
            *np.outer(waves, motion).ravel(),
            *(k == self.active or (k == "attack" and self.striking) for k in SKILLS),
        ]
        history = (self.reference - self.neutral) / np.diff(self.limits).ravel()
        strike_axes = self.limb if self.striking else np.zeros_like(self.previous)
        return np.concatenate([sensors.vector(), history, strike_axes, inputs, self.previous]).astype(
            np.float32
        )

    def joint_change(self, action, driving):
        slew = self.config["slew"]
        if driving:
            desired = self.drive.target(self.move, self.yaw, self.samples, action)
            change = 0.4 * (desired - self.reference)
        else:
            self.drive.relax()
            change = slew * action
        target = np.clip(self.reference + np.clip(change, -slew, slew), *self.limits.T)
        delta = (target - self.reference) / slew
        self.reference = target
        return delta

    def apply(self, outputs):
        action = np.asarray(outputs.get(self.active, np.zeros_like(self.previous)), float).copy()
        self.reaching = False
        if self.active == "flight":
            # Brief reach in the unsnapped approach direction, then coast.
            if self.time - self.jumped < self.config["launch_s"] + 0.12 and not self.touched:
                action = 0.6 * (self.extension @ self.direction)
                self.reaching = bool(action.any())
        if self.striking and "attack" in outputs:
            action[self.limb] += 0.65 * np.asarray(outputs["attack"])[self.limb]
        self.previous = np.clip(action, -1, 1)
        return self.previous.copy()


def advance(w, controller, outputs, sample=None):
    action = controller.apply(outputs)
    w.attack = controller.striking
    w.aim = controller.aim
    w.enabled[:] = True
    if controller.active == "flight" and not controller.reaching:
        w.enabled[:] = controller.limb if controller.striking else False
    w.step(
        controller.joint_change(action, controller.active == "drive" and "drive" in outputs),
        sample=sample,
    )
    return action
