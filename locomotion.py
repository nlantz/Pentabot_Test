"""Gymnasium task. Commands use a fixed world frame, including through inversion."""

import copy
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from physics import Robot, CONTROL_STEPS, DT

CONFIG = json.loads(Path(__file__).with_name("training.json").read_text())
PERIOD = CONTROL_STEPS * DT


class Locomotion(gym.Env):
    def __init__(self, stage: int = 1, config: dict = CONFIG, *, robot: Robot | None = None):
        if stage not in range(1, 6):
            raise ValueError("Choose stage 1 through 5")
        self.stage, self.config = stage, config
        self.robot = robot or Robot()
        self.coordination = (np.asarray(config["coordination"], dtype=float)
                             if "coordination" in config else None)
        if self.coordination is not None:
            shape = (2, 2 * self.robot.model.nu + 1)
            if self.coordination.shape != shape or not np.isfinite(self.coordination).all():
                raise ValueError(f"Expected finite coordination weights of shape {shape}")
        self.span = np.ptp(self.robot.model.actuator_ctrlrange, axis=1)
        self.action_space = gym.spaces.Box(-1., 1., (self.robot.model.nu,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (80,), np.float32)

    def snapshot(self):
        """Fork the live state for prediction, sharing the read-only robot model."""
        shadow = copy.copy(self)
        shadow.robot = copy.copy(self.robot)
        shadow.robot.data = copy.copy(self.robot.data)
        shadow.motion = self.motion.copy()
        shadow.command = self.command.copy()
        shadow.previous = self.previous.copy()
        shadow.origin = self.origin.copy()
        return shadow

    def sample_command(self):
        rng = self.np_random
        speed = self.config["speed_mps"][self.stage - 1]
        if self.stage == 1:
            return np.array([rng.choice([-speed, speed]), 0., 0.])
        direction = rng.uniform(-np.pi, np.pi)
        magnitude = rng.uniform(.05, speed)
        yaw = 0.
        if self.stage >= 3 and rng.random() < .8:
            yaw = self.config["yaw_rad_s"] * rng.uniform(-1, 1)
            if rng.random() < .25:
                magnitude = 0.
        if rng.random() < .15:
            return np.zeros(3)
        return np.array([magnitude * np.cos(direction), magnitude * np.sin(direction), yaw])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.training = not options
        self.command = (np.array(options["command"], dtype=float) if "command" in options
                        else self.sample_command())
        rotation = np.array([1., 0., 0., 0.])
        if options.get("inverted"):
            rotation = np.array([0., 1., 0., 0.])
        elif self.training and self.stage >= 4:
            choice = self.np_random.integers(4)
            if choice == 1:
                rotation = np.array([0., 1., 0., 0.])
            elif choice == 2:
                rotation = self.np_random.normal(size=4)
                rotation /= np.linalg.norm(rotation)
            elif choice == 3:
                options = {"collapsed": True}
        if "orientation" in options:
            rotation = np.array(options["orientation"])
        xy = options.get("xy", (0., 0.))
        if options.get("collapsed"):
            from pentabot import Angles, LEGS
            self.robot.reset([Angles(0, -45, 115)] * LEGS, orientation=rotation, xy=xy)
        else:
            self.robot.reset(orientation=rotation, xy=xy)
        self.origin = self.robot.data.ctrl.copy()
        self.steps = 0
        self.contact_steps = 0
        self.previous = np.zeros(15)
        self.motion = np.zeros(3)
        return self.observe(), {}

    def observe(self):
        d = self.robot.data
        body = d.xmat[1].reshape(3, 3)
        return np.concatenate((
            d.qpos[7:], d.qvel[6:], -body[2], body[0], d.qvel[:6],
            self.robot.feet(), d.ctrl, self.previous, self.command,
        )).astype(np.float32)

    def _coordinated_action(self, residual):
        # Temporal features have no leg labels, foot order or phase assignments.
        vx = self.command[0]
        weights = self.coordination[int(vx > 0)]
        hz = 2. + .6 * np.tanh(weights[-1])
        phase = self.steps * hz * PERIOD * 2 * np.pi
        offset = .13 * (np.array([np.sin(phase), np.cos(phase)]) @ weights[:-1].reshape(2, -1))
        strength = min(1., abs(vx) / self.config["speed_mps"][0])
        reference = self.origin + strength * offset
        # PPO can override every joint, with finer control near zero.
        target = reference + (.15 + self.span * residual**2) * residual
        return np.clip((target - self.robot.data.ctrl) / self.config["action_rad"], -1., 1.)

    def step(self, action, *, sample=None):
        d, cfg = self.robot.data, self.config
        if self.training and self.stage == 5 and self.steps == cfg["push_step"]:
            self.robot.push(self.np_random.choice([-1, 1]) * cfg["force_n"])
        action = np.clip(action, -1., 1.)
        if self.coordination is not None:
            action = self._coordinated_action(action)
        d.ctrl[:] = np.clip(d.ctrl + cfg["action_rad"] * action,
                            *self.robot.model.actuator_ctrlrange.T)
        self.robot.step(sample=sample)
        self.steps += 1
        # Freejoint angular velocity is local. Project onto world +Z for yaw.
        yaw = d.xmat[1, 6:] @ d.qvel[3:6]
        velocity = np.array([*d.qvel[:2], yaw])
        self.motion += .15 * (velocity - self.motion)
        diff = self.motion - self.command
        error = np.linalg.norm(diff[:2])
        body_contact = self.robot.dragging()
        self.contact_steps = self.contact_steps + 1 if body_contact else 0
        drag = min(1., self.contact_steps * PERIOD / cfg["sustained_body_seconds"])
        effort = np.mean(np.square(d.actuator_force / self.robot.servo.torque))
        # Translation and turn must track together. Zero action has no bonus.
        tracking = np.exp(-.5 * ((error / .14)**2 + (diff[2] / .55)**2))
        reward = tracking - .04 * effort - .015 * np.mean((action - self.previous)**2) - 1.2 * drag
        self.previous = action.copy()
        info = dict(velocity=velocity, error=error, yaw_error=abs(diff[2]), body=body_contact,
                    effort=effort, force_nm=np.abs(d.actuator_force).max(),
                    speed_rad_s=np.abs(d.qvel[6:]).max(),
                    power_w=np.abs(d.actuator_force * d.qvel[6:]).sum())
        if d.warning.number.any() or not np.isfinite(reward):
            raise FloatingPointError("Unstable MuJoCo state")
        if (self.training and self.stage >= 2 and self.steps % cfg["change_steps"] == 0):
            self.command = self.sample_command()
        return self.observe(), float(reward), False, self.steps >= cfg["episode_steps"], info
