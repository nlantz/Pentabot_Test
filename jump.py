"""A single on-demand jump and its independent 1 kHz flight measurements."""

from dataclasses import dataclass
from typing import NamedTuple
import numpy as np

from locomotion import PERIOD
from pentabot import LEGS
from physics import DT

MIN_CLEARANCE = .010
MIN_AIRTIME = .050
MAX_DRIFT = .050
MAX_SETTLE = 1.
RELIABILITY = .90
ACTION_STEPS = 32  # 640 ms at 50 Hz
STILL = round(.12 / PERIOD)
REPLAY_STRIDE = 4


def takeoff(clearance, airtime, rise):
    return bool(clearance >= MIN_CLEARANCE and airtime >= MIN_AIRTIME and rise > 0)


class JumpStats(NamedTuple):
    clearance: float
    peak: float
    rise: float
    airtime: float
    drift: float
    best: float

    def display(self):
        return (f"\nClearance {self.clearance*1000:.1f} mm   Peak {self.peak*1000:.1f} mm"
                f"   Best {self.best*1000:.1f} mm\nCOM rise {self.rise*1000:.1f} mm"
                f"   Air {self.airtime*1000:.0f} ms   Landing offset {self.drift*1000:.1f} mm")


@dataclass
class Flight:
    launch_z: float = 0.
    ticks: int = 0
    clearance: float = 0.
    rise: float = 0.
    touchdown: int = 0
    drift: float = 0.


class Meter:
    """Scoring only. No simulator diagnostics feed back into the controls."""

    def __init__(self, env) -> None:
        self.robot = env.robot
        self.body_limit = env.config["sustained_body_seconds"]
        self.origin = self.robot.data.xpos[1, :2].copy()
        self.ticks = 0
        self.supported = False
        self.current: Flight | None = None
        self.flight = Flight()
        self.body = self.longest_body = 0
        self.penetration = 0.
        self.jumps = 0

    def sample(self):
        robot = self.robot
        d = robot.data
        self.ticks += 1
        gap = robot.clearance()
        self.penetration = max(self.penetration, -gap)
        self.body = self.body + 1 if robot.dragging() else 0
        self.longest_body = max(self.longest_body, self.body)
        if gap <= 0 or (d.ncon and (np.any(d.contact.geom == robot.floor) or robot.wall_contacts())):
            self.supported = True
            f = self.current
            if f is not None:
                f.touchdown = self.ticks
                f.drift = float(np.linalg.norm(d.xpos[1, :2] - self.origin))
                if takeoff(f.clearance, f.ticks*DT, f.rise):
                    self.jumps += 1
                self.current = None
        elif self.supported:
            z = float(d.subtree_com[1, 2])
            if self.current is None:
                self.current = Flight(z)
            f = self.current
            f.ticks += 1
            f.clearance = max(f.clearance, gap)
            f.rise = max(f.rise, z - f.launch_z)
            # Never combine the height of one hop with another's airtime.
            if f.clearance > self.flight.clearance:
                self.flight = f

    def report(self, settled):
        f = self.flight
        drift = float(np.linalg.norm(self.robot.data.xpos[1, :2] - self.origin))
        recovery = (self.ticks - f.touchdown) * DT if f.touchdown and settled else None
        passed = (self.jumps == 1 and takeoff(f.clearance, f.ticks*DT, f.rise)
                  and recovery is not None and recovery <= MAX_SETTLE
                  and max(f.drift, drift) < MAX_DRIFT and self.longest_body*DT < self.body_limit)
        return dict(clearance_m=f.clearance, airtime_s=f.ticks*DT, com_rise_m=f.rise,
                    landing_m=f.drift, drift_m=drift, recovery_s=recovery,
                    body_s=self.longest_body*DT, penetration_m=self.penetration,
                    jumps=self.jumps, passed=bool(passed))


class Jump:
    """Brake, execute learned target increments, settle under the walking policy."""

    def __init__(self, controller, weights, *, record=False):
        self.controller = controller
        self.env = controller.env
        self.weights = np.asarray(weights, dtype=float)
        if (self.weights.ndim != 2 or self.weights.shape[1] != 2 or len(self.weights) not in (8, 16)
                or not np.isfinite(self.weights).all() or np.max(np.abs(self.weights)) > 1.):
            raise ValueError("Expected 8 or 16 bounded pairs of pitch and knee weights")
        self.actions = np.repeat(self.weights, ACTION_STEPS // len(self.weights), axis=0)
        self.record = record
        self.best = 0.
        self.reset()

    def reset(self) -> None:
        self.phase = "Ready"
        self.meter: Meter | None = None
        self.outcome: dict = dict(passed=False)
        self.frames_for_replay: list = []

    @property
    def busy(self):
        return self.phase in ("Stopping", "Jumping", "Settling")

    def request(self):
        if self.busy:
            return
        self.reset()
        self.phase = "Stopping"
        self.still = self.frames = 0

    def cancel(self):
        if self.busy:
            self.phase = "Cancelled"

    def result(self):
        return self.outcome

    def stats(self):
        f = self.meter.flight if self.meter else Flight()
        return JumpStats(max(0., self.env.robot.clearance()), f.clearance, f.rise,
                         f.ticks * DT, f.drift, self.best)

    def _sample(self):
        self.meter.sample()
        if self.record:
            # mj_step integrates qpos one tick beyond its contact geometry.
            tick = self.meter.ticks % REPLAY_STRIDE
            if tick == REPLAY_STRIDE - 1:
                self.pose = self.env.robot.data.qpos.copy()
            elif tick == 0:
                self.frames_for_replay.append((self.pose, self.stats()))

    def replay(self):
        if self.busy or not self.frames_for_replay:
            return None
        poses, stats = zip(*self.frames_for_replay)
        return dict(qpos=np.array(poses), stats=np.array(stats), period=REPLAY_STRIDE*DT,
                    commands=np.zeros((len(poses), 3)))

    def _action(self):
        # The same learned actions apply in each leg's local frame. Only
        # pitch and knee change sign when the opposite side faces the floor.
        pitch, knee = self.actions[self.frames]
        a = np.tile([0., pitch, knee], LEGS) * self.side
        limits = self.env.robot.model.jnt_range[1:]
        ctrl = self.env.robot.data.ctrl
        slew = self.env.config["action_rad"]
        return (np.clip(ctrl + slew*a, *limits.T) - ctrl) / slew

    def step(self, command):
        env = self.env
        if not self.busy:
            env.command = command
            return env.step(self.controller.action())[-1]
        env.command = np.zeros(3)
        action = self._action() if self.phase == "Jumping" else self.controller.action()
        obs, _, _, _, record = env.step(action, sample=self._sample if self.meter else None)
        self.frames += 1
        if self.phase == "Jumping":
            if self.frames == len(self.actions):
                self.phase = "Settling"
                self.frames = 0
            return record

        quiet = (np.linalg.norm(obs[36:39]) < .03 and np.linalg.norm(obs[39:42]) < .12
                 and np.max(np.abs(obs[15:30])) < .20 and obs[42:47].sum() >= 3)
        self.still = self.still + 1 if quiet else 0
        if self.still >= STILL:
            if self.phase == "Stopping":
                self.phase = "Jumping"
                self.side = 1 if obs[32] < 0 else -1
                self.meter = Meter(env)
                self.frames = self.still = 0
            else:
                self.phase = "Landed"
                self.outcome = self.meter.report(settled=True)
                if self.outcome["passed"]:
                    self.best = max(self.best, self.outcome["clearance_m"])
                    if self.record:
                        self.frames_for_replay[-1] = (self.pose, self.stats())
                else:
                    self.phase = "Missed"
        elif self.frames*PERIOD >= 2.:
            self.phase = "Timeout"
            if self.meter:
                self.outcome = self.meter.report(settled=False)
        return record
