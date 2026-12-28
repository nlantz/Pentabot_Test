"""Gymnasium facade. A skill can only propose actions while dispatched."""

from collections import Counter
import gymnasium as gym
import numpy as np

from .driver import Controller, advance
from .evaluate import predict
from .metrics import Meter, verdict
from .scenario import scenario, CASES
from .world import World


def rewards(s, skill, rows, w, driver):
    """Ground truth is used only here and for measurements, never in observations."""
    r = rows[-1]
    g = s["targets"]
    speed = g["drive"]["speed"]
    err = np.hypot(r.forward - r.requested, r.lateral) / speed + abs(r.yaw_error)
    load = np.mean((w.bus.applied / w.bus.cfg["torque"]) ** 2)
    score = dict(
        tracking=0.4 * (1 - min(2.0, err)),
        effort=-0.04 * load,
        drag=-0.5 * any(q.drag for q in rows),
        fault=-float(any(q.bad for q in rows)),
        stability=0.1 * float(r.stable),
        progress=0.0,
        impact=0.0,
    )
    if skill == "drive":
        score["progress"] = np.clip(r.forward / speed, -1, 1) if r.requested else 0.0
        if not r.floor:
            score["stability"] = -0.3
    if skill == "launch" and driver.active in ("launch", "flight"):
        goal = g["launch"]
        value = {"body": r.z, "com": r.com - w.start_com}.get(goal["metric"], r.low)
        score["progress"] = 0.65 * np.clip(value / goal["height"], 0, 1) + 0.2 * np.clip(
            r.progress, 0, 1
        )
        if r.clip or r.roof:
            score["fault"] -= 1.0
    if skill in ("wall", "brace", "climb"):
        if driver.active == "flight":
            centres = w.data.site_xpos[: len(w.tips)] - w.data.xpos[1]
            local = centres @ w.data.xmat[1].reshape(3, 3)
            score["progress"] = 0.2 * np.clip(np.max(local[:, :2] @ driver.direction) / 0.3, 0, 1)
        if skill == "wall" and driver.active == "wall":
            positive = sum(max(0, x[2]) for q in rows for x in q.walls.values())
            score["progress"] = min(1.0, positive / g["wall"]["work"])
        if driver.held == skill and not r.floor and r.walls:
            good = sum(
                force >= g["brace"]["force"] and slip <= g["brace"]["slip"]
                for force, slip, _, _ in r.walls.values()
            )
            score["progress"] = 0.3 * min(good, 2)
            if skill == "climb" and good:
                score["progress"] += 0.4 * np.clip((r.com - w.start_com) / g["climb"]["rise"], 0, 1)
    if skill == "attack":
        score["impact"] = sum(2 * e["hit"] + e["jam"] - e["received"] for e in w.events)
        if not driver.striking and r.spike_touch:
            score["impact"] -= 0.3
        if driver.striking:
            speed_tip = np.zeros(6)
            import mujoco as mj

            i = next(
                i
                for i, k in enumerate(w.tips)
                if k.split(".")[0]
                in [name.split(".")[0] for name, on in zip(w.axes, driver.limb) if on]
            )
            mj.mj_objectVelocity(w.model, w.data, mj.mjtObj.mjOBJ_SITE, i, speed_tip, 0)
            vel = w.data.xmat[1].reshape(3, 3).T @ (speed_tip[3:] - w.data.qvel[:3])
            score["progress"] = 0.25 * np.clip(vel[:2] @ driver.aim, -1, 1)
    return {k: float(np.clip(v, -2, 2)) for k, v in score.items()}


class SkillEnv(gym.Env):
    def __init__(self, s, skill, models=None, stage=0):
        self.s, self.skill, self.models, self.stage = s, skill, models or {}, stage
        w = World(s)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(w.axes),), np.float32)
        from .driver import COMMAND

        size = len(w.sensors.vector()) + len(COMMAND) + len(w.axes)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)
        self.episode = 0
        self.totals = Counter()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.episode = 0
        self.i = 0
        cases = CASES[self.skill]
        variant = cases[self.episode % len(cases)]
        # Half of advanced episodes retain local practice. Pair wall presses
        # and releases on the same distribution of incoming states.
        local = self.stage == 0 or (self.episode // len(cases)) % 2 == 0
        if self.skill != "wall" or self.episode % len(cases) == 0:
            self.plan_seed = int(self.np_random.integers(100000, 2**31 - 1))
        self.plan = scenario(self.s, self.skill, variant, self.plan_seed, local=local, training=True)
        self.episode += 1
        w = self.world = self.plan.start(self.s)
        w.start_com = w.data.subtree_com[1, 2]
        self.driver = Controller(w, set(self.models) | {self.skill})
        self.meter = Meter(w)
        return self.request(self.plan.commands[0]), {}

    def step(self, action):
        cmd = self.plan.commands[self.i]
        d, w = self.driver, self.world
        outputs = predict(self.models, d, self.obs) if self.models else {}
        outputs[self.skill] = action
        self.meter.start(cmd, d)
        advance(w, d, outputs, self.meter.sample)
        if not np.isfinite(w.data.qpos).all() or np.any(w.data.warning.number):
            raise FloatingPointError("MuJoCo warning or nonfinite trajectory")
        parts = rewards(self.s, self.skill, self.meter.rows[-w.steps :], w, d)
        self.i += 1
        end = self.i == len(self.plan.commands)
        info = dict(components=parts)
        if end:
            result = verdict(self.s, self.skill, self.meter.rows, w.log.timeline, self.plan.variant)
            parts["completion"] = 2.0 * result["passed"]
            info["result"] = result
        self.totals.update(parts)
        self.totals["dispatched_steps"] += int(
            d.striking if self.skill == "attack" else d.active == self.skill
        )
        obs = self.obs if end else self.request(self.plan.commands[self.i])
        return obs, sum(parts.values()), False, end, info

    def request(self, cmd):
        self.obs = self.driver.request(cmd, self.world.sensors)
        return self.obs

    def widen(self):
        self.stage = 1
