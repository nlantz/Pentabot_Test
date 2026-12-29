"""Gymnasium facade. A skill can only propose actions while dispatched."""

from collections import Counter
import gymnasium as gym
import numpy as np

from .driver import Controller, advance, observation_size
from .evaluate import predict
from .metrics import Meter, drive_terms, gait_terms, holding, loaded_faces, longest, verdict
from .scenario import scenario, PRACTICE, DRIVE_SCALES
from .world import World


def rewards(s, skill, rows, w, driver):
    """Ground truth is used only here and for measurements, never in observations."""
    r = rows[-1]
    g = s["targets"]
    progress, error = drive_terms(rows, g["drive"])
    load = np.mean((w.bus.applied / w.bus.cfg["torque"]) ** 2)
    score = dict(
        tracking=-0.1 * error,
        effort=-0.025 * load,
        drag=-sum(q.drag for q in rows) / len(rows),
        fault=-float(any(q.bad and not q.drag or q.roof or q.clip for q in rows)),
        stability=0.04 * float(r.stable and r.tracking),
        progress=0.0,
        impact=0.0,
    )
    if skill == "drive":
        score.update(gait_terms(rows, g["drive"]))
        score["progress"] = 2.0 * progress
        score["tracking"] = -error
        score["stability"] -= 0.15 * sum(not q.floor for q in rows) / len(rows)
    if skill == "launch" and driver.active in ("launch", "flight"):
        goal = g["launch"]
        # Reward building upward momentum while loaded, then actual flight.
        # Reset drops, pre-launch height and tucking alone cannot pay out.
        loaded = [q.vertical for q in rows if q.floor and not q.bad]
        if driver.active == "launch" and loaded:
            speed = np.sqrt(2 * 9.81 * goal["height"])
            score["progress"] = np.clip(np.mean(loaded) / speed, -0.25, 1)
        if r.takeoff_com is not None and r.com > r.takeoff_com and not score["fault"]:
            rise = r.com - r.takeoff_com
            value = {"body": r.z, "com": rise}.get(goal["metric"], r.low)
            height = np.clip(value / goal["height"], 0, 1)
            score["progress"] = 0.65 * height + 0.2 * np.clip(rise / goal["height"], 0, 1)
            if r.requested:
                distance = max(0.1, s["arena"]["obstacle"]["x"])
                score["progress"] += 0.15 * np.clip(r.progress / distance, -1, 1)
                score["tracking"] -= 0.2 * min(1, abs(r.drift) / goal["lateral"])
    if skill in ("wall", "brace", "climb"):
        if driver.active == "flight":
            centres = w.data.site_xpos[: len(w.tips)] - w.data.xpos[1]
            local = centres @ w.data.xmat[1].reshape(3, 3)
            score["progress"] = 0.2 * np.clip(np.max(local[:, :2] @ driver.direction) / 0.3, 0, 1)
        if skill == "wall" and driver.active == "wall":
            goal = g["wall"]
            for key in {key for q in rows for key in q.walls}:
                contact = longest(
                    rows, lambda q: q.push and not q.floor and not q.bad and key in q.walls
                )
                if not contact:
                    continue
                force, _, work, outgoing = np.array([q.walls[key] for q in contact]).T
                powered = np.clip(sum(work) / goal["work"], 0, 1)
                impulse = np.clip(sum(force) * w.dt / goal["impulse"], 0, 1)
                exit_speed = np.clip(outgoing[-1] / goal["outgoing"], 0, 1)
                score["progress"] = max(score["progress"], powered * (0.4 * impulse + 0.6 * exit_speed))
        if skill in ("brace", "climb") and driver.held == skill:
            goal = g["brace"]
            loaded = longest(rows, lambda q: holding(q, skill, goal) and not q.bad)
            partial = sum(
                bool(loaded_faces(q, goal)) and not q.floor and not q.bad and q.hold == skill
                for q in rows
            )
            score["progress"] = (0.1 * partial + 0.5 * len(loaded)) / len(rows)
            if skill == "climb" and loaded:
                rise = loaded[-1].com - loaded[0].com
                score["progress"] += 0.4 * np.clip(rise / g["climb"]["rise"], -1, 1)
    if skill == "attack":
        score["impact"] = sum(
            (2 * e["hit"] + e["jam"]) / g["attack"]["hits"] - e["received"] for e in w.events
        )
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
            aim = np.asarray(driver.aim)
            aim = aim / max(1e-8, np.linalg.norm(aim))
            along = vel[:2] @ aim
            across = np.linalg.norm(vel[:2] - along * aim)
            score["progress"] = 0.08 * np.clip(along - 0.25 * across, -1, 1)
    return {k: float(np.clip(v, -2, 2)) for k, v in score.items()}


class SkillEnv(gym.Env):
    def __init__(self, s, skill, models=None, stage=0):
        self.s, self.skill, self.models, self.stage = s, skill, models or {}, stage
        w = World(s)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(w.axes),), np.float32)
        size = observation_size(w)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)
        self.episode = 0
        self.totals = Counter()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.episode = 0
        self.i = 0
        cases = PRACTICE[self.skill]
        cycle, index = divmod(self.episode, len(cases))
        variant = cases[index]
        # Keep some full approaches even before the first validation pass.
        # Pair the first three wall variants on the same incoming trajectory.
        local = cycle % (2 if self.stage else 4) != (1 if self.stage else 3)
        if self.skill != "wall" or index not in (1, 2):
            self.plan_seed = int(self.np_random.integers(100000, 2**31 - 1))
            self.plan_local = local
        local = self.plan_local
        scale = DRIVE_SCALES[self.stage] if self.skill == "drive" else 1.0
        self.plan = scenario(
            self.s, self.skill, variant, self.plan_seed, local=local, training=True, drive_scale=scale
        )
        self.episode += 1
        w = self.world = self.plan.start(self.s)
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
        self.totals["control_steps"] += 1
        self.totals["dispatched_steps"] += int(
            d.striking if self.skill == "attack" else d.active == self.skill
        )
        obs = self.obs if end else self.request(self.plan.commands[self.i])
        # The scenario is a finite task with its own terminal verdict. Do
        # not bootstrap from the last pre-action observation as a time limit.
        return obs, sum(parts.values()), end, False, info

    def request(self, cmd):
        self.obs = self.driver.request(cmd, self.world.sensors)
        return self.obs

    def widen(self, stage=1):
        self.stage = max(stage, self.stage)
