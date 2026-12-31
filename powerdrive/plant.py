"""Accelerate training by batching the existing 1 ms physics under each 50 Hz decision."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import mujoco
import numpy as np
from workbench.world import World
from workbench.driver import Command, advance
from .model import controller, robot
from .scenarios import schedule, seed_for


@lru_cache
def backend():
    folder = Path(mujoco.__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "servo.so"
        subprocess.run(
            [
                "gcc",
                "-ffp-contract=off",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("servo.c")),
                "-I" + str(folder / "include"),
                str(next(folder.glob("libmujoco.so.*"))),
                "-lm",
                "-o",
                str(out),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(out))
        lib.servo.argtypes = [ctypes.c_void_p] * 8
        lib.servo.restype = None
        return lib.servo


class Plant:
    def __init__(self, p, scene):
        self.w = w = World(robot(p), scene)
        assert (
            w.model.nq == 22 and w.steps == 20 and w.dt == 0.001 and not w.enemy and len(w.player) == 16
        )
        self.ids = np.array(
            [w.model.geom(k).id for k in [*w.tips, *(f"wall{i}" for i in range(4)), "Body"]]
            + list(w.player),
            np.int32,
        )
        self.servo = backend()
        self.trace = np.zeros((20, 36))
        self.inputs = np.empty(21)
        self.switch = np.empty(5)
        w.step = self.step

    def reset(self, p, **spawn):
        self.w.reset(**spawn)
        self.d = controller(self.w, p)

    def step(self, action, sample=None):
        w = self.w
        assert sample is None
        inc = np.broadcast_to(action / 20, (20, 15)) if action.ndim == 1 else action
        assert inc.shape == (20, 15) and np.max(abs(inc)) <= 0.05 + 1e-12
        delta = np.ascontiguousarray(inc * w.spec["control"]["slew"], float)
        cfg = w.bus.cfg
        self.inputs[:6] = [cfg[k][0] for k in ("torque", "speed", "kp", "kv", "stall_watts")] + [
            w.bus.room
        ]
        self.inputs[6:] = w.enabled
        self.switch.fill(0)
        self.trace.fill(0)
        self.servo(
            w.model._address,
            w.data._address,
            *[a.ctypes.data for a in (w.target, delta, self.inputs, self.ids, self.switch, self.trace)],
        )
        w.sensors.latch.fill(0)
        w.sensors.switch[:] = self.switch
        w.sensors.tick(w)
        if w.data.warning.number.any() or not np.isfinite(w.data.qpos).all():
            raise FloatingPointError("unstable simulation")

    def act(self, cmd):
        self.d.request(cmd, self.w.sensors)
        advance(self.w, self.d, {self.d.active: np.zeros(15)})


@lru_cache(maxsize=6)
def cached(scene, voltage, watts):
    return Plant(dict(watts=watts, voltage=voltage), scene)


def episode(p, key, i, move_scale=1.0, lead_in=False, walk_test=False):
    seed = seed_for("train", key, i)
    scene, spawn, parts = schedule(robot(p), key, seed)
    if walk_test:
        rng = np.random.default_rng(seed + 32322)
        angle = rng.uniform(-np.pi, np.pi)
        spin = float(rng.choice([-1.0, 1.0])) if key == "inverted_arc" else 0.0
        move = rng.uniform(0.27, 0.375) * 0.5 * np.array([np.cos(angle), np.sin(angle)])
        parts[1] = ("drive", int(rng.integers(59, 74)), dict(move=move, yaw=spin))
    if lead_in:
        # Training only. Undirected presses immediately after a randomized
        # driver input including curves and spins.
        rng = np.random.default_rng(seed + 23235)
        mode = int(rng.integers(3))
        angle = rng.uniform(-np.pi, np.pi)
        speed = rng.uniform(0.15, 0.39) if mode != 0 else 0.0
        yaw = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.62, 1.0)) if mode != 1 else 0.0
        v = 0.5 * speed * np.array([np.cos(angle), np.sin(angle)])
        parts.insert(1, ("drive", int(rng.integers(24, 79)), dict(move=v, yaw=yaw)))
    sim = cached(scene, p.get("voltage", 1), p["watts"])
    sim.reset(
        p,
        pose=sim.w.neutral + np.random.default_rng(seed + 7000000).uniform(-0.018, 0.018, 15),
        **spawn,
    )
    tick = 0
    for name, count, fields in parts:
        f = fields.copy()
        if move_scale != 1.0:
            f["move"] = tuple(np.asarray(f["move"]) * move_scale)
        for t in range(count):
            cmd = Command(0.02 * tick, **f)
            sim.act(cmd)
            yield name, cmd, sim
            tick += 1
            f.update(jump=False, cancel=False)
