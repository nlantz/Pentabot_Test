"""Fast training rollouts, with the frozen MuJoCo model. Never used for scoring."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import mujoco
import numpy as np
from .benchmark import SPEC
from workbench.world import World
from .pilot import Puppet
from workbench.driver import advance


@lru_cache
def compile_backend():
    folder = Path(mujoco.__file__).parent
    source = Path(__file__).with_name("step.c")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "step.so"
        subprocess.run(
            [
                "gcc",
                "-ffp-contract=off",
                "-O3",
                "-fPIC",
                "-shared",
                str(source),
                "-I" + str(folder / "include"),
                str(next(folder.glob("libmujoco.so.*"))),
                "-lm",
                "-o",
                str(out),
            ],
            check=True,
        )
        lib = ct.CDLL(str(out))
        lib.tick.argtypes = [ct.c_void_p] * 9
        lib.tick.restype = None
        lib.profile.argtypes = lib.tick.argtypes
        lib.profile.restype = None
        return lib


class Plant:
    def __init__(self, scene="empty"):
        self.w = World(SPEC, scene)
        w = self.w
        if (
            w.model.nq != 22
            or w.steps != 20
            or w.bus.watts != 90
            or w.dt != 0.001
            or w.enemy
            or any(
                np.any(w.bus.cfg[k] != v)
                for k, v in dict(
                    torque=2.5, speed=6, kp=35, kv=0.65, stall_watts=6, efficiency=0.8, idle=0.2
                ).items()
            )
        ):
            raise ValueError("accelerator only supports the frozen v1 robot")
        self.tips = np.asarray(
            [w.model.geom(k).id for k in [*w.tips, *(f"wall{i}" for i in range(4))]], np.int32
        )
        self.tick = compile_backend().tick
        self.summary = np.zeros(122)
        self.walls = np.zeros((20, 4, 3))
        w.step = self.step

    def reset(self, params, **spawn):
        self.w.reset(**spawn)
        self.driver = Puppet(self.w, params)
        self.summary.fill(0)

    def step(self, action, sample=None):
        assert sample is None
        w = self.w
        tick = self.tick
        if action.ndim == 2:
            assert action.shape == (20, 15) and np.max(abs(action)) <= 0.05 + 1.0e-12
            increment = np.ascontiguousarray(action * 0.12, dtype=np.float64)
            tick = compile_backend().profile
        elif self.driver.params.get("ramp"):
            increment = 0.12 * (np.clip(action, -1.0, 1.0) / 20)
        else:
            w.target = np.clip(w.target + 0.12 * np.clip(action, -1, 1), *w.limits.T)
            increment = np.zeros_like(w.target)
        enabled = w.enabled.astype(float)
        switch = np.zeros(5)
        self.walls.fill(0)
        tick(
            w.model._address,
            w.data._address,
            w.target.ctypes.data,
            increment.ctypes.data,
            enabled.ctypes.data,
            self.tips.ctypes.data,
            switch.ctypes.data,
            self.summary.ctypes.data,
            self.walls.ctypes.data,
        )
        w.sensors.latch.fill(0)
        w.sensors.switch[:] = switch
        w.sensors.tick(w)
        if w.data.warning.number.any() or not np.isfinite(w.data.qpos).all():
            raise FloatingPointError("unstable simulation")

    def act(self, cmd):
        self.driver.request(cmd, self.w.sensors)
        advance(self.w, self.driver, {self.driver.active: np.zeros(15)})


if __name__ == "__main__":
    from workbench.driver import Command
    from .pilot import game
    from time import monotonic

    fast = Plant()
    fast.reset({})
    live = game(SPEC, {})
    start = monotonic()
    commands = [Command(i * 0.02, (0.7, 0.5), 0.35) for i in range(100)]
    for cmd in commands:
        fast.act(cmd)
    print("seconds per 100", monotonic() - start)
    fast.reset({})
    for cmd in commands:
        fast.act(cmd)
        live.tick(cmd)
        np.testing.assert_allclose(fast.w.data.qpos, live.world.data.qpos, atol=1e-10)
        np.testing.assert_allclose(fast.w.sensors.vector(), live.world.sensors.vector(), atol=1e-7)
    print("motion and sampled sensors agree", fast.summary[0], live.world.bus.report()["electrical_J"])
