"""Timed or free sparring. Live state is never reused as replay state."""

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic
import numpy as np

from .design import PERIOD, manifest, save, check
from .driver import Controller, advance
from .evaluate import predict
from .world import World


class Round:
    def __init__(self, s, models, scene, seed=42, seconds=None, policies=None):
        self.world = World(s, scene)
        self.models, self.policies = models, policies or {}
        self.seconds = s["arena"]["round_s"] if seconds is None else seconds
        self.seed = seed
        self.experiment = manifest(self.world)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.world.reset(seed=self.seed)
        self.driver = Controller(self.world, self.models)
        self.frames = []
        self.initial = self.world.data.qpos.tolist()
        self.paused, self.ended = False, False
        self.time = 0.0
        self.start = monotonic()

    def tick(self, cmd):
        if cmd.reset:
            self.reset()
            return
        if cmd.pause:
            self.paused = not self.paused
            return
        if self.paused or self.ended:
            return
        start = monotonic()
        w, d = self.world, self.driver
        obs = d.request(cmd, w.sensors)
        actions = predict(self.models, d, obs)
        onset = monotonic() - start
        action = advance(w, d, actions)
        self.time = (len(self.frames) + 1) * PERIOD
        self.ended = self.seconds > 0 and self.time >= self.seconds
        if not np.isfinite(w.data.qpos).all() or np.any(w.data.warning.number):
            raise FloatingPointError("Round stopped on a MuJoCo warning")
        events = [
            e for e in w.events if e["phase"] != "continue" or e["hit"] or e["jam"] or e["received"]
        ]
        self.frames.append(
            dict(
                cmd=asdict(cmd),
                action=action.tolist(),
                qpos=w.data.qpos.tolist(),
                skill=d.active,
                attack=d.striking,
                reason=d.reason,
                counts=dict(w.log.counts),
                events=events,
                inference_ms=1000 * onset,
                velocity=w.data.qvel[:3].tolist(),
            )
        )

    def record(self):
        return dict(
            experiment=self.experiment,
            scene=self.world.scene,
            initial=self.initial,
            seed=self.seed,
            frames=self.frames,
            timeline=self.world.log.timeline,
            dispatch=self.driver.history,
            policies=self.policies,
            seconds=self.seconds,
            power=self.world.bus.report(),
        )

    def performance(self):
        elapsed = monotonic() - self.start
        return dict(
            steps=len(self.frames),
            real_time_factor=self.time / elapsed,
            inference_ms=(
                float(np.mean([r["inference_ms"] for r in self.frames])) if self.frames else 0.0
            ),
        )


def tally(record):
    counts = Counter(name for _, name in record["timeline"])
    if record["frames"]:
        check(counts == record["frames"][-1]["counts"], "replay", "score mismatch")
    return dict(counts)


def scripted(game, out):
    from .devices import Device

    device = Device("Xbox")
    device.axis(1, -0.81)
    device.axis(0, 0.23)
    device.axis(3, -0.95)
    while not game.ended:
        i = len(game.frames)
        if i in (2, 5, 10):
            key = 2 if i == 5 else 0
            device.button(key, True)
            device.button(key, False)
        game.tick(device.read(game.time))
    stats = game.performance()
    save(out, game.record())
    counts = tally(json.loads(Path(out).read_text()))
    return dict(stats, counts=counts)


def verify(path, run=None):
    data = json.loads(Path(path).read_text())
    counts = tally(data)
    if run:
        from .driver import Command
        from .train import restore

        s = data["experiment"]["resolved"]
        models, m = restore(run, s)
        check(m["policies"] == data["policies"], "replay", "policy IDs differ")
        game = Round(s, models, data["scene"], data["seed"], data["seconds"], m["policies"])
        for row in data["frames"]:
            game.tick(Command(**row["cmd"]))
            check(
                np.allclose(game.frames[-1]["action"], row["action"], atol=1e-6, rtol=0)
                and np.allclose(game.world.data.qpos, row["qpos"], atol=1e-6, rtol=0),
                "replay",
                "trajectory diverged",
            )
        check(tally(game.record()) == counts, "replay", "resimulation score mismatch")
    return dict(counts=counts, frames=len(data["frames"]))
