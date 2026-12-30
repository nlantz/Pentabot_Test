"""Live controller adapter. No access to world state after construction."""

import argparse
from pathlib import Path
import json
import numpy as np
from workbench.driver import Controller
from workbench.design import load
from workbench.play import Round
from .reproduce import ROOT
from .launch import thrust
from .maneuver import command, reach


class Zero:
    def predict(self, obs, deterministic=True):
        return np.zeros(15), None


def settings(name):
    if isinstance(name, dict):
        return name
    return json.loads((ROOT.parent / "controllers" / f"{name}.json").read_text())


class PilotRound(Round):
    def reset(self, seed=None):
        super().reset(seed)
        if self.inverted_spawn:
            # Starting orientation only. The driver's reset button begins
            # a fresh episode with the same initial condition.
            self.world.reset(seed=self.seed, orientation=(0.0, 1.0, 0.0, 0.0))
            self.initial = self.world.data.qpos.tolist()
        self.driver = Puppet(self.world, self.params)


def game(spec, candidate, scene="empty", seed=42, *, inverted=False):
    config = settings(candidate)
    keys = ["drive", "launch", "wall", "brace", "climb"]
    result = PilotRound.__new__(PilotRound)
    result.params = config
    result.inverted_spawn = inverted
    PilotRound.__init__(
        result,
        spec,
        {key: Zero() for key in keys},
        scene,
        seed,
        seconds=0,
        policies=dict(mobility=config),
    )
    if config.get("ramp"):
        from .ramp import ramp

        ramp(result.world)
    return result


class Puppet(Controller):
    def __init__(self, w, params):
        super().__init__(w, {"drive", "launch", "wall", "brace", "climb"})
        self.params = params
        from .stride import Stride

        self.gait = Stride(w, params)
        self.initial = True
        self.shared = None
        if "shared" in params:
            from .shared import LocalActor

            self.shared = LocalActor(params["shared"])
        self.feet = None
        if "feet" in params:
            from .feet import FootActor

            self.feet = FootActor(params["feet"])
        self.race = None
        if "race" in params:
            from .feet import RunActor

            self.race = RunActor(params["race"])
        self.residual = None
        if "ppo" in params:
            from .residual import Residual

            self.residual = Residual(params["ppo"])

    def request(self, cmd, sensors):
        if "contact" in self.params:
            if self.initial:
                self.reference = np.asarray(sensors.inspect()["encoders"]["value"][:15])
                self.initial = False
            return command(self, cmd, sensors)
        obs = super().request(cmd, sensors)
        # Explicitly exclude ideal telemetry from every downstream control path.
        self.samples = {key: self.samples[key] for key in ("encoders", "imu", "switches")}
        if "jump" in self.params and self.active == "flight":
            if self.airborne and self.support and cmd.t - self.jumped > 0.14:
                self.active = "drive"
                self.jumped = -10.0
        if self.initial:
            self.reference = np.asarray(self.samples["encoders"]["value"][:15])
            self.initial = False
        return obs

    def apply(self, outputs):
        if "contact" in self.params:
            self.reaching = self.active == "flight" and not self.support
            if self.params.get("manual") and self.touched:
                self.reaching = False
            if (
                "unload" in self.params
                and self.active == "flight"
                and self.pushed >= self.jumped
                and self.pushed == getattr(self, "loaded_at", None)
            ):
                self.reaching = True
            if self.active != "drive" and "heading" in self.params:
                # Forget the feedback history across non-drive maneuvers.
                self.gait.tracking = False
                self.gait.azimuth = self.gait.trim = self.gait.smoothed = self.gait.requested_turn = 0.0
            if self.active == "drive":
                if self.residual:
                    obs = self.residual.observe(self.gait, self.move, self.yaw, self.samples)
                offset = self.shared.adjust(self) if self.shared else None
                if self.race:
                    self.race.prepare(self)
                if self.feet:
                    self.feet.prepare(self)
                target = self.gait.target(self.move, self.yaw, self.samples)
                if self.feet:
                    target = self.feet.correct(self, target)
                if self.race:
                    target = self.race.correct(self, target)
                if offset is not None:
                    target += offset
                if "headroom" in self.params:
                    from .headroom import adjust

                    adjust(self, target)
                if self.residual:
                    mix = np.clip((np.linalg.norm(self.move) - 0.36) / 0.25, 0, 1)
                    target += mix * 2.0 * self.residual.act(obs)
            elif self.active == "launch":
                target = thrust(self)
            else:
                target = reach(self)
            if "release_hold" in self.params and (
                (self.active == "drive" and getattr(self, "folding", False))
                or (self.active in ("brace", "climb") and not any(self.move))
            ):
                from .retract import transition

                target = transition(self, target)
            desired = np.clip(target, *self.limits.T)
            self.previous = np.clip((desired - self.reference) / self.config["slew"], -1.0, 1.0)
            return self.previous.copy()
        action = super().apply(outputs)
        if "jump" in self.params and self.active == "flight":
            self.reaching = not self.support
        return action

    def joint_change(self, action, driving):
        if "contact" in self.params:
            self.reference = np.clip(self.reference + action * self.config["slew"], *self.limits.T)
            if (
                "loading" in self.params
                and self.active == "launch"
                and not any(self.direction)
                and getattr(self, "method", None) is not None
            ):
                from .ease import profile

                return profile(self, action)
            if "smooth" in self.params:
                from .shape import increments

                return increments(self, action)
            return action
        if driving:
            if self.residual:
                obs = self.residual.observe(self.gait, self.move, self.yaw, self.samples)
            desired = self.gait.target(self.move, self.yaw, self.samples)
            if self.residual and (np.any(self.move) or self.yaw):
                desired += self.residual.act(obs)
        elif "jump" in self.params and self.active in ("launch", "flight"):
            desired = thrust(self)
        else:
            return super().joint_change(action, driving)
        slew = self.config["slew"]
        change = np.clip(desired - self.reference, -slew, slew)
        target = np.clip(self.reference + change, *self.limits.T)
        change = (target - self.reference) / slew
        self.reference = target
        return change


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", nargs="?", default="best")
    p.add_argument("--scene", choices=["empty", "obstacle"], default="empty")
    p.add_argument(
        "--inverted", action="store_true", help="Spawn upside down at the start of each new drive"
    )
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    if args.replay:
        from .evidence import read
        from workbench.pilot import window

        return window(record=read(args.replay))
    from .window import window
    from time import time_ns

    window(
        game(load(ROOT / "robot.json"), args.name, args.scene, inverted=args.inverted),
        out=Path("runs") / f"mobility-{time_ns()}.json",
    )


if __name__ == "__main__":
    main()
