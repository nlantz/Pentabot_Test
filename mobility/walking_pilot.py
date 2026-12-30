"""Opt-in pilot for the straight walking experiment, separate from the locked default."""

import argparse
from pathlib import Path
from time import time_ns

from .benchmark import SPEC
from .pilot import game
from .slow_heading import Straight


def experiment(scene="empty", *, inverted=False):
    pilot = game(SPEC, "drive10", scene, inverted=inverted)
    pilot.policies["steering"] = "straight"
    reset = pilot.reset

    def restart(seed=None):
        reset(seed)
        pilot.driver.gait = Straight(pilot.world, pilot.params)

    pilot.reset = restart
    pilot.driver.gait = Straight(pilot.world, pilot.params)
    return pilot


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene", choices=["empty", "obstacle"], default="empty")
    cli.add_argument("--inverted", action="store_true")
    args = cli.parse_args()
    from .window import window

    return window(
        experiment(args.scene, inverted=args.inverted),
        out=Path("runs") / f"straight-{time_ns()}.json",
    )


if __name__ == "__main__":
    main()
