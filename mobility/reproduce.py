"""Drive straight through the exact live dispatch path."""

from pathlib import Path
import numpy as np
from workbench.design import load
from workbench.driver import Command
from workbench.play import Round

ROOT = Path(__file__).parent / "v1"


def main():
    from workbench.train import restore

    spec = load(ROOT / "robot.json")
    models, _ = restore(ROOT / "original", spec)
    for direction in [(1.0, 0.0), (-1.0, 0.0)]:
        game = Round(spec, models, "empty")
        values = []
        for i in range(100):
            game.tick(Command(game.time, direction))
            d = game.world.data
            values.append(
                [
                    direction[0] * d.qvel[0],
                    d.qvel[1],
                    abs(d.qvel[5]),
                    *game.world.sensors.inspect()["switches"]["value"],
                ]
            )
        print("forward lateral abs_yaw contact fractions", np.round(np.mean(values[25:], axis=0), 3))
        print("ending xyz", np.round(d.qpos[:3], 3))
    assert np.mean(values[25:], axis=0)[0] >= spec["targets"]["drive"]["speed"], "missed 1 m/s"


if __name__ == "__main__":
    main()
