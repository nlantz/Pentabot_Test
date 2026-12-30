"""Build integrated drivers from separately measured parameter and PPO exports."""

import argparse
from pathlib import Path
from workbench.design import save
from .pilot import settings
from .handoff import compose


def integrate(
    base,
    *,
    arcs=None,
    mid=None,
    wall=None,
    inverse=None,
    feet=None,
    cruise=None,
    legs=None,
    brake=None,
    running=None,
    turns=None,
    deliberate=None
):
    p = settings(base).copy()
    if arcs:
        tuned = settings(arcs)
        for k in ("curve_params", "ripple"):
            p[k] = tuned[k]
    if mid:
        p = compose(p, settings(mid))
    if wall:
        p["transfer_wall"] = settings(wall)
    if inverse:
        p["inverted_vertical"] = settings(inverse)
    if feet:
        p["feet"] = settings(feet)["feet"]
    if cruise:
        p["cruise"] = settings(cruise)
    if legs:
        p["shared"] = settings(legs)["shared"]
    if brake:
        from .braking import combine

        p = combine(p, settings(brake)["strategy"])
    if running:
        p["momentum"] = settings(running)
    if turns:
        p["speed_turn"] = settings(turns)
    if deliberate:
        from .stride_jump import config

        p = config(p, settings(deliberate))
    return p


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--base", default="gyro1")
    for option in (
        "arcs",
        "mid",
        "wall",
        "inverse",
        "feet",
        "cruise",
        "legs",
        "deliberate",
        "brake",
        "running",
        "turns",
    ):
        cli.add_argument("--" + option)
    args = vars(cli.parse_args())
    dest = Path("mobility/controllers") / (args.pop("name") + ".json")
    save(dest, integrate(**args))
