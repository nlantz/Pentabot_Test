"""Assemble a candidate using measured steering, support and launch checkpoints."""

import argparse
from pathlib import Path
from .pilot import settings
from .assemble_drive import integrate
from workbench.design import save


def compose(
    base="ripple4",
    *,
    support="tall1",
    wall="press2",
    brake="sense2",
    roll=None,
    loft=None,
    ready=None,
    positive=False,
    curve=None,
    post=None,
    tangent=None,
    elevated=False,
    heading=None,
    heave=None,
    cushion=None,
    absorb=None,
    bearing_gain=None,
    inverted_gain=None,
):
    code = integrate(base, brake=brake, running="fastjump1")
    if support:
        code.update(perch=settings("flip11"), high=settings(support), high_limit=0.535)
    for key, name in (("curve_gait", curve), ("post", post), ("tangent", tangent)):
        if name:
            code[key] = settings(name)
    if elevated:
        code["elevated_reach"] = True
    if positive:
        code["positive_support"] = True
    if roll:
        from .unroll import compose as lower

        code = lower(code, settings(roll))
    if wall:
        method = settings(wall)
        for key in ("sweep", "spring_wall"):
            if key in method:
                code[key] = method[key]
    if loft:
        code["loft"] = settings(loft)
    if ready:
        code["ready"] = settings(ready)
    for key, name in (("heading", heading), ("heave", heave), ("cushion", cushion), ("absorb", absorb)):
        if name:
            code[key] = settings(name)
    if bearing_gain is not None:
        code["bearing_gain"] = bearing_gain
    if inverted_gain is not None:
        code["inverted_gain"] = inverted_gain
    return code


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--base", default="ripple4")
    cli.add_argument("--support", default="tall1")
    cli.add_argument("--wall", default="press2")
    cli.add_argument("--brake", default="sense2")
    cli.add_argument("--curve")
    cli.add_argument("--post")
    cli.add_argument("--tangent")
    cli.add_argument("--elevated", action="store_true")
    cli.add_argument("--positive", action="store_true")
    cli.add_argument("--roll")
    cli.add_argument("--loft")
    cli.add_argument("--ready")
    cli.add_argument("--heading")
    cli.add_argument("--heave")
    cli.add_argument("--cushion")
    cli.add_argument("--absorb")
    cli.add_argument("--bearing-gain", type=float)
    cli.add_argument("--inverted-gain", type=float)
    args = vars(cli.parse_args())
    name = args.pop("name")
    save(Path("mobility/controllers") / (name + ".json"), compose(**args))
