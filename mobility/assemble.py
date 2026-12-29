"""Rebuild a locomotion configuration from the retained search outputs."""

import argparse
from .contact_config import assemble
from .sprint import config
from .pilot import settings
from .reproduce import ROOT
from workbench.design import save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--base", default="bal2")
    p.add_argument("--jump", default="hop4")
    p.add_argument("--speed")
    p.add_argument("--guard", type=float)
    p.add_argument("--standing")
    p.add_argument("--wall")
    p.add_argument("--corner")
    p.add_argument("--unfold")
    p.add_argument("--curve")
    p.add_argument("--steer")
    p.add_argument("--transfer")
    args = p.parse_args()
    params = assemble(args.base, args.jump)
    params.update(roll_release=-0.18)
    if args.guard:
        params["roll_guard"] = args.guard
    if args.standing:
        params["standing"] = settings(args.standing)
    if args.speed:
        params = config(params, settings(args.speed))
    if args.wall and args.corner:
        params.update(manual=True)
        params["contact"].update(settings(args.wall))
        params["contact"].update(settings(args.corner))
    if args.unfold:
        params["unfold"] = settings(args.unfold)
    if args.steer:
        params["steer"] = settings(args.steer)
    if args.transfer:
        params["transfer"] = settings(args.transfer)
    if args.curve:
        params["curve_params"] = settings(args.curve)
    save(ROOT.parent / "controllers" / f"{args.name}.json", params)


if __name__ == "__main__":
    main()
