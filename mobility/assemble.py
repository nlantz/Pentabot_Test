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
    args = p.parse_args()
    params = assemble(args.base, args.jump)
    params.update(roll_release=-0.18)
    if args.guard:
        params["roll_guard"] = args.guard
    if args.standing:
        params["standing"] = settings(args.standing)
    if args.speed:
        params = config(params, settings(args.speed))
    save(ROOT.parent / "controllers" / f"{args.name}.json", params)


if __name__ == "__main__":
    main()
