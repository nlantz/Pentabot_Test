"""Freeze a candidate as parameters only. Validation always uses the live pilot."""

import argparse, json
from pathlib import Path
from workbench.design import save
from .pilot import settings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("walk")
    p.add_argument("--fast")
    p.add_argument("--hop")
    p.add_argument("--flip", action="store_true")
    p.add_argument("--ppo")
    args = p.parse_args()
    params = settings(args.walk)
    if args.fast:
        params.update(fast=settings(args.fast))
    if args.hop:
        params.update(jump=settings(args.hop))
    if args.flip:
        params.update(flip=True)
    if args.ppo:
        params.update(ppo=args.ppo)
    file = Path(__file__).with_name("controllers") / (args.name + ".json")
    if file.exists() and json.loads(file.read_text()) != params:
        raise FileExistsError(file)
    save(file, params)


if __name__ == "__main__":
    main()
