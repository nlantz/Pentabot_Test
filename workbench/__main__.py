"""Headless and desktop entry points."""

import argparse
import json
from pathlib import Path

from .design import REFERENCE, load, save, compare, compatibility, manifest
from .world import World


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    for name in ("validate", "save", "duplicate", "import", "export", "diff"):
        p = sub.add_parser(name)
        p.add_argument("file", type=Path)
        if name != "validate":
            p.add_argument("other", type=Path)
    for name in ("train", "evaluate", "benchmark"):
        p = sub.add_parser(name)
        p.add_argument("file", type=Path)
        if name != "benchmark":
            p.add_argument("--out", type=Path, required=True)
        if name == "train":
            p.add_argument("--resume", type=Path)
            p.add_argument("--transfer", action="store_true")
            p.add_argument("--train-anyway", action="store_true")
        elif name == "evaluate":
            p.add_argument("--run", type=Path, required=True)
            p.add_argument("--choice", default="latest")
            p.add_argument("--previous", type=Path)
            p.add_argument("--baselines", action="store_true")
            p.add_argument("--split", choices=["validation", "final"], default="final")
    p = sub.add_parser("recipe")
    p.add_argument("file", type=Path)
    p.add_argument("profile", choices=["smoke", "serious"])
    p.add_argument("--skills", nargs="+")
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("desktop")
    p.add_argument("file", type=Path, nargs="?", default=REFERENCE)
    for name in ("compare", "candidate"):
        p = sub.add_parser(name)
        p.add_argument("file", type=Path)
        if name == "compare":
            p.add_argument("other", type=Path)
        p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("play")
    p.add_argument("file", type=Path)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--scene", default="empty")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seconds", type=float)
    p.add_argument("--scripted", action="store_true")
    p.add_argument("--out", type=Path)
    p = sub.add_parser("replay")
    p.add_argument("file", type=Path)
    p.add_argument("--window", action="store_true")
    p.add_argument("--run", type=Path)
    p = sub.add_parser("smoke")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.op == "smoke":
        from .smoke import smoke

        return smoke(args.out)
    if args.op == "replay":
        from .play import verify

        print(verify(args.file, args.run))
        if args.window:
            from .pilot import window

            return window(record=json.loads(args.file.read_text()))
        return
    if args.op == "play":
        from .play import Round, scripted
        from .train import restore

        s = load(args.file)
        models, m = restore(args.run, s)
        game = Round(s, models, args.scene, args.seed, args.seconds, m["policies"])
        if args.scripted:
            if game.seconds <= 0 or not args.out:
                parser.error("scripted rounds need positive seconds and --out")
            print(scripted(game, args.out))
            return
        from .pilot import window

        return window(game, out=args.out)
    if args.op == "desktop":
        from .desktop import launch

        return launch(load(args.file))
    if args.op in ("compare", "candidate"):
        from .compare import comparison, evidence

        save(
            args.out, comparison(args.file, args.other) if args.op == "compare" else evidence(args.file)
        )
        return
    if args.op == "recipe":
        from .design import recipe

        save(args.out, recipe(load(args.file), args.profile, args.skills))
        return
    s = load_snapshot(args.file) if args.op == "import" else load(args.file)
    from .preflight import assess

    w = World(s)
    m = dict(manifest(w), preflight=assess(w))
    if args.op == "train":
        from .train import train

        train(s, args.out, override=args.train_anyway, resume=args.resume, transfer=args.transfer)
    elif args.op == "benchmark":
        from .train import benchmark

        print(benchmark(s))
    elif args.op == "evaluate":
        from .train import paired

        report = paired(s, args.run, args.out, args.baselines, args.previous, args.choice, args.split)
        print(json.dumps(report["summary"], indent=2))
    elif args.op == "diff":
        t = load(args.other)
        print(
            json.dumps(
                dict(changes=compare(s, t), policy=compatibility(m["ids"], manifest(World(t))["ids"])),
                indent=2,
            )
        )
    elif args.op == "validate":
        print(json.dumps(m, indent=2))
    else:
        save(args.other, m if args.op == "export" else s)


def load_snapshot(path):
    from .design import resolve

    return resolve(json.loads(path.read_text())["resolved"])


if __name__ == "__main__":
    main()
