"""Oversample prior wall failures on training inputs during optimization only."""

import argparse
from multiprocessing import get_context
from pathlib import Path
import json
from .combine import selected
from .wallstudy import measure
from .plant import backend


def collect(args):
    p = selected(args.parent)
    backend()
    path = Path("runs/powerdrive/revisit")
    path.mkdir(parents=True, exist_ok=True)
    with get_context("fork").Pool(args.workers) as pool:
        for key in args.keys:
            f = path / f"{args.name}-{key}.json"
            if f.exists():
                data = json.loads(f.read_text())
                assert data["p"] == p and data["count"] == args.count
                continue
            samples = [(p, key, 15804 + i) for i in range(args.count)]
            missed = {}
            for (_, _, i), (reason, row) in zip(samples, pool.imap(measure, samples, 4)):
                if reason != "ok":
                    missed.setdefault(reason, []).append(i)
            print(key, args.count, {k: len(v) for k, v in missed.items()}, flush=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(p=p, count=args.count, missed=missed)))
            tmp.replace(f)


def failures(name, keys, groups):
    failed = {}
    for key in set(keys):
        f = Path("runs/powerdrive/revisit") / f"{name}-{key}.json"
        prior = json.loads(f.read_text())["missed"]
        failed[key] = [i for group in groups for i in prior.get(group, [])]
    return failed


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("parent")
    cli.add_argument("keys", nargs="+")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--count", type=int, default=1500)
    collect(cli.parse_args())
