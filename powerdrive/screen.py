"""Rank checkpoints on shared train seeds and store the complete measured distributions."""

import argparse
from pathlib import Path
from multiprocessing import get_context
from time import monotonic
import json
import numpy as np
from .model import profile
from .learn import sample
from .plant import backend

ROOT = Path("runs/powerdrive")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("jobs", nargs="+", help="profile or search/gNNNN")
    a.add_argument("--cases", nargs="+", required=True)
    a.add_argument("--count", type=int, default=100)
    a.add_argument("--start", type=int, default=81000)
    a.add_argument("--metric", default=None)
    a.add_argument("--workers", type=int, default=2)
    cli = a.parse_args()
    backend()
    with get_context("fork").Pool(cli.workers) as pool:
        for name in cli.jobs:
            if "/" in name:
                path = (ROOT / "search" / name).with_suffix(".json")
                p = json.loads(path.read_text())
            else:
                p = profile(name)
            for key in cli.cases:
                f = ROOT / "screen" / name / f"{key}-{cli.start}-{cli.count}{cli.metric or ''}.json"
                if not f.exists():
                    start = monotonic()
                    data = pool.map(
                        sample, [(p, key, cli.start + i, cli.metric) for i in range(cli.count)], 1
                    )
                    info = dict(
                        name=name,
                        profile=p,
                        case=key,
                        first=cli.start,
                        rows=np.array(data).tolist(),
                        seconds=monotonic() - start,
                    )
                    f.parent.mkdir(parents=True, exist_ok=True)
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(info, allow_nan=False))
                    tmp.replace(f)
                info = json.loads(f.read_text())
                if info["profile"] != p:
                    raise ValueError(name)
                rows = np.asarray(info["rows"])
                print(
                    name,
                    key,
                    round(info["seconds"]),
                    int(sum(rows[:, 1])),
                    cli.count,
                    *np.round(rows.mean(axis=0)[2:], 4),
                    flush=True,
                )


if __name__ == "__main__":
    main()
