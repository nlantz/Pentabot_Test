"""Independent randomized training probes for jumps under live dispatch."""

import argparse
from multiprocessing import get_context
import numpy as np
from pathlib import Path
from .check import series, init
from .pilot import settings
from .plant import compile_backend
from workbench.design import save


def measure(job):
    code, case, i = job
    rows = series(code, case, i)
    start = next(j for j, r in enumerate(rows) if r[0] == "jump")
    pre = rows[start - 1][2]
    v = np.vstack([data for name, c, data in rows[start:]])
    onsets = np.flatnonzero((v[:-1, 4] == 0) & (v[1:, 4] == 1) & (v[1:, 5] > 0)) + 1
    if not len(onsets):
        return dict(index=i, valid=False, reason="none")
    a = onsets[0]
    b = next((j for j in range(a + 1, len(v)) if not v[j, 4]), len(v))
    rise = v[a:b, 3].max() - v[a - 1, 3]
    speed = np.linalg.norm(pre[-100:, :2].mean(axis=0))
    valid = bool(b - a >= 60 and rise >= 0.01 and a <= 340 and b < len(v))
    reason = "short" if b - a < 60 else "low" if rise < 0.01 else "late" if a > 340 else "ok"
    return dict(
        index=i,
        valid=valid,
        reason=reason,
        rise=float(rise),
        speed=float(speed),
        air_ms=int(b - a),
        takeoff_ms=int(a),
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--count", type=int, default=24)
    cli.add_argument("--start", type=int, default=1463)
    cli.add_argument(
        "--cases",
        nargs="+",
        default=["standing", "directional", "inverted_jump", "running", "landing_drive"],
    )
    args = cli.parse_args()
    compile_backend()
    from collections import Counter

    with get_context("fork").Pool(args.workers, init) as pool:
        for name in args.names:
            p = settings(name)
            path = Path("runs/mobility/screen") / name
            path.mkdir(parents=True, exist_ok=True)
            for case in args.cases:
                items = pool.map(measure, [(p, case, args.start + i) for i in range(args.count)], 1)
                save(path / f"{case}-{args.start}.json", items)
                print(
                    name,
                    case,
                    Counter(d["reason"] for d in items),
                    np.round(
                        [np.mean([d.get(k, 0.0) for d in items]) for k in ("rise", "speed", "air_ms")],
                        4,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
