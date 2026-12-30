"""Matched intentional and absent second presses. Inspect actual flight motor outputs."""

import argparse
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np

from . import benchmark
from .selection import verify
from .slow_heading import Straight
from .suite import plan, G

N = 100
BASE = 9900000


def measure(job):
    name, inv, second, i = job
    key = "wall" if second else "no_second"
    seed = BASE + inv * 10000 + i
    file = Path("runs/mobility/wall-audit") / f"{name}-{key}-{seed}.json"
    if file.exists():
        return json.loads(file.read_text())
    file.parent.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    old, build = benchmark.plan, benchmark.build
    check = dict(
        contact=False,
        coast_ms=0,
        peak_Nm=0.0,
        push=False,
        presses=0,
        hold=False,
        early=False,
        initial=0.0,
    )

    def schedule(spec, case, s):
        scene, spawn, stages = plan(spec, case, s)
        if inv:
            spawn["orientation"] = plan(spec, "inverted", s)[1]["orientation"]
            for _, _, fields in stages:
                x, y = fields["move"]
                fields["move"] = (x, -y)
        return scene, spawn, stages

    def observe(*args):
        g = build(*args)
        w = g.world
        d = g.driver
        if name == "straight":
            d.gait = Straight(w, g.params)
        read, record = d.request, w.bus.measure

        def request(cmd, sensors):
            if cmd.t == 0:
                check["initial"] = max([0.0] + [-float(c.dist) for c in w.data.contact])
            obs = read(cmd, sensors)
            check["presses"] += int(cmd.jump)
            if d.active == "wall":
                check["push"] = True
                check["early"] |= check["presses"] < 2
            check["hold"] |= d.active in ("brace", "climb")
            return obs

        def sample(data):
            record(data)
            if d.active == "flight" and getattr(d, "touched", False) and check["presses"] == 1:
                check["coast_ms"] += 1
                check["peak_Nm"] = max(check["peak_Nm"], float(np.max(abs(w.bus.applied))))

        d.request, w.bus.measure = request, sample
        seen.append(g)
        return g

    seen = []
    try:
        benchmark.plan, benchmark.build = schedule, observe
        result = benchmark.trial("drive10", key, seed)
    finally:
        benchmark.plan, benchmark.build = old, build
    check["contact"] = any(
        "wall" in e["roles"] and e["phase"] != "end"
        for frame in seen[0].frames
        for e in frame["events"]
    )
    check.update(
        name=name,
        inverted=bool(inv),
        second=bool(second),
        seed=seed,
        result=result,
        seconds=monotonic() - start,
    )
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(check, default=lambda x: x.item(), allow_nan=False))
    temp.replace(file)
    return check


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    assert verify() == "drive10"
    print(
        f"""# Second-press and motor audit

Independent live trials, seeds {BASE}–{BASE+N-1} upright and
{BASE+10000}–{BASE+10000+N-1} inverted. Each group uses the same 100
v1 approaches, with or without the deliberate second press. The initial
inverted pose reflects the driver's lateral input to preserve approach
direction. No adjustment to contacts, starting distance or button timing.
The inverted outcomes add no credit to the upright wall benchmark.

Touch counts attempts with any wall contact. Push counts entry to the wall
skill. Early counts wall skill entries before a second press. Hold counts
unrequested brace or climb. Coast measures the total number of 1 ms samples
in flight after a sensed touch and before any second press. Peak is the
largest absolute applied motor torque in those samples. This excludes
powered reaching before sensed contact, landing and resumption of driving.
A single-press pass checks dispatch only. Two presses require the frozen
physical wall-jump criteria. Target {G["success_min"]:.0%} in each row.

| Pilot | Start | Presses | Touch | Push | Early | Hold | Coast ms | Peak Nm | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|""",
        flush=True,
    )
    raw = []
    with get_context("fork").Pool(args.workers) as pool:
        for name in ("drive10", "straight"):
            for inv in range(2):
                for second in range(2):
                    data = pool.map(measure, [(name, inv, second, i) for i in range(N)], 1)
                    assert all(d["presses"] == 1 + second for d in data)
                    raw.extend(data)
                    values = [
                        str(sum(r[k] for r in data))
                        for k in ("contact", "push", "early", "hold", "coast_ms")
                    ]
                    print(
                        "| "
                        + " | ".join(
                            [
                                name,
                                "inverted" if inv else "upright",
                                str(1 + second),
                                *values,
                                f'{max(r["peak_Nm"] for r in data):.6f}',
                                f'{sum(r["result"]["passed"] for r in data)}/{N}',
                            ]
                        )
                        + " |",
                        flush=True,
                    )
    print(
        f'\nInitial overlaps beyond roundoff {sum(r["initial"]>1e-9 for r in raw)}. Total {sum(r["seconds"] for r in raw):.0f} worker seconds. [Trial records](wall-audit.jsonl.gz)'
    )
    Path(__file__).with_name("wall-audit.jsonl.gz").write_bytes(
        gzip.compress("".join(json.dumps(r) + "\n" for r in raw).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
