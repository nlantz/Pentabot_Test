"""Trace why the inverted wall entry can miss the second press."""

from collections import Counter
from multiprocessing import get_context
from time import monotonic
from . import benchmark
from .suite import plan
from .wall_audit import N, BASE
from .selection import verify


def observe(job):
    i, second = job
    seed = BASE + 10000 + i
    build, old = benchmark.build, benchmark.plan
    samples = []

    def schedule(spec, case, s):
        scene, spawn, parts = plan(spec, case, s)
        spawn["orientation"] = plan(spec, "inverted", s)[1]["orientation"]
        for _, _, fields in parts:
            x, y = fields["move"]
            fields["move"] = (x, -y)
        return scene, spawn, parts

    def trace(*args):
        game = build(*args)
        request = game.driver.request

        def read(cmd, sensors):
            d = game.driver
            before = d.active
            result = request(cmd, sensors)
            samples.append((cmd.jump, before, d.active, d.support, d.reason))
            return result

        game.driver.request = read
        return game

    try:
        benchmark.build, benchmark.plan = trace, schedule
        record = benchmark.trial("drive10", "wall" if second else "no_second", seed)
        assert not record["passed"]
    finally:
        benchmark.build, benchmark.plan = build, old
    keys = [r[2] for r in samples]
    presses = [r for r in samples if r[0]]
    after = [r for r in samples if r[1] == "launch" and r[2] != "launch"]
    out = Counter(
        {
            "launched": "launch" in keys,
            "flight": "flight" in keys,
            "still supported at launch exit": bool(after and after[0][3]),
            "launch to drive": bool(after and after[0][2] == "drive"),
            "free switch sample while launching": any(not r[3] and r[1] == "launch" for r in samples),
        }
    )
    if second:
        out["second while " + presses[-1][1]] += 1
        out["second with support"] += int(presses[-1][3])
        out[presses[-1][4] or "accepted"] += 1
    return out


if __name__ == "__main__":
    assert verify() == "drive10"
    start = monotonic()
    print(
        "## Inverted entry trace\n\nIndependent repeat of the same Drive10 approaches. Support means at least one latched switch. Flight refers to controller mode. Physical motion can leave the floor while a switch still reports contact. Counts overlap.\n"
    )
    with get_context("fork").Pool(8) as pool:
        for second in (False, True):
            total = Counter()
            for c in pool.map(observe, [(i, second) for i in range(N)], 1):
                total.update(c)
            print(f"### {1+int(second)} press input\n")
            for k, v in total.items():
                print(f"* {k} — {int(v)}/{N}")
            print(flush=True)
    print(f"Repeat took {monotonic()-start:.1f} elapsed seconds on eight workers.")
