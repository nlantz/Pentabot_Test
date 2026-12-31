"""Train multiple push trajectories on paired physical trials. Every trial starts on the floor."""

import argparse
from copy import deepcopy
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import numpy as np
from .plant import backend
from .model import profile
from .wallstudy import measure
from .wallnet import features

OPTIONS = [
    {},
    dict(high=0.050, slide=0.075, kick=-0.56, push=0.042),
    dict(high=-0.035, slide=-0.046, kick=0.92, push=-0.015),
    dict(toward=-0.045, push_kp=-21, kick=-0.85, push_kd=0.16, high=0.078),
    dict(toward=0.05, sector=-0.21, shape=-0.25, push=0.045, kick=0.28),
    dict(high=0.148, slide=0.145, push=0.082, kick=-1.63, push_kd=0.26),
    dict(high=0.042, slide=-0.082, push=0.096, kick=1.32, push_kp=22.0),
]


CASES = ("wall", "wall_drive", "walking_jump", "wall_drive", "wall", "arc_jump")
INVERTED = [
    {},
    dict(kp=2.5, burst=0.016, unfold=0.021, toe=0.012),
    dict(kp=-2.0, kd=0.048, turn=-0.017, trim=0.010, toe=-0.014),
    dict(voltage=0.46, slope=0.4, turn=0.014, trim=-0.012),
    dict(kp=4.0, burst=0.025, turn=0.019, trim=-0.012, extra=-0.038),
    dict(kp=1.5, kd=0.035, turn=-0.019, trim=0.017, toe=0.018),
    dict(hip_feed=-0.026, knee_feed=0.026, extra=-0.012, finish=0.038, brake_kp=12.0),
]


def setup(first, inverted):
    if inverted:
        return "under", "inverted_mobile", INVERTED
    return ("begin", "mobile", FIRST) if first else ("pairing", "mobile", OPTIONS)


FIRST = [
    {},
    dict(kp=6.0, burst=0.022, unfold=0.018, trim=0.012, toe=-0.021),
    dict(kp=-4.0, kd=0.052, turn=-0.019, trim=-0.021, toe=0.017),
    dict(voltage=0.8, follow=0.76, slope=0.65, turn=0.013, trim=-0.01),
    dict(kp=8.0, burst=0.038, turn=0.026, trim=-0.03, extra=-0.038),
    dict(kp=4.0, kd=0.043, turn=-0.03, trim=0.02, toe=-0.027),
    dict(hip_feed=0.042, knee_feed=-0.043, extra=-0.016, finish=0.055, brake_kp=15.0),
    dict(burst=-0.021, extra=0.061, turn=0.012, trim=-0.02, toe=0.033),
]


def sample(args):
    from .learn import screen

    p, key, i = args
    x = []

    def observe(d):
        if d.active == "launch" and "begin_options" in d.j:
            x.append(features(d))

    y = screen(p, key, i, observe)
    return x[0] if x else None, y[1], y[11]


def single(task):
    p, key, i = task
    vec = []
    code, r = measure((p, key, i, lambda d: vec.append(features(d))))
    return vec[0] if vec else None, code == "ok", r[17]


def collect(a, folder):
    backend()
    p = profile(a.parent)
    _, section, strokes = setup(a.first, a.inverted)
    conf = dict(parent=p, options=strokes)
    slot = "begin_options" if a.first else "push_options"
    if a.first:
        p = deepcopy(p)
        p[section].update(hip_feed=0.0, knee_feed=0.0)
    config = folder / "setup.json"
    if config.exists():
        assert conf == json.loads(config.read_text())
    config.write_text(json.dumps(conf))
    options = []
    for changes in conf["options"]:
        q = deepcopy(p)
        # A one-output constant network takes the same live path as
        # an exported selector, with only one extension available.
        q[section][slot] = dict(
            center=0.0, scale=1.0, margin=0.0, options=[changes], nets=[[[[[0.0] * 44], [0.0]]]]
        )
        options.append(q)
    start = monotonic()
    cases = ("inverted_wall",) if a.inverted else CASES
    indices = {key: 92200 for key in cases}
    with get_context("fork").Pool(a.workers) as pool:
        for k in range(0, a.count, 100):
            f = folder / f"{k:06d}.npz"
            inputs = []
            for i in range(k, k + 100):
                if a.first:
                    key = cases[i % len(cases)]
                    indices[key] += 1
                    idx = indices[key]
                else:
                    key = ("wall", "wall_drive")[i % 2]
                    idx = 3820 + i // 2
                inputs.extend((q, key, idx) for q in options)
            if f.exists():
                continue
            outcomes = pool.map(sample if a.first else single, inputs, 3)
            batch = []
            for offset in range(0, len(outcomes), len(options)):
                x, ok, bad = zip(*outcomes[offset : offset + len(options)])
                if x[0] is None:
                    assert all(v is None for v in x)
                    continue
                assert all(np.array_equal(x[0], v) for v in x)
                batch.append((x[0], ok, bad))
            features_, passed, strikes = map(np.array, zip(*batch))
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, x=features_, y=passed, bad=strikes)
            tmp.replace(f)
            print(
                k + 100,
                round(monotonic() - start),
                len(batch),
                int(passed[:, 0].sum()),
                int(passed.max(axis=1).sum()),
                flush=True,
            )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--parent", default="veer2")
    cli.add_argument("--count", type=int, default=2400)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--first", action="store_true")
    cli.add_argument("--inverted", action="store_true", help="Compare inverted takeoff strokes")
    a = cli.parse_args()
    a.first |= a.inverted
    assert a.count % 100 == 0
    folder = Path("runs/powerdrive") / setup(a.first, a.inverted)[0] / a.parent
    folder.mkdir(parents=True, exist_ok=True)
    collect(a, folder)


if __name__ == "__main__":
    main()
