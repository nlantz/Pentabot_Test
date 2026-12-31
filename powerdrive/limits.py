"""Offline measurements of arena constraints on unmodified training inputs."""

import argparse
from multiprocessing import get_context
import numpy as np
from .combine import selected
from .plant import backend, episode
from .learn import first
from .scenarios import STOCK
from mobility.check import sustained


def measure(job):
    p, key, i = job
    traces = []
    press = None
    for stage, c, s in episode(p, key, i):
        if c.jump:
            press = 20 * len(traces)
        if any(c.move):
            axis = np.array(c.move) / np.linalg.norm(c.move)
        traces.append(s.trace.copy())
    r = np.vstack(traces)
    v = r[:, 2:4] @ axis
    floor = r[:, 6] == 0
    good = (abs(v - 2) <= 0.2) & (abs(r[:, 4]) <= 0.35) & (abs(r[:, 2:4] @ [-axis[1], axis[0]]) <= 0.18)
    if press is None:
        tips = r[:, 24:28].sum(axis=1) > 0
        return dict(
            tip_wall=int(tips.any()),
            over_speed=int(v.max() >= 2),
            longest_speed=sustained(abs(v - 2) <= 0.2),
            tracked=sustained(good),
            supported=sustained(good & floor & (r[:, 18] == 0)),
        )
    a = STOCK["arena"]
    b = a["obstacle"]
    near = b["x"] - b["width"] / 2
    far = b["x"] + b["width"] / 2
    k = press + first(floor[press - 1 : -1] & ~floor[press:] & (r[press:, 7] > 0), len(r) - 1 - press)
    z = k + first(floor[k:], len(r) - k)
    v_in = v[press - 100 : press].mean()
    air = r[k : max(k + 1, z)]
    high = air[:, 7] >= 1.0
    return dict(
        approach=v_in,
        fast=int(v_in >= 1.8),
        front_gap=near - r[press, 17],
        overlap_before_press=int((r[:press, 17] >= near).any()),
        overlap_by_takeoff=int((r[: k + 1, 17] >= near).any()),
        first_flight=z - k,
        metre_ms=high.sum(),
        width_at_peak=(air[:, 17] - air[:, 16])[air[:, 7].argmax()],
        clear_at_landing=int(r[z - 1, 16] > far),
        contact_roof=int((r[:, 8] >= a["height"]).any()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("profile")
    cli.add_argument(
        "--cases",
        nargs="+",
        default=["run", "sprint", "obstacle_running", "obstacle_standing", "directional", "running"],
    )
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--count", type=int, default=300)
    a = cli.parse_args()
    backend()
    with get_context("fork").Pool(a.workers) as pool:
        for key in a.cases:
            rows = pool.map(measure, [(selected(a.profile), key, 81501 + i) for i in range(a.count)], 1)
            print(
                a.profile,
                key,
                a.count,
                {k: round(float(np.mean([r[k] for r in rows])), 5) for k in rows[0]},
                flush=True,
            )
