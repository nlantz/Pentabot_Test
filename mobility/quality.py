"""Report physical measurements for every trial, without pooling movement outcomes."""

import argparse
import json
from pathlib import Path
import numpy as np
from .report import records, ratio
from .suite import CASES, G


def mean(xs, precision=3):
    a = [x for x in xs if x is not None]
    if not a:
        return "—"
    return f"{np.mean(a):.{precision}f}"


def table(name, split):
    from .extra import CASES as more

    group = records(name, split)
    group.update(records("extra/" + name, split))
    cases = [*CASES, *more]
    print(f"## {name} · {split}\n")
    print(
        "Measurements include unsuccessful trials. Segment averages weight each driver input equally. "
        "Tracking, lateral and yaw error use the steady part of each input. "
        "Response excludes inputs that never responded, listed in the last column. "
        "A sustained interval requires ground contact and all instantaneous tracking bounds.\n"
    )
    print(
        "| Movement | Passes | Request m/s | Speed m/s | Error m/s | Lateral m/s | Yaw error rad/s | Slip m/s | Tracking s | Response ms | No response |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in cases:
        rows = group[k]
        parts = [c for d in rows for c in d.get("segments", [])]
        if not parts:
            continue
        cols = [
            mean([c[b] for c in parts])
            for b in ["speed", "forward", "error", "lat", "yaw", "slip", "sustain"]
        ]
        latency = [c["response"] * 1000 for c in parts if c["response"] < 99]
        print(
            "| "
            + " | ".join([k, ratio(rows), *cols, mean(latency, 1), str(len(parts) - len(latency))])
            + " |"
        )
    print(
        "\nPeak tilt is the average of per-trial maxima. Jerk proxy is RMS joint angle second difference at 50 Hz. "
        "Stall clipping and joint limits are fractions of joint samples. Tip loads are the percentages of total "
        "tip-floor impulse by leg. Non-tip contacts are excluded from that distribution.\n"
    )
    print(
        "| Movement | Tilt ° | Roll/pitch rad/s | Jerk proxy rad | Torque clipped | Near limit | Power W | Energy J | Body drag ms | L1 · L2 · L3 · L4 · L5 (%) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for k in cases:
        rows = [d for d in group[k] if "leg_load" in d]
        if not rows:
            continue
        cols = [
            mean([r[b] for r in rows], n)
            for b, n in [
                ("tilt", 2),
                ("wobble", 3),
                ("second_diff", 4),
                ("torque_clip", 4),
                ("limit", 4),
                ("watts", 2),
                ("joules", 1),
            ]
        ]
        drag = mean([r["drag"] * 1000 for r in rows], 1)
        loads = " · ".join(f"{x:.1f}" for x in np.mean([r["leg_load"] for r in rows], axis=0) * 100)
        print("| " + " | ".join([k, *cols, drag, loads]) + " |")
    recovery = group["recovery"]
    times = [1000 * r["recovery"] for r in recovery if r.get("recovery") is not None]
    if times:
        print(
            f"\nThe longest stable tracking interval after the disturbed start began after "
            f"{np.mean(times):.1f} ms on average, at most {max(times):.1f} ms "
            f"among {len(times)}/{len(recovery)} trials with a measured interval."
        )
    print(
        "\nFlight statistics use only the first detected departure. The count column shows how many trials "
        "had one. Recovery is time to the longest stable tracked period after landing when present. "
        "Wall impulse and work are recorded as zero when no commanded contact occurs.\n"
    )
    print(
        "| Movement | Passes | Departures | COM rise mm | Air ms | Controlled | Recovery ms | Wall Ns | Wall J | Two-wall hold ms |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in [*G["maneuvers"], *(key for key, base in more.items() if base in G["maneuvers"])]:
        rows = group[k]
        if not rows:
            continue
        flights = [d["launch"] for d in rows if "air_s" in d.get("launch", {})]
        walls = [d["wall"] for d in rows if "wall" in d]
        held = [d[b]["hold_s"] * 1000 for d in rows for b in ("brace", "climb") if b in d]
        print(
            "| "
            + " | ".join(
                [
                    k,
                    ratio(rows),
                    str(len(flights)),
                    mean([f["com"] * 1000 for f in flights], 2),
                    mean([f["air_s"] * 1000 for f in flights], 1),
                    str(sum(f["reason"] == "controlled" for f in flights)),
                    mean(
                        [f["recovery_s"] * 1000 for f in flights if f.get("recovery_s") is not None], 1
                    ),
                    mean([d.get("impulse", 0.0) for d in walls]),
                    mean([d.get("work", 0.0) for d in walls]),
                    mean(held, 2),
                ]
            )
            + " |"
        )
    print()


def human(names):
    print("## Continuous command recording\n")
    print(
        "The same 1,039 commands were applied from the initial state of the user's local "
        "recording. Each tick here uses the ending velocity. Mean speed, lateral and yaw "
        "error cover nonzero translation requests. Rotation includes braking intervals and "
        "wall touches. The reference recording has no commanded turns. Wall ticks count 20 ms "
        "intervals with any wall contact. This is a development comparison.\n"
    )
    print(
        "| Controller | Speed m/s | Lateral m/s | Yaw error °/s | Peak tilt ° | Power W | Net rotation ° | Wall ticks |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in names:
        path = Path("runs/mobility/human") / f"{name}.json"
        d = json.loads(path.read_text())
        cols = [f"{d[b]:.3f}" for b in ("speed", "lateral", "yaw_deg_s", "tilt_max", "watts")]
        print(
            "| "
            + " | ".join(
                [
                    name,
                    *cols,
                    f"{d['net_rotation']:.1f}" if "net_rotation" in d else "—",
                    str(d.get("wall_ticks", "—")),
                ]
            )
            + " |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--split", choices=["validation", "final", "human"], default="validation")
    args = parser.parse_args()
    if args.split == "human":
        human(args.names)
    else:
        for name in args.names:
            table(name, args.split)
