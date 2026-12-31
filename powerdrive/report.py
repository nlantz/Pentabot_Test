"""Generate human-readable per-movement results, numeric summaries and raw trial records."""

import csv
import gzip
import json
from pathlib import Path
from statistics import mean
from workbench.metrics import interval
from mobility.suite import CORNER
from .evaluate import CACHE, HIGH, variant
from .freeze import check, digest
from .scenarios import ROOT, CASES, RULES, seed_for

NEGATIVE = {"no_second", "inverted_no_second", "early", "late", "cancel"}
NUMERIC = "slip lateral abs_yaw wobble tilt torque_clip limit second_diff joules watts peak_W depth drag power_limit peak_speed recovery approach_speed".split()
FLIGHT = "com clearance air_s takeoff_s recovery_s progress drift obstacle".split()
DRIVE = "speed forward error lat yaw slip response sustain".split()
WALL = "impulse work outgoing loaded_s".split()


def records(name, key, split, high=False):
    if split == "final" and check_name() != name:
        raise ValueError("Unselected controller")
    run, p = variant(name, high)
    signature = digest(p)
    path = CACHE / "scores" / run / split
    for i in range(RULES["trials"][split]):
        seed = seed_for(split, key, i)
        d = json.loads((path / f"{key}-{seed}.json").read_text())
        if (d["name"], d["case"], d["split"], d["config"], d["seed"]) != (
            run,
            key,
            split,
            signature,
            seed,
        ):
            raise ValueError((run, key, split, i))
        yield d


from functools import lru_cache

check_name = lru_cache(maxsize=1)(check)


def summarize(rows):
    def avg(seq):
        v = [x for x in seq if x is not None]
        return round(mean(v), 6) if v else None

    k = sum(d["passed"] for d in rows)
    lo, hi = interval(k, len(rows))
    m = dict(
        name=rows[0]["name"],
        case=rows[0]["case"],
        split=rows[0]["split"],
        passed=k,
        n=len(rows),
        lower=round(lo, 5),
        upper=round(hi, 5),
        unsafe=sum(not d.get("safe") for d in rows),
        errors=sum("error" in d for d in rows),
        unauthorized=sum(d.get("unauthorized", False) for d in rows),
        worker_seconds=round(sum(d["seconds"] for d in rows), 2),
    )
    for key in NUMERIC:
        m[key] = avg(d.get(key) for d in rows)
    for i in range(5):
        m[f"leg_{i+1}"] = avg(d["leg_load"][i] for d in rows if "leg_load" in d)
    for block, fields in [("launch", FLIGHT), ("wall", WALL), ("segments", DRIVE)]:
        for field in fields:
            m[block + "_" + field] = avg(
                avg(r.get(field) for r in d[block]) if block == "segments" else d[block].get(field)
                for d in rows
                if block in d
            )
    m["peak_worst_W"] = max((r["peak_W"] for r in rows if "peak_W" in r), default=None)
    m["landed_count"] = sum(d.get("launch", {}).get("landed", False) for d in rows)
    m["first_meter_count"] = sum(d.get("launch", {}).get("clearance", 0) >= 1.0 for d in rows)
    m["crossings"] = sum(d.get("launch", {}).get("crossed", False) for d in rows)
    return m


def label(key, high):
    if high:
        return "high"
    if key in CORNER:
        return "corner"
    if key in NEGATIVE:
        return "input"
    return "motion"


def main():
    name = check_name()
    rows = []
    out = [
        "# Powered locomotion results",
        "",
        f"Locked pilot **{name}** · [build manifest](lock.json) · [full metrics](results.csv) · [raw trials](trials.jsonl.gz)",
        "",
        "Stock and selected validation use the same 16 inputs per movement, including all failures. Final uses 100 previously reserved inputs per row. The speed goal for both builds is 2 m/s. Meter rows separately test 1 m/s. Short sprint rows retain the speed and tracking gates. They do not replace the longer runs.",
        "",
        "Each movement needs 95 passes. The two-sided 95% Wilson interval shows sampling uncertainty. Input probes check command dispatch. Corners remain visible and were deferred. The three high rows repeat the same starts after the driver selects H, with an additional 1 m first-flight clearance gate. The stock pilot has one jump height.",
        "",
        "| Movement | Group | Stock /16 | Selected /16 | Final /100 | 95% interval | ≥95 | Unsafe | Unrequested |",
        "|---|---|---:|---:|---:|---|---|---:|---:|",
    ]
    physical = [
        "",
        "## Physical measurements",
        "",
        "These are means across final trials with a recorded measurement, including failures. Speed is the average attained speed in driving segments or before a running jump. Flight uses the first supported departure only. The last column is the average trial peak.",
        "",
        "| Movement | Speed m/s | Continuous tracking s | Rise m | Clearance m | Air s | Wall N·s | Average W | Peak W |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    raw = []
    for high, keys in [(False, CASES), (True, HIGH["cases"])]:
        for key in keys:
            counts = []
            for pilot, split in ([("stock", "validation")] if not high else []) + [
                (name, "validation"),
                (name, "final"),
            ]:
                trials = list(records(pilot, key, split, high))
                m = summarize(trials)
                rows.append(m)
                counts.append(m["passed"])
                raw.extend(json.dumps(d, separators=(",", ":")) for d in trials)
            if high:
                counts.insert(0, "—")
            ci = f'{m["lower"]:.1%}–{m["upper"]:.1%}'
            tag = ("high " if high else "") + key
            mark = "yes" if m["passed"] >= RULES["success_min"] * m["n"] else "no"
            out.append(
                "| "
                + " | ".join(
                    map(str, [tag, label(key, high), *counts, ci, mark, m["unsafe"], m["unauthorized"]])
                )
                + " |"
            )
            fields = [
                "approach_speed" if m["approach_speed"] is not None else "segments_forward",
                "segments_sustain",
                "launch_com",
                "launch_clearance",
                "launch_air_s",
                "wall_impulse",
                "watts",
                "peak_W",
            ]
            physical.append(
                "| "
                + tag
                + " | "
                + " | ".join("—" if m[f] is None else f"{m[f]:.3f}" for f in fields)
                + " |"
            )
    out.extend(physical)
    out.extend(
        [
            "",
            "The CSV also includes mean slip, heading and lateral errors, tilt, joint clipping and second differences, load by leg, response and recovery, and peak draw across all trials. Driving metrics average the segments within each trial first. Bare recovery is the time of the longest stable tracking interval's start from the beginning of the trial. Launch recovery starts at first touchdown. Counts of landings, 1 m clearances and crossings use recorded flight measurements. Empty values mean the metric was unavailable. The compressed JSON Lines file contains all segment records.",
            "",
        ]
    )
    (ROOT / "MATRIX.md").write_text("\n".join(out))
    with (ROOT / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (ROOT / "trials.jsonl.gz").write_bytes(gzip.compress(("\n".join(raw) + "\n").encode(), mtime=0))
    print(len(raw), "trials", len(rows), "summaries")


if __name__ == "__main__":
    main()
