"""Count independent failure indicators in the published raw records without rescoring."""

from collections import defaultdict
import gzip
import json
from .scenarios import STOCK, ROOT


def table(rows, headings):
    yield "| " + " | ".join(headings) + " |"
    yield "|---|" + "---:|" * (len(headings) - 1)
    for row in rows:
        yield "| " + " | ".join(map(str, row)) + " |"


def wall_checks(rows):
    g = STOCK["targets"]["wall"]
    for k in ("wall", "wall_drive", "inverted_wall"):
        misses = [d for d in rows[k] if not d["passed"]]
        loaded = [d["wall"] for d in misses if "loaded_s" in d.get("wall", {})]
        yield (
            k,
            len(misses),
            sum(
                d.get("launch", {}).get("air_s", 0) < STOCK["targets"]["launch"]["air_s"]
                for d in misses
            ),
            len(misses) - len(loaded),
            sum(w["loaded_s"] < g["load_s"] for w in loaded),
            sum(w["impulse"] < g["impulse"] for w in loaded),
            sum(w["work"] < g["work"] for w in loaded),
            sum(w["outgoing"] < g["outgoing"] for w in loaded),
            sum(not w["landed"] for w in loaded),
            sum(w["passed"] for w in loaded),
        )


def jump_checks(rows):
    for k in (
        "standing",
        "high standing",
        "inverted_jump",
        "high inverted_jump",
        "directional",
        "walking_jump",
        "arc_jump",
        "turn_jump",
        "running",
        "run_landing",
        "landing_drive",
        "obstacle_standing",
        "obstacle_running",
    ):
        misses = [d for d in rows[k] if not d["passed"]]
        signals = [d.get("launch", {}) for d in misses]
        yield (
            k,
            len(misses),
            (
                sum(d.get("approach_speed", 2.0) < 1.8 for d in misses)
                if k in ("running", "obstacle_running")
                else "—"
            ),
            sum("air_s" not in f for f in signals),
            sum(f["air_s"] < STOCK["targets"]["launch"]["air_s"] for f in signals if "air_s" in f),
            sum(not f["landed"] for f in signals if "landed" in f),
            sum(f.get("reason") == "controlled" for f in signals),
            sum(f.get("clearance", 0.0) >= 1.0 for f in signals),
        )


def main():
    groups = defaultdict(list)
    with gzip.open(ROOT / "trials.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == "final":
                key = ("high " if row["name"].endswith("-high") else "") + row["case"]
                groups[key].append(row)
    assert len(groups) == 81 and all(len(v) == 100 for v in groups.values())
    lines = [
        "# Where the attempts failed",
        "",
        "These are overlapping observations on **failed final trials only**. They do not change a result. See the [complete matrix](MATRIX.md) and [raw records](trials.jsonl.gz).",
        "",
        "## Wall pushes",
        "",
        "Short flight includes missing takeoffs. A foot has to load the wall during a requested push in free flight. For trials with a load, the next five columns count missed thresholds or a failed release and landing check. The last column counts valid pushes that still failed another requirement such as the 60 ms first flight or resuming drive.",
        "",
        *table(
            wall_checks(groups),
            [
                "Movement",
                "Misses",
                "Short flight",
                "No load",
                "<4 ms",
                "<0.2 N·s",
                "<0.02 J",
                "<0.12 m/s",
                "Release or landing",
                "Push passed",
            ],
        ),
        "",
        "## Jump and landing",
        "",
        "Slow approach means below 1.8 m/s over the final 100 ms before a running jump. The separate run_landing test scores a return to driving. Short flight and unsettled landing require a recorded departure. Controlled means that the physical flight and landing check passed. Height, timing, direction, obstacle crossing and drive recovery can still fail. The last column counts flights whose lowest point reached 1 m at the apex.",
        "",
        *table(
            jump_checks(groups),
            [
                "Movement",
                "Misses",
                "Slow approach",
                "No takeoff",
                "<60 ms",
                "Unsettled",
                "Controlled",
                "Reached 1 m",
            ],
        ),
        "",
    ]
    (ROOT / "FAILURES.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
