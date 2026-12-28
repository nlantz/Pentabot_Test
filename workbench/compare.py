"""Portable evidence with explicit comparison conditions."""

from pathlib import Path
import json

from .design import compare, compatibility


def evidence(run):
    path = Path(run)

    def read(name):
        return json.loads((path / name).read_text())

    m = read("experiment.json")
    evaluated = read("final/experiment.json") if (path / "final/experiment.json").exists() else m
    report = next((read(p) for p in ("report.json", "final/report.json") if (path / p).exists()), None)
    return dict(
        experiment=m,
        evaluated=evaluated,
        report=report,
        progress=read("curve.json") if (path / "curve.json").exists() else [],
        result=read("result.json") if (path / "result.json").exists() else None,
        limitations="Simulation only. No minimum ratings or hardware feasibility inferred.",
    )


def comparison(left, right):
    a, b = evidence(left), evidence(right)
    x, y = a["evaluated"], b["evaluated"]
    changes = compare(x["resolved"], y["resolved"])

    def conditions(r):
        if not r["report"]:
            return None
        return [
            (row["skill"], row["variant"], row["seed"], row["scene"], row.get("perturb"))
            for row in r["report"]["trials"]
        ]

    matched = bool(
        conditions(a)
        and conditions(a) == conditions(b)
        and x["model"] == y["model"]
        and a["report"]["split"] == b["report"]["split"]
        and all(x["ids"][key] == y["ids"][key] for key in ("arena", "targets", "control", "evaluation"))
    )
    return dict(
        matched_conditions=matched,
        changes=changes,
        compatibility=compatibility(x["ids"], y["ids"]),
        runs=[a, b],
    )
