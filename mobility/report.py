"""Summarize every counted trial, including failures. Never pool success across skills."""

import argparse, json
from pathlib import Path
from collections import defaultdict
from workbench.metrics import interval
from .suite import CASES, G


def records(name, split="validation", n=None):
    out = defaultdict(list)
    for file in sorted((Path("runs/mobility") / name / split).glob("*.json")):
        d = json.loads(file.read_text())
        if not n or len(out[d["case"]]) < n:
            out[d["case"]].append(d)
    return out


def ratio(items):
    k = sum(d["passed"] for d in items)
    return f"{k}/{len(items)}" if items else "—"


def table(args):
    groups = [records(name, args.split, args.count) for name in args.controllers]
    print("| Movement | " + " | ".join(args.controllers) + " |")
    print("|---|" + "---:|" * len(groups))
    for key in CASES:
        if args.only and all(not group[key] for group in groups):
            continue
        print("|", key, "|", " | ".join(ratio(group[key]) for group in groups), "|")
    for name, group in zip(args.controllers, groups):
        rows = [d for k in CASES for d in group[k]]
        print(
            f'\n{name} used {len(rows)} trials and {sum(d["seconds"] for d in rows):.0f} worker seconds.'
        )
    if args.split == "final":
        print("\n| Movement | 95% Wilson interval | Verdict |\n|---|---|---|")
        for k in CASES:
            n = len(groups[-1][k])
            successes = sum(d["passed"] for d in groups[-1][k])
            lo, hi = interval(successes, n)
            verdict = (
                "incomplete"
                if n != G["trials"]["final"]
                else "pass" if successes / n >= G["success_min"] else "fail"
            )
            print(f"| {k} | {lo:.1%} to {hi:.1%} | {verdict} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("controllers", nargs="+")
    p.add_argument("--split", default="validation")
    p.add_argument("--count", type=int)
    p.add_argument("--only", action="store_true")
    table(p.parse_args())
