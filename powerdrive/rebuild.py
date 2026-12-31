"""Retrain the selected modules from the published parent profiles and verify the result."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .freeze import check, digest
from .model import profile

# Checkpoints are zero-indexed CMA generations. Each search starts from a
# versioned parent, so it does not require retraining the earlier experiments.
SOURCES = {
    "jump": ("hop", 15),
    "inverse": ("flip", 47),
    "aim": ("aim1", 20),
    "mobile": ("ascent", 20),
    "turning": ("stepjump", 15),
    "inverted_mobile": ("inverted_finish", 25),
    "inverted_aim": ("rebound", 15),
    "race": ("speed", 50),
    "running": ("weighting", 25),
    "boost": ("altitude", 20),
    "inverted_boost": ("highjump", 75),
    "inverted_turning": ("twist", 50),
    "jog": ("march", 105),
    "incline": ("incline", 35),
    "brisk": ("brisk", 50),
}
RECIPES = {"aim1": "aim", "highjump": "inverse_height"}


def modules(target):
    for slot, (search, gen) in SOURCES.items():
        if slot == "inverted_mobile" and target[slot]["burst"] != profile("turnover")[slot]["burst"]:
            search, gen = "swivel", 20
        if slot == "race" and "match" in target[slot]:
            search, gen = "smooth", 15
        if slot == "race" and "sweep_adjust" in target[slot]:
            search, gen = "ready", 50
        yield slot, search, gen
    if "meter" in target:
        if "bridge_sin" in target["meter"]:
            yield "meter", "meter", 25
        else:
            yield "meter", "pace2", 25


def reproduce(name, workers, mode):
    goal = profile(name)
    result = dict(policy="pulse", voltage=13, watts=7500)
    selectors = {
        slot: goal[slot]["begin_options"]
        for slot in ("mobile", "inverted_mobile")
        if "begin_options" in goal[slot]
    }

    if "change" in goal:
        tau, stroke, spring, lead, acc = {
            "veer": (0.21, 0.22, 0.32, 0.68, 0.12),
            "veer2": (0.28, 0.36, 0.45, 0.83, 0.24),
            "veer3": (0.39, 0.45, 0.38, 0.63, 0.1),
        }["veer2" if selectors else name]
        result["change"] = dict(decay=tau, stroke=stroke, spring=spring, advance=lead, smooth_turn=acc)
    if "limiter" in goal:
        tau, start, amount = {
            "relief": (0.4, 0.075, 0.055),
            "relief2": (0.30, 0.073, 0.065),
            "relief3": (0.52, 0.077, 0.085),
        }["relief3" if "change" in goal else name]
        result["limiter"] = dict(period=tau, onset=start, width=0.010, amount=amount)

    def execute(*args):
        print("python -m powerdrive." + args[0], *args[1:], flush=True)
        if mode == "train":
            subprocess.run([sys.executable, "-m", "powerdrive." + args[0], *args[1:]], check=True)

    for slot, search, gen in modules(goal):
        recipe = "powerdrive/recipes/" + RECIPES.get(search, search) + ".json"
        r = json.loads(Path(recipe).read_text())
        if "revisit" in r:
            execute(
                "revisit",
                "push",
                "bound2",
                "inverted_wall",
                "wall",
                "wall_drive",
                "--count",
                "1900",
                "--workers",
                str(workers),
            )
        execute("learn", search, recipe, "--generations", str(gen + 1), "--workers", str(workers))
        if slot in selectors:
            inverted = slot == "inverted_mobile"
            count, flag = ("2200", "--inverted") if inverted else ("3200", "--first")
            selector = selectors[slot]
            execute("pairing", flag, "--count", count, "--workers", str(workers))
            if mode == "plan":
                execute(
                    "pushfit",
                    (
                        {0.025: "under", 0.15: "under15"}[selector["margin"]]
                        if inverted
                        else {0.0: "free", 0.025: "poised", 0.08: "careful", 0.15: "sure"}[
                            selector["margin"]
                        ]
                    ),
                    flag,
                    "--count",
                    count,
                    "--margin",
                    str(selector["margin"]),
                )
        if mode == "plan":
            continue
        folder = Path("runs/powerdrive/search") / search
        saved = json.loads((folder / "recipe.json").read_text())
        if saved.get("setup") == {"tracking_screen": True}:
            del saved["setup"]
        if saved != r:
            raise ValueError("Mismatched search recipe: " + search)
        part = json.loads((folder / f"g{gen:04d}.json").read_text())[r["section"]]
        if slot in ("inverse", "inverted_boost"):
            part["hold_steps"] = 1
        if slot in selectors:
            import torch
            from .pushfit import train

            torch.set_num_threads(1)
            network = train("veer2", int(count), 99523, True, inverted)
            part.update(
                hip_feed=0.0, knee_feed=0.0, begin_options=dict(network, margin=selector["margin"])
            )
        if slot == "race":
            if search == "speed":
                part.update(freq=5.0, start_phase=2.0 / 60.0)
            # The only manual variation after setting the cadence was
            # a whole percentage adjustment of longitudinal stride.
            pct = round(100 * (goal["race"]["gain"] / part["gain"] - 1))
            if pct not in (-4, -3, -2, 0, 2, 4):
                raise ValueError("Unexpected stride adjustment")
            part["gain"] *= 1 + 0.01 * pct
            print("Stride adjustment", pct, "%")
        if part != goal[slot]:
            raise ValueError("Checkpoint differs for " + slot)
        result[slot] = part
    if mode != "plan":
        if digest(result) != digest(goal):
            raise ValueError("Profile differs")
        print("Reproduced", name, digest(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("plan", "train", "verify"))
    p.add_argument("--profile", help="Override the locked name for comparison")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    reproduce(a.profile or check(), a.workers, a.mode)
