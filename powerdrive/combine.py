"""Export the desired subcontrollers and a manifest of their originating checkpoints."""

import argparse
import json
from pathlib import Path
from .model import profile
from .scenarios import ROOT


def selected(name):
    if "/" not in name:
        return profile(name)
    return json.loads((Path("runs/powerdrive/search") / (name + ".json")).read_text())


def assemble(parent, parts):
    cfg = selected(parent)
    for slot, reference in parts.items():
        if reference == "drive10":
            cfg[slot] = reference
            continue
        name, _, key = reference.partition(":")
        source = selected(name)
        cfg[slot] = source[key or slot]
        for k in ("voltage", "watts"):
            cfg[k] = max(cfg[k], source[k])
    cfg.pop("tracking_screen", None)
    return cfg


def export(name, parent, **slots):
    cfg = assemble(parent, slots)
    recipe = dict(parent=parent, parts=slots)
    for folder, data in (("profiles", cfg), ("exports", recipe)):
        path = ROOT / folder / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        if path.exists() and json.loads(path.read_text()) != data:
            raise ValueError("use a fresh checkpoint name")
        path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("parent")
    cli.add_argument("parts", nargs="+")
    args = cli.parse_args()
    export(args.name, args.parent, **dict(item.split("=", 1) for item in args.parts))
