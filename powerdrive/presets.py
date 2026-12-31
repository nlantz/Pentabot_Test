"""Recreate hand-defined controller comparisons without optimizer checkpoints."""

from pathlib import Path
from .model import profile
from .scenarios import ROOT
import json


def save(name, p):
    f = ROOT / "profiles" / (name + ".json")
    if f.exists() and json.loads(f.read_text()) != p:
        raise ValueError(name)
    f.write_text(json.dumps(p, indent=2) + "\n")


if __name__ == "__main__":
    p = profile("balanced")
    save("cruise", dict(p, race_above=0.75))
    for slot in ("mobile", "running"):
        p[slot].update(brake=8.0, brake_kp=35.0, brake_kd=2.1)
    save("damped", p)
