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
    p = profile("glider")
    save("compact", dict(p, stance=dict(radius=-0.022, height=0.013)))
    save("compact_walk", dict(p, stride_stance=dict(radius=-0.022, height=0.013)))
    p = profile("tempo")
    p["race"].update(freq=5.0, start_phase=2.0 / 60.0)
    save("rhythm", p)
    p = profile("cadence")
    for slot in ("inverse", "inverted_boost"):
        p[slot]["hold_steps"] = 1
    save("pause", p)
    p = profile("turnover")
    save("narrowwalk", dict(p, shorten=dict(front=0.012, back=0.012, shape=3)))
    from .scaling import adjust

    for label, parent, gain in [("rush", "glide", 4), ("dash", "slide", 4), ("runner", "glide", 2)]:
        p = adjust(profile(parent), gain)
        p["mobile"] = profile("turnover")["mobile"]
        save(label, p)
    for step in (0, -2, -3, -4):
        p = adjust(profile("turnover"), step)
        p["inverted_turning"] = profile("rollover")["inverted_turning"]
        save("drive" + str(100 + step), p)

    for label, tau, start, amount in [
        ("relief", 0.40, 0.075, 0.055),
        ("relief2", 0.30, 0.073, 0.065),
        ("relief3", 0.52, 0.077, 0.085),
    ]:
        save(
            label,
            dict(profile("canter"), limiter=dict(period=tau, onset=start, width=0.010, amount=amount)),
        )
    for label, tau, stroke, spring, lead, acc in [
        ("veer", 0.21, 0.22, 0.32, 0.68, 0.12),
        ("veer2", 0.28, 0.36, 0.45, 0.83, 0.24),
        ("veer3", 0.39, 0.45, 0.38, 0.63, 0.1),
    ]:
        save(
            label,
            dict(
                profile("relief3"),
                change=dict(decay=tau, stroke=stroke, spring=spring, advance=lead, smooth_turn=acc),
            ),
        )
