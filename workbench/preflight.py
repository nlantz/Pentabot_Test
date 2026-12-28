"""Necessary conditions and rough screens, never learned performance predictions."""

from math import sqrt
import numpy as np

from .design import legs


def assess(w):
    s = w.spec
    a, c, t = s["arena"], s["control"], s["targets"]
    report = []

    def note(skill, path, cause, try_next, level="difficulty"):
        report.append(dict(skill=skill, level=level, field=path, cause=cause, experiment=try_next))

    materials = {role for owner, role, _ in w.parts.values() if role in ("rubber", "spike")}
    if "spike" not in materials:
        note(
            "attack",
            "robot.leg.tip.type",
            "No spike can earn legal hit credit.",
            "Compare a directed spike tip.",
        )
    if "rubber" not in materials:
        note(
            "climb",
            "robot.leg.tip",
            "All tips are spikes. Check actual friction and reach.",
            "Try mixed feet.",
        )
    if len(w.tips) < 3:
        note(
            "drive",
            "robot.count",
            f"{len(w.tips)} tips give a narrow support set.",
            "Try another support.",
        )
    note(
        "brace",
        "arena.pairs",
        "A lone vertical plane cannot balance its own normal in a static free hold.",
        "Test a dynamic bounce or add floor support.",
        "bound",
    )
    # Include non-tip parts for a conservative upper bound on any possible contact.
    mu = [max(a["pairs"][m][f"wall{i}"] for m in materials | {"frame"}) for i in range(4)]
    for i in range(4):
        j = (i + 1) % 4
        product = mu[i] * mu[j]
        note(
            "brace/climb",
            "arena.pairs",
            f"Walls {i}/{j} upper μ₁μ₂ = {mu[i]:g} × {mu[j]:g} = {product:g}. "
            "Static floor-free support on just two perpendicular isotropic planes requires >1. "
            + (
                "No capacity left for weight."
                if product <= 1
                else "Joint and pose feasibility unknown."
            ),
            "Compare a higher friction pair or a floor brace.",
            "bound" if product <= 1 else "unknown",
        )
    if w.travel.min() < 0.35 or w.interference():
        note(
            "drive",
            "robot.leg.stations",
            f"Minimum travel {w.travel.min():.3f} rad. Contacts {w.interference()}.",
            "Inspect neutral and limit poses.",
        )
    inertia = w.model.body_inertia[1 : 1 + sum(len(l["stations"]) for *_, l in legs(s))]
    if inertia.max() / inertia.min() > 1e5:
        note(
            "all",
            "robot.leg.stations",
            "Inertia ratio above 100000. Solver may be sensitive.",
            "Halve timestep.",
        )
    reach = max(
        np.linalg.norm(pos) + 0.001 * (sum(b["length"] for b in l["stations"]) + l["tip"]["reach"])
        for _, pos, _, l in legs(s)
    )
    low, high = w.bounds()
    note(
        "drive",
        "robot.leg.stations",
        f"Reach ≤ {reach:.3f} m to tip centres. Inversion leaves "
        f"{w.data.qpos[2]+max(high[:,2]-w.data.qpos[2]):.3f} m total vertical extent at reset.",
        "Compare both start orientations and inspect body drag.",
        "unknown",
    )
    d = t["drive"]
    length = d["speed"] * d["duration"]
    if length + w.footprint[0] > a["width"]:
        note(
            "drive",
            "targets.drive.duration",
            f"Straight +X request {length:g} m plus footprint "
            f"{w.footprint[0]:.2f} m exceeds {a['width']:g} m cage width.",
            "Try a labelled longer course.",
        )
    jump = t["launch"]
    height = jump["height"]
    if a["roof"] and height >= a["height"]:
        note(
            "launch",
            "arena.height",
            f"Target {height:g} m reaches the roof at {a['height']:g} m.",
            "Compare open mode.",
            "bound",
        )
    weight = w.mass * 9.81
    if jump["metric"] == "com":
        note(
            "launch",
            "targets.launch.height",
            f"Free ballistic COM rise {height:g} m from takeoff needs "
            f"{sqrt(19.62*height):.2f} m/s upward and {weight*height:.2f} J. "
            f"Bus input over {c['launch_s']:g} s ≤ {w.bus.watts*c['launch_s']:.2f} J. "
            "Initial kinetic energy, run-up, stroke and losses are separate.",
            "Measure COM speed at actual takeoff.",
            "unknown",
        )
    motor = w.bus.cfg
    stall = float(sum(motor["idle"] + motor["stall_watts"]))
    ratio = motor["torque"].sum() / (reach * weight)
    note(
        "drive/launch",
        "power.watts",
        f"Illustrative Σ stall torque / reach / weight = {ratio:.2f} "
        f"at {weight:.1f} N. All-axis stall draws {stall:.1f} W vs {w.bus.watts:g} W cap.",
        "Compare matched caps and lever arms.",
        "difficulty" if stall > w.bus.watts or ratio < 1 else "unknown",
    )
    contacts = [ch for ch in s["sensing"]["channels"] if ch["id"] in ("switches", "force")]
    if (
        not contacts
        or min(1 / ch["hz"] + ch["latency_ms"] * 0.001 for ch in contacts) > t["wall"]["load_s"]
    ):
        note(
            "wall",
            "sensing.channels",
            f"Support channel missing or sample plus delay exceeds "
            f"{1000*t['wall']['load_s']:g} ms loading window for this dispatcher.",
            "Compare a faster switch or force channel.",
        )
    return report
