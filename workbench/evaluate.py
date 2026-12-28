"""Paired held-out rollouts, saved evidence and conservative denominators."""

from dataclasses import asdict
from time import monotonic

import numpy as np

from .design import manifest, save
from .driver import Controller, advance
from .metrics import Meter, interval, verdict
from .scenario import CASES, PROBES, scenario
from .world import World


def predict(models, driver, obs):
    keys = [driver.active] + (["attack"] if driver.striking else [])
    return {k: models[k].predict(obs, deterministic=True)[0] for k in keys if k in models}


def trial(s, models, plan, record=False):
    w = plan.start(s)
    driver = Controller(w, models)
    meter = Meter(w)
    initial = w.data.qpos.tolist()
    frames = []
    for cmd in plan.commands:
        obs = driver.request(cmd, w.sensors)
        meter.start(cmd, driver)
        action = advance(w, driver, predict(models, driver, obs), meter.sample)
        if record:
            frames.append(
                dict(
                    cmd=asdict(cmd),
                    action=action.tolist(),
                    qpos=w.data.qpos.tolist(),
                    skill=driver.active,
                    reason=driver.reason,
                    counts=dict(w.log.counts),
                )
            )
    skill = plan.skill
    scoring = s
    if plan.variant == "standing" and s["targets"]["launch"]["metric"] == "obstacle":
        scoring = dict(
            s, targets=dict(s["targets"], launch=dict(s["targets"]["launch"], metric="clearance"))
        )
    result = verdict(scoring, skill, meter.rows, w.log.timeline, plan.variant)
    power = w.bus.report()
    progress = result.get(
        dict(
            drive="sustained",
            launch=s["targets"]["launch"]["metric"],
            wall="impulse",
            brace="hold_s",
            climb="rise",
            attack="hit",
        )[skill],
        0.0,
    )
    result.update(
        skill=skill,
        variant=plan.variant,
        scene=plan.scene,
        face=plan.face,
        seed=plan.seed,
        eligible=plan.variant not in PROBES,
        local=plan.local,
        perturb=plan.perturb,
        measured=progress,
        peak_W=power["W_peak"],
        power_s=power["power_s"],
        torque_s=power["torque_s"],
        approached=any(r.walls for r in meter.rows),
        controlled=bool(meter.rows[-1].tracking),
        events=dict(w.log.counts),
    )
    result["requests"] = {
        field: sum(bool(getattr(c, field)) for c in plan.commands)
        for field in ("jump", "brace", "climb", "attack")
    }
    if scoring is not s:
        result.update(
            eligible=False,
            excluded="open standing clearance diagnostic",
            measured=result.get("clearance", 0.0),
        )
    if plan.variant in PROBES:
        result["excluded"] = "driver probe " + plan.variant
    return result, dict(
        initial=initial,
        scene=plan.scene,
        frames=frames,
        timeline=w.log.timeline,
        dispatch=driver.history,
        power=power,
        trial=result,
    )


def summary(rows):
    eligible = [r for r in rows if r["eligible"]]
    n = len(eligible)
    k = sum(r["passed"] for r in eligible)
    return dict(
        eligible=n,
        excluded=len(rows) - n,
        successes=k,
        rate=k / max(1, n),
        ci95=interval(k, n),
        missing=sum("missing" in r for r in rows),
        measurements=[r.get("measured", 0.0) for r in eligible],
    )


def evaluate(
    s,
    models,
    out=None,
    split="final",
    skills=None,
    compact=False,
    deadline=None,
    policy_ids=None,
    cancelled=lambda: False,
):
    e = s["evaluation"]
    skills = skills or s["skills"]
    limit = min(monotonic() + e["timeout"], deadline or float("inf"))
    trials, plans = [], []
    for skill in skills:
        cases = CASES[skill]
        if compact:
            cases = cases[:1]
        for variant in cases:
            for i in range(e["trials"]):
                seed = e["seeds"][split] + i
                for delta in (
                    [0.0, e["perturb"]] if e["adverse"] and not compact and e["perturb"] else [0.0]
                ):
                    plan = scenario(
                        s,
                        skill,
                        variant,
                        seed,
                        local=bool((i // 4) % 2) if skill == "attack" else bool(i % 2),
                        perturb=delta,
                    )
                    plans.append(plan)
                    try:
                        if monotonic() >= limit or cancelled():
                            raise TimeoutError("evaluation budget")
                        result, _ = trial(s, models, plan)
                    except (FloatingPointError, TimeoutError) as exc:
                        result = dict(
                            skill=skill,
                            variant=variant,
                            scene=plan.scene,
                            seed=seed,
                            face=plan.face,
                            eligible=variant not in PROBES,
                            passed=False,
                            missing=str(exc),
                        )
                    if variant == "standing" and s["targets"]["launch"]["metric"] == "obstacle":
                        result["eligible"] = False
                        result["excluded"] = "open standing clearance diagnostic"
                    trials.append(result)
    groups = {k: summary([r for r in trials if r["skill"] == k]) for k in skills}
    strata = {}
    for row in trials:
        key = f'{row["skill"]}/{row["variant"]}/{row["scene"]}/face{row["face"]}'
        strata.setdefault(key, []).append(row)
    report = dict(
        split=split,
        targets=s["targets"],
        summary=groups,
        trials=trials,
        strata={k: summary(v) for k, v in strata.items()},
        passed=all(g["rate"] >= e["success"] and not g["missing"] for g in groups.values()),
        policies=policy_ids or {},
        limitations="Measured simulation only. Peaks are not minimum ratings.",
    )
    if out:
        m = manifest(World(s))
        save(out / "experiment.json", m)
        save(out / "report.json", report)
        eligible = sorted(
            [i for i, r in enumerate(trials) if r["eligible"] and "missing" not in r],
            key=lambda i: (trials[i]["passed"], trials[i]["measured"]),
        )
        failures = [i for i in eligible if not trials[i]["passed"]]
        if eligible:
            chosen = dict(best=eligible[-1], typical=eligible[len(eligible) // 2])
            if failures:
                chosen.update(failure=failures[0], near_miss=failures[-1])
            cache = {}
            for name, i in chosen.items():
                if i not in cache:
                    _, cache[i] = trial(s, models, plans[i], True)
                save(out / (name + ".json"), dict(cache[i], experiment=m, policies=policy_ids or {}))
    return report
