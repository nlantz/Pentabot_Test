"""Bounded owner handoff. Never consumes the serious recipe."""

from pathlib import Path
from time import monotonic
import platform
import signal

from .compare import comparison, evidence
from .contact import SPINNERS
from .design import ROOT, check, load, recipe, save
from .play import Round, scripted, verify
from .sensors import preset
from .train import paired, restore, train


def smoke(out):
    start = monotonic()

    def timeout(*args):
        raise SystemExit("180 second smoke guard expired")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(180)
    try:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        reference = recipe(load(), "smoke", ["drive"])
        reference["sensing"]["channels"] = preset("minimal")
        reference["targets"]["drive"]["speed"] = 100.0
        reference["training"].update(rollout=8)
        mixed = recipe(load(ROOT / "examples/workbench/mixed.json"), "smoke")
        stats = {}
        for key, s in [
            ("reference", reference),
            ("limited", dict(reference, power=dict(reference["power"], watts=6))),
            ("mixed", mixed),
        ]:
            path = out / key
            save(out / (key + ".json"), s)
            prior = None
            if key != "mixed":
                prior = out / ("interrupted" if key == "reference" else "limited-interrupted")
                a = train(s, prior, override=True, interrupt_after=8)
                check(a["stop"] == "cancelled", "interrupt")
            result = train(s, path, override=True, resume=prior)
            models, meta = restore(path, s)
            check(
                set(models) == set(s["skills"])
                and all(p._n_updates and p.policy.optimizer.state for p in models.values()),
                key,
                "missing PPO update",
            )
            report = paired(s, path, path / "final", previous=prior, baselines=key == "reference")
            check(not report["passed"], key, "unexpected pass, inspect gates")
            stats[key] = dict(result=result, summary=report["summary"])
            if key == "mixed":
                requests = {(r["skill"], r["variant"]): r["requests"] for r in report["trials"]}
                check(
                    requests["wall", "second"]["jump"] == 2
                    and requests["wall", "no_press"]["jump"] == 1,
                    "smoke.wall",
                    "incomplete driver commands",
                )
                for k in ("brace", "climb"):
                    check(requests[k, "corner"][k] > 0, k, "no hold")
                check(
                    requests["attack", "air"]["jump"] == requests["attack", "air"]["attack"] == 1,
                    "smoke.attack",
                    "missing aerial command",
                )
                check(
                    requests["attack", "ground"]["attack"] == 1
                    and not requests["attack", "absent"]["attack"],
                    "smoke.attack",
                    "missing attack or probe",
                )
                stats[key]["requests"] = {f"{k}-{v}": r for (k, v), r in requests.items()}
            for label, g in report["summary"].items():
                check(g["eligible"] > 0 and not g["missing"], label, "incomplete smoke evidence")
            save(path / "candidate.json", evidence(path))
        diff = comparison(out / "reference", out / "limited")
        check(diff["matched_conditions"] and list(diff["changes"]) == ["power.watts"], "matched pair")
        save(out / "comparison.json", diff)
        stats["rounds"] = {}
        for scene in ("empty", "target", *SPINNERS):
            game = Round(mixed, models, scene, 42, 0.4, meta["policies"])
            replay = out / (scene + ".json")
            stats["rounds"][scene] = scripted(game, replay)
            verify(replay, out / "mixed")
        stats.update(
            elapsed_s=monotonic() - start,
            machine=platform.platform(),
            training_steps=sum(stats[k]["result"]["steps"] for k in ("reference", "limited", "mixed")),
        )
        save(out / "smoke.json", stats)
        print(
            "Verified software workflow in", round(stats["elapsed_s"], 1), "s. See", out / "smoke.json"
        )
    finally:
        signal.alarm(0)
