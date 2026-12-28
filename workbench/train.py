"""CPU PPO. Immutable checkpoint directories, atomic best/latest pointers."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import signal
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .design import SKILLS, check, manifest, require_layout, save, resolve
from .evaluate import evaluate
from .learn import SkillEnv
from .preflight import assess
from .world import World

torch.set_num_threads(1)
DEPENDENCIES = {
    "drive": [],
    "launch": ["drive"],
    "wall": ["drive", "launch"],
    "brace": ["drive", "launch"],
    "climb": ["drive", "launch", "brace"],
    "attack": ["drive", "launch"],
}


def read(path):
    return json.loads(Path(path).read_text())


def checkpoint(path, choice="latest"):
    path = Path(path)
    if (path / "checkpoint.json").exists():
        return path
    return path / read(path / (choice + ".json"))["path"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(path, s, *, transfer=False, choice="latest"):
    path = checkpoint(path, choice)
    meta = read(path / "checkpoint.json")
    current = manifest(World(s))
    meta["compatibility"] = require_layout(meta, current, transfer=transfer)
    check(
        meta["ids"] == manifest(World(resolve(meta["resolved"])))["ids"],
        "checkpoint",
        "corrupt manifest",
    )
    models = {}
    for k, id in meta["policies"].items():
        check(k in SKILLS and digest(path / (k + ".zip")) == id, "checkpoint." + k, "weight mismatch")
        for dep, expected in meta["dependencies"][k].items():
            check(meta["policies"].get(dep) == expected, "checkpoint." + k, "stale " + dep)
        models[k] = PPO.load(path / (k + ".zip"), device="cpu")
    return models, meta


def workers(s, k, frozen, stage=0):
    n = s["training"]["workers"]

    def make():
        if n > 1:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        return SkillEnv(s, k, frozen, stage)

    return DummyVecEnv([make]) if n == 1 else SubprocVecEnv([make] * n, start_method="fork")


def new_policy(s, env, k):
    t = s["training"]
    n = t["rollout"] * t["workers"]
    return PPO(
        "MlpPolicy",
        env,
        device="cpu",
        seed=t["seed"] + SKILLS.index(k),
        n_steps=t["rollout"],
        batch_size=min(n, 128) if n % 128 == 0 else n,
        n_epochs=t["epochs"],
        learning_rate=t["learning_rate"],
        gamma=0.985,
        policy_kwargs=dict(log_std_init=-1.0),
    )


def benchmark(s, steps=12):
    result = {}
    for n in (1, 2, 4):
        spec = dict(s, training=dict(s["training"], workers=n))
        env = workers(spec, "drive", {})
        try:
            env.seed(s["training"]["seed"])
            env.reset()
            start = monotonic()
            for _ in range(steps):
                env.step(np.zeros((n, *env.action_space.shape)))
            result[n] = n * steps / (monotonic() - start)
        finally:
            env.close()
    return result


def write_checkpoint(out, base, models, meta, skill, policy, previous):
    name = f'step-{meta["steps"]:09d}'
    tmp = out / ("." + name)
    tmp.mkdir()
    ids = {}
    for k, model in models.items():
        file = tmp / (k + ".zip")
        if k == skill:
            policy.save(file)
        else:
            # Preserve identity of frozen policies including optimizer state.
            import shutil

            shutil.copyfile(previous / file.name, file)
        ids[k] = digest(file)
    deps = meta["dependencies"]
    deps[skill] = {d: ids[d] for d in DEPENDENCIES[skill] if d in ids}
    save(tmp / "checkpoint.json", dict(base, **meta, policies=ids))
    tmp.rename(out / name)
    save(out / "latest.json", dict(path=name))
    return out / name


def train(s, out, *, override=False, resume=None, transfer=False, interrupt_after=None):
    w = World(s)
    base = manifest(w)
    notes = assess(w)
    check(
        override or not any(n["level"] != "unknown" for n in notes),
        "preflight",
        "review validate output, then use --train-anyway to acknowledge warnings",
    )
    t = s["training"]
    batch = t["workers"] * t["rollout"]
    check(min(t["per_skill"], t["budget"]) >= batch, "training.budget", "need a complete PPO batch")
    frozen, old = restore(resume, s, transfer=transfer) if resume else ({}, {})
    previous = checkpoint(resume) if resume else None
    exact = old.get("compatibility") == "compatible" and not transfer
    spent = Counter(old.get("spent", {}) if exact else {})
    steps = sum(spent.values())
    check(not transfer or resume, "--transfer", "supply --resume")
    selected = [k for k in SKILLS if k in s["skills"]]
    for k in selected:
        if k == "wall":
            check(
                "launch" in selected or "launch" in frozen,
                "skills.wall",
                "include launch or supply checkpoint",
            )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    base.update(
        preflight=notes,
        override=override,
        prior=str(previous) if previous else None,
        continuation="new" if not resume else "transfer" if transfer else "rollout boundary restart",
        seeds=dict(training=t["seed"], **s["evaluation"]["seeds"]),
    )
    save(out / "experiment.json", base)
    start = monotonic()
    deadline = start + t["seconds"]
    cancelled = False

    def interrupt(*args):
        nonlocal cancelled
        cancelled = True

    prior = signal.signal(signal.SIGINT, interrupt)
    curve = []
    reason = "budget"
    deps = old.get("dependencies", {})
    stop = False
    best = {}
    progress = old.get("curriculum", {}) if exact else {}
    try:
        for k in selected:
            if stop or steps + batch > t["budget"]:
                break
            if spent[k] + batch > t["per_skill"] or progress.get(k, {}).get("passed"):
                continue
            policy = frozen.pop(k, None)
            # Refuse to keep descendants whose foundation is being changed.
            for child, parents in list(deps.items()):
                if k in parents and child in frozen:
                    check(child in selected, "skills." + child, "retrain dependent or freeze " + k)
                    frozen.pop(child)
                    spent[child] = 0
            stage = progress.get(k, {}).get("stage", 0)
            env = workers(s, k, frozen, stage)
            try:
                if policy is None or transfer or old.get("compatibility") == "restart":
                    initial = policy
                    policy = new_policy(s, env, k)
                    if initial:
                        policy.policy.load_state_dict(initial.policy.state_dict())
                else:
                    policy.set_env(env)
                policy.set_random_seed(t["seed"] + steps + SKILLS.index(k))
                attempts = progress.get(k, {}).get("attempts", 0)
                while steps + batch <= t["budget"] and spent[k] + batch <= t["per_skill"]:
                    policy.learn(batch, reset_num_timesteps=False)
                    steps += batch
                    spent[k] += batch
                    if interrupt_after and steps >= interrupt_after:
                        cancelled = True
                    models = dict(frozen, **{k: policy})
                    boundary = steps + batch > t["budget"] or spent[k] + batch > t["per_skill"]
                    if not (
                        cancelled
                        or boundary
                        or monotonic() >= deadline
                        or (spent[k] // batch) % t["validation_interval"] == 0
                    ):
                        continue
                    training_s = monotonic() - start
                    report = evaluate(
                        s,
                        models,
                        split="validation",
                        skills=[k],
                        compact=True,
                        deadline=deadline,
                        cancelled=lambda: cancelled,
                    )
                    group = report["summary"][k]
                    score = (group["rate"], np.mean(group["measurements"]))
                    improved = k not in best or score > best[k]
                    if improved:
                        best[k] = score
                    attempts = 0 if improved else attempts + 1
                    passed = False
                    if group["rate"] >= 0.5 * s["evaluation"]["success"] and not stage:
                        stage = 1
                        env.env_method("widen")
                    if report["passed"] and not cancelled:
                        env.env_method("widen")
                        report = evaluate(
                            s,
                            models,
                            split="validation",
                            skills=list(models),
                            deadline=deadline,
                            cancelled=lambda: cancelled,
                        )
                        passed = report["passed"]
                    reason = (
                        "cancelled"
                        if cancelled
                        else (
                            "time budget"
                            if monotonic() >= deadline
                            else (
                                "target met"
                                if passed
                                else "plateau" if attempts >= t["plateau"] else "budget"
                            )
                        )
                    )
                    stop = cancelled or monotonic() >= deadline
                    row = dict(
                        skill=k,
                        steps=steps,
                        updates=policy._n_updates,
                        elapsed_s=monotonic() - start,
                        steps_s=(steps - sum(old.get("spent", {}).values()) if exact else steps)
                        / max(0.001, training_s),
                        validation=group,
                        best_rate=best[k][0],
                        target=s["targets"][k],
                        saturation_s=sum(r.get("power_s", 0) for r in report["trials"]),
                        torque_s=sum(r.get("torque_s", 0) for r in report["trials"]),
                        components=env.get_attr("totals"),
                        status=(
                            reason
                            if stop or passed or boundary or attempts >= t["plateau"]
                            else "training"
                        ),
                    )
                    curve.append(row)
                    progress[k] = dict(stage=stage, attempts=attempts, passed=passed)
                    meta = dict(
                        curriculum=progress,
                        steps=steps,
                        spent=spent,
                        skill=k,
                        dependencies=deps,
                        validation=report,
                        attempts=attempts,
                        progress=row,
                    )
                    previous = write_checkpoint(out, base, models, meta, k, policy, previous)
                    if improved:
                        for label in ("best", "best-" + k):
                            save(out / (label + ".json"), dict(path=previous.name))
                    save(out / "curve.json", curve)
                    print(json.dumps(row, allow_nan=False), flush=True)
                    if stop or passed or attempts >= t["plateau"]:
                        break
                frozen[k] = policy
            finally:
                env.close()
    except FloatingPointError as exc:
        reason = "numerical fault"
        save(out / "fault.json", dict(error=str(exc)))
    finally:
        signal.signal(signal.SIGINT, prior)
    if not curve and reason != "numerical fault":
        raise ValueError(
            "training.budget: no remaining batch, increase budget or select a missing skill"
        )
    if reason == "target met" and not set(selected) <= set(frozen):
        reason = "budget"
    result = dict(
        stop=reason,
        steps=steps,
        elapsed_s=monotonic() - start,
        spent=spent,
        skills=list(frozen),
        best_rates={k: v[0] for k, v in best.items()},
    )
    save(out / "result.json", result)
    print(json.dumps(result), flush=True)
    return result


def paired(s, path, out, baselines=False, previous=None, choice="latest", split="final"):
    """All comparisons consume the same scenario list and held-out seeds."""
    models, m = restore(path, s, choice=choice)
    result = evaluate(s, models, out, split, policy_ids=m["policies"])
    if baselines:
        evaluate(s, {}, out / "idle", split)
        fresh = {k: new_policy(s, SkillEnv(s, k), k) for k in models}
        evaluate(s, fresh, out / "untrained", split)
    if previous:
        prior, meta = restore(previous, s)
        evaluate(s, prior, out / "previous", split, policy_ids=meta["policies"])
    return result
