"""CPU PPO. Immutable checkpoint directories, atomic best/latest pointers."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import signal
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .design import SKILLS, check, manifest, require_layout, save, resolve
from .evaluate import evaluate
from .driver import action_mask
from .learn import SkillEnv
from .leg_policy import SharedLegActor, leg_layout
from .preflight import assess
from .scenario import DRIVE_SCALES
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


class SkillPolicy(ActorCriticPolicy):
    """PPO learns from the likelihood of the actions the dispatcher used.

    The critic still sees the entire trajectory, including landings and
    coasting. A missed command gives the actor no gradient.
    """

    def __init__(self, *args, skill, legs=None, **kwargs):
        self.skill = skill
        self.legs = legs
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if self.legs is not None:
            # With an empty pi stack SB3 passes the normalized observation
            # directly to the actor. Keep its separate critic and noise model.
            self.action_net = SharedLegActor(**self.legs).to(self.device)
            self.optimizer = self.optimizer_class(
                self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
            )

    def likelihood(self, obs, actions):
        # The continuous policy uses independent Normal distributions. Mask
        # before summation so a spike strike trains only its selected limb.
        mask = action_mask(obs, self.skill, actions.shape[1])
        distribution = self.action_dist.distribution
        if not mask.any():
            return actions.new_zeros(len(obs)), actions.new_zeros(len(obs))
        return (
            (distribution.log_prob(actions) * mask).sum(dim=1),
            (distribution.entropy() * mask).sum(dim=1),
        )

    def forward(self, obs, deterministic=False):
        actions, values, _ = super().forward(obs, deterministic)
        log_prob, _ = self.likelihood(obs, actions)
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions):
        values, _, _ = super().evaluate_actions(obs, actions)
        return values, *self.likelihood(obs, actions)


def new_policy(s, env, k):
    t = s["training"]
    n = t["rollout"] * t["workers"]
    kwargs = dict(skill=k, log_std_init=-1.0)
    if k == "drive":
        kwargs.update(
            legs=leg_layout(World(s)),
            net_arch=dict(pi=[], vf=[64, 64]),
            full_std=False,
            log_std_init=-3.4,
        )
    return PPO(
        SkillPolicy,
        env,
        device="cpu",
        seed=t["seed"] + SKILLS.index(k),
        n_steps=t["rollout"],
        batch_size=min(n, 128) if n % 128 == 0 else n,
        n_epochs=t["epochs"],
        learning_rate=t["learning_rate"],
        gamma=0.985,
        # Correlate exploration across short stretches of a drive instead
        # of asking the motors to follow independent noise at 50 Hz.
        use_sde=k == "drive",
        sde_sample_freq=5 if k == "drive" else -1,
        target_kl=0.025,
        policy_kwargs=kwargs,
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
            shutil.copyfile(previous / file.name, file)
        ids[k] = digest(file)
    deps = meta["dependencies"]
    deps[skill] = {d: ids[d] for d in DEPENDENCIES[skill] if d in ids}
    save(tmp / "checkpoint.json", dict(base, **meta, policies=ids))
    tmp.rename(out / name)
    save(out / "latest.json", dict(path=name))
    return out / name


def mark_best(out, skill, path):
    for label in ("best", "best-" + skill):
        save(out / (label + ".json"), dict(path=path.name))


def counters(env):
    # DummyVecEnv returns the live Counters. A curve point must own a copy.
    parts = [dict(worker) for worker in env.get_attr("totals")]
    return dict(
        components=parts,
        dispatched_steps=sum(p["dispatched_steps"] for p in parts),
        control_steps=sum(p["control_steps"] for p in parts),
    )


def drive_stage(fraction, quality=0.0):
    # Promote early for coordinated validation progress. Reserve at least
    # half the skill budget for practice at the requested speed.
    if fraction >= 0.50 or quality >= 0.25:
        return 2
    if fraction >= 0.20 or quality >= 0.12:
        return 1
    return 0


def log_training(t, skill, steps, spent, env, stage):
    batch = t["workers"] * t["rollout"]
    interval = t["validation_interval"] * batch
    limit = min(t["per_skill"], spent + t["budget"] - steps) // batch * batch
    totals = counters(env)
    event = dict(
        training=skill,
        practice_scale=DRIVE_SCALES[stage] if skill == "drive" else None,
        steps=steps,
        skill_steps=spent,
        per_skill=t["per_skill"],
        dispatched_steps=totals["dispatched_steps"],
        control_steps=totals["control_steps"],
        next_validation=min(limit, (spent // interval + 1) * interval),
    )
    print(json.dumps(event), flush=True)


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
            # Carry a completed validation across interruption without
            # letting the unvalidated cancellation checkpoint displace it.
            state = progress.get(k, {})
            best_step = state.get("best_step")
            if best_step and k == old.get("skill"):
                source = previous.parent / f"step-{best_step:09d}"
                if source.exists():
                    saved = read(source / "checkpoint.json")
                    check(
                        saved["skill"] == k
                        and saved["ids"] == old["ids"]
                        and saved["dependencies"][k] == old["dependencies"][k],
                        "checkpoint.best",
                        "incompatible validation checkpoint",
                    )
                    group = saved["progress"]["validation"]
                    best[k] = (group["rate"], group["quality"])
                    shutil.copytree(source, out / source.name)
                    mark_best(out, k, source)
            attempts = state.get("attempts", 0)
            if spent[k] + batch > t["per_skill"] or state.get("passed") or attempts >= t["plateau"]:
                if k in best:
                    previous = checkpoint(out, "best-" + k)
                    frozen, _ = restore(previous, s)
                continue
            policy = frozen.pop(k, None)
            # Refuse to keep descendants whose foundation is being changed.
            for child, parents in list(deps.items()):
                if k in parents and child in frozen:
                    check(child in selected, "skills." + child, "retrain dependent or freeze " + k)
                    frozen.pop(child)
                    progress.pop(child, None)
                    spent[child] = 0
            stage = state.get("stage", 0)
            skill_budget = min(t["per_skill"], t["budget"] - steps + spent[k])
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
                last_log = None
                while steps + batch <= t["budget"] and spent[k] + batch <= t["per_skill"]:
                    if k == "drive" and drive_stage(spent[k] / skill_budget) > stage:
                        stage = drive_stage(spent[k] / skill_budget)
                        env.env_method("widen", stage)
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
                        if last_log is None or monotonic() - last_log >= 30:
                            last_log = monotonic()
                            log_training(t, k, steps, spent[k], env, stage)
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
                    score = (group["rate"], group["quality"])
                    complete = group["eligible"] > 0 and not group["missing"]
                    passed = False
                    practice_scale = DRIVE_SCALES[stage] if k == "drive" else None
                    if complete:
                        if k == "drive":
                            next_stage = min(
                                stage + 1, drive_stage(spent[k] / skill_budget, group["quality"])
                            )
                        else:
                            next_stage = int(
                                group["rate"] >= 0.5 * s["evaluation"]["success"]
                                or group["quality"] >= 0.15
                            )
                        if next_stage > stage:
                            stage = next_stage
                            env.env_method("widen", stage)
                    if report["passed"] and not cancelled:
                        report = evaluate(
                            s,
                            models,
                            split="validation",
                            skills=list(models),
                            deadline=deadline,
                            cancelled=lambda: cancelled,
                        )
                        passed = report["passed"]
                        complete = complete and not any(
                            g["missing"] for g in report["summary"].values()
                        )
                    improved = complete and (passed or k not in best or score > best[k])
                    if improved:
                        best[k] = score
                        best_step = steps
                        attempts = 0
                    elif complete:
                        attempts += 1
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
                        practice_scale=practice_scale,
                        best_rate=best[k][0] if k in best else 0.0,
                        best_quality=best[k][1] if k in best else None,
                        best_step=best_step,
                        target=s["targets"][k],
                        saturation_s=sum(r.get("power_s", 0) for r in report["trials"]),
                        torque_s=sum(r.get("torque_s", 0) for r in report["trials"]),
                        **counters(env),
                        status=(
                            reason
                            if stop or passed or boundary or attempts >= t["plateau"]
                            else "training"
                        ),
                    )
                    curve.append(row)
                    progress[k] = dict(
                        stage=stage, attempts=attempts, passed=passed, best_step=best_step
                    )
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
                        mark_best(out, k, previous)
                    save(out / "curve.json", curve)
                    print(json.dumps(row, allow_nan=False), flush=True)
                    if stop or passed or attempts >= t["plateau"]:
                        break
                frozen[k] = policy
                if not stop and k in best and best_step != steps:
                    # Keep latest for resuming. Freeze the validated weights
                    # (including their hashes) for every dependent skill.
                    previous = checkpoint(out, "best-" + k)
                    frozen, _ = restore(previous, s)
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
