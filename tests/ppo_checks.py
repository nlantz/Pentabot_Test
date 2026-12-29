import numpy as np
import pytest
from workbench.design import load, resolve
from workbench.train import train, restore
from workbench.scenario import scenario
from workbench.evaluate import trial


def tiny(name="quad"):
    s = load("examples/workbench/" + name + ".json")
    s["training"].update(rollout=4, budget=8, per_skill=8, epochs=1)
    s["evaluation"].update(duration=0.12, trials=1, adverse=False)
    s["skills"] = ["drive"]
    s["targets"]["drive"]["speed"] = 100.0
    return resolve(s)


@pytest.mark.parametrize("name", ["quad", "mixed"])
def test_update_and_resume(tmp_path, name):
    s = tiny(name)
    a = train(s, tmp_path / "first", override=True, interrupt_after=4)
    assert a["stop"] == "cancelled"
    models, m = restore(tmp_path / "first", s)
    assert models["drive"]._n_updates and models["drive"].policy.optimizer.state
    plan = scenario(s, "drive", "run", 198)
    assert trial(s, models, plan, True) == trial(s, restore(tmp_path / "first", s)[0], plan, True)
    b = train(s, tmp_path / "next", resume=tmp_path / "first", override=True)
    assert b["steps"] == 8 and b["stop"] == "budget"
    s["robot"]["leg"]["stations"][0]["axes"][0]["actuator"] = "agile"
    with pytest.raises(ValueError, match="incompatible"):
        restore(tmp_path / "first", s)


def test_frozen_skill_and_stale_dependency(tmp_path):
    from workbench.design import save
    from workbench.train import read, checkpoint

    s = tiny()
    train(s, tmp_path / "drive", override=True)
    old = restore(tmp_path / "drive", s)[1]
    s["skills"] = ["launch"]
    train(s, tmp_path / "launch", resume=tmp_path / "drive", override=True)
    m, meta = restore(tmp_path / "launch", s)
    assert set(m) == {"drive", "launch"}
    assert old["policies"]["drive"] == meta["policies"]["drive"]
    file = checkpoint(tmp_path / "launch") / "checkpoint.json"
    raw = read(file)
    raw["dependencies"]["launch"]["drive"] = "missing"
    save(file, raw)
    with pytest.raises(ValueError, match="stale"):
        restore(tmp_path / "launch", s)


def test_reward_exploits():
    from workbench.learn import rewards
    from workbench.metrics import Sample
    from workbench.driver import Controller
    from workbench.world import World

    s = load()
    w = World(s)
    d = Controller(w, ["drive"])

    def score(**kwargs):
        return sum(rewards(s, "drive", [Sample(0, requested=1, **kwargs)], w, d).values())

    baseline = score(floor=True, forward=1)
    assert all(
        other < baseline
        for other in [
            score(floor=True),
            score(floor=True, drag=True, forward=1),
            score(forward=1),
            score(floor=True, forward=1, bad=True),
        ]
    )
    assert rewards(s, "launch", [Sample(0, low=1)], w, d)["progress"] == 0.0


def test_observations_and_policy_match_all_paths(tmp_path):
    from workbench.learn import SkillEnv
    from workbench.play import Round

    s = tiny()
    train(s, tmp_path / "demo", override=True)
    models, meta = restore(tmp_path / "demo", s)
    env = SkillEnv(s, "drive")
    obs, _ = env.reset(seed=51)
    game = Round(s, models, env.plan.scene)
    game.world = env.plan.start(s)
    _, recorded = trial(s, models, env.plan, True)
    for cmd, frame in zip(env.plan.commands, recorded["frames"]):
        action = models["drive"].predict(obs, deterministic=True)[0]
        obs, *_ = env.step(action)
        game.tick(cmd)
        np.testing.assert_allclose(action, frame["action"], atol=1e-7)
        np.testing.assert_allclose(game.frames[-1]["action"], frame["action"], atol=1e-7)
        np.testing.assert_allclose(game.world.data.qpos, env.world.data.qpos, atol=1e-7)


def test_inactive_commands_and_unused_strike_joints_have_no_actor_gradient():
    import torch
    from workbench.driver import Controller, Command
    from workbench.learn import SkillEnv
    from workbench.train import new_policy
    from workbench.world import World

    s = tiny("mixed")
    w = World(s)
    d = Controller(w, {"drive", "launch", "attack"})
    policy = new_policy(s, SkillEnv(s, "attack"), "attack").policy
    neutral = d.request(Command(0), w.sensors)
    strike = d.request(Command(0.02, aim=(1, 0), attack=True), w.sensors)
    obs = torch.tensor(np.stack([neutral, strike]))
    with torch.no_grad():
        actions, _, collected = policy(obs)
    values, likelihood, entropy = policy.evaluate_actions(obs, actions)
    torch.testing.assert_close(collected, likelihood)
    assert collected[0] == entropy[0] == 0 and values.requires_grad
    likelihood.sum().backward()
    np.testing.assert_array_equal(policy.action_net.bias.grad.numpy() != 0, d.limb)
    policy.zero_grad()
    values, likelihood, entropy = policy.evaluate_actions(obs[:1], actions[:1])
    assert values.requires_grad and not likelihood.requires_grad and not entropy.requires_grad


def test_shaping_requires_real_commanded_opportunities():
    from workbench.driver import Controller
    from workbench.learn import rewards
    from workbench.metrics import Sample
    from workbench.world import World

    w = World(load())
    d = Controller(w, {"drive", "launch", "wall", "climb"})

    def score(skill, *rows):
        d.active = d.held = skill
        return rewards(w.spec, skill, list(rows), w, d)

    half = Sample(0, floor=True, requested=0.5, forward=0.5)
    fast = Sample(0, floor=True, requested=0.5, forward=1)
    assert sum(score("drive", half).values()) > sum(score("drive", fast).values())
    assert score("launch", Sample(0, low=1, com=1))["progress"] == 0
    assert score("launch", Sample(0, low=0.2, com=0.2, takeoff_com=0.1))["progress"] > 0
    contact = (15.0, 0.01, 0.02, 0.5)
    wall = Sample(0, push=True, walls={"wall0": contact})
    assert score("wall", wall)["progress"] > 0
    wall.floor = True
    assert score("wall", wall)["progress"] == 0
    wall.floor = False
    wall.walls["wall0"] = (15.0, 0.01, -0.01, 0.5)
    assert score("wall", wall)["progress"] == 0
    rows = [
        Sample(i * 0.001, hold="climb", com=0.1 * i, walls={"wall0": contact, "wall2": contact})
        for i in range(2)
    ]
    same_axis = score("climb", *rows)["progress"]
    for row in rows:
        row.walls["wall1"] = row.walls.pop("wall2")
    rising = score("climb", *rows)["progress"]
    rows[1].com = rows[0].com
    assert rising > score("climb", *rows)["progress"] > same_axis


def test_best_before_passing_is_frozen_and_curve_counts_are_snapshots(tmp_path, monkeypatch):
    from workbench.train import read, checkpoint

    s = tiny()
    s["skills"] = ["drive", "launch"]
    s["training"].update(budget=16, validation_interval=1)
    scores = iter([0.12, 0.04, 0.0, 0.1])

    def validate(*args, skills, **kwargs):
        group = dict(eligible=1, missing=0, rate=0.0, quality=next(scores), measurements=[0])
        return dict(summary={skills[0]: group}, trials=[], passed=False)

    monkeypatch.setattr("workbench.train.evaluate", validate)
    out = tmp_path / "combo"
    train(s, out, override=True)
    curve = read(out / "curve.json")
    assert [r["components"][0]["control_steps"] for r in curve] == [4, 8, 4, 8]
    assert [r["best_step"] for r in curve] == [4, 4, 12, 16]
    first = read(checkpoint(out, "best-drive") / "checkpoint.json")
    last = restore(out, s)[1]
    assert first["steps"] == 4 and last["steps"] == 16
    assert last["dependencies"]["launch"]["drive"] == first["policies"]["drive"]


def test_interrupted_validation_does_not_replace_prior_best(tmp_path):
    from workbench.train import read, checkpoint

    s = tiny()
    s["training"].update(per_skill=12, budget=12, validation_interval=1)
    path = tmp_path / "interrupted"
    train(s, path, interrupt_after=8, override=True)
    assert read(checkpoint(path, "best") / "checkpoint.json")["steps"] == 4
    more = tmp_path / "more"
    train(s, more, resume=path, override=True)
    assert read(checkpoint(more) / "checkpoint.json")["steps"] == 12
    assert read(checkpoint(more, "best") / "checkpoint.json")["steps"] in (4, 12)


def test_shared_actor_exchanges_legs_and_trains_one_decoder():
    import torch
    from workbench.learn import SkillEnv
    from workbench.train import new_policy
    from workbench.leg_policy import SharedLegActor

    s = tiny("mixed")
    env = SkillEnv(s, "drive")
    model = new_policy(s, env, "drive")
    actor = model.policy.action_net
    assert isinstance(actor, SharedLegActor)
    # With a neutral stick all legs have identical intent. Moving only one
    # leg's history must permute the corresponding outputs.
    obs = torch.zeros((2, *env.observation_space.shape))
    obs[0, -15] = obs[1, -12] = 0.6
    result = actor(obs).reshape(2, 5, 3)
    torch.testing.assert_close(result[0], result[1, [1, 0, 2, 3, 4]])
    assert not torch.equal(result[0, 0], result[0, 1])
    before = actor.decoder[-2].weight.detach().clone()
    model.learn(8)
    assert not torch.equal(before, actor.decoder[-2].weight)


def test_leg_actor_handles_unequal_widths_and_reordered_channels():
    from copy import deepcopy
    from workbench.learn import SkillEnv
    from workbench.train import new_policy
    from workbench.sensors import preset

    s = tiny("mixed")
    stations = deepcopy(s["robot"]["leg"]["stations"])
    knee = stations[-1]["axes"][0]
    stations[-1]["axes"].append(dict(knee, id="roll", axis=[1, 0, 0], neutral=0))
    s["robot"]["overrides"]["L2"] = {"stations": stations}
    s["sensing"]["channels"] = preset("instrumented")[::-1]
    env = SkillEnv(resolve(s), "drive")
    model = new_policy(s, env, "drive")
    obs, _ = env.reset(seed=23)
    action, _ = model.predict(obs, deterministic=True)
    assert action.shape == (16,) and np.isfinite(action).all()
    assert model.policy.action_net.mask.sum(1).tolist() == [3, 4, 3, 3, 3]
    env.step(action)


def test_drive_practice_ramps_speed_without_changing_validation():
    from workbench.learn import SkillEnv
    from workbench.train import drive_stage
    from workbench.scenario import DRIVE_SCALES

    s = tiny()
    env = SkillEnv(s, "drive")
    for fraction, expected in ((0, 0), (0.25, 1), (0.55, 2)):
        stage = drive_stage(fraction)
        assert stage == expected
        env.widen(stage)
        env.reset(seed=13)
        assert 0 < np.linalg.norm(env.plan.commands[0].move) <= DRIVE_SCALES[stage] + 1e-8
        check = scenario(s, "drive", "run", env.plan.seed)
        assert np.linalg.norm(check.commands[0].move) == pytest.approx(1)
    assert drive_stage(0.1, 0.15) == 1
    assert s["targets"]["drive"]["speed"] == 100
