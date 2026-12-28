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
