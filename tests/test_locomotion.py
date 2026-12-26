import pytest

pytest.importorskip("gymnasium")
import numpy as np
from gymnasium.utils.env_checker import check_env

from locomotion import Locomotion


def test_policy_inputs_and_inverted_episode():
    env = Locomotion()
    check_env(env, skip_render_check=True)
    command = [.15, -.1, .2]
    x, _ = env.reset(seed=17, options=dict(inverted=True, command=command))
    np.testing.assert_allclose(x[-3:], command)
    np.testing.assert_allclose(x[30:33], [0, 0, 1])
    action = np.linspace(-1, 1, 15, dtype=np.float32)
    x, reward, done, timeout, info = env.step(action)
    assert np.isfinite(reward) and not (done or timeout)
    np.testing.assert_allclose(x[-18:-3], action)
    assert info["force_nm"] <= 2.5


@pytest.mark.parametrize("stage", [1, 2, 3, 4, 5])
def test_seeded_rollouts_and_episode_timeout(stage):
    from locomotion import CONFIG

    cfg = {**CONFIG, "episode_steps": 6, "change_steps": 3, "push_step": 2}
    env = Locomotion(stage, cfg)
    histories = []
    for _ in range(2):
        obs, _ = env.reset(seed=82)
        history = [obs]
        for i in range(cfg["episode_steps"]):
            obs, reward, done, timeout, info = env.step(np.zeros(15))
            assert timeout == (i == 5)
            assert not done and np.isfinite(reward)
            assert env.observation_space.contains(obs)
            history.append(obs)
        histories.append(history)
    np.testing.assert_allclose(*histories)


def test_learned_component_is_repeatable_and_respects_original_slew():
    from locomotion import CONFIG

    # A single nonzero cosine coefficient on the first joint for +X only.
    weights = np.zeros((2, 31))
    weights[1, 15] = 2.
    env = Locomotion(config={**CONFIG, "coordination": weights.tolist()})
    for speed in [.16, -.16, 0., .16]:
        env.reset(options={"command": [speed, 0., 0.]})
        ctrl = env.robot.data.ctrl.copy()
        env.step(np.zeros(15))
        delta = env.robot.data.ctrl - ctrl
        assert delta[0] == pytest.approx(.05 if speed > 0 else 0.)
        assert not delta[1:].any()


@pytest.mark.parametrize("direction", [-1, 1])
def test_translation_prior_keeps_moving_in_the_last_two_seconds(direction):
    import json
    from pathlib import Path
    from locomotion import CONFIG, PERIOD

    asset = Path(__file__).parents[1] / "examples" / "translation.json"
    env = Locomotion(config={**CONFIG, "coordination": json.loads(asset.read_text())})
    speed = direction * CONFIG["speed_mps"][0]
    env.reset(options={"command": [speed, 0., 0.]})
    # Zero PPO correction isolates the learned component from further updates.
    history = [env.step(np.zeros(15))[4] for _ in range(CONFIG["episode_steps"])]
    for segment in (history, history[-round(2 / PERIOD):]):
        average = np.mean([step["velocity"] for step in segment], axis=0)
        assert np.linalg.norm(average[:2] - [speed, 0]) < CONFIG["translation_tolerance"]
        assert abs(average[2]) < CONFIG["yaw_tolerance"]
        assert np.mean([step["body"] for step in segment]) < .05
