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
