import numpy as np
import pytest

pytest.importorskip("gymnasium")
import glfw

from arena import Arena, select, verify
from simulate import Replay


@pytest.mark.parametrize("move", ["running", "single", "double", "corner", "triple"])
def test_live_launch_from_rest_runs_through_landing(move):
    arena = Arena()
    report = verify(arena, move)
    assert report["passed"], report
    assert report["approach_mps"] > .15
    assert report["error"] <= .08
    assert arena.replay()["period"] == pytest.approx(.004)


def test_request_chooses_nearby_walls_and_open_floor_direction():
    v = np.array([0., -.3, 0.])
    assert select([3., 1., 1., 3.], v, "double") == ("running", (3, 0))
    assert select([2., .45, 2., 3.], v, "corner") == ("single", (1, 2))
    assert select([.5, 2., 2., .7], v, "triple") == ("triple", (0, 3))


def test_practice_key_replays_without_changing_live_state():
    arena = Arena()
    arena.key(glfw.KEY_5, glfw.PRESS)
    while arena.busy:
        arena.step()
    assert arena.move == "triple" and arena.result["passed"]
    assert [c["wall"] for c in arena.result["contacts"]] == [0, 1, 0]
    pose = arena.robot.data.qpos.copy()
    replay = Replay(arena.replay(), arena.robot)
    assert replay.robot.cage == arena.robot.cage
    replay.step()
    assert not np.allclose(replay.robot.data.qpos, pose)
    np.testing.assert_array_equal(arena.robot.data.qpos, pose)


def test_live_steering_cancel_pause_and_disturbance():
    arena = Arena()
    arena.key(glfw.KEY_T, glfw.PRESS)
    arena.key(glfw.KEY_S, glfw.PRESS)
    for _ in range(10):
        arena.step()
    pose = arena.robot.data.qpos.copy()
    arena.key(glfw.KEY_J, glfw.PRESS)
    assert arena.move == "corner"
    np.testing.assert_array_equal(arena.robot.data.qpos, pose)
    arena.key(glfw.KEY_SPACE, glfw.PRESS)
    arena.step()
    np.testing.assert_array_equal(arena.robot.data.qpos, pose)
    arena.key(glfw.KEY_SPACE, glfw.PRESS)
    arena.key(glfw.KEY_X, glfw.PRESS)
    assert not arena.busy and not arena.held and arena.replay() is None
    arena.key(glfw.KEY_2, glfw.PRESS)
    arena.key(glfw.KEY_P, glfw.PRESS)
    while arena.busy:
        arena.step()
    assert not arena.result.get("passed", False)


@pytest.mark.parametrize("profile", ["stock", "agile"])
def test_profile_specific_single_wall_weights(profile):
    assert verify(Arena(profile), "single")["passed"]
