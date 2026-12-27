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


def test_powered_triple_impulses_exceed_coasting_from_each_first_contact(monkeypatch):
    import copy
    from physics import Robot
    from wall_skill import FlightLog

    arena = Arena()
    impacts = {}
    sample = FlightLog.sample

    def capture(log):
        if log is getattr(arena, "log", None) and arena.robot.wall_contacts():
            impacts[log.ticks] = copy.copy(arena.robot.data)
        sample(log)

    monkeypatch.setattr(FlightLog, "sample", capture)
    result = verify(arena, "triple")
    assert result["passed"]
    # The saved state is one physics step past initial contact. Include the
    # common first millisecond, then remove drive only in the comparison.
    passive = Robot(servo=arena.robot.servo, cage=arena.robot.cage)
    passive.model.actuator_forcerange[:] = 0.
    for contact in result["contacts"]:
        wall = contact["wall"]
        t = result["takeoff_ms"] + contact["first_ms"]
        passive.data = impacts[t]
        log = FlightLog(passive)
        passive.step(contact["last_ms"] - contact["first_ms"], sample=log.sample)
        coast = arena.log.impulse[t, wall] + log.impulse[:, wall].sum()
        assert contact["impulse_ns"] > coast + .1


def test_explicit_practice_move_overrides_context_in_a_narrow_cage():
    from physics import Cage
    arena = Arena(cage=Cage(depth=1.75))
    arena.key(glfw.KEY_1, glfw.PRESS)
    assert arena.move == "running"
    arena.key(glfw.KEY_2, glfw.PRESS)
    assert arena.move == "single"
    arena.key(glfw.KEY_X, glfw.PRESS)
    arena.key(glfw.KEY_J, glfw.PRESS)
    assert arena.move == "double"


@pytest.mark.parametrize("move,minimum", [
    ("running", .95), ("single", .82), ("double", .70), ("corner", .81), ("triple", .39),
])
def test_boost_jumps_clear_previous_heights_and_recover(move, minimum):
    report = verify(Arena("boost"), move)
    assert report["passed"], report
    assert report["peak_m"] > minimum


def test_steering_weights_only_affect_manual_driving():
    arena = Arena()
    assert not np.array_equal(arena.drive.weights, arena.controller.directional.weights)
    arena.key(glfw.KEY_A, glfw.PRESS)
    start = arena.robot.data.qpos[1]
    for _ in range(30):
        arena.step()
    assert arena.robot.data.qpos[1] > start + .10
    arena.key(glfw.KEY_A, glfw.RELEASE)
    for _ in range(25):
        arena.step()
    assert np.linalg.norm(arena.robot.data.qvel[:3]) < .02
