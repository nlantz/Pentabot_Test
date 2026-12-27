from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
import glfw

from simulate import Pilot

WALKING = Path(__file__).parents[1] / "examples" / "walking"


def test_hold_to_drive_release_to_stop():
    pilot = Pilot(WALKING)
    env = pilot.controller.env
    pilot.step()
    assert not env.command.any()
    pilot.key(glfw.KEY_A, glfw.PRESS)
    for _ in range(50):
        pilot.step()
    np.testing.assert_allclose(env.command, [0., .30, 0.])
    assert env.robot.data.qpos[1] > .20
    pilot.key(glfw.KEY_A, glfw.RELEASE)
    for _ in range(25):
        pilot.step()
    assert not env.command.any()
    assert np.linalg.norm(env.robot.data.qvel[:3]) < .01


def test_pause_stop_and_reset_do_not_rearm_held_movement():
    pilot = Pilot(WALKING)
    for key in (glfw.KEY_S, glfw.KEY_D, glfw.KEY_E):
        pilot.key(key, glfw.PRESS)
    pilot.step()
    env = pilot.controller.env
    assert np.linalg.norm(env.command[:2]) == pytest.approx(.30)
    assert env.command[2] == pytest.approx(-.7)
    pilot.key(glfw.KEY_SPACE, glfw.PRESS)
    pilot.key(glfw.KEY_SPACE, glfw.REPEAT)
    pilot.step()
    assert env.steps == 1
    pilot.key(glfw.KEY_X, glfw.PRESS)
    pilot.key(glfw.KEY_SPACE, glfw.PRESS)
    pilot.key(glfw.KEY_W, glfw.REPEAT)
    pilot.step()
    assert not env.command.any()
    pilot.key(glfw.KEY_I, glfw.PRESS)
    assert env.steps == 0 and env.observe()[32] > .9
    pilot.key(glfw.KEY_R, glfw.PRESS)
    assert env.observe()[32] < -.9


def test_jump_command_brakes_and_emergency_stop_cancels(tmp_path):
    import json
    from shutil import copyfile
    copyfile(WALKING / "run.json", tmp_path / "run.json")
    (tmp_path / "jump.json").write_text(json.dumps(dict(weights=[[0, 0]]*8)))
    pilot = Pilot(tmp_path)
    pilot.key(glfw.KEY_W, glfw.PRESS)
    for _ in range(40):
        pilot.step()
    pilot.key(glfw.KEY_J, glfw.PRESS)
    pilot.step()
    assert not pilot.controller.env.command.any()
    assert "Stopping" in pilot.text()
    pilot.key(glfw.KEY_X, glfw.PRESS)
    for _ in range(35):
        pilot.step()
    assert "Cancelled" in pilot.text()
    assert not pilot.controller.env.command.any()


def test_jump_replay_shows_measurements_and_respects_pause(tmp_path):
    from simulate import Replay

    path = tmp_path / "flight.npz"
    pose = Pilot(WALKING).robot.data.qpos
    np.savez(path, qpos=[pose, pose], commands=np.zeros((2, 3)), period=.004,
             stats=[[.01, .02, .005, .1, .001, .02], [.0, .02, .005, .12, .002, .02]])
    replay = Replay(path)
    replay.step()
    assert "100 ms" in replay.text() and "20.0 mm" in replay.text()
    replay.key(glfw.KEY_L, glfw.PRESS)
    replay.key(glfw.KEY_SPACE, glfw.PRESS)
    replay.step()
    assert replay.slow and replay.frame == 0
    assert replay.period == pytest.approx(.004)


@pytest.mark.parametrize("inverted", [False, True])
def test_bundled_walker_jumps_from_motion_and_resumes(inverted):
    pilot = Pilot(WALKING)
    pilot.reset(inverted)
    pilot.key(glfw.KEY_W, glfw.PRESS)
    for _ in range(100):
        pilot.step()
    pilot.key(glfw.KEY_J, glfw.PRESS)
    assert pilot.jump is not None
    for _ in range(160):
        pilot.step()
        if not pilot.jump.busy:
            break
        assert not pilot.controller.env.command.any()
    result = pilot.jump.result()
    assert result["passed"]
    assert result["clearance_m"] >= .010
    assert result["airtime_s"] >= .050
    assert result["recovery_s"] <= 1.
    assert result["landing_m"] < .05
    trace = pilot.jump.replay()
    assert trace is not None and len(trace["qpos"]) > 100
    assert trace["stats"][:, 0].max() > .01
    start = pilot.robot.data.qpos[0]
    for _ in range(50):
        pilot.step()
    assert pilot.robot.data.qpos[0] - start > .2
    assert pilot.jump.result() == result


def test_saved_replay_measurements_match_rendered_poses():
    from simulate import Replay
    pilot = Pilot(WALKING)
    pilot.key(glfw.KEY_J, glfw.PRESS)
    while pilot.jump.busy:
        pilot.step()
    replay = Replay(pilot.jump.replay())
    for i in range(len(replay.frames)):
        replay.step()
        assert max(replay.robot.clearance(), 0.) == pytest.approx(replay.stats[i, 0], abs=1e-8)


def test_timed_out_jump_does_not_restart_held_movement():
    pilot = Pilot(WALKING)
    pilot.key(glfw.KEY_W, glfw.PRESS)
    for _ in range(50):
        pilot.step()
    pilot.key(glfw.KEY_J, glfw.PRESS)
    for i in range(200):
        if pilot.jump.phase == "Settling" and i % 10 == 0:
            pilot.key(glfw.KEY_P, glfw.PRESS)
        pilot.step()
        if not pilot.jump.busy:
            break
    pilot.step()
    assert "Timeout" in pilot.text()
    assert not pilot.controller.env.command.any()
