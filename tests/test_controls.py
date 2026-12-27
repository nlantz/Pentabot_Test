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
