import numpy as np
import pytest

from pentabot import Angles, Design, RESET
from physics import Robot


@pytest.mark.parametrize("angles", [
    RESET, (Angles(),) * 5,
    (Angles(37, 45, -55), Angles(-60, -80, 75), *RESET[2:]),
])
@pytest.mark.parametrize("design", [Design(), Design(upper_length=180, shoulder_offset=12)])
def test_floating_mechanism_matches_cad(design, angles):
    robot = Robot(design)
    robot.reset(angles)
    cad = design.pose(angles)
    m, d = robot.model, robot.data
    assert m.nv == 21 and m.nu == 15
    assert m.body_mass.sum() == pytest.approx(cad.mass)
    for i, leg in enumerate(cad.legs, 1):
        for joint, expected in [("yaw", leg.upper.start), ("pitch", leg.upper.start),
                                ("knee", leg.lower.start)]:
            world = d.joint(f"L{i} {joint}").xanchor
            np.testing.assert_allclose(world - d.qpos[:3], np.array(tuple(expected)) / 1000, atol=1e-9)
        tip = d.site(f"L{i} foot").xpos
        np.testing.assert_allclose(tip - d.qpos[:3], np.array(tuple(leg.lower.end)) / 1000, atol=1e-9)


def test_drop_support_push():
    robot = Robot()
    robot.reset(clearance=.1)
    d = robot.data
    initial = d.qpos[2]
    robot.step(100)
    assert d.qvel[2] == pytest.approx(-.981, abs=.002)
    assert d.qpos[2] == pytest.approx(initial - .049, abs=.002)
    robot.step(1000)
    assert robot.feet().all()
    assert not robot.dragging()
    assert np.linalg.norm(d.qvel) < .01
    assert min(d.contact.dist) > -.001
    robot.push(30)
    robot.step(60)
    assert d.qvel[0] > .05
    robot.step(500)
    assert np.isfinite(d.qvel).all()
    assert not d.warning.number.any()


@pytest.mark.parametrize(("angle", "pair"), [
    (Angles(0, 110, 90), {"Body", "L1 upper"}),
    (Angles(90, -25, 90), {"L1 lower", "L2 upper"}),
])
def test_cad_interference_reaches_contact_solver(angle, pair):
    robot = Robot()
    robot.reset([angle, *RESET[1:]])
    hits = [{robot.model.geom(int(i)).name for i in c.geom}
            for c in robot.data.contact if c.dist < -1e-6]
    assert hits == [pair]


def test_manual_position_servo_with_resisting_torque():
    from physics import Servo

    robot = Robot(servo=Servo(torque=1.5, speed=3))
    robot.reset(clearance=2)
    d = robot.data
    d.ctrl[0] = 1
    d.qfrc_applied[6] = -.3
    speeds, efforts = [], []
    for _ in range(400):
        robot.step(1)
        speeds.append(d.qvel[6])
        efforts.append(d.actuator_force[0])
    assert max(efforts) == pytest.approx(1.5)
    assert 2 < max(speeds) <= 3
    assert .7 < d.qpos[7] < 1


def test_knee_stop_blocks_nominal_command():
    robot = Robot()
    robot.data.ctrl[2] = np.deg2rad(150)
    robot.step(500)
    assert 119 < np.rad2deg(robot.data.qpos[9]) < 122


def test_push_impulse_survives_viewer_clearing_mouse_perturbations():
    import mujoco as mj

    robot = Robot()
    robot.reset(clearance=2.)
    robot.push(10, duration=.1)
    for _ in range(8):
        robot.step()
        robot.data.xfrc_applied[:] = 0
    mj.mj_forward(robot.model, robot.data)
    mj.mj_subtreeVel(robot.model, robot.data)
    # 1 N s divided by total mass 2 kg
    assert robot.data.subtree_linvel[0, 0] == pytest.approx(.5, abs=1e-6)


def test_full_robot_clearance_and_substep_contact():
    robot = Robot()
    robot.reset(clearance=.005, orientation=(0., 1., 0., 0.))
    samples = []
    robot.step(80, sample=lambda: samples.append(robot.clearance()))
    assert len(samples) == 80
    assert samples[0] == pytest.approx(.005)
    assert samples[10] > 0
    assert samples[-1] <= 0
    assert not robot.feet().any()  # knees are supporting the body
