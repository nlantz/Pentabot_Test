import numpy as np
import pytest

from physics import Cage, Robot


def test_finite_arena_has_four_ranges_and_ground_clearance_only_uses_robot():
    robot = Robot(cage=Cage(width=4., depth=3.))
    robot.reset(xy=(1., -1.))
    np.testing.assert_allclose(robot.ranges(), [1., 2.5, 3., .5], atol=1e-7)
    assert robot.clearance() == pytest.approx(.005)
    assert robot.model.body_mass.sum() == pytest.approx(2.)
    robot.step(200)
    assert robot.feet().all()
    assert robot.clearance() == pytest.approx(0, abs=.001)
    assert not robot.wall_contacts()


def test_wall_support_is_not_free_flight():
    pytest.importorskip('gymnasium')
    from locomotion import Locomotion
    from jump import Meter
    e = Locomotion(robot=Robot(cage=Cage(width=3)))
    e.reset(options=dict(command=[0, 0, 0], xy=(1.236, 0.)))
    r = e.robot
    assert r.wall_contacts() == [0]
    assert not r.feet().any()
    meter = Meter(e)
    meter.supported = True
    meter.sample()
    assert meter.current is None


def test_wall_credit_requires_motor_work_and_a_separate_flight():
    from wall_skill import impact_score

    # Two contacts in a flight, 40 ms apart, each turning momentum away.
    impulse = np.zeros((200, 2))
    impulse[30:50, 0] = .065
    impulse[90:110, 1] = .065
    work = impulse * .25
    center = np.zeros((200, 3))
    center[:, :2] = -.0005 * np.arange(200)[:, None]
    def passed(kind):
        return impact_score(kind, impulse, work, center)[1]
    assert passed("double")
    assert not passed("corner")
    work[:50] = 0.
    assert not passed("double")
    impulse[40:60, 1] = .065
    work[:] = impulse * .25
    assert not passed("double")
    assert passed("corner")


def test_three_pushes_need_three_separate_releases():
    from wall_skill import impact_score
    impulse = np.zeros((300, 2))
    impulse[40:70, 0] = .05
    impulse[95:120, 1] = .06
    impulse[146:170, 0] = .06
    center = np.zeros((300, 3))
    center[:, :2] = -.0006 * np.arange(300)[:, None]
    def passed(kind):
        return impact_score(kind, impulse, impulse*2., center)[1]
    assert passed("triple")
    assert not passed("single")
    assert not passed("double")
    impulse[117:150, 0] = .04
    assert not passed("triple")


def test_zero_force_contact_breaks_free_gap_and_partial_flight_cannot_pass():
    from wall_skill import impact_score
    impulse = np.zeros((200, 2))
    impulse[40:70, 0] = .05
    impulse[95:120, 1] = .06
    center = np.zeros((200, 3))
    center[:, :2] = -.0006 * np.arange(200)[:, None]
    touch = impulse > 0
    assert impact_score("double", impulse, impulse, center, touch)[1]
    touch[70:90, 0] = True
    assert not impact_score("double", impulse, impulse, center, touch)[1]
    assert not impact_score("double", impulse[:160], impulse[:160], center[:160])[1]


def test_corner_requires_simultaneous_loading_and_diagonal_final_release():
    from wall_skill import impact_score
    impulse = np.zeros((200, 2))
    impulse[30:50, 0] = .065
    impulse[90:110, 1] = .065
    center = np.zeros((200, 3))
    center[:, :2] = -.0005 * np.arange(200)[:, None]
    touch = impulse > 0
    touch[47:50, 1] = True
    assert not impact_score("corner", impulse, impulse, center, touch)[1]
    impulse[47:50, 1] = .065
    assert impact_score("corner", impulse, impulse, center, touch)[1]
    center[109:, 0] = center[109, 0] + .0005 * np.arange(91)
    assert not impact_score("corner", impulse, impulse, center, touch)[1]
