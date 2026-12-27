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
