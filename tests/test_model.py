from math import pi

import pytest
from build123d import Axis, Vector

from pentabot import Angles, Design, RESET


def test_reference_geometry():
    robot = Design().pose()
    assert len(robot.legs) == 5
    assert robot.body.mass == 1
    assert robot.mass == pytest.approx(2)
    assert robot.body.solid.bounding_box().size == Vector(100, 100, 100)
    for leg in robot.legs:
        assert leg.upper.start.length == pytest.approx(57.5)
        assert leg.upper.end == leg.lower.start
        for link in (leg.upper, leg.lower):
            assert link.mass == 0.1
            assert link.radius == 7.5
            assert (link.end - link.start).length == pytest.approx(150)
            assert link.solid.volume == pytest.approx(pi * 7.5**2 * 160)
            assert link.solid.center() == (link.start + link.end) / 2
    assert len(robot.assembly.solids()) == 11
    first = robot.legs[0]
    assert first.lower.end == Vector(256.838907, 0, -72.553429)
    for i, leg in enumerate(robot.legs):
        for reference, point in zip((first.upper.start, first.upper.end, first.lower.end),
                                    (leg.upper.start, leg.upper.end, leg.lower.end)):
            assert reference.rotate(Axis.Z, i * 72) == point


def test_shared_dimensions():
    for leg in Design(upper_length=180, lower_length=125, shoulder_offset=12).pose().legs:
        assert leg.upper.start.length == pytest.approx(62)
        assert (leg.upper.end - leg.upper.start).length == pytest.approx(180)
        assert (leg.lower.end - leg.lower.start).length == pytest.approx(125)


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("joint", ["yaw", "pitch", "knee"])
def test_signed_quarter_turn_from_straight(index, sign, joint):

    straight = [Angles(0, 0, 0)] * 5
    before = Design().pose(straight)
    straight[index] = Angles(**{joint: sign * 90})
    after = Design().pose(straight)
    for i, leg in enumerate(after.legs):
        if i != index:
            assert leg == before.legs[i]
            continue
        turn = Vector(0, sign * 150, 0) if joint == "yaw" else Vector(0, 0, -sign * 150)
        knee = Vector(57.5, 0, 0) + (Vector(150, 0, 0) if joint == "knee" else turn)
        assert leg.upper.end == knee.rotate(Axis.Z, i * 72)
        assert leg.lower.end == (knee + turn).rotate(Axis.Z, i * 72)


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(("joint", "limit"), [("yaw", 90), ("pitch", 120), ("knee", 150)])
def test_nominal_limits(index, sign, joint, limit):
    angles = list(RESET)
    angles[index] = Angles(**{joint: sign * limit})
    assert len(Design().pose(angles).legs) == 5
    with pytest.raises(ValueError, match=joint):
        angles[index] = Angles(**{joint: sign * (limit + 0.001)})
        Design().pose(angles)


def test_rejects_incomplete_poses_and_invalid_dimensions():
    with pytest.raises(ValueError):
        Design().pose(RESET[:-1])
    for invalid in ({"lower_length": -5}, {"upper_length": float("nan")},
                    {"link_radius": 0}, {"shoulder_offset": -1}):
        with pytest.raises(ValueError):
            Design(**invalid).pose()


def test_straight_knee_in_yawed_plane():
    robot = Design().pose([Angles(90, 0, 0)] * 5)
    assert robot.legs[0].lower.end == Vector(57.5, 300, 0)
    bent = Design().pose([Angles(90, 90, -90)] * 5)
    assert bent.legs[0].lower.end == Vector(57.5, 150, -150)
