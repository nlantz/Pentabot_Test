import pytest

from pentabot import Angles, Design, RESET


def test_body_contact_and_release():
    robot = Design()
    assert robot.pose().interferences() == []
    angles = list(RESET)
    angles[0] = Angles(0, 110, 0)
    blocked = robot.pose(angles)
    assert blocked.interferences() == [("Body", "L1 upper")]
    angles[0] = Angles(0, 90, 0)
    assert robot.pose(angles).interferences() == []
    assert robot.pose().interferences() == []


@pytest.mark.parametrize("sign", [1, -1])
def test_knee_overlap_stops_being_exempt_outside_pivot(sign):
    for angle in [0, 90, 120, 121, 140, 150]:
        angles = list(RESET)
        angles[0] = Angles(0, 0, sign * angle)
        hits = Design().pose(angles).interferences()
        assert hits == ([("L1 upper", "L1 lower")] if angle > 120 else [])


@pytest.mark.parametrize(("joint", "value", "expected"), [
    ("pitch", 110, ("Body", "L1 upper")),
    ("knee", 140, ("L1 upper", "L1 lower")),
    ("yaw", 90, ("L1 lower", "L2 upper")),
])
def test_one_slider_examples_against_cad(joint, value, expected):
    from dataclasses import replace
    from build123d import Plane, Solid

    angles = list(RESET)
    angles[0] = replace(angles[0], **{joint: value})
    pose = Design().pose(angles)
    assert pose.interferences() == [expected]
    solids = {p.name: p.solid for p in pose.parts}
    overlap = solids[expected[0]] & solids[expected[1]]
    if joint == "knee":
        overlap = overlap - Solid.make_sphere(15, Plane(pose.legs[0].upper.end))
    assert overlap.volume > 0


def test_multiple_neighbor_hits_and_rotation_across_leg_number_boundary():
    angles = list(RESET)
    angles[4] = Angles(60, -25, 90)
    angles[0] = Angles(-45, -25, 90)
    assert Design().pose(angles).interferences() == [
        ("L1 upper", "L5 upper"), ("L1 upper", "L5 lower"),
        ("L1 lower", "L5 upper"), ("L1 lower", "L5 lower"),
    ]


def test_pivot_exemption_scales_with_modified_geometry():
    angles = [Angles(0, 0, 150)] * 5
    assert Design(lower_length=6).pose(angles).interferences() == []
    assert Design(shoulder_offset=20, link_radius=12).pose(angles).interferences() == [
        (f"L{i} upper", f"L{i} lower") for i in range(1, 6)
    ]
