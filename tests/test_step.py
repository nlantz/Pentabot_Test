import pytest
from build123d import import_step

from pentabot import Angles, Design, RESET


@pytest.mark.parametrize("modified", [False, True])
def test_step_round_trip(tmp_path, modified):
    angles = list(RESET)
    design = Design()
    if modified:
        angles[2] = Angles(48, 15, -70)
        design = Design(upper_length=180)
    pose = design.pose(angles)
    path = tmp_path / "robot.step"
    pose.export_step(path)
    loaded = import_step(path)
    assert sorted(c.label for c in loaded.children) == sorted(p.name for p in pose.parts)
    solids = list(loaded.solids())
    assert len(solids) == 11
    assert all(s.is_valid for s in solids)
    for part in pose.parts:
        source = part.solid
        closest = min(solids, key=lambda s: (s.center() - source.center()).length)
        solids.remove(closest)
        assert closest.volume == pytest.approx(source.volume)
        assert (closest.center() - source.center()).length < 1e-5
        bounds = closest.bounding_box()
        expected = source.bounding_box()
        assert (bounds.min - expected.min).length < 1e-5
        assert (bounds.max - expected.max).length < 1e-5
        if part == pose.body:
            assert bounds.size.X == pytest.approx(100)
        elif part in [leg.upper for leg in pose.legs]:
            # A capsule's extent on any axis includes one radius at each end.
            span = (bounds.size - (15, 15, 15)).length
            assert span == pytest.approx(180 if modified else 150)
