import pytest
from workbench.design import load
from workbench.metrics import Sample, verdict


def crossing():
    return [
        Sample(
            t=i * 0.01,
            floor=i < 2 or i >= 12,
            low=0.31 if 2 <= i < 12 else 0.0,
            x=i * 0.08,
            left=i * 0.08 - 0.13,
            right=i * 0.08 + 0.13,
            over=True,
            z=0.42 if 2 <= i < 12 else 0.1,
            com=0.1 + max(0, 5 - abs(7 - i)) * 0.05,
            launch=i == 1,
            stable=i >= 12,
            tracking=True,
        )
        for i in range(40)
    ]


def test_obstacle():
    s = load()
    rows = crossing()
    assert verdict(s, "launch", rows)["passed"]
    for k, v, i in [
        ("low", 0.30479, 8),
        ("over", False, 7),
        ("clip", True, 8),
        ("bad", True, 16),
        ("floor", True, 6),
        ("launch", False, 1),
        ("roof", True, 5),
    ]:
        rows = crossing()
        setattr(rows[i], k, v)
        assert not verdict(s, "launch", rows)["passed"], k
    s["targets"]["launch"]["height"] = 0.311
    assert not verdict(s, "launch", crossing())["passed"]


def test_sustained():
    s = load()
    rows = [Sample(t=0.02 * i, forward=1.0, requested=1.0, floor=True) for i in range(30)]
    assert verdict(s, "drive", rows)["passed"]
    for r in rows[1:]:
        r.forward = 0.0
    assert not verdict(s, "drive", rows)["passed"]


def test_passive():
    rows = crossing()
    rows[7].walls = {"wall1": (50.0, 0.0, 0.0, 1.0)}
    rows[7].push = True
    assert not verdict(load(), "wall", rows)["passed"]


def test_report(tmp_path):
    from workbench.evaluate import evaluate

    s = load()
    s["evaluation"].update(duration=0.16, trials=1)
    s["skills"] = ["drive"]
    s["targets"]["drive"]["speed"] = 100.0
    a = evaluate(s, {}, tmp_path / "a")
    b = evaluate(s, {}, tmp_path / "b")
    assert a == b
    assert not a["passed"]
    assert a["summary"]["drive"]["eligible"] >= 1
    assert (tmp_path / "a" / "typical.json").exists()


def test_brace_and_climb():
    s = load()
    rows = [
        Sample(i * 0.01, hold="brace", walls={"wall0": (4, 0.1, 0, 0), "wall1": (4, 0.2, 0, 0)})
        for i in range(30)
    ]
    assert verdict(s, "brace", rows)["passed"]
    for i, r in enumerate(rows):
        r.hold = "climb"
        r.com = i * 0.01
    rows[-1].stable = rows[-1].tracking = True
    assert verdict(s, "climb", rows)["passed"]
    for r in rows:
        r.floor = True
    assert not verdict(s, "climb", rows)["passed"]


def test_timeouts_count():
    from workbench.evaluate import evaluate

    s = load()
    a = evaluate(s, {}, skills=["wall"], deadline=1)
    g = a["summary"]["wall"]
    assert g["eligible"] == 4 and g["excluded"] == 8 and g["missing"] == 12
    assert not a["passed"]
