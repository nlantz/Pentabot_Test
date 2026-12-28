import pytest
from copy import deepcopy
from workbench.design import resolve, load
from workbench.world import World
from workbench.preflight import assess


@pytest.mark.parametrize("mu", [0.55, 1.0, 1.21])
def test_bounds(mu):
    for perfect in [True, False]:
        s = load()
        if perfect:
            s["sensing"]["channels"].append(dict(id="perfect"))
        for key in s["arena"]["pairs"]["rubber"]:
            if key.startswith("wall"):
                s["arena"]["pairs"]["rubber"][key] = mu
        s = resolve(s)
        copy = deepcopy(s)
        w = World(s)
        notes = assess(w)
        assert any("μ" in item["cause"] and item["level"] == "bound" for item in notes) == (mu <= 1)
        assert any("spike" in item["cause"] for item in notes)
        w.step()
        assert s == copy


def test_invalid():
    with pytest.raises(ValueError, match=r"evaluation.trials"):
        resolve(dict(version=1, evaluation=dict(trials=0)))
    with pytest.raises(ValueError, match="robot.mass"):
        resolve(dict(version=1, robot=dict(mass=-3)))


def test_extremes():
    s = load()
    s["targets"]["launch"].update(metric="com", height=1.3)
    s["targets"]["drive"]["speed"] = 20
    s["robot"]["leg"]["tip"].update(type="spike", reach=10)
    notes = assess(World(resolve(s)))
    for word in ("roof", "Straight", "ballistic", "spikes"):
        assert any(word in n["cause"] for n in notes)
    s["arena"]["roof"] = False
    assert not any("roof" in n["cause"] for n in assess(World(resolve(s))))
