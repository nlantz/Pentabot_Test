from workbench.play import Round, tally
from workbench.driver import Command
from workbench.design import load
import pytest
import numpy as np


@pytest.mark.parametrize("scene", ["vertical", "horizontal", "shell", "empty"])
def test_round(scene):
    s = load()
    s["arena"]["opponent"]["x"] = 0.44
    game = Round(s, {}, scene, seed=8, seconds=0.1)
    game.tick(Command(0.0, pause=True))
    game.tick(Command(0.0, move=(1.0, 0)))
    assert not game.frames
    game.tick(Command(0.0, pause=True))
    while not game.ended:
        game.tick(Command(game.time, move=(0.32, 0.64)))
    saved = game.record()
    assert len(saved["frames"]) == 5
    assert tally(saved) == dict(game.world.log.counts)
    assert bool(tally(saved).get("received")) == (scene != "empty")
    game.reset()
    assert game.seed == 8 and not game.frames and not game.ended
    game.reset(9)
    assert game.seed == 9


def test_trade_replay():
    events = [[0.115, "hit"], [0.116, "received"], [0.116, "trade"]]
    assert (
        tally(dict(timeline=events, frames=[dict(counts=dict(hit=1, received=1, trade=1))]))["trade"]
        == 1
    )
