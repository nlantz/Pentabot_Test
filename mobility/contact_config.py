"""Assemble the physically actuated maneuver controller."""

from .pilot import settings
from .reproduce import ROOT
from workbench.design import save


def assemble(base, jump):
    cfg = settings(base)
    cfg.update(
        jump=settings(jump),
        roll_speed=0.22,
        contact=dict(reach=0.072, push=0.115, stroke=0.07, spread=0.324, fold=0.055),
    )
    return cfg


if __name__ == "__main__":
    import sys

    name, base, jump = sys.argv[1:]
    save(ROOT.parent / "controllers" / f"{name}.json", assemble(base, jump))
