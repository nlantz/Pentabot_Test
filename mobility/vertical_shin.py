"""Vary the hip lever and smooth the last change of knee direction."""

from .hinge import evaluate, make, init
from .search import optimize, options
from .pilot import settings


if __name__ == "__main__":
    bounds = dict(
        elbow=(1.09, 1.67),
        angle=(0.036, 0.082),
        sweep=(0.009, 0.024),
        pitch0=(-0.014, 0.019),
        pitch1=(-0.008, 0.032),
        pitch2=(0.006, 0.056),
        pitch3=(-0.042, 0.048),
        pitch4=(0.001, 0.076),
        knee0=(-0.12, -0.098),
        knee1=(-0.12, -0.102),
        knee2=(-0.12, -0.083),
        knee3=(-0.12, -0.054),
        knee4=(0.069, 0.12),
    )
    prior = dict(settings("flip9"), elbow=1.30)
    optimize(options(), bounds, [prior[k] for k in bounds], evaluate, make, init)
