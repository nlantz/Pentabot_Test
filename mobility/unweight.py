"""Begin unloading at the peak observed vertical speed of the high stance."""

from .hinge import evaluate, make, init
from .pilot import settings
from .search import optimize, options


if __name__ == "__main__":
    bounds = dict(
        elbow=(1.22, 1.63),
        angle=(0.033, 0.064),
        sweep=(0.012, 0.025),
        pitch0=(0.001, 0.023),
        pitch1=(0.001, 0.023),
        pitch2=(0.012, 0.043),
        pitch3=(-0.005, 0.086),
        pitch4=(-0.094, 0.046),
        knee0=(-0.12, -0.103),
        knee1=(-0.12, -0.093),
        knee2=(-0.12, -0.062),
        knee3=(0.067, 0.12),
        knee4=(0.046, 0.12),
    )
    prior = dict(settings("flip10"), pitch3=0.034, pitch4=-0.023, knee3=0.114)
    optimize(options(), bounds, [prior[k] for k in bounds], evaluate, make, init)
