"""Archive diagnostic trial outputs separately from official scores."""

import gzip
import json
from pathlib import Path
import numpy as np

from .extra import CASES as MORE, RULES as EXTRA
from .range_test import RULES as RANGE
from .response import BASE, METHODS, TRIALS
from .routes import RULES as ROUTES
from .selection import verify
from .suite import CASES, G, seed_for

ROOT = Path("runs/mobility")


def rows():
    selected = verify()
    for model in ("original", selected):
        for side in (False, True):
            inputs = [0.3, 1.0] if model == "original" else [*RANGE["speeds"], "stop", "reverse"]
            for command in inputs:
                impact = isinstance(command, str)
                base = RANGE["disturbance_seed" if impact else "seed"]
                for i in range(RANGE["disturbance_trials" if impact else "trials"]):
                    path = ROOT / "extended" / model / f"{side}-{command}-{i}.json"
                    yield dict(
                        study="impact" if impact else "speed",
                        model=model,
                        inverted=side,
                        seed=base + i,
                        request=command,
                        result=json.loads(path.read_bytes()),
                    )
    for model in ROUTES["models"]:
        for i in range(ROUTES["count"]):
            seed = ROUTES["seed"] + i
            data = json.loads((ROOT / "routes-v1" / f"{model}-{seed}.json").read_bytes())
            assert data["seed"] == seed and data["model"] == model
            yield dict(study="steering", model=model, seed=seed, result=data)
    columns = [
        "gap20_ms",
        "gap200_ms",
        "yaw_outside_ms",
        "abs_yaw_rad_s",
        "forward_m_s",
        "energy_J",
        "depth_m",
    ]
    for inv in range(2):
        data = np.load(ROOT / "response" / f"{selected}-{inv}.npy")
        assert data.shape == (TRIALS, len(METHODS), len(columns))
        for i, values in enumerate(data):
            yield dict(
                study="response",
                model=selected,
                seed=BASE + inv * 10000 + i,
                inverted=bool(inv),
                result={method: dict(zip(columns, v.tolist())) for method, v in zip(METHODS, values)},
            )
    for folder, variant, base in (
        ("slow_heading", "always", 9600000),
        ("straight_heading", "straight", 9700000),
    ):
        paired = np.load(ROOT / folder / "paired.npy")
        names = ["end_deg", "peak_deg", "mismatch_deg", "abs_yaw_rad_s", "error_m_s", "wall"]
        assert paired.shape == (128, 2, len(names))
        for i, values in enumerate(paired):
            yield dict(
                study="no turns",
                seed=base + i,
                result={
                    name: dict(zip(names, v.tolist())) for name, v in zip((selected, variant), values)
                },
            )
        for case in [*CASES, *MORE]:
            for i in range(G["trials"]["validation"]):
                seed = (
                    seed_for("validation", case, i)
                    if case in CASES
                    else EXTRA["seeds"]["validation"] + list(MORE).index(case) * 10000 + i
                )
                data = json.loads((ROOT / folder / f"{case}-{seed}.json").read_bytes())
                assert data["seed"] == seed and data["case"] == case
                yield dict(study="development replay", model=variant, seed=seed, result=data)


if __name__ == "__main__":
    records = [json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows()]
    path = Path(__file__).with_name("studies.jsonl.gz")
    path.write_bytes(gzip.compress("".join(records).encode(), mtime=0))
    print(path, len(records), "diagnostic records")
