"""Build a compact compute and checkpoint index from experiment records."""

from pathlib import Path
import json
import numpy as np

root = Path("runs/mobility")


def read(path):
    return json.loads(path.read_text())


def table():
    print(
        """# Compute ledger

Each search uses the frozen local plant. Seconds are elapsed inside each generation,
including concurrent load, excluding startup. Each search generation measures a fresh
random batch per candidate and ranks two additional versions on twice as many fixed
training probes. Losses are comparable only within the same objective. The state file
includes the next population mean, dispersion, best parameters and random state.
Run the original command in the journal to continue an interrupted search.

| Search | Seed | Workers | Generations | Population | Batch | Episodes | Seconds | First loss | Best loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"""
    )
    for path in sorted((root / "search").glob("*/state.json")):
        files = sorted(path.parent.glob("[0-9][0-9][0-9].json"))
        if not files:
            continue
        runs = [read(f) for f in files]
        a = runs[-1]["args"]
        n = a["trials"] * (a["population"] + 4) * len(runs)
        print(
            f"| {path.parent.name} | {a['seed']} | {a['workers']} | {len(runs)} | {a['population']} | {a['trials']} | {n} | {sum(r['elapsed'] for r in runs):.1f} | {runs[0]['best'][0]:.5f} | {runs[-1]['best'][0]:.5f} |"
        )
    print(
        """
## PPO

Policy zip files preserve the optimizer. The best candidate is also exported as
plain weights. Score here is a fixed training probe and carries no benchmark credit.

| Run | Stage | Steps | Seconds | Initial score | Best score | Best round | Last score |
|---|---:|---:|---:|---:|---:|---:|---:|"""
    )
    for path in sorted((root / "ppo").glob("*/progress.json")):
        a = read(path)
        r = a["history"]
        print(
            f"| {path.parent.name} | {a['stage']} | {r[-1]['steps']} | {sum(x['seconds'] for x in r):.1f} | {a['initial']:.5f} | {a['best']:.5f} | {a['best_round']} | {r[-1]['score']:.5f} |"
        )

    print(
        """
## Phase fits

The response fits include one nominal run, one perturbed run, and four
line-search updates per input. Trim uses 22 configurations per input.

| Fit | Seed | Workers | Updates | Batch | Episodes | Seconds |
|---|---:|---:|---:|---:|---:|---:|"""
    )
    for path in sorted((root / "search").iterdir()):
        if not path.name.startswith(("trim", "ripple", "heave")):
            continue
        rows = [read(f) for f in sorted(path.glob("[0-9][0-9][0-9].json"))]
        if rows:
            a = rows[-1]["args"]
            n = (22 if path.name.startswith("trim") else 6) * a["trials"] * len(rows)
            print(
                f"| {path.name} | {a['seed']} | {a['workers']} | {len(rows)} | {a['trials']} | {n} | {sum(row['seconds'] for row in rows):.1f} |"
            )

    print(
        """
## Brake selection

Each driver is replayed through four possible responses, from the same
initial spawn. Time covers the physical rollouts including concurrent load.
The first 512 drivers per source provide a common model development set.

| Run | Base | Drivers | Episodes | Seconds | Best single | Any brake |
|---|---|---:|---:|---:|---:|---:|"""
    )
    for path in sorted((root / "choices").glob("*")):
        times = 0.0
        outcomes = []
        for file in sorted(path.glob("[0-9][0-9][0-9].npz")):
            with np.load(file) as row:
                base = str(row["base"])
                times += float(row["seconds"])
                outcomes.append(row["y"] > 0)
        if outcomes:
            y = np.vstack(outcomes)
            print(
                f"| {path.name} | {base} | {len(y)} | {4*len(y)} | {times:.1f} | {y.mean(axis=0).max():.1%} | {y.any(axis=1).mean():.1%} |"
            )


if __name__ == "__main__":
    table()
