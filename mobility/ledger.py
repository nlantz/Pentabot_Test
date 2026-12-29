"""Build a compact compute and checkpoint index from experiment records."""

from pathlib import Path
import json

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


if __name__ == "__main__":
    table()
