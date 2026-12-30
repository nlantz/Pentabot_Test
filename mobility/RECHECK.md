# Independent reproduction of the development measurements

Each trial starts from its archived input seed and steps the current live
simulation. No benchmark result cache is consulted. The check compares
every field of the score with the [published record](trials.jsonl.gz),
including all segment and contact metrics. Only elapsed time and job
metadata are outside the comparison. Each differing field counts once
per affected trial. A changed verdict counts separately.

| Controller | Simulations | Identical scores | Changed verdicts | Changed fields | Worker s |
|---|---:|---:|---:|---|---:|
| original | 1152 | 1152 | 0 | — | 11686.5 |
| drive10 | 1152 | 1152 | 0 | — | 15148.0 |
