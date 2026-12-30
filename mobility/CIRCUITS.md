# drive10 · continuous command changes

**Invalid initial geometry in one route.** Seed 8900003 started 89 mm inside the obstacle. It contributed zero successes in all 156 cells. Every failure is retained here. See the [initial geometry audit](SPAWNS.md) and [separate additional routes](ADDITIONAL.md).

Each row is the preceding command. Each column is the next input. Counts show how often that next input met its physical check in eight long drives, four starting upright and four inverted. The robot can be near a wall, far from one or already unstable. A double press in open terrain is still counted. Every change is included. These results give no credit in the independent benchmark. See the [frozen diagnostic definitions](circuits-v1.json).

| From | idle | crawl | walk | run | turn | arc | fast_arc | jump | directional | double | brace | climb | cancel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| idle | — | 6 | 6 | 0 | 6 | 5 | 0 | 7 | 6 | 0 | 0 | 0 | 7 |
| crawl | 7 | — | 6 | 0 | 7 | 6 | 0 | 7 | 4 | 0 | 0 | 0 | 7 |
| walk | 7 | 7 | — | 0 | 6 | 7 | 0 | 3 | 1 | 0 | 0 | 0 | 7 |
| run | 7 | 7 | 4 | — | 6 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| turn | 7 | 6 | 4 | 0 | — | 6 | 0 | 7 | 2 | 0 | 0 | 0 | 7 |
| arc | 7 | 7 | 6 | 0 | 7 | — | 0 | 3 | 3 | 0 | 0 | 0 | 7 |
| fast_arc | 7 | 5 | 5 | 0 | 5 | 6 | — | 0 | 0 | 0 | 0 | 0 | 7 |
| jump | 7 | 5 | 5 | 0 | 7 | 6 | 0 | — | 5 | 0 | 0 | 0 | 7 |
| directional | 7 | 7 | 5 | 0 | 7 | 6 | 0 | 7 | — | 0 | 0 | 0 | 7 |
| double | 7 | 6 | 6 | 0 | 6 | 5 | 0 | 6 | 7 | — | 0 | 0 | 7 |
| brace | 7 | 6 | 6 | 0 | 7 | 7 | 0 | 0 | 0 | 0 | — | 0 | 7 |
| climb | 7 | 7 | 6 | 0 | 6 | 6 | 0 | 0 | 0 | 0 | 0 | — | 7 |
| cancel | 7 | 5 | 7 | 0 | 7 | 5 | 0 | 7 | 7 | 0 | 0 | 0 | — |

| Seed | Start | Scene | Simulated s | Changes | Peak tilt ° | Worker s |
|---|---|---|---:|---:|---:|---:|
| 8900000 | upright | empty | 235.82 | 156 | 19.70 | 499.7 |
| 8900001 | inverted | empty | 233.94 | 156 | 22.68 | 485.7 |
| 8900002 | upright | obstacle | 235.26 | 156 | 16.25 | 496.9 |
| 8900003 | inverted | obstacle | 231.42 | 156 | 3.45 | 561.6 |
| 8900004 | upright | empty | 236.70 | 156 | 13.68 | 492.5 |
| 8900005 | inverted | empty | 231.28 | 156 | 19.11 | 487.8 |
| 8900006 | upright | obstacle | 234.24 | 156 | 14.56 | 502.1 |
| 8900007 | inverted | obstacle | 232.38 | 156 | 30.63 | 481.5 |
