# drive10 · continuous command changes

Separate audit using seeds 8910000–8910007. In the obstacle arena initial X is sampled uniformly between −0.62 and 0.09 m before the trial. All initial poses were verified free of overlap. The original eight trials and all their failures are preserved separately.

Each row is the preceding command. Each column is the next input. Counts show how often that next input met its physical check in eight long drives, four starting upright and four inverted. The robot can be near a wall, far from one or already unstable. A double press in open terrain is still counted. Every change is included. These results give no credit in the independent benchmark. See the [frozen diagnostic definitions](circuits-v1.json).

| From | idle | crawl | walk | run | turn | arc | fast_arc | jump | directional | double | brace | climb | cancel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| idle | — | 7 | 7 | 0 | 8 | 6 | 0 | 7 | 7 | 0 | 0 | 0 | 8 |
| crawl | 8 | — | 5 | 0 | 8 | 8 | 0 | 7 | 3 | 0 | 0 | 0 | 8 |
| walk | 8 | 8 | — | 0 | 8 | 7 | 0 | 4 | 1 | 0 | 0 | 0 | 8 |
| run | 8 | 7 | 6 | — | 7 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| turn | 8 | 7 | 7 | 0 | — | 7 | 0 | 8 | 2 | 0 | 0 | 0 | 8 |
| arc | 8 | 7 | 6 | 0 | 8 | — | 0 | 6 | 3 | 0 | 0 | 0 | 8 |
| fast_arc | 8 | 7 | 8 | 0 | 7 | 4 | — | 0 | 0 | 0 | 0 | 0 | 8 |
| jump | 8 | 7 | 7 | 0 | 8 | 8 | 0 | — | 8 | 0 | 0 | 0 | 8 |
| directional | 8 | 8 | 7 | 0 | 8 | 6 | 0 | 8 | — | 0 | 0 | 0 | 8 |
| double | 8 | 8 | 6 | 0 | 8 | 8 | 0 | 8 | 6 | — | 0 | 0 | 8 |
| brace | 8 | 6 | 8 | 0 | 8 | 6 | 0 | 0 | 0 | 0 | — | 0 | 8 |
| climb | 8 | 7 | 7 | 0 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | — | 8 |
| cancel | 8 | 7 | 5 | 0 | 8 | 6 | 0 | 7 | 8 | 0 | 0 | 0 | — |

| Seed | Start | Scene | Simulated s | Changes | Peak tilt ° | Worker s |
|---|---|---|---:|---:|---:|---:|
| 8910000 | upright | empty | 231.32 | 156 | 17.09 | 484.6 |
| 8910001 | inverted | empty | 230.60 | 156 | 17.66 | 479.6 |
| 8910002 | upright | obstacle | 230.34 | 156 | 15.95 | 495.7 |
| 8910003 | inverted | obstacle | 233.66 | 156 | 25.19 | 494.7 |
| 8910004 | upright | empty | 229.88 | 156 | 14.16 | 477.3 |
| 8910005 | inverted | empty | 232.30 | 156 | 14.44 | 486.4 |
| 8910006 | upright | obstacle | 234.28 | 156 | 14.95 | 491.7 |
| 8910007 | inverted | obstacle | 232.20 | 156 | 20.38 | 497.8 |
