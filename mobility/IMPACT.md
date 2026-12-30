# Recovery after hitting a wall

All approaches use fixed human inputs. No external impulses were applied.
A miss counts against this diagnostic. Recovery uses the entire second
command, timing from that command to the start of the longest stable
tracking interval. The mean excludes cases without such an interval.
Same side counts trials ending in the initial upright or inverted orientation.
See the [rules](range-v1.json). The intervals are 95% Wilson intervals.

| Model | Start | Driver response | Tip touched wall | Recovered | Delay ms | Worst tilt ° | Max depth mm | Same side |
|---|---|---|---:|---:|---:|---:|---:|---:|
| drive10 | upright | stop | 96 | 96/100 (90.2%–98.4%) | 243 | 9.0 | 2.10 | 100 |
| drive10 | upright | reverse | 95 | 88/100 (80.2%–93.0%) | 431 | 8.5 | 2.10 | 100 |
| drive10 | inverted | stop | 70 | 70/100 (60.4%–78.1%) | 229 | 8.3 | 2.01 | 100 |
| drive10 | inverted | reverse | 70 | 66/100 (56.3%–74.5%) | 388 | 8.1 | 2.01 | 100 |

Measured 4656 worker seconds.
