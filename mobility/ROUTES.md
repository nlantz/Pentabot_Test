# Steering through five consecutive commands

Each [route](routes-v1.json) starts upright. Walk, arc, walk, turn,
walk with independent bearings, durations and random turn rates.
Require the original drive gates on every command. All attempts count.
The intervals are pointwise 95% Wilson intervals. Peak and end compare
the projected heading against the integral of requested turning since
the first sample. These are means of absolute errors.
This is independent of the main benchmark and has no effect on its scores.

| Controller | Complete routes | 95% interval | Walk 1 | Arc | Walk 2 | Turn | Walk 3 | Peak ° | End ° | Hit wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drive10 | 99/100 | 94.6%–99.8% | 100 | 99 | 100 | 100 | 100 | 5.19 | 1.73 | 0 |
| straight | 100/100 | 96.3%–100.0% | 100 | 100 | 100 | 100 | 100 | 5.23 | 3.39 | 0 |

Relative to Drive10, Straight gained 1 and lost 0 of the paired routes.
The comparison used 6708 worker seconds.
