# Where the attempts failed

These are overlapping observations on **failed final trials only**. They do not change a result. See the [complete matrix](MATRIX.md) and [raw records](trials.jsonl.gz).

## Wall pushes

Short flight includes missing takeoffs. A foot has to load the wall during a requested push in free flight. For trials with a load, the next five columns count missed thresholds or a failed release and landing check. The last column counts valid pushes that still failed another requirement such as the 60 ms first flight or resuming drive.

| Movement | Misses | Short flight | No load | <4 ms | <0.2 N·s | <0.02 J | <0.12 m/s | Release or landing | Push passed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wall | 9 | 6 | 0 | 2 | 0 | 2 | 0 | 1 | 6 |
| wall_drive | 14 | 6 | 0 | 3 | 1 | 2 | 0 | 0 | 10 |
| inverted_wall | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |

## Jump and landing

Slow approach means below 1.8 m/s over the final 100 ms before a running jump. The separate run_landing test scores a return to driving. Short flight and unsettled landing require a recorded departure. Controlled means that the physical flight and landing check passed. Height, timing, direction, obstacle crossing and drive recovery can still fail. The last column counts flights whose lowest point reached 1 m at the apex.

| Movement | Misses | Slow approach | No takeoff | <60 ms | Unsettled | Controlled | Reached 1 m |
|---|---:|---:|---:|---:|---:|---:|---:|
| standing | 0 | — | 0 | 0 | 0 | 0 | 0 |
| high standing | 0 | — | 0 | 0 | 0 | 0 | 0 |
| inverted_jump | 2 | — | 0 | 2 | 0 | 0 | 0 |
| high inverted_jump | 3 | — | 0 | 3 | 0 | 0 | 0 |
| directional | 1 | — | 1 | 0 | 0 | 0 | 0 |
| walking_jump | 3 | — | 0 | 3 | 0 | 0 | 0 |
| arc_jump | 1 | — | 0 | 1 | 0 | 0 | 0 |
| turn_jump | 0 | — | 0 | 0 | 0 | 0 | 0 |
| running | 30 | 1 | 3 | 26 | 1 | 0 | 0 |
| run_landing | 67 | — | 1 | 26 | 30 | 18 | 0 |
| landing_drive | 1 | — | 1 | 0 | 0 | 0 | 0 |
| obstacle_standing | 100 | — | 0 | 0 | 2 | 33 | 0 |
| obstacle_running | 100 | 54 | 0 | 62 | 16 | 2 | 0 |
