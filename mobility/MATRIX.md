# Movement capability matrix

The original and drive10 columns compare the same 16 development inputs.
The final column measures drive10 on 100 separate held-out inputs per row.
All attempts count. The observed target is 95% per movement.
Intervals are pointwise 95% Wilson estimates. Only a perfect 100/100
puts the lower bound above 95% at this sample size. A pass at the
observed threshold can still carry appreciable uncertainty.

The eight walking bearings are body-relative and use 0.30 m/s. A run
requests 1 m/s. The independent 1 m clearance tests are the configured
obstacle goal. Other jumps measure controlled departures of at least 10 mm
and 60 ms in the air. Sessions score both jump requests using the original
controlled flight test and require the full set of driving segments.
Negative inputs check driver authority only. A pass there gives no credit
for pushing off a wall. Recovery begins with a tilted free settling start.
The additional suite uses the same gates with different input sequences.
See [physical results](PHYSICAL.md) and [failure analysis](FAILURES.md).

## Driving and walking

| Case | Original | drive10 | Final | 95% interval | Observed target |
|---|---:|---:|---:|---:|---|
| idle | 16/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| turn | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| arc | 0/16 | 16/16 | 98/100 | 93.0%–99.4% | pass |
| analog | 0/16 | 9/16 | 37/100 | 28.2%–46.8% | FAIL |
| crawl | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| run | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| stop | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| reverse | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| change | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| recovery | 16/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| inverted | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| inverted_turn | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| inverted_run | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| session | 0/16 | 10/16 | 82/100 | 73.3%–88.3% | FAIL |
| walk0 | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| walk45 | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| walk90 | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| walk135 | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| walk180 | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| walk225 | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| walk270 | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| walk315 | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |

## Maneuvers

| Case | Original | drive10 | Final | 95% interval | Observed target |
|---|---:|---:|---:|---:|---|
| standing | 0/16 | 16/16 | 98/100 | 93.0%–99.4% | pass |
| directional | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| running | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| obstacle_standing | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| obstacle_running | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| landing_drive | 0/16 | 16/16 | 99/100 | 94.6%–99.8% | pass |
| inverted_jump | 0/16 | 16/16 | 98/100 | 93.0%–99.4% | pass |
| wall | 0/16 | 4/16 | 25/100 | 17.5%–34.3% | FAIL |
| brace | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| climb | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| brace_climb | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| climb_brace | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| jump_brace | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| jump_climb | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| wall_drive | 0/16 | 2/16 | 26/100 | 18.4%–35.4% | FAIL |
| release | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |

## Command checks

| Case | Original | drive10 | Final | 95% interval | Observed target |
|---|---:|---:|---:|---:|---|
| no_second | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| early | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| late | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| cancel | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |

## Mode changes

| Case | Original | drive10 | Final | 95% interval | Observed target |
|---|---:|---:|---:|---:|---|
| idle_straight | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| idle_turn | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| idle_arc | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| straight_idle | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| straight_turn | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| straight_arc | 0/16 | 16/16 | 99/100 | 94.6%–99.8% | pass |
| turn_idle | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| turn_straight | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| turn_arc | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| arc_idle | 0/16 | 16/16 | 99/100 | 94.6%–99.8% | pass |
| arc_straight | 0/16 | 15/16 | 100/100 | 96.3%–100.0% | pass |
| arc_turn | 0/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |

## Additional transitions and stress tests

| Case | Original | drive10 | Final | 95% interval | Observed target |
|---|---:|---:|---:|---:|---|
| half_turn | 1/16 | 16/16 | 100/100 | 96.3%–100.0% | pass |
| fast_arc | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| inverted_arc | 0/16 | 16/16 | 97/100 | 91.5%–99.0% | pass |
| inverted_fast_arc | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| inverted_stop | 0/16 | 16/16 | 99/100 | 94.6%–99.8% | pass |
| inverted_reverse | 0/16 | 16/16 | 98/100 | 93.0%–99.4% | pass |
| run_stop | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| run_reverse | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| run_change | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| throttle | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |
| warm_inverted | 0/16 | 16/16 | 90/100 | 82.6%–94.5% | FAIL |
| inverted_directional | 0/16 | 16/16 | 91/100 | 83.8%–95.2% | FAIL |
| inverted_landing | 0/16 | 10/16 | 84/100 | 75.6%–89.9% | FAIL |
| inverted_session | 0/16 | 9/16 | 52/100 | 42.3%–61.5% | FAIL |
| walking_jump | 0/16 | 11/16 | 83/100 | 74.5%–89.1% | FAIL |
| turn_jump | 0/16 | 15/16 | 97/100 | 91.5%–99.0% | pass |
| arc_jump | 0/16 | 12/16 | 73/100 | 63.6%–80.7% | FAIL |
| run_landing | 0/16 | 0/16 | 0/100 | 0.0%–3.7% | FAIL |

Held-out trials used 47,993 worker seconds. 0 simulation errors counted as failures. The [compressed JSON Lines file](trials.jsonl.gz) contains the measurements and seeds for all three columns.
