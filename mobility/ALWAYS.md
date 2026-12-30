# Heading feedback at walking speed

The selected drive10 activates its additional integrated yaw correction after a
speed request above 0.38 m/s. Compare the exact same gains enabled from
the first decision. No fitting. The experiment is separate from the
selected model and does not evaluate any final seed.

Re-drive 128 new, matched upright routes with ten movements apiece, no
turn requests, random headings, stops and imperfect reversals between 0.18
and 0.36 m/s. Seeds 9600000–9600127 on the accelerated training plant.
End and peak are mean absolute heading errors relative to initial heading.
Gyro mismatch compares integrated 50 Hz body yaw with the actual heading
change. Speed error is the average norm of the body velocity error,
including stops. Wall counts drives reaching a wall.

| Mode | End ° | Peak ° | Gyro mismatch ° | Mean absolute yaw rad/s | Speed error m/s | Wall |
|---|---:|---:|---:|---:|---:|---:|
| Selected | 5.9274 | 6.6848 | 1.1144 | 0.0611 | 0.0476 | 0 |
| Always | 0.8231 | 2.1475 | 1.0486 | 0.0598 | 0.0481 | 0 |

Always-on had lower absolute ending error in 127/128 matched drives.

Live simulations of the same 16 development starts per case.
Gains and losses count individual trials changing status. Neither column
reports a new held-out result.

| Case | Selected | Always | Gained | Lost |
|---|---:|---:|---:|---:|
| idle | 16/16 | 16/16 | 0 | 0 |
| turn | 16/16 | 16/16 | 0 | 0 |
| arc | 16/16 | 15/16 | 0 | 1 |
| analog | 9/16 | 9/16 | 0 | 0 |
| crawl | 16/16 | 16/16 | 0 | 0 |
| run | 0/16 | 0/16 | 0 | 0 |
| stop | 16/16 | 16/16 | 0 | 0 |
| reverse | 16/16 | 16/16 | 0 | 0 |
| change | 16/16 | 16/16 | 0 | 0 |
| recovery | 16/16 | 16/16 | 0 | 0 |
| inverted | 16/16 | 16/16 | 0 | 0 |
| inverted_turn | 16/16 | 16/16 | 0 | 0 |
| inverted_run | 0/16 | 0/16 | 0 | 0 |
| session | 10/16 | 10/16 | 2 | 2 |
| walk0 | 16/16 | 16/16 | 0 | 0 |
| walk45 | 16/16 | 16/16 | 0 | 0 |
| walk90 | 16/16 | 16/16 | 0 | 0 |
| walk135 | 16/16 | 16/16 | 0 | 0 |
| walk180 | 16/16 | 16/16 | 0 | 0 |
| walk225 | 16/16 | 16/16 | 0 | 0 |
| walk270 | 16/16 | 16/16 | 0 | 0 |
| walk315 | 16/16 | 16/16 | 0 | 0 |
| standing | 16/16 | 16/16 | 0 | 0 |
| directional | 16/16 | 16/16 | 0 | 0 |
| running | 0/16 | 0/16 | 0 | 0 |
| obstacle_standing | 0/16 | 0/16 | 0 | 0 |
| obstacle_running | 0/16 | 0/16 | 0 | 0 |
| landing_drive | 16/16 | 16/16 | 0 | 0 |
| inverted_jump | 16/16 | 16/16 | 0 | 0 |
| wall | 4/16 | 4/16 | 0 | 0 |
| no_second | 16/16 | 16/16 | 0 | 0 |
| early | 16/16 | 16/16 | 0 | 0 |
| late | 16/16 | 16/16 | 0 | 0 |
| brace | 0/16 | 0/16 | 0 | 0 |
| climb | 0/16 | 0/16 | 0 | 0 |
| brace_climb | 0/16 | 0/16 | 0 | 0 |
| climb_brace | 0/16 | 0/16 | 0 | 0 |
| jump_brace | 0/16 | 0/16 | 0 | 0 |
| jump_climb | 0/16 | 0/16 | 0 | 0 |
| wall_drive | 2/16 | 3/16 | 1 | 0 |
| cancel | 16/16 | 16/16 | 0 | 0 |
| release | 0/16 | 0/16 | 0 | 0 |
| idle_straight | 16/16 | 16/16 | 0 | 0 |
| idle_turn | 16/16 | 16/16 | 0 | 0 |
| idle_arc | 16/16 | 16/16 | 0 | 0 |
| straight_idle | 16/16 | 16/16 | 0 | 0 |
| straight_turn | 16/16 | 16/16 | 0 | 0 |
| straight_arc | 16/16 | 15/16 | 0 | 1 |
| turn_idle | 16/16 | 16/16 | 0 | 0 |
| turn_straight | 16/16 | 16/16 | 0 | 0 |
| turn_arc | 16/16 | 15/16 | 0 | 1 |
| arc_idle | 16/16 | 16/16 | 0 | 0 |
| arc_straight | 15/16 | 16/16 | 1 | 0 |
| arc_turn | 16/16 | 13/16 | 0 | 3 |
| half_turn | 16/16 | 16/16 | 0 | 0 |
| fast_arc | 0/16 | 0/16 | 0 | 0 |
| inverted_arc | 16/16 | 16/16 | 0 | 0 |
| inverted_fast_arc | 0/16 | 0/16 | 0 | 0 |
| inverted_stop | 16/16 | 16/16 | 0 | 0 |
| inverted_reverse | 16/16 | 16/16 | 0 | 0 |
| run_stop | 0/16 | 0/16 | 0 | 0 |
| run_reverse | 0/16 | 0/16 | 0 | 0 |
| run_change | 0/16 | 0/16 | 0 | 0 |
| throttle | 0/16 | 0/16 | 0 | 0 |
| warm_inverted | 16/16 | 16/16 | 0 | 0 |
| inverted_directional | 16/16 | 16/16 | 0 | 0 |
| inverted_landing | 10/16 | 10/16 | 0 | 0 |
| inverted_session | 9/16 | 9/16 | 0 | 0 |
| walking_jump | 11/16 | 11/16 | 0 | 0 |
| turn_jump | 15/16 | 14/16 | 1 | 2 |
| arc_jump | 12/16 | 10/16 | 2 | 4 |
| run_landing | 0/16 | 0/16 | 0 | 0 |

On the [recorded keyboard timings](ROUTE.md) at key 2, always-on feedback
gave +1.56° ending heading with 1.93° peak error.
The development sweep took 13782.6 worker seconds. The experiment took
4153.6 elapsed seconds with 4 workers.
