# Powered locomotion results

Locked pilot **under15** · [build manifest](lock.json) · [full metrics](results.csv) · [raw trials](trials.jsonl.gz)

Stock and selected validation use the same 16 inputs per movement, including all failures. Final uses 100 previously reserved inputs per row. The speed goal for both builds is 2 m/s. Meter rows separately test 1 m/s. Short sprint rows retain the speed and tracking gates. They do not replace the longer runs.

Each movement needs 95 passes. The two-sided 95% Wilson interval shows sampling uncertainty. Input probes check command dispatch. Corners remain visible and were deferred. The three high rows repeat the same starts after the driver selects H, with an additional 1 m first-flight clearance gate. The stock pilot has one jump height.

| Movement | Group | Stock /16 | Selected /16 | Final /100 | 95% interval | ≥95 | Unsafe | Unrequested |
|---|---|---:|---:|---:|---|---|---:|---:|
| idle | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| turn | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| arc | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| analog | motion | 2 | 3 | 28 | 20.1%–37.5% | no | 0 | 0 |
| crawl | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| run | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 3 | 0 |
| stop | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| reverse | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| change | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| recovery | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| inverted | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| inverted_turn | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| inverted_run | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| session | motion | 14 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| walk0 | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| walk45 | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| walk90 | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| walk135 | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| walk180 | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| walk225 | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| walk270 | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| walk315 | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| standing | motion | 15 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| directional | motion | 16 | 16 | 99 | 94.6%–99.8% | yes | 0 | 0 |
| running | motion | 0 | 14 | 70 | 60.4%–78.1% | no | 0 | 0 |
| obstacle_standing | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 1 | 0 |
| obstacle_running | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 1 | 0 |
| landing_drive | motion | 16 | 16 | 99 | 94.6%–99.8% | yes | 0 | 0 |
| inverted_jump | motion | 16 | 16 | 98 | 93.0%–99.5% | yes | 0 | 0 |
| wall | motion | 3 | 16 | 91 | 83.8%–95.2% | no | 0 | 0 |
| no_second | input | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| early | input | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| late | input | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| brace | corner | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| climb | corner | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| brace_climb | corner | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| climb_brace | corner | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| jump_brace | corner | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| jump_climb | corner | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| wall_drive | motion | 6 | 16 | 86 | 77.9%–91.5% | no | 0 | 0 |
| cancel | input | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| release | corner | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| idle_straight | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| idle_turn | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| idle_arc | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| straight_idle | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| straight_turn | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| straight_arc | motion | 16 | 16 | 99 | 94.6%–99.8% | yes | 0 | 0 |
| turn_idle | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| turn_straight | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| turn_arc | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| arc_idle | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| arc_straight | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| arc_turn | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| half_turn | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| fast_arc | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| inverted_arc | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| inverted_fast_arc | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| inverted_stop | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| inverted_reverse | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| run_stop | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| run_reverse | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 1 | 0 |
| run_change | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 7 | 0 |
| throttle | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| warm_inverted | motion | 15 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| inverted_directional | motion | 14 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| inverted_landing | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| inverted_session | motion | 8 | 15 | 92 | 85.0%–95.9% | no | 0 | 0 |
| walking_jump | motion | 11 | 16 | 97 | 91.5%–99.0% | yes | 0 | 0 |
| turn_jump | motion | 16 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| arc_jump | motion | 11 | 16 | 99 | 94.6%–99.8% | yes | 0 | 0 |
| run_landing | motion | 0 | 6 | 33 | 24.6%–42.7% | no | 0 | 0 |
| inverted_wall | motion | 0 | 16 | 96 | 90.2%–98.4% | yes | 0 | 0 |
| inverted_no_second | input | 0 | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| sprint | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| inverted_sprint | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| meter | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| inverted_meter | motion | 0 | 0 | 0 | 0.0%–3.7% | no | 0 | 0 |
| high standing | high | — | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |
| high inverted_jump | high | — | 16 | 97 | 91.5%–99.0% | yes | 0 | 0 |
| high warm_inverted | high | — | 16 | 100 | 96.3%–100.0% | yes | 0 | 0 |

## Physical measurements

These are means across final trials with a recorded measurement, including failures. Speed is the average attained speed in driving segments or before a running jump. Flight uses the first supported departure only. The last column is the average trial peak.

| Movement | Speed m/s | Continuous tracking s | Rise m | Clearance m | Air s | Wall N·s | Average W | Peak W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| idle | 0.000 | 1.319 | — | — | — | — | 6.607 | 24.271 |
| turn | 0.004 | 1.132 | — | — | — | — | 7.627 | 24.645 |
| arc | 0.256 | 1.195 | — | — | — | — | 9.430 | 24.505 |
| analog | 1.072 | 0.381 | — | — | — | — | 37.215 | 302.789 |
| crawl | 0.122 | 1.617 | — | — | — | — | 6.610 | 24.426 |
| run | 1.609 | 0.045 | — | — | — | — | 67.605 | 639.821 |
| stop | 0.134 | 1.244 | — | — | — | — | 6.716 | 24.378 |
| reverse | 0.270 | 1.197 | — | — | — | — | 8.659 | 27.973 |
| change | 0.258 | 1.231 | — | — | — | — | 8.340 | 24.067 |
| recovery | -0.000 | 1.329 | — | — | — | — | 4.620 | 43.662 |
| inverted | 0.304 | 1.488 | — | — | — | — | 14.110 | 40.979 |
| inverted_turn | 0.009 | 1.245 | — | — | — | — | 10.752 | 40.966 |
| inverted_run | 1.383 | 0.040 | — | — | — | — | 59.979 | 1241.498 |
| session | 0.129 | 1.222 | — | — | — | — | 11.489 | 1016.781 |
| walk0 | 0.307 | 1.371 | — | — | — | — | 8.980 | 24.798 |
| walk45 | 0.304 | 1.480 | — | — | — | — | 8.776 | 24.765 |
| walk90 | 0.297 | 1.524 | — | — | — | — | 8.804 | 23.732 |
| walk135 | 0.291 | 1.400 | — | — | — | — | 8.954 | 24.616 |
| walk180 | 0.294 | 1.449 | — | — | — | — | 8.778 | 23.628 |
| walk225 | 0.297 | 1.497 | — | — | — | — | 8.739 | 25.123 |
| walk270 | 0.302 | 1.499 | — | — | — | — | 8.687 | 24.468 |
| walk315 | 0.306 | 1.503 | — | — | — | — | 8.692 | 24.040 |
| standing | — | — | 0.367 | 0.360 | 0.539 | — | 31.013 | 1678.538 |
| directional | — | — | 0.633 | 0.647 | 0.714 | — | 63.359 | 2601.318 |
| running | 1.989 | — | 0.174 | 0.118 | 0.269 | — | 41.206 | 5072.857 |
| obstacle_standing | — | — | 0.633 | 0.647 | 0.712 | — | 63.345 | 2597.702 |
| obstacle_running | 0.864 | — | 0.078 | 0.041 | 0.117 | — | 49.309 | 5024.367 |
| landing_drive | — | — | 0.633 | 0.646 | 0.714 | — | 65.899 | 2599.074 |
| inverted_jump | — | — | 0.328 | 0.363 | 0.525 | — | 25.910 | 1303.315 |
| wall | — | — | 0.115 | 0.129 | 0.250 | 1.873 | 22.017 | 1220.590 |
| no_second | — | — | 0.117 | 0.130 | 0.293 | — | 14.518 | 1218.410 |
| early | — | — | 0.109 | 0.120 | 0.274 | — | 14.430 | 1220.641 |
| late | — | — | 0.116 | 0.131 | 0.292 | — | 14.869 | 1218.952 |
| brace | — | — | — | — | — | — | 9.998 | 51.754 |
| climb | — | — | — | — | — | — | 10.210 | 45.117 |
| brace_climb | — | — | — | — | — | — | 11.481 | 46.782 |
| climb_brace | — | — | — | — | — | — | 10.277 | 41.292 |
| jump_brace | — | — | 0.118 | 0.137 | 0.310 | — | 15.602 | 1219.253 |
| jump_climb | — | — | 0.118 | 0.138 | 0.304 | — | 15.997 | 1219.530 |
| wall_drive | — | — | 0.114 | 0.122 | 0.241 | 1.467 | 23.561 | 1218.404 |
| cancel | — | — | 0.367 | 0.376 | 0.549 | — | 32.852 | 1680.410 |
| release | — | — | — | — | — | — | 11.597 | 53.932 |
| idle_straight | 0.130 | 1.274 | — | — | — | — | 7.405 | 24.621 |
| idle_turn | 0.002 | 1.280 | — | — | — | — | 7.003 | 23.712 |
| idle_arc | 0.127 | 1.256 | — | — | — | — | 8.009 | 24.604 |
| straight_idle | 0.126 | 1.249 | — | — | — | — | 6.612 | 24.245 |
| straight_turn | 0.138 | 1.216 | — | — | — | — | 8.141 | 25.108 |
| straight_arc | 0.265 | 1.195 | — | — | — | — | 9.050 | 25.035 |
| turn_idle | 0.002 | 1.164 | — | — | — | — | 6.447 | 24.709 |
| turn_straight | 0.137 | 1.157 | — | — | — | — | 8.114 | 25.229 |
| turn_arc | 0.134 | 1.123 | — | — | — | — | 8.699 | 25.953 |
| arc_idle | 0.131 | 1.192 | — | — | — | — | 7.383 | 25.124 |
| arc_straight | 0.267 | 1.207 | — | — | — | — | 9.174 | 25.840 |
| arc_turn | 0.135 | 1.178 | — | — | — | — | 8.714 | 25.908 |
| half_turn | 0.006 | 1.449 | — | — | — | — | 6.424 | 24.621 |
| fast_arc | 1.669 | 0.043 | — | — | — | — | 56.656 | 480.030 |
| inverted_arc | 0.262 | 1.173 | — | — | — | — | 14.597 | 47.586 |
| inverted_fast_arc | 1.231 | 0.035 | — | — | — | — | 54.311 | 1239.719 |
| inverted_stop | 0.128 | 1.237 | — | — | — | — | 10.373 | 42.059 |
| inverted_reverse | 0.269 | 1.169 | — | — | — | — | 13.071 | 45.439 |
| run_stop | 0.882 | 0.553 | — | — | — | — | 41.427 | 590.041 |
| run_reverse | 1.737 | 0.044 | — | — | — | — | 65.466 | 607.271 |
| run_change | 1.277 | 0.036 | — | — | — | — | 71.616 | 740.934 |
| throttle | 0.458 | 0.495 | — | — | — | — | 46.053 | 1022.762 |
| warm_inverted | — | — | 0.335 | 0.371 | 0.536 | — | 20.972 | 1297.243 |
| inverted_directional | — | — | 0.314 | 0.334 | 0.508 | — | 34.005 | 2187.862 |
| inverted_landing | — | — | 0.314 | 0.335 | 0.509 | — | 38.356 | 2187.178 |
| inverted_session | 0.138 | 1.215 | — | — | — | — | 14.692 | 2554.794 |
| walking_jump | — | — | 0.116 | 0.138 | 0.294 | — | 13.526 | 1230.970 |
| turn_jump | — | — | 0.150 | 0.206 | 0.356 | — | 14.479 | 474.646 |
| arc_jump | — | — | 0.117 | 0.137 | 0.297 | — | 13.991 | 1229.550 |
| run_landing | — | — | 0.176 | 0.120 | 0.272 | — | 54.431 | 5037.608 |
| inverted_wall | — | — | 0.272 | 0.208 | 0.429 | 1.646 | 37.798 | 3928.701 |
| inverted_no_second | — | — | 0.265 | 0.200 | 0.418 | — | 34.699 | 3932.128 |
| sprint | 1.959 | 0.041 | — | — | — | — | 60.997 | 496.102 |
| inverted_sprint | 0.795 | 0.005 | — | — | — | — | 56.198 | 1224.638 |
| meter | 0.867 | 0.155 | — | — | — | — | 37.733 | 296.147 |
| inverted_meter | 0.670 | 0.130 | — | — | — | — | 44.508 | 1586.868 |
| high standing | — | — | 0.963 | 1.018 | 0.876 | — | 57.657 | 5252.599 |
| high inverted_jump | — | — | 0.956 | 1.014 | 0.850 | — | 60.741 | 6743.513 |
| high warm_inverted | — | — | 0.987 | 1.046 | 0.876 | — | 44.814 | 6772.813 |

The CSV also includes mean slip, heading and lateral errors, tilt, joint clipping and second differences, load by leg, response and recovery, and peak draw across all trials. Driving metrics average the segments within each trial first. Bare recovery is the time of the longest stable tracking interval's start from the beginning of the trial. Launch recovery starts at first touchdown. Counts of landings, 1 m clearances and crossings use recorded flight measurements. Empty values mean the metric was unavailable. The compressed JSON Lines file contains all segment records.
