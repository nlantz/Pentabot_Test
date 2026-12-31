# Watch the jump, the push and the miss

From the [installed repository](../../README.md#ubuntu-setup) run any of
these commands. **Space** pauses, **L** slows playback, **F** changes
the camera and **V** restarts. Playback is read-only. Return to live
driving with `./drive-powered` in a fresh window.

```sh
./drive-powered --replay powerdrive/replays/high-standing-pass.json.gz
./drive-powered --replay powerdrive/replays/wall-pass.json.gz
./drive-powered --replay powerdrive/replays/wall-fail.json.gz
./drive-powered --replay powerdrive/replays/running-fail.json.gz
./drive-powered --replay powerdrive/replays/keys-inverted.json.gz
```

The 34 benchmark files are the first success and first failure in seed
order for each listed case where available. The [exporter](../evidence.py)
reruns the frozen physics and checks the recorded result against the raw
trial. Verification simulates a second time and compares every frame,
excluding the computer's inference time. Contact intervals are measured
at 1 kHz. A 1 ms interruption can be invisible in the 50 Hz replay.

| Test | First success | First failure | What to watch |
|---|---|---|---|
| High jump | [Upright](high-standing-pass.json.gz) | — | The lowest point clears the 1 m mark |
| High jump inverted | [Pass](high-inverted_jump-pass.json.gz) | [Miss](high-inverted_jump-fail.json.gz) | A 1 ms initial departure spoils the miss |
| High after settling inverted | [Pass](high-warm_inverted-pass.json.gz) | — | The driver waits before pressing J |
| Quick jump | [Upright](standing-pass.json.gz) | — | Compare airtime to the high jump on the same seed |
| Quick jump inverted | [Pass](inverted_jump-pass.json.gz) | [Miss](inverted_jump-fail.json.gz) | The first lift ends after 1 ms |
| Quick after settling inverted | [Pass](warm_inverted-pass.json.gz) | — | Same start as high mode |
| Directional | [Pass](directional-pass.json.gz) | [Miss](directional-fail.json.gz) | No supported takeoff recorded in the miss |
| Directional inverted | [Pass](inverted_directional-pass.json.gz) | — | Inverted leg configuration |
| Landing and driving | [Pass](landing_drive-pass.json.gz) | [Miss](landing_drive-fail.json.gz) | The miss never registers a supported takeoff |
| Walking jump | [Pass](walking_jump-pass.json.gz) | [Miss](walking_jump-fail.json.gz) | A foot touches down after just 1 ms |
| Turning jump | [Pass](turn_jump-pass.json.gz) | — | J while rotating |
| Arc jump | [Pass](arc_jump-pass.json.gz) | [Miss](arc_jump-fail.json.gz) | Look for the change of support at launch |
| Running jump | [Pass](running-pass.json.gz) | [Miss](running-fail.json.gz) | 2.065 m/s approach but only 1 ms of first flight |
| Running jump then drive | [Pass](run_landing-pass.json.gz) | [Miss](run_landing-fail.json.gz) | The miss flies for 340 ms but fails the return to driving |
| Wall jump | [Pass](wall-pass.json.gz) | [Miss](wall-fail.json.gz) | The miss has a valid push and a 1 ms first flight |
| Inverted wall jump | [Pass](inverted_wall-pass.json.gz) | [Miss](inverted_wall-fail.json.gz) | Similar miss with 2 ms in first flight |
| Push then drive | [Pass](wall_drive-pass.json.gz) | [Miss](wall_drive-fail.json.gz) | A valid push alone cannot establish a controlled return |
| No second press | [Upright](no_second-pass.json.gz) · [Inverted](inverted_no_second-pass.json.gz) | — | Reach and fall without commanding a push |
| Run | — | [Miss](run-fail.json.gz) | 45 ms of uninterrupted tracking against a 500 ms target |
| Short sprint | — | [Miss](sprint-fail.json.gz) | 37 ms of uninterrupted tracking |
| Obstacle from rest | — | [Miss](obstacle_standing-fail.json.gz) | 711 ms in flight without clearing the obstacle |
| Running obstacle | — | [Miss](obstacle_running-fail.json.gz) | The robot is already moving backward at J |

## Continuous driving

The [upright](keys-upright.json.gz) and [inverted](keys-inverted.json.gz)
recordings use generated keyboard events over 77.62 and 78.48 seconds
without resetting between movements. The inputs include turns, speed
changes, mistimed presses, cancels and braces. Each checks that the
pilot waits for commands. They are separate from the scored episodes.
