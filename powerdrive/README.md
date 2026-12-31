# Powered jumps

[Setup](../README.md#ubuntu-setup) · [Lab journal](JOURNAL.md) · [Frozen targets](rules.json) · [Stock results](../mobility/MATRIX.md)

```sh
./drive-powered
```

**Try a jump first.** Let the feet settle, tap **H** until the display
says HIGH, then press **J**. Wait for touchdown. Hold **W** to walk,
tap **J** again and release W during the jump. The second jump uses the
moving takeoff. Try **L** for slow motion and **V** to watch the replay.

**For a wall jump**, approach a wall on foot at the default speed.
Press and release **J** as the front foot reaches the wall. Keep the
direction held and tap **J** again in flight, roughly a fifth of a
second after the first press. A single press lets the legs reach out
and the spider fall. The driver has to supply the second edge. A foot
needs real contact to transmit the push. Avoid holding the key down
while waiting for the push.

| Input | Request |
|---|---|
| W A S D, Q E | Move relative to the arrow, turn |
| 1, 2, 3, 4 | 0.12, 0.30, 1.00, 2.00 m/s |
| + or − | Adjust by 0.05 m/s |
| H | Select quick or high for a jump from rest |
| J | Jump, or attempt a wall push during a directed jump |
| B, C, X | Hold to brace, hold to climb, cancel |
| Space, R | Pause or resume, reset |
| F, L, V | Camera, slow motion, replay |

The HUD shows the speed **requested**. A connected gamepad provides
continuous input. To return to the keyboard, disconnect the gamepad.
After a focus pause use a fresh movement key or Space. A manual
pause requires Space.

```sh
./drive-powered --inverted
./drive-powered --scene obstacle
./drive-spider
```

The last command runs the original stock controller.

## What changed

The experimental simulator allows higher voltage and current, with
winding losses charged to a common electrical budget. These settings
are for simulation. The model cannot tell you whether physical motors,
batteries, gearing or legs could survive them. Every maneuver uses
the same masses, geometry, grip, gravity and collisions as the stock
build. The controller sees only the IMU, joint encoders, tip switches
and driver commands.

The original standing-jump check requires controlled takeoff and
landing. In addition, [high mode](vertical.json) requires the lowest
part of the spider to clear a metre on that first flight. Crossing
the obstacle requires the full footprint to stay above the obstacle
for the entire overlap under a 1.22 m roof. A peak height cannot
establish a crossing. Likewise the 2 m/s test requires sustained
tracking with support, low slip and controlled heading. A fast burst
can still fail it.
