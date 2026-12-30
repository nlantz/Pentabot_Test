# Drive the spider

From the repository root run `./drive-spider` using the local Python environment.
Use `./drive-spider --inverted` for an inverted start or
`./drive-spider --scene obstacle` to drive in the configured obstacle arena.

The current development default is `rebound2`. The controller has limited
jump height, intermittent floor contact at speed and unreliable wall and corner
maneuvers. The evaluation is in progress. No final result has been claimed.

| Input | Request |
|---|---|
| W, A, S, D | Move along the white forward axis, left, backward or right in the body frame |
| 1, 2, 3 | Keyboard speed of 0.12, 0.30 or 1.00 m/s. The default is 1.00 |
| + and − | Change keyboard speed by 0.05 m/s |
| Q, E | Turn, optionally while translating |
| J | Jump from support, with the movement stick setting the direction |
| Release J and press it again in flight | Attempt a wall push on the reaching side |
| Hold B or C | Brace or climb toward the stick direction |
| X | Cancel |
| Space, L, F | Pause, slow time, change camera |
| R, V | Start a new drive, play the current recording |

Start with **2** for walking. Release movement keys to stop. The analog gamepad
retains the existing profile and speed range. There is no navigation to walls,
snap-to-corner, automatic wall jump or automatic bracing. Tip switches cannot
label the surface. A badly timed second press can fail. The controller uses
encoders, binary switches, gravity direction and angular velocity.

The [journal](JOURNAL.md), [compute ledger](COMPUTE.md), [development matrix](DEVELOPMENT.md)
and [physical estimates](LIMITS.md) explain the experiments. The original
robot and policy are under [v1](v1). All scores come from the live stepping
path, with separate accelerated training probes.

To inspect a recorded trajectory, for example, run
`./drive-spider --replay mobility/replays/puppet3-walk0-0-pass.json.gz`.
Each replay names its actual controller. These are saved states from physical
rollouts. The live driver consumes input and sensor readings only.
