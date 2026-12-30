# Second-press and motor audit

Independent live trials, seeds 9900000–9900099 upright and
9910000–9910099 inverted. Each group uses the same 100
v1 approaches, with or without the deliberate second press. The initial
inverted pose reflects the driver's lateral input to preserve approach
direction. No adjustment to contacts, starting distance or button timing.
The inverted outcomes add no credit to the upright wall benchmark.

Touch counts attempts with any wall contact. Push counts entry to the wall
skill. Early counts wall skill entries before a second press. Hold counts
unrequested brace or climb. Coast measures the total number of 1 ms samples
in flight after a sensed touch and before any second press. Peak is the
largest absolute applied motor torque in those samples. This excludes
powered reaching before sensed contact, landing and resumption of driving.
A single-press pass checks dispatch only. Two presses require the frozen
physical wall-jump criteria. Target 95% in each row.

| Pilot | Start | Presses | Touch | Push | Early | Hold | Coast ms | Peak Nm | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| drive10 | upright | 1 | 100 | 0 | 0 | 0 | 5960 | 0.000000 | 100/100 |
| drive10 | upright | 2 | 100 | 52 | 0 | 0 | 1640 | 0.000000 | 11/100 |
| drive10 | inverted | 1 | 100 | 0 | 0 | 0 | 0 | 0.000000 | 0/100 |
| drive10 | inverted | 2 | 100 | 0 | 0 | 0 | 0 | 0.000000 | 0/100 |
| straight | upright | 1 | 100 | 0 | 0 | 0 | 5900 | 0.000000 | 100/100 |
| straight | upright | 2 | 100 | 52 | 0 | 0 | 1600 | 0.000000 | 12/100 |
| straight | inverted | 1 | 100 | 0 | 0 | 0 | 0 | 0.000000 | 0/100 |
| straight | inverted | 2 | 100 | 0 | 0 | 0 | 0 | 0.000000 | 0/100 |

Initial overlaps beyond roundoff 0. Total 4194 worker seconds. [Trial records](wall-audit.jsonl.gz)

Zero peak torque with zero coast samples is uninformative. Inverted
single-press trials failed the required launch and flight mode sequence,
even though neither pilot dispatched an unrequested wall action.
Inverted two-press attempts did not enter the wall skill. The independent
upright results below the main 25/100 result underline the variability.
Do not pool or substitute these measurements for the held-out scores.

## Inverted entry trace

Independent repeat of the same Drive10 approaches. Support means at least one latched switch. Flight refers to controller mode. Physical motion can leave the floor while a switch still reports contact. Counts overlap.

### 1 press input

* launched — 100/100
* flight — 0/100
* still supported at launch exit — 100/100
* launch to drive — 100/100
* free switch sample while launching — 0/100

### 2 press input

* launched — 100/100
* flight — 0/100
* still supported at launch exit — 100/100
* launch to drive — 100/100
* free switch sample while launching — 0/100
* second while launch — 74/100
* second with support — 75/100
* needs airborne reach and sensed front support — 100/100
* second while drive — 26/100

Repeat took 131.4 elapsed seconds on eight workers.
