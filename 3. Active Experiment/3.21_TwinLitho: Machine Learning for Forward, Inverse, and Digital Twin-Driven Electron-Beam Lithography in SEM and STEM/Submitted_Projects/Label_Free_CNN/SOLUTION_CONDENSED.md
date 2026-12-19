# The TwinLitho solution, condensed

The short version of `SOLUTION_EXPLAINED.md`. Section numbers in brackets refer to that document.

## The problem [1]

Given a target pattern, find a dose map (0 to 4 per pixel) that prints it. The simulator blurs the dose with a narrow core (1.1 nm) and a wide halo (13 nm), shifts it by the drift, scales it by the gain, and prints every pixel whose exposure is at least 1. The score is IoU: overlap of printed and target, divided by their union.

The blur, shift and gain are not noise. They are fixed, systematic effects: beam spot and forward scattering (core), backscatter from the substrate (halo), stage or beam drift (shift), and dose calibration (gain). The simulator has no randomness, which is why the effects can be compensated in advance.

## Why the baseline scores 0.32 [2]

"Physics 35" is the organizer's baseline: a physics optimizer with no ML that runs 35 gradient steps, aiming for an exposure of 1.4 inside the target and 0 outside. It only places dose inside the outline. The "Organizer ML" is a small ridge regression trained to copy Physics 35's dose maps. (Notebook: `TwinLitho.inverse` in section 1; `fit_regressor` and `predict` in section 4.) Features are 1.3 to 4.2 nm wide, so blur removes most of a small feature's peak exposure. Small features end up below the threshold and do not print at all: 85 of 300 fresh layouts print nothing.

## The four ideas

1. **Aim higher [3].** Raising the exposure goal from 1.4 to 2.2 doubles the score (0.32 to 0.70). Same algorithm, one number changed.
2. **Optimize what is scored [4].** Replace the exposure-matching loss with the error of the *printed* pattern, using a steep sigmoid as a smooth threshold. The optimizer can then put dose outside the outline to lift small features over the threshold, as proximity correction does. It prints every nominal layout: IoU 0.975, 295 ms per layout.
3. **Train a CNN through the simulator [5].** The simulator was rewritten in TensorFlow so gradients pass through it. A small network (5 layers, 107,000 weights) maps target to dose and is trained on the same printed-pattern loss. No labels are used: a label would be a "correct" dose map to copy, as the organizer's ML copies Physics 35. This CNN is never shown one. It learns from whether its own dose maps print, so it is not limited by any teacher. It matches the optimizer in one pass: IoU 0.968 in 12 ms, and 0.986 on bowties it never trained on. A warm-up loss term was needed at the start of training, or the network collapsed to zero dose.
4. **Measure the tool, then re-plan [8, 9].** Under a shifted process every method scores 0.2 to 0.4. The cause is drift: a perfect print displaced by the benchmark's drift error scores only 0.35 on features this small, so no dose map can fix it. The feedback step works in four moves: (a) expose one known calibration mark on the shifted tool, a dose-ramp pad whose printed edge reveals the gain and ramped lines of different widths whose cut-offs reveal the blur; (b) look only at its binary developed image; (c) fit the drift, gain and blur that make a simulated mark match it, in 0.1 s; (d) re-plan for the estimated tool. Drift is recovered exactly, gain within 0.6%, blur within 2.2%. It is done once per tool, not per layout.

## The drift ceiling

IoU of a perfect print that lands in the wrong place (validation layouts / bowties):

| Drift error | 1 px in x | 1 px in y | 2 px in x | 2 px in x, 1 px in y (public shift) |
|---|---|---|---|---|
| IoU | 0.645 / 0.860 | 0.748 / 0.889 | 0.413 / 0.743 | 0.375 / 0.743 |

One pixel is 0.5 nm. Small features lose far more than large bowties.

## Main results (mean IoU)

Rows are planning methods; columns are sets of test layouts. Held-out, Bowties and Process shift are the organizer's public benchmark. Fresh layouts are 300 unseen layouts scored once at the end. In the Process shift column the planner still assumes the nominal tool while a different tool does the scoring.

| Method | Held-out | Bowties | Process shift | Fresh layouts (300) | Time |
|---|---|---|---|---|---|
| Physics 35 (baseline) | 0.320 | 0.795 | 0.082 | 0.324 | 104 ms |
| Organizer ML | 0.207 | 0.794 | 0.097 | 0.181 | 1.7 ms |
| Physics 35, level 2.2 | 0.699 | 0.951 | 0.285 | 0.694 | 101 ms |
| Developed-pattern optimizer | 0.970 | 0.996 | 0.255 | 0.975 | 295 ms |
| **CNN** | 0.972 | 0.986 | 0.220 | 0.968 | 12 ms |
| CNN + 5 refinement steps | 0.976 | 0.993 | 0.221 | 0.974 | 29 ms |
| CNN robust (gain ±10%, blur ±15%) | 0.944 | 0.984 | 0.235 | 0.925 | 12 ms |

**With feedback** (separate protocol: uses one test exposure on the scored tool):

| Split | CNN, no feedback | CNN + feedback + 5 steps | Optimizer + feedback |
|---|---|---|---|
| Public process shift | 0.220 | 0.747 | 0.937 |
| Fresh process shift (300 layouts) | 0.314 | 0.869 | 0.945 |

**Other results**
- **Nominal vs robust CNN [7]:** the same network, trained differently. The nominal CNN's loss uses the nominal tool only; the robust CNN's loss is averaged over five tools spanning gain ±10% and blur ±15%, so it learns more conservative dose maps. Training over that range costs 0.03 to 0.04 at nominal and gains 0.015 to 0.036 under shift. Feedback helps far more, so the nominal CNN is the headline.
- **Digital twin [11]:** the CNN dose for a bowtie became a virtual recipe of 1,044 beam points. Planned IoU 0.9865 (the ideal dose map through the simulator), executed 0.9853 (the dose the virtual writer actually delivers after rounding dwell times to its 0.01 µs step and skipping points below the minimum dwell).

## Why the results can be trusted [10]

All tuning used separate validation layouts and three self-made shifted tools (devA, devB, devC: each with a different gain, blur and a 1-pixel drift error), never the organizer's shifted process. The method was then frozen and scored once on the public splits and on 300 fresh layouts, 100 fresh bowties and a new shifted process. Public and fresh numbers agree (CNN 0.972 and 0.968).

## Weak points [13]

- Without feedback, process shift is not solved, and the simple level-2.2 optimizer beats the CNN there.
- With feedback, the CNN with 5 steps trails the optimizer when the blur changes a lot.
- The CNN is tied to the process it was trained on.
- The simulator is simple (no resist chemistry, whole-pixel drift), and the calibration image is noise-free. This shows the approach in the twin, not on a real writer.

## The one-sentence version

Changing the loss from "match an exposure" to "print the pattern" lifted the physics optimizer from 0.32 to 0.97, a CNN trained through the simulator reproduces that 25 times faster without labels, and a one-exposure feedback step recovers most of what an unknown process shift takes away.
