# Learning dose maps through the simulator: a label-free CNN for inverse electron-beam lithography

**Challenge 3.21 TwinLitho. Christian Querrey, ML for Microscopy Hackathon 3, December 2026**

## Result

A small CNN predicts an electron-dose map from a target nanostructure in 12 ms and prints it with IoU 0.97 in the TwinLitho simulator. The supplied 35-step physics optimizer reaches 0.32 in 104 ms, and leaves more than a quarter of the layouts completely unprinted. The CNN was trained without any labelled dose maps, and it scores 0.986 on bowtie nanocavities, a geometry it never saw.

| Method | Held-out layouts | Unseen bowties | Process shift | 300 fresh layouts | Time per layout |
|---|---|---|---|---|---|
| Uniform dose | 0.129 | 0.652 | 0.003 | 0.124 | 0.01 ms |
| Physics optimizer, 35 steps (baseline) | 0.320 | 0.795 | 0.082 | 0.324 | 104 ms |
| Supplied ML (ridge regression) | 0.207 | 0.794 | 0.097 | 0.181 | 1.7 ms |
| Our physics optimizer | 0.970 | 0.996 | 0.255 | 0.975 | 295 ms |
| **Our CNN** | **0.972** | **0.986** | 0.220 | **0.968** | **12 ms** |
| Our CNN + 5 physics refinement steps | 0.976 | 0.993 | 0.221 | 0.974 | 29 ms |

Mean IoU. The first three columns are the public benchmark. The simulator and scoring code are unchanged.

## Why the baseline fails

The benchmark features are 1.3 to 4.2 nm wide and the beam's core blur is 1.1 nm, so a small feature loses most of its peak exposure. The baseline asks for an exposure of 1.4 inside the target and zero outside, against a printing threshold of 1, and it only places dose inside the outline. For a 1.7 nm dot the peak exposure then reaches 0.85 even at the maximum dose: nothing prints. Raising the exposure target to 2.2 already doubles the score (0.32 to 0.70).

## Method

1. **Optimize what is scored.** The loss is the error of the *developed* pattern, using a smooth threshold, not the error of the exposure. This lets the optimizer put dose outside the outline to lift small features over the threshold, as proximity-effect correction does on a real writer. Used directly as a physics optimizer, it prints every nominal test layout.
2. **Train a CNN through the physics.** The simulator (two-Gaussian blur, drift, gain) was rewritten in TensorFlow so that gradients flow through it. The CNN's dose map goes through this differentiable simulator and the same loss, so no optimizer-generated labels are needed and the network cannot inherit an optimizer's mistakes. Its inputs are the target and three physics channels: the target blurred by the core and halo kernels and its adjoint. The network has 107,000 weights and trains in 17 minutes on a laptop CPU.
3. **Hybrid refinement.** A few optimizer steps starting from the CNN dose close the remaining gap to the optimizer at one tenth of its time.

## Robustness and what limits it

- **Process window.** A second CNN, trained over gain ±10% and blur ±15%, gives up 0.03 to 0.04 IoU at nominal to gain 0.015 to 0.036 under shift, the familiar trade between best-condition fidelity and process latitude.
- **Drift is the real limit.** Under the shifted process every method scores below 0.4. The reason is geometric: a *perfect* print displaced by the benchmark's drift error (1 nm in x, 0.5 nm in y) scores only 0.35 on features this small. No dose map planned at nominal can correct a drift it does not know.
- **Feedback closes the loop.** As the advanced extension, one simulated test exposure of a calibration mark (a dose-ramp pad and ramped lines) is developed on the shifted tool. From its binary image alone, drift is recovered exactly, gain within 0.6% and blur within 2.2%, in 0.1 s. Re-planning with this estimate raises the public process-shift score from 0.22 to 0.75 for the CNN with 5 refinement steps and to 0.94 for the optimizer (0.87 and 0.95 on 300 fresh layouts). This table is reported separately because it uses a measurement from the scored tool.

## Digital twin

The CNN dose map for a bowtie was exported, converted to a virtual-instrument recipe (1,044 beam positions, dwell times, serpentine scan, blanking) and executed on the virtual writer: planned IoU 0.9865, executed 0.9853, dose RMSE 0.018, no clipped points, 257 µs.

## Honest limits

- Without feedback, the simple tuned optimizer (exposure target 2.2) beats the CNN under process shift (0.285 against 0.220).
- With feedback, CNN + 5 steps trails the full optimizer when the blur changes by more than 15%.
- The simulator has no resist chemistry, thickness or charging, and the feedback step assumes a noise-free image and whole-pixel drift. These results show the approach works in the twin, not yet on a real writer.

## Evaluation discipline

All tuning used separate validation layouts and self-made shifted processes. Because the public baseline scores were visible during development, the method was frozen and then scored once on 300 fresh layouts, 100 fresh bowties and a new shifted process; those numbers agree closely with the public ones.

**Code:** https://github.com/christian-querrey/twinlitho-dose-cnn. Notebook `TwinLitho_Challenge_CQuerrey.ipynb` reproduces everything in about 20 minutes on a CPU.
