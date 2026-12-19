# The TwinLitho solution, explained

A walk-through of what was built, why each step works, and how to defend it. Written for you, Christian: physics is assumed, ML terms are explained where they first appear. Section numbers in brackets, like [§12], point to sections of `TwinLitho_Challenge_CQuerrey.ipynb`.

## 1. The problem

**Forward model.** The simulator turns a dose map *d* (80 × 80 pixels, 0.5 nm each, values 0 to 4) into an exposure *E*:

E = F d = gain · shift( (1 − f) · G_core ∗ d + f · G_halo ∗ d )

- G_core is a Gaussian of σ = 1.1 nm (forward scattering and spot size).
- G_halo is a Gaussian of σ = 13 nm carrying a fraction f = 0.18 of the dose (backscatter).
- `shift` moves everything by a whole number of pixels (drift); nominal is (2, −1).
- A pixel prints if E ≥ 1.

**These are systematic effects, not noise.** The simulator has no randomness: the same dose map always gives the same print.

| Step in the simulator | Physical effect |
|---|---|
| Core blur (1.1 nm) | Finite beam spot plus forward scattering in the resist |
| Halo blur (13 nm, 18% of the dose) | Backscatter from the substrate: the proximity effect |
| Shift | A fixed offset between where the beam was aimed and where it landed (stage or beam drift) |
| Gain | Beam-current calibration or resist sensitivity being off by a fixed percentage |
| Threshold at 1 | Development: above the clearing dose the resist develops, below it does not |

Because they are systematic and known, they can be compensated in advance, which is the whole inverse problem. Real noise (shot noise, line-edge roughness, drift that varies during the write, noise in an SEM image) is not modelled. The "process shift" test is also systematic: a second tool with a different fixed gain, blur and drift that the planner is not told about.

F is linear. All the difficulty comes from two non-linear pieces: the dose bounds (0 ≤ d ≤ 4) and the hard threshold.

**Inverse problem.** Given a target mask *t* (1 inside the pattern, 0 outside), find *d* so that the printed pattern (E ≥ 1) equals *t*. The score is IoU, the overlap of printed and target divided by their union.

**Adjoint.** The simulator also provides F†, the transpose of F: blur with the same kernels, shift the opposite way. If a loss L depends on d only through E, then ∂L/∂d = F† (∂L/∂E). This is how every optimizer here gets its gradient, and it is the same idea as backpropagation in a neural network.

## 2. Why the baseline scores 0.32

**What "Physics 35" is.** The organizer's baseline planner: a physics-based optimizer with no machine learning, run for 35 steps. It minimizes ½‖F d − 1.4 t‖² plus a small dose penalty:

1. Start with dose 1.6 inside the target outline, 0 outside.
2. Simulate the exposure.
3. Compare it with the goal: 1.4 inside the target, 0 outside.
4. Use the adjoint to turn that error into a dose correction, add the dose penalty, clip to 0 to 4.
5. Repeat steps 2 to 4, 35 times in total.

In the notebook it is the `inverse` method of the `TwinLitho` class (section 1), and it is named "Physics 35" inside `benchmark()` (section 5).

**What the "Organizer ML" is.** A ridge regression with 6 weights (notebook section 4: `features`, `fit_regressor`, `predict`). It is trained to copy Physics 35's dose maps on 36 layouts, so Physics 35 is its teacher.

**Why it fails.**

- Features are 1.3 to 4.2 nm wide and the core blur is 1.1 nm. A narrow feature loses most of its peak exposure to blur.
- The goal "1.4 inside, 0 outside" cannot be met for a narrow feature. Least squares then settles for a compromise that often peaks below 1, and nothing prints at all.
- Example [§16]: 1.7 nm dots. Even with the dose at the cap of 4 inside the outline, peak exposure is 0.85. IoU is 0.
- On 300 fresh layouts the baseline prints nothing on 85 of them.

The underlying issue: exposure error is a stand-in for the score, and a poor one. A print can be perfect with exposures of 3 inside and 0.9 outside, which this loss rates as terrible.

## 3. Step 1: raise the exposure target [§10]

The simplest fix is to aim higher than 1.4. A sweep on validation layouts:

| Target level | 1.4 | 1.8 | 2.0 | 2.2 | 2.4 | 2.8 |
|---|---|---|---|---|---|---|
| Validation IoU | 0.322 | 0.661 | 0.745 | 0.802 | 0.757 | 0.688 |

Too low and small features miss the threshold; too high and exposure spills over the edges, so features print too wide. The optimum is 2.2. This is still the baseline algorithm with one number changed, and it more than doubles the score.

## 4. Step 2: optimize the developed pattern [§11]

**Idea.** Put the threshold inside the loss. A hard threshold has zero gradient everywhere, so it is replaced by a steep sigmoid:

s = σ(c · (E − 1)),  L = mean[(s − t)²]

- σ is the logistic function; s is a soft "printed" map between 0 and 1.
- c is the contrast. Large c approaches the hard threshold.
- The loss only cares which side of the threshold each pixel is on. An exposure of 3 inside the pattern costs nothing.

**Gradient.** By the chain rule,

∂L/∂d ∝ F† [ 2 (s − t) · c · s (1 − s) ]

The factor s(1 − s) is non-zero only near the threshold, so the gradient concentrates on pixels close to the printed edge: exactly the pixels that decide the IoU.

**Three practical details.**

1. **Start point.** Where nothing prints, s ≈ 0 and s(1 − s) ≈ 0: no gradient. So the optimizer starts from the level-2.2 solution of Step 1, which already prints most of the pattern.
2. **Contrast ramp.** c rises from 4 to 12 over the run. Low contrast at first gives gradient over a wider band; high contrast at the end matches the real threshold.
3. **Adam.** A gradient-descent variant that keeps running averages of the gradient and of its square and scales each pixel's step by them. It copes well with gradients that differ greatly in size between pixels. After each step the dose is clipped to [0, 4] ("projected").

**Why it wins.** It is free to put dose *outside* the outline. Around a small dot it builds a slightly larger, hot spot so the exposure crosses 1 exactly at the target's edge. This is proximity-effect correction, discovered by the optimizer. Result: validation IoU 0.981, nothing unprinted; 0.975 on 300 fresh layouts. Cost: 60 steps, about 295 ms per layout.

## 5. Step 3: a CNN trained through the simulator [§12]

**What the network is.** A convolutional neural network (CNN) is a stack of learned image filters.

- Each layer slides 32 small filters (5 × 5 pixels) over its input and applies ReLU (negative values set to 0).
- There are 5 such layers, then one output layer producing a single image, passed through `4·sigmoid` so the dose is always between 0 and 4.
- It has 106,561 adjustable weights. It is "fully convolutional": the same filters are applied everywhere, so it learns local rules ("at a convex corner, add dose") instead of memorizing layouts. That is why it works on bowties it never saw.

**Inputs.** Four images: the target; the target blurred by the core kernel; the target blurred by the halo kernel; and the adjoint F† t.

- Six 5 × 5 layers can see a neighbourhood of 25 pixels (12.5 nm). The halo is far wider, so the network could not work out the backscatter background by itself. The halo-blurred channel gives it that information directly.
- The adjoint channel carries the nominal drift, so the network knows where the dose must go to land on target.

**Training without labels.** This is the central idea.

- A *label* is the correct output supplied with a training input. In the MNIST exercises the input is an image of a digit and the label is which digit it is; the network learns to reproduce the labels.
- Here a label would be "the correct dose map for this target", which nobody knows in advance. The organizer's "ML" gets its labels from Physics 35 (the line `label, _ = nominal.inverse(mask)` in `fit_regressor`) and learns to copy them. It can never be better than its teacher, and its teacher scores 0.32.
- Here the simulator was rewritten in TensorFlow [§12, `tf_forward`]. TensorFlow records every operation and can differentiate through it. So the chain is: target → CNN → dose → simulator → soft developed pattern → loss, and the gradient of the loss flows all the way back to the network's weights.
- The network is therefore trained on the *outcome* (does it print?), with the loss of Step 2. "No labels" means exactly this: the CNN is never shown a correct dose map. It needs only target patterns, which `geometry` generates for free, and the simulator. This is often called physics-informed or simulator-in-the-loop training.
- The price is that the simulator must be differentiable. With a real writer, or a simulator that cannot be differentiated, labels or another training method would be needed.
- The TensorFlow simulator was checked against the original to within 1e-4, and all scoring uses the original.

**The warm-up term.** The first attempt collapsed: the network output zero dose everywhere and stayed there, because (as in Step 2) nothing printing means no gradient. The fix is an extra loss term, ‖E − 2.2 t‖², which always has a gradient. It is faded out linearly over the first 30% of training, after which the developed-pattern loss works alone.

**Training vocabulary.** 900 layouts (seeds 1000 to 1299). A *batch* is 16 layouts processed together before one weight update. An *epoch* is one pass through all 900. Training ran 30 epochs, about 17 minutes on your laptop CPU. The *learning rate* (step size for the weights) was 1e-3, dropped to 3e-4 for the last 20% of epochs.

**Result.** IoU 0.968 on 300 fresh layouts and 0.986 on bowties, in 12 ms. The optimizer needs 295 ms for 0.975. The network has learned to do in one pass what the optimizer does in 60 iterations; this is called *amortized* optimization.

## 6. Hybrid: CNN plus a few physics steps [§12, `cnn_refined`]

Start the Step 2 optimizer from the CNN's dose and run only 5 steps. At nominal this adds +0.004 to +0.007 IoU for 17 ms. The gain is small because the CNN is already close. The hybrid matters more in section 9, where the process differs from the one the CNN was trained on.

## 7. Robust CNN and the process window [§12, §13]

- The **nominal CNN** is trained with the loss evaluated on the nominal process only.
- The **robust CNN** has the same architecture and data, but its loss is averaged over five processes: nominal and the four corners of gain ±10%, core blur ±15% (the range you chose). A dose map only scores well if it prints on all five.
- Everything else is identical. At prediction time both networks see only the target and the nominal settings; neither knows what the real tool is doing. Neither is trained for drift error.
- The nominal CNN learns dose maps tuned tightly to one tool. The robust CNN learns more conservative maps with extra margin, so features still print when the tool delivers less dose or a wider beam than expected.
- Outcome: about 0.03 to 0.04 lower at nominal, 0.015 to 0.036 higher under the shifted processes. Its mean dose is higher (0.54 against 0.47): it buys margin with extra dose.
- `process_window.png` shows IoU against gain and against blur with no drift error. The robust curve is flatter and lower at the centre: the classic trade between best-condition fidelity and latitude.

The nominal CNN is the headline because the feedback step (section 9) handles process change far better than robust training does.

## 8. Why process shift is hard: the drift ceiling [§13]

On the shifted splits every method scores between 0.2 and 0.4. Gain and blur explain only part of it.

- The planner assumes drift (2, −1). The public shifted tool has (4, 0). The print lands 2 pixels (1 nm) right and 1 pixel up of where it was aimed.
- Take a *perfect* print and displace it by that amount: its IoU with the target is 0.351 on the public layouts. For a 2 nm line moved by 1 nm, half the print is off target.
- So 0.35 is roughly the best any nominal-only planner can expect, however good its dose map. A planner that prints fatter features overlaps more after displacement, which is probably why the simple level-2.2 optimizer (0.285) beats the sharper CNN (0.220) here.

**The drift-ceiling table.** Take the target as a "perfect print", move it by a drift error, and score it against the target. No dose shaping is involved; the print is flawless and only lands in the wrong place.

| Drift error (1 px = 0.5 nm) | Validation lines, dots, rings (24) | Validation bowties (4) |
|---|---|---|
| 1 px in x | 0.645 | 0.860 |
| 1 px in y | 0.748 | 0.889 |
| 1 px in x and y | 0.557 | 0.826 |
| 2 px in x | 0.413 | 0.743 |
| 2 px in x, 1 px in y (the public shift) | 0.375 | 0.743 |

- Each number is roughly the best a nominal-only planner can do under that drift error.
- Bowties suffer less because they are large: moving a 10 nm shape by 0.5 nm loses little of it, moving a 2 nm line by 0.5 nm loses a quarter.
- x is worse than y in the first column because vertical lines are fully exposed to sideways drift.
- The last two bowtie values are identical. That is geometry, not a bug: each bowtie half is a wedge, and once it has moved 2 px along its axis, one extra pixel sideways leaves the moved wedge inside the original.
- It is a ceiling for prints that match the target exactly. A planner that prints fatter features can overlap slightly more after displacement, at a cost to its nominal score.

This is a finding in itself: on nanometre features, pattern placement, not dose shaping, limits robustness.

## 9. Feedback extension: measure, then re-plan [§14]

The challenge card lists drift compensation and feedback as the advanced extension.

**Calibration mark.** A known dose map with two parts:
- A wide pad whose dose ramps from 0.6 to 2.4 across its width. The pad prints only where dose × gain exceeds the threshold, so the *position of the printed edge* encodes the gain.
- Five lines 1, 2, 3, 4 and 6 pixels wide, each with dose ramping from 1 to 4 along its length. Narrow lines need more dose to print when the beam is more blurred, so *where each line starts printing* encodes the blur.
- The layout is asymmetric, so its position gives the drift unambiguously.

**Estimation.** Only the binary developed image of the mark on the shifted tool is used, as an SEM image would provide. For each candidate (blur, gain) the mark is simulated; a cross-correlation by FFT finds the best shift and the number of mismatching pixels. A coarse grid followed by a fine grid finds the best triple in 0.1 s. On the public shifted process it returned gain 0.865 (true 0.87), core 1.320 (true 1.35) and the exact drift.

**Compensation.**
- *Optimizer + feedback:* run the Step 2 optimizer with the estimated process as its model.
- *CNN + feedback:* shift the CNN's dose by the drift error and scale by the gain ratio. This fixes drift and gain but not blur.
- *CNN + feedback + refine 5:* then 5 optimizer steps on the estimated process to adapt to the blur.

**Result on the public shift:** 0.220 → 0.439 → 0.747 for the CNN route, 0.937 for the optimizer. On 300 fresh layouts: 0.314 → 0.607 → 0.869, and 0.945.

**Why it is reported separately.** The benchmark rule is that the planner sees only nominal settings. Feedback uses one measurement from the scored tool, so it is a different protocol and has its own table.

**Once per tool, not per layout.** One calibration exposure serves every layout written afterwards, as long as the tool does not change. The method never reads the tool's true settings, only the developed image of the mark.

**Assumptions.** Noise-free image, whole-pixel drift, halo unchanged from nominal.

## 10. How the evaluation was kept honest

| Data | Seeds | Used for |
|---|---|---|
| CNN training | 1000 to 1299 | Fitting network weights |
| Validation | 300 to 307, bowties 300 to 303, three self-made shifted processes | Every design choice |
| Public test | 100 to 103, bowties 200 to 207, public shift | Scored once, at the end |
| Fresh test | 400 to 499, bowties 400 to 499, new shift | Scored once, at the end |

**The development shifts (devA, devB, devC).** Three made-up shifted tools, so robustness could be tested without touching the organizer's shifted process (gain 0.87, blur 1.35, drift (4, 0)):

| | Gain | Core blur (nm) | Drift (px) | Drift error | What it tests |
|---|---|---|---|---|---|
| Nominal | 1.00 | 1.10 | (2, −1) | none | |
| devA | 0.92 | 1.25 | (3, −1) | 1 px in x | Weaker, blurrier tool with sideways drift |
| devB | 1.08 | 1.00 | (1, −2) | 1 px in x and y | Stronger, sharper tool with diagonal drift |
| devC | 0.90 | 1.20 | (2, 0) | 1 px in y | Weaker, blurrier tool with vertical drift |

They appear in notebook sections 13 and 14 and are not part of the final benchmark. The "fresh" shift (gain 0.91, blur 1.28, drift (1, 1)) is a fourth, separate tool that was fixed before the final run and never used for development.

- Every choice (level 2.2, optimizer settings, network size, warm-up, feedback design) is a form of tuning. Tuning against test data makes scores look better than they are.
- You had already seen the public baseline scores by running the organizer notebook, which the rules require disclosing. The fresh splits answer that: they were defined before the final run and never touched.
- Public and fresh results agree (CNN 0.972 and 0.968), which is the evidence that nothing was over-fitted to the public layouts.
- After the final run the method was frozen.

## 11. Digital twin [§17]

The v2 engine converts a dose map into instructions for a virtual writer.

- Dose → charge → dwell time, using a 10 pA beam and a 300 µC/cm² threshold dose. Full dose (4.0) is 0.3 µs per pixel.
- **Planned IoU (0.9865):** the CNN's dose map goes straight into the simulator, as if the writer delivered exactly the requested dose at every pixel.
- **Executed IoU (0.9853):** the dose map is first converted into a beam recipe, and the dose the virtual writer actually delivers goes into the simulator.
- The delivered dose differs because of three instrument limits:
  - *Dwell quantization.* Dwell times come in steps of 0.01 µs, so only about 30 dose levels exist and every pixel is rounded to the nearest one.
  - *Minimum dwell.* Pixels whose dose rounds to less than one step are skipped: 5,356 points, almost all near-zero background.
  - *Maximum dwell.* Doses above the limit would be clipped. None were.
- The gap of 0.0012 is the fidelity lost in going from an ideal dose map to an executable recipe; the dose RMSE between the two maps is 0.018. A coarser dwell step would widen it.
- 1,044 beam points, serpentine scan, 257 µs.

## 12. Final numbers

Each number is the mean IoU of one method (row) on one set of layouts (column). Time is per layout.

| Method | Held-out | Bowties | Process shift | Fresh layouts (300) | Fresh bowties (100) | Fresh shift (300) | Time |
|---|---|---|---|---|---|---|---|
| Uniform | 0.129 | 0.652 | 0.003 | 0.124 | 0.653 | 0.052 | 0.01 ms |
| Physics 35 (baseline) | 0.320 | 0.795 | 0.082 | 0.324 | 0.794 | 0.156 | 104 ms |
| Organizer ML | 0.207 | 0.794 | 0.097 | 0.181 | 0.796 | 0.123 | 1.7 ms |
| Physics 35, level 2.2 | 0.699 | 0.951 | 0.285 | 0.694 | 0.951 | 0.386 | 101 ms |
| Developed-pattern optimizer | 0.970 | 0.996 | 0.255 | 0.975 | 0.996 | 0.318 | 295 ms |
| CNN | 0.972 | 0.986 | 0.220 | 0.968 | 0.986 | 0.314 | 12 ms |
| CNN + refine 5 | 0.976 | 0.993 | 0.221 | 0.974 | 0.992 | 0.316 | 29 ms |
| CNN robust | 0.944 | 0.984 | 0.235 | 0.925 | 0.984 | 0.350 | 12 ms |

**The columns.**

| Column | Layouts | Tool used for scoring |
|---|---|---|
| Held-out | 12 lines, dots, rings (seeds 100 to 103) | Nominal, the tool the planner assumes |
| Bowties | 8 bowties (seeds 200 to 207) | Nominal |
| Process shift | The same 12 as Held-out | The organizer's shifted tool |
| Fresh layouts | 300 new lines, dots, rings (seeds 400 to 499) | Nominal |
| Fresh bowties | 100 new bowties | Nominal |
| Fresh shift | The same 300 fresh layouts | A second shifted tool, fixed before scoring |

The first three are the organizer's public benchmark. The last three repeat the same tests on unseen data and are larger, so their means are more reliable. In both shift columns the planner still assumes the nominal tool.

**The rows.** The first three are what was supplied (uniform dose, Physics 35, the organizer's ridge regression). The other five are this work: the baseline with its goal raised to 2.2, the new optimizer, the nominal CNN, the CNN with 5 optimizer steps, and the robust CNN.

**How to read it.**

1. Nominal fidelity rose from about 0.32 to about 0.97 (read down Held-out or Fresh layouts).
2. The CNN matches the optimizer at a fraction of the time: 0.968 against 0.975, 12 ms against 295 ms.
3. Bowties are easier for every method because they are large; even uniform dose scores 0.65. The CNN's 0.986 matters because it never trained on bowties.
4. The shift columns are low for every method. That is the drift ceiling of section 8.
5. In the shift columns the ranking flips: level 2.2 is best, then the robust CNN. Planners that use more dose and print slightly fatter features tolerate a displaced, weaker exposure better.
6. Not in this table: feedback results (section 9, separate protocol) and missing layouts. The baseline prints nothing on 4 of 12 held-out and 85 of 300 fresh layouts; the optimizer and CNN print all 420 nominal layouts.

## 13. Weak points, stated plainly

- **Process shift without feedback is not solved**, and the CNN is not the best method there.
- **CNN + feedback + 5 steps trails the optimizer** (0.747 against 0.937 on the public shift). Five steps are not enough when the blur changes by 16 to 23%. The worst fresh layout scores 0.133.
- **Rings are the hardest family** for the CNN (0.935, against 0.997 for lines), as are partial features at the field edge.
- **The CNN is tied to one process.** A new tool means retraining (17 minutes) or relying on refinement.
- **The simulator is simple.** No resist chemistry, thickness or charging; drift in whole pixels; a noise-free calibration image. The work shows the approach in the twin, not on a real writer.

## 14. Questions a judge might ask

**Is this really ML if there are no labels?** Yes. The network's weights are learned from data by gradient descent; the supervision comes from the simulator's outcome instead of from example answers.

**Why not train on the optimizer's dose maps?** That caps the network at the optimizer's quality and inherits its errors. Training through the simulator optimizes the quantity that is scored.

**Why does a network trained on lines, dots and rings work on bowties?** It is fully convolutional and learns local dose rules for edges and corners, plus the halo background from an input channel. Bowties are made of the same local structures.

**Why is the optimizer still in the submission?** It is the physics reference of equal loss, it supplies the refinement steps, and with feedback it is the most accurate method.

**Did you tune on the test set?** No. Tuning used validation seeds and self-made shifts; the fresh 300-layout evaluation confirms the public numbers.

**What would you do with more time?** Condition the CNN on gain, blur and drift so feedback needs no refinement; add noise and sub-pixel drift to the calibration step; train on a wider family of shapes.

## 15. Where things are

| Item | Location |
|---|---|
| Notebook | `TwinLitho_Challenge_CQuerrey.ipynb` (sections 9 to 17 are yours) |
| Physics 35 | Section 1: `TwinLitho.inverse`. Named in section 5, `benchmark()` |
| Organizer ML | Section 4: `features`, `fit_regressor`, `predict`. Named in section 5 |
| Your copy of the baseline with adjustable goal | `inverse_v`, near the top of the notebook |
| New optimizer, CNN, feedback | Section 11 `inverse_dev`; section 12 `train_cnn`, `get_cnn`; section 14 `calibration_mark`, `estimate_process`, `cnn_compensated` |
| CNN weights | `models/` |
| Per-layout results | `results/benchmark_cquerrey.csv` |
| Figures | `results/figures/` |
| Digital-twin files | `results/v2_cquerrey/` |
| Formal report, summary, run instructions, video script | `REPORT.md`, `SUMMARY.md`, `README.md`, `VIDEO_SCRIPT.md` |
