# Challenge 2: automatic alignment from physics, measured in closed loop

`submission.py` defines `align(tem, task)` for both tasks. It needs only numpy, scipy and scikit-image, uses no
trained model, and reaches the microscope only through the sealed interface (`set`, `aberrations`, `acquire`,
`analyze`, `state`).

```bash
cd TEM-view-hackathon-2026/challenges/02-auto-alignment
python evaluate.py ../../../solution/submission.py --seeds 1-10
```

## Results

All numbers come from the official `evaluate.py`. Leaderboard = mean of the two task means.

| Seeds | TEM focus/stig | Corrector | Leaderboard | Acquisitions per episode (TEM / corrector) |
| --- | --- | --- | --- | --- |
| dev 1–10 | **99.9** | **100** | **100.0** | 15 (max 20) / 37 (max 50) of 60 / 150 |
| 300–339 (TEM), 400–449 (corrector), used in variant comparisons | 99.925 (37 × 100, 3 × 99) | 100 (50 / 50) | 99.9625 | 15.3 / 40.8 (max 21 / 70) |
| Fresh local replay, 7001–7030 (TEM), 7001–7010 (corrector) | 99.867 | 100 | 99.933 | 14.7 / 43 (max 20 / 60) |
| Baseline on the same fresh episodes | 93.733 | 0 | 46.867 | |

The two historical result files include development seeds 1–10 for both tasks. Excluding them leaves
90 episodes. Using the rounded historical task means gives 99.95. The table uses the individual episode
scores for the historical comparison and fresh replay. [Recompute the means](../../research/replay-1217/check.py).

**Tuning history (what changed and why):**
* v1: stopped after two consecutive small corrections, offset −1.5 nm. Seeds 200–259: TEM 99.1, corrector 100,
  57 acquisitions per corrector episode.
* The TEM residual on 200–259 was a constant −0.097 ± 0.031 nm, so the specimen offset was refined to −1.4 nm.
  TEM went from 99.1 to 99.9 on unseen seeds.
* The corrector now stops after the first symmetric round that asks for < 0.7 × π/4. Average use fell from
  57 to 40 acquisitions, with no loss.
* Tried and rejected: 2 or 3 knob steps per base image (worse accuracy; one seed at 84); 4 steps without +δA1y
  (35 acquisitions and still 100 everywhere, but 3 of 60 seeds above 1.0 × π/4, which is too little margin for
  secret seeds); a 4-image TEM focus series (the offset depends on the series layout; TEM fell to 99.0).

## Corrector (`corrector-ronch`): differential Ronchigram measurement

**The idea.** In the shadow-image picture of a Ronchigram, the detector pixel at angle **θ** shows the specimen point
**x(θ) = ∇W(θ)**, where *W* is the probe's aberration function in length units
(W = C1θ²/2 + A1·… + B2θ³ + A2θ³/3 + C3θ⁴/4 + A3θ⁴/4, with the angle-dependent terms written as two components each).
If we change the knobs by a known amount *P*, every specimen feature moves from θ to θ + **d**, and

  ∇W(θ + d) + ∇P_b(θ + d) = ∇W(θ) + ∇P_a(θ).

*W* is linear in its ten coefficients (C1, A1x, A1y, B2x, B2y, A2x, A2y, C3, A3x, A3y), so once **d** is measured
this is a **linear system in all ten aberrations at once**. We measure **d** as dense optical flow
(`skimage.registration.optical_flow_ilk`) between two Ronchigrams. A robust (Huber-reweighted) least-squares fit
over a few thousand flow vectors then gives every coefficient. Flow fails near caustics, and the reweighting
throws those vectors out. There is no search, no training and no image-quality metric. This is the
local-magnification idea behind real corrector software (Lupini, Dellby, Krivanek; Sawada's segmented
Ronchigram autocorrelation), written as a single exact linear solve instead of a patch-by-patch Hessian fit.

**Order of operations.** The equations hold for any aberrations, so all orders are measured together and
corrected together. The two stages differ in where the measurement is made:

1. **As found.** A scrambled corrector (phase error 100 to 350 × π/4 at 30 mrad) gives a Ronchigram full of
   features. One base image and four knob steps (±δC1, +δA1 along each axis) are enough. Two rounds bring the
   error down to a few π/4.
2. **About a large known defocus, ±60 nm.** Near alignment the centre of the Ronchigram goes flat and has
   nothing to track. Adding a known defocus fills it with a uniformly magnified shadow image of the film, and the
   remaining aberrations show up as distortions of that image. The shadow picture alone has a systematic bias:
   the speckle changes as it propagates, not only shifts. We found on the twin that this bias **flips sign with
   the defocus offset** (C1 −6.4 nm at +60 nm and +6.5 nm at −60 nm; C3 +3.2 µm and −3.4 µm). Measuring at
   **+D and −D and stacking both sets of equations cancels it.** At the aligned state this leaves E ≈ 0.5 × π/4.

Every estimate is applied as a knob correction and measured again. The loop stops once the measured correction is
below 0.7 × π/4 (typically after 2 rounds as found and 2 to 3 symmetric rounds: 30 to 50
acquisitions). A step far larger than the previous one, the sign of a failed measurement, is scaled back.

**Why it would transfer.** It needs only the Ronchigram and the ability to step the knobs by known amounts,
which every corrector has. It assumes nothing about the specimen beyond it being amorphous. The ±D symmetry
cancels the shadow-image bias without calibrating against the twin.

## TEM (`tem-focus-stig`): joint focus-series Thon-ring fit

1. **Start.** TEM-view's `fit_ctf` is read at two foci 25 nm apart. The measured change must follow the knob
   change, which settles the sign of the defocus and rejects fits that latched onto the wrong ring. That gives the
   hidden defocus offset to about 1 to 2 nm and the astigmatism to a fraction of a nm. The astigmatism is
   cancelled with the stigmator straight away.
2. **Focus series.** Six images are taken with *true* defocus spread over −115 … −40 nm around Scherzer focus.
   The specimen is the same in every image, so its power spectrum S(k) is common to the series:
   P_j(k) = S(k)·sin²χ_j(k)·E_j(k). The knob steps between images are exact, so S(k) is eliminated per pixel
   in closed form. That leaves a fit of three numbers: the hidden defocus offset and the two astigmatism components.
   Cs comes from the target itself (Scherzer focus Δf = −1.2 √(Cs λ)). Fitting the whole series at once removes
   the specimen's speckle, which limits a single-image Thon-ring fit, and gives astigmatism to about 0.05 nm.
3. **Repeat.** Correct the astigmatism, take the series again, and stop when the residual astigmatism is below
   0.1 nm. Then set defocus to Scherzer focus. The defocus knob is read back after every `set`, because it clamps
   at ±150 nm and rounds to 0.1 nm.

**The one calibration constant, `SPECIMEN_OFFSET_NM = −1.4`.** Every weak-phase CTF fit of this specimen, TEM-view's
own `fit_ctf` included, reads about 1.4 to 1.5 nm too far underfocus. The scatter is about ±0.1 nm over seeds and over
focus ranges. The cause is the gold particles, which are strong phase objects: the second-order term of e^{iφ}
acts as amplitude contrast and shifts every Thon-ring zero. Fitting an amplitude-contrast phase ψ₀ jointly
confirms this. The bias drops to about −0.3 nm with ψ₀ ≈ −0.09 rad, but the fit gets noisier (±0.25 nm). We kept
the more precise weak-phase fit and calibrated its offset on seeds 101–120 and 200–259, never on the
leaderboard seeds, then checked it on 50 seeds it had never seen. On a real instrument this constant belongs to the specimen and would be measured once,
the same way. Without it the TEM score would drop to about 94 (1.4 nm of defocus error at the point resolution).

We also tried a fully general per-pixel model (P_j = α + β cos 2χ_j + γ sin 2χ_j). It cannot work: a global
defocus offset only rotates (β, γ) at each pixel, so absolute focus requires a specimen model, here a phase object.

## What we took from the suggested reading

* **RONIN** (2025, 3rd place) predicts low-order aberration magnitudes from one Ronchigram with a ResNet trained on
  simulated data. Its reported accuracy (about 20 % of range) is far from the about 0.7 nm C1 / 12 nm B2 that a
  30 mrad flat region needs. Our differential measurement gives all ten coefficients, angles included, from two
  images, so we did not need a learned first guess. We kept RONIN's habit of generating unlimited ground-truth
  episodes from the simulator to develop against.
* **RL_STEM** (2025 winner): order-by-order correction in a closed loop (measure → correct → re-measure), a
  deterministic inner loop for the low orders, one channel at a time when learning signs, and a final verification.
  We kept the closed loop and the guard against wild steps. Because our measurement separates all orders in a
  single linear fit, we correct them together.
* **BEACON** and **Ma et al.** (Bayesian optimisation on an image-quality metric) are the right tools when only a
  scalar metric is available. Here a direct measurement of every coefficient converges in 3 to 4 rounds, which is
  cheaper than a 10-dimensional Bayesian search within 150 acquisitions.
* **Vulović et al. 2012 / Koster & de Ruijter 1992**: unbiased defocus/astigmatism estimation and classic
  auto-alignment, the basis of the TEM part.

## Files

* `submission.py`: the entry.
* `eval_*.log`, `results_*.json`: evaluator output (dev seeds 1–10 and wider checks on seeds that are not on the
  leaderboard).
* `../work/`: research scripts (differential-fit tests, bias characterisation, CTF experiments, parameter sweeps).
