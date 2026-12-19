One file, both challenge-2 tasks: `align(tem, task)` dispatches on `task["id"]`.
Measured (evaluate.py, docs/RESULTS.md, raw output in results/): tem-focus-stig 99.7 / 99.9 on seeds 1-10 / 11-20
and 99.75 on 100 untouched seeds 121-220 (100 of 100 succeed); corrector-ronch 100 / 100; leaderboard 99.8 / 100.0
as printed by evaluate.py.

## Rules check

**Pass on all points.**
- **Imports:** `math`, `numpy`, `scipy.ndimage.uniform_filter` — all on the allowed list. No file I/O, network, subprocess, or eval. The corrector calibration (a 10×10 matrix and a 10-vector) is embedded as literals.
- **No hidden-value calls:** Uses only the public surface (`tem.state()`, `tem.set()`, `tem.aberrations()`, `tem.acquire()`, `tem.analyze("fit_ctf")`). No `score`, `reveal`, `challenge`, or task-truth leakage. The calibration was learned offline from `tem.challenge` + `tem.reveal` on training seeds 1001-1300 and 1351-1366 (allowed by the challenge README); seeds 1-20 were never used for fitting or tuning, and 1301-1350 were held out. The focus half's CTF-fit calibration (a 121-point table and three constants, embedded as literals) was measured the same way on training seeds 1001-1005; it was identical on every seed tried.
- **Acquisition budget (TEM 60):** measured 6 to 21 analyses per episode over 170 episodes (seeds 1-70 and 121-220), mean 7.4 to 8.0. The usual path is 1 (first fit) + 3 (Jacobian) + 1 (joint step) + 1 to 3 (calibrated polish). The worst case over every path is 46 (26 in the joint fit, 16 in the fallback, 4 in the polish), so no path can reach the budget of 60.
- **Acquisition budget (corrector 150):** the loop checks `acq + 2 <= budget` before every measurement, so it can never exceed the budget; measured 22-120, mean 41.4 / 51.0 on seeds 1-10 / 11-20. Wall time 3.4-17.6 s per episode on the laptop run and 2.7-15.7 s in `results/final` (limit 300 s).

---

## Corrector (`corrector-ronch`): explanation

**What is measured.** A Ronchigram of amorphous carbon is a shadow image of the specimen. At detector angle θ the local magnification is the Hessian H(θ) of the geometric aberration function χ (Å). A random, isotropic specimen therefore gives a structure tensor G = ⟨∇I ∇Iᵀ⟩ ≈ s·H² — big, fine speckle where aberrations are strong, a smooth flat patch where they cancel. H² alone loses signs, so the code takes two Ronchigrams at defocus +d and −d (d = 20 nm): the probe adds ±d·𝟙 to H, and G(+d) − G(−d) = 4·s·d·H **exactly**, linear in H, with signs. H is linear in the ten aberration components (C1, A1x/y, B2x/y, A2x/y, C3, A3x/y), so one least-squares fit over ~2,800 sample points inside 34 mrad returns all of them from two acquisitions. The angular scale comes from the aperture disk in the image (radius = the 45 mrad aperture), not from a hard-coded constant.

**Why a learned calibration.** The specimen is finite, so G is a noisy, slightly anisotropic estimate of s·H², and in the flat region the speckle grows larger than the averaging window. That gives a gain error (raw estimates up to ~60 % too large) and a fixed offset (about −27 nm B2 and +19 nm A2 at perfect alignment, the same on every seed). An affine map residual = A·raw + b was fitted on 600 states with known residuals from training seeds, and b was refined from where the loop settles on training seeds. Without any calibration the loop settled at a score of about 41 on every training seed tried (8 seeds, 1001-1008); with it, 100.

**Order of corrections.** Microscopists tune order by order — C1 and A1 first, then B2 and A2, then C3 and A3 — because with a scalar "how round / how big is the flat patch" judgement, the low orders dominate the whole pattern and hide the rest. This measurement does not need that ordering: the H-field fit separates the orders by their angular and radial signatures (constant, linear, quadratic in θ), so every loop iteration estimates and corrects all six at once. The ordering still emerges: the damped loop (gain 0.6) removes C1 and A1 within a few iterations because their estimates are the most accurate, B2 and A2 follow as the pattern clears, and C3/A3 are last to settle. Joint correction avoids the ping-pong between C1 and C3 (they balance each other at the edge of the cone), which is why it reaches 100 in 11-60 iterations.

**Stopping.** The loop stops when the summed correction, converted to phase at 30 mrad, is below ~π/4 three times in a row, or when the next measurement would exceed the budget.

**Limits.**
- The calibration is specific to this specimen (amorphous carbon), 200 kV and the 45 mrad Ronchigram aperture; on a real microscope it would be re-learned on a calibration specimen, which is how real corrector software works.
- The ±20 nm probe assumes the defocus knob is linear; it is in the twin.
- Accuracy at the end is set by the calibration offset; residual phase error on held-out seeds is 0.13-1.21 × π/4 (all within the 100-score band).

---

## Focus fix and CTF-fit calibration (Dec 17)

**What failed.** The first version was only ever scored on seeds 1-20. On fresh seeds 21-120 it failed twice
(scores 0 and 50) and averaged 92.48, below the kit baseline's 93.66. Two causes showed in the traces: the defocus
knob clips at its limit while the code assumed every move happened in full, and with large astigmatism on a large
focus offset every probe gave a poor fit, so the code returned without aligning.

**The fix.** After every move the knob vector is read back and used as what really happened; a probe that barely
moved is skipped; and if the joint fit gives up, the knobs are restored and the kit's public routine runs instead
(`baseline_submission.py`, TEM-view, (c) Roberto dos Reis, used under the TEM-view hackathon licence).

**The fit is repeatable but not exact.** With that fix every seed succeeded, yet every episode still ended about
1.2 nm from Scherzer, and so did the kit baseline (signed defocus error +1.29 nm, standard deviation 0.03 nm, over
seeds 21-120). The cause is the measurement, not the control: with the true defocus set exactly on target and the
astigmatism nulled (training seeds, `tem.reveal`), `fit_ctf` reads 1.3 nm low on all of 20 seeds. Mapped over true
defocus -95.8 to -35.8 nm the reading is 0.2 to 2.0 nm low, by an amount that depends on the defocus, and it
reports about 0.17 nm of astigmatism when there is none. The score falls by about 4 points per nanometre of
defocus plus astigmatism left, so this bias alone held every entry that trusts the fit near 94.

**The calibration.** The reading-versus-truth curve (121 points) and the astigmatism offset and gain are embedded
as literals. The last stage converts each reading to a calibrated one and moves the knobs by the calibrated error;
the knobs add to the true optics one for one, so one to three steps reach 0.1 nm. The stage does no harm when the fit does not behave as
calibrated: it is skipped when the joint fit saw a reversed sign convention, it does nothing outside the calibrated range,
it undoes any step that fails to reduce the calibrated error (which is what a reversed sign would produce), and it stops
when a knob is pinned at its limit. `tests/test_focus_polish.py` checks each case on a fake microscope.

**Why this is fair, and its limit.** It uses only training seeds and the public interface, like the corrector's
calibration. It is specific to this fitter, specimen and optics. On a real microscope the same step exists: a CTF
fitter's defocus reading is calibrated against a focal series before it is trusted to a nanometre.

---

## TEM focus and stigmation (`tem-focus-stig`)

---

## Explanation

**What the aberrations look like physically.** At 200 kV the contrast transfer function depends on *defocus* and on *two-fold astigmatism* — an aberration that makes the through-focus zero-crossings elliptical rather than circular. The astigmatism has a magnitude and an orientation, but because it is two-fold periodic in angle, the physically natural representation is a **vector** `A = (a·cos2θ, a·sin2θ)` rather than magnitude+angle. In this Cartesian space the CTF's response is approximately linear and non-singular near the target, which is the whole reason the method works with so few acquisitions.

**Order of corrections.**

1. **Find a "fit-good" region first.** `fit_ctf` is a nonlinear, iterative fit and can fail (low confidence score) if the microscope is far from a reasonable focus or the astigmatism is large. The code first checks the current state; if the fit is poor it scans defocus in ±80…±600 nm steps. This is deliberate: defocus is the *dominant* knob (it shifts all CTF zero-crossings), while astigmatism only splits them, so a focus sweep is the cheapest way to land inside the fit's basin of attraction. It also requires `|df| > 25 nm` for a "good" fit, because near zero defocus the CTF is nearly flat and the fit is ill-conditioned.

2. **Estimate a 3×3 Jacobian.** Three single-axis finite differences (defocus, A_x, A_y) map knob perturbations to changes in the *measured* vector (defocus, A_x, A_y from `fit_ctf`). Small perturbations keep the response linear; if a step falls out of the good-fit region the code retries with the opposite sign or a smaller step. It also auto-detects the sign convention between the knob and the measurement (`sdf`) by inspecting `J[0,0]`, so the target defocus is applied with the correct sign regardless of how the instrument reports it.

3. **One joint correction.** Rather than "defocus, then astigmatism, then re-check defocus…", a single `J⁻¹·Δ` move lands on the target in one shot, exploiting the near-linearity. If that step lands in a poor-fit region, it damps by ½ and retries once — a cheap safeguard against overshoot.

4. **Polish.** If the joint step landed far off (more than 10 nm of defocus or 5 nm of astigmatism on the raw fit), one more linear step is taken. The calibrated polish described above then closes the rest: at most four steps, stopping at 0.1 nm of calibrated defocus error and 0.12 nm of astigmatism.

**Why joint rather than sequential.** Defocus and astigmatism both shift CTF zero-crossings; correcting one changes the apparent value of the other in a scalar fit. Fitting all three components simultaneously in a well-chosen parameterization avoids that ping-pong, which is why the skill needs 7 to 8 analyses per episode where the kit baseline needs about 9.

**Limits.**
- The joint step assumes the response is locally linear over the finite-difference step and the target move. When the starting state is too far for that, the fit-score scan fails or a Jacobian column cannot be measured, and the code restores the knobs and runs the kit's routine instead of bailing out.
- It relies entirely on `fit_ctf`'s confidence score; if that fitter is fooled by a spurious minimum at low score, the guard `_good` may reject every probe and abort.
- It does not address higher-order aberrations, three-fold astigmatism, or beam tilt — only the three parameters of the task.
- The `|df| > 25 nm` good-fit guard means the target itself must lie outside that dead-band (true here: Scherzer focus in this twin at 200 kV is −65.8 nm), otherwise the loop would never consider itself converged.
- The astigmatism representation is 2-fold only; 3-fold or coma would not be captured, but they are out of scope for this task.
