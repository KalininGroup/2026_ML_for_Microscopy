# Decision log

Every decision that shapes the entry, with the reasoning that produced it. Append, never rewrite:
if a decision is reversed, add a new entry that supersedes it and say so. This file is the raw
material for the submission writeup, so record *why*, not just *what*.

**Format.** `## D-nnn — title` · one line of context · the decision · why · what breaks if it is
wrong · who, when. Mark status: `active`, `superseded by D-nnn`, or `reversed`.

---

## D-001 — Standalone repo, not a fork of the starter kit
*2026-12-15 · Samuel · active*

**Context.** The submission requires "a link to a public repository with code that reproduces it."

**Decision.** Build a standalone `ch-team` package that depends on `cascade-hunters` from git,
rather than forking or vendoring the starter kit.

**Why.** Reproducibility is graded. A fork mixes our code with the organisers' and makes "what did
the team actually do" unanswerable. A dependency pins their code at a known commit and keeps the
diff that is ours legible.

**If wrong.** Slightly more setup friction for teammates; mitigated by `scripts/setup.sh`.

---

## D-002 — Python 3.12 via uv, not the system interpreter
*2026-12-15 · Samuel · active*

**Context.** macOS system Python is 3.9.6; both `cascade-hunters` and `tbg-ipt` require >= 3.10.

**Decision.** `brew install uv`, then `uv venv --python 3.12`. System Python untouched.

**Why.** Avoids mutating a system interpreter four people would have to replicate differently.

**If wrong.** None identified. Reversible by deleting `.venv`.

---

## D-003 — Split the work by pipeline stage, not by challenge task
*2026-12-15 · Samuel · active*

**Context.** The challenge has three tasks (Compare / Identify / Explore) and the team has four
people. One-task-each is the obvious cut.

**Decision.** Split by pipeline stage — axes (A), features (B), inference (C), real data (D) —
and let tasks 1 and 3 fall out of B's and D's work.

**Why.** One-task-each puts three of four people on unscored work and leaves the only scored task
understaffed, with feature extraction on the critical path with no slack. Stage-splitting points
two people (A, C) at the scored task while still producing tasks 1 and 3 as by-products.

**If wrong.** Tasks 1 and 3 become thin. Mitigated by D owning the task-3 argument outright, and
by B's features being required for task 1 by construction.

---

## D-004 — Freeze the interface contract in hour one
*2026-12-15 · Samuel · active*

**Context.** Four people, 2.5 working days, work that is inherently sequential
(map → axes → features → posterior).

**Decision.** `src/ch_team/interfaces.py` defines `AxisFit`, `Features`, `Prediction` up front;
everyone builds against stubs. Changes to it require telling the other three and an entry here.

**Why.** Two hours of contract-writing buys three people a day of genuinely parallel work. The
alternative is integrating four private vocabularies on day 3.

**If wrong.** A frozen contract that is wrong costs a refactor. Mitigated by grounding it in the
generator's own parameterisation (see D-006) rather than in our guesses.

---

## D-005 — One module per owner
*2026-12-15 · Samuel · active*

**Decision.** `nuisance.py` (A), `features.py` (B), `inference.py` + `harness.py` (C),
`realdata.py` (D). Only `interfaces.py` and `simulate.py` are shared.

**Why.** Merge conflicts are a tax paid in the last hours, when it hurts most. The split is chosen
so no two people need the same file.

**If wrong.** Some duplication across modules. Cheaper than conflicts.

---

## D-006 — `AxisFit` mirrors the generator's parameterisation exactly
*2026-12-15 · Samuel · active*

**Context.** We could invent our own axis-correction parameters.

**Decision.** Use the generator's own names and conventions: `V_cnp`, `dV_per_nu`, `c_nl`, `dE0`,
`gamma_tip`, with `V_g = V_cnp + ν·dV_per_nu + c_nl·ν²` and the spectrum sampled at
`V − dE0 − gamma_tip·ν`. `AxisFit.nu()` inverts that map, with a round-trip test.

**Why.** The truth is drawn in these coordinates. Any reparameterisation adds an avoidable
transformation between our estimate and the quantity that is actually true, and makes per-parameter
error un-diagnosable.

**If wrong.** Nothing — this is the generative truth, not a modelling choice.

---

## D-007 — Target the hard tier; ignore easy
*2026-12-15 · Samuel · active*

**Context.** Baseline test near-hit: easy 99, medium 96, hard 71, weighted 1:2:3 → 0.842.

**Decision.** Validate on hard items. Spend no effort on easy.

**Why.** Decomposing the 0.158 gap: easy contributes 0.002 (1 %), medium 0.013 (8 %), hard 0.145
(**92 %**). Also only *near* hits score, so effort spent converting near→exact is worth zero.

**If wrong.** If the replaced test set shifted difficulty, the weighting changes. Mitigated by
`harness.headroom()`, which recomputes the split from any per-level numbers.

---

## D-008 — Miscalibration is the entire remaining problem
*2026-12-15 · Samuel · active*

**Context.** Four distortion profiles; we did not know which one costs us.

**Decision.** Treat the axis distortions as the target and deprioritise noise and broadening.

**Why.** Measured, not assumed. Running the baseline per profile: **1.00 near-hit on noisy-tip and
warm-broad at every level**, with every loss in `miscalibrated` and `mixed`. The generator's own
docstring agrees: "random noise barely matters ... the axis distortions make the task hard."

**If wrong.** We would be ignoring a real loss source. Re-check with `harness.by(sub, key=
"profile")` after any change.

---

## D-009 — Score A against generated ground truth, not against dev
*2026-12-15 · Samuel · active*

**Context.** The organisers hide the instrument parameters; `answers.csv` has only θ, ε, w0/w1,
cascade, profile. Dev is 60 items with a bootstrap 95 % interval of 0.729–0.933 on the overall
score — too noisy to tune on.

**Decision.** `ch_team.simulate.draw()` mints our own labelled items (full nuisance truth,
~19 ms each) with seeds from 7001 up, disjoint from the organisers' 2026. A's metric is
`nuisance.axis_error` → `nu_rms` / `nu_max`, not a dev delta.

**Why.** It converts A from an unmeasurable task into a measurable one at arbitrary N, and it
removes four people's independent overfitting of a 60-item set.

**If wrong.** Our nuisance priors could differ from the hidden test draw. Low risk: we call the
organisers' own `params_for` / `PROFILES` / `LEVELS`, so the draw is theirs, only the seed is ours.

---

## D-010 — C is the only person who reports dev numbers
*2026-12-15 · Samuel · active*

**Decision.** Everyone else reports *mechanism*, not deltas. `harness.bootstrap` intervals are
quoted, never bare point estimates.

**Why.** On dev the baseline scores hard (0.85) above medium (0.75), which cannot be true in
expectation — that is pure 20-per-level noise. Four independent dev deltas is how a team lands
below baseline on test while believing it is ahead.

**If wrong.** Slower feedback for A, B, D. Offset by D-009 giving A a better metric anyway.

---

## D-011 — Repo private now, public before submitting
*2026-12-15 · Samuel · active*

**Decision.** `samw708/cascade-hunters-team` private during the hackathon; flip to public before
the form goes in. Command recorded in the README.

**Why.** No reason to show working to other teams mid-event; a public repo is mandatory at
submission, and a private one at submission is a disqualified entry, not a lower score.

**If wrong.** Forgetting the flip loses everything. Mitigated by the README callout; belt and
braces would be a day-3 checklist item.

---

## D-012 — No data in git
*2026-12-15 · Samuel · active*

**Decision.** `data/`, `*.npy`, `*.npz` ignored; the dataset lives in the Hugging Face cache and is
fetched by `scripts/setup.sh`.

**Why.** ~300 MB, and the test split was replaced on 15 Dec 2026 — a committed copy would silently
pin the wrong ids.

**If wrong.** None identified.

---

## D-013 — `qmc_bias()` feeds the likelihood, not just the writeup
*2026-12-15 · Samuel · superseded by D-017*

**Context.** IPT narrows the pinned windows and moves resets earlier relative to the 11 CT-QMC
references. Originally scoped as a task-3 talking point only.

**Decision.** Down-weight the regions where IPT and QMC disagree inside the matcher, and treat D's
QMC comparison as an input to C's module.

**Why.** Precedent: the STS Hamiltonian-learning work excises the bias window where its theory is
known to be wrong rather than letting the fit absorb it. Fitting through a known-biased region
produces a confident wrong ε — the organiser's own framework calls this "biased", a different
verdict from "imprecise", with a different remedy.

**If wrong.** Over-masking throws away signal. Check by scoring with and without the mask.

---

## D-014 — The solver is a pinned clone, not a dependency
*2026-12-15 · Samuel · active*

**Context.** `tbg-ipt` is needed for task 3 and the stretch goal. It was cloned locally for
reference but was never wired into this repo; `pyproject.toml` carried a `solver` extra that
installed `numba` without installing the solver.

**Decision.** `scripts/get_solver.sh` clones `tbg-ipt` into gitignored `vendor/` at pinned commit
`ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a`.

**Why.** `tbg-ipt` is not pip-installable — its `pyproject.toml` has no `[build-system]` and no
packages table, and it is run as `python src/dmft_ipt.py`. A declared git dependency would fail or
install nothing usable. Pinning the commit keeps the reproducibility claim honest about *which*
solver produced any theory point we add.

**If wrong.** Upstream force-pushes or deletes the commit; mitigated by the clone being local once
fetched.

---

## D-015 — Perfect axes score 1.00; the entry is the axis fit
*2026-12-15 · Samuel · superseded by D-035*

**Context.** We did not know how much of the hard-tier loss the axis fit could recover, or whether
better features and a posterior were also required.

**Decision.** Treat the axis fit as the primary determinant of the score. Do not invest in better
features or a richer matcher for the purpose of raising near-hit rate.

**Why.** Measured with `scripts/oracle_axes.py`, which injects the true axes into the *unmodified*
baseline matcher by rescaling the gate axis. On hard items, near-hit / exact:

| profile | null | true gate map | + true bias shift |
|---|---|---|---|
| miscalibrated | 0.45 / 0.25 | 0.84 / 0.33 | **1.00 / 0.96** |
| mixed | 0.50 / 0.30 | 0.88 / 0.42 | **1.00 / 0.97** |
| noisy-tip | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.90 |
| warm-broad | 1.00 / 0.93 | 1.00 / 0.93 | 1.00 / 0.93 |

So the plain correlation matcher is *sufficient* — with correct axes it saturates near-hit at every
profile and the hardest level. Note also that the bias-axis terms (`dE0`, `gamma_tip`) are worth
0.12–0.16 near-hit on their own, so they are **not** second-order and must not be deferred.

**If wrong.** The oracle injects exact truth; a partial fit does not interpolate linearly. D-016
measures that directly, and its plateau confirms the conclusion survives realistic error.

---

## D-016 — Acceptance target for `fit_axes`: nu_rms ≤ 0.02
*2026-12-15 · Samuel · superseded by D-024*

**Context.** D-015 shows exact axes suffice but says nothing about how exact.

**Decision.** `fit_axes` ships when median `nu_rms` ≤ 0.02 on hard items. Keep the plug-in
architecture (fit → dewarp → match) as primary; reserve nuisance marginalisation for items where
the fit reports low confidence, rather than rebuilding the pipeline around it.

**Why.** `scripts/axis_tolerance.py` interpolates each axis parameter from truth toward the
baseline's assumption, on 60 hard/mixed items:

| fraction of baseline error | nu_rms | near | exact |
|---|---|---|---|
| 0.00 | 0.000 | 1.00 | 0.97 |
| 0.05 | 0.009 | 1.00 | 0.97 |
| 0.10 | 0.019 | 0.97 | 0.93 |
| 0.20 | 0.038 | 0.95 | 0.82 |
| 0.35 | 0.067 | 0.92 | 0.62 |
| 0.50 | 0.096 | 0.80 | 0.53 |
| 1.00 | 0.192 | 0.57 | 0.33 |

There is a broad plateau: near-hit holds at 1.00 to `nu_rms` ≈ 0.01 and ≥ 0.95 to ≈ 0.04. The
degradation is graceful, not a cliff. So a point estimate ~5-10x better than the baseline's error
reaches the ceiling, and marginalising the nuisance is a robustness upgrade for the tail rather
than a precondition for scoring. Exact-hit decays much faster than near-hit, which does not matter:
exact is unscored.

**If wrong.** If a real fit's errors are structured rather than a uniform shrink of the baseline's,
the plateau could be narrower. Re-measure with the actual residuals once `fit_axes` exists.

---

## D-017 — No QMC masking on tasks 1-2; the solver bias is a task-3 matter
*2026-12-15 · Samuel · active*

Supersedes D-013.

**Context.** D-013 decided to down-weight regions where IPT disagrees with CT-QMC inside the
matcher.

**Decision.** Reversed. Apply no QMC-derived mask to the pseudo-experiment pipeline. Confine the
IPT-vs-QMC analysis to task 3 and the writeup.

**Why.** The pseudo-experiments are *rendered from the IPT cascades*. For tasks 1-2 the IPT grid
point is the ground truth of the metric by construction, so there is no bias to correct and masking
only discards signal. The bias is real only where the comparison is against nature — real
experimental data, i.e. task 3. There, the organiser's own framing applies: an ε read off real data
through an IPT fit is **biased**, not merely imprecise, which is a different verdict with a
different remedy.

**If wrong.** If some test items were rendered from QMC cascades rather than IPT, the mask would
matter again. Checkable: `theory/qmc` exists as a separate folder and `answers.csv` names an
`theory/ipt` cascade for every dev item.

---

## D-018 — Predict the tolerance box, not the mode; on-lattice only
*2026-12-15 · Samuel · active*

**Context.** Nobody owned the rule that turns a posterior into a submission row, and argmax was the
unexamined default.

**Decision.** C predicts the lattice cell maximising posterior mass *inside the tolerance box*, not
the MAP cell. Candidates are the full 6x7x3 = 126-cell lattice including the ~40 cells with no
computed cascade. No continuous off-lattice values.

**Why.** Only near hits score (|Δθ| ≤ 0.02 = one θ step, |Δε| ≤ 1 = one ε step, w exact), so the
objective is box mass, not density. For a posterior of 0.40/0.05/0.45 over ε = 5/6/7, the mode
covers 0.50 and ε = 6 covers 0.90 — and ε = 6 may be a cell we never computed, which is legal
because the submission asks for three numbers, not a cascade name. On-lattice dominates off-lattice
because a lattice value's box reaches three cells per axis while an intermediate value reaches two,
always a subset.

**If wrong.** With sharp posteriors it reduces to the mode, costing nothing. Note the float-boundary
worry does not apply: the organisers' scorer already pads to `dt <= 0.021` and `de <= 1.0001`.

---

## D-019 — A fits reset anchors jointly, and shares the detector with B
*2026-12-15 · Samuel · active*

**Context.** The original attack order was sequential: `V_cnp` from symmetry, then `dv_per_nu` from
the edges, then `c_nl` and `gamma_tip` last.

**Decision.** Replace with one robust (RANSAC-style) joint regression of
`V_g(k) = V_cnp + dV·k + c_nl·k²` on the cascade's own reset positions at integer filling k = -3…+3
plus the ν = ±4 band edges — 7-9 anchors for 3 parameters. Then `dE0`, `gamma_tip` from
pinned-window centroids against ν. A and B share one reset/pinned-window detector, which amends the
D-004 contract.

**Why.** Sequential fitting propagates each upstream error into the next parameter and throws away
the over-determination the fiducials give for free. And B needs the same primitive to build
features, so two independent detectors is duplicated work that will disagree.

**If wrong.** Resets may be undetectable on the ugliest hard items; those fall back to a wider
proposal and, per D-016, to nuisance marginalisation for that tail.

---

## D-020 — Branch per owner; A works on `a/axis-fit`
*2026-12-15 · Samuel · active*

**Decision.** Each owner works on `<letter>/<thing>` and PRs into `main`; `main` must keep the gate
and tests green.

**Why.** D-005 removes file collisions, but not history collisions; branches keep `main` always
submittable, which matters because a broken `main` at submission time is a disqualified entry.

**If wrong.** Slight overhead for a 4-person 3-day project. Accepted.

---
## D-021 — The lever arm is resolved per template, not from the gate span alone
*2026-12-15 · Samuel · active*

**Context.** `edge_scale` reads `dv_per_nu` from the clipped gate span, assuming every cascade
spans ν = ±4. It came out systematically biased by −0.25 V (−2.6 %).

**Decision.** Let every template imply its own lever arm, `dV_c = (span + step) / (2·nu_max_c)`,
and pick the one whose rendered cascade correlates best. `refine_scale()` does this in four gate
renders, because only four distinct `nu_max` values exist.

**Why.** `nu_max` is **not** 4.0 across the grid: it is 3.70 (×1), 3.80 (×13), 3.90 (×32),
4.00 (×40). **62 of 86 cascades never reach ν = 4**, so assuming they do under-reads `dV` by up to
7.5 % — which accounts for the entire measured bias (median `nu_max` ≈ 3.9 ⇒ −2.5 % ⇒ −0.24 V on
9.5, against −0.2517 measured). The lever arm therefore cannot be determined without knowing which
cascade generated the item; it is only identifiable jointly. The one-gate-step correction is
separate and geometric: `clip_gate` keeps the columns just *inside* the range, so the raw span
under-reads by half a step at each end.

**Measured.** `nu_rms` 0.0797 → **0.0305**, `nu_max` 0.1408 → 0.0648, `dv` bias −0.2517 → −0.0122 V.

**If wrong.** If the hidden test items were rendered from cascades whose `nu_max` we mis-tabulate,
the implied lever arm is wrong for those. Checkable against `theory/ipt/index.csv`.

---

## D-022 — Fit the axis parameters jointly; never one at a time
*2026-12-15 · Samuel · active*

**Context.** D-019 replaced a sequential attack order with a joint fit on reasoning grounds. We
then tested the sequential instinct once more, scanning `v_cnp` alone on a 0.25 V grid with the
other terms zeroed.

**Decision.** Confirmed and hardened: all four symmetry-visible parameters
(`v_cnp`, `c_nl`, `de0`, `gamma_tip`) are fitted in one optimisation. No staged or
one-parameter-at-a-time variant.

**Why.** The isolated scan is **32× worse**: median |error| 5.02 V versus 0.155 V for the joint
Nelder-Mead fit. Zeroing `de0` and `gamma_tip` while scanning `v_cnp` destroys the symmetry
objective, because a bias offset mimics a gate offset in the mirrored comparison. The parameters
are genuinely coupled, so improvements must come from better joint optimisation (multi-start,
different simplex), never from decomposition.

**If wrong.** None — this is a measured comparison of two implementations, both retained in history.

---

## D-023 — Particle-hole symmetry is the primary landmark, not reset positions
*2026-12-15 · Samuel · active*

**Context.** D-019 proposed regressing the gate map on reset positions at integer filling.

**Decision.** Use the global particle-hole symmetry of the map — `A(w, −ν) = A(−w, ν)` — as the
objective for the axis fit. Reset detection is not required.

**Why.** Reset positions are not sharp enough: ranking columns by frame-to-frame change, only 17 %
of the twelve largest jumps fall within 0.1 of an integer filling, with offsets up to 0.4 — an
order of magnitude coarser than the 0.02 target. The symmetry is exact by construction (the ν < 0
side *is* the mirror) and uses the whole map at once, so it localises `v_cnp` to the grid
resolution on a noisy hard item. It is also blind to `dv_per_nu` by construction — negation
commutes with scaling — which is what forces D-021, and separates `de0` (even in ν) from
`gamma_tip` (odd).

**Consequence for the contract.** A no longer needs B's reset detector, so the D-019 amendment
coupling them is withdrawn. B still needs resets for task 1 features.

**If wrong.** On real experimental data the particle-hole symmetry is only approximate (strain,
disorder), so task 3 may need the reset-anchor route after all. Pseudo-experiments are exactly
symmetric by construction.

---
## D-024 — `nu_rms` is telemetry, not an acceptance criterion
*2026-12-15 · Samuel · active*

Supersedes D-016.

**Context.** D-016 accepted `fit_axes` on median `nu_rms` ≤ 0.02. v2 of the fit met it (0.0191,
from 0.0305) and the end-to-end score got *worse*.

**Decision.** `nu_rms` is development telemetry only. Acceptance is paired end-to-end near-hit on
frozen item banks. Any future proxy metric requires a logged sensitivity audit first: perturb each
fitted parameter alone, record (proxy delta, score delta), and state in the entry **what the proxy
cannot see**.

**Why.** `nu_rms` measures the *filling* axis. `gamma_tip` shifts the *energy* axis, so two of the
five fitted parameters lie in the proxy's null space — it is structurally incapable of seeing the
failure that cost a day. Worse, D-016's threshold was calibrated by interpolating true axes toward
the baseline's assumption, a one-dimensional error family that no real fit produces; the real fit's
errors are five-dimensional and their *direction* matters.

**Tripwire.** Any paired check where the proxy improves while weighted near-hit falls forces review
of this entry.

**If wrong.** Some extra evaluation compute. Asymmetrically cheap against the alternative.

---

## D-025 — Ship the gate-axis correction only; bias axis gated off
*2026-12-15 · Samuel · superseded by D-031*

**Context.** `fit_axes` recovers five parameters. Applying all of them regressed the score.

**Decision.** `apply_axes` applies the gate map (`v_cnp`, `dv_per_nu`, `c_nl`) and leaves the bias
axis (`de0`, `gamma_tip`) off. `APPLY_BIAS_AXIS = False`. Flipping it requires a paired study.

**Why.** Paired over n = 100 hard/miscalibrated items across 4 seeds, identical items through every
arm, near-hit with 95 % CI on the paired difference against the null:

| arm | near | paired Δ vs null |
|---|---|---|
| null | 0.530 | — |
| **fit, gate only** | **0.890** | **+0.360 ± 0.113** |
| fit, gate + de0 | 0.880 | +0.350 ± 0.113 |
| fit, gate + de0 + gamma_tip | 0.640 | +0.110 ± 0.130 |
| oracle, gate only | 0.870 | +0.340 ± 0.116 |
| oracle, all five | 0.990 | +0.460 ± 0.102 |

Two readings. First, **the fitted gate correction is statistically indistinguishable from the
perfect one** (0.890 vs 0.870) — the gate axis is solved. Second, the bias axis *does* carry real
headroom (+0.12, oracle 0.87 → 0.99), but our `gamma_tip` is too poorly identified to claim it:
median |error| 1.3 meV per unit filling is ~5 meV of spurious shift at the edges, and applying it
costs −0.25. The general rule: **do not correct what you cannot estimate** — a fitted correction
ships only when applying the noisy estimate beats applying nothing.

**If wrong.** We leave +0.12 near-hit on the table. Reclaimable only by a better `gamma_tip`
estimator, validated by noise injection before integration.

---

## D-026 — Frozen item banks, paired arms, no seed/version confounds
*2026-12-15 · Samuel · active*

**Context.** The v1 "0.50 → 0.80" result and the v2 "regression" were both measured on n = 20-25
unpaired items at *different seeds*, changing the code and the data in the same comparison. At that
size one item is 4-5 points. A fixed arm (oracle, gate only) scored 0.84 / 0.96 / 0.80 / 0.92 / 0.80
across five seeds at n = 25 — so both the earlier 0.84 and the later 1.00 were draws from the same
distribution, and neither was evidence of anything.

**Decision.** Comparisons run identical items through every arm. The item bank never changes in the
same comparison as the code. Report per-item outcomes and the paired difference with a CI, never a
bare rate. Screen at n = 100, decide at n = 400, with a separate untouched bank for promotion.

**Why.** Paired n = 100 resolves Δ ≈ 0.12; unpaired n = 25 resolves nothing. Both of our false
conclusions — one optimistic, one pessimistic — came from the same flaw, so being right the second
time was luck, not method.

**If wrong.** The banks could be unrepresentative of the hidden test mixture; checked against the
60 dev items, which stay quarantined.

---

## D-027 — Standing do-no-harm check on saturated profiles
*2026-12-15 · Samuel · active*

**Decision.** Every candidate change is scored on all four profiles, including the ones already at
ceiling. A net loss of two or more items on a saturated profile blocks the change pending
investigation. Also report mean |applied correction| on zero-distortion items, which should be ~0.

**Why.** The failure announced itself for free: `noisy-tip` went 1.00 → 0.96, a profile with no
axis distortion where a correction can only do harm. We had that signal one step before the
forensics and did not look. The cheapest diagnostic available is "did I break what already worked".

**If wrong.** Occasional false blocks from noise; the paired CI distinguishes them.

---
## D-028 — Fit cache keyed by (item hash, fit-source hash)
*2026-12-15 · Samuel · active*

**Context.** `fit_axes` costs 4.4 s/item; applying a fit costs milliseconds. Every ablation was
re-paying the fit, which is why the subset-lattice study that diagnosed D-025 ran a day late.

**Decision.** `ch_team.cache` stores each fit on disk under `(item content hash, hash of
nuisance.py + interfaces.py)`. `fit_many()` fills misses across processes. Editing the fitting code
invalidates every entry automatically.

**Why.** Measured: 4.4 → 1.36 s/item cold on 8 workers, and **8300x** on a warm cache (21.7 s → 3 ms
for 16 items). That makes the full fitted x oracle x correction-subset lattice the default rather
than a luxury, which is the only reason D-029 below was affordable.

**If wrong.** A stale key would score old fits against new code. The source hash guards it; the
symptom would be an impossible result, so check the key before theorising.

---

## D-029 — `gamma_tip` must reach sigma <= 0.4 meV per filling to be worth applying
*2026-12-15 · Samuel · superseded by D-031*

**Context.** D-025 gated the bias axis off but left +0.12 near-hit unclaimed. Before trying to
improve the estimator, establish what accuracy would actually pay — the discipline D-024 demands.

**Decision.** The bias-axis correction ships only when `gamma_tip` residuals satisfy
sigma <= 0.4 meV per unit filling **and** fewer than ~5 % of items exceed 2.0.

**Why.** Noise injection on oracle axes, paired, n = 100 hard/miscalibrated, adding N(0, sigma) to
the true `gamma_tip`, against the 0.870 gate-only reference:

| sigma | near | paired Δ |
|---|---|---|
| 0.0 | 0.990 | +0.120 ± 0.064 |
| 0.2 | 0.990 | +0.120 ± 0.064 |
| 0.4 | 0.970 | +0.100 ± 0.059 |
| 0.8 | 0.910 | +0.040 ± 0.073 |
| 1.3 | 0.870 | +0.000 ± 0.084 |
| 2.0 | 0.630 | −0.240 ± 0.105 |

Nearly all the value survives to sigma = 0.4 and the correction is break-even at 1.3.

**And the current fit is far outside that.** Its actual `gamma_tip` residuals: median |err| 1.38,
p90 3.25, max 4.27, mean +0.63 (biased). **82 % of items exceed the 0.4 bar and 33 % exceed 2.0** —
i.e. a third of items land in the actively destructive zone. This also explains why real `fit_full`
lost 0.25 while a Gaussian sigma = 1.3 injection lost nothing: the real residual is heavy-tailed, so
the median is survivable and a large minority are catastrophic. `de0` and `gamma_tip` errors are
uncorrelated (−0.07), so this is not cross-parameter coupling — `gamma_tip` is simply not
identified by the symmetry objective, which constrains it only weakly.

**If wrong.** We forgo +0.12. Acceptable while 33 % of items would be made worse.

---

## D-030 — Specialise: depth on the axis fit, do-no-harm everywhere else
*2026-12-15 · Samuel · superseded by D-035*

**Context.** Whether to pursue excellence in one component or competence across all four.

**Decision.** Concentrate depth on the axis fit, and specifically now on `gamma_tip`. Do **not**
invest in better features or a richer posterior for the purpose of raising near-hit rate. Every
other component is held to a do-no-harm bar (D-027) and ships the identity rather than an
unvalidated estimate (D-025).

**Why.** With true axes the *stock* correlation matcher scores 0.990 (D-025 table), so no amount of
work downstream can exceed that — depth there is provably wasted. The remaining headroom is
0.890 → 0.990 and it is entirely `gamma_tip` (D-029).

The caveat is the important half, and it is measured: in a serial pipeline a bad component does not
dilute a good one, it **destroys** it. A perfect gate fit plus a bad bias estimate scores 0.640,
*worse* than a perfect gate fit plus nothing (0.890). So the rule is not "be average elsewhere" —
average is safe — it is **never ship a component that performs worse than its own absence**, which
is exactly what an unvalidated estimate on a blind proxy looks like from the inside.

Secondary support: prior editions of this hackathon were won by focused single-idea entries that
reported their own failure modes, not by broad ones.

**Consequence for the team.** B's features and C's posterior are no longer on the critical path for
score; their value is task 1, calibrated sigma, and the submission mechanics. This reallocates other
people's remaining two days and must be communicated, not just logged.

**If wrong.** If `gamma_tip` proves unreachable, we finish at ~0.89 on the hard tier with spare
capacity that should then go to the task-3 argument, where the panel prizes are decided.

---
## D-031 — Profile over `gamma_tip`; do not estimate it
*2026-12-15 · Samuel · active*

Supersedes D-025 and D-029.

**Context.** D-025 gated the bias axis off because the fitted `gamma_tip` destroyed the result;
D-029 then set an accuracy bar (sigma <= 0.4) for turning it back on, which the fit missed by 3x
with 33 % of items in the actively destructive zone. Both treated this as an estimation problem.

**Decision.** Stop estimating `gamma_tip`. `match_profiled()` scans an 11-point grid over
[−2.5, 2.5] meV per unit filling, re-rendering the bias axis and scoring all 86 templates at each
value, and keeps each template's best score — a profile likelihood over the nuisance.

**Why.** Paired, n = 100 hard/miscalibrated, identical items, against the gate-only champion:

| arm | near | paired Δ |
|---|---|---|
| fit, gate only (champion) | 0.890 | — |
| **fit + profiled `gamma_tip`** | **0.990** | **+0.100 ± 0.065** |
| fit + marginalised (mean over grid) | 0.920 | +0.030 ± 0.044 |
| oracle, true axes, all five | 0.990 | +0.100 ± 0.065 |

Profiling reaches the oracle ceiling exactly. The whole +0.12 of bias-axis headroom is recovered
without identifying `gamma_tip` at all, because the templates constrain the energy axis far better
than the symmetry residual does — the same move that fixed `dv_per_nu` in D-021. Maximising beats
averaging (0.990 vs 0.920) because the correlation statistic is not a proper likelihood, so
averaging dilutes the peak.

**Provenance.** This is `docs/prior_art.md` item 3, which we had drifted from: *"marginalise over
`AxisFit` with its sigma rather than correcting by a point estimate"*. The RIXS work conditions on
the instrumental nuisance and integrates it out precisely to stop it absorbing model error, and our
`gamma_tip` failure was that warning playing out. Recording plainly: the point-estimate architecture
was the wrong default for a weakly-identified parameter, and the measured evidence that the *gate*
point estimate works (0.890 vs oracle 0.870) does not generalise to parameters the objective cannot
see.

**If wrong.** The grid could miss values outside ±2.5, or 11 points could be too coarse — both
checkable by widening and refining and re-running the same paired study. Cost is 11 matcher passes
per item, still milliseconds.

---
## D-032 — Select between nominal and fitted axes by best correlation
*2026-12-15 · Samuel · superseded by D-035*

**Context.** The fitted axis correction regressed `noisy-tip` 1.00 → 0.88 (lab log entry 12) — a
profile with no axis distortion, where the nominal calibration is the truth and the fit invents a
correction.

**Decision.** `match_best()` matches under both the nominal and the fitted axes and keeps whichever
scores higher on best-template correlation.

**Why.** Model selection on the statistic the matcher already optimises, so it needs no new
threshold. Decide-grade screen, n = 396 across all 12 (level, profile) cells, seed 9001: weighted
near-hit **0.862 → 0.994**, paired diff +0.101 ± 0.032, against a published baseline of 0.842.

**If wrong.** It is still blocked: (easy, `noisy-tip`) is −2 items, exactly D-027's blocking
threshold: the fitted arm still wins marginally on 58 % of easy noisy-tip items and is still wrong
there. Next step is a *margin* rather than a tie-break, with the margin calibrated on self-minted
items. Not promotable until that cell is non-negative.

---

## D-033 — Select fitted axes only when they win by a calibrated margin
*2026-12-15 · Samuel · superseded by D-035*

Refines D-032.

**Context.** D-032's bare tie-break let the fitted arm win marginally, and wrongly, on undistorted
maps: (easy, noisy-tip) was −2 items, D-027's blocking threshold.

**Decision.** `match_best` takes the fitted arm only if `s_fit > s_nom + 0.0225` (`SELECT_MARGIN`).
δ is the midpoint of the plateau 0.000..0.045 on a self-minted 300-item bank (seed 7701), chosen by
a rule written before the run (lab log entry 15).

**Why.** The fitted arm searches more freedom (per-template lever arm, 11-point gamma_tip profile),
so its best correlation is biased upward even when nominal is the truth. The margin is the
complexity penalty. Confirmed paired at n = 396 on the screen bank 9001 (0.994 → 1.000, worst cell
−2 → +0) and on fresh bank 9501 (0.995 → 1.000, worst cell −1 → +0); lab log entry 16.

**If wrong.** On harder real maps a true correction smaller than δ would be refused. On synthetic
data the distorted profiles sit at margins of +0.07 to +0.42, far above δ, and the sweep only starts
losing items above 0.045. δ is in matcher-correlation units and does not transfer to real data as a
number.

---

## D-034 — The D-018 tolerance-box rule is built, and ships at T = 0
*2026-12-15 · Samuel · superseded by D-035*

**Context.** D-018 says predict the lattice cell with the most posterior mass inside the tolerance
box. `inference.predict` was a stub, so no submission could be produced.

**Decision.** `inference.predict` = cached axis fit → `match_best` → softmax of template scores at
temperature T → `box_argmax` over all 126 lattice cells, including the ~40 with no computed cascade.
`TEMPERATURE = 0.0`: a point mass on the best template, which by the tie-break returns exactly the
matcher's argmax cell.

**Why.** D-030: ship the identity until an estimate is validated. The pre-set calibration on bank
7701 picked T = 0.002 (+2 items), but both confirm banks show 0 at T = 0.002-0.01 and harm from
0.02. A gain seen on one bank only is not a validated gain (lab log entry 16). The machinery is
unit-tested (`tests/test_inference.py`, including D-018's worked example), so turning it on is a
one-constant change once evidence exists.

**If wrong.** We forgo up to ~2 items per 300 on hard maps where the template posterior is broad,
which is where the test set's real difficulty may exceed our banks'. Re-test on a harder or
real-like bank once one exists.

---

## D-035 — Task 2 is submitted with C's pipeline; A's Task 2 rules are retired, A's axis work moves to real data
*2026-12-16 · Samuel · active*

Supersedes D-015, D-030, D-032, D-033, D-034.

**Context.** Two independent Task 2 pipelines exist: A's (axis fit → `match_best` with the D-033
margin → D-018 box rule at T = 0, now `ch_team.a_inference`) and C's (`ch_team.inference`, a
5-axis-marginalised template posterior with σ). Paired on 396 fresh items (seed 9801, lab log
entry 17), both score weighted near-hit 1.000; C is exact on 17 more items; seeding C with A's
axes changes 0 items and true axes 1. On the real test set the two agree on 238/240 near
(227/240 exact; C's cross-check, c/inference), the 2 differences being a warm-broad blind spot
of A's v1.

**Decision.** The team's Task 2 submission is C's pipeline (`scripts/make_submission.py` →
`submissions/submission.csv`, with σ). A's Task 2 decision rules (D-032 selection, D-033 margin,
D-034 T = 0 box rule) and A's Task 2 strategy (D-015 "the entry is the axis fit", D-030
"specialise on the axis fit") no longer govern the submission. A's pipeline stays reproducible
as a cross-check (`scripts/make_submission_a.py` → `submissions/archive/a_test_v1_margin.csv`).
D-031 (profile over `gamma_tip`) stays active as a property of A's matcher. A's depth moves to
real data: data-derived gate calibration and tip gating (`realaxes.py`), and the per-sample
Task 3 table (lab log entries 18–41).

**Why.** Equal on the scored metric, C better on exact hits, C supplies σ (the page asks for
uncertainties), and A's axes add nothing to C (entry 17). D-030's principle — depth in one
place, do-no-harm elsewhere — carries over to Task 3, where the data-derived calibration is
independent of C's matching: it recovers a 1.21° off-grid sample (1.191 ± 0.025°) that spectral
matching returns as 1.02 (entries 31, 33).

**If wrong.** If C's pipeline fails on the test set in a way A's does not (the 2 disagreeing
items, or a warm-broad regime harder than our banks), the archived A CSV is the fallback and is
rebuilt byte for byte by `make_submission_a.py`. The 238/240 figure is C's measurement and has
not been re-run on our side.

---

## D-036 — QMC bias from cascade_plot_2 only; solver only for task-3 checks; hu2025 refused
*2026-12-15 · D · active*

**Context.** `qmc_bias()` needed a reference, D had to decide on overnight `tbg-ipt` runs, and the
task-3 dataset list mixed STM maps with other observables.

**Decision.** (1) No interior grid-filling with `tbg-ipt`: task 2 uses the 86 shipped cascades.
Solver time goes only to task-3 mechanism checks, always with `--maxit 200` and `IPT_TERMS=lmf`
(the shipped grid's mean field): first one validation run on a shipped point (θ = 1.06°, ε = 6,
w0/w1 = 0.8, 11.6 K) that must reproduce the shipped `.npz`; then the same point at T = 6 K. θ =
1.12–1.14° is **not** run: `cascade_hunters.params` refuses θ > 1.10° and extrapolating the
Călugăru tables ourselves would be inventing inputs. (2) Of the 10 CT-QMC files in `theory/qmc/`, only
`cascade_plot_2` (THF, no strain, 11.6 K, symmetric phase) is compared with IPT; the other 9 are
listed in `realdata.NOT_COMPARABLE` with the reason. Its IPT twins are `th1.04_xi10_eps6` and
`th1.06_xi10_eps6`. (3) `hu2025` joins `xiao2026` and `yu2022` as refused (different observable).
Fitted: `wong2020`, `oh2021`, `choi2021natphys`, `zhang2026` (flagged as spatially averaged). Owner C
independently uses the same four and leaves out the same three. (4) Wong 2020 Fig. 1 and Oh 2021 are
both labelled "Device A", but their metadata differ: 1.06° vs 1.13°, 9.48 vs 12.12 V/ν, ~6 K vs
0.25 K, no strain stated vs 0.4 % heterostrain (`realdata.DEVICE_A`). The consistency check is run,
and an "inconsistent" result is reported as a finding, not treated as a bug.

**Why.** (1) The grid gaps are odd ε at w0/w1 0.7/0.9, already covered by the |Δε| ≤ 1 tolerance
and by D-018. A run at θ = 1.05° (QMC #2's exact point) is unnecessary: the 1.04° and 1.06°
neighbours give identical pinned windows for ν in (0,3) and differ by one grid step (0.1) in (3,4).
The real data are 0.2–6 K against an 11.6 K grid, so a 6 K run at a shipped point is the cheapest
direct test of whether temperature changes the windows the fit reads. `--maxit 200`: the kit's
loader skips any point saved with `converged=False`, so an under-iterated run silently loses
fillings. (2) QMC #2's U, W1 and J (57.95, 44.03, 16.38 meV) sit between those two grid points
(57.75/43.09/16.16 and 58.16/44.97/16.61). The other sets differ in model, strain, phase or
temperature, which IPT cannot represent. (3) `hu2025` is reflectance of a WSe2 sensor vs photon
energy; its own meta says "This is NOT dI/dV".

Result at the 4 meV pinning rule of `tbg-ipt/checks/lorenzo_compare.py`, total A = A_f + A_c: IPT
windows are 0.30–0.42 narrower in ν and resets 0.10–0.11 earlier than QMC, while QMC's own ±ν sides
agree within 0.03. No ε in 4–10 reproduces QMC's width (IPT max 0.48 vs QMC 0.76) and IPT resets move
0.001 per unit ε, so the bias is **censored**: ε read off real data through IPT is refused as
*biased*. Same sign and size at 3 and 5 meV. This is a single-point calibration at (1.05°, ε = 6).

**If wrong.** If the bias were smaller at other θ/ε, refusing ε for every real sample discards a
usable estimate; re-check if a second like-for-like QMC point appears. If the 1.04°/1.06° bracket
hid structure at 1.05°, the window numbers move by at most one IPT grid step (0.1 in ν), far below the
0.30–0.42 gap. If the validation run does not reproduce the shipped cascade, every solver result is
unusable and the T = 6 K run is not launched. If temperature turns out to matter, every task-3 fit
against the 11.6 K grid carries an unmodelled temperature bias on top of the IPT one. Skipping
1.12–1.14° means oh2021 stays outside the grid and its θ can only come out at the 1.10° edge. *(The θ ≤ 1.10° cap
in (1) is amended by D-040.)* If hu2025
were usable via its compressibility sawtooth, task 3 loses one sample.

---

## D-037 — Real-data fits: panel_meta contract, validated panels, free + pinned axes, no real-data sigmas
*2026-12-15 · D · active*

**Context.** C's `origin/c/inference` (`d6e6046`) shipped `infer(pe, axes, bias_mask, dv_rel_tol,
vcnp_tol)` with real-data support. We ran it against `realdata.fit_experiment()` and found a
contract mismatch, plus three choices that need to be made explicitly.

**Decision.** (1) `realdata.build_pe` forwards the twist-stripped panel metadata as `pe["panel_meta"]`
as well as `pe["meta"]`. (2) `fit_experiment()` defaults to the five panels C validated
(`wong2020` fig1c_low_res / fig1c_high_res, `oh2021` fig1c, `choi2021natphys` fig4a, `zhang2026`
fig1b). `wong2020` fig3a/fig3b and `oh2021` fig1d stay reachable via `key=`, labelled "unvalidated".
(3) Every panel is fitted twice, with free axes and with axes pinned to the authors' gate calibration
(`dv_rel_tol=0.01`, `vcnp_tol=0.5`). Both are reported, pinned is primary, and `axis_sensitive`
flags panels where the two land in different tolerance boxes. (4) C's `*_sigma` values are never
used for real-data verdicts (`sigmas_trusted=False`). (5) The optional overnight solver run moves from
(1.06°, ε = 8, w0/w1 = 0.8, 6 K) to (1.06°, ε = 4, w0/w1 = 0.7, 6 K).

**Why.** (1) C reads the calibration only from `pe["panel_meta"]`. Without it C silently assumes the
pseudo-experiment axis (9.5 V/ν). Measured on choi2021 (true 1.29 V/ν): our old `pe` fitted 8.44 V/ν
and θ = 1.04, ε = 7, w0/w1 = 0.8; with `panel_meta` it fits 1.25 V/ν. (2) Only those panels have
been run through C's code; fig3 is a different device with 0.2 % strain. (3) With free axes, IPT's
bias can stretch the lever arm instead of showing up as misfit (C: Wong's dv went to the +15 % bound).
Pinning uses `gate_to_filling`, never `twist_angle_deg`, but Wong's calibration was read off figure
ticks (~±0.5 V), so reporting both keeps the choice visible. (4) C states the real-data sigmas come
from synthetic-only floors with no solver-bias term; on oh2021, 1.08 ± 0.005° is 10σ from the
authors' 1.13°. (5) C's pinned fit of wong2020 fig1c_low_res lands at (1.06°, 4, 0.7), so a 6 K run
there tests temperature where the real fit actually sits. The target came from a blind fit, not from
the authors' angle. Both solver parameter files match the shipped grid files (max diff 1.4e-14).

Live check (C's `infer` plugged into our `fit_experiment`, 5 panels, 10 fits): no crashes, no missing
keys, 0 twist-angle leaks. Pinned fits: wong low_res (1.06, 4, 0.7), wong high_res (1.00, 4, 0.8),
oh2021 (1.08, 8, 0.7), choi (1.06, 9, 0.7), zhang (1.00, 4, 0.7). Wong vs Oh is **inconsistent**
(Δε = −4 for both Wong panels), which matches D-036's "ε refused: biased".

**If wrong.** If C changes where `infer` reads the calibration, (1) silently breaks again; the test
`test_pe_forwards_stripped_panel_meta` only checks our side. If the authors' calibrations are off by
more than the pin tolerance, pinned fits are confidently wrong and free fits are the better primary.
If unvalidated panels are actually fine, Task 3 loses three panels of evidence. Ignoring sigmas means
no real-data θ can be called imprecise until C adds a calibrated bias term, so a genuinely noisy θ
would show as "provisional", not "refused". If temperature doesn't matter at (1.06, 4, 0.7), the run
costs one night of compute and tells us nothing extra.

---

## D-038 — 6 K solver runs: no evidence that 6 vs 11.6 K thermal smearing matters (symmetric phase only)
*2026-12-15 · D · active*

**Context.** D-036 planned one validation run and 6 K runs to test whether the 11.6 K IPT grid
carries a temperature bias against 0.2–6 K STM data. Validation passed (39/39 points, gap 0.10,
resets identical to the shipped file). The two 6 K sweeps (θ 1.06°, ε 6, w0/w1 0.8 and θ 1.06°,
ε 4, w0/w1 0.7) lost 6 and 10 of 39 fillings to non-convergence, every one within 0.15 of a
window edge.

**Decision.** (1) The real-data writeup does not treat temperature as an explanation of the misfit
or as a correction term. The finding is scoped to "thermal smearing between 6 K and 11.6 K in the
symmetric phase", and it is explicitly **not** a statement about 0.25–0.4 K ordered-phase physics
in Oh, Choi or Zhang. (2) No further 6 K runs during the hackathon. (3) Step D's comparison prints
missing points, raw windows and reset brackets, and never skips a window missing on one side.

**Why.** Only one 6 K window is as tightly bracketed as at 11.6 K (ε6, k = 0), and it moves by
0.00. Every reset shift above 0.1 sits in a 0.3–0.4 bracket made by missing points. In a
Baseline-style 2D correlation with wong2020 fig1c (both panels, pinned and nominal axes), 6 K minus
11.6 K-with-the-same-holes is −0.007 to +0.028 in r, with mixed sign. That is no larger than the
hole artefact itself (up to 0.034) and far from the best shipped match (0.19–0.21). Commands and
tables are in `docs/worklog_d.md` section 8.

**If wrong.** If the non-converged fillings hide a real shift of about 0.15 at the resets, the
11.6 K grid carries a temperature bias of up to a third of the IPT–QMC gap (0.30–0.42), and fits
that read reset positions are off by that much. Re-converging those fillings (more iterations or a
different start, against D-036's fixed `--maxit 200`) would settle it. Ordered-phase effects at
0.25 K are untested by construction.

---

## D-039 — Audit fixes to realdata: blind vs post-fit verdicts, per-panel pins, allowlisted panel_meta
*2026-12-15 · D · active*

**Context.** An independent audit of `realdata.py` found seven defects: a QMC row-order bug, gap
inflation in `by_interval()`, a wrong ε lower bound on a non-monotonic curve, a pin tolerance in
volts that was not a pin on low-lever-arm devices, a twist-angle leak on zhang2026/fig1b, circular
"supported" θ verdicts, and a one-boolean consistency check. Two sentences in D-037 and the
worklog were also wrong: D-036 does not predict Wong's low ε = 4, and Oh's 1.08° is the top of the
w0/w1 = 0.7 slice.

**Decision.** Amends D-037 (3) and (4). (1) `PIN = dict(dv_rel_tol=0.01, vcnp_tol_nu=0.05)`.
`pin_kwargs()` converts that to volts per panel (0.05 × V/ν). (2) `build_pe` forwards only
`PANEL_META_ALLOW` keys, asserts no "twist" anywhere in the fit input, and refuses panels without
`bias/gate/didv`. `panel_flags()` reports field ≠ 0, < 2 ν span and bias-dependent filling.
(3) `blind_verdicts()` never sees the authors' angle: ε refused/biased, θ provisional (kind
boundary-capped / axis-sensitive / uncalibrated-sigma, never "supported"), w0/w1
refused/uncalibrated. `post_fit_check()` alone compares with `twist_angle_deg`.
(4) `consistency_check()` reports θ, ε and w0/w1 separately for three pairs, including the
intra-device wong low_res vs high_res control. (5) `qmc_bias()` reports `unachievable_on_grid` and
no lower bound when IPT's width(ε) peaks inside the grid. It adds `strain_control` (QMC #3 − #2),
and `qmc_baseline_check()` scores QMC #2 through the kit's Baseline.

**Why.** The old 0.5 V pin was 0.39 ν on Choi and 0.22 ν on Zhang, looser than C's free-axis
bound (±0.211 ν). "Supported" from a match with the authors' angle used the answer as evidence.
A denylist missed `twist_angle_note`. QMC #2 through Baseline picks ε = 10 and ranks the true ε = 6
twins 48th and 55th of 86, with w0/w1 0.8 vs 0.9 only 0.03 apart in r: ε and w0/w1 read off an IPT
grid match are not calibrated. Strain (0.15 %) shrinks QMC windows by 0.15–0.35 and moves resets
0.08–0.14 earlier, matching IPT's bias in sign and size, so narrow windows in real data cannot be
attributed to the solver alone. The row and fragment fixes leave every published `qmc_bias()`
number unchanged.

**If wrong.** If C's `infer` reads panel_meta keys outside the allowlist, it now silently loses
them. Re-check when C's code lands. If 0.05 ν is tighter than the real calibration error (Wong:
±0.5 V read off ticks ≈ 0.05 ν; Choi: ±0.05 V ≈ 0.04 ν), pinned fits are confidently wrong and the
free fit should be primary. If QMC #3 differs from #2 in θ or ε as well as strain (the README does
not say), `strain_control` mixes the two. If the 2 ν zoom-in threshold is too strict, useful
partial panels get flagged.

---

## D-040 — Off-grid 11.6 K sweeps at θ = 1.12, 1.14, 1.16° (ε 6, 8) from validated Călugăru table rows; still no 2 K
*2026-12-16 · D · active*

**Context.** D-036 (1) capped solver runs at θ ≤ 1.10° because `cascade_hunters.params` refuses
θ > 1.10° and building inputs from the Călugăru tables ourselves looked like inventing them. Samuel's
off-grid finding (`a/axis-fit` logs 31 and 33, team report 16 Dec; not re-computed on this branch)
shows a sample beyond the top grid edge does **not** saturate at the edge: C's matcher lands it
*inside* the grid with high confidence (synthetic Δ = +0.04° past the edge: 94 % interior, mean
θ = 1.029° vs true 1.10°, median max_p 0.89–1.00; real Wong Ext. Data Fig. 4b at 1.21° returns
θ = 1.02°, max_p = 0.56). So an off-grid sample like oh2021 (1.13°) cannot be diagnosed by edge
saturation, and the grid has to extend past 1.10°. Samuel is not splitting the runs, so D runs all
six.

**Decision.** Amends D-036 (1). (1) Build IPT_PARAMS for θ = 1.12, 1.14, 1.16° at w0/w1 = 0.8,
ξ = 10 nm, ε = 6 and 8 with `scripts/build_offgrid_params.py`. The script reads the w0/w1 = 0.8
single-particle row and the ξ = 10 nm interaction column directly from `tables_for_arxiv_2.pdf`
(arXiv:2303.03429 e-print). The tables step in 0.02°, so these are table nodes
(`theta_interpolated: false`). Each page pair is anchored by its caption θ and its page index, and
a mismatch aborts. (2) Gate: the script must reproduce every `thf` value (16 keys, 12 of them from
the table) and every numeric `single_particle` / `interaction` / `coulomb` value of the shipped
`th1.06_xi10_eps6` **and** `th1.10_xi10_eps6` to < 1e-4, or it writes nothing. Result: max |diff|
= 0 on both (also 0 on the shipped ε = 8 files). (3) Run all six sweeps with the organisers' grid
settings copied from `tbg-ipt/scripts/grid_2026-12-11.sh`: `IPT_TERMS=lmf`, T = 11.6 K, ν 0..4.0
step 0.1, ±300 meV, `--maxit 200`, then `src/fill.py` on each folder. Order: th1.12_eps6,
th1.14_eps6, th1.12_eps8, th1.14_eps8, th1.16_eps6, th1.16_eps8, so Oh's 1.13° bracket finishes
first. Output goes in `runs/` (gitignored). (4) **No 2 K runs.**

**Why.** (1) The parameters are not extrapolated or invented. They are the published table rows,
run through the exact formulas of the shipped files, and the zero-difference gate on two shipped
angles shows the extraction and formulas match what the organisers used. (3) Same settings as the
shipped grid, `fill.py` included, so the new cascades are comparable to the 86 shipped ones and are
not a new solver configuration. ε = 6 and 8 bracket QMC #2's ε and C's fits without spending time
on 4 and 10. (4) D-038 found no 6 vs 11.6 K effect in the symmetric phase that the data can
resolve. The low-T physics IPT misses is the ordered phase (QMC `cascade_plot_5`, 5.8 K), which no
temperature setting adds to IPT. k_B · 2 K = 0.17 meV is below the solver's frequency step
(`--dw 0.25` meV). The 6 K sweeps already lost 6–10 of 39 fillings to non-convergence, and 2 K
would lose more.

**If wrong.** If the PDF text order changes for some angle (the pypdf quirk), the caption/index
anchor aborts rather than mislabelling; the gate only checks 1.06° and 1.10°, so a row-shift that
affects only higher pages would pass. The per-row length checks (15 single-particle, 25 ξ
columns) limit that. If these off-grid cascades enter a task-2 grid by accident, they break D-036's
"86 shipped cascades only" rule for task 2; they are for task 3 (oh2021 bracket) only. If fill.py
seeds a reset point onto the wrong branch, a window edge moves by one ν step (0.1); `fill.py` logs
the spread to `alt/`. If ordered-phase physics dominates Oh at 0.25 K, an interior θ fit at
1.12–1.14° is still a symmetric-phase fit and θ stays *provisional*.


## D-041 — Off-grid Oh result: the 92-cascade library does not localise 1.13°; `infer_diagnostics` / `NoFitError` contract for real data
*2026-12-16 · D · active*

**Context.** The six D-040 sweeps finished (`runs/offgrid_11p6K.log`, "queue finished"; one restart
after a full disk). C's `main` (merged 16 Dec) now exposes `infer_diagnostics` → (Prediction,
AxisFit, {r_star, at_bound, kept_frac}). It raises `NoFitError` instead of returning a uniform
fake, and it takes `CascadeMatcher(extra_cascades=...)` / `load_extra_npz`. Sam ran
th1.12_xi10_eps8 independently on another machine.

**Decision.** (1) Pack the six sweeps with the organisers' `export_hf.export_grid` (staged symlinks
`runs/offgrid_stage/th<θ>_xi10_eps<ε>` → `runs/offgrid_hf/theory/ipt/`). Use them only in task 3,
through `CascadeMatcher(extra_cascades=...)` (92 cascades). Task 2 stays on the 86 shipped
cascades (D-036). (2) Record the Oh result as: **θ provisional (boundary-capped), not localised.**
The pinned fit moves from th1.08_w0.7_eps8 (r* 0.319) to the new edge th1.16_xi10_eps8 (r* 0.322,
`at_bound = θ`, max_p 0.997). The move survives a |ν| ≤ 3.5 mask. Dropping 1.16° sends the fit
back to th1.08_w0.7_eps8, and 1.12° gets no weight. In-grid controls (Wong low_res, Choi) keep θ,
ε and the top-1 cascade. (3) Cross-machine diff (ours vs Sam, th1.12_xi10_eps8):
- `params_json` is the same JSON (one trailing newline differs), with the same 40 ν points.
- max |ΔA_f| is 70.7 % of peak at ν = 1.70, and differs at 3.90 too: reset-edge bistability.
- The other 38 points agree to 0.10 % (A_f) and 0.08 % (A_c).
- `pinned_windows` (4 meV) are identical.
- **Pre-registered cross-machine verdict (Sam, log_c_ml entries 42-43): PARTIAL.** PASS required
  max|ΔA_f| ≤ 1 % of peak at every common filling; 38/40 fillings agree within ≤ 0.1 %, and the
  2 reset-edge points (ν = 1.70, 3.90) differ.
- Sam's same-machine test (entry 43): re-running ν = 1.70 twice on his own machine, same seed and
  parameter file (4 and 8 threads), gave solutions 84 % and 11 % of peak away from his original
  run. The outlier is solver multistability, not machine dependence. Oh puts ~0 weight on 1.12°,
  so a ν ≈ 1.7 ambiguity there does not affect the Oh conclusion.
- We use the cascade in task 3 with reset points uncertain by one ν step.
(4) The real-data contract in `realdata._run_backend`:
- Prefer `backend.infer_diagnostics`, then `infer`, then `predict`.
- Pack `r_star`, `at_bound` (and `kept_frac`) into `fits[mode]`.
- Catch `NoFitError` (the backend's own class or `ch_team.inference.NoFitError`) per mode. A panel
  with no scorable mode returns `status = "unfit"`, the reason in `refused_why` / `unfit_why`, and
  `blind_verdicts = {all: refused/unfit}`. A panel with one unfit mode keeps the other.
- Any other exception still raises. oh2021/fig1d is the live case (1.6 ν zoom-in).

**Why.** (1) The organisers' packer and C's own loader mean the extras are rendered exactly like
the shipped cascades. The one difference is C's 0.251 ν gap allowance for extras, which covers the
0.2 gaps left where ν = 1.70 did not converge at 1.14/1.16°, ε 6. (2) A posterior that jumps to
whichever θ is the library edge, for Δr* = +0.003 and with the neighbouring 1.12/1.14 nodes
ignored, shows misspecification, not a measurement of 1.13°. Calling it "Oh fits 1.16°" would
overclaim. Calling it "agrees with 1.13" would be circular. (3) The disagreeing points are the two
where `fill.py` documents competing solutions, and Sam's same-machine re-runs of ν = 1.70 disagree
with each other by as much as the two machines do, so the difference is solver multistability,
not the machine. PARTIAL is the honest score under the pre-registered rule; it does not block use. (4) A crash on one panel used to abort `consistency_check` and every downstream
table. A silent fallback would fake a fit. `unfit` with the reason is the honest middle, and
`r_star` / `at_bound` are what every real-data number must be quoted beside (task3_explore §3).

**If wrong.** If the 1.16° jump is real physics (Oh's θ above 1.16°), only sweeps at 1.18–1.20°
would show it. The fit would then keep moving to the edge, which is indistinguishable from
edge-seeking without a better model. If w0/w1 = 0.7 extras at 1.12–1.16° existed, Oh might stay on
0.7 and the jump could shrink; we ran only 0.8 (D-040). If C renames `NoFitError` or drops
`infer_diagnostics`, `_run_backend` falls back to `infer` / `predict` and NoFitError is no longer
caught by type; `test_nofit_error_gives_clean_unfit_status` imports C's class and fails first.
`post_fit_check` still uses the shipped θ range (1.00–1.10°), so on the 92 library Oh's +0.03°
reads `reported_outside_grid`, not `disagrees`.

## D-042 — J1 feature attribution: mask B's boxes against same-energy contiguous controls; report the result as a null
*2026-12-16 · Michael · active*

**Context.** J1 asks which features drive the fit. C's matcher scores whole maps by correlation, so
attribution means hiding pixels and watching r* and the top-1 cascade. Hiding pixels moves r* on its
own, so every feature mask needs a same-size control. B's pinned windows cover 18–63 % of the ν
columns (Oh 51 % / 63 % by cleaning, Choi 56 %), so a box shifted in ν almost always lands on another
window. A box shifted in energy lands where theory and data agree better, so it tests "low E vs high
E", not "windows vs not". Scattered-pixel controls were tried first and dropped: neighbouring pixels
are correlated, and the scattered draws made the Oh window effect look significant (control spread
±0.004 vs ±0.033 with contiguous blocks).

**Decision.** `scripts/c_b_box_ablation.py` → `docs/c_b_box_ablation.csv`, with B's raw-unit boxes
(`docs/b_ablation_boxes.csv`, B-21/B-22) converted to canonical-grid masks by C's forward map. Axes
are fixed at C's ±40 mV pinned fits. Each feature class (union of its boxes per panel) is compared
against 5 seeded controls of the same pixel count, built from contiguous whole-column segments in
the same canonical E rows, outside all B boxes. `pool_ratio` = pool / hidden is reported, and rows
with ratio < 2 are read as a range, not an error bar. Windows are the primary feature; resets and
far branches are exploratory; energy-shifted controls are a side note only. Result: hiding windows
never flips the top-1 (0/6) and the effect is inconsistent against the controls; resets / far
branches flip the top-1 in 2/12 runs, both on Wong high-res, where a random same-size block also
flips it (1/5). Task 3 states: no single detected feature class drives the fit; the outer-energy
band does (`docs/c_j1_ablation.csv`: fitting only |E| ≤ 10 mV flips the top-1 on 5/5 panels).

**Why.** A control at the same energies and the same pixel count is the only comparison that
isolates "this feature" from "this many low-energy pixels". A clearly controlled null answers J1
more honestly than a positive read off an unfair control.

**If wrong.** If a better control (e.g. matched shape at the same E) shows windows consistently
above it on most panels, J1 changes to "windows carry information beyond their pixel count". Rerun
`scripts/c_b_box_ablation.py` with the new sampler and update §5.1 of `docs/task3_explore.md`.
