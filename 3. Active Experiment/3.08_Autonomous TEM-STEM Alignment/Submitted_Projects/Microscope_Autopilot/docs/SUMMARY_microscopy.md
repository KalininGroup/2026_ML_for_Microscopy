# Microscope Autopilot — Microscopy Hackathon 3 summary

## The problem

Alignment — focus, stigmation and the probe corrector — takes a large part of every
TEM session and burns beam dose. Language models can write alignment code, but a
model inside the control loop is slow, irreproducible, and forbidden by challenge
rules. And an AI-operated instrument is only trustworthy if you can see which model
did which step and what it cost.

## What we built

**Microscope Autopilot** runs in two modes.

- **Workshop (offline).** A skill foundry plans alignment strategies with a
  judgement model, writes candidate skills in parallel with labour models, checks
  every candidate statically (allowed imports only: numpy, scipy, scikit-image,
  torch, jax, math; no file/network/process access; blocked scorer methods rejected
  before running), scores each candidate on the TEM-view digital twin in a
  sandboxed subprocess, repairs failures, and keeps a leaderboard. The winner is
  plain numerical code with **no model calls at run time**.
- **Flight (on the clock).** The winning skill runs alone against the instrument
  behind a data-driven safety gate. Every command and every model call is one row
  in an append-only JSONL ledger: requested model, **served model**, tokens,
  latency, cost, gate verdict. A single-file replay viewer reads the ledger.

Model calls go through Fireworks Nexus Auto; the ledger records which model
actually served each call, and the same tournament can be run with models pinned
for comparison (see `docs/RESULTS.md`; on our plan the pinned conditions returned
403 and are recorded as not measured, not estimated).

## Measured results

**Dec 17 update.** The focus numbers below are the first version. On 100 fresh seeds it failed
twice (92.48, below the baseline's 93.66). The final file reads the knobs back, falls back to the
kit's routine when the joint fit gives up, and corrects a 1.3 nm bias in the kit's CTF fit with a
calibration measured on training seeds. It scores **99.7 / 99.9** on seeds 1-10 / 11-20 and
**99.75** on 100 untouched seeds (121-220; 100 of 100; 7.6 acquisitions against the baseline's
8.7 on seeds 21-120). With the corrector at 100, `evaluate.py` prints a challenge 2 leaderboard of
**99.8 / 100.0** on seeds 1-10 / 11-20.

All numbers are from commands recorded in `docs/RESULTS.md`.

**Challenge 2, TEM focus and stigmation (`tem-focus-stig`, seeds 1-10).** The
foundry produced 14 candidates in 15 model calls (cost USD 0.3861). The winner,
strategy `vectorial-joint-fit`, measured the CTF response with `fit_ctf`, estimated
a 3x3 Jacobian of the measured defocus/astigmatism vector against the knobs, and
took one damped joint step plus a short polish:

| Submission | Mean score | Mean acquisitions |
| --- | --- | --- |
| `submissions/tem_align.py` (foundry winner) | **94.6** | **6.9** |
| kit `baseline_submission.py` | 93.6 | 9.0 |

Per-seed scores 93-98. Explanation in `submissions/tem_align.md`.

**Challenge 2, probe corrector (`corrector-ronch`).** The foundry's 12 candidates
all scored 0, so this one was built by hand from the physics. A Ronchigram is a
shadow image whose local magnification is the Hessian of the aberration function;
two Ronchigrams at ±20 nm defocus give that Hessian linearly through the
difference of their structure tensors, and one least-squares fit returns C1, A1,
B2, A2, C3 and A3 together. An affine calibration learned on local training seeds
(labels from `tem.reveal`, never seeds 1-20) removes the specimen bias, and a damped
closed loop applies the corrections. `evaluate.py`: **100 on every one of seeds
1-20** (41.4 / 51.0 acquisitions on 1-10 / 11-20); held-out training-range seeds
1301-1350: 99.98. With tem-focus-stig in the same file the challenge-2 leaderboard
number is **97.3** (seeds 1-10) and **97.2** (seeds 11-20).

**Challenge 5, sample / instrument / beam.** Explainable rules on the 30 labelled
development series (no tuning on anything else): registration residual drift,
fixed detector hot pixels, a persistent step in the power spectrum (translation
invariant, immune to sub-pixel stage-registration error), dose-regime physics for
graphene and protein in ice, late astigmatism/focus steps, and the README's
materials priors. Leave-one-out cross-validation: macro-F1 **93.5** with thresholds
re-fitted per fold (100.0 in-sample). The 8 of 90 cases near a threshold are listed
as "not sure" in `submissions/sib_rules.md`. Hidden test score: not measured.

**Routed evaluation.** Same task, seeds and candidate budget under Nexus Auto:
best mean score 94.5, 8 model calls, 13,555 prompt / 72,905 completion tokens,
290.4 s, USD 0.1848; served mix deepseek x6, glm x1, kimi x1.

## Why it matters

The ledger turns "an AI aligned my microscope" into an auditable record: which
model touched which step, what the gate refused, what it cost. Cheap models do the
bulk writing; the flight runs without any model at all, so it is fast, repeatable
and rule-compliant. The same Workshop loop is instrument-agnostic: a second
instrument is a new board and adapter.

## Limits

Simulated instruments only; research and training use; no clinical claims. The
corrector calibration is specific to the twin's carbon film and 45 mrad aperture. The pinned-model comparison could not be run on
our plan. The replay viewer was verified statically and by script, not in a live
browser. A challenge-5 score on simulator data is not proof a method works on real
data. Code, data and results are open in the repository; no secret is committed.
