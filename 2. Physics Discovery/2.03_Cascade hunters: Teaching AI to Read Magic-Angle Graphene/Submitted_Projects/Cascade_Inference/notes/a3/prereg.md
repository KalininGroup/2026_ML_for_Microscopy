# A3 preregistration and lock (written 2026-12-17, before any tuning look)

Status: **locked** at the commit that adds this file (its SHA is recorded in `notes/a3/log.md`). No tuning,
dev, holdout, blind or real-data look has been made by A3. Exposures before the lock: fitting partition
[0, 1032) in-sample scores (T1 v2 and v3, see `notes/a3/ledger.md`) and the README's baseline dev aggregates.

## Locked specification

- Entry point `approaches/a3/method.py::build(config, seed, files)`. Extractor v3 `approaches/a3/extract.py`
  (thresholds in `CFG`; references use `REF_CFG`, identical rules on a |g| <= 34 V landmark support), references
  `approaches/a3/refs.py` (86 IPT cascades, nuisance_off, noise off, nominal 1 V gate grid at phases 0, 0.25, 0.5,
  0.75 V, phase-averaged, >= 3 phases required), matcher `approaches/a3/matcher.py`, variants
  `approaches/a3/variants.py`. No artifacts (`files` empty); everything else is committed Python and JSON.
- Configs `configs/a3/{core,absolute,energy,geometry,no_pin,asym,alternative}.json`, seed 31 (unused by the
  deterministic method). Feature biases and scales from `approaches/a3/fit.py` on training [0, 1032) with
  extractor v3 at commit `ff0996bd5892a2e32b705a9031449ea6d78a9fb5`; fit JSON sha256
  `f7c25d92a0e3a0de49a7d31583eb4246497fbf6a39bffcfa9b9446ad4795e120`, copied to
  `results/curated/a3/fit_v3.json`. Regenerate with:
  `featurize.py refs refs_v3.npz`, `featurize.py train 0 1032 fit_feats_v3.npz --baseline`,
  `fit.py refs_v3.npz fit_feats_v3.npz fit_v3.json`, `make_configs.py fit_v3.json <sha> ff0996b...`.
- Distance: Huber (c = 1.5) on (f - b - mu)/s, equal total weight per family, common coordinate set J = query-
  available features that are finite for all 86 templates; family-level fallback to a frozen whole-support summary
  (geometry: pinned-column fraction `pinfrac`; energy: median |E*| `medabsE`; weight: mean central fraction
  `Lall`; asym: mean signed asymmetry `Aall`). Missingness is never a predictor. Degenerate input (no usable
  coordinate): predeclared constant (theta 1.04, eps 7, w0w1 0.8). Ties: ascending (theta, eps, w0w1).
  `alternative`: same coordinates and fallbacks, Mahalanobis with the pooled fitting-residual correlation shrunk
  30 % toward identity, z clipped at +-4. No uncertainties are reported (a distance margin is not calibrated).

| Variant | Families (features) | Role |
|---|---|---|
| core | geometry (P1, b0, w0, rr); energy (J1, J2, de55, de70, de85); weight (La, Lb) | primary candidate |
| absolute | geometry (R1, R2, D1, W1, B0, W0); energy (dep1, dep2, epin, e55, e70, e85); weight (La, Lb) | calibration control |
| energy | energy family of core | family control |
| geometry | geometry family of core | family control |
| no_pin | geometry (rr only); energy; weight | pinning increment |
| asym | core + asym (Aa, Ab) | asymmetry increment |
| alternative | core features, regularized Mahalanobis | secondary candidate |

## Hypotheses and how they are judged

- H1 (training only, theory + diagnostic partition [1032, 1548)): matched-slice finite differences of template
  features per axis, availability, retained-signal ratios B_ja, local Jacobian singular values; nearest-neighbour
  discrimination per axis (truth vs immediate neighbours sharing the other two coordinates, half credit for ties or
  unresolved, equal weight per draw within an axis).
- H2 (training only): the same discrimination for the relative coordinate set (core) versus the absolute set
  (absolute) on miscalibrated and mixed draws, paired by draw, with availability and raw errors; whole-draw
  resampling within levels, 10,000 replicates, seed 3103.
- H3: weighted near-hit S of core (and alternative) versus `baseline/official` on the tune runner. Tuning gives
  aggregates only; no paired interval is computed from tuning (deferred to the lead). The training diagnostic
  partition provides a paired bootstrap Delta S (core - baseline, alternative - baseline), same seed and replicates.

## Tuning plan (cap 8 looks, one run each, no rerolls, failures count)

Order: 1 `baseline/official`, 2 `a3/core`, 3 `a3/absolute`, 4 `a3/energy`, 5 `a3/geometry`, 6 `a3/no_pin`,
7 `a3/asym`, 8 `a3/alternative`. Each from a clean tree at a committed revision with unchanged evaluator code.
Skip a variant only for budget with a recorded reason; priority order if budget binds: baseline, core,
absolute, alternative, then the family and increment controls.

## Selection and eligibility

Eligible finalists: `a3/core` and `a3/alternative` only, each requiring a complete runner record (valid finite
prediction for all 60 cases), passing A3 tests, deterministic replay and order independence on training draws,
and a conservative 240-map runtime projection within the 30-minute worker limit. Recommend the higher tuning S
for lead review, ties to core. If neither exceeds the same-runner baseline S, recommend retaining the baseline and
report A3 as a negative/diagnostic result. Controls cannot become finalists. Report core versus baseline
regardless. The lead owns any dev diagnostic, freeze and holdout.

## Stopping rules

Stop at 45 cumulative compute minutes (ledger in `notes/a3/log.md`), at the planned endpoint after the eight
looks and the handoff, or on any suspected leakage (quarantine, notify lead). No design change after the
diagnostic partition except a disclosed bug fix made before any tuning look; no change at all after the first
tuning look.
