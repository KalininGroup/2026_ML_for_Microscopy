# Lead ledger

User authorization 2026-12-17, base `ca6fcd3a7e34149b7dd669f27f21a0db5a8ad178`,
[assignment](GOAL.md) and [plan](plan.md) committed at `8e7af75`.
The lead works locally on main. All timestamps UTC. Commands below use
`source env.sh`, `umask 077`, single-thread libraries, offline mode,
`TMPDIR=$PWD/scratch`, CPU affinity 0,12 and 6 GiB address-space cap.
Runs use the pinned dataset and lock recorded in each local plan and
record. Outer command timeouts supplement the worker timeout. No research
jobs in the historical experiment directories. The initial read-only
environment check passed. An initial affinity shell quoting issue during
source review was fixed and checked before any research operation.

## Inventory

- `p4-8c4ba4ebf73849f3877fd5d44b0ee025` started 21:49:16 at
  `ed7a882a527a38855fef29455ea4acddacceb0cc`. Command
  `timeout 120 .venv/bin/python -m approaches.phase4.prepare`.
  The two array-custody fixtures passed before this job. Status complete.
  0.84 s in the ledger (about 4.2 s including tests and startup),
  102,568 KiB maximum process RSS, 2.2 MB private outputs.
  All four selected panels were usable. The other modalities and
  limited or non-AA scans are excluded per plan. Only shuffled transport
  used system entropy. The source key remains private.
- Shapes and unlinked physical ranges justified the support and unit
  scenarios in [the numerical lock](methods.md). No pre-fit visual
  inspection of maps. Theory text headers indicated occupation or signed
  filling in the first column, depending on group. No result selection.

## Controls, prediction and disclosure order

- Numerical addendum and configuration committed at `450721a`. Initial
  unittest discovery with `-s approaches/phase4 -t .` failed at import
  because this is a namespace directory. Calling both test modules by name
  passed 10/10 fixtures (0.068 s). No fit on a failing test invocation.
- `p4-23d53b7fedc94be4a876a0d281eb2139`, 21:56:12,
  `9ccfd6df7908509db2897e857a85b47f9a4f13c6`,
  `timeout 600 .venv/bin/python -m approaches.phase4.run controls`,
  complete, 36.16 s, 172,192 KiB max process RSS. 60 training controls
  [48000, 48060), all included. P exact 20/20, 18/20, 12/20 by level.
  Median ρ 0.938. Quantiles describe the simulator, with no decision
  threshold, empirical experimental coverage or changes to the lock.
- `p4-98cf34eb6c1e46b2b32a9e15c4438be8`, 21:56:56, same revision,
  `timeout 1200 .venv/bin/python -m approaches.phase4.run fit --prepared p4-8c4ba4ebf73849f3877fd5d44b0ee025`,
  complete in 81.79 s, 204,936 KiB max process RSS. All four anonymous
  profiles including alternatives, three A1 and A3, two A4 with two scale
  stress cases each. No extrapolation for unavailable comparators. No
  failed, repeated or partial prediction jobs. Empirical controls and
  primary job used random order and no random prediction choices.
- At 21:58:23 or earlier ran
  `.venv/bin/python -m approaches.phase4.seal p4-98cf34eb6c1e46b2b32a9e15c4438be8`.
  [Freeze](freeze.json) committed as `d69907e675889bb73c5af3acfb0dd845ab304bc8`
  at 21:58:36. Verified at 21:58:42. First unfiltered panel documentation
  and metadata review at 21:58:48. The prompt disclosed the intended
  Wong–Oh pairing, and nominal simulator settings and recognizable physical
  ranges were known. The randomized key stayed out of human review. No
  measured angle or answer was seen before the freeze. The original
  simulator used Wong instrument priors. The pipeline has no claim to
  being independent of instrument design, or to adversarial isolation.
- Documentation conflict found after sealing. Oh Methods, sample preparation,
  links Oh B to Wong A, but supplied Oh Fig. 1c,d are Oh A. Compare them
  as different devices. Wong low and high provide the repeat. Choi Fig.
  4a is AB according to its panel metadata. Retain its frozen results as
  an out-of-domain extension, without claiming AA comparability. No new
  estimates after disclosure.

## QMC input investigation

The three comparison fixtures passed. The first theory-only job
`p4-ea6ee21e905b477ba629e77e4ade6133` at `1ae0a2b` failed in 0.44 s,
104,284 KiB maximum process RSS. Group 1 had a repeated axis. No
comparison was computed. Check coordinate multiplicity, repeat agreement
and rectangularity of all five sources in a separate logged job before
deciding whether a representation is defensible.

At 22:02 UTC and before computing solver comparisons, audit
`p4-d2257567646e45518efabde85e1881a9` found 223 exactly repeated
frequency coordinates (largest range 2.72 × 10⁻¹³) and two distinct
spectra at ν = −2 in group 1. Amendment for the rerun only concerns
input layout. Coalesce frequencies agreeing to 9 decimal places in meV,
requiring spectral spread ≤10⁻⁸ for every row, and keep one copy.
Analyze **both** ν = −2 spectra as separate alternatives (1, 1b)
with no averaging or preference. They are one reference group. Group 5
actually extends slightly past zero, so restrict to nonpositive native
fillings. The other three sources are rectangular with unique pairs.
The locked comparison metrics and all experimental outputs stay fixed.

## Disclosure and theory outcomes

- `p4-f6253f37d01547f38d830b20f5facdd4` at 22:00:25,
  `64cd9e80be8b66737b542f61d3947ff8c15b8de0`,
  `.venv/bin/python -m approaches.phase4.reveal`, complete
  in 0.40 s, 101,288 KiB max process RSS. Four joins, three pair
  comparisons. All primary angle differences are negative. On the actual
  repeat the maxima differ, but three triples are competitive on both.
  See the final report for the source conflict and limitations.
- First QMC job at 22:01 UTC, command
  `.venv/bin/python -m approaches.phase4.qmc` with an outer timeout,
  failed as recorded above. Input audit command
  `.venv/bin/python -m approaches.phase4.audit_qmc` at 22:02:26,
  `b1f28b3d063ea61cad43f6e36bb4cfa5e2c49dae`, complete, 2.79 s,
  128,864 KiB max process RSS. Both original attempts are retained.
- Four comparison fixtures passed after the input amendment. Run
  `p4-84fd593872af4e43ad743f6548699e5b` at 22:03:17,
  `11497f74d30a794d37e00a51804948628fa33753`, same QMC command,
  complete in 10.50 s, 150,852 KiB max process RSS. Both projections
  and three energy settings covered all five groups plus the alternative
  for group 1. No QMC training or solver calls. The symmetric 11.6 K
  reference pins longer and returns sooner than the nearest IPT spectrum.
  First departures coincide. The preferred screening for total intensity
  changes between energy windows. Other reference groups disagree in sign.
  Material matching and solver-only attribution remain unresolved.

## Exploratory theory follow-up and descriptive outputs

Registered **after** the first QMC results and disclosure, before further
computations. No new experimental variants, measurements or model choices.

- The profile over ε is unbalanced. On group 2 only, compare ε = 6 and 10
  (the two observed total-intensity optima) in each common (θ, w₀/w₁)
  stratum. Use the identical three settings, both projections, fixed
  physical filling and metrics. Count directions and summarize paired
  differences as high minus low for ρ, pin fraction, first exit, R1,
  R1 + W1 (local plateau end), W1, J1 and branch depth at 70% of the
  cycle. IPT has mirrored sides, so take only the positive side for its
  metrics, both for full image ρ. Use available pairs and report their n.
  Separately require both templates to be sampled within 0.025 of *every*
  0.1 node between 0.7 and 2.1, guarding the first return against missing
  solver points. Compare with unfiltered pairs. No p-values, selection
  or extrapolation. Single deterministic job, 120 s cap. These checks test
  whether the rise in the best ε generalizes at fixed geometry and whether
  the apparent energy dependence relies on missing points.
- Present the locked results from verified files. Show nominal and profiled
  readouts, calibrated gate locations of already frozen jumps, and their
  equivalent filling using published tick labels as a post-disclosure
  comparison only. Use all signs and retain censored events. Show the
  all-grid envelope of central weight and pin fraction from the precomputed
  QMC comparison, with the same support and projection as each diagnostic.
  Summarize alternative fits privately. Only qualitative conclusions,
  scientific summaries, provenance and derived figures go into Git.

The paired job `p4-b58105c70f2b413db7648c1ed4e4a0c9` (22:09:56 at
`c5f32bb`) failed its extra equality check, 2.42 s, 142,496 KiB. The
loader mirrors the available nominal nodes. Nearest filling around a
missing node can select different absolute fillings on opposite sides,
so the readouts need not be identical. No paired conclusion from this
attempt. Before retrying, check mirror symmetry **at equal sampled
coordinates**, count discordant node choices and side differences by
feature. Keep the registered positive-side pairing, the original nearest
rule, the full-image score replication check and all prior results.

Seventeen tests passed including the new sparse-grid symmetry check.
Run `p4-c1d897badd284028a2d9fd4bfca15930` (22:10:43 at `c5fe0ed`)
completed in 6.43 s, 142,544 KiB. Both paired attempts used
`timeout 120 .venv/bin/python -m approaches.phase4.paired p4-84fd593872af4e43ad743f6548699e5b`.
Two of 34 spectra each had one unmatched node. The aligned spectra
passed. In the standard total comparison, asymmetry, integrated central
weight, pin percentages and median absolute energy were affected in
these two. First-jump sizes fell across all 17 fixed geometries,
including all 14 well-sampled pairs. Full results in the supplement.

The next job verifies the seal, predecessor records and pairings, then
typesets summaries and draws three figures from the frozen results.
Deterministic, no training or fitting. A 120 s cap applies per render.
The local human-readable table of every parameter alternative is private.
The Git exports are specified in `configs/phase4/review.json`.

## Pause requested on 2026-12-17

All 21 Phase 4 tests passed. First review run
`p4-bbf9bf9e3ab443c7a350cff62776b6d8` at 22:16:51 on
`4842f9b55dce225dc1a56c09d64b32376b3fe711` completed in 2.45 s,
189,732 KiB max process RSS. Command
`timeout 120 .venv/bin/python -m approaches.phase4.review`. Verified
the freeze, join and upstream digests. Reviewed the five allowlisted
outputs and copied them byte-for-byte as drafts. The repeat plot has a
legend touching a point. Keep `alternatives.md` and all runs private.

At 22:17 UTC the user requested a pause and a checkpoint push. This
authorizes one push to the existing private origin. No visibility
change, publication or submission. Research paused with no active jobs.
See [handoff](handoff.md) for unfinished work.

## Resumed for final reporting

The user authorized resuming from `38939b7` for up to 40 minutes of
work, with local commits only. Finish the report, presentation summary,
submission paragraph and public-reproducibility checklist. Move the
annotation and legend above the right panel of the agreement figure
to keep every point visible. Regenerate the five curated exports from
the sealed records, inspect them, and then verify their byte digests
from a clean checkout. The only research command is the existing
120 s review. Use synthetic tests and read-only checks for the
preserved A4 artifact and submission. No new fits or predictions.

The corrected review `p4-f4373d2bbecd4974b95ac592e0e71ea8` started
2026-12-18 01:12:32 UTC at `6ae2d0eb02e6a83c0874e50727e5d3fa4f640efc`.
All 21 Phase 4 tests passed before rendering. The job completed in 2.48 s
with maximum RSS 189,676 KiB. The new agreement PNG was visually checked
and copied after digest verification. SHA-256
`9a1ac534cf16e6255ae22888962cd4d50d5c782cfd05d0de368f02fd5a5ea9c3`.
The other two PNGs and both numerical exports matched the checkpoint
byte for byte. The corrected render uses the same data and axis limits.

## Final verification

On clean main at `1ec176f7b691795e1e05b753cf65dc336fee351b`, the offline
locked environment check passed. All 21 Phase 4 tests and all three
submission tests passed, including the frozen worker's order check on
synthetic fixtures. Verified 84 relative Markdown links and anchors.

The command `timeout 120 .venv/bin/python -m approaches.phase4.review --check`
started 2026-12-18 01:18:24 UTC in run
`p4-e89d85a9a1114c3f887d5afdfc5ce994`. It completed in 2.72 s with
189,712 KiB maximum RSS. The sealed join and all predecessor products
passed verification. All three figures, the numerical supplement and
the aggregate provenance matched the committed exports byte for byte.

Read-only SHA-256 checks matched the archived digests for
`artifacts/a4/direct_s31.npz`, `submission/cascade_hunters.csv`,
`configs/a4/direct.json` and `uv.lock`. The tracked evaluation, simulator,
methods A1–A4, submission and environment had no diff from the Phase 4
base. The Phase 4 seal, plans, configs and aggregate results matched the
pause checkpoint. Only the Phase 4 report, renderer, agreement figure,
presentation copy, submission paragraph and release documentation were
updated. All commits after the checkpoint are local.
