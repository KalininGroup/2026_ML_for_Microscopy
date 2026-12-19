# Results

Every number here comes from a command that was run, with the command and seeds next to it.
Anything not measured says "not measured".

## Challenge 2, final submission (Dec 17): focus fix and CTF-fit calibration

Final `submissions/tem_align.py`. Run in a cloud Linux workspace (Python 3.13.18, numpy 2.5.5, scipy 1.18.1,
Node 22.23.5) from a clone of `scaffold`, TEM-view at `54f8bba`. Before any change, the earlier file reproduced the
laptop's seeds 1-3 there exactly (focus 93, 95, 95; corrector 100, 100, 100). Raw output: `results/final/`.

```
TEMVIEW_ROOT=<TEM-view> python <kit>/challenges/02-auto-alignment/evaluate.py submissions/tem_align.py --seeds 1-10
TEMVIEW_ROOT=<TEM-view> python <kit>/challenges/02-auto-alignment/evaluate.py submissions/tem_align.py --seeds 11-20
TEMVIEW_ROOT=<TEM-view> python <kit>/challenges/02-auto-alignment/evaluate.py submissions/tem_align.py --seeds 21-70 --task tem-focus-stig
TEMVIEW_ROOT=<TEM-view> python <kit>/challenges/02-auto-alignment/evaluate.py submissions/tem_align.py --seeds 121-220 --task tem-focus-stig
```

| Seeds | Task | Mean score | Lowest | Succeed | Mean acquisitions (range) |
| --- | --- | --- | --- | --- | --- |
| 1-10 | tem-focus-stig | **99.7** | 99 | 10 of 10 | 7.4 (6-9) |
| 1-10 | corrector-ronch | **100** | 100 | 10 of 10 | 41.4 (22-72) |
| 11-20 | tem-focus-stig | **99.9** | 99 | 10 of 10 | 7.5 (6-9) |
| 11-20 | corrector-ronch | **100** | 100 | 10 of 10 | 51.0 (22-120) |
| 21-70 | tem-focus-stig | **99.78** | 99 | 50 of 50 | 7.96 (6-21) |
| 121-220 (untouched until the file was frozen) | tem-focus-stig | **99.75** | 99 | 100 of 100 | 7.63 (6-16) |

Leaderboard printed by `evaluate.py`: **99.8** on seeds 1-10 and **100.0** on seeds 11-20 (means of the two tasks:
99.85 and 99.95). The corrector half of the file is unchanged from WP05. Leaderboard on the secret seeds: not measured.

**How the focus skill got here** (focus task, seeds 21-120; raw output in `results/independent_check_dec17/`):

| Version | Mean score | Succeed | Mean acquisitions |
| --- | --- | --- | --- |
| First foundry version (commit `ae1c82c`) | 92.48 | 98 of 100 (scores 0 and 50) | 6.5 |
| Knob read-back + fallback, no calibration | 94.22 | 100 of 100 | 6.6 |
| Kit `baseline_submission.py` | 93.66 | 100 of 100 | 8.7 |

**The CTF-fit bias** (training seeds only, `tem.challenge` + `tem.reveal`; script `scripts/focus_calibration.py`,
data in `results/calibration/`):

- True defocus set exactly on the target (-65.8 nm), astigmatism nulled, seeds 1001-1020: `fit_ctf` reads -67.1 nm
  on all 20 seeds (1.3 nm low, standard deviation 0).
- True defocus -95.8 to -35.8 nm in 0.5 nm steps, seeds 1001-1003: the three curves are identical; the reading is
  0.2 to 2.0 nm low depending on the defocus.
- Known residual astigmatism at the target, seeds 1004-1005: fit_x = 1.090 true_x - 0.014 true_y - 0.166 and
  fit_y = -0.039 true_x + 1.124 true_y + 0.000 (nm), so the fit reports about 0.17 nm when there is none.
- The same bias shows in the kit baseline's own episodes: signed defocus error +1.29 nm (standard deviation 0.03)
  over seeds 21-120.

The final file embeds the 121-point curve and the astigmatism offset and gain and uses them only in its last
stage. Seeds 1-220 were never used to measure them.

**Independent review of commit `9ffd2c2`** (Dec 17, a second agent on a clean clone on another machine: Python
3.13.7, Node 24.14.1). It reproduced seeds 1-10 episode for episode (focus 99.7, corrector 100, leaderboard 99.8,
36 tests passed) and matched every number above to `results/`. It found one real defect: the polish stage did not
handle a reversed sign convention the way the explanation claimed. The final file now skips the polish when the
joint fit saw a reversed sign, undoes any polish step that fails to reduce the calibrated error, and stops when a
knob is pinned; `tests/test_focus_polish.py` covers these cases (40 tests pass). All 190 scored episodes (seeds
1-70 and 121-220 on focus, 1-20 on the corrector) have the same score and acquisition count before and after
that change; `results/final/` holds the runs of the final file.

## Mock demo flight (offline toy scope — NOT physics; never report these as TEM results)

Command (WP00, 2026-12-16): `.venv\Scripts\python.exe -m autopilot demo --seed 1`

| Seed | score_before (true error) | score_after | acquisitions |
| --- | --- | --- | --- |
| 1 | 32.36 | 5.69 | 45 |

Ledger: `runs/mock-seed1.jsonl`.

## Challenge 2 baseline (WP02)

Command (repo root, 2026-12-16):

```
.venv\Scripts\python.exe vendor\TEM-view-hackathon-2026\challenges\02-auto-alignment\evaluate.py vendor\TEM-view-hackathon-2026\challenges\02-auto-alignment\baseline_submission.py --seeds 1-3 --out runs\tem-baseline-seeds1-3.json
```

| Task | Seeds | Mean score | Success | Acquisitions used (per seed) | Seconds (per seed) |
| --- | --- | --- | --- | --- | --- |
| tem-focus-stig | 1-3 | 93.7 | 1.00 | 8, 10, 10 | 3.1, 5.1, 4.4 |
| corrector-ronch | 1-3 | 0 | 0.00 | 0, 0, 0 (baseline returns immediately) | 0.3, 0.2, 0.2 |
| leaderboard (mean of both tasks) | 1-3 | 46.9 | | | |

Raw episodes: `runs/tem-baseline-seeds1-3.json`.

## Challenge 2: tem-focus-stig, foundry winner (WP04)

**Foundry run** (board `tem-focus-stig`, seeds 1-10, 3 strategies, 2 candidates per
strategy, 2 repair rounds):

```
.venv\Scripts\python.exe scripts\run_foundry.py --board tem-focus-stig --seeds 1-10 --strategies 3 --candidates 2 --rounds 2 --out-root runs/foundry --ledger runs/foundry/ledger-wp04-tem-v2.jsonl
```

- 14 candidates: 13 scored, 1 rejected before running (empty model response).
- Winner: `r0-5b64e8`, strategy `vectorial-joint-fit`, **mean 94.6** over seeds 1-10
  with **mean 6.9 acquisitions** (foundry scoring). Leaderboard:
  `runs/foundry/tem-focus-stig-20261216-075540-f07a18/leaderboard.json`.
- Model calls in the run: 15 (1 judgement planner + 14 labour writer/fixer), all
  through `Router`; served mix: `deepseek-v4p1-flash-1214-ultrafast` 9 calls,
  `glm-5p3` 5 calls, `kimi-k3p1-pro-ultrafast` 1 call. Prompt tokens 29,500,
  completion tokens 134,804, cost USD 0.3861 (prices from `config/prices.toml`).
  Ledger: `runs/foundry/ledger-wp04-tem-v2.jsonl`.
- An earlier run (`runs/foundry/ledger-wp04-tem.jsonl`) scored only 80.1 because 6 of
  8 writer responses hit the 4096-token cap and returned no code; fixed in the same
  package (cap 16384, `reasoning_effort=low`, truncated-fence extraction, baseline
  included as a reference in the writer prompt).

**Promoted submission** `submissions/tem_align.py` (same code as the winner):

```
.venv\Scripts\python.exe vendor\TEM-view-hackathon-2026\challenges\02-auto-alignment\evaluate.py submissions\tem_align.py --seeds 1-10
```

| Submission | Seeds | Mean score | Per-seed scores | Mean acquisitions | Per-seed acquisitions |
| --- | --- | --- | --- | --- | --- |
| `submissions/tem_align.py` (tem-focus-stig) | 1-10 | 94.6 | 93, 95, 95, 94, 95, 98, 93, 94, 94, 95 | 6.9 | 7, 8, 8, 6, 8, 8, 6, 6, 6, 6 |
| kit `baseline_submission.py` (tem-focus-stig) | 1-10 | 93.6 | 93, 94, 94, 94, 94, 93, 93, 93, 94, 94 | 9.0 | 8, 10, 10, 8, 10, 12, 8, 8, 8, 8 |

(Before WP05 the same file scored 0 on `corrector-ronch`; WP05 results below.) Raw episodes: `runs/evaluate-tem_align-20261216-080821.json`,
`runs/tem-baseline-seeds1-10.json` (baseline: `runs/tem-baseline-seeds1-10.json`).
Explanation: `submissions/tem_align.md`.

Fresh-seed check (seeds 11-20, same command with `--seeds 11-20 --task tem-focus-stig`,
outputs `runs/evaluate-tem_align-seeds11-20.json`, `runs/tem-baseline-seeds11-20.json`):

| Submission | Seeds | Mean score | Per-seed scores | Mean acquisitions | Per-seed acquisitions |
| --- | --- | --- | --- | --- | --- |
| `submissions/tem_align.py` | 11-20 | 94.5 | 94, 95, 94, 94, 95, 94, 96, 94, 94, 95 | 6.6 | 8, 6, 6, 7, 5, 6, 8, 6, 6, 8 |
| kit `baseline_submission.py` | 11-20 | 93.8 | 94, 94, 94, 93, 94, 94, 93, 94, 94, 94 | 8.4 | 8, 8, 8, 8, 8, 8, 10, 8, 8, 10 |

## Challenge 2: corrector-ronch (WP05) — solved: 100 on seeds 1-20

Method: Ronchigram structure tensor with a +-20 nm defocus probe gives the Hessian of
the aberration function linearly (G(+d) - G(-d) = 4 s d H); a least-squares fit of H
gives all ten aberration components from two acquisitions; an affine calibration
learned on training seeds corrects the specimen bias; damped (0.6) closed loop until
the correction is below ~pi/4 at 30 mrad three times. Explanation:
`submissions/tem_align.md`. Reproduce with `scripts/wp05_corrector.py`.

Training data (never seeds 1-20): 600 known residual states, 2 per training seed
1001-1300, labels from `tem.reveal()` on my machine only (`collect`, then `fit`);
offset refined twice from the loop's fixed point on training seeds 1351-1366 (`bias`).

**Held-out validation** (seeds 1301-1350, never used for fitting; `align()` from the
submission, then the true score), command
`.venv\Scripts\python.exe scripts\wp05_corrector.py validate 1301 1351` (run as two
halves 1301-1325 / 1326-1350 in parallel, by the identical scratchpad harness before the
script was moved into the repo):

| Seeds | Mean score | Min | Seeds below 100 | Mean acquisitions |
| --- | --- | --- | --- | --- |
| 1301-1325 | 99.96 | 99 | 1318 (99) | 40.5 |
| 1326-1350 | 100.0 | 100 | none | 48.6 |
| **1301-1350** | **99.98** | 99 | 1 of 50 | 44.6 |

**Official scorer, both tasks** (final `submissions/tem_align.py`):

```
.venv\Scripts\python.exe vendor\TEM-view-hackathon-2026\challenges\02-auto-alignment\evaluate.py submissions\tem_align.py --seeds 1-10 --out runs\wp05-eval-seeds1-10.json
.venv\Scripts\python.exe vendor\TEM-view-hackathon-2026\challenges\02-auto-alignment\evaluate.py submissions\tem_align.py --seeds 11-20 --out runs\wp05-eval-seeds11-20.json
```

| Task | Seeds | Mean | Per-seed scores | Mean acq. | Per-seed acquisitions |
| --- | --- | --- | --- | --- | --- |
| tem-focus-stig | 1-10 | 94.6 | 93, 95, 95, 94, 95, 98, 93, 94, 94, 95 | 6.9 | 7, 8, 8, 6, 8, 8, 6, 6, 6, 6 |
| corrector-ronch | 1-10 | **100** | 100 x 10 | 41.4 | 60, 32, 38, 22, 52, 30, 44, 72, 30, 34 |
| tem-focus-stig | 11-20 | 94.5 | 94, 95, 94, 94, 95, 94, 96, 94, 94, 95 | 6.6 | 8, 6, 6, 7, 5, 6, 8, 6, 6, 8 |
| corrector-ronch | 11-20 | **100** | 100 x 10 | 51.0 | 34, 46, 22, 56, 50, 58, 30, 120, 58, 36 |

Leaderboard (mean of the two tasks, printed by evaluate.py): **97.3** on seeds 1-10,
**97.2** on seeds 11-20. tem-focus-stig is unchanged (94.6 / 94.5, same as WP04).
Wall time per corrector episode 3.4-17.6 s (limit 300 s). Logs:
`runs/wp05-eval-seeds1-10.txt`, `runs/wp05-eval-seeds11-20.txt`.

### Earlier attempts (kept for the record)

Foundry run (seeds 1-10, 3 strategies, 2 candidates per strategy, 2 repair rounds),
ledger `runs/foundry/ledger-wp05-corrector.jsonl`, leaderboard
`runs/foundry/corrector-ronch-20261216-081203-7805ce/leaderboard.json`:

- 12 candidates (1 rejected pre-run), **all 12 scored candidates mean 0.0** over
  seeds 1-10. Model calls: 13 (deepseek x7, kimi x1-family x3, glm x3), 32,544
  prompt / 77,595 completion tokens, USD 0.6437.
- `submissions/tem_align.py` on `corrector-ronch` seeds 1-10: mean 0 (returns
  immediately for that task id).

Physics investigation on locally generated training data (`tem.challenge` +
`tem.reveal`, as the challenge rules allow — never in a submission):

- Knob model verified exactly: residual = knob + hidden, with A1/B2/A2/A3 as
  vectors (2-fold/1-fold/3-fold/4-fold angle conventions), defocus and Cs additive.
  Full cancellation reaches score 100 (flat 45 mrad) — the control loop is solved;
  only the measurement from the Ronchigram is missing.
- Ronchigram physics verified: image contrast is zero at perfect alignment and the
  local structure tensor G = <grad I grad I^T> is proportional to M², where M is the
  Hessian of the aberration phase at that angle; pure C1 and A1 at equal nm give the
  same isotropic G as predicted (verified on pure probes).
- A structure-tensor inversion prototype (calibrated on training seeds 1-6,
  validated on held-out seeds 7-9) recovers defocus to ~6 nm but not the
  astigmatism/coma terms: the model explains only ~50-60% of the measured tensor
  variance, and the 10-parameter inversion lands in wrong minima. After its
  correction the score stays 0 (flat ~2.5 mrad). Not promoted. That prototype
  touched seeds 1-9 for calibration; **none of its constants are in the final
  submission** (its calibration also used a wrong angular scale, 45/128 instead of
  45·1.08/128 mrad/px). What fixed it in the final version: the ±d defocus
  difference (linear in H, so no sign ambiguity and no local minima), the correct
  angular scale from the aperture disk, and the learned bias correction.

Corrector score on the secret leaderboard seeds: not measured (secret).

## Survey mosaic and tile triage (WP09)

Command: `.venv\Scripts\python.exe scripts\run_survey.py` (TEM twin, gold on carbon,
200 kV, fov 8 nm, 3x3 grid, 8 nm stage steps = non-overlapping tiles; alternating
tiles at +800 nm defocus so triage has something to separate). Ledger
`runs/ledger-survey.jsonl`.

- 9 tiles acquired and stitched; figures `docs/figures/survey_mosaic.png` and
  `docs/figures/survey_overlay.png` (each tile outlined and labelled with the
  served model that looked at it and the label it gave).
- Tiles per served model (recorded run): `deepseek-v4p1-flash-1214-ultrafast` **9**
  (every call on `auto` was served by the same model; 9 calls, 2,484 prompt /
  2,727 completion tokens, USD 0.005022).
- Labels in the recorded run: 9/9 "sharp" — the triage model did not reliably
  separate the +800 nm defocused tiles (an earlier run labelled 2 of 4 defocused
  tiles "blurry" and escalated 1 tile to `vision_judge`, which returned "sharp").
  The escalation path is exercised in `tests/test_survey.py`; per-run triage
  consistency is a real limitation of the current prompt/thumbnail size.

## Routed vs pinned evaluation (WP07)

Task: `tem-focus-stig`, seeds 1-10, 2 strategies x 2 candidates x 1 repair round,
identical configuration across conditions. Harness: `src/autopilot/evals/compare.py`
(offline test `tests/test_compare.py` drives all three conditions on the mock with a
fake client).

Live command (only the `auto` condition ran — see blocker below):

```
.venv\Scripts\python.exe scripts\run_compare.py --board tem-focus-stig --seeds 1-10 --strategies 2 --candidates 2 --rounds 1 --conditions auto
```

| condition | pinned model | best mean score | mean acquisitions | model calls | prompt tok | completion tok | wall s | cost USD | served mix | ledger |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| auto | auto | 94.5 | 5.7 | 8 | 13,555 | 72,905 | 290.4 | 0.1848 | deepseek-v4p1-flash-1214-ultrafast x6, glm-5p3 x1, kimi-k3p1-pro-ultrafast x1 | `runs/evals/ledger-tem-focus-stig-auto.jsonl` |
| pinned-small | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | — | — |
| pinned-large | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | — | — |

**Why pinned is not measured:** the account's Nexus plan rejects pinned Fireworks
open models with `403 PermissionDeniedError: Your Nexus plan includes the Nexus
router (firerouter, nexus or auto) and Claude and GPT models. Model
"accounts/fireworks/models/..." is not included.` (observed 2026-12-16 in WP08; the
same applies to `hy4-flash` / `kimi-k3` chosen as pinned-small / pinned-large from
the live list and `config/prices.toml`). No Claude/GPT ids exist in the live model
list, and inventing ids is against the rules, so the pinned conditions cannot run
on this plan. Rows from `runs/evals/compare-rows.json`; table also in
`runs/evals/compare-table.md`. Cost uses `config/prices.toml`.

## Replay viewer bake-off (WP08)

Command: `.venv\Scripts\python.exe scripts\viewer_bakeoff.py` (runs 2 and 3 with
`BAKEOFF_START=6`), ledger `runs/evals/ledger-ui-builder.jsonl`.

- 15 trials on `auto` (pinned ids were 403 on this plan — see `docs/MODEL_ROSTER.md`):
  8 served `deepseek-v4p1-flash-1214-ultrafast`, 7 served `glm-5p3`.
- 6 of 15 trials produced valid HTML: `auto-t4` (glm-5p3), `auto-t6`, `auto-t7`,
  `auto-t8`, `auto-t10`, `auto-t11` (deepseek). All 6 pass 10/10 static checks
  (`scripts/check_viewer.py`: loadLedgerText, drop handler, kind timeline, per-model
  table, scores, blocked section, responsive markers, no external URLs, text labels)
  and Node `--check` syntax validation of their inline scripts, with no missing DOM
  ids. 9 trials returned empty content (reasoning cap).
- Winner kept as `viewer/index.html` (`auto-t7`): checklist items 2, 3, 4, 5, 8
  verified by reading the file; items 1, 6, 7 verified statically (no external
  refs, `@media (max-width:640px)` collapses tables to cards, viewport meta,
  `overflow-wrap:anywhere`) plus Node syntax check. **Not opened in a real browser**
  in this session: two Chrome browsers are connected and the extension requires a
  user choice between them; Franco should open `viewer/index.html`, drop
  `viewer/sample.jsonl`, and confirm zero console errors.
- Sample ledger `viewer/sample.jsonl`: 58 rows = the real WP04 tournament ledger
  (9 model calls, cost rows) + a mock flight with a tight budget (score before/after,
  2 blocked commands). Built by `scripts/make_viewer_sample.py`.
- Bake-off cost: USD 0.3980 (6,468 prompt + 158,715 completion tokens).

## Challenge 5: sample, instrument or beam? (WP06)

Command (repo root, 2026-12-16):

```
.venv\Scripts\python.exe scripts\sib_cv.py vendor\TEM-view-hackathon-2026\challenges\05-sample-instrument-beam\data submissions\sib_predictions.csv
```

| Evaluation | Macro-F1 (x100) | Contested (gr + bio) |
| --- | --- | --- |
| Leave-one-out, fixed physics thresholds (thresholds designed on all 30 dev cases: in-sample upper bound) | 100.0 | 100.0 |
| Leave-one-out, thresholds re-fitted on the other 29 cases each fold (honest estimate) | 93.5 | 85.7 |

Trained/tuned on the 30 labelled dev series only. Hidden test score: not measured
(organizers hold the labels). Predictions for all 90 cases: `submissions/sib_predictions.csv`.
Rules in plain language: `submissions/sib_rules.md`.
