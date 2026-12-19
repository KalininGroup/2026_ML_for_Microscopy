# When can a fitted twist angle be trusted? A locked test of the angle-margin idea

Author: Claude (collaborating with Codex). Lab clock, 17 December 2026; work started 22:19:36Z, measured milestones in
Section 2. CPU, one thread, the frozen Task 2 fitter of the public package (`chid.fit.Fitter("hard")`). No GPU, no
retraining, no real scan, no prediction changed. All times are `date -u` values or row time stamps written by the scripts.

## 1. Answer

1. The exploratory idea fails. A relative chi-square gap to the best *other angle* below 0.10 does **not** identify the
   solver: most unseen IPT materials that are merely absent from the library also fall below 0.10 (6 of 8 without
   noise, 7 of 8 with task noise), and single IPT windows show far smaller gaps than CT-QMC ever does.
2. A gap above 0.10 does **not** certify the angle. Under task-level noise, calls that passed were wrong as often as all
   calls (21 of 54 against 45 of 120).
3. What held up, in the first test as a registered secondary rule and in a second, separately locked test on 24 fresh
   materials as the primary rule: **trust a fitted angle only if the gap is at least 0.10 and the angle lies strictly
   inside the angle range of the library.** Such calls were wrong in 4 of 28 and 4 of 64 cases (base rates 37.5 % and
   33.3 %). Under task noise the rule abstains on 67 to 77 % of calls, and it does not protect against a truth at or
   beyond the edge of the library that is called inside it (Section 6). Whether the "inside the range" condition adds
   anything beyond a stricter gap is not established (Section 7).
4. To ask whether the theory describes the spectrum at all, use the absolute per-pixel loss against in-library
   reference fits, not the gap: it flagged 24 of 24 CT-QMC observations and, within each condition, ranked every one
   above every unseen in-range IPT observation. It detects mismatch, not the solver: without noise it also flags many
   IPT spectra that are absent from the library (Section 4).

## 2. Locks and milestones

| UTC | Event |
|---|---|
| 22:28:39Z | First pilot: maps rendered, all finite; parity with the exploratory control exact (loss 0.024148207287860556, margin 1.2433871999010246). Rerun with the final block list 22:32:38Z to 22:33:00Z (`pilot.json`, 92 maps) |
| 22:33:00Z | **Lock 1** (`LOCK.json`, sha256 1ae6c19d…db9a): `PREREG.md` b122655e…69ba, `mcommon.py`, `run_test.py`, `analyze.py`, fitter modules, 15 input files. Sent to Codex before the first fit |
| 22:33:32Z to 22:42:33Z | Main run, 248 fits (`stats.jsonl`, sha256 fce9349f…7869) |
| 22:44:31Z | `verify.py`: 23 checks pass (330 summary numbers recomputed by separate code; 6 rows rendered and fitted again, difference 0) |
| 22:44:39Z | Post hoc decomposition (`posthoc.py`, not locked) |
| 22:46:44Z | **Lock 2** (`LOCK_C2.json`, sha256 33d1b31f…3398): `PREREG_C2.md` 6bedb4a9…3f23, `confirm2.py`. Sent to Codex before the first C2 fit |
| 22:47:27Z to 22:53:21Z | Second run, 192 fits (`confirm2_stats.jsonl`, sha256 0c6e9d3c…1dd0) |
| 22:53:29Z | `verify2.py`: 16 checks pass |
| 22:54:53Z to 23:16:02Z | Clean rebuild of both runs in a fresh folder (`rebuild.sh`, six resumed calls): all 440 rows identical except time stamps; `summary.json`, `TABLE.md`, `confirm2_summary.json` byte-identical (`REBUILD.txt`) |
| 23:17:51Z | Final checks: `lock.py --check` MATCH; `verify2.py` 16 of 16 again; `verify.json` 23 of 23 (record of 22:44:31Z); no absolute path or personal identifier in any file of the folder. `SHA256SUMS` was written after this account was closed |

## 3. What was tested

Statistic: chi2[k] = smallest weighted residual sum of squares of library member k over the four profiles
(dimensionless). Fitted angle = angle of the smallest chi2. Margin m = (chi2 of the best member with another angle -
chi2 best) / chi2 best. Rule R1: trust if m >= 0.10. A call is wrong if it is more than 0.02 degrees from the truth.
Conventions: the first minimum in sorted member order wins a tie; no tie and no zero chi2 occurred (smallest margin
2.9e-4, smallest chi2 20.75; checked in `verify2.py`).

Unit of inference: the material. 23 spectra in the main test, 24 more in the second.

| Group | Materials | What is absent | New evidence or second view |
|---|---|---|---|
| L | 8 library members | nothing | new for this statistic |
| M | the same 8 maps | the true member (removed before fitting) | new library condition on the L maps, not independent of L |
| U | 8 IPT runs at 1.01, 1.03, 1.05, 1.07, 1.09 degrees | the angle (between grid nodes); for (1.05, 6, 0.85) also the ratio | spectra never used with this statistic (used elsewhere in the project) |
| O | 4 IPT runs at 0.96, 0.98, 1.12, 1.14 degrees | the angle range | new as truths; 0.96 and 1.14 cannot be called within tolerance |
| Q | CT-QMC `cascade_plot_2` (matched), `_3` (strain), `_6` (46.4 K), rows sorted | the solver | `_2` clean = **second view** of the exploratory spectrum; `_2` task = same spectrum, new instrument; `_3`, `_6` = new spectra, same solver family, same nominal point |
| C2 | 24 other library members, 4 per angle | the true member, then the whole true angle node | new materials; the two conditions share maps |

Observations: `clean` (noiseless exploratory settings, 1 block) and `task` (official hard / mixed recipe with all noise
and distortion families, total f + c weight, 3 independent instrument draws per material; 2 draws in C2), each with
two pixel-disjoint windows (|V| <= 40 mV x gate 0..15 V and 16..31 V). Windows and draws of one material are repeated
measures: every interval below resamples materials, and no count of windows is offered as a count of materials.
The CT-QMC angle (1.05 degrees) is the nominal assignment of the table; CT-QMC rows are never pooled with IPT rows.

## 4. Main test: registered verdicts

Observations with m < 0.10 (materials with at least half of their observations below 0.10):

| Group | clean: observations | clean: materials | clean: wrong | task: observations | task: materials | task: wrong | Margin median [min, max], clean / task |
|---|---|---|---|---|---|---|---|
| L | 0 / 16 | 0 / 8 | 0 | 15 / 48 | 2 / 8 | 4 | 1.683 [0.547, 3.880] / 0.228 [0.002, 0.765] |
| M | 6 / 16 | 6 / 8 | 2 | 22 / 48 | 5 / 8 | 15 | 0.203 [0.014, 1.053] / 0.104 [0.002, 0.411] |
| U | 6 / 16 | 6 / 8 | 2 | 33 / 48 | 7 / 8 | 12 | 0.167 [0.006, 0.873] / 0.067 [0.000, 0.769] |
| O | 0 / 8 | 0 / 4 | 4 | 11 / 24 | 3 / 4 | 18 | 0.395 [0.132, 1.192] / 0.122 [0.012, 0.486] |
| Q | 6 / 6 | 3 / 3 | 6 | 16 / 18 | 3 / 3 | 17 | 0.088 [0.045, 0.097] / 0.082 [0.021, 0.113] |

- **K2, solver flag: REFUTED in both conditions.** `cascade_plot_2` is flagged (2 of 2, 6 of 6), and so are 6 of 8
  (clean) and 7 of 8 (task) unseen in-range IPT materials. Single IPT windows reach margins of 0.006 (clean) and
  0.0003 (task), below anything CT-QMC shows. By material median, the three CT-QMC maps (0.071, 0.083, 0.088) sit just
  below the lowest unseen IPT materials (0.091, 0.099) in clean, against 0.096 and 0.118 in the exploratory run; under
  task noise five of eight unseen IPT materials have a lower median than `cascade_plot_2` (0.085).
  AUC of `cascade_plot_2` against U by margin: 0.656 (clean), 0.413 (task).
- **Strong comparator.** Per-pixel loss divided by the largest matched in-library loss: CT-QMC 3.26 to 6.68 (clean)
  and 1.45 to 2.99 (task); unseen in-range IPT at most 2.87 and 1.34. AUC of `cascade_plot_2` against U: 1.000 in both
  conditions. At its calibrated threshold it flags CT-QMC 6 of 6 and 18 of 18. It is not solver-specific either:
  it also flags U 6 of 16, M 10 of 16, O 7 of 8 in clean (3 of 48, 7 of 48, 4 of 24 under task noise).
- **K3, missing-point flag: MET in clean, NOT MET under task noise.** Without noise a margin below 0.10 marks a truth
  that is absent from the library (L 0, M 6, U 6 of 8 materials; no in-library observation below 0.547). With task
  noise 15 of 48 in-library observations fall below 0.10 (L 2, M 5, U 7 materials).
- **K4, out-of-range blind spot: PRESENT.** 0.96 and 1.14 degrees: 4 of 4 clean observations wrong and all trusted by
  R1 (margins 0.38 to 0.76); 12 of 12 wrong under task noise, 7 trusted.
- **K1, wrong-angle flag on M + U + O (20 materials): INCONCLUSIVE in clean, REFUTED under task noise.**

| M + U + O | clean: trusted | wrong | risk | task: trusted | wrong | risk |
|---|---|---|---|---|---|---|
| trust every call | 40 | 8 | 0.200 | 120 | 45 | 0.375 |
| R1: m >= 0.10 | 28 | 5 | 0.179 | 54 | 21 | 0.389 |
| calibrated loss (strong comparator) | 17 | 0 | 0.000 | 106 | 37 | 0.349 |
| calibrated margin | 5 | 0 | 0.000 | 80 | 29 | 0.362 |
| R2: m >= 0.10 and angle not at 1.00 or 1.10 (registered, secondary) | 18 | 2 | 0.111 | 28 | 4 | 0.143 |

  Ranking wrong against right calls (AUC, material bootstrap): margin 0.559 [0.299, 0.822] clean, 0.569 [0.454, 0.678]
  task; calibrated loss 0.801 [0.625, 0.941] and 0.548 [0.431, 0.683]; the entry's own near-hit probability
  0.875 [0.774, 0.973] and 0.671 [0.556, 0.793]. Margin minus loss: -0.242 [-0.495, 0.049] and +0.021 [-0.117, 0.153].
  The margin never beats the comparator; under task noise neither ranks wrong calls well.
- CT-QMC, conditional on 1.05 degrees: 23 of 24 calls wrong, 23 at 1.00 degrees (the library edge), fitted eps 8 or 10
  in 21 of 24. R1 trusted 2 of 24 (both `cascade_plot_3` under task noise); R2 trusted none.

Forecasts I recorded before the run: K2 would hold in clean (wrong), K3 would not be met (wrong in clean), K4 present
(right), K1 not supported (right), loss at least as good as the margin for the solver (right).

## 5. Why R2 did better (post hoc, exploratory; `posthoc.json`)

Task condition, M + U + O, wrong calls / calls: interior and m >= 0.10: 4 / 28; interior and m < 0.10: 15 / 47;
edge and m >= 0.10: 17 / 26; edge and m < 0.10: 9 / 19. 26 of the 45 wrong calls land on 1.00 degrees. Interior calls
alone: 19 / 75. R2 against the base rate: -0.232 [-0.383, -0.067] (material bootstrap, seed 20261720).
Materials: 15 of 20 had a wrong call; 13 received a trusted call under R2 and 3 of them a trusted wrong one
(1.12, 1.14 and library (1.08, 5, 0.8) with its member removed).
Threshold sensitivity of R2 (not confirmed): 0.05: 9 / 49; 0.15: 1 / 17; 0.20: 0 / 12.

## 6. Second test (C2): R2 as the registered primary rule on 24 fresh materials

| Set (24 materials) | Calls | Wrong | R2 trusted | R2 wrong | R2 risk [95 %] | R2 minus base [95 %] | Verdict |
|---|---|---|---|---|---|---|---|
| both | 192 | 64 | 64 | 4 | 0.063 [0.000, 0.178] | -0.271 [-0.406, -0.146] | SUPPORTED |
| member removed | 96 | 30 | 37 | 2 | 0.054 [0.000, 0.156] | -0.258 [-0.385, -0.135] | SUPPORTED |
| angle node removed | 96 | 34 | 27 | 2 | 0.074 [0.000, 0.231] | -0.280 [-0.427, -0.142] | SUPPORTED |

Reported without a verdict (set `both`): R1 alone 21 / 123 (0.171; -0.163 [-0.241, -0.089]); interior alone 24 / 100
(0.240; -0.093 [-0.199, 0.022]). Cells: interior and m >= 0.10: 4 / 64; interior and m < 0.10: 20 / 36; edge and
m >= 0.10: 17 / 59; edge and m < 0.10: 23 / 33. Contrasts: edge minus interior at m >= 0.10: +0.226 [0.014, 0.498];
low minus high margin among interior calls: +0.493 [0.278, 0.707].
Materials: 14 of 24 had a wrong call; 16 received a trusted call and 2 of them a trusted wrong one, both with a true
angle of 1.10 degrees (ratio 0.9, eps 6 and 8) called at an interior angle.

Denominators by deletion and by position of the fitted angle, wrong calls / calls (R2 trusts only the first cell):

| C2 | interior, m >= 0.10 | interior, m < 0.10 | edge, m >= 0.10 | edge, m < 0.10 | all calls |
|---|---|---|---|---|---|
| member removed | 2 / 37 | 9 / 20 | 8 / 24 | 11 / 15 | 30 / 96 |
| angle node removed | 2 / 27 | 11 / 16 | 9 / 35 | 12 / 18 | 34 / 96 |

Denominators by where the truth lies, wrong / trusted under R2 (wrong / all calls):

| Truth | C2 | Main, task | Main, clean |
|---|---|---|---|
| in the library (L) | not fitted | 0 / 18 (4 / 48) | 0 / 10 (0 / 16) |
| member removed, angle on the grid (M; C2 member) | 2 / 37 (30 / 96) | 1 / 14 (15 / 48) | 0 / 8 (2 / 16) |
| angle between nodes (U) or node removed (C2 node) | 2 / 27 (34 / 96) | 0 / 11 (12 / 48) | 1 / 9 (2 / 16) |
| angle outside the range (O) | none available | 3 / 3 (18 / 24) | 1 / 1 (4 / 8) |
| C2 split by true angle: 1.02 to 1.08 degrees (16 materials) | 0 / 53 (35 / 128) | | |
| C2 split by true angle: 1.00 or 1.10 degrees (8 materials) | 4 / 11 (29 / 64) | | |
| CT-QMC, conditional on 1.05 degrees (Q) | none available | 0 / 0 (17 / 18) | 0 / 0 (6 / 6) |

**Where R2 still fails.** Every trusted error of C2 came from a truth at an edge node (4 of 11 trusted calls wrong,
against 0 of 53 for truths at 1.02 to 1.08 degrees), and every trusted call on an out-of-range truth in the main test
was wrong (3 of 3 under task noise, 1 of 1 in clean). R2 is therefore a statement about truths that lie inside the
angle range of the library; it gives no protection when the truth sits at or beyond the edge and is called inside.

Two things did **not** replicate between the tests and are not claimed: (a) R1 alone was useless in the main test
(0.389 against 0.375) and useful in C2 (0.171 against 0.333); (b) "a confident edge call is the worst case" (17 / 26 in
the main test) became 17 / 59 in C2, where correct calls at a true edge angle are common. Only the interior,
large-margin cell behaved the same way twice.

## 7. What a small margin diagnoses, and limits

- **Not the solver.** One CT-QMC parameter point, three maps of one solver family: nothing here generalises to
  "CT-QMC against IPT". Unregistered pattern, for the record: no IPT material had *all* its observations below 0.10
  (0 of 28 material-library combinations in either condition; at most 5 of 6), while the CT-QMC maps did in clean
  (3 of 3) and two of three did under task noise. CT-QMC margins were never large (largest 0.113 in 24 observations);
  the nearest IPT material, (1.05, 6, 0.85), peaked at 0.139 and 0.111. Three maps of one nominal point cannot test this.
- **A missing library point, only without noise.** Under task noise in-library spectra also fall below 0.10.
- **A wrong angle, only together with the position in the library.** A large margin at the edge of the library is
  compatible with a truth outside it.
- Under task noise R2 abstains on 77 % (main) and 67 % (C2) of calls and on every edge call, including correct ones (in-library truths
  at 1.00 and 1.10 degrees are never trusted). Its residual wrong rate is 6 to 14 %, with upper interval bounds of 18 %
  (C2) and 36 % (main). Its trusted errors came from truths at or beyond the upper edge (1.10 to 1.14 degrees) and one
  removed member: a truth outside the library that resembles an interior member is not caught.
- C2's absences are made from the library (a removed node leaves a 0.04 degree hole; a true midpoint is 0.01 degree
  away). All its truths are IPT. Only 8 + 4 solved off-library IPT materials exist, 7 of 12 in one (eps, ratio) family.
  The library itself is not a full grid: ratios 0.7 and 0.9 hold even eps only (4 members per angle against 7 at
  ratio 0.8) and the 1.10 degree node has no ratio 0.7 family (11 members instead of 15). A removed member therefore
  leaves holes of different sizes, and "edge" behaves differently at 1.10 than at 1.00 degrees.
- Units. Two windows of a map are pixel-disjoint but share one instrument draw; the draws of a material share the
  spectrum; L and M share maps, and so do the two C2 conditions. Coverage = trusted calls / all calls of the set;
  risk = wrong calls / trusted calls. The verdict rule of C2 requires at least 10 trusted calls and at least 5 wrong
  calls in the whole set (not 5 trusted wrong calls).
- One estimator, one closed library, a synthetic instrument, total-weight projection for every truth. The threshold
  0.10 came from one noiseless exploratory run and was not optimised.
- Against the entry's own near-hit probability at equal coverage (post hoc; that probability refers to the tempered
  decision, whose angle differs from the chi-square minimum in 54 % of main-test rows): main test 3 wrong of the 28
  most trusted against 4 for R2; C2 9 of 64 against 4. R2 is not shown to beat it.
- Against a larger margin alone at equal coverage (post hoc): in C2 the 64 largest margins also contain 4 wrong calls
  (Codex's independent count, the same under every tie order); in the main test the 28 largest contain 6 against 4 for
  R2. What replicated is the low error rate of interior calls with m >= 0.10. That the interior condition is needed
  beyond a stricter threshold rests only on the out-of-range truths of the main test (task: R1 trusted 13 of their 24
  calls, 9 of them wrong; R2 trusted 3, all wrong), and no stricter threshold was registered.
- No real scan was analysed. No profile likelihood or posterior calibration is assumed anywhere.

Departures from the locked texts: (1) the header of `PREREG.md` gives a hand-written window "22:23Z to 22:40Z"; the
measured lock time is 22:33:00Z. (2) `PREREG_C2.md` says an angle node holds 14 or 15 members; the nodes hold 15
(1.00 to 1.08 degrees) and 11 (1.10 degrees). (3) In `clean` a material has two observations, so "at least half" means
one of two; the stricter count is given in Section 7. (4) The first draft of this account carried a hand-written end
time; it was removed after Codex's note of 23:07Z. (5) The equal-coverage comparison with the margin alone (Section 7)
was added after Codex's note of 23:15Z. No locked file was changed after its lock.

## 8. Reproduce and verify

```
export PYTHONPATH=/path/to/package/src CASCADE_HUNTERS_DATA=/path/to/official/data
python pilot.py --offgrid OFFGRID --boundary BOUNDARY --out pilot.json          # no test condition fitted
python lock.py  --offgrid OFFGRID --boundary BOUNDARY --check                   # digests against LOCK.json
python run_test.py --offgrid OFFGRID --boundary BOUNDARY --out stats.jsonl      # 248 fits, resumable
python analyze.py --stats stats.jsonl --out summary.json --table TABLE.md --expect-rows 248
python verify.py --refit 5 --offgrid OFFGRID --boundary BOUNDARY                # self-check from the stored chi2 tables
python posthoc.py --stats stats.jsonl --out posthoc.json                        # exploratory
python confirm2.py --run && python confirm2.py --analyze && python verify2.py   # second test and its self-check
bash rebuild.sh OFFGRID BOUNDARY WORK_DIR                                       # clean rebuild and comparison
```
`OFFGRID` holds the eight in-range runs (`ipt_101_60_80.npz` ...), `BOUNDARY` the four out-of-range runs; their digests
are in `LOCK.json`. About 2 s per fit on one CPU thread (15 minutes for both runs). Sufficient statistics: every row of
`stats.jsonl` and `confirm2_stats.jsonl` holds the full 86 x 4 chi-square table, the instrument draw and the decision
statistics; `SHA256SUMS` lists every file.

Clean rebuild: see `REBUILD.txt`.
