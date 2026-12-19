# E23: the same rule and the same 2.5-point limit on freshly trained models

Design fixed before any new model was trained: `logs/e23_choices_before_run.md` (pushed in commit 83a006a). Nine new outer models (seeds 3, 4, 5 of the three folds) were trained with the same command, code, settings and 48 starter images as seeds 0, 1, 2; final-step weights, nothing selected. The rule (`src/ours/agreement.py`) and its 2.5-point limit are unchanged. The fields, labels and limit are the old ones, so this tests the randomness of training, not new metal.

## Verdict (reading fixed before training): Fails

**Fails**: the fresh trio makes 3 wrong accepts; 2 of them are on fields other than the two 9 h Overviews.

The reading: "holds up" if the fresh trio makes no wrong accept on either set; "holds up except where explained" if its wrong accepts are only on images of the two 9 h Overviews; "fails" for any other wrong accept. A wrong accept is an answered reading more than 5 points off.

In short (limit 2.5 points):

- Fresh models answered 9 of the 12 held-out fields with 1 wrong, mean error 2.38 points, beam 7.25x the fast scan. Old models (E12): 12 answered, 0 wrong, 1.97 points, 7.25x.
- Fresh models answered 26 of the 35 fast images from other microscopes with 2 wrong, mean error 2.18 points, beam 7.12x the fast scan. Old models (E12): 27 answered, 0 wrong, 2.03 points, 7.21x.
- Over all 20 trios of the six models: 17 of 20 make no wrong accept on the 12 fields, 4 of 20 none on the other microscopes.
- Wrong accepts of the fresh trio: 12 fields: Q980_9h_AC_Detail_Nital -6.10 points (fast scan). Other microscopes: 2 on images held back for E22 (1 of them on 9 h Overview images).

## Checks before any number of the new models

- E12 reproduced with seeds 0-2 at 2.5 points, 12 held-out fields: 0 wrong accepts, 12/12 answered, mean error 1.97 points, beam 7.25x.
- E12 reproduced with seeds 0-2 at 2.5 points, 35 fast BSE images, other microscopes: 0 wrong accepts, 27/35 answered, mean error 2.03 points, beam 7.21x.
- 329 decisions and final estimates of seeds 0-2 (both sets, every limit from 1 to 4) equal E12's stored rows exactly.
- 12 fields: every per-seed fast fraction computed from the cached maps equals the cache's own record (all six seeds), and for seeds 0-2 the fast and fused fractions equal `results/e3/heldout.csv` exactly; every cache was written by the checkpoint now in `runs/`.
- Other microscopes, seeds 3-5: same 35 pairs, reference fractions and scan costs as E12; every row was predicted with the checkpoint now in `runs/`.

## Old trio against fresh trio, limit 2.5 points

| | Wrong accepts (more than 5 points off) | Answered | Mean error, answered (points) | Mean error, all (points) | Largest accepted error (points) | Beam (x fast scan) | Slow scans |
|---|---|---|---|---|---|---|---|
| 12 fields, old trio (0-1-2) = E12 | 0 | 12/12 | 1.97 | 1.97 | 4.69 | 7.25 | 3 |
| **12 fields, fresh trio (3-4-5)** | 1 | 9/12 | 2.38 | 2.37 | 6.10 | 7.25 | 3 |
| Other microscopes, old trio (0-1-2) = E12 | 0 | 27/35 | 2.03 | 5.13 | 4.94 | 7.21 | 16 |
| **Other microscopes, fresh trio (3-4-5)** | 2 | 26/35 | 2.18 | 4.43 | held back (E22 image) | 7.12 | 16 |

Mean errors: on the 12 fields, fields within a specimen, then specimens (as E12); on the other microscopes a plain mean over images. Beam: dwell x pixels; a field that gets the slow scan pays fast + slow; total over the fast scans alone.

Without the rule, same three-model mean, every field answered:

| | Wrong accepts (more than 5 points off) | Answered | Mean error, answered (points) | Mean error, all (points) | Largest accepted error (points) | Beam (x fast scan) | Slow scans |
|---|---|---|---|---|---|---|---|
| 12 fields, always fast, old trio (0-1-2) | 2 | 12/12 | 3.00 | 3.00 | 7.11 | 1.00 | 0 |
| 12 fields, always slow (fused), old trio (0-1-2) | 0 | 12/12 | 1.44 | 1.44 | 4.28 | 26.00 | 12 |
| 12 fields, always fast, fresh trio (3-4-5) | 2 | 12/12 | 2.55 | 2.55 | 6.10 | 1.00 | 0 |
| 12 fields, always slow (fused), fresh trio (3-4-5) | 1 | 12/12 | 1.61 | 1.61 | 5.02 | 26.00 | 12 |
| Other microscopes, always fast, old trio (0-1-2) | 10 | 35/35 | 7.37 | 7.37 | held back (E22 image) | 1.00 | 0 |
| Other microscopes, always slow (fused), old trio (0-1-2) | 6 | 35/35 | 5.03 | 5.03 | held back (E22 image) | 14.05 | 35 |
| Other microscopes, always fast, fresh trio (3-4-5) | 8 | 35/35 | 5.62 | 5.62 | held back (E22 image) | 1.00 | 0 |
| Other microscopes, always slow (fused), fresh trio (3-4-5) | 5 | 35/35 | 4.26 | 4.26 | held back (E22 image) | 14.05 | 35 |

## Predictions written before training

| | Prediction | Came true | What happened |
|---|---|---|---|
| 1a | Wrong accepts on the 12 fields, if any, fall only on the two 9 h Overviews. | no | 3 wrong accepts over the 20 trios, 0 of them on the two 9 h Overviews |
| 1b | Some trios make a wrong accept there. | no | 0 of 20 trios |
| 2 | The three fields that needed the slow scan with seeds 0-2 are again the ones most often sent to it. | yes | those three: 19, 20, 18 of 20 trios; the most for any other field: 10 |
| 3 | The fresh trio accepts no bad fast scan from another microscope from the fast scan. | no | 1 fast-scan accepts more than 5 points off |

Predictions 1 and 2 are counted over all 20 trios (the old trio is one of them); prediction 3 is about the fresh trio only.

## 12 held-out fields, field by field, limit 2.5 points

Spread = largest minus smallest of the three models' fractions on the fast scan. Errors are signed (reading minus label).

| Field | Old: spread | Old: fast error | Old: decision | Old: final error | Fresh: spread | Fresh: fast error | Fresh: decision | Fresh: final error |
|---|---|---|---|---|---|---|---|---|
| AsCast_Detail_Nital | 4.32 | +6.26 | accept_slow | +1.69 | 8.64 | +6.06 | abstain | +5.02 |
| AsCast_Detail_Vilella | 1.81 | -4.04 | accept_fast | -4.04 | 5.24 | -2.26 | abstain | -0.11 |
| AsCast_Overview_Nital | 6.83 | +1.97 | accept_slow | -1.20 | 5.76 | -0.45 | abstain | -1.51 |
| AsCast_Overview_Vilella | 0.33 | +2.66 | accept_fast | +2.66 | 1.10 | +2.25 | accept_fast | +2.25 |
| Q980_0h_WC_Detail_Nital | 0.79 | +1.03 | accept_fast | +1.03 | 0.52 | +1.04 | accept_fast | +1.04 |
| Q980_0h_WC_Detail_Vilella | 0.26 | +0.30 | accept_fast | +0.30 | 0.28 | +0.50 | accept_fast | +0.50 |
| Q980_0h_WC_Overview_Nital | 0.65 | +1.95 | accept_fast | +1.95 | 0.11 | +1.96 | accept_fast | +1.96 |
| Q980_0h_WC_Overview_Vilella | 0.26 | +1.52 | accept_fast | +1.52 | 0.05 | +1.42 | accept_fast | +1.42 |
| Q980_9h_AC_Detail_Nital | 6.43 | -7.11 | accept_slow | +0.14 | 2.05 | -6.10 | accept_fast | -6.10 |
| Q980_9h_AC_Detail_Vilella | 0.03 | +0.42 | accept_fast | +0.42 | 0.05 | +0.49 | accept_fast | +0.49 |
| Q980_9h_AC_Overview_Nital (shell) | 0.26 | -4.69 | accept_fast | -4.69 | 0.48 | -4.36 | accept_fast | -4.36 |
| Q980_9h_AC_Overview_Vilella (shell) | 0.75 | -4.00 | accept_fast | -4.00 | 0.23 | -3.70 | accept_fast | -3.70 |

![spread against error](fig_e23_spread_vs_error.png)

`fig_e23_spread_vs_error.png`: each point is one field read by one trio. Left of the dashed line the three models agree within 2.5 points and the fast reading is accepted; a point in the grey box would be a wrong accept. Right of the line the rule takes the slow scan; the final errors after it are in the table above. Rings mark the two 9 h Overviews.

## Fresh trio, limit from 1 to 4 points (for information; the limit stays 2.5)

12 held-out fields:

| Limit (points) | Wrong accepts | Answered | Mean error, answered (points) | Mean error, all (points) | Beam (x fast scan) | Slow scans | Accepted fast / after slow / unanswered |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 | 8/12 | 1.71 | 1.82 | 11.42 | 5 | 7 / 1 / 4 |
| 1.5 | 0 | 9/12 | 1.89 | 1.88 | 9.33 | 4 | 8 / 1 / 3 |
| 2.0 | 0 | 9/12 | 1.89 | 1.88 | 9.33 | 4 | 8 / 1 / 3 |
| **2.5** | 1 | 9/12 | 2.38 | 2.37 | 7.25 | 3 | 9 / 0 / 3 |
| 3.0 | 1 | 9/12 | 2.38 | 2.37 | 7.25 | 3 | 9 / 0 / 3 |
| 3.5 | 1 | 10/12 | 2.26 | 2.37 | 7.25 | 3 | 9 / 1 / 2 |
| 4.0 | 1 | 10/12 | 2.26 | 2.37 | 7.25 | 3 | 9 / 1 / 2 |

Other microscopes:

| Limit (points) | Wrong accepts | Answered | Mean error, answered (points) | Mean error, all (points) | Beam (x fast scan) | Slow scans | Accepted fast / after slow / unanswered |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 | 20/35 | 1.72 | 4.35 | 8.57 | 20 | 15 / 5 / 15 |
| 1.5 | 1 | 24/35 | 2.04 | 4.38 | 7.89 | 18 | 17 / 7 / 11 |
| 2.0 | 2 | 26/35 | 2.18 | 4.43 | 7.12 | 16 | 19 / 7 / 9 |
| **2.5** | 2 | 26/35 | 2.18 | 4.43 | 7.12 | 16 | 19 / 7 / 9 |
| 3.0 | 4 | 28/35 | 5.13 | 4.94 | 6.10 | 13 | 22 / 6 / 7 |
| 3.5 | 4 | 30/35 | 4.93 | 4.51 | 5.76 | 12 | 23 / 7 / 5 |
| 4.0 | 4 | 31/35 | 4.78 | 4.51 | 5.42 | 11 | 24 / 7 / 4 |

## All 20 trios of seeds 0-5, limit 2.5 points

1 old trio, 1 fully fresh, 18 mixed. The trios share models and fields, so this shows a spread, not 20 independent tests; no confidence interval is computed from it.

| Set | Trios with 0 wrong accepts | 1 | 2 or more |
|---|---|---|---|
| 12 held-out fields | 17 | 3 | 0 |
| 35 fast BSE images, other microscopes | 4 | 8 | 8 |

Where the wrong accepts fall (number of trios):

- 12 fields: AsCast_Detail_Nital: 1; Q980_9h_AC_Detail_Nital: 2
- Other microscopes: files 186+185, VEGA3 XMH, Q980_9h_AC_Overview_Vilella: 1; files 384+383, Zeiss Gemini, Q980_0h_WC_Detail_Vilella: 1; files 602+601, VEGA3 XMH, Q980_9h_AC_Overview_Nital: 2. Plus 23 wrong accept(s) on images that E12 or the fresh trio left unanswered (totals only, see the privacy note below; 10 of them on 9 h Overview images).

How often each held-out field is sent to the slow scan (number of trios out of 20; the three fields of prediction 2 in bold):

| Field | Trios |
|---|---|
| **AsCast_Overview_Nital** | 20 |
| **AsCast_Detail_Nital** | 19 |
| **Q980_9h_AC_Detail_Nital** | 18 |
| AsCast_Detail_Vilella | 10 |
| AsCast_Overview_Vilella | 0 |
| Q980_0h_WC_Detail_Nital | 0 |
| Q980_0h_WC_Detail_Vilella | 0 |
| Q980_0h_WC_Overview_Nital | 0 |
| Q980_0h_WC_Overview_Vilella | 0 |
| Q980_9h_AC_Detail_Vilella | 0 |
| Q980_9h_AC_Overview_Nital | 0 |
| Q980_9h_AC_Overview_Vilella | 0 |

Range over the 20 trios (smallest / median / largest):

| Set | Answered | Mean error, answered (points) | Largest accepted error (points) | Beam (x fast scan) |
|---|---|---|---|---|
| 12 held-out fields | 9 / 10 / 12 | 1.82 / 1.93 / 2.98 | 4.32 / 4.53 / 8.55 | 7.25 / 7.25 / 9.33 |
| 35 fast BSE images, other microscopes | 22 / 26 / 29 | 1.93 / 2.21 / 5.67 | in `trios.csv` | 5.66 / 7.05 / 7.99 |

## Other microscopes, fresh trio, per instrument (limit 2.5 points)

| | Wrong accepts (more than 5 points off) | Answered | Mean error, answered (points) | Mean error, all (points) | Largest accepted error (points) | Beam (x fast scan) | Slow scans |
|---|---|---|---|---|---|---|---|
| Helios G4 PFIB CXe | 0 | 10/12 | 1.42 | 1.24 | 3.38 | 6.00 | 3 |
| Zeiss Gemini | 1 | 8/12 | 2.31 | 2.90 | held back (E22 image) | 5.53 | 7 |
| VEGA3 XMH | 1 | 8/11 | 2.99 | 9.59 | held back (E22 image) | 18.05 | 6 |

Unanswered by the fresh trio: 9 of 35 images (E12: 8), 6 of them also unanswered by E12. Fast readings more than 5 points off: 8 of 35; accepted from the fast scan: 1, sent to the slow scan: 7.

Privacy note: E22 asks a person to count carbide on the images E12 left unanswered, without seeing any model number or label. So this summary gives only totals for images that E12 or the fresh trio left unanswered; their per-image numbers are in the CSVs.

## Limits

- Same 12 fields from 3 specimens, same labels, same limit: their errors had been seen for seeds 0-2. Only the training randomness is new. New metal with new labels (E19) would be the stronger test; it was run on 17 Dec on five labelled images with seeds 0-2.
- One fresh trio decides the verdict. The 20 trios overlap and are not independent.
- 12 fields is a small number: one field more or less outside 5 points changes the count.

## Files

- `fractions.csv`: per field / image, the fast and fused fraction of every seed 0-5, the label fraction and the scan costs (the input of everything below).
- `old_fresh_rows.csv`: old and fresh trio, every limit 1 to 4, one row per field or image.
- `all_trios_rows.csv`: the 20 trios at 2.5, one row per field or image.
- `trios.csv`: one row per trio and set. `sweep.csv`: the sweep tables. `summary.json`: headline, predictions and verdict, read by `scripts/e23_verify.py`.
- `other_sem_seeds345.csv`: the other-microscope fractions of seeds 3-5 (`scripts/e23_other_sem_predict.py`); `predict_check.md`: that script on an E12 model against E12.
- `verify.md`: the independent recomputation (`scripts/e23_verify.py`).
- The sha256 of all 18 checkpoints used (seeds 0-5, three folds) is in `summary.json`.

---
Written 2026-12-17T03:27:15-05:00 by `scripts/e23_fresh_models.py`.
