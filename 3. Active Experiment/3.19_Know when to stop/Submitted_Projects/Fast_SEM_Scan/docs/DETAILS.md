# Details

The full write-up behind [`README.md`](../README.md). Until 16 Dec these sections were the README itself; they keep its section numbers, so a reference such as "README section 3" in older files and in the tool's printed text (`--rule fitted`) means section 3 here. Corrected where they were out of date, and extended with E16 to E22. "pp" means percentage points of carbide area fraction (the README says "points").

Experiment codes are listed in [`results/README.md`](../results/README.md). The original challenge README is [`CHALLENGE_README.md`](../CHALLENGE_README.md).

Note: the dot check on the 8 other-microscope images that the rule left unanswered (E22) has not been marked yet, and whoever marks it must not know their errors. Until that is done, this file gives no per-image error for those 8 images; where an earlier version gave one, the number is replaced by a pointer to the result file that holds it.

## 1. What this entry does

For each SEM field of high-chromium cast iron we measure the carbide area fraction from the fast backscattered-electron (BSE) scan, then accept it, take the slow scan, or give no answer (abstain).

- **Segmenter.** On specimens it never saw, a U-Net reads the fast BSE image with a mean error of 3.09 pp over three trainings (2.43, 3.24, 3.60 pp). The best starter control is 14.26 pp.
- **Stop rule (E12, post hoc).** Train the U-Net three times. If the three fractions from the fast scan agree within τ pp (max − min), accept their mean. Otherwise take the slow BSE scan, fuse, and accept if the three fused fractions agree within τ. Otherwise abstain. Nothing is fitted.
- **Main result: the τ sweep.** On these 12 fields, no field more than 5 pp off was accepted at any τ from 1.0 to 4.0 pp. At τ = 2.5 pp: 12 of 12 accepted, error 1.97 pp, 7.25 × the beam of the fast scan (3 slow scans). Always scanning slowly costs 26 × and gives 1.44 pp.
- **How close the zero is.** The largest error among accepted fields is 4.69 pp (τ = 2.5 pp), so for the first three trainings the zero held by 0.31 pp. On the inner folds the same rule makes 2 wrong accepts at every τ, from an error that all three trainings share.
- **The zeros do not survive retraining (E23, §2.13).** With nine freshly trained models the same rule makes 1 wrong accept of 9 on the 12 fields and 2 of 26 on the other microscopes. Over all 20 trios of six models it does not accept 91 and 92 % of the bad fast scans as they were. The zeros below and above are those of the first three trainings.
- **Other microscopes.** 35 fast BSE images of the same fields from three other SEMs: 10 are more than 5 pp off, and none of those is accepted from the fast scan. No wrong accept up to τ = 3.0 pp (largest accepted error 4.94 pp), 2 at 3.5 and 3 at 4.0.
- **Not pre-specified.** The per-field errors had been seen before 2.5 pp was written down, and E12 came after the preregistered rule failed (§3). τ = 2.5 pp is one point on the sweep.
- **Why the near misses (post hoc, §2.5 to 2.7).** On the two Q980_9h_AC Overviews the carbides have a dark core and a lighter shell that the models do not count; this fits M23C6 growing on M7C3 (no diffraction). Shells painted from a paper's description, without any image of that specimen, cut the slow-scan error on the Nital Overview from −3.22 to −0.38 pp; the fast scan still hides the shell, so there the slow scan is needed. The retrained models make 2 or 3 wrong accepts of 35 on the other microscopes, against 0 for the first starter-only models and 2 for fresh ones (§2.13).
- **What counts as carbide (E21, descriptive).** Counting a dark edge band as carbide or not moves the two as-cast Detail fields by 13.4 and 8.9 pp; counting the light shell or not moves the two Q980_9h_AC Overviews by 5.0 and 8.9 pp (§2.10).

Three specimens, 12 fields. One blind test on new metal (E19, five images): passed by the marks fixed in advance, no wrong accept (§2.8).

## 2. Results

Leave one specimen out, three times. **Error**: mean absolute error of the fraction in pp, over fields within a specimen, then over specimens (the starter's `summarize()`); abstained fields are scored at the estimate the rule had when it stopped. **Wrong accept**: accepted, more than 5 pp off. **Beam**: cost of the images taken over that of the fast BSE images (dwell × pixels, the starter's proxy; not measured time or dose); a slow scan costs 33 fast scans on Nital fields, 20 on Vilella fields. E12 numbers: `results/e12_seed_agreement_rule/summary.md`, recomputed independently in `verify.md` there (match).

### 2.1 The τ sweep on the 12 held-out fields (main result)

| τ (pp) | Wrong accepts | Largest accepted error (pp) | Accepted | Error, all (pp) | Beam (× fast) | Slow scans | Accepted fast / after slow / abstained |
|---|---|---|---|---|---|---|---|
| 1.0, 1.5 | 0/12 | 4.69 | 9/12 | 1.75 | 9.33 | 4 | 8 / 1 / 3 |
| 2.0 | 0/12 | 4.69 | 11/12 | 1.97 | 7.25 | 3 | 9 / 2 / 1 |
| **2.5** | 0/12 | 4.69 | 12/12 | 1.97 | 7.25 | 3 | 9 / 3 / 0 |
| 3.0, 3.5, 4.0 | 0/12 | 4.69 | 12/12 | 1.97 | 7.25 | 3 | 9 / 3 / 0 |

The largest accepted error is 4.69 pp at every τ: the zero holds by 0.31 pp, and the inner folds show 2 wrong accepts from shared error (§2.2). Three accepted fields are 3 to 5 pp off, all at the fast scan: Q980_9h_AC_Overview_Nital −4.69 pp, Q980_9h_AC_Overview_Vilella −4.00 pp, and from τ = 2.0 AsCast_Detail_Vilella −4.04 pp, with seed ranges of 0.26, 0.75 and 1.81 pp. This is the shared-error floor: the rule cannot see an error that all trainings make. On the two Q980_9h_AC Overviews most of it is a lighter carbide shell that the training specimens do not have (§2.5).

| Policy, same 12 fields | Wrong accepts | Accepted | Error, all (pp) | Beam (× fast) | Slow scans |
|---|---|---|---|---|---|
| **E12, τ = 2.5 pp** | 0/12 | 12/12 | 1.97 | 7.25 | 3 |
| Same slow scans per specimen, random fields (24 assignments) | 1.25 of 12 on average (0 to 2) | 12/12 | 2.44 (1.81 to 2.85) | 7.25 | 3 |
| Always fast BSE, mean of three trainings (seeds 0 / 1 / 2) | 2/12 (0, 2, 3) | 12/12 | 3.00 for the mean of the three readings (single trainings 2.43 / 3.24 / 3.60, average 3.09) | 1.00 | 0 |
| Always slow BSE, fused, mean of three trainings (seeds 0 / 1 / 2) | 0/12 (0, 0, 0) | 12/12 | 1.44 (1.47 / 1.58 / 1.53) | 26.00 | 12 |
| Starter: training mean, no image read | 12/12 | 12/12 | 14.26 | 1.00 (charged one fast scan by the starter) | 0 |

Of the 24 random assignments, 3 do at least as well as E12 (`results/report_tables/tables.md`). At the beam of τ ≤ 1.5 (9.33 ×), random slow scans give 1.73 to 2.62 pp over 16 assignments (mean 2.25, 0 to 2 wrong), against the rule's 1.75 pp with 9 of 12 answered (`results/figures/error_cost_coverage_numbers.csv`, computed by `scripts/fig_error_cost_coverage.py` with the same enumeration). The three models read the same images: beam is not tripled, inference is. Error-cost-coverage plot: `results/figures/error_cost_coverage.png`.

Per field, τ = 2.5 pp (pp; error = estimate − label):

| Field | Fast range | Fast error | Decision | Fused range | Final error |
|---|---|---|---|---|---|
| AsCast_Detail_Nital | 4.32 | +6.26 | slow scan, accept | 2.27 | +1.69 |
| AsCast_Detail_Vilella | 1.81 | −4.04 | accept fast | | −4.04 |
| AsCast_Overview_Nital | 6.83 | +1.97 | slow scan, accept | 1.64 | −1.20 |
| AsCast_Overview_Vilella | 0.33 | +2.66 | accept fast | | +2.66 |
| Q980_0h_WC_Detail_Nital | 0.79 | +1.03 | accept fast | | +1.03 |
| Q980_0h_WC_Detail_Vilella | 0.26 | +0.30 | accept fast | | +0.30 |
| Q980_0h_WC_Overview_Nital | 0.65 | +1.95 | accept fast | | +1.95 |
| Q980_0h_WC_Overview_Vilella | 0.26 | +1.52 | accept fast | | +1.52 |
| Q980_9h_AC_Detail_Nital | 6.43 | −7.11 | slow scan, accept | 0.23 | +0.14 |
| Q980_9h_AC_Detail_Vilella | 0.03 | +0.42 | accept fast | | +0.42 |
| Q980_9h_AC_Overview_Nital | 0.26 | −4.69 | accept fast | | −4.69 |
| Q980_9h_AC_Overview_Vilella | 0.75 | −4.00 | accept fast | | −4.00 |

Both fast-scan failures had ranges above 4 pp and were within 1.7 pp after the slow scan.

Per specimen (error in pp; wrong accepts of 4; slow scans of 4; seeds 0, 1, 2 where they differ). All rules, with wrong-stop rates over all fields and over accepted fields: `results/report_tables/tables.md`.

| Policy | AsCast | Q980_0h_WC | Q980_9h_AC |
|---|---|---|---|
| **E12, τ = 2.5 pp** | 2.40; 0; 2 | 1.20; 0; 0 | 2.31; 0; 1 |
| Always fast BSE | 3.31, 3.87, 4.85; 0, 1, 2; 0 | 1.06, 1.30, 1.25; 0; 0 | 2.90, 4.55, 4.71; 0, 1, 1; 0 |
| Always slow | 1.79, 1.84, 1.67; 0; 4 | 0.92, 1.03, 1.07; 0; 4 | 1.71, 1.88, 1.85; 0; 4 |
| Preregistered rule | 3.37, 7.81, 7.81; 0, 2, 2; 0 | 1.06, 1.30, 1.25; 0; 0 | 2.16, 2.45, 4.21; 0, 0, 1; 1 |
| D2 (seeds 1, 2) | 3.87, 4.85; 1, 2; 0 | 1.30, 1.25; 0; 0 | 2.38, 2.36; 0; 1 |

### 2.2 Other microscopes, inner folds, thresholds from training specimens

Checks, not clean tests: E11's seed spreads on these images and rows had been seen (§7).

**Other microscopes** (extension P2, no retraining): the same 12 fields on three other SEMs, 35 fast BSE images (Helios G4 PFIB 12, Zeiss Gemini 12, VEGA3 11), each with a slow BSE image of the same field on the same instrument. Plain mean over images.

| τ (pp) | Wrong accepts | Largest accepted error (pp) | Accepted | Error, all (pp) | Error, accepted (pp) | Beam (× fast) | Slow scans |
|---|---|---|---|---|---|---|---|
| 1.0 | 0/35 | 4.94 | 19/35 | 5.12 | 1.87 | 8.67 | 20 |
| 1.5 | 0/35 | 4.94 | 21/35 | 5.12 | 2.01 | 7.89 | 18 |
| 2.0 | 0/35 | 4.94 | 24/35 | 5.14 | 2.09 | 7.55 | 17 |
| **2.5** | 0/35 | 4.94 | 27/35 | 5.13 | 2.03 | 7.21 | 16 |
| 3.0 | 0/35 | 4.94 | 27/35 | 5.19 | 2.10 | 6.88 | 15 |
| 3.5 | 2/35 | over 5 † | 29/35 | 5.18 | 2.39 | 6.54 | 14 |
| 4.0 | 3/35 | over 5 † | 29/35 | 5.24 | 2.46 | 5.86 | 12 |

† The image behind this value is one of the 8 of the dot check (§2.11); the number is withheld here until that is marked and stays in `results/e12_seed_agreement_rule/summary.md`.

At 2.5 pp, 10 of the 35 fast images are more than 5 pp off: none is accepted from the fast scan; 7 end without an answer and 3 are accepted after the slow scan within 5 pp. The largest accepted error, 4.94 pp (VEGA3, Q980_9h_AC_Overview_Nital, after the slow scan), is the same shared under-call, 0.06 pp inside the tolerance. On this set, always taking the slow scan (fused, mean of three trainings) would cost 14.05 × the fast beam and leave 6 of 35 more than 5 pp off (`results/figures/headline_v2_numbers.csv`, from the saved E12 rows). Per instrument at 2.5 pp: PFIB 12 of 12 accepted, Zeiss 7 of 12, VEGA3 8 of 11, none wrong (`results/e12_seed_agreement_rule/summary.md`).

**Inner folds.** 24 rows: each training specimen's fields read by the inner models trained on the other one. 2 wrong accepts at every τ up to 3.0 pp, 3 from 3.5. The two are the Q980_9h_AC Overview fields read by the models trained on Q980_0h_WC: −5.26 and −5.36 pp, accepted at the fast scan with ranges 0.73 and 0.46 pp.

**Thresholds from the training specimens only** (E14, post hoc, asked for by the challenge author). Fast BSE only, accept or abstain; each fold's threshold is read off its 8 cross-fitted training fields. "Training-safe" is the loosest threshold with no wrong accept among them (`results/e14_training_thresholds/table.md`).

![Error and wrong accepts against accepted fields](../results/e14_training_thresholds/figure_e14.png)

| Score | Accepted at training-safe | Wrong accepts | Error, accepted (pp) |
|---|---|---|---|
| Primary risk models, seeds 0, 1, 2 | 4/12, 3/12, 3/12 | 0, 0, 0 | 2.72, 1.15, 0.87 |
| Refitted per seed (D2), seeds 1, 2 | 11/12, 8/12 | 1, 2 | 2.77, 3.05 |
| Range of the three trainings | 7/12 | 0 | 2.12 |

The refitted check makes at least 1 wrong accept at every threshold; the range makes none up to 8 of 12 accepted. Choosing the range as the score was itself post hoc.

### 2.3 Preregistered hypotheses

| | Prediction (`PREREGISTRATION.md` §3) | Verdict | Deciding numbers (seeds 0 / 1 / 2) |
|---|---|---|---|
| H1 | U-Net on the fast BSE image beats 14.26 pp; target 5 pp | Held | 2.43 / 3.24 / 3.60 pp |
| H2 | Fast SE beats slow BSE per unit cost | Not supported | + fast SE 1.48 / 3.20 / 4.33 pp; + slow BSE 1.47 / 1.58 / 1.53 pp |
| H3 | The slow scan helps only with noise at phase edges | Not supported | rank correlation −0.446 (36 field-runs), not positive |
| H4 | Detector disagreement predicts error better than the starter's features | Not supported | 6.28 against 6.63 pp; a constant 4.68 pp (seed 0) |
| H5 | False carbide in heat-treated specimens lies on secondary carbides | Not supported where testable | 0.4 % and 0.0 % of false carbide, against 6.1 % and 13.2 % of the area |
| H6 | As-cast worst, Q980_0h_WC middle, Q980_9h_AC best | Partly | as-cast worst on seeds 0 and 2; Q980_0h_WC easiest on every seed |

Files: `results/e10/`, `e2/`, `e7/`, `e3/`, `e6/`, `e1/`. IoU of the fast BSE mask is 0.851 (seed 0; 0.83 as the mean of three trainings, slow BSE 0.89, `results/e16_shells/tables.md` §1), limited by view-to-label offsets of up to about 20 px that the challenge author confirmed are in the source data; so we lead with the fraction error.

### 2.4 E15 (post hoc): trained with extra images

> **An add-on, not a replacement.** Everything above is trained on the 48 starter images only. It stays the headline and is the starter-only comparison the challenge author asked for.
>
> On 15 Dec the challenge author allowed extra images from the full dataset, as long as every view of the held-out specimen stays out of training and tuning. E15 retrains the nine outer models with the same settings and adds the Helios G4 PFIB and Zeiss Gemini images (BSE and SE, 10 kV, fast and slow) of each fold's two training specimens. That is 64, 62 and 62 images per fold (94 in all), and they make up half of every batch. No view of the held-out specimen, no VEGA3 image and no InLens image was used. The code refuses a held-out view when it builds the list, when it loads an image and before it predicts. The choices were written before training (`logs/e15_choices_before_run.md`), and the list of images is in `results/e15_extra_images/extra_images.csv`.
>
> | Same 12 held-out fields | Starter-only | E15 |
> |---|---|---|
> | Fast BSE error, seeds 0 / 1 / 2 (pp) | 3.09 (2.43 / 3.24 / 3.60) | 2.13 (2.41 / 2.13 / 1.85) |
> | Slow BSE error, mean of three (pp) | 1.18 | 1.54 |
> | E12 at τ = 2.5 pp: wrong accepts | 0/12 | 0/12 |
> | E12: accepted | 12/12 | 11/12 |
> | E12: error, all fields (pp) | 1.97 | 1.78 |
> | E12: beam (× fast) and slow scans | 7.25, 3 | 3.08, 1 |
> | E12: largest accepted error (pp) | 4.69 | 4.66 |
>
> The E15 rule makes no wrong accept on the 12 fields at any τ from 1.0 to 4.0 pp. Two fields that needed the slow scan before now agree at the fast scan: AsCast_Overview_Nital (range 6.83 → 1.09 pp, error −1.98 pp) and Q980_9h_AC_Detail_Nital (6.43 → 0.58 pp, +0.09 pp). AsCast_Detail_Nital disagrees more (10.42 pp) and is abstained after the slow scan, although its fused error is +0.53 pp. The three near misses are the same fields as before (−4.23, −4.66 and −3.21 pp), so the shared-error floor is still there.
>
> **Other microscopes** (35 fast BSE images, τ = 2.5 pp, starter-only → E15). All 35: wrong accepts 0 → 2, accepted 27 → 32, error 5.13 → 3.55 pp. Both wrong accepts are made at the fast scan and are there at every τ (listed in `results/e15_extra_images/summary.md`). **VEGA3**, the only instrument E15 never saw (11 images): 0 → 1 wrong accept, 8 → 9 accepted, error 10.57 → 6.51 pp. **PFIB and Zeiss** (24 images) are now instruments the models were trained on, so these rows test only a new specimen: 0 → 1 wrong accept, 19 → 23 accepted, 2.64 → 2.20 pp.
>
> The extra images make the fast BSE read better and cut the slow scans. On the other microscopes they also make the three trainings agree on an error they share, and the rule cannot catch that. Slow-scan single-view errors got worse (slow BSE 1.18 → 1.54 pp, slow SE 2.19 → 3.03 pp). The evaluation code reproduces the starter-only fractions exactly on a starter-only model, and a separate pandas script recomputes the E12 headline (match). Details: `results/e15_extra_images/summary.md`.

### 2.5 E16 (post hoc): the shared under-call has a likely cause, and painted shells fix most of it

> **Post hoc for exactly the fields it is meant to fix.** The idea came from looking at the misses on the two Q980_9h_AC Overviews after every earlier result (15 Dec, 19:52 EST; timeline item 21). It is an add-on, not a replacement: the starter-only models stay the headline.
>
> **What we saw.** In the slow BSE image the labelled carbides of Q980_9h_AC (9 h at 980 °C) have a dark core and a lighter shell; the label counts both. The starter-only models miss 81.3 % and 37.7 % of the light carbide interior of the Nital and Vilella Overviews on the fast scan, against 4.1 % and 0.6 % of the dark core (interior: label eroded by a 9 × 9 ellipse; light and dark split by a two-component Gaussian mixture on the smoothed slow BSE image). Neither training specimen shows a comparable shell, so the fold that holds out Q980_9h_AC cannot learn it; this fits why all three trainings agree on the error.
>
> **What it may be.** Wiengmoon, Chairuangsri and Pearce (2004, read in full) describe M7C3 eutectic carbides with M23C6 shells in a destabilised 30 wt% Cr iron: brighter than the core in BSE, 20 to 99 vol% of the eutectic carbide, growing with time and temperature. They saw no significant effect up to about 28 % Cr; this alloy has about 26 %. Core-shell carbides are also reported at 28 % Cr with Mo or W after 4 h at 1000 °C (Ruangchai et al. 2024, abstract only), and public BSE images of a 26 % Cr iron after 6 h at 980 °C (Zenodo 17952701) show a similar band at the carbide edges, by our eye. We have no diffraction and no composition map. The shell fits M23C6 growing on M7C3; it is not shown to be.
>
> **The change** (`logs/e16_choices_before_run.md`, 15 Dec 23:06 EST, before any E16 code). Same 48 starter images, folds, seeds, settings, 4000 steps and data stream as the primary outer models. In BSE training patches only, with probability 0.5, a lighter shell is painted inside the labelled carbide, from its edge inwards: share of the carbide area f ~ U(0.20, 0.99), brightness raised by t × (matrix median − carbide median), t ~ U(0.3, 0.95), uneven thickness. **The label is not changed**, so the model is not taught to draw larger carbides. No image of Q980_9h_AC is used. Nine outer models, 15 Dec 23:30 to 16 Dec 01:09 EST (`logs/e16_training_log.csv`); evaluated once, 16 Dec 02:17 EST.
>
> | Same 12 held-out fields | Starter-only | E16 |
> |---|---|---|
> | Fast BSE error, seeds 0 / 1 / 2 (pp) | 3.09 (2.43 / 3.24 / 3.60) | 2.66 (2.21–3.06) |
> | Slow BSE error (pp) | 1.18 | 1.41 |
> | Q980_9h_AC_Overview_Nital, fast / slow BSE, three-seed mean signed (pp) | −4.69 / −3.22 | −4.18 / −0.38 |
> | Q980_9h_AC_Overview_Vilella, fast / slow BSE (pp) | −4.00 / −1.43 | −1.47 / −0.92 |
> | Light interior missed, Nital Overview, fast / slow (%) | 81.3 / 65.8 | 77.8 / 21.9 |
> | Light interior missed, Vilella Overview, fast / slow (%) | 37.7 / 7.2 | 11.6 / 3.6 |
> | E12 at τ = 2.5 pp: wrong accepts; accepted | 0 of 12; 12 of 12 | 0 of 12; 11 of 12 |
> | E12: error, all fields (pp); beam (× fast); slow scans | 1.97; 7.25; 3 | 1.71; 7.25; 3 |
> | E12: largest accepted error (pp) | 4.69 | 4.47 |
> | E12 on 35 other-microscope fast BSE images: wrong accepts; accepted | 0; 27 of 35 | 2; 26 of 35 |
>
> Verdict by the reading fixed in advance: **helped** (fast BSE error below 3.09 pp, both Overviews closer to the label, no other field worse by more than 2 pp; largest change +0.53 pp, Q980_0h_WC_Overview_Nital).
>
> Where the shell is visible, teaching it from the paper's description removes most of the error: on both scans of the Vilella Overview and on the slow scan of the Nital Overview. On the fast Nital scan the shell stays hidden (77.8 % of the light interior missed) and the three trainings still agree (range 0.57 pp), so E12 still accepts −4.18 pp. There the slow scan is needed for a physical reason, and the agreement rule cannot know it (E18, §2.7).
>
> **What got worse.** Slow BSE error 1.18 → 1.41 pp. AsCast_Detail_Nital disagrees more at the fast scan (range 4.32 → 11.31 pp) and is abstained. On the other microscopes E16 makes 2 wrong accepts where the starter-only rule makes none (listed in `results/e16_shells/tables.md` §3). Harm check where no shell was seen, fast BSE signed error over 4 fields: AsCast +1.71 → −0.23 pp, Q980_0h_WC +1.20 → +1.38 pp. Details: `results/e16_shells/summary.md`, `tables.md`; independent recomputation `check.md` (all match); evaluation code checked on a starter-only model first (`starter_check.md`, exact).

### 2.6 E17 (post hoc): extra images and painted shells together

> **Post hoc on all 12 fields and all other-microscope images**: E15 and E16 had been seen. A description, not a test. The starter-only models stay the headline.
>
> E15 cut the errors that differ between trainings on two of the three unstable Nital fields but not the shared under-call; E16 cut the shared under-call where the shell is visible but not the unstable fields. E17 is exactly E15 plus exactly E16, nothing re-tuned (`logs/e17_choices_before_run.md`, 16 Dec 02:50 EST). Nine outer models, 16 Dec 02:53–04:32 EST (`logs/e17_training_log.csv`); evaluated once at 04:54 EST, after the evaluation code reproduced a starter-only model's fractions.
>
> | 12 held-out fields and 35 other-microscope fast BSE images, τ = 2.5 pp | Starter-only | E15 | E16 | E17 |
> |---|---|---|---|---|
> | Fast BSE error, 12 fields (pp) | 3.09 | 2.13 | 2.66 | 2.09 |
> | Slow BSE error, 12 fields (pp) | 1.18 | 1.54 | 1.41 | 1.32 |
> | Q980_9h_AC_Overview_Nital / _Vilella, fast, signed (pp) | −4.69 / −4.00 | −4.66 / −3.21 | −4.18 / −1.47 | −3.79 / −1.40 |
> | E12, 12 fields: wrong accepts; accepted | 0; 12 | 0; 11 | 0; 11 | 0; 11 |
> | E12, 12 fields: error, all (pp); beam (× fast); slow scans | 1.97; 7.25; 3 | 1.78; 3.08; 1 | 1.71; 7.25; 3 | 1.73; 5.17; 2 |
> | E12, 12 fields: largest accepted error (pp) | 4.69 | 4.66 | 4.47 | 4.70 |
> | E12, 35 other-microscope images: wrong accepts; accepted | 0; 27 | 2; 32 | 2; 26 | 3; 33 |
> | E12, 35 other-microscope images: error, all (pp) | 5.13 | 3.55 | 5.29 | 3.70 |
> | E12, 11 VEGA3 images (never trained on): wrong accepts | 0 | 1 | 1 | 1 |
>
> Verdict by the reading fixed in advance: **better than both, not safe to recommend** (fast error below 2.13 pp, slow error below 1.41 pp, no wrong accept on the 12 fields; but 1 wrong accept on the 11 VEGA3 images). E17's 3 wrong accepts on the other microscopes are all made at the fast scan (listed in `results/e17_combined/summary.md`).
>
> E17 has the lowest single-view errors of the four model sets and the most wrong accepts on the other microscopes. Better reading also makes the three trainings agree more on errors they share, which the rule cannot catch. Details: `results/e17_combined/summary.md`, `tables.md`; independent recomputation `check.md` (all match).

### 2.7 E18 (post hoc): a partial slow rescan as a check on agreement

> **Post hoc.** The whole-field fast and slow errors of all 12 fields were known before the design was fixed, so the main run is a description, not a test. The starter's `Replay` only knows whole views, so a partial view needs its own cost line.
>
> **The rule** (`logs/e18_choices_before_run.md`). Fast BSE, three trainings. Range > 2.5 pp: full slow scan, E12 step 2. Range ≤ 2.5 pp: rescan four windows slowly at fixed grid positions (centres at 256 and 768 px in x and y; 256 px scored plus a 32 px margin: 409,600 scanned pixels, 39 % of a slow scan, 13.0 fast-scan units on Nital fields and 7.8 on Vilella). The slow windows are registered, grey-matched and pasted into the fast image, and the three models read the composite. D = mean over windows of slow minus fast fraction. |D| ≤ 2.5 pp: accept the fast estimate. Otherwise: full slow scan, then E12 step 2 on the slow-only fractions. Windows and full slow scans are both charged.
>
> **Pilot, training specimens only** (Part 1, written 16 Dec 02:58 EST before any window number; 24 inner rows, inner models). No layout met the fidelity bar fixed in advance (RMS of D minus the full-scan difference ≤ 1.25 pp over 24 rows); by the rule the most faithful was taken (2.72 pp), which is also the most expensive. Against E12 with the same slow-only final estimate (3 wrong accepts on the inner rows; E12 as published has 2), it removed one wrong accept for about 8 fast-scan units of extra beam per 24 rows (18.56 × against 10.38 ×). The Nital twin is read low by the slow scan too (−4.46 pp): no slow-scan check can see it with these models. One AsCast_Detail_Vilella window was misread by +13 pp, which made the one false alarm.
>
> **Main run** (Part 2 fixed 04:39 EST; run once at 04:43 EST), 12 held-out fields:
>
> | Model set | Policy | Wrong accepts | Accepted | Error, all (pp) | Beam (× fast) | Full slow scans |
> |---|---|---|---|---|---|---|
> | Starter-only | E18 | 0 | 10 of 12 | 1.42 | 20.82 | 6 |
> | Starter-only | E12, same final estimate (slow-only) | 0 | 11 of 12 | 1.99 | 7.25 | 3 |
> | E16 | E18 | 0 | 10 of 12 | 1.43 | 18.74 | 5 |
> | E16 | E12, same final estimate | 0 | 11 of 12 | 1.90 | 7.25 | 3 |
> | E17 | E18 | 0 | 12 of 12 | 1.74 | 15.39 | 3 |
> | E17 | E12, same final estimate | 0 | 12 of 12 | 2.01 | 5.17 | 2 |
> | Each set | Always slow (slow-only) | 0 | 12 of 12 | 1.17 / 1.23 / 1.31 | 26.00 | 12 |
>
> **The case it was built for.** With the E16 and E17 models, Q980_9h_AC_Overview_Nital is flagged (D = +5.90 and +5.68 pp) and sent to the full slow scan, which reads it at −0.38 and −0.50 pp (fast: −4.18 and −3.79 pp). The condition written in advance holds. With the starter-only models both Q980_9h_AC Overviews are flagged too (D = +3.12 and +3.03 pp), and the slow scan reads them at −3.22 and −1.43 pp: the Nital field stays a near miss, because those models do not read the shell on the slow scan either.
>
> **Reading fixed in advance** ("helps": fewer wrong accepts, or equal wrong accepts and fewer near misses, with beam below always slow). `main.md` prints no verdict. Counted by us from `main_rows.csv` (checked again on 16 Dec): no wrong accepts anywhere; near misses (accepted, 3 to 5 pp off) E18 against E12 with the same final estimate 1 against 3 (starter-only), 1 against 3 (E16), 3 against 4 (E17). So "helps" on all three sets, at 2.6 to 3.0 times E12's beam, with fewer fields answered on two sets (10 against 11 of 12) and 3, 2 and 1 false alarms.
>
> Limits: the windows are not small (39 % of a slow scan) and their reader is the weak part; the reported corrected estimate fast + D has a standard error that is too small (8 of 15 inner rows within 2 SE), so it is not used as an interval; a rescan cannot catch an error the slow scan shares. Details: `results/e18_rescan/pilot.md`, `main.md`, `main_rows.csv`.

### 2.8 E19: new metal, labelled blind

> **Not post hoc.** The first test in this entry on metal that no model and no design decision has seen. Choices fixed on 16 Dec at 03:18 EST, before any chosen image was opened, labelled or predicted (`logs/e19_choices_before_run.md`; one addition at 04:05 EST, before any label or model output).
>
> **Images.** Eight BSE images, one per condition, from two public records by Guitar and Nayak (Saarland), CC BY 4.0: Zenodo 17952701 (26.6 % Cr, 2.53 % C; five conditions: 980 °C 6 h at 10 and at 1 °C/min, 980 °C 0 h, 900 °C 6 h, 800 °C 0 h) and Zenodo 17722651 (15.8 % Cr, 2.43 % C; three conditions at 980 and 800 °C). 10 kV, long dwell, modified Murakami etch, which is new to the models. Rule: the highest-numbered high-resolution BSE image of each condition, leaving out every image opened during the search. Info bar cut; resized to 19.2 nm/px (the Detail scale of the training data); central 2048 px square in four 1024 crops (`results/e19_new_metal/manifest.csv`, `prepared.csv`).
>
> **Labels.** Drawn on the 2048 square by people who have seen no model output on these images: carbide, shell (a separate band at the carbide edge, if visible) and unsure. Reference = carbide + shell, also reported without the shell. **No model may run on these images before the label files are saved and their SHA-256 is written in this repository.**
>
> **Models and rule, frozen.** Primary: the starter-only outer models; E15, E16 and E17 beside them. Each fold's three trainings are one reader (three readers per model set). Slow scans only, so only accept or abstain is tested: accept if the three fractions agree within 2.5 pp. A second rule, also fixed: all nine models agree within 2.5 pp. Compared with the starter's Otsu and fitted threshold and the training-mean answer.
>
> **Reading fixed in advance.** "Transfers": starter-only mean error at most 5 pp, mean IoU at least 0.6, and no wrong accept by any reader. "Fails safely": it does not transfer, but there is at most one wrong accept in all. Otherwise "fails".
>
> **Result (17 Dec, run once, 01:48 to 01:53 EST): "Transfers".** Five of the eight images were labelled in time (rows 5, 1, 8, 3 and 7; one labeller, Chenxuan Zhang). Label checksums and the remaining choices were pushed at 01:47 EST, before any model read an image.
>
> | Mark fixed in advance (starter-only) | Value | Met |
> |---|---|---|
> | Mean error at most 5 pp | 2.25 pp | yes |
> | Mean IoU at least 0.6 | 0.621 | yes, only just |
> | No wrong accept in any reader | 0, 0, 0 | yes |
>
> | Image (row) | Label (%) | Three readers, estimate (%) | Range of each reader's trainings (pp) | Decisions |
> |---|---|---|---|---|
> | 26 % Cr, 800 °C 0 h (5) | 17.46 | 14.88 / 16.33 / 18.79 | 7.82 / 3.52 / 0.70 | refuse / refuse / accept |
> | 26 % Cr, 980 °C 6 h (1) | 1.42 | 1.90 / 1.09 / 1.09 | 1.87 / 0.01 / 0.01 | accept / accept / accept |
> | 16 % Cr, 800 °C 0 h (8) | 7.73 | **29.12** / 7.93 / 8.26 | **8.09** / 1.00 / 0.04 | **refuse** / accept / accept |
> | 26 % Cr, 980 °C 0 h (3) | 2.79 | 4.38 / 3.22 / 3.26 | 1.70 / 0.19 / 0.03 | accept / accept / accept |
> | 16 % Cr, 980 °C 0 h (7) | 4.01 | 4.75 / 2.46 / 4.67 | 5.85 / 1.58 / 0.48 | refuse / accept / accept |
>
> 11 of 15 readings were accepted, the largest error among them 1.59 pp. The one reading more than 5 pp off (21.4 pp, a grey matrix patch called carbide) was refused; the other three refusals were of readings within 5 pp. Accepting only when all nine models agree: 2 of 5 accepted, none wrong. Otsu and the fitted threshold are 21.4 and 21.3 pp off, the training mean 26.8 pp. E15, E16 and E17 also make no wrong accept here (mean errors 5.37, 2.45 and 1.58 pp). The 15 readings are three model sets on the same five images, not 15 independent cases. The marks apply to the mean of the three readers, as fixed in advance: alone, the reader without AsCast has 5.35 pp and IoU 0.32, the other two 0.73 pp and 0.73, 0.66 pp and 0.81. Without the shell class in the labels the mean IoU is 0.558.
>
> **How easy it was.** The labels are 1.4 to 17.5 %, so an answer of "0 %" would be within 5 pp on three of the five images (6.7 pp off on average). The mean relative error is 37 %. Details: `results/e19_new_metal/summary.md`.
>
> Limits known before the run: same laboratory, microscope type and alloy family (new conditions, not an independent lab); the etch is new, so a failure may come from the etch; no fast scans, so fast against slow is not tested; the labels are ours; the images are centred on the matrix and hold little eutectic carbide, so relative error and IoU are reported too. The eight images were viewed (not labelled, no model run) to write the labelling instructions.

### 2.9 E20 (post hoc): how far may one field be from the whole metal? Validation failed

> **Post hoc, and a look.** It uses the held-out labels for its validation; it changes no rule and no headline. Choices fixed at about 04:25 EST on 16 Dec, before any E20 code ran on our crops or masks (`logs/e20_choices_before_run.md`; two later file times are not explained by the files, see the timeline, item 28).
>
> **Question.** A field is a sample of the metal. That sampling error is there even with a perfect mask, and a slow scan cannot reduce it. If it is larger than the reading error, the next beam is better spent on a new field than on a slow scan of the same one.
>
> **Estimator.** ImageRep (Dahari et al. 2025, arXiv:2410.19568; method, supplementary rules and limits read), re-implemented from the authors' code, nothing tuned.
>
> **Validation, fixed in advance.** 23 tests on label masks: (A) the standard 1024 crop against the rest of its full frame, 12 tests; (B) two non-overlapping 1024 crops at the left and right edges of one frame, 11 tests. Fail if 4 or more tests are missed, or if the RMS of z lies outside 0.713–1.287. **Result: does not hold up.** 19 of 23 covered (4 missed, 2 of them not estimable), RMS z 1.51. As fixed in advance, E20 stops there: no per-field table, no field count, no third decision.
>
> What the validation table shows (descriptive): the predicted half-width is wider than the observed difference in 19 of 21 estimable tests (median 11.4 times); the estimator's cut-off sits at its largest ring (600 px) in 19 of 34 crops, so the carbide structure is not small against a 1024 crop, which the formula needs. Two areas of one frame differ by 0.2 to 8.2 pp (Overview) and 2.8 to 49.5 pp (Detail). Predicted masks give about the same estimate as label masks (median ratio 0.97 fast, 0.99 fused), so the failure is the estimator's on these crops, not the segmentation's. Details: `results/e20_field_sampling/summary.md`, `figure_e20.png`.

### 2.10 E21 (post hoc, descriptive): the carbide fraction counted two ways

> **Descriptive and post hoc.** The labels, images and errors of these 12 fields had been seen before the choices were written (`logs/e21_choices_before_run.md`, 16 Dec 16:32 EST; first run 16:36). Nothing is tuned on model errors; no rule, stop rule or headline changes. CPU only; no model was run. The idea for the band came from Priyanshu Bhatia, a teammate with SEM experience: compute the fraction with the dark band at the carbide edge counted as carbide and without it, and read the difference as an uncertainty of the definition, not of the model. E21 does the same for the light shell.
>
> **Dark band** (the six Detail fields; the 104 nm pixels of the Overviews cannot resolve a 0.2 to 0.4 µm band). A band darker in slow BSE than both carbide and matrix, by a fixed threshold (3 robust spreads), within 0.5 µm of the label edge plus the field's label offset; pores thicker than 1 µm removed.
>
> **Light shell** (the two Q980_9h_AC Overviews). The lighter tone of a two-part mixture of slow-BSE grey levels inside the label (moved by its measured offset); with the shell is the official label, without it removes the light carbide.
>
> | Field | Official (%) | Band not counted / counted (%) | Range (pp) | Starter-only error, fast / slow (pp) |
> |---|---|---|---|---|
> | AsCast_Detail_Nital | 62.0 | 52.0 / 65.4 | **13.4** | +6.26 / −1.21 |
> | AsCast_Detail_Vilella | 45.8 | 40.5 / 49.4 | **8.9** | −4.04 / +1.20 |
> | Q980_9h_AC_Detail_Vilella | 19.3 | 19.2 / 19.9 | 0.6 | +0.42 / +0.26 |
> | Q980_0h_WC_Detail_Nital, Q980_9h_AC_Detail_Nital | | not resolved (no band above noise) | | |
> | Q980_0h_WC_Detail_Vilella | | detection fails (a thin band is visible) | | |
>
> | Field | Official (%) | Shell not counted / counted (%) | Range (pp) | Starter-only error, fast / slow (pp) |
> |---|---|---|---|---|
> | Q980_9h_AC_Overview_Nital | 20.9 | 15.9 / 20.9 | **5.0** | −4.69 / −3.22 |
> | Q980_9h_AC_Overview_Vilella | 21.6 | 12.7 / 21.6 | **8.9** | −4.00 / −1.43 |
>
> In the two as-cast Detail fields the band changes the fraction by more than the starter-only fast-scan errors there and several times the slow-scan errors. The official labels count most of the band in the Nital field (10.0 of 13.4 pp inside the label) and about half in the Vilella field. The fast-scan under-call of the two shell fields is about the whole shell (Nital) and about half of it (Vilella).
>
> Limits, from looking at every overlay at full zoom: the band detector is too generous in places (the soft dark-grey flank, dark patches beside small matrix islands, matrix etch pits touching the band); the black core alone is 10.1 and 8.1 pp. In the four heat-treated Detail fields the band is at most a thin line, about 2 pp or less. In one field (Q980_0h_WC_Detail_Vilella) the fixed threshold falls below black because the etched matrix is mottled, so the detection fails; this was not fixed after the run. Shell outside the label is not measured (its tone is close to the matrix), and a few thin false strips sit on carbides without a shell. E21 does not say which definition is right; Priyanshu reads the band as an etched groove, not a phase, and that is not shown. Sensitivity: band 12.83 to 13.63 and 8.25 to 9.24 pp for threshold margins of 2 to 5 spreads; shell 4.47 to 5.23 and 6.77 to 9.05 pp with the tone cut at one third and two thirds. Details: `results/e21_count_both_ways/summary.md`, `rows.csv`, `figure_e21.png`.

### 2.11 E22: when the rule gives no answer, a person marks 100 dots

> Choices fixed on 16 Dec at 16:27 EST, before the dot page existed and before any dot was placed (`logs/e22_choices_before_run.md`). Images: the 8 of the 35 other-microscope fast BSE images where the starter-only rule (τ = 2.5 pp) gave no answer; the person sees the slow BSE image of the pair. Dots: 100 per image on a 10 × 10 grid with one random offset per image (seed 22), marked carbide, not carbide, or edge (counted as one half, as in manual point counting, ASTM E562). The page shows no model number, no model map and no label. More than 30 edge marks on an image: the person gives no answer for it. Two estimates per image, the count and the model's estimate corrected by the dots; the main one is the one with the smaller standard error from the dots alone. "Helps": over the images answered, mean error at most 5 pp and lower than the model's on the same images, and at most one image more than 5 pp off.
>
> **Result: none.** Nobody had marked the dots by the deadline. The page, the rules and the scoring script are ready; we claim nothing.
>
> Limits known before: the labels and model errors of these fields had been seen by the team (not by the person placing dots); several of the 8 images show the same field on two microscopes; one person and 100 dots leave a sampling error of a few points.

### 2.12 The rule as a closed loop at the microscope

`src/ours/loop.py` runs the E12 rule field by field and asks the microscope for each scan itself: the fast BSE scan first, the slow BSE scan only when the three models' range is above 2.5 pp, and no answer when the fused readings still disagree (that field goes to the dot check, §2.11). Every decision is `ours.agreement.decide`; labels are never read. A microscope is any object with two methods, `beam(field, view)` (beam time before the scan) and `acquire(field, view)` (take it); the docstring of `src/ours/loop.py` has an example for a vendor interface, never run on a real microscope.

- **Replay** (what we ran): the dataset's saved images, served one at a time and only when the loop asks, through the starter's `Replay`. `python -m ours.loop --from-cache` on the 12 held-out fields gives exactly the E12 result: 12 answers (9 from the fast scan, 3 after the slow scan), 3 slow scans, 36.49 s of beam = 7.25 × the fast scans against 130.86 s = 26.00 × for always slow. `--set other-sem` on the 35 other-microscope fast BSE images: 27 answers (19 and 8), 8 without, 16 slow scans, 7.21 × against 14.05 ×. The loop's own logs are in `results/loop/`; rerun on 16 Dec into a scratch folder with the same totals.
- **A real SEM without a programming interface**: `python -m ours.loop --folder D:/scans --fields pos01 pos02 --fold outer_AsCast --dwell bse_low=3e-7 bse_high=1e-5` tells the operator which scan to take and where to save it, waits for the file and checks it; a timeout, a file named STOP or Ctrl+C ends the session, and the log is written field by field.
- **Beam limit** (optional): `--beam-limit S` does not take a scan that would bring the session past S seconds; that field gets no answer. With 25 s on the 12 fields: 9 answers, 3 without, 24.96 s.

Not yet tried on a real microscope. Beam here is dwell × pixels in seconds (the starter's cost divided by 10^6), not a measured dose. Stills: `results/loop/loop_still_1_accept.png`, `loop_still_2_slow_scan.png`; screen recording: `results/loop/loop_replay.mp4`.

### 2.13 E23: the same rule and limit on freshly trained models. It fails

> Choices fixed and pushed on 17 Dec at 01:39 EST (commit `83a006a`), before the first new model was trained (`logs/e23_choices_before_run.md`). Nine new starter-only outer models (seeds 3, 4 and 5), same command, settings and training images as seeds 0 to 2. Fields, labels and limit are the old ones: this tests the randomness of training, not new metal.
>
> **Result by the reading fixed in advance: "Fails".** The fresh trio makes 1 wrong accept on the 12 fields (Q980_9h_AC_Detail_Nital, −6.10 pp, range 2.05, accepted from the fast scan) and 2 on the other microscopes.
>
> | τ = 2.5 pp | Wrong accepts | Accepted | Error, accepted (pp) | Beam (× fast) |
> |---|---|---|---|---|
> | 12 fields, seeds 0–2 (E12) | 0 | 12/12 | 1.97 | 7.25 |
> | **12 fields, seeds 3–5** | **1** | 9/12 | 2.38 | 7.25 |
> | Other microscopes, seeds 0–2 (E12) | 0 | 27/35 | 2.03 | 7.21 |
> | **Other microscopes, seeds 3–5** | **2** | 26/35 | 2.18 | 7.12 |
>
> **Predictions.** Wrong accepts on the 12 fields only on the two shell Overviews: false (none there; 3 in all over the 20 trios, on AsCast_Detail_Nital and Q980_9h_AC_Detail_Nital). The same three Nital fields most often sent to the slow scan: true. No bad fast scan of another microscope accepted from the fast scan: false (1).
>
> **All 20 trios of seeds 0 to 5.** No wrong accept in 17 of 20 trios on the 12 fields and in 4 of 20 on the other microscopes, so E12's zero there was a lucky draw. Means over the trios (computed after the result, descriptive; `scripts/e23_averages.py`):
>
> | Set | Wrong, always fast | Wrong answers, rule | Wrong, always slow | Accepted by the rule | Beam of the rule | Bad fast scans not accepted as they were |
> |---|---|---|---|---|---|---|
> | 12 fields | 1.75 | 0.15 | 0.15 | 10.4 of 12 | 7.98 | 32 of 35 |
> | Other microscopes | 8.55 | 1.35 | 5.90 | 25.9 of 35 | 6.97 | 158 of 171 |
>
> In 4 of the 20 trios the rule accepted one VEGA3 image that all three models misread by 80 pp. The trios share models and fields; they show a spread and are not 20 tests. Details and an independent check: `results/e23_fresh_models/summary.md`, `averages.md`, `verify.md`.

## 3. How we got to E12

BSE-only order, budget B100 unless stated; seeds 0, 1, 2, or one value for rules that use all three trainings.

| Step | Rule | Fixed | Wrong / all | Wrong / accepted | Error (pp) | Beam (× fast) |
|---|---|---|---|---|---|---|
| Preregistered | fitted check; fast BSE → fast SE → slow BSE → abstain | before training | 0/12, 2/12, 3/12 | 0/12, 2/12, 3/12 | 2.20, 3.85, 4.42 | 3.27, 3.27, 3.38 (3.08 on every seed if SE is free) |
| D1 | fitted check (inner seed 0); fast BSE → slow BSE → abstain | after single-view and fusion results | 0/12, 0/12, 0/12 | 0/12, 0/11, 0/11 | 1.86, 2.13, 1.83 | 7.25, 7.25, 9.33 |
| D2 | D1 refitted per seed (seeds 1, 2) | before the new inner models were trained | 1/12, 2/12 | 1/12, 2/12 | 2.51, 2.82 | 3.08, 3.08 |
| E8 | fitted check on the average of three trainings | before D2 ran | 1/12 | 1/12 | 2.44 | 3.08 |
| E9 | D1 and D2 with an extrapolation guard | after D2 | 0/12, 0/12, 0/12 (by construction) | 0/11, 0/9, 0/9 | 1.85, 2.10, 1.92 | 9.33, 11.42, 9.33 |
| E11 | three trainings, standard deviation ≤ 1.0 pp | after the main-field spreads | 0/12 | 0/9 | 2.05 | 7.25 |
| E12 | three trainings, range ≤ 2.5 pp at both steps | after all of the above | 0/12 (largest accepted error 4.69 pp; inner folds: 2 wrong) | 0/12 | 1.97 | 7.25 |

**The preregistered rule** (`src/ours/reliability.py`, `policy.py`; chosen models in `results/e3/table_e3.md`). A ridge regression on at most two image-only features, chosen and fitted on 8 cross-fitted fields of the two training specimens, predicts the error; accept if at most 5 pp. The preregistered order takes the fast SE image next. On seeds 1 and 2 it accepted four BSE + SE fusions on the as-cast Nital fields at +6.16 to +19.61 pp (predicted 1.10–1.43 pp) and one three-view fusion at −7.50 pp. SE misreads the as-cast specimen: AsCast_Overview_Nital reads +18.6, +33.5 and +34.1 pp from `se_low` alone (seed 0: 88 % of the false carbide is austenite), and that fold's check, fitted on two heat-treated specimens, had not seen this.

**D1 and D2.** Without SE (D1), the check fitted once on inner models of seed 0 accepted no field outside 5 pp in three runs. Refitted per seed (D2), it accepted at the fast scan AsCast_Detail_Nital on seed 1 (+5.95 pp, predicted 0.00 pp), and AsCast_Detail_Nital (+8.58 pp, predicted 0.00) and AsCast_Overview_Nital (+5.17 pp, predicted 1.05) on seed 2. The chosen features changed with each fit in two of three folds (as-cast: `thr_sens+tta_spread`, `thr_sens+sdc`, `sdc+tta_spread`). Choosing among 15 models on 8 fields is not stable; D1 held for one fit, not for the method.

**E8 and E9.** The average of three trainings (E8) read the fast image at 2.94 pp, with 2 fields outside 5 pp; the fitted check still accepted one (AsCast_Detail_Nital, +6.51 pp), because the as-cast fold's worst calibration fields had small seed spreads. An extrapolation guard (E9) removed the D2 wrong accepts, but it was designed after seeing them.

**E11 and E12.** What held up fits nothing: disagreement between the three trainings. E11 (standard deviation ≤ 1.0 pp) abstained on the 3 fields that needed a slow scan, although their fused errors were 0.14–1.98 pp. E12 uses the range, repeats the test after the slow scan, and is swept from 1 to 4 pp. Choices written on 15 Dec at 12:00 EST, run once at 12:05 EST (`logs/e12_choices_before_run.md`).

**Confident errors** (cards in `results/cards/`):

| Field | Rule | Read | Label | Error (pp) | Signal at the time |
|---|---|---|---|---|---|
| AsCast_Detail_Nital, seed 2 | D2, fast BSE | 70.6 % | 62.0 % | +8.58 | Predicted error 0.00 pp (`confident_errors/d2_AsCast_Detail_Nital_seed2.png`; seed 1: +5.95 pp, also 0.00) |
| AsCast_Overview_Nital, seed 2 | Preregistered, fast BSE + fast SE | 60.7 % | 41.1 % | +19.61 | Predicted error 1.37 pp (`preregistered/seed2/AsCast_Overview_Nital.png`) |
| Q980_9h_AC_Overview_Nital and _Vilella | E12, fast BSE | 16.2 % and 17.6 % (mean of three) | 20.9 % and 21.6 % | −4.69 and −4.00 | The three trainings agree within 0.26 and 0.75 pp (§2.5) |
| A slow BSE image of another microscope | E11 | [withheld until E22 is marked] | | more than 5 | Trainings agree within 0.16 pp (standard deviation) |

The last row was given in full in the README before 16 Dec; it is one of the 8 images of the dot check, so its numbers are withheld here until that is done.

## 4. Method

1. **Segment.** One U-Net (ResNet-34 encoder, ImageNet weights, `segmentation_models_pytorch` 0.6.0) per held-out specimen and seed, trained on all four views of the full frames of the two training specimens: 4000 steps, batch 8, 512 px patches, BCE + soft Dice, pixels within 2 px of a label edge left out of the loss. At test time the 1024 × 1024 crop is z-scored, the output is averaged over 8 flips and rotations, and the fraction is the share of pixels with p > 0.5 (`PREREGISTRATION.md` §4).
2. **Fuse.** The slow-scan probability map is aligned to the fast one by cross-correlation (integer shift, ±32 px) and the maps are averaged; if the peak is below 0.3, the two fractions are averaged. No label is used.
3. **Decide (E12)**, from the three trainings of the field's fold (seeds 0, 1, 2):
   1. Fast BSE: estimate = mean of the three fractions. If their range (max − min) is ≤ τ, accept.
   2. Otherwise take the slow BSE scan and fuse it per seed. If the range of the three fused fractions is ≤ τ, accept their mean.
   3. Otherwise abstain.

   No label and no fitted number; only the images already taken for that field. A slow-scanned field pays for both scans. Each field is decided on its own from the images taken so far (a sequential policy, not the starter's batch allocation).

## 5. How to run

From the repository root; on Windows use `.venv\Scripts\python.exe` for `python`. Training and prediction need a GPU; the experiments run on a CPU from cached probability maps. Full list: [`REPRODUCE.md`](../REPRODUCE.md).

```
python -m venv .venv
python -m pip install -r requirements.txt          # the starter package, incl. src/ours
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-entry.txt    # other extra packages, pinned
python scripts/download_data.py                                                         # 12 fields x 4 views
python scripts/download_data.py --prepare-only --crop 0 --output data/processed_full    # full frames, for training
python -m ours.queue --stages outer0 inner0 outer12    # GPU: the 12 primary models and their cached maps
python -I scripts/other_sem_fetch.py                   # other microscopes: 378 single files by HTTP range
python -I scripts/other_sem_eval.py                    # GPU: scores them, writes cache/other_sem/ (E12 needs it)
python scripts/e12_seed_agreement_rule.py              # E12 -> results/e12_seed_agreement_rule/
python scripts/e12_verify.py                           # independent check of the 12-field numbers
python scripts/report_tables.py                        # per-specimen tables, random controls, file IDs
python scripts/fig_headline_v2.py                      # README figure 1
python scripts/fig_error_cost_coverage.py              # README figure 2, with the random controls
python -m ours.loop --from-cache                       # the rule as a closed loop on replayed scans (§2.12)
python -m pytest                                       # tests; those needing torch, OpenCV or data skip without them
```

**No training needed:** `python scripts/fetch_weights.py` downloads the nine trained outer models (840 MiB; `--fold outer_AsCast` for three) and checks each SHA-256 against `weights_manifest.json`. Then run `ours.predict` (second line above) to fill the cache, or `ours.measure` without `--from-cache`. In the browser: [`notebooks/02_try_our_method.ipynb`](https://colab.research.google.com/github/neal4146/michack3-reliable-sem/blob/main/notebooks/02_try_our_method.ipynb) in Colab.

**One field.** `python -m ours.measure --roi AsCast_Detail_Nital --from-cache` runs the E12 rule on one dataset field: fast readings 66.3, 68.0 and 70.6 % (range 4.32 pp, above 2.5: REQUEST bse_high), fused 62.6, 63.8 and 64.8 % (range 2.27 pp: ACCEPT 63.7 %; label 62.05 %), beam 34.3 fast-scan units. It writes a card, an overlay and one row per step in `agreement_log.csv` (readings, range, decision, beam so far). For image files: `python -m ours.measure bse_low.png [--high bse_high.png] --fold outer_AsCast`; without `--high`, a field that needs the slow scan ends with `REQUEST bse_high`. The preregistered fitted check is kept as `--rule fitted` (with `--seed`, `--arm`, `--level`); the default rule refuses those options.

## 6. Dwell test (E13, post hoc): validation failed, no dwell curve

E13 tried to separate dwell from etchant by adding simulated noise to the slow scans (`logs/e13_dwell_choices_before_run.md`). It had to reproduce the real fast scans of the training specimens first, and it did not: the simulated scans moved the fraction by a median 1.50 pp, above the limit set in advance, the median real seed range of 1.46 pp (Nital 3.95 pp, Vilella 0.51 pp). So no held-out field was simulated. The real fast-scan noise is correlated along and across scan lines, follows no common variance law across fields, and does not scale as 1/dwell between the Nital and Vilella sessions, which used different working distances (`results/e13_dwell/summary.md`). Dwell and etchant stay confounded.

## 7. Honest accounting

**Preregistration.** `PREREGISTRATION.md` was written on Mon 14 Dec at 16:46 EST, before any model was trained; its SHA-256 was recorded at 16:49:48 EST (`logs/prereg_sha256.txt`), it was committed as `dbf4c5f` at 16:55, and E1 ran at 17:28. Only its Deviations section has changed since. Before the settings were fixed, images and masks of all three specimens were inspected for the data checks; nothing was fitted to them.

**Public times.** First push 15 Dec 00:57:44 EST, after E1–E4. The pre-run notes of D2, E8, E9 and E11 were pushed at 11:36 EST, after those runs. The E12 note was committed at 11:59 EST, before the run, and pushed with the results at 14:54 EST. The E13 and E14 notes were first pushed at 15:26:44 EST, after both runs (E14 at 15:11, E13 at 15:18–15:20). The E16 to E18 and E20 notes and results were first pushed together on 16 Dec at 16:22:58 EST (commit `bcf999d`), after those runs; their times rest on local file times, listed in the timeline. The E19 rules (written 16 Dec 03:18 and 04:05, local file times) were pushed in the same push (commit `605ced2`), about a minute after the labelling page was sent to the labeller; the labels, their checksums and the last choices were pushed on 17 Dec at 01:47 (commit `d0071fd`), before the first model read an image. The E21 and E22 notes were pushed on 17 Dec at 01:39 EST (commits `5145564`, `31629a5`), after the E21 run and before any dot was marked. The E23 note was pushed at 01:39 EST (commit `83a006a`), before its first training. Before a push, times rest on local records.

**Deviations.** D1 and D2 are in `PREREGISTRATION.md`; P2 and P3 (E8) are proposals in `logs/proposed_deviations.md`; E9, E11 to E18, E20 and E21 are post hoc, each with a note written before its run. E19 and E22 are new tests, with choices fixed before any label or dot existed.

**What had been seen before E12** (`logs/e12_choices_before_run.md`): the per-field, per-seed errors (printed 14 Dec 19:34 EST; seed ranges can be read off them); E3–E11, including E11's seed spreads on all three data sets; a local research note (14 Dec, 23:47 EST) that named 2.5 pp "for example"; a print of the per-seed estimates at about 11:55 EST on 15 Dec. So τ = 2.5 pp is not pre-specified, and on these 12 fields E12 is a description, not a test.

**Every look at held-out results**, with its time, is listed in [`logs/held_out_looks_timeline.md`](../logs/held_out_looks_timeline.md); items 17 to 32 cover 15 Dec evening to 16 Dec (E15, the label self-check, the shell diagnosis, E16 to E18, E20, the E22 choices, E21). The one that matters most for E16 to E18: on 15 Dec at 19:52 EST the main models' misses on the Q980_9h_AC Overviews were split into light and dark carbide (item 21). The one that matters most for E12: on 14 Dec at 19:34 EST a review command found that the seed spread ranks the fast-scan error (rank correlation 0.63), before E3 was designed.

**What went wrong.**
- **Two kinds of fast-scan error** (`results/e6_bands/table.md`, `results/e7/table_e7.md`). Errors that change between trainings lie away from label edges; the slow scan removes them, and E12 catches them. Stable under-calls sit near label edges (AsCast_Detail_Vilella, both Q980_9h_AC Overviews); all trainings make them, so E12 accepts them. On the Q980_9h_AC Overviews they lie mostly in a lighter shell at the edge of the carbides (§2.5).
- Only the as-cast Detail fields show a deep dark band at the label edge in the slow BSE image (dips of 158 and 105 grey levels; `results/boundary/dip_table.md`; its area is 13.4 and 8.9 pp, §2.10). An etch groove would fit the AsCast_Detail_Vilella under-call but is not proven. The Q980_9h_AC Overview under-call has a likely cause, found after every decision up to E15: a lighter carbide shell that the models miss (§2.5).
- **The three fields that needed a slow scan are all Nital fields** (0.3 µs): fast ranges 4.32, 6.43 and 6.83 pp. The largest range among the six Vilella fields (0.5 µs) is 1.81 pp. Dwell and etchant are confounded here.
- Two trainings crashed and resumed (`logs/queue_errors.log`).
- Not done: the optional signed-bias correction; the fitted rule on the other microscopes; correcting the view-to-label offsets. Training with extra images of the training specimens, which the challenge author confirmed on 15 Dec is allowed, was done afterwards as E15 (§2.4, post hoc). Painted shells (E16), both together (E17), a partial slow rescan (E18), a field-sampling error bar (E20) and the two-way count (E21) followed, all post hoc; E19 was run on 17 Dec (§2.8); E22 is not marked.

## 8. What existed before the event, and the files used

- The U-Net training script and the idea of a learned reliability check come from Neal's earlier public nanowire project, `github.com/neal4146/nanowire-segmentation`; inherited settings are marked "NW" in `PREREGISTRATION.md` §4. No nanowire data, labels or weights are used.
- ImageNet encoder weights; the starter code (`src/reliable_sem/`, unchanged) and baselines; the HCCI SEM dataset.

The 12 primary models were trained on Mon 14 Dec, 16:50–19:08 EST, the evening before the official start, by the team's decision; the six D2 inner models on 15 Dec, 01:07–02:21 EST (`logs/training_log.csv`); the nine E15 models on 15 Dec, 15:47–17:45 EST (`logs/e15_training_log.csv`); the nine E16 models on 15 Dec 23:30 to 16 Dec 01:09 EST (`logs/e16_training_log.csv`); the nine E17 models on 16 Dec, 02:53–04:32 EST (`logs/e17_training_log.csv`).

All models except the nine E15 and nine E17 models were trained on the 48 starter images only (`data/selection.csv`; file IDs 231–240, 267–276, 303–312, 627–636, 663–672 and 699–708, of which the starter takes 8 each); in E16 and E17, lighter shells were painted on the BSE training patches, labels unchanged. A fold trains on 32 images of two specimens and never sees the third. The 189 other-microscope images (`results/other_sem/downloads.csv`) were used for testing only, except in E15 and E17, whose folds also trained on the 62–64 PFIB and Zeiss BSE/SE images of their two training specimens (`results/e15_extra_images/extra_images.csv`). E19 uses eight public BSE images from Zenodo 17952701 and 17722651 (Guitar and Nayak, CC BY 4.0) for testing only (`results/e19_new_metal/manifest.csv`). E20 uses the full-frame label masks of the 12 fields (`data/processed_full/labels/`). Every ID by field and view: `results/report_tables/tables.md`.

## 9. Assumptions and limits

| Assumption | What it means |
|---|---|
| Cost is the starter's proxy, dwell × pixels (fast 0.3 or 0.5 µs, slow 10 µs) | Beam ratios are not ratios of time or dose; microscope overhead, drift and damage are not counted |
| An SE image is charged as its own scan (§3 also gives the cost if SE is free) | SE and BSE chamber pressures differ in 10 of 12 regions (`results/data_checks/scan_pressure_check.md`); the challenge author accepts both conventions. E12 uses no SE |
| The target is the fraction of one 1024 crop | Not the bulk alloy (ASTM E1245). Two areas of one full frame differ by 0.2 to 8.2 pp (Overview) and 2.8 to 49.5 pp (Detail) in the labels; the field-sampling estimator we tried failed its validation (§2.9) |
| Labels are approximate | Moving every label edge by 1 px changes the fraction by 0.14–0.59 pp (Detail) and 0.83–1.70 pp (Overview) (`results/data_checks/regions.csv`); what is counted as carbide at the edge moves four fields by 5 to 13 pp (§2.10) |
| Tolerance 5 pp, fixed in the preregistration | "Wrong accept" means accepted more than 5 pp off |

Limits stated by the challenge author, which apply here: only three specimens and 12 annotations; masks are approximate and drawn with both detectors, which may favour one; cost is a proxy, not time or dose; the pixel calibration of the registered frames is not given; whether SE and BSE were recorded in one scan is unknown.

Our own limits:
- Each Detail field lies inside its Overview field, so the 12 fields are not independent. We report counts, not significance tests. With 0 wrong accepts of 12, the one-sided 95 % upper limit on the wrong-accept rate is about 22 % even if the fields were independent.
- E12 came after every result above, and E13 to E18, E20 and E21 came after E12's errors were seen. The other-microscope images show the same fields and labels. Only new metal can test the rule: E19 did, on five images with little carbide and slow scans only (§2.8).
- **Shared-error floor.** E12 cannot see an error that all three trainings share. On these 12 fields such errors reach 4.69 pp; on the inner folds 5.26 and 5.36 pp, which are wrong accepts. On the Q980_9h_AC Overviews it is mostly a carbide shell the models do not count (§2.5). On the fast Nital scan neither E16 nor E17 sees it (77.8 % and 76.0 % of the light interior missed), so there only a slow scan, read by shell-trained models, helps.
- **Retraining moves the problem.** Every retrained set (E15, E16, E17) reads the 12 fields better and makes 2 or 3 wrong accepts of 35 on the other microscopes, where the starter-only models of seeds 0 to 2 make none (§2.4–2.6). Seeds 3 to 5 make 2 as well (§2.13), so this difference is within the luck of the draw.
- **The shell is identified by look and literature only**, on one specimen: no diffraction, no composition map.

## 10. Repository map and references

`README.md` (short write-up); `docs/DETAILS.md` (this file); `PREREGISTRATION.md`; `REPRODUCE.md` (every command); `logs/` (hashes, training logs, choices before each experiment, held-out looks); `src/reliable_sem/` (starter, unchanged); `src/ours/` (our code; `measure.py` is the one-field tool, `loop.py` the closed loop, logs and stills in `results/loop/`); `scripts/`; `results/` (guide: `results/README.md`; figures in `results/figures/`); `tests/`; `VALENCY_LOG.md` (literature searches and what each changed); `notebooks/`; `demo/index.html` (offline walk-through); `tools/label_new_metal/` (the E19 labelling page), `tools/dot_check/` (the E22 dot page).

- Bachmann, Stiefel, Müller, Mücklich. HCCI SEM dataset v1. Zenodo, doi:10.5281/zenodo.21931379 (CC BY 4.0).
- Challenge starter code: `github.com/DL4EM/michack3-reliable-sem` (MIT).
- Borges, Pacheco, Silva. Soft Dice Confidence. arXiv:2402.10665.
- Guitar, Nayak, Campo Schneider, Schmauch, Mücklich (2023). Sci Rep, doi:10.1038/s41598-023-36364-1 (basis of H5).
- Wiengmoon, Chairuangsri, Pearce (2004). ISIJ International 44(2), 396 (M7C3 cores with M23C6 shells; basis of E16).
- Zenk et al. (2024). arXiv:2406.03323; Kirscher et al. (2026). arXiv:2605.18329 (seed-ensemble disagreement; basis of E8, E11, E12).
- Dahari et al. (2025). ImageRep. Advanced Science; arXiv:2410.19568; code github.com/tldr-group/ImageRep (E20).
- Guitar, Nayak. Zenodo 17952701 and 17722651, CC BY 4.0 (E19 images).
- ASTM E1245-03(2023). Inclusion or second-phase content of metals by automatic image analysis. ASTM E562 (manual point count; E22).
