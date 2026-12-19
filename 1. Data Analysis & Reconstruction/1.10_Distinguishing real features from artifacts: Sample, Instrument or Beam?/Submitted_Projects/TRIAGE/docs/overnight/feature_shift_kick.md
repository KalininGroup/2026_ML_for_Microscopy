# Feature test: sudden image kick (`shift_kick`, Bragg-peak phase shifts)

**Result: helped. It's the first round-2 feature to fix the target SrTiO3 case-021, and it does so in all four models.** It's a clean gain for the **rule list (25 → 26/30, 82.8 → 84.4)** and the **GRU (23 → 26/30, 78.7 → 84.2)**, with no new errors in either. KNN gains +1 case (021) with the specimen-centred form. LR also fixes 021 and Au 067, but it breaks graphene 011, so its official-style score drops.

**Feature:** For each frame, the image shift left over after undoing the stage log, measured from the phases of the Bragg peaks (sub-pixel, GPA-style, after Hytch 1998). Thermal creep moves the image at a steady speed, while a lens or stage event kicks it once (beam-tilt image shift, from Ming et al. 2018 and Steinecker & Mader 2000). `shift_kick` = the largest |frame-to-frame shift − median shift|, in px. Values come from `feature_scout2/physics2_case.csv` and `physics2_steps.csv`.

**Forms tried (picked by sim CV only):**
- **plain:** px, all specimens. Graphene is noise here: phase correlation on shot noise gives sim graphene values of 1-80 px.
- **nogr / lognogr:** the plain or log1p value, with graphene set to 0.
- **crystal:** the value on Au/Si/SrTiO3 only, 0 elsewhere.
- **specc:** log(kick ÷ that specimen's median over all sim cases), with graphene 0. In this form, 0 means "typical for this specimen".

## Results (train on 300 sim cases, settings by sim 5-fold CV, scored once on the 30 real cases)
| Model | Variant | Sim CV F1 | Real | Official-style | Instr. recall | Real cases changed vs baseline |
|---|---|---|---|---|---|---|
| Rule list + kV/dose | baseline | 0.717 | 25/30 | 82.8 | 0.80 | |
| | **+ "crystal & kick > 1.1 px → instrument"** (after drift) | **0.729** | **26/30** | **84.4** | **0.90** | **fixes SrTiO3 021 only** |
| | same with X, Y, Yb refit jointly with T | 0.727 | 25/30 | 78.9 | 0.80 | fixes 021; breaks gr 011 (drift cut moves 1 → 20 px) |
| LR-A + kV + dose | baseline | 0.812 | 23/30 | 78.7 | 0.40 | |
| | + plain | 0.811 | 22/30 | 70.8 | 0.30 | breaks gr 011 |
| | + nogr | 0.829 | 23/30 | 71.1 | 0.50 | fixes 021, Au 067; breaks gr 011, bio beam 050 |
| | + crystal | 0.802 | 23/30 | 73.0 | 0.40 | fixes 021; breaks gr 011 |
| | **+ specc** (sim pick) | **0.848** | **24/30** | 75.0 | 0.50 | fixes 021, Au 067; **breaks gr 011** |
| KNN V3 (+kV, log dose) | baseline | 0.823 | 23/30 | 78.6 | 0.40 | |
| | + plain | 0.812 | 23/30 | 78.6 | 0.40 | none |
| | + nogr (strict sim pick, 0.855) | 0.855 | 21/30 | 75.8 | 0.40 | fixes 021; breaks Si 048, MOF 052, SrTiO3 077 |
| | + crystal | 0.855 | 22/30 | 77.1 | 0.40 | fixes 021; breaks Si 048, SrTiO3 077 |
| | **+ specc** | 0.850 | **24/30** | **80.6** | 0.50 | **fixes 021 only** |
| Tiny GRU | baseline | 0.824 | 23/30 | 78.7 | 0.40 | |
| | + plain | 0.834 | 23/30 | 76.6 | 0.50 | fixes Au 045; breaks bio beam 050 |
| | + nogr | 0.827 | 24/30 | 74.5 | 0.40 | 3 fixed, 2 broken (gr 011, SrTiO3 017) |
| | **+ crystal** (sim pick) | **0.837** | **26/30** | **84.2** | **0.60** | **fixes 021, Au 067, Au sample 014; no new errors** |
| | + specc | 0.827 | 26/30 | 86.2 | 0.70 | fixes 021, 067, 014, bio 079; breaks bio beam 050 |

## What to take from it
- **Rule list: worth adopting.** The rule "Au/Si/SrTiO3 and kick > 1.1 px → instrument" is fitted on sim. On real data it flips only 021 (kick 2.47 px). Real crystal samples read 0.36-0.65 px, so it has a 2x margin. Si 048 (1.39 px) was already right, and Si 020 (1.0 px) sits just under the cut. Sim CV goes up too. The variant with a joint refit is worse: it trades the drift rule away and breaks graphene 011. Keep the simple staged version.
- **GRU: the best result of any single feature so far tonight.** Crystal-only kick as a 9th step feature gives 26/30. All 5 seeds score 79.5-94.1, against a baseline range of 73.0-80.7, so the gain is not down to one lucky seed.
- **KNN:** By strict sim-CV pick, nogr (0.855) wins, but it loses 2 real cases. specc (CV 0.850, nearly tied) fixes 021 with no new errors and is steadier across k: the mean official-style score over k = 3-21 is 80.4, against 78.5 for the baseline. That counts as a modest gain only if you accept specc as the pick.
- **LR: mixed.** Every form flips graphene instrument 011 to sample. Once graphene is forced to 0, a kick of 0 starts to look like "no instrument fault". specc gives the best sim CV (+0.036) and 24/30, but official-style falls to 75.0 because 011 is a contested graphene case.
- **Didn't help:** the plain form (graphene noise) in any model, and the log form (no better than nogr).
- **Still missed:** Si 020 (kick 1.0 px, near the cut) and Si 004 (the hot-pixel quirk). Bio 055/079 are only fixed by GRU specc.

Files: `overnight/feature_shift_kick/`. These hold `run_shift_kick.py [rule|lr|knn|gru]` (GRU forms are chosen with the env var `GRU_FORMS`), `log_*.txt`, `results_*.json` with per-case predictions, `lr_sens.txt`/`lr_sens_specc.txt` (L2 sweep) and `ksens.txt` (k sweep).
