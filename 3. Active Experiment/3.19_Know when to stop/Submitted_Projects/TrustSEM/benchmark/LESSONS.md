# LESSONS from round 1 (read BEFORE proposing anything) — 2026-12-15
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and rules are unchanged.

Internal bench (trains on 1 specimen, validates on another). Controls: training_mean 15.36 · always_low 15.67 · always_high 14.41 · random 14.43 pp.

## Results verified by Claude (same table for everyone)
| Candidate | MAE(all) | coverage | MAE(accepted) | mean cost | declared attempts |
| --- | --- | --- | --- | --- | --- |
| E Claude: image–mean blend + instability gate | **12.79** | 0.17 | 18.32 | 10.0 M | 1 |
| B MiMo: random forest on range-normalised multiscale features | 13.96 | 1.00 | 13.96 | **0.42 M** | 5 |
| A GPT: Otsu + risk = max(disagreement, sensitivity), τ = 0.05 | 14.38 | 0.08 | **51.05** | 10.4 M | 2 |
| C Fable: shrinkage towards the mean with cross-fit | 15.46 | 0.00 | — | 0.42 M | 2 |
| D Nemotron: supervised risk (ridge) | 15.69 | 1.00 | 15.69 | 1.8 M | **13** (the maximum was 5!) |

## What is KNOWN (verified) — do not repeat it
1. **No risk signal based on threshold stability, Otsu/fitted-threshold disagreement, noise or contrast works** (A, C, D, E, and B says so too): the accepted regions have the same or more error than the whole set. The bias is shared between methods, so their disagreement does not give it away. **Neither does a ridge risk model on those features (D, 13 attempts).**
2. The SE views are much worse than BSE for estimating the fraction with global thresholds (23–31 pp).
3. Requesting `bse_high` almost never makes up for its cost (≈ 25× that of `bse_low`) with these estimators.
4. **The drift between specimens dominates:** the definition of "carbide" changes from one specimen to another. A random forest trained on one specimen anchors itself to its prior (B, attempt 1: 17.8 pp); the EM prior correction **makes it worse** (22.4 pp).
5. What DID improve things somewhat: **normalising by range within each image** (B) and **blending the image estimate with the training mean** (E). Both improve in all 3 specimens versus the mean (differences of 1–3 pp; no significance with n = 3).

## Diagnosis across candidates (`analyze_rows.py`, 21:30) — verified
6. **The bias changes sign depending on the specimen:** the 5 candidates underestimate one (−10 to −18 pp) and overestimate the other two (+4 to +19 pp). A sign that the image→label relationship depends on the specimen, not only on the noise.
7. **The true fractions differ a lot between specimens** (one is around 32–62 %, others 19–42 %): an estimator anchored to its training specimen fails systematically on the other.
8. **One region of extreme fraction dominates the MAE** (error of 34–51 pp in all methods). The stability-based acceptance gates **accepted exactly that one**: stability is high where the histogram is cleanly bimodal, even if the label does not match.
9. **The risk does not rank the error:** Spearman between −0.34 and +0.24 across the five candidates.
10. **Blending with the mean does NOT improve B:** GPT (F) measured B+mean 50/50 = 14.66 pp versus B alone = 13.96 pp. E's "blending helps" does not transfer to B.
11. Using `bse_high` with B+mean: 14.28 pp (0.38 pp better than with `bse_low`) at ≈25× the cost: it does not pay off.

12. **More data from other conditions did NOT help** (Claude, R2-2): adding 30 BSE images per training specimen from other microscopes/voltages made B worse, from 13.96 to 15.01 pp, in all 3 specimens. Do not repeat it as is; it is tested only with the same microscope.

## CORRECTIONS after consultation 01 with Fable (21:25; verified by Claude with `analyze_vs_constant.py`)
- **Lesson 6 qualified:** the "sign change" is **mostly arithmetic** of leaving one specimen out when their mean fractions differ (AsCast ≈ 45 %, Q980_0h ≈ 32 %, Q980_9h ≈ 22 %). A **constant** predictor (the mean of the training specimen) already gives biases of −17.9 / +1.4 / +16.5 pp. The candidates look a lot like that constant: **B departs from it by only 3.2 pp on average**; Fable (C) 0.4 pp.
- **Lesson 8 and section 4 of the diagnosis withdrawn as evidence:** the "no high view" cases (n = 2) of E and GPT were exactly the extreme region, so that comparison measures regions, not views. "The gates accepted the worst region" is **an anecdote** (2–4 rows out of 24), not a proven mechanism.
- **"The 5 agree" is not 5 confirmations:** they share folds, prior and the extreme region.
- **The ordering E < B < A is not defensible:** without the extreme region, MAE (pp): E 10.06 · A 11.05 · B 12.15 · D 12.47 · C 13.55 (the constant: 13.61). A moves ahead of B. Even so, E and B stay below the constant without that region.
- **Advantage over the constant, per fold (24 rows):** E 14/24, A 14/24, B 14/24, D 11/24, C 2/24. With 14/24 = 58 % there is no firm evidence. **Within-specimen correlation** (does it rank the 4 regions by their true fraction?): B 0.23 · E 0.07 · A 0.07 · D −0.13 · C −0.50 → **weak** image signal.
- **Extra data (R2-2):** 1.05 pp may be noise (the variance between seeds of the random forest is not known); besides, they are images of the same training specimen: they do not add specimen diversity, they only re-weight.
- **Same bench to diagnose, to write the assignments and to choose** → the lessons are measurements, not generalisations.
- **Next, on Fable's advice:** measure each candidate against the constant of its fold (not only by global MAE) and repeat B with several seeds before believing differences of ~1 pp.

13. **Measured (Claude):** the seed noise of the random forest B is ~0.07 pp (4 seeds: 13.92–14.09; mean 14.00). **B with `bse_high` = 13.20 pp**: 0.76 pp better than with `bse_low` at ≈25× the cost (it improves in 2 of 3 specimens, gets worse in one).

14. **EXPLORATORY (a single look, 24 rows = 12 regions × 2 folds; confirm before believing it):** with B, `bse_high` gives a within-specimen correlation of **0.60** (with `bse_low` ~0.2) and beats the constant in **18/24** rows (with `bse_low` 14/24): the expensive view brings **real image signal**, even though the absolute error goes down little (13.20 vs 14.00 pp) because the offset between specimens dominates. The **ambiguity of the random forest** (B's risk on `bse_low`) weakly predicts when the expensive view helps (Spearman +0.30) and the error (+0.24), in the right direction. Upgrading only the 12 rows with the highest ambiguity gives 13.24 pp versus 13.52 pp if they are chosen at random (and 13.20 upgrading all of them), at ≈13× instead of 25× the cost. **Small and unconfirmed difference.**

## What is NOT known
- Whether combining B + E adds up. Whether B helps with `bse_high`. Whether any texture or morphology feature reduces the drift.
- The performance on the held-out evaluation (training with 2 specimens): the internal bench does not exercise the cross-fit between specimens.

## Process errors not to repeat
- **Going over the maximum of 5 attempts** (D made 13): each extra attempt fits to the bench. Declare the exact number and stop.
- Boasting about an improvement of 0.03 pp: it is within the noise.
- Exploring with `find`/`cat` instead of reading the map in the PROMPTAZO (4b).
- Copying the bias of the task statement: 3 of 4 candidates revolved around Otsu because the prompt put it in the foreground. **In round 2, different approaches are requested.**

## Round 2: assignments (each one may READ the notes and candidates of round 1; the held-out evaluation mode remains forbidden)
Delivery folder: `borradores/<nombre>_r2/` with `candidato_<nombre>_r2.py` and `NOTAS.md`. **The bench counts your runs in `benchmark/results/intentos.log` (you cannot edit it): maximum 5 per candidate; if you go over 5, your result is not considered.**
| Name | Model | Assignment | Do not |
| --- | --- | --- | --- |
| `gpt` | GPT Astra 6.3 | **F**: take B's estimator (`borradores/mimo/candidato_mimo.py`) and combine it with shrinkage towards the mean (weight by cross-fit between training specimens); also try it on `bse_high`. | Risks based on threshold stability. |
| `mimo` | MiMo Pro | **B2**: reduce the drift between specimens (other normalisations, texture or morphology features, without anchoring to the specimen's prior); **one** change per attempt so that the improvement can be attributed. | Repeat what is in LESSONS 1 and 4. |
| `gemini` | Gemini 4 Hydrogen | **G**: an approach different from the random forest and from Otsu: a Gaussian mixture of 2–3 classes per image with a prior learned in training, or granulometry/morphology of the contrast. | Copy previous candidates. |
| `deepseek` | DeepSeek V4 Pro | **H**: **direct regression of the fraction** from the range-normalised intensity histogram (without segmenting), with strong regularisation (ridge/PLS) and cross-fit between specimens. A different family from G. | Segment with thresholds; ridge risk models. |
| `nvidia` | Nemotron 3 Ultra | **Diagnosis, not a candidate**: in which regions and views does each method fail? is there any rule that predicts when `bse_high` helps? Only with the `filas.csv` files in `benchmark/results/*_interno/` and `borradores/*/filas.csv`. Delivers `DIAGNOSTICO.md`. | More ridge risk models. |
| `fable` | Fable 5.2 (with spending OK, **after** the candidates exist) | Scientific review of B, E, F, G, H and of the decision rule: selection bias, leakage, which conclusion is defensible. Delivers `REVISION.md`. | Write a new candidate. |
Winner rule (fixed before looking): lowest mean MAE that **does not get worse versus the training mean in any specimen**; tie → the cheapest and simplest.
