# Findings of challenge 3.19, ordered by what the challenge asks for (16 Dec ~15:00)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and statuses are unchanged.

pp = percentage points of error in the carbide fraction. "Internal" = trains on 1 specimen and tests on another.

| The challenge asks for | What we have | Status |
|---|---|---|
| Measure the area fraction | Per-pixel random forest. Held-out evaluation 11.82 (constant 14.26); internal 13.96 | Done, weak |
| Confidence or reliability | Ambiguity of the random forest: it distinguishes specimens, not images | Partial |
| Accept / request a view / abstain | Request: no rule beats chance. Abstain at 50 % (expensive view): 13.2 -> 8.2 internal, by choosing the easy specimen | Partial |
| Error, cost, coverage and 5 controls | Table and plot (`reproduce.py`) at 100 % coverage | The curve by coverage is missing |
| IoU | 0.69 within a specimen, 0.59 between specimens | Done |
| Per specimen and wrong stops | Table by region; 3 of 12 within 5 pp | Done |
| Examples of a useful view and a confident error | In `submission/SUMMARY_EN.md` | Done |
| Explain what it demonstrates and what it does not | Summary in draft | The physics of the carbides is missing |

## The main problem
B predicts almost a fixed number within each test specimen (prediction dev. / truth dev. = 0.20), and the level depends
on the training specimen (e.g.: trained on 9h it answers 26-27 % for AsCast, whose truth is 33-62 %).
- **N1** (without rank normalization): it moves (1.14) but in the wrong direction; 19.06. See `PROTOCOL-NORMALIZATION.md`.
- Measured: rank normalization flattens the response. Inferred: the brightness that comes in when it is removed does not indicate quantity.
- Untested: affine fit centred on the mode (Fable's idea), frozen CDF from training (MiMo's idea), noise cleaning.

## Noise (consultation with DeepSeek, opinion)
It does not see it as the main problem. It proposes bilateral or non-local means; risk of erasing small carbides. Untested.

## To declare in the submission
- 70 recorded runs of the bench (67 internal, 3 held-out), as of 16 Dec ~18:00.
- The base method (`claude_code_r2.py`) had 10 internal runs; the maximum we had set ourselves was 5 (extra data, view and seeds).
- The held-out evaluation is not independent: development had already used the 3 specimens. n = 3.

## Council on the big prompt (opinion, 16 Dec ~15:10) and check
- Verdict in `archive/ai-council/promptazo/VEREDICTO.md`. It asks for: P5 exploratory and not a filter; pre-declaring the run that counts and the
  view; reporting effect and table by region; correcting the line about the ambiguity of the random forest.
- Checked: with a perfect doubt (risk = real error, unattainable) P5 gives p < 0.001, so the test can be passed.
- The chair received the text cut off (58 KB prompt); the reviews hardly reached it. The 5 advisers did read it in full.
- The council did not know about the finding of the almost fixed prediction.

## Round 3, DeepSeek's signal (stability under perturbation) with seeds (16 Dec ~15:30)
Original P2 p=0.009; seeds 1-3: p=0.014 / **0.573** / 0.017 (accepted 9.80 / **14.42** / 9.76 pp). It is not stable: **it is not adopted**.

## Round 3 complete (16 Dec ~15:50), verified in internal mode
**Measure** (base 13.96): gpt affine on the mode 28.95 · mimo frozen rank 18.86 · deepseek median 13.71 ·
fable 8 global histogram features 13.99 / 13.55 / 13.34 / 13.67 (spread ~0.40; correlation ~0.60) ·
nvidia local features without rank 13.19 / 12.93 / 13.06 / 12.54 (spread ~0.39; correlation 0.55).
Reading: adding rank-free information ALONGSIDE the rank information makes the prediction follow the image better (two AIs, 4
seeds each). But AsCast gets worse (16 -> 20 pp), so it does not meet the criterion of useful improvement. It is not adopted yet.
**Doubt:** gpt disagreement of views, mimo edges and fable correlation length: refuted. nvidia shape: P2 p=0.15.
deepseek perturbation: it does not withstand seeds. Gemini did not run (quota); sonnet stopped because of a disallowed command.
**Physical fact (fable, checked in the table):** Nital was taken at 0.3 µs and Vilella at 0.5 µs: etch and dwell go together.
Accepting by that fact alone (removing Nital) gives 11.73 pp, better than any image signal tested with the cheap view.

## Confirmation and tree (16 Dec ~16:35)
- The doubt of the union is NOT confirmed on 24 new images (gain +0.90, p=0.22). It does not go in as a signal.
- Tree (DeepSeek, branch B): disagreement between models does not rank the error (p=0.31). Its sentence about "inverted polarity in
  AsCast" is FALSE (carbide darker than the matrix in the 12 regions) and must not be used. MiMo: rejected by its filter.
- Conclusion for the submission: **we do not have a validated signal for knowing when to stop**; what there is, is the diagnosis of
  why (the prediction hardly varies within a specimen) and the tests that support it.

## Submission and round 4 (16 Dec ~18:00)
- Summary rewritten (`submission/SUMMARY_EN.md`, less than 2 pages; `RESUMEN_ES.md`) and predicted/actual figure (`figure_prediction.py`).
- In the held-out evaluation the spread is 0.51 (correlation +0.29); the 0.20 is from the internal tests. Do not mix them.
- Round 4 (tree) PARTIAL: DeepSeek only branch B (2 nodes); MiMo (branch A) blocked, 0 nodes; branch C not launched.
- Missing for the submission: error-cost-COVERAGE curve (the current one is only at 100 % coverage).

## Patterns with 256 px patches (16 Dec ~18:30, EXPLORATORY, uses masks; `patterns.py`)
- 192 patches (not independent). In 10 of 12 images, the dark pixels (Otsu) follow the real carbide with r 0.81-1.00
  and slope ~1; what changes is the OFFSET per image (from +0 to -19 pp). Error per patch 14.4 pp; 9.1 if the offset were known.
- AsCast_Detail_Nital (r 0.21; +51 pp): the etch leaves black grooves at the edges; Otsu separates the grooves and lumps carbide together with matrix.
  The carbide is still darker than the matrix (160 versus 198).
- Q980_0h_WC_Overview_Nital (r 0.17; -25 pp): the matrix has mottled areas as dark as the carbide; the carbide is smooth.
- Untested: removing the thin grooves before the threshold; using smoothness in addition to the grey level.
- Complete tree: see TREE.md. Total 79 recorded runs (76 internal, 3 held-out).
- Fable and MiMo on the pattern: exploratory; do not count it as a finding (real n 12 images; the 9.1 is an oracle).
  Fable: a single preregistered test of grooves+smoothness. MiMo: do not touch the method; at most an appendix.

## Physical review of the 774 images (16 Dec ~19:00, EXPLORATORY; `physics.py`, `physics_plots.py`; Otsu, NOT the random forest)
- NOTE: the 774 images are only 12 FIELDS (specimen x etch x Detail/Overview), each photographed ~64 times. effective n = 12.
- Error when counting dark pixels: BSE 10.7 · SE 28.4 · InLens 32.1 pp.
- Voltage in BSE: 5 kV 18.9 · 10 kV 12.4 · 20 kV 5.0. Paired (same field and condition): 20 kV beats 5 kV in 88 % of 86 pairs;
  10 kV in 68 % of 92 (AsCast only 50 %).
- AsCast with IoU<0.25 (26 images): Detail fields; the 10 that were looked at have black grooves around the carbide (same cause).
- Without mask, in BSE: "two tones" (Otsu's eta) goes with less error (rho -0.51; 5/6 groups). Untested against the random forest.
- Fable: the -0.82 dark-background/IoU is almost circular; do not count it. Consultations in notas/consultas/FISICA-*.md.

## Close of 16 Dec (night)
- The AIs in isolated copies (Fable 5 ideas, MiMo 8+10, DeepSeek 9): none passed, except MiMo's spread between trees (internal: 3 of 4 seeds with P5 < 0.05).
  Preregistered confirmation on 24 new images: gain -0.02 pp, p = 0.53. It is NOT confirmed. More than 45 ideas in total.
- Test with all the BSE images of the dataset (277 in total, 91–93 per held-out specimen, same 12 fields): the random forest's error does not go down with the voltage
  (5/10/20 kV: 12.1/11.5/12.7 pp); the per-specimen bias dominates (AsCast -12, Q980_0h +4, Q980_9h +15 pp). Counting dark pixels does improve with the voltage.

## Object filter (17 Dec ~01:15, O1, internal): idea born from looking at the images
Removing from the predicted mask what is thin (opening r=3) and what is small (<1000 px): internal MAE 13.96 -> 11.67 (4 seeds: -2.15 to -2.35); 3 -> 8 regions within 5 pp.
Bias of the heat-treated (Q980) ones almost disappears (9 h: +15.4 -> +7.4); AsCast worsens +2.0 to +2.3 (it underpredicts more). It does NOT pass the rule written beforehand (AsCast > +2 in the 12345).
Not evaluated in the held-out evaluation. Delivered method: B.
