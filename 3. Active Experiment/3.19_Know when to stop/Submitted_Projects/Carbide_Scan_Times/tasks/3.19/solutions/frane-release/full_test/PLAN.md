# 3.19 full HCCI test: plan. Saved 17 Dec 2026, before any model was run on an unused image.

## Known before writing (not blind to these)
- All 12 known-region results, REPORT.md of swarm319, metadata, file checks, 150 px thumbnails of all images (used only for frame, border and alignment checks; S7 was computed for the 48 known images only).
- Retraining reproduced all 576 known numbers exactly (max difference 0.0 pp): 1.68 pp, 10/12 accepted, 0 wrong; always low 2.40; always high 1.62.
- S7 recomputed from real images: the 12 old values are close to the JPEG ones (AUC still 1.00 for the old > 3 pp errors).

## What this data can and cannot show
From the files: 774 image/mask pairs, exactly 12 distinct masks, one per region, one frame size per region; all BSE images match their own region best. So there are NO new regions, specimens or alloys. The test is about **other imaging conditions of the same 12 regions** (4 microscopes, 5/10/20 kV, other detectors). 48 known = Helios NanoLab, 10 kV, BSE and SE.
The number of independent samples is 12 regions (3 states, probably about 8 fields), never the number of images. All intervals resample whole regions (10 000 times).

## Networks and rule (frozen)
Each image is read by the four networks trained on the other two states, so its region was never in their training. Same crop, zooms, code. No retraining, no tuning, no rescaling (frames are registered to one scale per region).
Answer = mean of the four hard carbide shares. S0 = model + zoom disagreement. Predicted error = a + b*S0 with a, b of the original policy.json at full precision (AsCast 0.61/2.72, Q980_0h_WC 1.38/0.58, Q980_9h_AC 1.19/0.21).
Unit = region x microscope x kV with one low and one high BSE image. Quick image first; predicted error > 5 pp -> take the slow one; still > 5 -> give up; else accept. Wrong accept = accepted and more than 5 pp off.
**Primary set: all such units that were not used before (124 in the metadata).** Exclusions: none needed (largest empty border in any crop 4.2 %, limit was 10 %). Units without a low+high BSE pair cannot be played through; their images count only in image-level tables.
Cost = dwell time x 1024^2 pixels (million us), slow image adds to quick image, as before.

## Compared
1. current rule; 2. always quick; 3. always slow; 4. random at equal cost: same number of slow images and of give-ups, chosen at random among all units (exact expectation; 20 000 draws for "how often does random do as well"); 4b. same numbers within each state; 5. rule + familiarity, version F (pre-planned): risk = larger of S0 risk and S7 risk, S7 line fitted on the old training regions only; 6. version C: additionally S7 > fixed level counts as "over 5 pp". Level = midpoint between good and bad old low images, tested region left out (about 1.18). Version C uses old images of the same steel state, so it is slightly favoured.
Each reported with: mean error in pp over accepted units (pooled, and averaged over states as in the old table), coverage, wrong accepts, cost, error if nothing were refused.
Region-honest chance test: exchange the whole decision pattern between regions (microscope x kV kept), 20 000 times: how often is accepted error at least as low?

## Q1: does the rule hold? YES only if all of
a. wrong accepts <= 5 % of accepted units and upper 95 % limit <= 10 %;
b. coverage >= 70 %;
c. accepted error lower than equal-cost random, 95 % interval of the difference below 0, and region-exchange p <= 0.05.
Reported in addition: the same against random within states (4b). If (c) holds but this does not, the rule mainly recognises the as-cast state, not difficult images.
Anything less is reported as "not shown" or "fails", naming the part.

## Q2: does familiarity (S7) warn?
S7 as in swarm319/PLAN.md line 21: 10/25/75/90 % grey quantiles after median/IQR scaling + 4 log band energies, 150 px thumbnail, distance to nearest training region after z-scoring on the training regions (two training states, known images of the same detector and dwell class).
Primary: AUC of raw S7 for "error > 3 pp" on the unused quick BSE images. WARNS if AUC >= 0.70, 95 % lower limit > 0.5 and region-exchange p <= 0.05. BETTER THAN the current signal if the interval of AUC(S7) - AUC(S0 risk) is above 0.
Not independent of the old finding: the three old bad regions are in this set again and may simply be bad and unfamiliar again. So also declared: AUC without those three regions, and within-region AUC. If these are near 0.5, the result is worded as "recognises the same few regions", not as a working warning.
Useful in the rule if F or C has fewer wrong accepts or lower accepted error than the current rule AND still beats random at its own cost and coverage.
Secondary: threshold 5 pp, slow images, within-region AUC (does it find the bad imaging conditions of one region?), per state.

## Q3: are the reference masks systematically too wide?
On high-dwell BSE images (all microscopes and kV): mean grey against distance from the mask outline; place where it is halfway between carbide and matrix. Plateaus fixed now: 6-15 px (overview), 20-50 px (detail). edge.py recovers known widths in made-up images; bias up to +0.6 pp at strong blur. One value per region = median over its images.
SYSTEMATICALLY TOO WIDE if >= 10 of 12 regions are positive, interval of the mean excess area above 0 and mean excess >= 1 pp. The two Q980_9h_AC overviews are also reported alone (claim from the old report: about 4-5 pp too wide). Also shown: reference, network and Otsu share. No mask is changed and nothing is rescored.

## Secondary (exploratory, labelled so)
SE and InLens played the same way with the same a, b (networks never saw InLens; S7 uses the SE training images for it); tables by microscope, kV, scale, etchant, state; leave one region out for Q1c and Q2.
The test kernel first has to reproduce the 48 known images (<= 0.2 pp per network), otherwise stop.
Many secondary numbers: none of them can turn a failed primary answer into a success.

Code fixed together with this plan: analyse.py, fam.py, edge.py, test/run.py (checked on made-up results only). Hashes in PLAN.sha1.
