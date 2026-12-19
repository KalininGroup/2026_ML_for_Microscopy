# Notes

Running log of results: key numbers, figure, conclusion.

## 2026-12-14: data loading and quality check

Scripts: `src/load.py` (arrays in `data/processed/`), `src/quicklook.py` (figures and numbers below).

**Loading.** CC 81, DD 80 and HH 39 frames. File names, bias and time match the official metadata table exactly. Images are stored as [slow y, fast x]; the official GIFs show the transpose. CC and DD have identical scan offsets, and DD starts about two minutes after CC ends, so they are one continuous history of the same area.

**DD lock-in change.** PhaseOffset changes from 90 to -90 deg between frames 56 and 57 (-15.5 to -16.5 V). In the raw phase, 87% of pixels jump by more than 90 deg in that single step. This is an instrument setting, not switching, and must be corrected. `data/processed/` keeps the phase as recorded.

**Phase histograms** (`check_phase_histograms.png`). Two lobes about 180 deg apart: near -43 and 137 deg in CC and DD, near 37 and 217 deg in HH. HH is cleanly bimodal in all frames checked. In CC and DD the lobes smear out where the amplitude passes through zero (for example DD frame 37, +3.5 V), so a phase threshold is unreliable there.

**Phase reversal is not always switching** (`check_signed_response.png`). On the DD return branch the phase reverses at about +4.4 V, before the bias changes sign. Between +9.5 and -5.5 V the mean signed response is linear in bias: -2.84 pm/V, R2 = 0.994; per-pixel slopes are -3.4 to -2.3 pm/V (5th to 95th percentile). The reversal is the zero crossing of this line, over nearly the whole image. A bias-dependent background, probably electrostatic, is the likely cause but is not proven. The response is not linear over the full sweep.

**Topography changes.** The twin pattern itself evolves with bias: the cross-hatched twins at the top left of CC disappear, and the lower-left grain in DD restructures between -8.5 and -10.5 V. In HH the band-passed height rms grows from 1.1 to 3.5 nm.

**Drift** (`check_drift.png`). Cumulative drift is about 30 nm (2 pixels) in CC, 45 nm (3 pixels) in DD and 100 nm (5 pixels) in HH. Between consecutive frames it is usually below 0.2 pixel. DD has jumps of about 2 pixels near frames 46-47 and 49-51; real topography changes there may bias the estimate. DD frame 47 also has a band of raised amplitude along the fast axis, which suggests a change in tip contact.

## 2026-12-14: HH switching bias map

Scripts: `src/register.py`, `src/switching.py`. Figures: `hh_switching_map.png`, `hh_switching_curves.png`.

**Method.** Frames are aligned by topography (chained and 5-frame drift agree within 0.1 pixel). The state of a pixel is the sign of its signed response, smoothed by 1 pixel. Each pixel is fitted with a single switching step and kept if at least 90% of frames agree.

**Areas.** "Favored" is the polarization sign that grows under positive tip bias, "unfavored" the opposite; whether favored means up or down is not established. Favored from the first frame 66.1%, switched 22.6%, never switched up to 11.5 V 8.6%, switched in the opposite direction 0.9%, unclear 1.8%. The switching bias has median 5.5 V and 10th to 90th percentile 3.5 to 9.0 V.

**Where.** In the large central grain the front moves broadly from left to right, and the areas left unswitched lie next to the grain boundary on its right side. This is a visual observation; the next two sections test it. The opposite switching is also concentrated at that boundary, where narrow favored stripes disappear.

**Switching is not set by bias alone.** 37% of the switched area switches in frames whose bias does not exceed the earlier maximum, and 25% at a strictly lower bias. Switching therefore also depends on time or on the number of scans; these data cannot separate the two. The map gives the bias at which a pixel switched in this bias history, not a material constant.

**Checks.** With smoothing 0 to 2 pixels and agreement 0.85 to 0.95, the switched area is 20 to 24%, the median stays 5.5 V, and at least 93% of shared pixels stay within 0.5 V. In areas that never change state, the response changes by -0.33 pm/V (favored) and -0.04 pm/V (unfavored) and does not cross zero, so the phase reversal problem of CC and DD does not affect this map.

**Topography, first and last frame** (top row of `hh_switching_map.png`). Grain boundaries stay in place. The central grain rises by more than 30 nm at its upper right, next to the boundary, while the neighbouring grain there drops. Each scan line was flattened (first order) when recorded, so the step across the boundary is reliable but the absolute change on each side is not.

## 2026-12-14: HH grain boundaries

Script: `src/boundaries.py`. Figure: `hh_boundaries_check.png`. Waypoints are read by eye from topography, then a least-cost path follows the edge.

**Classes.** Lines 1-7 are clear boundaries. Lines 8 and 10 are probable boundaries with insufficient evidence: the course of 8 is uncertain, and only 0.24 um of 10 is in view. Lines 9, 11 and 12 are more likely edges of twin regions inside a grain. Without line 9, lines 4, 5 and 6 meet at 127, 119 and 114 deg, as expected for a triple junction; line 9 is also nearly parallel to nearby twins. The upper edge of 12 and the lower edge of 11 run parallel to the surrounding stripes; the evidence for 11 is weaker. EBSD would be needed to settle this.

## 2026-12-14: HH switching and microstructure

Script: `src/microstructure_stats.py`. Figure: `hh_microstructure_stats.png`. Only pixels that start unfavored are used (31% of the image). The 27% of them that never switched are kept as "above 11.5 V" and plotted at 12 V.

**Switching is growth from existing domains.** 98.9% of the newly switched area is connected to area that was already favored one frame earlier; the same patches placed at random in the unswitched area give 15%. 96% of newly switched pixels lie within 0.1 um of favored area, against 31% for random unswitched pixels. Nuclei that form and merge within one frame, or lie below the surface, cannot be excluded.

**Distance to the first-frame wall.** Switching bias rises with distance from the domain walls of the first frame: rank correlation +0.46 (1 um block interval +0.32 to +0.58). The sign is the same in the central (+0.55), bottom (+0.51) and right (+0.20, weak, interval reaches 0) grains. This is expected for growth and is not an independent result.

**No demonstrated grain boundary effect.** Rank correlation with distance to lines 1-7 is -0.26, but randomly displaced lines give -0.41 to +0.44 (p = 0.26). The sign differs between grains (central -0.52, right +0.15, bottom +0.32) and changes to +0.18 if lines 9, 11 and 12 are counted. With few grains in view, this does not show that boundaries have no effect.

**Front direction is not settled.** In the central grain the share of front motion within 30 deg of the stripes goes from 0.31 to 0.45 as the smoothing goes from 2 to 8 pixels (random 0.33). In the right grain it is 0.11 to 0.15, so there the front moves mainly across the stripes, but this rests on one or two stripes. The earlier visual statement that the front runs along the stripes is withdrawn.

**Height.** Relative to unswitched neighbours in the same grain, the height step per frame rises around the switching frame by 0.32 +- 0.10 nm (central), 0.17 +- 0.03 nm (right) and 0.27 +- 0.08 nm (bottom), between three frames before and one frame after. It is positive in 29 of 34, 28 of 32 and 16 of 19 frames. A pure 180 deg reversal changes no spontaneous strain, so this suggests that part of the switching is ferroelastic (non-180 deg). Scan-line flattening, bias-dependent tip force and slow relaxation could also contribute.

## 2026-12-14: CC, frames 0-10 (0 to +5 V), as an independent test

Scripts: `src/boundaries.py` (CC lines), `src/microstructure_stats.py`. Figures: `cc_boundaries_check.png`, `cc_microstructure_stats.png`. CC is another area, measured on another day. Only frames 0-10 are used: there both polarization signs are seen, and areas that never change keep the sign of their response (-11 to -10 pm and +11 to +16 pm). Later frames of the sweep are dominated by the background. In CC the favored sign is positive signed response; it is chosen in both series as the sign whose area grows under positive bias.

**Boundaries.** One triple junction: lines 1 and 2 are clear; line 3 can be followed only about 0.7 um from the junction (likely). Lines 1 and 2 close off the lower-left grain; the rest of the image is one region for the statistics.

**Areas.** Favored from start 20.8%, switched 31.8%, never switched up to 5 V 45.1%, unclear 1.4%, switched back 1.0%.

**Growth is reproduced.** 98.1% of the newly switched area is connected to favored area of the frame before (random placement 32.6%); 92% of newly switched pixels lie within 0.1 um of favored area (random 29%). The switching bias rises with distance from the first-frame walls (rank correlation +0.48, block interval +0.28 to +0.63).

**A grain without favored domains does not switch.** The lower-left grain is 0.6% favored at the start and 98.4% never switched up to 5 V. Over the rest of the first sweep its favored share stays at 1% up to +9 V (2% at +10 V, where the background starts to dominate), while the rest of the image goes from 26% to 89%. This fits switching by growth of existing domains with walls that do not cross the boundary. It is one grain; a higher local switching bias of that grain (for example from its orientation) would also explain it.

**Grain boundaries and front direction.** As in HH, no boundary effect is shown (rank correlation -0.36, displaced lines -0.43 to +0.55, p = 0.22), and the front-to-stripe result depends on the smoothing (0.31 to 0.65 within 30 deg).

**Height.** Relative to unswitched neighbours the height step rises by 0.10 +- 0.02 nm per frame around switching (positive in 6 of 6 frames); smaller than in HH, at lower bias.

## 2026-12-14: TDGL model, first version

Code: `solver/tdgl.c` (own C solver, explicit Euler, five-point Laplacian), `solver/test_tdgl.py`, `src/tdgl_run.py`, `src/model.py`. Figures: `model_maps.png`, `model_curves.png`. Parameters in `data/processed/model_params.npz`.

**Solver checks** (`solver/test_tdgl.py`). Flat wall velocity 97-98% of the continuum result 3 xi L E / sqrt 2 (E = 0.005 to 0.05); a uniform state switches between E = 0.37 and 0.40 (theory 0.385), and at twice the well depth between 0.74 and 0.80 (theory 0.770); a wall stops at a boundary band and the grain behind it stays unswitched.

**Model.** dp/dt = L [alpha a(x) (p - p^3) + kappa lap p + beta V(t)], first measured frame as the start, clear boundaries as 3-pixel bands that cut the gradient coupling. Wall width 29 nm, 50 time units per frame (dwell time per pixel is similar in HH and CC, about 1.3 and 1.1 ms). Fitted on the HH area curve of frames 1-19 only; sets that do not keep 95% of the first frame are excluded.

**Random field rejected.** With a random field h(x) instead of a(x), the best fit had an amplitude (0.5) above the coercive field (0.385): it switched pixels everywhere in the first frame (CC lower-left grain 0.6% favored measured, 30% in the model), and the pixel scores were at chance (balanced accuracy 0.50, rank correlation 0.04). A random field also gives each place a preferred sign, which the growth result does not support.

**Result with well-depth disorder** (best: with boundaries beta 0.01 per V, sigma 0.6, ell 20 nm; without boundaries 0.015, 0.8, 20 nm; ell at the edge of the grid). Rank correlation between model and measured switching frame, mean of 5 disorder seeds (range):

| | HH | CC (same parameters) |
|---|---|---|
| TDGL with boundaries | +0.29 (+0.22 to +0.36) | +0.32 (+0.27 to +0.38) |
| TDGL without boundaries | +0.17 (+0.10 to +0.23) | +0.30 (+0.28 to +0.33) |
| distance within grain (measured area per frame) | +0.39 | +0.47 |
| straight distance (measured area per frame) | +0.38 | +0.45 |

**Failures.** (1) HH frames 20-38: the model switches every grain completely (area to 1.00), the measurement levels off at 0.90; the unswitched area next to boundary 2 is not reproduced. (2) CC: with the HH parameters the model is too slow (favored 0.24 at 5 V against 0.53 measured), so beta or the pinning does not carry over between the two measurements. (3) In CC much of the switched area at the top grows in from outside the image, which the model cannot know. The model does keep the CC lower-left grain unswitched with boundaries (0.00) and lets it start to switch without them (0.03 to 0.07).

## 2026-12-14: TDGL model, fit on all HH frames (option A)

Run on OSC cardinal (job 17966355, 12 min, 96 cores); figures drawn locally from the saved results (`model.py --fit all --plot-only`). Figures: `model_maps_all.png`, `model_curves_all.png`. Question: can pinning alone make switching stop at about 90%? Fit on the HH area of all frames, wider grid (beta 0.005-0.04 per V, sigma 0.2-1.2, ell 20-160 nm).

**Answer: no.** Best fits: with boundaries beta 0.015, sigma 1.0, ell 40 nm; without 0.0075, 0.6, 20 nm. Both still reach 0.985 favored at frame 38 against 0.903 measured (area rms 0.033 and 0.025 over the fitted frames). Per grain at the last frame, measured vs model with boundaries: central 0.92 vs 0.91, bottom 1.00 vs 1.00, right 0.69 vs 1.00. The misfit is one grain: the right grain stops switching while the bias keeps rising, and pinning with the same parameters everywhere cannot do that.

**Pixel tests get worse.** Rank correlation of switching frame: HH +0.21 with and without boundaries (first version +0.29 / +0.17); CC +0.31 with, +0.28 without. The unswitched area appears in the wrong place (lower part of the central grain instead of the right grain).

**Kept.** The model switches 28% of its switched area at a bias not above the earlier maximum (measured 37%) without any term added for it: finite wall velocity in the pinning landscape is enough. New area is always connected to old area (1.000), as measured. The CC lower-left grain stays unswitched only with boundaries.

## 2026-12-15: TDGL with a field factor per grain (B')

Code: `src/model_grain.py`; solver now takes a field factor m(x) (`solver/tdgl.c`, check added to `solver/test_tdgl.py`: a half with m = 0.5 below the coercive field does not switch). Run on cardinal (job 17969802, 28 min, 96 cores; a short SMOKE=1 job checked every code path first). Figures drawn locally: `model_grain_curves.png`, `model_grain_maps.png`.

**Model.** Drive m_g beta V(t): the tip field is normal to the surface and each grain's polar axis has its own tilt, so only a share m_g drives switching (as the Schmid factor in a martensite grain). m_central = 1 sets the scale; the top grain is favored from the start and keeps m = 1; m_right and m_bottom are fitted on the area curve of each grain (pixel-weighted rms), never on the pixel maps. With boundaries the grains do not interact, so one scan over beta gives every grain's curve; a combined run reproduces the scan exactly (difference 0). Same 95% first-frame rule as fit A (whole image). m_g is a fitted quantity: there is no orientation measurement to check it.

**Fit on all frames.** Uniform field (same table, one beta for all grains): sigma 0.2, ell 40 nm, beta 0.0025 per V, weighted rms 0.074 (beta and sigma at the low edge of the grid). Field per grain: sigma 1.2 (top edge of the grid), ell 40 nm, beta 0.025 per V, m_right 0.36, m_bottom 0.70, rms 0.042. Each m is well located for the chosen sigma, ell (rms rises on both sides). No boundaries, m per grain (separate grid of 480 runs): sigma 0.4, ell 20, beta 0.005, m_right 0.7, m_bottom 1.0, rms 0.049.

**Pixel tests (not fitted), HH, 5 seeds.**

| | balanced accuracy | rank corr. of frame | last frame central / right / bottom |
|---|---|---|---|
| measured | | | 0.92 / 0.69 / 1.00 |
| uniform field, boundaries | 0.54 | +0.40 (+0.30 to +0.54) | 0.91 / 0.93 / 1.00 |
| per grain, boundaries | 0.70 | +0.52 (+0.42 to +0.61) | 0.99 / 0.67 / 0.99 |
| per grain, no boundaries | 0.65 | +0.50 (+0.42 to +0.59) | 1.00 / 0.79 / 1.00 |
| distance in grain (measured area per frame) | 0.57 | +0.39 | |

The per-grain model is the first model above the distance baseline, and it puts the unswitched area in the right grain, where it is measured. Boundaries add little once m_g is in (seed ranges overlap).

**Limits.** (1) m depends on the frames used: a fit on frames 1-19 gives m_right 0.23, m_bottom 0.57 (sigma 0.8); the order right < bottom < central is the same. Hold-out rms on frames 20-38: right 0.081 (uniform 0.133), central 0.103 (uniform 0.071). (2) Central grain overshoots: 0.97 from frame 21 against 0.87-0.92 measured; the unswitched patches in the measured central grain are not reproduced. (3) Time effect lost: switched at a bias not above the earlier maximum 0.16 (measured 0.37, uniform 0.51). (4) CC with the HH beta, sigma, ell and m = 1: area 0.43 at 5 V (measured 0.53), rank corr. +0.28 (baseline +0.47); with the no-boundary parameters CC does not switch at all (0.18).

**Check: do the less certain lines isolate the unswitched patches of the central grain? No (no simulation needed).** Lines 8 and 10 do not touch the central grain (it keeps all 95505 pixels); they split the bottom grain (38056 + 6859 px) and the top grain. Lines 9, 11, 12 (twin-region edges): 11 and 12 lie inside the central grain but only cut off two small pieces (2971 and 1164 px) that are favored from the start; all 5621 never-switched central pixels stay in the main piece. The unswitched patches inside the central grain are therefore not explained by any line we drew.

## 2026-12-15: Can machine learning on the first frame predict switching better? (`src/predict_ml.py`)

Question: does frame 0 (before any switching) hold information on where and when a pixel switches beyond what the TDGL model uses? If yes, it would be the place to put measured disorder into a(x). Gradient-boosted trees (xgboost) predict the switching frame of each clear, initially unfavored HH pixel from frame-0 quantities: geometry (distances to the favored area and to a boundary, grain, favored fraction around the pixel), topography (high-passed height, slope, curvature), PFM response, and stripe texture (structure tensor of the favored domains). Spatial block cross-validation, 5 folds; score = rank correlation in each test fold, mean (range). Runs locally in 35 s.

| | 2 um blocks, 0.3 um buffer | 3.3 um blocks, 1 um buffer |
|---|---|---|
| distance in grain (no training) | 0.36 | 0.50 |
| TDGL field per grain (no pixel training) | 0.43 | 0.55 |
| trees: coordinates only | 0.39 | 0.11 |
| trees: geometry | 0.52 | 0.50 |
| trees: geometry + texture | 0.65 | 0.54 |
| trees: geometry + smooth random fields (3 seeds) | 0.49-0.53 | 0.50-0.53 |
| trees: all inputs | 0.68 | 0.50 |

**Answer: no robust gain.** With 2 um blocks the coordinates alone beat the distance baseline, so this split lets a model interpolate in space; the high correlations there (up to 0.78 over all pixels together) are not evidence. With the strict split, trees using all frame-0 inputs (0.50) do not beat the TDGL model with per-grain field (0.55, five fitted parameters, no pixel training). Topography and PFM amplitude never add more than the random-field control. Stripe texture adds 0.13 with the lenient split (more than the random fields) but only 0.04 with the strict one, inside the random-field range: a hint, not a result. The correlation over all pixels together mixes the folds' levels (coordinates only: 0.56 over all pixels, 0.11 fold mean), so fold means are the score to quote. Step 2 (a(x) from a measured map) is therefore not justified by these data.

## Wall displacement per frame: is it a creep law?

Script: `src/creep.py` (3 s, no simulation). Figure: `hh_wall_displacement.png`. Question: does v = v0 exp[-(V0/V)^mu] describe the HH wall motion, and what is mu?

**Method.** Displacement per frame = newly switched area / length of mobile wall before the frame (same grain, clear pixels). Switching frames come from the single-step fit, so flicker does not count. Values are 5 to 20 nm per frame, an average over 27 to 103 um of wall; this is at or below one pixel (19.6 nm), so it is a mean rate, not a resolved front position.

**Bias alone does not set the speed; mu cannot be given.** Over all frames ln d falls with bias (correlation -0.49). A law in bias only does not beat a constant (left-out rms 0.449 for both). Adding the displacement so far lowers it to 0.278, but mu then sits at the lower grid edge (0.1), while log frame as the history term gives 2.8. The exponent depends on how history is written, so none is reported.

**History.** At the same bias, the last visit is at a median 0.53 of the speed of the first (13 bias values, range 0.35 to 1.21; 0.50 to 0.59 with other smoothing and agreement settings). From one frame to the next the speed still follows the bias step (correlation +0.47, about 30% per V). Reading: easy wall segments move first, the remaining ones are held more strongly.

**Walls keep moving below the earlier maximum bias.** Frames 22-31 with bias 0.5 to 1.5 V below the earlier maximum: 7.9 nm per frame (5.9 to 12.5); switching in the opposite direction, used as noise floor, 0.04. TDGL with a field per grain: 3.1, and nearly 0 (0.1 to 0.7) in frames 25, 26, 30. The model has pinning but no thermal activation, so its walls stop when the bias drops. This is where its missing time effect (0.16 against 0.37) comes from. Thermally activated motion was the first guess (tested below, not supported by the fit): repeated scanning by the tip would look the same.

**Grains: no independent support for m_g.** In frames 1-19 the mean speed is 22.6 (central), 8.9 (bottom), 4.5 (right) nm per frame, the same order as m_g (1, 0.70, 0.36). One law in m_g V fits better than one in V (rms of ln d 0.47 against 0.85), but a separate speed prefactor per grain does at least as well (0.40). Speeds and area curves are also the same data. The test cannot tell a different driving field from a different mobility.

## 2026-12-16: Does thermal noise explain the motion after the bias decreases? No.

Code: `src/thermal.py`; `solver/tdgl.c` now takes a noise strength theta (theta = 0 gives the stored result exactly; noise variance within 1% of the Boltzmann average; a pinned wall creeps at theta = 0.1). Run on cardinal (job 17999740, 95 min, 96 cores, 1620 runs). Rules were fixed before the scan: sigma, ell, beta, m_right, m_bottom and theta are chosen on the grain areas of HH frames 1-19; later frames are the test.

| chosen on frames 1-19 | rms 1-19 | rms 20-38 | wall, frames 22-31 (nm/frame), seeds | rank corr., seeds |
|---|---|---|---|---|
| measured | | | 7.9 | |
| theta = 0 | 0.0177 | 0.0742 | 7.6 (0.9 to 16.6) | +0.596 (+0.545 to +0.671) |
| theta = 0.1 (selected) | 0.0167 | 0.0681 | 16.4 (8.7 to 24.7) | +0.560 (+0.495 to +0.650) |

**Answer.** The area of frames 1-19 hardly separates the theta values (rms 0.0167 to 0.0208), and the selected one moves the walls further from the measurement. Peaks in frames 1-21 stay at 38 to 67 nm/frame for every theta (measured 20). With a fit on all frames theta = 0 is best (rms 1-19 0.028, 20-38 0.022). Noise alone, with the same law for the rest, is not enough; this does not rule out thermal activation in the material.

**A hand-picked set that looks right is not a result.** sigma 1.2, ell 40, theta 0.2, half the field: 8.7 nm/frame in the dropped frames and a peak of 20, but the grain areas are then far off (rms 0.097 in frames 1-19). It gets the speed by switching too little.

**Seeds.** The model shown on the slides (fit on all frames, no noise) gives 3.1 nm/frame with seed 0 and 0.6 to 4.1 (mean 2.4) with five disorder seeds, always below 7.9. The theta = 0 set fitted on frames 1-19 scatters much more, because little wall is left in the central grain.
