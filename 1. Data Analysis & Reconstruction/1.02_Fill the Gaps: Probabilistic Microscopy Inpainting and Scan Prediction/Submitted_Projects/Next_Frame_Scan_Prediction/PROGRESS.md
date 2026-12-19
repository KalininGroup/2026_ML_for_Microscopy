# PROGRESS

Decision log kept by the AI coding agent (Claude Code) while it worked, with the reason for each choice. See "How this project was made" in the README.

## Status
- [x] Phase 0: setup, inventory, split (`logs/check_setup.log`, `logs/inventory.log`, `logs/dups.log`, `logs/make_split.log`)
- [x] Phase 1: baselines (`results/baselines.csv`, `logs/bench.log`)
- [x] Phase 2: models in `models/final.json` (`logs/train_*.log`)
- [x] Phase 3: calibration and test metrics (`results/model_final.csv`, `logs/uncertainty.log`, `logs/tables.log`)
- [x] Phase 4: budget study (`results/budget.csv`, `results/min_budget.csv`, `logs/budget.log`)
- [x] Phase 5: next-frame lines (`results/next_frame_test.csv`, `logs/next_frame_test.log`)
- [x] Phase 6: plausibility (`results/plausibility.csv`, `logs/plausibility.log`, `logs/stem_noise.log`). Periodic constraint tested on 17 Dec, not kept (see below).
- [x] Phase 7: held-out dataset E_2022 (in `results/model_final.csv`)
- [x] Phase 8: README, REPORT, SLIDES_OUTLINE, demo, figures
- Possible next: larger training masks, generative SICM samples, calibration fitted on several scenes.

## Environment
Apple M4, 16 GB, MPS. `.venv` (Python 3.12, uv). Official scripts copied UNMODIFIED into `starter_kit/`.

## Data facts
- Zenodo 24306933 `Images.zip` (44 MB, md5 verified): 590 images, all SICM-type topography. 7 time-lapse scenes (2020, 16-bit, ~8 min 20 s/frame) + 46 neuron images of 2022 (8-bit RGB with identical channels, other campaign).
- No STEM in the record. STEM used here: 50-frame HAADF-STEM video of Si-doped graphene shipped in the same GitHub repo (challenge 2.2).
- Consecutive frames correlate at ~0.99, so the split is BY SCENE (`data/split.csv`).

## Decisions (and why)
1. Split: train = S1_0604, S3_0609, S6_dense, S7_NN; val = S2_0605; test = S4_0616 + S5_NNN; held-out dataset = E_2022. Cross-scene thumbnails correlate <= 0.84 (smooth blobs), no duplicated scene found (`logs/dups.log`).
2. Excluded 7 frames: >5 % exactly repeated rows (aborted scans), one hand-edited copy, one exact duplicate (listed in `logs/make_split.log`).
3. STEM has a single sample: disjoint fields of view (left = train/val, right = test). This is NOT a test on another material.
4. Evaluation uses evenly spaced frames (12 per test scene, all of E_2022, 6 per STEM quadrant); neighbours are near-duplicates, so std over images is not an independent-sample std.
5. No data downloaded beyond the challenge record and repo. Did not use the 1.27 scoring server (other challenge; would upload our predictions to an outside service).
6. Fourier baseline threshold tuned on validation only (floor=2 is best for STEM).
7. Network = residual on the biharmonic fill, since biharmonic is the best SICM baseline; normalisation uses measured pixels only.
8. Loss v1 (beta-NLL) was stopped early: +0.15 dB over biharmonic on val at 7.6 min, vs +0.49 dB for v2 (per-image log-MSE + SSIM + NLL on the detached mean) (`logs/train_shared_v1_stopped.log`, `logs/train_shared_v2.log`).
9. Per-modality models chosen over the shared one, on validation: SICM 37.35 (40 min) vs 37.18 dB (32 min shared); STEM-only also better. Training budgets are not equal, so this is a practical choice, not a clean ablation.
10. STEM is close to noise-limited: even the smoothed mean of the neighbouring true frames gives only 22.9 dB on test masks (`logs/stem_noise.log`).
11. Next-frame rule frozen on validation sequence S2 only: density = (row mean of predicted variance)^0.5 + floor, no motion term (w=1,0,0.5). Alternatives were within ~0.3 dB (`logs/next_frame_tune*.log`, `results/next_frame_choice.json`). Fair metric = whole frame at equal budget, since the missing pixels differ between strategies.
12. First full test evaluation ("run 1": `results/model_final_run1.csv`, `logs/uncertainty_run1.log`): SICM and held-out better than all baselines; STEM test WORSE than Telea because of the bright Si cluster quadrant (STEM_RT), never seen in training. The clean-lattice quadrant (STEM_RB) is better than all baselines.
13. POST-HOC fix for STEM: simulated bright clusters in training + validation (`contaminate` in `src/core.py`), model stem_v3. Designed after seeing run 1, so its STEM score is NOT a blind test result. Both runs are kept and reported.
14. Calibration changed from "scale" to "scale + floor", both fitted on validation; raw coverage is also reported. Also post-hoc (run 1 showed 82 % instead of 90 % on test).
15. Next-frame run 1 was misleading: row 0 has an instrumental offset and the gain at 30 % on S4 (+4.1 dB) came mostly from measuring that row. Protocol fixed: all strategies measure first and last row; interior metrics added. Old run kept as `results/next_frame_run1_border_artefact.csv`.
16. Budget study rerun with regular lines that keep row 0 (tool offset n//2): the default always drops row 0, whose offset dominated the PSNR. Old run: `results/budget_run1_row0_dropped.csv`.
17. No further model tuning after the final test evaluation, to avoid fitting the test set.
18. Training banks (`data/bank_*.npy`, about 10 GB) deleted at the end because the disk was 97 % full. They are rebuilt by the README commands.

## Recalibration from one full scan (16 Dec, asked by Jason after the final test)
Protocol written BEFORE running it (`src/recalibrate.py`). Added after the final evaluation, so it is an extra experiment, not part of the blind test.
- Data: the 43 held-out 2022 images, 17 official mask settings each. The networks and the reconstructions do not change.
- One image plays the "full scan": the same recipe as before (scale + floor, 90 % quantile) is fitted on it. Coverage is measured on the other images only.
- All 43 choices of that image are run. Headline = mean and spread over the 43 choices; no choice is selected. Images that look like the calibration image (correlation > 0.9) are left out of its test set.
- Compared with: the raw network (no calibration) and the current calibration (fitted on S2). Also reported: NLL, interval width, per-image spread, and 3 or 5 calibration images.
- Secondary: refit the scale only, keep the S2 floor.
- RESULT (`results/recalibration.csv`, `logs/recalibrate.log`): coverage 81.8 % -> 87.4 +- 6.3 % with one scan (73.7 to 97.8 %), 89.1 +- 3.5 % with three. The raw network is at 90.4 % with a better NLL (2.5 against 4.7). Recalibration from one scan is therefore NOT recommended; the slide that said "recalibrate first" was corrected.

## Periodic constraint for STEM (17 Dec, asked by Jason)
Protocol written BEFORE any training. The challenge asks for "structural and periodic constraints" on STEM; so far only the Fourier baseline has one, and the network damps the lattice peaks by about 30 %.
- **Lattice input**: a fifth input channel. It is the periodic part of the image (graphene ring, period 11 to 16 px, and its second-order ring), estimated by iterative Fourier filtering from MEASURED pixels only.
- **Lattice loss**: penalises the gap between predicted and true energy of the lattice peaks inside the holes.
- **Two runs**, same images, masks and seed as `stem_v3` (bank seed 55, training seed 7, 28 min each): `stem_v4a` = lattice input only; `stem_v4b` = lattice input + lattice loss (weight 0.05). No other run is planned.
- **Choice on validation only** (region STEM_LB, 8 frames x 17 masks, once as is and once with simulated clusters). A candidate is eligible if, on both versions, its PSNR is no more than 0.05 dB and its SSIM no more than 0.001 below `stem_v3`. It must also either bring the lattice amplitude ratio at least 0.05 closer to 1, or gain at least 0.05 dB on both versions. If both candidates qualify, the one with the amplitude ratio closest to 1 wins. If none qualifies, `stem_v3` stays.
- **Test**: run once, after the choice, for the report. The STEM test region has already been looked at, so this is NOT a blind score. The result is reported whatever it is, and it does not change the choice.
- Checks on validation before training (`logs/lattice_check.log`, `logs/lattice_check2.log`): hidden pixels cannot leak into the lattice input. `stem_v3` already knows the lattice better than the Fourier estimate (correlation 0.40 against 0.28 with the neighbouring frames; best mix 0.42). Little gain is expected from the input alone. Protocol unchanged.
- RESULT, validation (`logs/stem_choice_val.log`): lattice amplitude ratio 0.67 (`stem_v3`), 0.72 (`stem_v4a`), 1.10 (`stem_v4b`). PSNR against `stem_v3`: -0.02 dB (v4a), -0.08 and -0.09 dB (v4b). Neither is eligible (v4a: SSIM -0.0012 on simulated clusters, amplitude gain 0.048 < 0.05). **`stem_v3` stays.**
- RESULT, single test pass (`logs/stem_choice_test.log`, not blind): 23.68 / 23.68 / 23.57 dB, amplitude 0.69 / 0.75 / 1.06. It does not change the choice. `stem_v4b` is kept in `models/` as an option when the amplitude matters most.
- The runs last the same time, not the same number of iterations (8198, 11407, 8210), so the comparison between networks is not perfectly equal.
- Incident: macOS had moved 11,000 files of `.venv`, the data and `stem_v3.pt` to iCloud, so the first comparison crashed on a read timeout (no result produced). Files were brought back and checked against git. The environment was rebuilt with the same versions in `.venv.nosync`, which iCloud ignores. `stem_v3` gives the same test PSNR as before (23.678 dB).

## Quick points (17 Dec, asked by Jason)
- MSE added to the main table of the report (`src/mse_table.py`, `logs/mse_table.log`). Normalised by the squared range, because raw units differ between datasets.
- Next-frame gain split into "previous frame" and "choice of lines" (`logs/next_frame_split.log`). New finding: at 10 % on S4 with the previous frame, guided lines are 0.37 dB WORSE than regular lines. Now in the report, the outline and the notes of slide 7.
- `reconstruct()` in `src/model.py` returns the raw uncertainty by default. Chosen after seeing the held-out result.

## Submission (17 Dec)
- Official page: kaliningroup.github.io/mic_hackathon_3/submissions. Deadline 17 Dec 23:59 EST = 18 Dec 05:59 in Paris. Form: tally.so/r/rD64k2 (public code link, 2-3 min video, write-up of 2 pages max).
- Prepared: `submission/WRITEUP.md`, `submission/VIDEO_SCRIPT.md`. Still missing: public repository, recorded video, public write-up link.
- Submitted on 17 Dec through Muse with temporary video and summary links that expire on 19 Dec. A new video was made from the real slides, plus an animation of the lines chosen on S5 (`submission/Fill_the_Gaps_video.mp4`, synthetic voice), and published on GitHub as a permanent copy.
- README: section "How this project was made" (who did what). The summary written for Jason at the top of this log on 16 Dec was removed; its results are in `REPORT.md` (17 Dec).

## Extra work before the deadline (night of 17 to 18 Dec, asked by Jason)
Order: SICM samples, STEM periodic constraint, next frame at 10 %, real voice. Every choice is fixed on validation data before any test run. Each test runs once and is reported whatever the result.
1. **SICM samples from a stochastic network.** The noise recipe of section 7 failed on SICM, so a learned sampler is tried. Protocol, fixed now: `sicm_v2` plus two noise inputs (white noise at full and at 1/8 resolution), fine-tuned for 25 minutes (seed 3) with an energy score on 8 x 8 patches of the holes. The energy score is a proper scoring rule: it is lowest when the samples follow the true conditional distribution. Bank rebuilt with the same command as for `sicm_v2` (`make_bank.py sicm 9000 12`). Checkpoint: lowest energy score on the validation scene S2. Test: once, on the cases and official metrics of section 7. Success: the spectrum error of one sample is below that of the mean, with no worse distribution distance.
2. **STEM periodic constraint without retraining.** In the holes, add beta times the lattice part of the U-Net fill: the fill kept only at its lattice peaks (6 in each of the first two graphene rings, +-2 bins, found on the image itself). beta is chosen among 0.25, 0.5, 0.75, 1 and 1.5 on the validation quadrant with the rule of 17 Dec: at most 0.05 dB and 0.001 SSIM lost, with and without simulated clusters, and the amplitude gap reduced by at least 0.05. If no beta passes, `stem_v3` alone stays the default, and the beta whose validation amplitude is closest to 1 is reported as the lattice-preserving option. Test: once, for beta = 0, the chosen beta and that option.
3. **Next frame at 10 %: a self-check, no new parameter.** On validation S2, guided lines already beat regular lines at 10 % (+1.1 dB), so tuning the floor on S2 cannot repair S4. New strategy `checked`: each frame, virtually scan the last reconstruction with the guided rows and with the regular rows, and keep the pattern with the lower predicted mean variance. Adopted if, on S2, it is never more than 0.05 dB below `adaptive` (whole-frame PSNR, 10, 20 and 30 %, with and without the previous frame). Then test once on S4 and S5, all budgets, against regular and guided lines.
   - Result on S2 (`logs/next_frame_val_checked.log`): **not adopted**. Against `adaptive`: -0.56 dB at 10 %, -0.02 at 20 %, 0.00 at 30 %; with the previous frame: -0.19, -0.03 and -0.15 dB. The predicted variance does not tell when guided rows will fail. No test run. At 10 % the advice stays: regular lines when the budget is that low.
2. (result) **STEM**: the rule chose beta = 0.25 (`logs/stem_periodic_val.log`); option beta = 0.5 (validation amplitude 0.98, but -0.08 dB with simulated clusters). Test, run once (`logs/stem_periodic_test.log`): beta 0 = 23.68 dB, amplitude 0.69; beta 0.25 = 23.67 dB, 0.79; beta 0.5 = 23.65 dB, 0.89. `reconstruct()` now applies beta = 0.25 to STEM. `lattice_of` moved to `core.py` (same code).
1. (result) **SICM sampler**: trained 25 min, 4710 iterations, best validation energy score at the end (0.0307 at the start, 0.0265). Test, run once (`logs/plausibility_es.log`): spectrum error 0.181 (mean) -> 0.088 (one sample); distribution distance 0.0023 -> 0.0033 (worse); PSNR -3.2 dB. **Criterion only partly met**: texture yes, distribution of values no. Held-out: spectrum 0.280 -> 0.207. The evaluation was run a second time only to fix the colours of figure 10: results bit-identical. Training banks deleted again afterwards (disk).
- Slides and video (18 Dec, 00:30): slide 8 now shows the SICM samples (crop of the figure 10 example, chosen before looking: first S5 test image, random lines 50 %) and the STEM Fourier transform with the constraint (`src/slide_figs.py lattice_ samples_`). Narration block 8 rewritten for these two results; synthetic-voice video rebuilt (2 min 14 s). The end-card footer moved to the bottom of the frame.
- Video with Jason's voice (18 Dec, 01:10): 8 recordings (iPhone, lossless, no clipping, noise about 40 dB below the voice). Silences longer than 0.6 s shortened to 0.45 s (26 of them, no word cut), so the video is 2 min 51 s, under the 3-minute limit of the form (about 3 min 05 s otherwise). Captions burned in, one chunk at a time; all 33 chunk changes fell on real pauses, within 0.7 s of the position expected from the text. Jason approved the preview before it was published. The recordings themselves stay private (`voix/` is not in the repository).
- Write-up also as a 2-page A4 PDF (`submission/Fill_the_Gaps_writeup.pdf`, the format the form prefers), with the code link added to its author line.
