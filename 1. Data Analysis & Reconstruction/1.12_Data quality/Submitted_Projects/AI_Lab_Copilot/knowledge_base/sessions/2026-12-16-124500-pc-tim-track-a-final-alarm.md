# Track A: final alarm in place, history of the track page (PC Tim)

Time: 2026-12-16T12:28:00+01:00 (the file name says 12:45 by mistake). Session: `Tim-A-Tip` (PC Tim, orchestrator of track A). Branch `main`, HEAD `06b6962` when written.

## Result
`model_v3.npz` is the final tip alarm (one level 0.8743, commit `25219c5`), the official table is complete, track T's network fills
the reconstruction columns. Current state, numbers and limits: [track A](../plans/track-a-tip.md), "State".

## Verified in this session
Harness on 50 val scans with causality audit (`d2/official_v3.log`); self-checks of tip_event, estimator, tracker, e2e and track B's two
false-alarm benches with model_v3; results with model_v2 bit-identical across the constructor change (3 scans).

## Not done
Level of the tracker's second-change detector for model_v3 (supervisor: not now); feature table in the code (critic H4, next).

## History moved here from the track page on 2026-12-16
Newest block first, then the order in which it was written. Verbatim, so statements such as "final", "running" or "next" are of their time.

- **Superseded (morning of 2026-12-16): main alarm `model_v2.npz`** (users' decision about 09:00, over the adoption rule of the night;
  relayed by `Hack_Supervisor`). Levels in `copilot/detect/tip_event.py`, `LEVELS`: case 1 0.937, case 2 0.87, own loop
  0.88835 (= `TAU`). Backup `model_v1.npz` with its levels (0.971 / 0.886): environment variable `COPILOT_TIP_MODEL=v1`;
  scripts from before this date need it to reproduce their numbers. `train.py` refuses to overwrite a model file. The
  tracker's detector for a second change keeps model_v1's trees (`REARM_LEVEL` was measured on their scores).
  **Official val through the harness, causality audit passed on every row** (commit `6e68c53`, brackets: 95 % from
  resampling the 50 scans, `results/track_a/d9_official_ranges.py`; no refit noise in them):

  | Case | model, tau | clean alarms of 10 | missed / premature of 40 | latency median / mean | macro-F1 | radius RMSE cl. 1-2 mean / median | surface RMSE mean / median |
  |---|---|---|---|---|---|---|---|
  | 1 | **v2, 0.937** | 2 [0, 5] | 8 [3, 13] / 1 [0, 3] | 36.5 [15, 111] / 130.9 [78, 192] | 0.635 [0.49, 0.75] | 9.38 / 6.88 | 3.47 / 1.87 |
  | 1 | v1, 0.971 | 2 [0, 5] | 11 [6, 16] / 1 [0, 3] | 53 [27, 170] / 152.2 [97, 213] | 0.626 [0.48, 0.74] | 10.58 / 6.87 | 3.43 / 1.71 |
  | 2 | **v2, 0.87** | 2 [0, 5] | 6 [2, 11] / 2 [0, 5] | 22.5 [6, 111] / 121.9 [71, 181] | 0.631 [0.49, 0.75] | 9.38 / 6.88 | 3.47 / 1.87 |
  | 2 | v1, 0.886 | 2 [0, 5] | 7 [3, 12] / 2 [0, 5] | 35 [12, 142] / 138.1 [87, 198] | 0.639 [0.49, 0.76] | 10.58 / 6.87 | 3.43 / 1.71 |
  | practice (tau from val's clean scans) | v2, 0.9911 | 0 | 14 / 0 | 77 / 172.4 | 0.611 | 9.38 / 6.88 | 3.47 / 1.87 |
  | practice | v1, 0.9771 | 0 | 12 / 0 | 55 / 153.7 | 0.658 | 10.58 / 6.87 | 3.44 / 1.71 |

  v2 minus v1 on the same draws: mean latency -38 to -9 (case 1) and -35 to -3 (case 2), missed -6 to 0 and -5 to +2.
  In the practice convention v2 is worse: it scores one clean bacteria scan higher (0.991 against 0.977). Rerun:
  `SCORE_WORKERS=6 NUMBA_NUM_THREADS=1 F:/Anaconda/envs/microhack/python.exe -m copilot.official.scoring
  copilot.detect.tip_event:TipEventDetector val 0.937` (or 0.87; v1: prefix `COPILOT_TIP_MODEL=v1`). Log `d2/official_v2.log`.
- **Tip break inside a line, forward against backward pass (demo point, not in the official alarm):** `copilot/detect/midline.py`
  on track B's `copilot/samples/tip_break.py`. Level set on entries 0-19, tested on 20-59: 14 of 19 breaks with at least 20
  differing pixels found, 0 of 5 with 1-19, 0 of 16 with none; no flag in 40 undamaged twins. The marked pixel is a hint only
  (4 of 14 far off). The organisers' simulator changes the tip only between lines, so it cannot contain this.
- **Tip damage in the feedback loop on flat ground (users' idea): outlook only.** Neither simulator gives the loop anything
  tip-dependent beyond the widened surface, so a test would be circular; the organisers deliver no error channel. Real
  instrument: raw height step before levelling, phase, friction are better candidates than the PID error.
- **Model_v2 on track B's demo scene** (`results/track_a/d10_demo_scene.py`, `d2/d10_demo_scene.md`): at 512 lines 51 of 72 changes
  found (v1 72 of 72); at equal strictness on undamaged demo scans v2 finds all, with a shorter delay. Cause: its common
  level, the scene scores low throughout.
- **Combined retraining, verdict 2026-12-16 11:33: candidate N1 meets 13 of 14 conditions; the users decide**
  (`results/track_a/d12_combined.py`, rules in its head, `d2/combined/verdict.md`; model file `d2/combined/model_chosen.npz`, sha256
  `87e3d31c...750cf`). N1: no line-number inputs (y, n_info, info_frac), warm-up 1 - exp(-(lines - 48) / 32) instead of line 103,
  one level 0.87430 by one rule (5 % of clean scans; official, mixed recorders, shown kinds one third each), training widened by
  spike scenes and 512-line scans (coverage, not a level tuned on the demo scene), 1200 trees.
  - 4800 fresh scans, model_v2 -> N1: missed 31.1 -> 29.6 % (p 0.001), missed or premature 32.1 -> 31.3 %, delay cost 230 -> 213,
    false alarms 6.4 -> 7.1 %. Sparse: missed 52.8 -> 51.3 % (p 0.075, not shown). Demo scene at 512 lines, seeds 500-547: 48 of 48
    (model_v2 34), all 72: median delay 9 lines (162), no alarm without a change.
  - Failed condition: false alarms on the organisers' scans +1.8 points [-0.0, +3.5] on 455 scans (limit +3). Measured afterwards
    on 3000 fresh ones with the condition written down before (`d15_organisers_clean.py`): 4.3 -> 4.7 %, **+0.4 [-0.3, +1.1]**: holds.
  - Cost of dropping the line number (smaller trees, `d11_ablation.py`): delay cost 236.8 without, 239.5 with: none; slightly more
    misses. The warm-up costs 0.2 lines.
  - Official val at 0.87430 (check): missed / premature 5 / 4 (model_v2 at 0.88835: 6 / 1), clean alarms 2 of 10, F1 0.696.
- **N1 on the demo scene with a double tip** (`results/track_a/d17_demo_double.py`, seeds 500-547, 512 lines): found 47 of 48, median
  delay 27 lines (model_v2 0, model_v1 4 of 48). But the KIND it names is not usable: it also calls 35 of 48 bluntings a double
  tip. The kind of a demo event must come from the classical finder (`copilot/doubletip/`), not from the alarm.
- **Tip estimates behind the real alarm (2026-12-16 12:09): track T's network is the best of the three**
  (`results/track_a/d16_tip_table.py`, `d2/d16_model_v3.md`, `d16_model_v2.md`; brackets 95 % from resampling scans). With N1 at 0.87430:

  | Scans | Method after the alarm | radius RMSE cl. 1-2, mean / median | surface RMSE, mean / median | tip-shape error, median |
  |---|---|---|---|---|
  | official val (20 / 34 scans) | constant 18 nm | 9.65 [7.4, 12.0] / 8.08 | 3.18 / 1.43 | 6.95 |
  | | Villarrubia | 9.96 [7.2, 13.0] / 7.79 | 3.48 / 1.80 | 6.38 |
  | | **network** | **7.83 [5.2, 10.6] / 5.32** | **2.67 / 1.38** | **1.71** |
  | 240 fresh organisers' scans (102 / 240) | constant 18 nm | 10.27 [9.1, 11.4] / 8.40 | 2.34 / 1.22 | 7.32 |
  | | Villarrubia | 11.99 [10.6, 13.4] / 10.76 | 2.46 / 1.45 | 4.27 |
  | | **network** | **7.79 [6.7, 9.0] / 5.77** | **2.07 / 1.12** | **3.44** |

  Surface without any correction: 4.40 / 2.48 on val, 3.28 / 2.05 on the fresh scans. Radius, network minus constant on the same
  scans: fresh -2.48 [-3.22, -1.76], val -1.81 [-4.06, +0.42] (20 scans, not settled there). Limits: on sparse scans the network's tip
  shape is worse than Villarrubia's (+1.4 nm [0.2, 2.6]); on double tips the surface gains little over Villarrubia. The table counts
  scans without an alarm with a 2 nm tip. With model_v2 the order is the same (network 7.48 / 4.32 on val, 8.39 / 6.07 fresh).
- **Sparse retraining, verdict 11:09: S3 met its rule, gain small** (`d7_sparse.py`, `d2/sparse/verdict.md`; level 0.89756): sparse missed
  55.4 -> 53.5 % (p 0.009), dense unchanged. It came with 1200 trees; the 12,000 extra sparse scans at 600 trees gave nothing.
  Not used: 46 of 72 on the demo scene. **Limit to state: about half of the damage on sparse scans stays unseen.**
- **Input families** (`d11_ablation.py`, delay cost without the family; reference 234 to 237): top against valley 262, absolute level
  e32 259, two-sided drop 254, steepest edge 252, double image 243, steps between lines 243. Four per-drop statistics (e8_ref, e2_e32,
  e128_long, q32_ref), number of tops, trace against retrace, relief and noise can go together (234.1). In the combined round that
  short list (85 of 168 inputs, N2) was 1.5 % worse than N1; the limit for choosing it was 1 %.
- **Switch v1 on empty scans, v2 otherwise: not used** (exploratory, `results/track_a/d8_switch.py`, `d2/d8_switch.md`): nothing
  gained on the organisers' scans; on our loop missed 36.0 -> 30.5 %, but false alarms 6.7 -> 12.4 %. Official val: only 6 of 40
  damaged and 3 of 10 clean scans are sparse.
Updated 2026-12-15T17:50+01:00 (sessions `Tim-A-tip` and `Tim-A-API`, PC Tim). Status: In progress. Handoff:
[session 2026-12-15-183645](../sessions/2026-12-15-183645-pc-tim-track-a-probes-handoff.md) (latest), [session 2026-12-15-180221](../sessions/2026-12-15-180221-pc-tim-track-a-handoff-before-clear.md), [session 2026-12-15-175000](../sessions/2026-12-15-175000-pc-tim-track-a-a2-detector.md). Older note: files uncommitted (commit needs a person's
request).
- **P0.4 done.** `copilot/official/scoring.py`: `score("pkg.module:Class", split="val")` runs a detector through
  the organisers' `harness.run_scan` + `audit_causality` (replay audit, 1 cut per scan as in the official CLI) on
  the decrypted gated streams, in a process pool, and returns `metrics.score_scans` output. Self-check
  (`python -m copilot.official.scoring`, PC Tim, 37 s): the audit catches the organisers' `PeekingDetector`; the
  baseline equals `baseline_t009_scores.json` exactly (tau 0.8555, FAR 0, 38 of 40 missed, median 357.5, mean
  408.8, macro-F1 0.102, same confusion matrix). No radius/surface RMSE yet (package ships no truth archives;
  comes with regenerated truth). `tau_splits=("train", "val")` gives the spec's pooled calibration.
- **P0.5 done.** `copilot/official/datasets.py`: lists `train` (seeds 1,000,000+, 6000), `tune` (2,000,000+, 600),
  `clean_calib` (3,000,000+, 3000, clean only) as a rule in git; `label(name, i)` gives a full manifest-style
  label, `generate(label)` the scan with truth. Self-check (PC Tim): official `scan_val_020` regenerated bit for
  bit through the same path; no collision with any official seed; fast path bit-identical. Analytic surfaces
  only, so no DNA-like low-relief scenes (20 % of the official mix): open gap for clean-scan calibration.
- `copilot/__init__.py` and `copilot/official/__init__.py` are empty files created here (P0.1 on PC Nick may
  create the same `copilot/__init__.py`: keep it empty or merge by hand).
- P0.4 and P0.5 committed on PC Tim as `601e6ce` (not pushed; `Hack_Supervisor` merges).
- Contracts review (P0.1, `copilot/contracts.py` v1 from `Nick-B-Sim`, 2026-12-15): ok to build on. Asked for
  `ScanHeader.official(scan_info)` with a `nominal_tip` field and `sample_source` / `sample_category` dropped, an
  optional `finalize()` named in the `Estimator` docstring, and p_event / class_probs validation equal to the
  harness. Not verified whether adopted: check the file after the merge.
- Villarrubia moves to `copilot/tip/villarrubia.py` with track B's merge; do not create `copilot/tip/` before.
- Working mode (supervisor, 2026-12-15): this session orchestrates; packages go to subagents, the session reruns
  each self-check before reporting a number, commits own files by path, reports to `Hack_Supervisor`.
- Contracts v1 with my requests adopted is commit `d9df558` on PC Nick (message from `Nick-B-Sim`); not on PC
  Tim yet, not verified here.
- **A1 done** (subagent; self-check rerun by this session, PC Tim; commit `7ae299a`). `copilot/features/lines.py`:
  `LineMeasurer.step` / `measure_scan`, 22 causal measurements per line: noise sigma, trace/retrace residual,
  relief, line-to-line up/down change, top count, two-sided and one-sided drops at lags 1..32 px (sharpest top
  and steepest edge the tip allowed), ghost (gradient cross-correlation at 5-40 nm lags, short against long time
  constant). 0.63 s per 1 nm/px scan single-threaded, 0.27 s at 5 nm/px; stream equals batch; causal. Plots:
  `results/track_a/a1_features_class{0..4}.png` (beads, 1 nm/px).
  - Seen in the plots (one scan per class, so anecdote): blunting and fracture drop `drop1` / `drop2` clearly
    and take `n_tops` to 0; debris spikes `up`/`down` at the onset and lowers `drop1`; double tip lowers `drop2`
    at lags 8-16 px but **the ghost measurement does not lock** on beads (clean scans reach the same level, the
    lag wanders). It works on a synthetic image of small sharp bumps. Needs lag stability or a per-lag
    baseline before it is useful.
  - Deferred: residual after removing the previous tip estimate (needs Villarrubia per segment, after the merge).
- **Crash with the direct interpreter fixed** (2026-12-15): `F:\Anaconda\envs\microhack\python.exe -m
  copilot.official.scoring` died with `BrokenProcessPool`; cause is the known OPEN gotcha (BLAS call without env
  activation, here `polyfit` in the baseline's `finalize`). Reproduced in a 5-line script (exit 127); with the
  env's `Library\bin` first on `PATH` plus `os.add_dll_directory` before the numpy import it passes.
  `scoring.py` now does this at import (workers too); both self-checks rerun with the direct interpreter: pass.
  Other modules started directly still need it (import `copilot.official.scoring` first, or use `conda run`).
- **P0.5 gap, image-based scenes (decision with the user, nothing built):**
  - Where the official ones come from: afMLevel AFM images (`DNA_supercoiling` in train, `kinetoplast_DNA` in
    val; an upstream Hugging Face set, CC BY 4.0) and SimuScan PNGs (`data/raw/simuscan_v2_5nm_px/<class>/images/`
    with an assumed relief of 2 nm, per `source_details` in the manifests). The zip ships neither; counts:
    train 18 of 150, val 9 of 50 (3 afMLevel, 6 SimuScan).
  - To close it exactly: download both upstream sets and run them through `simulate_scan` as surfaces. Risk
    (critique, "Simulator"): the hidden test probably draws from the same upstream images, so training on them
    is a leak. Not recommended (my view).
  - Size of the gap: smaller than "no low relief". The analytic `linear_fibers` and `circular_fibers` kinds are
    already DNA-like (radius 3-7 nm, height 1-3 nm) and are 2 of 6 kinds in every list. Missing is the texture of
    real images (their own noise, background roughness, features already dilated by a real tip).
  - Bias: yes, the tune list is easier than the official validation mix for about 18 % of the scans; numbers on
    `tune` are optimistic there and a tau from `clean_calib` alone may be too low for image-based clean scans.
  - Cheap mitigations: (a) report every number also on the official train split (150 scans, 18 image-based),
    which no list of ours touches; (b) the final tau comes from the 40 official clean scans as the spec says,
    `clean_calib` only shapes the detector; (c) if wanted, a synthetic low-relief class from track B's
    rough-surface generator added as a seventh kind (new list entries only, old ones unchanged).
- **A3 done as a tool** (this session; commit `3e83871`). `copilot/features/build.py`: measurement sets per list,
  no images kept; `load(name)` gives features, per-line visibility truth `vis` (nm) and labels. Output outside
  git in `../HackathonNSF_ext/copilot_data/features/` (env `COPILOT_DATA`), resumable chunks of 100. Self-check
  passes. Build started 2026-12-15 on PC Tim: `tune` 600, `clean_calib` 0..999, `train` 0..1999 (about 1 s per
  scan and core). Check the folder before relying on it.
- **A2 running** (subagent, `copilot/detect/`): temporal features on the A1 stream, per-line model trained on our
  lists, accumulation into p_deg (0 before line 103), class model; inference pure numpy/numba from
  `model_v1.npz`; done check through `score(...)` on official val with the audit. scikit-learn 1.10 is in the env
  on PC Tim (not listed in `environment.yml`, came with another package): used for training only.
- **A2 first numbers** (session `Tim-A-API`, PC Tim, 2026-12-15; `copilot/detect/` uncommitted, done check not
  met). The subagent left no model file; `python -m copilot.detect.train` crashed in `class_probs` (3 class
  outputs instead of 4) because the held-out split `% 5 == 4` took exactly class 4 out of the fit (lists cycle
  through the classes). Split changed to `% 7 == 6` plus an assert. Then: `model_v1.npz` written, smooth 8.
  - Offline on `tune` (600, tau 0.894 from `clean_calib` 500..999): FAR 0.058, missed 94 of 480, latency median
    71.5 / mean 175, macro-F1 0.666. 1 nm/px: FAR 0.100, missed 74 of 240, median 145.5, F1 0.535. 5 nm/px: FAR
    0.017, missed 20 of 240, median 31, F1 0.793. Class 3 weakest (52 of 120 called clean, median 226). 89 of the
    misses were visible damage.
  - Official val through `score(...)`, audit passed: tau from val 0.9977, FAR 0.00, missed 28 of 40, latency
    median 268.5 / mean 302, macro-F1 0.411 (valid triggers alone: median 35). With tau from official train + val
    clean scans (40): tau 0.9943, FAR on val 0.20, missed 23, median 207, F1 0.474.
  - **OPEN: official clean scans score far higher than ours** (tau 0.994 against 0.894). Not one outlier. Cause
    Not verified; candidates: our lists differ from the official scans (kinds, pixel sizes, noise), or the
    streaming detector differs from the offline path. First check: run the harness on some `tune` entries and
    compare with the offline p_deg.
  - **Cause found** (2026-12-15, `results/track_a/a2_harness_vs_offline.py`, PC Tim). Stream equals offline
    exactly (difference 0 on 20 `tune` entries and all 200 official train + val scans), so the detector code is
    not the cause. Official clean scans with `sample_source` analytic score like ours (none of 34 reaches 0.894).
    The four highest clean scores are all the non-analytic sources, which our lists do not contain: bacteria /
    SimuScan 0.998 and 0.996, DNA_supercoiling / afMLevel 0.994, mixed / SimuScan 0.952 (4 of 6 non-analytic
    clean scans reach 0.894). They set the official tau. Small numbers, one model.
  - Also: in our own clean scans the score depends strongly on the sample: grating median 0.01, beads 0.27,
    bacteria at 5 nm/px 0.76 with 21 % reaching tau. One tau over all samples is paid for by the easy ones.
  - What the emulator has of these (checked 2026-12-15 in the manifests and the package): no source image and no
    loader code, only finished scans. Official train: 8 SimuScan (bacteria, dna, geometric, mixed; 2 each) + 10
    afMLevel (all study DNA_supercoiling) of 150; val: 6 SimuScan (bacteria, dna, geometric) + 3 afMLevel
    (kinetoplast_DNA) of 50. So 12 % / 18 % non-analytic, and val's afMLevel study is not in train. Labels give
    per scan: SimuScan path (`data/raw/simuscan_v2_{1,5}nm_px/<kind>/images/*.png`), image sha256,
    `assumed_relief_nm` (dna 2, bacteria 50, geometric and mixed 20); afMLevel upstream id and file name
    (`train_image_0276.tiff`), study, DOI; `surface_sha256` for both. Upstream per spec: SimuScan v0.1.0 and
    `Heath-AFM-Lab/afMLevel-data` (CC-BY-4.0). Whether SimuScan is publicly downloadable: Not verified.
  - Quick check, official train scans added to the fit (`results/track_a/a2_quick_official.py`, 2026-12-15,
    repeated x10, visible = from `first_observable_line`): **no gain on val**. All 150: tau from val 0.995,
    missed 25 of 40, macro-F1 0.428. Only the 18 non-analytic: tau 0.998, missed 28, F1 0.411 (stored model:
    0.9977, 28, 0.411). Val has 10 clean scans: 7 analytic (max 0.62), 3 SimuScan (0.70 dna, 0.996 and 0.998
    bacteria), no afMLevel. So val's tau is set by the two clean bacteria / SimuScan scans alone, and they stay
    near 0.99 after the refit. With our tau 0.894 the stored model on val: missed 9 of 40, F1 0.621, FAR 0.20
    (those two scans).
  - Sources (2026-12-15): `Heath-AFM-Lab/afMLevel-data` is on Hugging Face (CC-BY-4.0, 2001 train + 164 test
    float TIFFs in nm); levelled images downloaded to `../HackathonNSF_ext/afmlevel-data/` (2001 + 164 files, 1.6 GB, none empty;
    raw images only `train_image_0276` and `_0349`; the provenance CSVs named in the dataset card are not in the
    repository, so there is no study name per image). SimuScan:
    `Rmillansol/SimuScan-AFMtools` cloned to `../HackathonNSF_ext/simuscan/`; it holds one example set (80
    images, 512 px, geometric only, none of the organisers' images by hash). The generator is a separate
    `SimuScan.exe`, not in the repo, not fetched.
  - **Why the clean SimuScan bacteria scans read as damage** (`results/track_a/a2_bacteria_look.py`, plots
    `results/track_a/a2_look_<scan_id>.png`, 2026-12-15; score share = drop of the tree score when one feature is
    set to our clean median). The scenes are sparse: about ten smooth blobs and rods, 50 nm high, on a flat
    background, with different edge softness per object. Each line crosses one or two objects, so the measured
    sharpness follows the scene. `scan_val_001` (5 nm/px): the rods near lines 100-250 set the sharpest drop
    seen, the round blobs after that are softer, `drop1_1:e32_max` falls to -0.47 (below every value in our clean
    scans, share +2.6 of a score of 2.9), p_deg passes 0.894 at line 415; 81 % of all lines score as damaged.
    `scan_val_005` (1 nm/px): `ghost_rho` and `drop2_1:e128_long` lead, 0.894 at line 619. Train clean scans show
    the same pattern: mixed / SimuScan (`drop1_1:e32_max` -1.09), DNA_supercoiling / afMLevel (only 297 of 1024
    lines informative, `info_frac` 0.19 and `n_tops_e32` 10, both outside our clean range). Analytic bacteria
    stay below tau. Reading (inference, one model): the detector takes "sharpness lower than earlier in this
    scan" as blunting; that holds on our analytic scenes, which look alike from line to line, and fails on
    sparse scenes with mixed objects.
- **Sparse scenes added** (user decision 2026-12-15; uncommitted). `copilot/official/sparse.py`: four surface
  kinds imitating the SimuScan look (`sparse_blobs`, `sparse_shapes`, `sparse_strands`, `sparse_mixed`; 5-14
  objects, sizes in pixels, edge softness per object; picture `results/track_a/sparse_kinds.png`), self-check
  passes. `copilot/official/datasets.py`: lists `train_sparse` (seeds 4,000,000+, 3000), `tune_sparse`
  (5,000,000+, 600), `clean_sparse` (6,000,000+, 1500), `sample_source` "sparse"; old lists unchanged,
  self-check passes. `copilot/detect/train.py` fits on `train` + `train_sparse` + first halves of the clean
  lists, tau from the second halves, reports both tune lists. Measurement build of the three sparse lists
  started 2026-12-15 on PC Tim; check the folder before relying on it. Not yet retrained.
- **Retrained on analytic + sparse** (2026-12-15, PC Tim; `model_v1.npz` replaced, smooth 1; the analytic-only
  model is kept as `../HackathonNSF_ext/copilot_data/model_v1_analytic_only.npz`). All 51 sparse chunks built.
  Loader bug fixed on the way: `load("train")` also took `train_sparse_*` files (glob now digits only).
  - Official val through `score(...)`, audit passed: tau from val 0.9674, FAR 0.00, missed 19 of 40, latency
    median 168.5 / mean 258, macro-F1 0.505 (before: 0.9977, 28, 268.5 / 302, 0.411). Tau from official train +
    val: 0.9436, FAR 0.10, missed 16, median 143, F1 0.513 (before: 0.9943, 23, 207, 0.474).
  - Offline, tau 0.893 from 1250 held-back clean scans (analytic 5.4 %, sparse 4.7 % reach it). `tune`: FAR
    0.033, missed 110 of 480, median 89 / mean 202, F1 0.646 (before 94, 71.5 / 175, 0.666: slightly worse).
    `tune_sparse`: FAR 0.025, **missed 323 of 480** (274 of them visible), median 448, F1 0.306; at 5 nm/px 200
    of 240 missed.
  - Reading: sparse data helps val (official tau falls, 9 more scans found) but the present measurements do not
    separate tip change from scene change on sparse scenes; more data of this kind will not close that. Open:
    measurements that compare like with like (same object across lines, or trace against retrace of one line).
- **Measurement probes** (2026-12-15, PC Tim, 240 scans of `tune_sparse` and of `tune` each; scripts
  `results/track_a/a5_convexity_probe.py`, `a5_step_probe.py`). One model, one sample of scans.
  - Top against valley sharpness, log(drop2_h / rise2_h), rise2 = sharpest two-sided rise (a blunt or doubled
    tip rounds tops, the kinks at the feet of objects stay sharp). Per-line AUC, visible damage against clean
    and pre-onset lines, best lag. Analytic: class 4 0.28 (present drop2 / relief: 0.43), class 2 0.39 (0.41),
    class 3 0.43 (0.47), class 1 0.38 (0.41). Sparse: 0.42 to 0.49, no better than the present one. **Built**:
    `rise2_h` appended to `copilot/features/lines.py` (28 measurements), `asym_h` with the eight temporal
    statistics in `copilot/detect/tip_event.py`.
  - Burst of the line-to-line second or third difference at the onset line (scene trend removed), also
    restricted to pixels already on an object: **no use on sparse scenes**. At 5 % false alarms per scan the
    onset is found in 0 to 14 % of the damaged sparse scans, because an object entering the line gives a burst
    of the same or larger size. On analytic scans it finds 40 to 65 % of the abrupt classes, no better than the
    present `up` + `down`. Not built.
  - Old measurement sets (22 per line) kept as `../HackathonNSF_ext/copilot_data/features_22meas/`; all six
    lists rebuilt with 28 from 2026-12-15 (check the folder before relying on it).
- **Retrained with `asym_h`** (2026-12-15, PC Tim, smooth 4; previous model kept as
  `../HackathonNSF_ext/copilot_data/model_v1_sparse_22meas.npz`). Official val, audit passed: tau from val
  0.9619, FAR 0.00, missed 14 of 40, latency median 102.5 / mean 203, macro-F1 0.590 (before 19, 168.5, 0.505).
  Tau from train + val: 0.9572, FAR 0.10, missed 13, median 86, F1 0.600. Offline `tune`: missed 87 of 480,
  median 82.5, F1 0.676 (before 110, 89, 0.646). `tune_sparse`: missed 321 of 480, F1 0.321 (unchanged).
  - **Per scan on val** (`results/track_a/a2_val_per_scan.py`): 12 of the 14 misses are analytic scans, 2 are
    not (dna / SimuScan, kinetoplast_DNA / afMLevel); 4 of 6 non-analytic damaged scans are found. The seven
    analytic clean scans reach at most 0.48; tau 0.96 comes from the two clean bacteria / SimuScan scans (0.957,
    0.962). Eight of the missed analytic scans have a p_deg between 0.70 and 0.95: they would count with a tau
    below 0.70. So val now hangs on the score of two clean scans, not on the damaged sparse ones.
  - Coverage check (`results/track_a/a5_sparse_realism.py`): the extremes of the detector's features on the
    official clean non-analytic scans lie inside the range of our clean sparse scans, except sharpness at 1 px
    that changes along the scan (`drop2_1:e32_max`, `drop2_1:e128_long`) and the count of tops. Reading: the
    SimuScan images carry fine texture that ours lacked. `sparse.py` version 2 adds pixel-scale texture,
    different on objects and substrate (objects of a seed unchanged); version 1 measurement sets kept as
    `../HackathonNSF_ext/copilot_data/features_sparse_v1/`. Rebuild and retrain started 2026-12-15.
  - Probes after that: edges of followed objects jumping sideways at the onset (`a5_edge_probe.py`, seen in
    `a5_onset_*.png`: objects widen by 15-20 px at an abrupt change). At 5 % false alarms it finds 15 % of
    fractures and 33 % of debris on sparse scans at the onset line; only 42 % of sparse scans have a followed
    object at the onset, and a second object entering beside a followed one gives the same jump. Not built.
  - Tip estimate over a window against the earlier estimate (agreed with the user 2026-12-15): not built. Open
    doubt (reasoning, not tested): an image made by a blunter tip is consistent with the old tip, and a soft
    stretch of scene gives a blunt estimate with a sharp tip, so the comparison has the same ambiguity as the
    present sharpness measures ([critique](../plans/2026-12-15-overview-critique.md), "Tip estimation").
- **Texture: real in the SimuScan scans, but not the reason for the high clean score** (2026-12-15, PC Tim).
  - Test (`results/track_a/a5_texture_or_noise.py`): pixel-scale part of a line, trace against retrace. Control
    (our analytic bacteria, 1 nm/px, smooth surface): correlation 0.00. Clean official scans, on objects:
    bacteria / SimuScan 0.57 and 0.50 (repeatable part 0.19 and 0.11 nm), mixed / SimuScan 0.73 (0.15 nm), dna /
    SimuScan 0.15 (0.06 nm), DNA_supercoiling / afMLevel 0.43 and 0.25 (0.06 nm). The amount follows the height
    given to the image; inference: baked-in noise of the 8-bit SimuScan image becomes surface. Our version 2
    scenes: 0.21-0.23 nm on objects.
  - Retrain on textured sparse scenes (`model_v1.npz`, smooth 1; before: `model_v1_sparse_v1_28meas.npz` in
    `../HackathonNSF_ext/copilot_data/`). Official val, audit passed: tau from val 0.9822, missed 15 of 40,
    latency median 110.5 / mean 220, macro-F1 0.627; tau from train + val 0.9776, missed 15, F1 0.612. Clean
    bacteria / SimuScan: 5 nm/px 0.957 -> 0.892, 1 nm/px 0.962 -> 0.982. Offline: `tune` missed 84 of 480, F1
    0.669; `tune_sparse` missed 204 of 480 (before 321), median 191, F1 0.479 (before 0.321).
  - Smoothing 1 to 64 lines changes nothing (`results/track_a/a2_smooth_choice.py`): val misses 15 at every
    value, so the high clean score is sustained over many lines, not a spike. Same script, threshold set the
    official way on our own data (highest of 10 held-back clean scans, 7 analytic + 3 sparse, 300 draws):
    median tau 0.90, damaged scans lost 19 % analytic, 40 % sparse, 23 % in the official mix. Val loses 37 %:
    the difference is one clean scan (`scan_val_005`).
- **Per-class table (A5)**, model of commit `2355566` (analytic + textured sparse, 28 measurements). Own lists
  offline at tau 0.915, 120 damaged scans per class and list; val through the harness, tau from val 0.982, 10 per
  class. "Called clean" = final class is clean.

  | Class | `tune` latency median / mean | `tune` called clean | `tune` class right | `tune_sparse` latency median / mean | `tune_sparse` called clean | `tune_sparse` class right | val called clean | val class right |
  |---|---|---|---|---|---|---|---|---|
  | 1 gradual blunting | 134 / 188 | 14 | 73 | 173 / 262 | 47 | 42 | 3 | 5 |
  | 2 abrupt fracture | 44 / 115 | 10 | 78 | 64 / 153 | 14 | 76 | 3 | 5 |
  | 3 double tip | 202 / 302 | 51 | 52 | 499 / 491 | 105 | 11 | 6 | 4 |
  | 4 debris pickup | 20 / 82 | 9 | 89 | 133 / 228 | 38 | 61 | 3 | 7 |

  Double tip is the weak class everywhere (the ghost measurement does not lock, see A1); on sparse scenes it is
  almost never found. Blunting is slow by nature. Fracture and debris are found fast on analytic scenes.
- **A2 self-check added** (2026-12-15): `python -m copilot.detect.tip_event` checks the scored interface on one
  generated scan (p_deg 0 before line 103, running maximum, class probabilities, two runs equal, first 500 lines
  independent of later lines, detector class equal to the training path) and prints "all checks passed". Run on
  PC Tim with the bare interpreter: passed.
- **More training scans** (user decision 2026-12-15): `train` 2000..5999 and `clean_calib` 1000..2999 being built,
  then a refit on 12750 scans (every sixth line per scan instead of every third, for memory), official val and
  the per-scan list. Started 2026-12-15 about 17:35 on PC Tim; the model of commit `2355566` is kept as
  `../HackathonNSF_ext/copilot_data/model_v1_2355566.npz`. Result not in yet: check the folder and
  `copilot/detect/model_v1.npz` before relying on either.
- **Refit on 11250 + clean scans done** (2026-12-15 about 18:00, PC Tim; all 147 chunks; `model_v1.npz`, smooth 1;
  uncommitted; self-check passes). Official val, audit passed: tau from val 0.9771, missed 13 of 40, latency
  median 63 / mean 176, macro-F1 0.642 (before 15, 110.5, 0.627); tau from train + val 0.9702, FAR 0.20, missed
  12, premature 1, F1 0.609. Offline at tau 0.899 (2250 held-back clean scans): `tune` missed 66 of 480, median
  47 / mean 139, F1 0.730 (before 84, 74.5, 0.669); `tune_sparse` missed 206, F1 0.450 (unchanged). Both clean
  bacteria / SimuScan val scans now reach 0.977. The per-class table above is still the model of `2355566`.
- **Alarm level is ours to set** (correction, 2026-12-15): `code/evaluation/blind_submit.py` takes `--tau` from
  the submitter (default 0.5) and writes `onset_line` with it; "tau from val" is only the practice scoring's
  convention. Val with the refit model (`results/track_a/a2_gate_check.py`): tau 0.977 (above the highest clean
  val scan): missed 13, no clean alarm; tau 0.915 (our clean scans): missed 9, premature 2, latency median 43,
  clean alarms 2 of 10. The target is FAR <= 5 %; with about ten clean test scans one alarm is 10 %.
- **The structure gate hides events** (seen in `results/track_a/state_overview.png`, 2026-12-15): `accumulate`
  moves p_deg only on lines with relief (above 6 sigma and 30 % of the largest so far). A debris pickup on a
  grating wipes out the relief, every later line is skipped, p_deg stays 0. Without the gate: one more val scan
  found at either tau, clean scans unchanged. User's idea (2026-12-15): confidence should follow how much the
  line can tell; proposal: a graded weight from sharp structure, for example the Villarrubia certainty map
  (`copilot/tip/villarrubia.py`, self-check passes on PC Tim 2026-12-15, used nowhere yet). Not built.
- Committed and pushed 2026-12-15 (`5869b00`, merge `edc0aeb`). **User, 2026-12-15: agreed to the proposal** (graded
  information weight in place of the gate; alarm level fixed by us from our clean scans, decided after the
  weight is in): "Think about and test the adaptive idea if you think it's worth it."
- **Graded information weight probed, not built** (2026-12-15 evening, PC Tim; `results/track_a/a2_info_weight_probe.py`,
  offline, stored model, log in `../HackathonNSF_ext/copilot_data/probe_info_weight.log`). Pooling m = (A + c*M0) /
  (B + c) with per-line weight w, decay lam; tau per variant from our 2250 held-back clean scans (draw rule of
  `a2_smooth_choice.py`). As built (gate, lam 0): tau 0.883, val clean alarms 2/10, missed 9, premature 2, median
  41; `tune` missed 62, `tune_sparse` 196. Findings: (1) no weight separates the two clean SimuScan bacteria val
  scans: wherever damaged scans stay found they sit at 0.93-0.98, above every clean-derived tau. (2) Sharpness weights
  (sharpest top, number of tops, gate x top) collapse detection (val missed 16-33, `tune` 170-390): a worn tip removes
  sharp structure, so the weight mutes exactly the evidence. Steep-edge weight: clean alarms 0 only at missed 16.
  (3) Shrink c alone is a monotone rescale, changes nothing. (4) No gate (w = 1, lam 0) is a plain gain: tau 0.886,
  val missed 7, premature 2, median 35, `tune` missed 57, median 41, `tune_sparse` 196; clean alarms still 2/10.
  Villarrubia certainty map not tried: it measures sharp contact, same flaw as (2) (inference, not tested).
- **Per-scan clean reference probed, worse** (same evening, `results/track_a/a2_baseline_probe.py`, log
  `probe_baseline.log`): user's idea "lower the confidence for clean surfaces at clean scans". Lines before 103 are
  clean in every scan; score minus their median / q90 / max: val missed at val-tau 19-31 (as built 13), `tune` missed
  73-160 (62). Our own clean scans score high too: final p_deg median 0.5-0.75 for every kind except grating (0.03-0.08);
  sparse_blobs 5 nm/px reach 0.883 in 14 %, like the SimuScan bacteria. So the bacteria case is ambiguity of the
  present measurements (scene softness changing along y reads like blunting), not a scene the model never saw.
- **Three probes launched in parallel** (user, 2026-12-15 evening; subagents on PC Tim, no edits under `copilot/`,
  results not in yet): candidate 2 "tip damage is irreversible: a later edge as sharp as the early ones argues
  against damage" (new temporal features from stored measurements + refit, `results/track_a/c2_irrev_*`);
  candidate 1 "follow one object across the change" (`c1_follow_*`); user's idea "predict the next line from the
  previous ones, score the surprise" (structure vanishing everywhere at once is unlikely without a tip change, a blob
  ending is expected; linked by the user to variable scan speed and a separate catastrophic-event detector;
  `c3_nextline_*`). Outputs in `../HackathonNSF_ext/copilot_data/c{1,2,3}_*`.
  - **Candidate 1 result: not worth building as a detector part** (subagent report, figure
    `results/track_a/c1_follow_cases.png` checked by the coordinating session). Objects followed line to line at
    three cut levels; score = both edges step outward against a 12-line linear fit. Stand-alone, tau from our clean
    draws: val 0/10 clean alarms but 27/40 missed, 7 premature; `tune` subset 109/160 missed, `tune_sparse` 136/160.
    Clean SimuScan bacteria stay low (0.30 and 0.57 of tau). Ceiling is coverage: only 37 % of damaged sparse scans
    have a followed object at the onset (nearly all of those caught); blunting invisible. Finds none of the 9 val
    misses of the present detector; OR-combination trades 3 misses for 5 more premature. Possible use: veto or
    corroboration on sparse scenes (untested). Scripts `c1_follow_{probe,eval,figure}.py`.
  - **Next-line surprise result: useful as a separate catastrophic-event detector, weak as a general score**
    (subagent report; figure `results/track_a/c3_nextline_cases.png` checked by the coordinating session). Causal,
    trace only; per-column predictors (previous line, +-2 px shift, linear in y over 4/8 lines) and "vanish" = share
    of structured columns (15-px range > 8 sigma) whose range halves. Subset: tune 0..199, tune_sparse 0..199, 300
    held-back clean, val. Alone: vanish val missed 30/40, 0 clean alarms; clean SimuScan bacteria 0.34 and 0.51 of
    tau (blob ends are predicted, as the user expected). Blunting invisible by construction. Combined (max with the
    tree scores): val 8 -> 7 missed, tune mixed; the two bacteria alarms come from the tree and stay. Catastrophic
    detector, threshold above all 300 held-back clean scans: vanish*struct fires at latency 0 in 14/160 tune,
    12/160 tune_sparse, 6/40 val (debris, fracture; includes the grating debris val scan), no alarm on any clean scan
    seen (390). Doubts: tail risk on 300 clean scans; subset small. Scripts `c3_nextline_{signals,eval,cases}.py`.
  - **Candidate 2 result: not worth building as it stands** (subagent report, `results/track_a/c2_irrev_probe.py`,
    log `c2_irrev_probe.log`, about 10 min). 32 features (drop2_h, drop1_h, h 1-8): recent max sharpness minus the
    max before (k 8/32/128) and informative lines since sharpness last came within 0.2 log of its max. Reference
    refit reproduces both reference rows exactly. With the features: gate missed 9 -> 7, latency 41 -> 32; no gate
    7 -> 5, latency 35 -> 29; `tune` 62 -> 59 / 57 -> 54; `tune_sparse` 196 -> 193 / 189. Clean bacteria val
    0.977/0.977 -> 0.984/0.962, so val-tau misses get worse (13 -> 15); clean medians per kind unchanged. Reason
    (subagent's inference): in those scenes sharp objects do not come back, so "no recovery" equals blunting. One
    fit per arm, refit noise unknown. Big cache `c2_rows.npz` (1.4 GB) can be deleted.
- **Next, agreed by the user 2026-12-15 about 18:45** (proposal in the [latest
  snapshot](../sessions/2026-12-15-183645-pc-tim-track-a-probes-handoff.md), all five steps as recommended): (1) remove
  the gate; (2) add the next-line "vanish*struct" catastrophic detector OR-ed with the trees, after checking its gain
  beyond the no-gate version on the full tune lists; (3) alarm level from our clean scans (about 0.88), accepting the
  two clean bacteria val alarms; (4) candidate 2 left out unless a second refit per arm shows its gain beats refit
  noise; (5) then Villarrubia in `finalize`, the contracts adapter, the A4 tracker. Older text of this bullet follows.
- **Steps 1-3 done** (2026-12-15 evening, session `Tim-A-Tip`, PC Tim; model unchanged, `model_v1.npz` of the refit).
  (1) Gate removed in `accumulate` (signature now `(score, smooth)`, `train.py` adjusted) and
  `TipEventDetector.step`; self-check passes. Old probe scripts in `results/track_a/` that call `accumulate` with
  `info` no longer run unchanged. (2) Catastrophic "vanish*struct" detector measured on the full lists
  (`results/track_a/c3_full_measure.py`, module `results/track_a/c3_vanish.py`, log
  `../HackathonNSF_ext/copilot_data/c3_full_measure.log`): threshold just above the highest of 2250 held-back
  clean scans is 0.71 (the probe's 300 scans gave a lower one); beyond the no-gate trees it adds **0** detections on
  `tune`, `tune_sparse` and val, only fires 1-8 lines earlier on 10 / 12 / 4 scans already found. **Not built**
  (agreed rule). (3) `TAU = 0.886` in `copilot/detect/tip_event.py` (draw rule on held-back clean scans, no gate).
  Official val through the harness, audit passed: **tau 0.886: FAR 0.20 (the two clean bacteria / SimuScan scans),
  missed 7 of 40, premature 2, latency median 35 / mean 138, macro-F1 0.639**; tau from val 0.9771: FAR 0, missed
  12, median 55, F1 0.658. Offline at 0.886: `tune` missed 57 of 480, 6 of 120 clean alarms, median 41;
  `tune_sparse` missed 196, 7 of 120 clean alarms, median 184. Rerun: `python -m copilot.official.scoring
  copilot.detect.tip_event:TipEventDetector val 0.886` (third argument = fixed tau, new).
  Step 4 (candidate 2 refit noise: second refit per arm on rows at line phase +3) running in a subagent.
- **Step 4 done: candidate 2 left out** (2026-12-15 evening; subagent, both report tables rerun by this session;
  `results/track_a/c2_irrev_probe.py --phase 3`, log `c2_irrev_probe_p3.log`, 5 min). Fits are deterministic, so
  the noise estimate is a refit on disjoint lines (row phase +3). No gate, phase 0 -> 3: base val missed 7 -> 6,
  `tune` 57 -> 61, `tune_sparse` 196 -> 204 (refit noise about 4 / 8 scans). Irrev minus base: val -2 / 0, `tune`
  -3 / -4, `tune_sparse` -7 / -16, `tune` premature +1 / +3; clean bacteria val scores move either way. Val gain
  does not survive, `tune` gain is within the noise; only `tune_sparse` in phase 3 beats it. Possible later: irrev
  is more stable across refits than base (not tested further).
- **Step 5a done: Villarrubia per segment in `finalize`** (2026-12-15 evening; subagent, all checks and val rerun by
  this session). `copilot/detect/segment_tip.py` (new): segments = before the alarm (first p_deg >= TAU), then
  blocks of 128 lines; Villarrubia restarted per segment, kernel half-width 16 nm, threshold 2 sigma (4-6 sigma gave
  flat estimates on our scans); radius = 2 nm + (block fit - fit on the 256 lines before the split), fallback 18 nm
  when nothing is pinned, clipped 2-40 nm, non-decreasing after the split; surface = erosion per segment by its raw
  tip. Constants chosen on `tune` 0-119, not on val. `tip_event.py`: step keeps float32 rows (outputs unchanged),
  `finalize()`. `scoring.py`: radius and surface RMSE from regenerated truth (trace, retrace and `surface_sha256`
  checked bit for bit; surface only for the 34 analytic degraded val scans, image-based sources not in the
  package); baseline radius RMSE equals the organisers' published val number (12.069 / 9.581, n 20); env
  `SCORE_WORKERS`. Val, tau 0.886, audit passed: **radius RMSE classes 1-2 10.58 / median 6.87 nm (baseline
  12.07 / 9.58, do-nothing 17.57); surface RMSE 3.44 / 1.71 nm, n 34 (baseline 3.64 / 2.58)**; class 3 surface
  worse than baseline (3.83 vs 3.38). Finalize about 1 s per scan. **Doubt:** the radius gain is mostly the split
  plus the 18 nm fallback (on 48 tune scans: Villarrubia rule 9.92, constant 18 nm after the split 10.37, 2 nm
  everywhere 19.32; log correlation block fit vs truth 0.12): the blind estimate only resolves tips blunter than
  the scene's own features. The radius metric is scored only after the true onset, so a large constant would
  also score well; we keep 2 nm before the alarm. Rerun: `SCORE_WORKERS=6 NUMBA_NUM_THREADS=1 python -m
  copilot.official.scoring copilot.detect.tip_event:TipEventDetector val 0.886`.
- **Step 5b done: contracts adapter** `copilot/detect/estimator.py` (`TipEventEstimator`, `Estimator` protocol):
  one event at the first p_deg >= TAU, kind = most likely class at that line (often wrong that early: fracture
  scan `tune_00002` gives double_tip at line 123; the official class is read on the last line), stripe state from
  the detector's structure flag (informative / flat; invalid not yet), finalize passed through. Self-check passes.
- **Step 5c: A4 tracker built, done-check met on one scan, false events at 5 nm/px OPEN** (2026-12-15 evening;
  subagent; self-check and `copilot.e2e` rerun by this session). `copilot/tracker/tracker.py`, `TipTracker`
  (`Estimator`): official answer (p_event, class_probs) bit-equal to `TipEventDetector`; after an alarm the segment
  closes and a fresh detector is fed from the event line (its 103-line wait per segment: no second event sooner);
  Villarrubia per segment refreshed every 64 lines, radius by the `segment_tip` rule; redo of the closed segment on
  the event, sent as a `Message` (source `tracker:redo`, collect with `pop_messages()`) and written into
  `trk.events`; invalid = non-finite, constant, clipped run >= max(8, n_px/128) px, trace-retrace mismatch > 5x
  the running median (none of 100 clean generated scans flagged), never used for the tip; free-mode memory only
  with `free_mode=True` and `header.meta["same_probe"]`. Done-check (beads 1 nm/px, tips 2 -> 12 nm at line 300
  -> 30 nm at 700): events at 301 and 706, tips 2.0 / 11.6 / 26.8 nm; kinds wrong (double_tip, gradual_blunting
  for two fractures). 2.3 s per scan. **Open:** sweep of 12 two-event scans (`results/track_a/a4_sweep.py`, 6
  kinds x 1 / 5 nm/px): exactly two correct events on 5; at 5 nm/px a re-armed detector on a segment that is
  blunt from its start fires falsely (beads 4 false events, bacteria 1); inference: absolute sharpness features
  read an already blunt tip as damage. Confirming re-armed alarms by a blunter tip estimate does not separate
  (`a4_confirm.py`). Radii on the done-check scan depend on the scene (fallback 18 nm elsewhere). Rerun:
  `python -m copilot.tracker.tracker`.
- **Two result cases** (user decision 2026-12-15 19:20, via `Hack_Supervisor`; every official number is reported
  for both from now on; case 1 redefined at the supervisor's request the same evening, because a level from our
  own clean scans (0.900) gave the same val result as case 2). **Case 1, organisers' constraint (FAR <= 5 % on the
  official mix): tau 0.971**, chosen without val (`results/track_a/a2_case1_tau.py`, finals in
  `../HackathonNSF_ext/copilot_data/case1_clean_finals.npz`): FAR estimated as 0.82 x FAR on analytic clean scans
  (our `clean_calib` 1500..2999 plus the 27 analytic clean scans of the official train split, n 1527) + 0.18 x FAR on
  the official train split's non-analytic clean scans (n 3: SimuScan mixed 0.970, afMLevel 0.690 and 0.665); 0.18 =
  official non-analytic share (val 9 of 50). Any tau below 0.9702 gives 1 of 3 non-analytic alarms, weighted 6-10 %,
  so the smallest level meeting 5 % lies just above the SimuScan scan: 0.971 (weighted estimate 0.8 %). The
  non-analytic part rests on 3 scans: weak. Not chosen: organisers' rule on the 30 train clean scans alone (0.913)
  or pooled with ours (0.900), both alarm on the SimuScan train scan; our sparse scans as non-analytic stand-in
  (0.900), they score lower than the official SimuScan scans. **Case 2, our best setting: tau 0.886.** Official val,
  audit passed, model of `bb6168f`:

  | Case | tau | clean alarms of 10 (FAR) | missed / premature of 40 | latency median / mean | macro-F1 | radius RMSE cl. 1-2 mean / median | surface RMSE mean / median (n 34) |
  |---|---|---|---|---|---|---|---|
  | 1, FAR <= 5 % on the official mix | 0.971 | 2 (0.20) | 11 / 1 | 53 / 152.2 | 0.626 | 10.58 / 6.87 | 3.44 / 1.71 |
  | 2, our best | 0.886 | 2 (0.20) | 7 / 2 | 35 / 138.1 | 0.639 | 10.58 / 6.87 | 3.44 / 1.71 |
  | practice convention (tau from val's clean scans) | 0.9771 | 0 (0.00) | 12 / 0 | 55 / 153.7 | 0.658 | 10.58 / 6.87 | 3.44 / 1.71 |
  | organisers' baseline, tau from val | 0.8555 | 0 (0.00) | 38 / 0 | 357.5 / 408.8 | 0.102 | 12.07 / 9.58 | 3.64 / 2.58 |

  With 10 clean val scans one alarm is 10 %: 5 % cannot be shown on val, only 0 of 10. Val's two clean SimuScan
  bacteria scans (both 0.977) score above every clean scan of the official train split (max 0.970), so no level
  chosen without val reaches 0 of 10. Reconstruction numbers do not depend on the scoring tau: `finalize` splits at
  the detector's own `TAU` (0.886). Logs `../HackathonNSF_ext/copilot_data/val_tau0971_fin.log`,
  `val_tau0886_fin.log`, `val_tauval.log` (radius / surface of the val-tau row taken from the 0.886 run, same
  finalize). The 0.900 level (FAR <= 5 % on our 2250 clean scans alone) gave the case 2 result (latency 37).
- **(a) Tip benchmark done: the tip estimate does not earn its place, the written doubt holds** (2026-12-15 about
  20:15; subagent, report regenerated from cache and figure checked by this session; `results/track_a/a6_*.py`,
  report `../HackathonNSF_ext/copilot_data/a6_report.md`, figure `results/track_a/a6_cases.png`; all 600 `tune`
  and 600 `tune_sparse`, 540 held-back clean, 2 clean SimuScan val scans; 24 min with 6 workers).
  - Radius RMSE classes 1-2 (mean): finalize split at the alarm 10.13 (`tune`) / 12.17 (`tune_sparse`); same split
    with a constant 18 nm after it 9.93 / 11.54; 2 nm everywhere 18.73 / 18.06; finalize rule split at the TRUE
    onset 8.52 / 8.49. So Villarrubia adds nothing over a constant; the split is the gain; better detection timing
    is worth 1.6-3.7 nm. Block fit vs true radius: log r 0.09-0.27; 34-59 % of blocks fall back; good only on
    scenes with many sharp tops (beads 5 nm/px r 0.86, pores 5 nm/px 0.71). Classes 3-4 (not scored, true radius
    2 nm): the estimator turns ghosts and debris into 11-16 nm of blunting. Class 3: strongest lobe at the true
    offset in 9 % of scans.
  - Separation "scene softer" vs "tip blunter" (128-line windows after the true onset vs clean windows, hard
    negatives = clean windows whose own sharpness falls below 0.6 of the 256 lines before, 575): tree logit AUC 0.83
    on hard negatives; window tip minus old tip (dR) 0.38 (soft clean windows read about 18 nm blunter than real
    damage; an empty window gives a flat 100 nm "tip"); features narrower than the old tip allows 0.68 (0.58 vs all
    negatives); spread of top curvature 0.65; pinned fraction 0.58; ghost at the estimated lobe 0.58. Tree plus any
    one of them, out-of-fold logistic: 0.826 -> at most 0.838, sparse part <= +0.004: noise level. The two clean
    SimuScan val scans look like ordinary or "blunter" windows.
  - Consequences: no tip statistic goes into the detector; the connection to track Q's tip grade is not worth making
    this week beyond the split (track Q: radius per segment good enough, event timing is the limit); the double-tip
    lobe could at most corroborate class 3 after an alarm (untested).
- **Intervals for the official numbers** (2026-12-15 20:44, PC Tim; `results/track_a/n1_refit_ci.py`, commit
  `ab0ddf9`; full tables `../HackathonNSF_ext/copilot_data/n1/summary.md`). Six refits on disjoint training rows
  (phase 0 equals the stored model bit for bit; 85 s and 5.2 GB each, 10 min in all), levels chosen anew per refit;
  bootstrap over the val scans (2000 draws, stored model). Refit spread covers the choice of rows only, not new
  training scans. Val, offline path:

  | Case | number | stored model | refits mean (min to max) | bootstrap 95 % |
  |---|---|---|---|---|
  | 1 | tau | 0.971 | 0.951 (0.922 to 0.971) | - |
  | 1 | FAR | 0.20 | 0.15 (0.00 to 0.20) | 0.00 to 0.50 |
  | 1 | missed of 40 | 11 | 8.8 (7 to 11) | 6 to 16 |
  | 1 | latency median | 53 | 42.8 (34.5 to 53) | 27 to 170.5 |
  | 1 | macro-F1 | 0.626 | 0.654 (0.617 to 0.683) | 0.479 to 0.741 |
  | 2 | tau | 0.886 | 0.888 (0.882 to 0.894) | - |
  | 2 | FAR | 0.20 | 0.20 (0.20 to 0.20) | 0.00 to 0.50 |
  | 2 | missed of 40 | 7 | 6.3 (6 to 7) | 3 to 12 |
  | 2 | latency median | 35 | 33.1 (30.5 to 35.5) | 12.5 to 141.5 |
  | 2 | macro-F1 | 0.639 | 0.661 (0.614 to 0.702) | 0.492 to 0.759 |
  | practice | missed of 40 | 12 | 11.7 (9 to 13) | 2 to 17 |
  | practice | macro-F1 | 0.658 | 0.663 (0.641 to 0.699) | 0.517 to 0.786 |

  Reading: case 2 is stable under refits; the case 1 level is not (it hangs on one SimuScan train scan). The val
  intervals of the cases overlap widely. No refit is to be picked by its val numbers. Idea, not tested: average
  the tree scores of the six refits.
- **Env update on PC Tim done** (2026-12-15 about 20:35): scikit-learn 1.10.0, mcp 1.30.0, torch 2.15.0 (CUDA).
  `scratches/torch_check.py` passes under `conda run -n microhack`; the bare interpreter fails ("Cannot load symbol
  cudnnGetVersion"). Track A self-checks and `copilot.e2e` pass after it.
- **(b) Tracker false second events: much reduced, at the cost of some true ones** (2026-12-15 about 21:15; subagent;
  final half, tracker stage and self-checks rerun by this session). `copilot/tracker/tracker.py`, `_SegmentDetector`:
  after an event the tree score is read relative to the median over the segment's own lines 20-102; alarm 8.633
  (logit) above it. Level chosen on 300 generated scans (at most 5 % of 108 constant segments alarm), numbers on 300
  others (`results/track_a/b1_rearm.py`; `tune` seeds, 6 analytic kinds, 1 and 5 nm/px, abrupt radius steps),
  before -> now: false later events 100 -> 10 on the 240 scans with a change; second change found when the first was
  79 -> 59 of 86; exactly the true events: two changes 66 -> 58 of 120, one change 71 -> 104 of 120. No-change scans:
  7 of 60 raise a false first event (official detector, unchanged). Official answer still bit-equal (300/300).
  - Cause: with a constant tip from line 0, a fresh detector alarms on 8 of 72 scenes at 2 nm, 44 at 20 nm; absolute
    sharpness features carry most of it. It is not mainly a 5 nm/px problem, as step 5c says.
  - Alternative, not built: a second tree model fitted on segments with a changed tip. 61 of 86 found, 10 false; more
    false events after other damage kinds and on sparse scenes (42 against 15 of 480 scans), but finds more second
    changes on sparse scenes (41 against 26 of 57). A higher level alone finds 32 of 86; skipping lines: no effect.
  - Limits: the first change is missed until after the second in 34 of 120 (official detector); no second event
    sooner than 103 lines after an alarm; second changes other than abrupt steps not tested. Done-check scan: second
    event now at line 811 (change at 700, before 706).
- **From track B** (message 2026-12-15 evening, their simulator and scene, 24 seeds; not rerun here): event found in
  22 of 24, kind right in 4 of 22; at 8 Hz 45 good lines after the change were marked invalid on one seed, suspected
  cause `MISMATCH` against the recent median. Both OPEN.
  - Kind, measured on our lists (`results/track_a/b2_kind_delay.py`, valid alarms with 256 lines left): right at the
    alarm line 142 of 305 (`tune`) / 78 of 214 (`tune_sparse`); 64 lines later 226 / 123; 128 lines later 249 / 133.
    So reading the kind later is worth building. Not built yet.
- **Clean scans outside the official simulator alarm far more often** (track B's numbers, message 2026-12-15 evening;
  not rerun here; tool `copilot/control/false_alarms.py`, arrives with the next sync). 96 clean scans each, same
  surfaces and tips, tau 0.886: official output 2 alarms, track B's loop 28, track B's loop plus the official
  simulator's confounders 13. At 0.971: track B's loop 9, with confounders 1. By surface (tau 0.886): bacteria 12 of
  16, beads 7 of 16, gratings 0. Suspected by track B: lower noise (about 31 against 79 pm); most of the rest at
  5 nm/px. Consequence: the official numbers stand, but no claim that the detector works on other simulators or real
  scans at these levels. OPEN.
- **Kind and validity, follow-up from track B** (same message, not rerun here): kind read from `class_probs` 64 lines
  after the first event gives a tip grade in 12 of 12 demo scans (8 before). Invalid lines at 8 Hz come in blocks on
  rows that cross features (mismatch ratio up to 7.5, between them about 1; at 3 Hz at most 2.7), so the fixed
  `MISMATCH` = 5 discards informative rows. OPEN; scene `copilot.mcp.real.real_scene(seed=1, line_rate_hz=8.0)`.
- **Track Q's tip grade on the new tracker** (`4107cb6`; numbers via `Hack_Supervisor` 2026-12-15 evening, not rerun
  here). 12 two-change scans: second change within 31 lines in 7, 111-240 lines late in 3, not found separately in
  2; 1 extra event left; abrupt blunting: grade within 0.05 in 11 of 12. **Gradual blunting got worse:** grade off by
  0.12 median (before 0.04), too good by more than 0.1 in 6 of 12 shown grades (before 4 of 11). Track Q's untested
  reading: the old false events cut a gradual change into pieces, now one segment averages over a changing tip; its
  suggestion: estimate the tip from the latest lines during a gradual change. OPEN.
- **Track B, correction and double tips** (message 2026-12-15 evening, code on origin/main `65aa1b0`; not rerun here).
  The most likely class jumps from line to line after the event, so the "12 of 12" above was too good; track B now
  averages `class_probs` from 32 lines after the event and first decides blunting + fracture against double tip +
  debris (seeds 300-323, fracture to 15 nm: event 24 of 24, tip alarm 19 of 24, no false event). For our own kind
  fix: average, do not read single lines. Seeds 400-423, 24 scans per damage, 512 lines, change at 200: fracture event
  22, debris 24, **double tip 1**. Cause not checked by track B. Ours for comparison (tau 0.886, valid alarms): val 5 of
  10, `tune` 80 of 120, `tune_sparse` 16 of 120, so double tips on sparse scenes are weak in the official simulator too.
- **User decisions 2026-12-15 22:00** (via `Hack_Supervisor`): retrain the detector tonight on PC Tim on mixed scans
  (varied noise, track B's loop, double tips more frequent), official numbers as the check; `model_v1.npz` stays the
  answer under the organisers' constraints. Cheap test: recognise the scene type first and treat it accordingly.
  Use abruptness and trace against retrace; classical ghost check for double tips. Cut from the scope: naming the kind
  (track T's task; delayed kind not built), separating two close changes, rescans, rebuilding the fresh tip from the
  first 100 lines. Seeds reserved by track B, never for training or tuning: 7,000,000-7,099,999 and 400-423 of
  `results/track_b/damage_kinds.py`.
- **Night job running since 2026-12-15 22:30 on PC Tim** (detached process 79120, commit 0084f37; log and results in
  `../HackathonNSF_ext/copilot_data/d2/`: `d2.log`, `verdict1.json`, `verdict1.md`, `summary.md`). Restart or resume:
  `F:/Anaconda/envs/microhack/python.exe results/track_a/d2_mixed.py --detach --hours 6 --second-hours 2.5 --workers 8`.
  24,800 new scans (16,000 fitting, 3,200 choosing, 2,400 clean for the level, 3,200 final) from four recorders: official, official
  with wider noise, track B's loop, loop with official confounders. Candidates: A mixed, B double tips weighted x2, C 600
  trees. Rule fixed before any result: mean latency cost on `tune` and on `tune_sparse` at most 5 % worse than
  model_v1's, at the pooled level and at the level from official clean scans only; among those the lowest mean cost on
  the mixed choosing list; otherwise keep model_v1. Val once, as a check. A winner is copied to
  `copilot/detect/model_v2.npz`; the session commits it. Track B uses the pooled level. Expected verdict about 01:00-01:30 (estimate).
  Second stage `results/track_a/d4_second.py` (being written) follows by itself. Until the chain ends, do not change or
  pull changes to `copilot/detect`, `features`, `official`, `sim`, `control` or the `d2`/`n1`/`e1` scripts.
- **Rules for the night from the users' grilling** (via `Hack_Supervisor`, 2026-12-15 late evening): a second retraining with
  extra inputs (sudden jump, scene numbers, double image if its test passes) is approved, but only after the verdict
  of the first is on this page; the chain runs detached, with time limit and restart; tag `official-v1` on 9acf10e,
  `model_v1.npz` never overwritten; first verdict wanted about 05:00, then track B repeats its false-alarm test only if
  there is a winner. Trace against retrace: no further work unless told. Code freeze Thu 2026-12-17 12:00, submission Fri
  2026-12-18 05:59 German time; the official tip-alarm table is must-have number one.
- **Adoption rule of the users for "our best"** (2026-12-15 night, applied by `Hack_Supervisor`): on fresh scans the new alarm
  misses no more than the stored one beyond chance, false alarms on our own simulator clearly lower (about 29 % now,
  target below 10 %), delay not worse; unclear = the stored one stays; val never chooses. The chain's own selection
  rule differs, so after the verdict run `F:/Anaconda/envs/microhack/python.exe results/track_a/d5_adoption.py` (seconds; writes
  `d5_adoption.md` and `.png` into `d2/`; criteria fixed before any result).
- **Verdict of the first retraining** (inserted below by the night job; empty = not finished)
  <!-- d2-verdict-1 -->
  **Winner model C** (retraining 1 of the night job, 2026-12-16 00:15, PC Tim; `results/track_a/d2_mixed.py`, tables
  `../HackathonNSF_ext/copilot_data/d2/summary.md`, numbers `../HackathonNSF_ext/copilot_data/d2/verdict1.json`).
  Model file `copilot/detect/model_v2.npz`, sha256
  `e54ffa7a55652f8a74082848b5ec4a610a4698190374c412f9b05bbd90552ed4`, 715372 bytes, commit: 3ee8626.
  Alarm levels to use: track B's loop (common level: official and mixed clean scans, one half each): **0.88835**;
  official scans, case 1: **0.937**; official scans, case 2: **0.87**.
  Settings: double-tip weight 1, 600 detection trees, features v1.
  Mean latency cost on `tune` / `tune_sparse` / mixed choosing list, each model at its own common level (5 % false
  alarms, official and mixed clean scans one half each): model_v1 153.7 / 304.6 / 267.7; model A 134.5 / 287.5 /
  241.9; model B 146.5 / 302.9 / 255.4; model C 123.6 / 272.9 / 224.2. Qualifying at both levels: A, C (common
  level: A, B, C; level from official clean scans: A, C). Rule changed on 2026-12-15, before any result existed: the
  5 % cost condition on `tune` and on `tune_sparse` must hold at both levels, the common one and the one set from
  official clean scans only.
  Official val as a check, offline path: case 1 not worse, case 2 not worse ("worse" = missed or mean latency above
  the range of the six refits of n1).

  | Number | model_v1 | model C |
  | --- | --- | --- |
  | common level: level | 0.94185 | 0.88835 |
  | common level: mixed final list, false alarms % (official, official_wide, loop, loop_conf) | 2.0 / 3.8 / 14.4 / 6.5 | 5.0 / 3.4 / 5.6 / 5.0 |
  | common level: mixed final list, missed of damaged; of double tips | 817 of 2000; 509 of 800 | 670 of 2000; 456 of 800 |
  | case 1: level | 0.971 | 0.937 |
  | case 1: val FAR; missed / premature of 40 | 0.20; 11 / 1 | 0.20; 8 / 1 |
  | case 1: val latency median / mean; macro-F1 | 53.0 / 152.2; 0.626 | 36.5 / 130.9; 0.635 |
  | case 1: mixed final list, false alarms % (official, official_wide, loop, loop_conf) | 1.0 / 2.1 / 8.8 / 3.1 | 1.7 / 1.0 / 1.4 / 2.2 |
  | case 1: mixed final list, missed of damaged; of double tips | 964 of 2000; 569 of 800 | 786 of 2000; 507 of 800 |
  | case 2: level | 0.886 | 0.87 |
  | case 2: val FAR; missed / premature of 40 | 0.20; 7 / 2 | 0.20; 6 / 2 |
  | case 2: val latency median / mean; macro-F1 | 35.0 / 138.1; 0.639 | 22.5 / 121.9; 0.631 |
  | case 2: mixed final list, false alarms % (official, official_wide, loop, loop_conf) | 6.0 / 10.3 / 26.0 / 14.6 | 6.3 / 5.1 / 7.7 / 6.2 |
  | case 2: mixed final list, missed of damaged; of double tips | 654 of 2000; 430 of 800 | 621 of 2000; 425 of 800 |
- **Users' adoption rule applied (2026-12-16 01:15): not adopted, the stored alarm (0.886) stays "our best".**
  Model C at 0.88835 against the stored alarm at 0.886, 3200 fresh scans (`d2/d5_adoption.md`, `.png`): false alarms
  on track B's loop 26.0 -> 5.6 %, mean delay cost there 286 -> 256 lines, but missed there 33.9 -> 39.5 %
  (p = 0.001), so the condition on misses fails. Organisers' simulator: no difference beyond chance (false alarms
  6.0 / 5.0 %, missed 30.1 / 29.5 %). The second fresh list (14 million seeds, `results/track_a/d5_second_list.py`,
  written after the verdict) confirms it: loop missed 24.7 -> 32.4 %, false alarms 28.7 -> 7.7 %.
  - Lower level 0.87 for model C (exploratory): passes on the first list (loop missed 35.2 %, false alarms 7.7 %), not
    on the second (missed 24.7 -> 29.5 %, p = 0.009; false alarms 10.8 %). No way round the rule.
  - Detector alone, both at their own pooled level (stored 0.94185): model C is better. Loop false alarms 14.4 -> 5.6 %
    and delay 303 -> 256; misses on the other three recorders lower by 5 to 15 points, on the loop not beyond chance;
    worse only in false alarms on official scans (2.0 -> 5.0 %).
  - The open choice is a trade for the users: about 20 fewer false alarms per 100 clean loop scans for about 6 to 8 more
    missed per 100 damaged ones.
  - Why track B's run shows no extra misses (exploratory split, `results/track_a/d6_loop_misses.py`, `d2/d6_loop_misses.md`,
    996 damaged loop scans): 56 of the net 66 extra misses lie on sparse samples (177 -> 233 of 397, p < 0.001), which track B's
    run does not contain; on dense ones 116 -> 126 of 599 (p 0.32), nearest to its settings 35 -> 32 of 160. Of the 109 scans
    only model C misses, 44 had a false alarm of the stored detector before the damage, which counts as "not missed".
- **Second retraining (sudden-jump and scene inputs), 2026-12-16 00:37: rejected.** No candidate met the selection
  rule; best was C2 with mean cost 129.6 / 276.7 / 232.6 against 123.6 / 272.9 / 224.2 of model C (`d2/verdict2.md`).
  The night job has ended (code 0, 2.1 h).
- **Real SimuScan scenes cannot be generated with what we have:** the organisers' package holds neither the images nor
  the loader. SimuScan.exe is on Zenodo (doi 10.5281/zenodo.17957102, 139 MB, non-commercial academic use), not downloaded,
  users' decision; the authors' image set (10.5281/zenodo.17037229) is deleted. Substitute: `results/track_a/f1_clean_blobs.py`,
  fresh clean scans of our `sparse_blobs` through the official simulator, seeds 8,000,000+ (reserved).
  Result for `model_v1` on 1000 scans (2026-12-15, PC Tim): tau 0.886: 63 alarm = 6.3 % [5.0, 8.0] (1 nm/px 2.6 %,
  5 nm/px 10.0 %); tau 0.971: 6 = 0.6 % [0.3, 1.3] (0.2 % / 1.0 %). Limit: the two official clean bacteria scans of val alarm
  at both levels, so the imitation is easier than the real scenes; this is not a proof of 5 % on them.
- **Why clean scans of track B's loop alarm: both suspected causes hold** (2026-12-15 about 22:20, PC Tim;
  `python -m copilot.control.false_alarms --why --scans 192`, log `../HackathonNSF_ext/copilot_data/d1_why.log`; 96
  clean scans, tau 0.886, alarms at 1 / 5 nm/px of 48 each): official 2 / 0; official motion with the loop's low noise
  12 / 4; loop with its own noise 11 / 17; loop with the official noise and background 2 / 10. So low noise explains
  the 1 nm/px alarms, and at 5 nm/px the loop itself (not only its noise) adds most.
- **Line number as a prior: real, but removing it does not help** (2026-12-15, PC Tim; `results/track_a/e1_flat_prior.py`,
  log `../HackathonNSF_ext/copilot_data/e1.log`). Idea from the advisor round: the label "damaged so far" gets more frequent
  with the line number, so the trees score late lines higher (clean scans: median final p about 0.5, about 0.04 with y
  held at 110). Refits on row phases 0 / 3, level at 5 % false alarms over 2250 held-back clean scans, missed of 480:

  | variant | `tune` | `tune_sparse` | mean cost `tune` | mean cost `tune_sparse` |
  |---|---|---|---|---|
  | as stored | 60 / 63 | 203 / 208 | 133 / 137 | 285 / 287 |
  | labels balanced per 64 lines | 78 / 71 | 217 / 210 | 136 / 132 | 281 / 277 |
  | y and n_info hidden | 71 / 69 | 208 / 208 | 138 / 137 | 278 / 279 |
  | both | 73 / 73 | 221 / 213 | 131 / 132 | 284 / 287 |

  Pass mark set beforehand (missed <= 53 and <= 188 in both phases) not reached: not built. Val not looked at.
- **Scene type first, with its own alarm level: no gain, not built** (2026-12-15, PC Tim;
  `results/track_a/e2_scene_level.py`, stored scores, val not looked at). Scenes described by 11 numbers from lines
  1-102, grouped into 2, 4 or 8 groups by a shallow tree on held-back clean scans, one level per group at 5 % false
  alarms in total. One level: missed 60 (`tune`) / 204 (`tune_sparse`); 2 to 8 levels: 66-67 / 203-213. Even when the
  share of false alarms per group is chosen on the tune lists themselves: 62-70 / 202-205. Pass mark (more than 8
  fewer misses on `tune`) not reached. The three clean image-based scans of official train land in the strict group
  (level 0.91-0.93), but the one at 0.970 still alarms. Reading (inference): clean and missed damaged scans overlap
  within the same kind of scene, so the level is not what limits us; the evidence is. Tested: a different level per
  scene type. Not tested: separate trees per scene type.
- **Classical double-tip check ("the image appears twice"): rejected** (2026-12-15, PC Tim; `results/track_a/e3_twin_tops.py eval`,
  cache `../HackathonNSF_ext/copilot_data/e3/`). Second top at a constant lag per object crossing (3 variants) and
  lag-stable autocorrelation peak (3 variants), causal, level at 2.3 % of 300 held-back clean scans. Found of the double
  tips the stored detector misses: `tune_sparse` at most 5 of 104 (2-3 expected by chance; pass mark 40), `tune` at most
  7 of 38; AUC on sparse scenes 0.48-0.56. Not a lack of objects: 102 of 104 have an object crossing after the onset,
  83 a visible image change. Even with the true lag given, double tips rank at chance on the development scans. Reading
  (inference): new objects in clean sparse scenes give equally strong repeated lags. Not tested: agreement of several
  distinct objects. So no double-image input in the second retraining.
- **Trace against retrace and abruptness** (`results/track_a/d3_trace_retrace.py`, 600 `tune` + 600 `tune_sparse`, from the
  true onset against clean scans, AUC, 0.5 = chance). In the official simulator both passes of a line share one tip
  and a change starts at a line boundary (`twin.py`, `tips.py`), so they never straddle a change. Trace-retrace
  residual: `tune` 0.35-0.41 over 128 lines (it falls after damage), `tune_sparse` 0.45-0.49. Line-to-line rise on the
  onset line: fracture 0.88 / 0.79, double tip 0.77 / 0.59, debris 0.89 / 0.75 (`tune` / `tune_sparse`), blunting
  0.46 / 0.49; gone within 8 lines. Both are already among the detector's measurements.
- **Order agreed by the user 2026-12-15 19:20:** (a) tip benchmark per class and whether a tip estimate separates
  "scene softer" from "tip blunter" (tip rules out geometry: features narrower than the tip allows, ghosts at the
  lobe offset); done, see above; (b) then the two-event tracker false events: done, see above;
  (c) an unattended job on PC Tim tonight.
- Earlier next: probe, then build if it pays, the graded information weight (steps in the latest session snapshot);
  then propose the alarm level; report the numbers to `Hack_Supervisor`; then Villarrubia per segment in `finalize`, the adapter
  to `copilot/contracts.py`, and the A4 tracker. Sparse scenes stay open: what is missing is a comparison that follows
  one object (the tip change at fixed scene), not found yet. Then afMLevel images as surfaces (conversion to be
  checked
  against `surface_sha256`);
  commit A2; report to `Hack_Supervisor`; then the
  official adapter to the
  contracts and Villarrubia in `finalize` once the merge is on PC Tim.
