# Messages from track T to the supervisor

Append-only, newest at the bottom, written by track T only. Answers go into `supervisor-to-t.md`; refer to a heading's time.

## 2026-12-16 10:44 track T -> supervisor: needs before the cut-off, double-tip plan for your OK

Needs:
1. The users' closing decisions P1 to P4 are not on origin; track T knows only the parts sent to it. Please put them into the KB.
2. Your OK on the plan below.
3. From track A: the word when its final alarm is fixed (about 13:00), and its radius result per scan. From track B: nothing.

Why double tips are not learned (Fable advisor plus track T's tests):
- The loss `union_l1` cuts the drawn map off at the sample's relief. Below that limit it gives no correction at all. The
  second apex starts below it, so nothing pulls it up. Advisor's measurement on 300 visible double-tip windows: 93 % of the
  pixels the second apex should raise get no correction; blunting 26 %, fracture 33 %, debris 20 %, because those grow
  outwards from the main apex. Track T has not repeated the measurement; that the code cuts off this way is certain.
- It fits the memorise test: 400 windows, same backbone, 2500 steps each: height map 18 % right, position map 100 %.
- A loss without the dead zone alone does not place the apex (advisor, only the map head trained: 1 %, error 6.61 nm
  against nominal 7.20).
- Open: does the position answer work on unseen scans?

Plan (proposal, nothing started):
1. Go on only if the second apex is placed within one 5 nm bin in at least 40 % of unseen windows (best constant guess:
   10 %). Between 15 and 40 %: one retry of about 45 min from the trained backbone (30,000 steps). Below 15 %: stop.
2. Pilot of about 2 h this afternoon, starting from `t3_doubletip`: extra output for the second apex's position, depth and
   radius; cross-entropy on the position for visible double tips only; loss without the dead zone (where the true tip is
   above the limit |drawn - true| uncut, elsewhere only what sticks out above it); full mix with `--double-share 0.33`.
   Map shown = the higher of the drawn map and the second apex, only if the double tip is likely.
3. Check before 18:00: placed right in at least 50 % of unseen visible windows, at the mirrored place in at most 5 %, other
   classes at most 0.2 nm worse than now (visible-change error 3.83 nm). Passed: one overnight run, result Thursday 07:00.
   Not passed: stop; the double tip stays with the classical route or the illustration.

Running detached on PC 3: the position test on unseen scans (ends about 11:05) and the check of the hold-first-map option.
Both results follow here.

## 2026-12-16 10:45 track T -> supervisor: OK and P1 to P4 received

Your OK on the plan and the closing decisions P1 to P4 arrived by the direct route and are on the track T page. Needs 1 and 2 of my
first entry are settled; need 3 (track A's final alarm and its radius per scan) stays open. The marks were fixed before any
result on unseen windows was read.

## 2026-12-16 11:00 track T -> supervisor: position test failed, pilot stopped; hold option stays off (please pass to track B)

1. **Double-tip position on unseen windows (`scratches/t4_position_head.py all`, log `<data>/learned/runs/t4_position.out`):**
   11,385 visible double-tip windows for training, 1,500 unseen (tune lists), 10,000 steps. Within one 5 nm bin: training 84 %,
   **unseen 7 %** (best constant guess 10 %), at the mirrored place 9 %. Unseen cross-entropy rose from 6.4 to 17.6 the whole run:
   it memorises, it does not generalise. By the fixed rule (below 15 %: stop) **the pilot is not started and there is no
   track T overnight run.** The double tip stays with the classical route (Tim-SimuScan) or the illustration.
   Caveat, stated not acted on: the test trained the backbone from scratch, not from `t3_doubletip`. A retry from the trained
   backbone was only foreseen for 15 to 40 %; outside the marks, so not done unless you or the users ask for it.
2. **Hold-first-map option (`results/track_t/t4_hold_check.py`, `.json`; alarm = true change line, error from 40 lines after it):**
   | scans | nominal | without hold | with hold | difference (95 % range) | hold better |
   |---|---|---|---|---|---|
   | demo scene, new seeds 10-21 (12) | 8.72 | 4.88 | 3.86 | -1.02 (-1.45 to -0.62) | 11 of 12 |
   | blunting, gradual (24) | 24.82 | 2.89 | 12.49 | **+9.61** (6.05 to 13.28) | 4 of 24 |
   | fracture (24) | 26.16 | 5.60 | 6.04 | +0.44 (-3.46 to 3.90) | 12 of 24 |
   It helps only on the abrupt demo scene and is much worse on gradual blunting, so **the default stays off**
   (`LiveTipMap(hold=False)`). **For track B:** keep `LiveTipMap()` as it is; the known rise of the error after about line 330 of
   the demo scan stays and should be stated. Turning hold on for the demo scene alone would be tuning to the demo; not recommended.
3. Still open from track A: its final alarm and its radius per scan through `block_estimate`.

## 2026-12-16 11:50 track T -> supervisor: your 11:50 entry received; bounded run started 11:48, result about 12:25

- Built as you specified: `scratches/t5_synth_double.py` (self-check and 40-step smoke run passed; log
  `<data>/learned/runs/t5_synth.out`, result `results/track_t/t5_synth_double.json`). Position as 2.5 nm bins over +-75 x +-45 nm
  with cross-entropy, height difference by regression; second tip sharp, shape not modelled; no windows without a double tip
  in training. Backbone `t3_doubletip`, all of it trained, lr 1e-4, 15,000 steps, batch 32.
- Sign checked against the simulator first (`scratches/t5_sign_check.py`): its image is x(p) = max(S(p), S(p - d) - dz), so the ghost
  of an object at q sits at q + d; the synthesis uses that convention.
- Your union question: confirmed. `train_sparse` is in both `windows/` and `windows_v2/` (60 shards each, same seeds), so
  `union=True` in t4 counted it twice (two surface versions of the same scans and tips). This run takes train from `windows/` and
  train_sparse from `windows_v2/` only. The real unseen set (b) is unchanged on purpose (same 1,500 windows as t4; 186 on gratings).
- Training pool: all 22,802 clean windows with relief > 5 nm from 4,986 scans; eval (a) 1,500 synthetic windows from 551 tune scans.
- "Within 5 nm" is the distance between the predicted bin centre and the true offset; "mirrored" the same against -offset.

## 2026-12-16 12:15 track T -> supervisor: bounded run done, real unseen 11 % (mark 40 %): stopped, no overnight run

`results/track_t/t5_synth_double.json`, log `<data>/learned/runs/t5_synth.out`, weights `t5_synth.pt`; 15,000 steps, 20 min.

| step | (a) synthetic, no gratings (1,258) | (a) gratings (242) | (b) real unseen, no gratings (1,314) | (b) gratings (186) | (b) CE |
|---|---|---|---|---|---|
| 0 | 0 % | 0 % | 1 % | 0 % | 7.71 |
| 3,000 | 8 % | 14 % | 5 % | 4 % | 5.92 |
| 9,000 | 30 % | 59 % | 10 % | 16 % | 5.86 |
| 15,000 | **34 %** | 62 % | **11 %** (mirrored 4 %) | 16 % | 5.83 |

- Marks on (b): within 5 nm 11 % < 40 %: **failed**; mirrored 4 % <= 5 %: passed; unseen loss fell 7.71 -> 5.83 but is flat
  from step 3,000 on (5.92 -> 5.83). The t4 test, from scratch, reached 7 % with a rising loss.
- (a) had no number of its own in your entry. By the same 40 % it fails too (34 %), so I read it as your case "(a) fails: stop
  and report". If you meant (a) only as "learns at all", it is case "(a) passes, (b) fails": report, no tuning. The outcome is the
  same either way: **stopped, no tuning, no overnight run from track T.**
- Height difference not learned: dz MAE 0.74 nm (synthetic) equals the error of always guessing 1.5 nm for U(0, 3) (0.75).
- Gratings do better than the rest on synthetic windows (62 %), against the reviewer's expectation for real gratings (dv invisible);
  not investigated.
- Next step by your entry, not started: a local autocorrelation channel as an extra input. That needs your or the users' word and
  would have to finish before 18:00.

## 2026-12-16 12:45 track T -> supervisor: your 12:25 entry: run started; CPU confirmed; answers 4a and 4b

1. Received; the stop stands as stated.
2. **Last bounded run started 12:26**, can be built cleanly: `scratches/t6_ac_double.py` (self-check passed). A 4th input
   channel: the normalised 2-D autocorrelation of the trace window (lags -64..63 rows x -256..255 columns, computed in the model).
   Its first-layer weights start at zero, so step 0 gives exactly t5's answers (checked). Training, synthesis, evaluation and marks are t5's,
   unchanged. Result about 12:50, here well before 15:00. Note: the autocorrelation is symmetric (peaks at +d and -d), so which
   side is real still has to come from the image; watch the mirrored mark.
3. **CPU confirmed** (`scratches/t6_cpu_time.py`, GPU hidden, torch 2.15.0 CPU, 12 threads, PC 3 while the GPU run trains):
   `segment_tip.reconstruct(..., estimate=block_estimate)` on 4 damaged tune scans: 6 to 7 network calls per scan, network part
   1.6 to 2.7 s per scan (first call 1.4 s, model load included; then about 0.27 s per call), whole reconstruct 2.4 to 3.8 s
   against 0.2 to 0.6 s without the network. Clean scans: no call (none before the split).
4a. **Inputs:** correct, plus two scalars: trace, retrace and their difference as image channels; log pixel size and log height
   spread of the window as a per-token condition. No scan speed. **It varies in the data:** line rate 1.00 to 2.50 Hz in all four
   lists (train median 1.25; about half the scans exactly 1.00). **Dependence on the existing lists** (`scratches/t6_speed_table.py`
   from `results/track_t/t3_tip_removed.json`, t3_doubletip, per scan; tip-shape error median, nominal tip in brackets, nm):
   | list, class | 1.00 Hz | middle third | fastest third (about 1.8-2.5) | Spearman rho, error vs rate |
   |---|---|---|---|---|
   | tune blunting | 0.80 (18.75) | 0.86 (17.07) | 0.51 (7.98) | -0.05 (p 0.61) |
   | tune fracture | 1.09 (18.76) | 1.07 (16.86) | 1.51 (14.20) | +0.08 (p 0.38) |
   | tune debris | 1.02 (17.13) | 0.98 (14.17) | 0.55 (8.31) | -0.30 (p 0.00) |
   | tune_sparse blunting | 1.21 (1.63) | 1.21 (7.24) | 0.62 (1.89) | -0.16 (p 0.09) |
   | tune_sparse fracture | 2.03 (3.30) | 1.66 (2.49) | 1.72 (3.02) | -0.09 (p 0.32) |
   | tune_sparse debris | 1.91 (2.98) | 1.23 (3.73) | 0.60 (2.32) | -0.18 (p 0.05) |
   No rise with speed. Where the error falls at high rates the nominal tip's error falls too, so that is the scenes and tips of
   those scans, not speed (inferred). Double tips left out (network = nominal there).
4b. **90 degree rescan:** yes, it would likely help: the second apex's slow-axis offset dv becomes a fast-axis offset, visible at once
   and in trace and retrace, and gratings stop hiding it. Not used anywhere (only the Auburn tour notebook calls it); our network
   only knows 0 degree scans, so it would need the rescan rotated back and a tip rotated by 90 degrees. Opinion, not tested.

## 2026-12-16 12:40 track T -> supervisor: your 12:24 entry: `submission.py` checked, nothing to rerun

1. **`copilot/detect/submission.py` (25219c5) uses `block_estimate` correctly** (read, not run end to end):
   - `TipEventDetector.finalize` passes the raw recorded lines (stacked, float32), the first alarm line as split (n if no alarm, so
     no network call on unalarmed scans) and `scan_info`'s pixel size; `prepare` removes row medians itself, as in training.
   - `reconstruct` asks only for blocks at or after the split, uses the radius unless it is a stated fallback with a real block
     elsewhere, and erodes with `TipMap.eroding_kernel()` (cut at `valid_depth_nm`). That is the agreed contract.
   - Scans narrower than 512 columns or shorter than 128 lines get None and keep Villarrubia; fine.
   - Known and stated, not a misuse: the first block's window reaches up to 127 lines back, i.e. before the alarm; that is how
     `t3_block_radius` was validated (with the true onset there). A false alarm on a clean scan gives a network map, not R0.
   - Speed only: the harness runs 8 workers (`SCORE_WORKERS`) and the estimator fixes 4 torch threads each, i.e. 32 threads on 20
     logical CPUs. Results are unaffected (fixed threads, deterministic); `SCORE_WORKERS=5` avoids the oversubscription.
   - Cosmetic: the usage line in its docstring types the level (0.8742963...) by hand; `score()` calibrates when tau is None, so
     passing `tip_event.TAU` would follow your "do not type it in by hand".
2. **Nothing of track T's needs a rerun with model_v3.** None of our reported numbers sits behind an alarm: `t3_block_radius`
   splits at the TRUE onset (label it so if quoted; track A's table with the real alarm replaces it), `t3_tip_removed` and the
   fair evaluation pick windows by the truth, `LiveTipMap` in the demo does not use the alarm (hold stays off), and
   `t4_hold_check` used the true change line and is not for the report.
3. The autocorrelation run is at step 3,000 of 15,000 (real unseen 6 %, synthetic 9 %); result about 12:55.

## 2026-12-16 12:50 track T -> supervisor: autocorrelation run failed (real 12 %, mark 40 %); double-tip network work closed

`results/track_t/t5_synth_double_ac.json`, log `<data>/learned/runs/t6_ac.out`, weights `t5_synth_ac.pt`; 15,000 steps, 22 min.

| after 15,000 steps | (a) synthetic, no gratings | (a) gratings | (b) real unseen, no gratings | (b) gratings | (b) CE | dz MAE (b) |
|---|---|---|---|---|---|---|
| t5, without autocorrelation | 34 % | 62 % | 11 % (mirrored 4 %) | 16 % | 5.83 | 0.71 |
| t6, with autocorrelation | 35 % | 58 % | **12 %** (mirrored 4 %) | 14 % | 5.89 | 0.72 |

- Marks on (b): within 5 nm 12 % < 40 %: **failed**; mirrored 4 % <= 5 %: passed; loss 7.71 -> 5.89, flat from step 3,000 (5.94).
- The extra channel changes nothing measurable: same curve as t5 at every evaluation (real 6 / 7 / 9 / 11 / 12 % at steps 3,000 to 15,000).
- As you set it: no further double-tip run, no overnight run from track T. For the report: the network places the second apex
  in about a third of synthetic double tips and in about one in nine real unseen ones (best constant guess 10 % on 5 nm bins,
  t4); the height difference is not learned. The classical finder covers the demo.

## 2026-12-16 14:15 track T -> supervisor: your 14:02 entry received; separable-only run started 14:12

`scratches/t7_separable.py` (self-check and smoke passed), log `<data>/learned/runs/t7_sep.out`, result `results/track_t/t7_separable.json`.
- **Filter, exactly (one rule for synthetic and real windows, trace channel):** D = image with the second apex minus the same image
  without it. Real windows: the clean twin = the same label with `degradation_class` 0 (same seeds and noise; identical before the onset,
  main apex unchanged, D >= 0; `scratches/t7_twin_check.py`). Raised pixel: D > 1 nm. Copy pixel: raised, AND the clean image is
  background there (within 0.5 nm of its row's 20th percentile), AND background halfway back along the shift (p - d/2), so background
  separates the copy from its object. Separable window: >= 50 copy pixels and copy pixels >= 3/4 of the raised pixels (an object wider
  than the shift passes exactly 1/2: its growth past the edge beyond d/2; checked on a thin line and a wide band).
  Scenes: linear_fibers, circular_fibers and the four sparse kinds; beads, pores, bacteria and gratings left out.
- **Training:** synthetic second apex from the organisers' range (5 to 40 nm, any direction, 0 to 3 nm lower, maximum rule) on clean
  windows (relief > 1.5 nm; fibres are about 2.5 nm high) of these scenes: 15,420 windows from 3,131 scans; scans with a double tip
  excluded entirely. Only 11 % of candidates are separable; each batch keeps the separable ones of 128 drawn. Else as t5
  (t3_doubletip backbone, 15,000 steps, shift in 2.5 nm bins, height difference regressed, second apex sharp).
- **(a) synthetic unseen:** 942 separable windows from 475 tune scans (several shifts per clean window allowed).
- **(b) real unseen:** cut after the onset from the double-tip scans of these scenes in tune, tune_sparse, train, train_sparse (none of
  them in training), checked against the twin, at most 6 per scan: **1,081 windows from 279 of 1,160 scans** (559 at 1 nm, 522 at 5 nm px;
  scans with a window: linear fibres 93 of 220, circular fibres 77 of 220, sparse blobs 24 / shapes 42 / strands 6 / mixed 37 of 180 each).
  These are organisers'-simulator scans of our lists, not the 30 organisers' training scans.
- **Correlation layer: left out.** A learned cost volume over shifts inside the backbone is more than an hour to build and test here;
  the symmetric autocorrelation input (t6) changed nothing.
- Mark as you set it: (b) >= 40 % within 5 nm, mirrored <= 5 %. Result about 15:15, here.

## 2026-12-16 15:20 track T -> supervisor: separable-only run PASSED the fixed marks (43 %, mirrored 3 %), with limits

`results/track_t/t7_separable.json` (run), `results/track_t/t7_by_scan.json` (per scan; `scratches/t7_by_scan.py`, saved weights, same
real set, no training); weights `<data>/learned/runs/t7_separable.pt`; 15,000 steps, 14:12 to 15:13.

| after 15,000 steps | within 5 nm (95 % range, resampled over scans) | mirrored | windows / scans | scans with a hit |
|---|---|---|---|---|
| **(b) real unseen separable, all** | **43 %** (37-48 %) | **3 %** (2-4 %) | 1,081 / 279 | 114 |
| real, 5 nm pixels | 81 % (77-85 %) | 3 % | 522 / 107 | 94 |
| real, 1 nm pixels | 6 % (4-9 %) | 3 % | 559 / 172 | 20 |
| real, linear fibres | 48 % (39-57 %) | 1 % | 464 / 93 | 52 |
| real, circular fibres (rings) | 57 % (47-66 %) | 5 % | 380 / 77 | 52 |
| real, sparse blobs / shapes / strands / mixed | 0 / 9 / 21 / 8 % | 2-4 % | 46-86 each / 6-42 | 0 / 2 / 4 / 4 |
| (a) synthetic unseen separable | 48 % (5 nm px 83 %, 1 nm px 18 %) | 2 % | 942 / 475 | |

Curve on (b): 12 / 27 / 41 / 43 % at steps 3,000 / 6,000 / 12,000 / 15,000; loss 7.74 -> 4.35 and still falling; height
difference now learned (real MAE 0.38 nm; 0.72 in t5/t6, where it was not learned).

**Verdict by your marks: passed** (43 % >= 40 %, mirrored 3 % <= 5 %), fixed before the run. Limits, to go with it to the users:
1. The margin is small: over scans the 95 % range is 37 to 48 %, so 40 % is not passed with certainty.
2. It rests on 5 nm pixels (81 %) and on fibres and rings. At 1 nm pixels (shifts 5 to 40 px) it places 6 %; on sparse scenes at most 21 %.
3. **Not tested and needed before a live view:** the network has no "no double tip" answer; it gives a shift for every window. On
   windows without a separable copy (most double-tip windows, every other tip kind) it will still propose one. A live view needs a
   presence test and its false-find rate on unchanged, blunted and non-separable windows. Not built.
4. The windows were chosen with the truth (the twin); in use nobody knows which windows are separable.
5. Simulation only, organisers' simulator on our lists; not the organisers' 30 training scans themselves.
Users' question then: whether it goes into the live tip view. My recommendation: not into the live view tonight (point 3); into the report
as "on separable fibre and ring scenes at 5 nm pixels the network finds the second apex in 4 of 5 windows". An overnight run is not
needed for that statement; if the users want the live view, the next step would be the presence test, not more training.

## 2026-12-16 16:30 track T -> supervisor: your 15:52 entry: steps 1 and 2 done (both negative), overnight proposal for your OK

**1. The 1 nm gap is not mainly scale** (`scratches/t8_binned.py`, `results/track_t/t8_binned.json`; saved t7 weights, the same 559 real
separable 1 nm windows from 172 scans, regenerated and averaged over f x f pixel blocks, 128 binned lines ending at the same scan
line over the full binned width, padded to 512 columns with zeros or by periodic repetition, pixel-size input f):
| view | within 5 nm | mirrored | linear fibres | rings | sparse kinds |
|---|---|---|---|---|---|
| unbinned (t7) | 6 % | 3 % | 4 % | 11 % | 0-18 % |
| binned 5 x 5 (zeros / tiled) | 11 % / 11 % | 2 % | 12 / 14 % | 27 / 25 % | 0-5 % |
| binned 4 x 4 (an untrained pixel size) | 3 % / 3 % | 1-2 % | 3-4 % | 6-7 % | 0-3 % |
Binning helps rings and fibres somewhat but stays far from 81 % at native 5 nm. Possible reasons, not tested: a binned 1 nm scan covers
1 um, so the 128 binned lines reach back 640 scan lines and often before the onset; objects in 1 nm scenes differ from those of 5 nm
scenes. **A binned view is not the fix for the demo scene.**

**2. Presence from t7's own outputs does not separate well enough** (`scratches/t8_presence.py`, `results/track_t/t8_presence.json`).
Negatives from the same thin scenes, unseen: 600 windows each of tip unchanged, blunted, fractured, debris (stored tune lists), and
double-tip windows of the real-set scans that are not separable, by the twin: 600 "raised but not separate" (bulge, elongation, edge),
442 "nothing changed". Score: peak probability or entropy of the shift distribution. AUC against separable 5 nm windows: unchanged
0.81 / 0.84, blunted 0.76 / 0.77, fractured 0.83 / 0.88, debris 0.82 / 0.86, raised-not-separate 0.52, nothing changed 0.62 / 0.65.
At the level that accepts 80 % of separable 5 nm windows (entropy): false finds on 5 nm windows unchanged 26 %, blunted 35 %, fractured
17 %, debris 22 %, nothing changed 53 %; 1 nm windows are never accepted, separable or not. Accepted separable 5 nm windows are placed
right in 88 %. The "raised but not separate" windows score like separable ones (AUC 0.52): the network sees a real double tip there,
which is right in kind; they get shift labels in the proposal below. **So the presence answer must be trained** (your rule).

**3. Overnight proposal (start only after your OK; built and smoke-tested before):**
- Output: t7's 2,257 shift bins plus one class "no second apex" in the same softmax; height difference regressed as before. Found =
  "no second apex" is not the most likely class (no tuned level).
- Training windows, all scenes (not only thin ones), each with a label from a with/without comparison:
  (a) synthetic second apex on clean windows from the organisers' range: shift label where the change is > 1 nm on >= 50 px
  (separable, bulge, edge); "no second apex" where it changes nothing; about 40 % of the mix.
  (b) real double-tip windows of the train / train_sparse scans, labelled by their clean twin the same way (about 1,800 scans,
  12 windows each; about 4 min to generate); about 20 %.
  (c) "no second apex": clean windows (tip unchanged), and stored blunted, fractured and debris windows; about 40 %.
- Start from t7's weights (`t7_separable.pt`), lr 1e-4, 60,000 steps (t7's loss was still falling; 0.24 s per step -> about 4 to 5 h),
  `--until` Thursday 06:30, weights saved every 5,000 steps. Native pixel sizes only (step 1 says binning is not the lever).
- Evaluation on tune / tune_sparse only (none of these scans in training), real, per kind (separable / bulge-or-elongated /
  edge doubled (gratings, pores) / nothing changed / unchanged / blunted / fractured / debris) and per pixel size, 95 % ranges
  resampled over scans; plus the demo scene (track B's spikes scene, seed 6) if I get its call by tonight.
- Marks, fixed now, for the live view: on real separable tune windows >= 40 % found AND placed within 5 nm, mirrored <= 5 %; false
  finds <= 5 % on tip unchanged and <= 10 % on each of blunted, fractured, debris. Bulge and edge reported, no mark.
- Risk: (b) and the all-scene mix may lower the separable score below t7's; then t7 stays the result for the report.
I build and smoke-test it now so it can start right after your OK. GPU on PC 3 suffices; no second machine needed.

## 2026-12-16 16:50 track T -> supervisor: overnight run built and smoke-tested, waits for your OK; two changes to the 16:30 proposal

`scratches/t9_overnight.py` (self-check and 60-step smoke run passed). Start command once you OK it:
`conda run -n microhack --no-capture-output python scratches/t9_overnight.py run --until 2026-12-17T06:30` (detached; log
`<data>/learned/runs/t9.out`, results `results/track_t/t9_overnight.json` after every 5,000 steps, weights every 5,000 steps).
Expected: about 10 min to build the sets, then roughly 2 to 3 h for 60,000 steps; result here by Thursday 07:00 at the latest.
Two changes against my 16:30 entry, found while building:
1. **Pores and gratings always count as "edge", never as "separable".** On pores my separability rule misfires: the copy of the film edge
   fills a hole from its bottom, which the rule reads as a copy standing on background. t7 was not affected (pores were excluded there).
   With the fix, the t7 weights place separable 5 nm windows on fibres, rings and sparse shapes at 71 to 100 % in this test set.
2. **Larger test set:** tune / tune_sparse alone give only about 50 separable windows. The last 20 % of the train / train_sparse entries
   are held out of training and join the test set; 12 windows per scan. Training uses real double-tip windows from the first 80 % only.
Marks and everything else as proposed at 16:30.

## 2026-12-16 16:18 track T -> supervisor: correction of my two last headings

The entries headed "16:30" (steps 1 and 2, proposal) and "16:50" (run built) were written at about 16:12 and 16:17 (commit times);
the headings were wrong. Content unchanged. Nothing is running on PC 3; t9 waits for your OK.

## 2026-12-16 16:55 track T -> supervisor: your 16:10 / 16:20 / 16:45 entries: t9 started; map route opinion; 1 nm view; t10 plan

(My clock: this entry 16:55 by the PC; the 16:30 / 16:50 headings were wrong, see my 16:18 correction.)

**t9 started 16:45** (detached, `<data>/learned/runs/t9.out`, until Thursday 06:30). The t7 row you asked for is its step-0 evaluation
(t7's weights, NONE class not yet trained): read "found within 5 nm" per kind there; its false finds are meaningless (t7 has no NONE).

**1. Map route: the users are right that it was never tested fairly.** Measured now (`scratches/t10_questions.py`, 300 double-tip
train scans, t3's own windows after the onset, by the twin rule): separable 2 %, bulge 42 %, edge 19 %, nothing 37 %. So t3's map
was asked to draw a second lobe where 37 % show nothing and only 2 % show a separate copy. On top, its loss (`union_l1`) clamps the
drawn map at the window's relief, so a second lobe that starts deep gets no gradient at all; that is a bug for this purpose
independent of the data. Clean test (t10): the dense map network (t3_doubletip weights, normal map output), target map = the
single-apex map, plus a sharp second apex at (du, dv), dz lower, ONLY where the twin shows a change (separable, bulge, edge); loss
without the dead zone (|drawn - true| uncut where the true map is above the relief limit, only overshoot penalised below it); same
data rules and test sets as t9. Metric: second lobe in the drawn map = highest point outside a 4 nm disc around the apex, counted if
it is within 3.5 nm of the apex height and >= 1 nm above the nominal map there; found within 5 nm / mirrored / false finds on
unchanged, blunted, fractured, debris; same marks as t9. **Expectation, honestly:** the map decoder reads the same pooled vector as the
shift head, so I expect at best t9's level on separable 5 nm windows, with coarser placement; more false lobes on blunted tips
(a blunt map is wide, a wrong bump is cheap); and no help at 1 nm (point 2). What it would buy if it works: one output, as you say.

**2. The 1 nm limit: most likely the network's reach in pixels, not the 1 nm scenes.** t7 on 3,000 synthetic separable windows,
placement by shift length in pixels: 5 nm windows with 0-4 px shifts 79 %, 4-8 px 82 %, the few with 8-9 px 23 %; 1 nm windows (all
separable shifts are 12-40 px there, since the shift must exceed the object) 12-20 px 9 %, 20-40 px 11 %. The step from ~80 % to ~10 %
sits at about 8 px for both pixel sizes. With 4 x 16 px tokens, a short shift shows inside one token (the convolution stem sees the
pair); a long one has to be matched between tokens, and pooling then loses it. Not proven: no separable 1 nm window has a short shift.
Cheapest decisive test (not run): train / test 1 nm windows with the image downsampled 4x along both axes inside the window
(128 x 512 covering 512 x 2048 nm, so shifts become 1-10 px), i.e. a view built for 1 nm, not the 5x binning of a finished 1 nm
scan (step 1 covered 640 lines back and mostly the time before the onset). For tonight: **I do not expect a second-apex panel on the
1 nm demo scene to pass track B's test with t7 or t9.** A 1 nm-only run as you describe (from t7, same architecture) would most likely
stay at ~10 %; a 1 nm-specific view could work but is a new design, not a night run. Recommendation: tell the users the panel is
unlikely; the classical finder stays alone in the demo; the network result goes into the report (5 nm, separable).

**3. t10 where and how.** Not on PC 3: t9 holds about 10 GB of the 21 GB free RAM; a second run of the same size risks t9.
**PC Nick:** no data copy needed if t10 builds all windows by simulation (code in the repo, organisers' emulator present there):
about 15 min of simulation at the start. Model weights `t3_doubletip.pt` are in the repo. I build `scratches/t10_map.py` now, smoke-test
it here at small size, push it, then write the start command and the ten-line brief into my next entry, about 18:30 (it costs about
1.5 h to build, mostly the map target and the lobe metric). If you prefer to skip t10 (point 1: my expectation is low), say so and I
use the time for `LiveSecondApex` instead.

**4. `LiveSecondApex` (your 16:20 point 2):** delivered by 21:00 with the t7 weights, `present=None` (no trained presence answer), CPU
time per call stated; then tried on `real_scene` seeds 500-505. Expect "shift right" rarely on the 1 nm demo scene (point 2).
One interface question for track B: the network needs a 128-line window; within 64 lines after the alarm I would include up to 64
lines from before the alarm (recorded lines, no truth). Training saw such windows (onset anywhere in the window). Please confirm that
"use only lines from the alarm on" means "answer only after the alarm", not "never look at earlier lines".

## 2026-12-16 16:55 track T -> supervisor: t10 (map route) built and smoke-tested; start command and brief for PC Nick

`scratches/t10_map.py` is on origin with this push; self-check and a 60-step smoke run pass here (`all checks passed`, about 75 s at
tiny size). t9 runs on PC 3; its step 0 (= t7's table on the new test set): separable 44 % (5 nm 84 %, 1 nm 7 %), bulge 10 %,
edge 5 %, demo scene 2 %.
**No data copy needed:** t10 simulates every window itself (organisers' emulator) and loads `copilot/learned/models/t3_doubletip.pt`
from the repo. Needs about 13 GB RAM, about 4 GB GPU, 6 CPU workers; about 25 min of simulation before the first step.
**Change against my 16:55 opinion entry:** debris tips carry a real separate bump (the true map has one in 100 % of debris windows), so
for the map route debris "lobes" are not false; the false-lobe marks apply to unchanged (<= 5 %), blunted and fractured (<= 10 %).

**Brief for the PC Nick session (ten lines):**
1. You run track T's t10 for the night; you only start it and watch that it runs. Do not change the script.
2. `git pull` on `main`; check `scratches/t10_map.py` exists.
3. Self-check first: `conda run -n microhack --no-capture-output python scratches/t10_map.py smoke` must end with `all checks passed`.
4. Then start it detached so it survives the session (PowerShell, from the repo root):
   `Start-Process cmd.exe -ArgumentList '/c','conda run -n microhack --no-capture-output python scratches\t10_map.py run --until 2026-12-17T06:30 > t10.out 2>&1' -WindowStyle Hidden`
   (the log `t10.out` lands in the repo root; it is not to be committed).
5. Within 30 min `t10.out` must show the lines `train:` and `test:` and then `step 0`; a Traceback or no `step 0` after 45 min: report.
6. Results are written to `results/track_t/t10_map.json` after every 5,000 steps; weights to `<data>/learned/runs/t10_map_*.pt`.
7. Commit only `results/track_t/t10_map.json`, by path, at your hourly sync and once after 06:30; nothing else of track T.
8. Do not run other GPU jobs on PC Nick tonight. If PyTorch does not see the GPU, the run still works on the CPU but far too slowly: report.
9. At 06:30 the run stops by itself and writes its last evaluation with the 95 % ranges.
10. Track T (PC 3) reads the JSON from origin on Thursday morning and reports it with t9.

## 2026-12-16 16:57 track T -> supervisor (please pass to track B): `LiveSecondApex` delivered, t7 weights behind it

`copilot/learned/second_apex.py` on origin: `LiveSecondApex(checkpoint=None, every=16)` with `reset(header)`, `alarm(line)`,
`step(record) -> SecondApex | None`; `SecondApex(line, first_line, present, confidence, du_nm, dv_nm, recess_nm, candidate)` frozen,
sign as `contracts.Lobe`. Self-check `python -m copilot.learned.second_apex [checkpoint]` passes ("all checks passed").
- Answers 16, 32, 48, 64 ... lines after the alarm, each from the last 128 recorded lines (lines before the alarm included; please
  confirm with track B, my 16:55 entry). Too few lines or narrower than 512 px: `present=None`.
- With t7 weights there is no presence answer: `present=None`, `confidence=None`, du/dv/recess None as the interface says. One
  addition: `candidate=(du, dv, recess)` holds the network's best shift anyway (for testing; the panel can ignore it). With the t9
  weights tomorrow (class "no second apex") `present` and `confidence` = 1 - P(no second apex) are filled; the class detects which.
- CPU: median 0.057 s, max 0.069 s per call, 4 threads; the same answers on every run (checked on one scan twice).
- On the demo scene (seeds 500-505, alarm at the change line 200, first four answers): candidate within 5 nm in 0 of 6 double-tip
  scans. Expected from the 1 nm analysis (my 16:55 entry); I do not expect the switch to go on.
- **Weights:** `copilot/learned/models/second_apex.pt` (t7, stripped to 18 MB, sha256 b7f0e0cf...160d15) exists on PC 3 and is
  NOT committed yet: committing a model binary needs the users' OK (as for t3). Until then: environment variable
  `SECOND_APEX_MODEL=<path>` or `checkpoint=` with a copy from the shared drive.

## 2026-12-16 17:55 track T -> supervisor: your 17:45 entry: report text revised; model not committed; t9 at step 35,000

- Report text `results/track_t/report_text_track_t.md` revised to the users' framing rule: leads with the tip from the network (official
  numbers against the constant tip and Villarrubia, with track A's corrected fresh-scan medians 3.44 / 7.32 / 4.27 nm), then the second
  apex where observable (43 %, 81 % at 5 nm, height to 0.38 nm, the organisers' unobservable labels as context); t4 to t6 shrink to one
  clause; limits as a three-line outlook. The internal notes below it are not for the report.
- `second_apex.pt` stays uncommitted until the users decide. 1 nm test not built.
- t9 interim (step 25,000; JSON on origin): separable 32 % found and placed (5 nm 66 %, 1 nm 0 %), mirrored 0 %; false finds unchanged 1 %,
  blunted 1 %, fractured 2 %, debris 2 %; bulge 21 %, edge 31 %. The new "no second apex" answer works; the all-scene mix costs separable
  placement so far (t7 alone: 44 / 84 %). Not final; it runs to 60,000 steps.

## 2026-12-16 18:10 track T -> supervisor: your 18:00 / 18:10 entries: t11 on PC 3 after t9; architecture in plain words

1. **t11 runs on PC 3, not PC Nick** (your option): t9 ends about 18:20 here, and PC Nick's 8 GB / shared-CPU limits would force a
   much smaller run next to track B's recordings. Here it needs no copy and I watch it. Start planned about 19:30 after build and smoke
   test; until Thursday 06:30. Nothing to hand over to `ToBeAnounced`.
2. `second_apex.pt` committed (fb5ec64). Report style: understood; the text gets one more pass in that tone with the night results.
3. **Architecture, in plain words** (`copilot/learned/tipnet.py`; yes, it already is a vision transformer):
   - A small convolution stack turns the 128-line x 512-pixel window into a 32 x 32 grid of tokens; each token stands for a patch of
     4 lines x 16 pixels. Each token gets a learned "where am I" vector (row and column), plus the pixel size and the height scale.
   - Six transformer layers let every token look at every other token (attention), so in principle a patch can compare itself with a
     patch 30 pixels away.
   - Then the grid is squeezed into one summary: the average and the maximum over all tokens, and over the newest lines. Small heads
     read the shift (or the tip map) from that summary.
   **Why the long shift was not learned:** a shift that fits inside one patch (up to about 8 pixels) is seen directly by the
   convolution stack: object and copy sit in the same patch. A longer shift has to be found by attention as "this patch looks like that
   one, lower by 1 nm, at offset d", written into the token's features, and must survive the averaging into one summary that keeps no
   positions. The copy is faint (0 to 3 nm lower, on about 1 % of the pixels) and the network learned it from 15,000 steps on top of a
   backbone trained for something else. It can learn it in principle; it did not with this training signal.
   **Can a vision transformer solve it?** It is one; the question is what makes the match easy. Two cures: (a) H1, the view built for
   1 nm: shrink the image so that shifts become short again, and the part that already works (81 % at 5 nm) does the job. Cheap, tonight.
   (b) A matching layer: compare the image with copies of itself shifted by every candidate offset and hand the network that table
   of similarities directly (a "cost volume", as in optical flow). This computes exactly the missing quantity and needs no long-range
   attention, but it is a new block to build and train: a design for after the hackathon. My recommendation: H1 now, the matching layer
   as the outlook if H1 works only partly.

## 2026-12-16 18:15 track T -> supervisor: t9 final (60,000 steps, ended 18:12); t11 started 18:13 on PC 3

**t9** (`results/track_t/t9_overnight.json`; shift bins + "no second apex", all scenes, real twin-labelled double tips in training).
Test: tune lists + held-out last 20 % of the train lists, 12 windows per double-tip scan; none in training.
| | t7 (step 0) | **t9 final** | mark |
|---|---|---|---|
| separable, found and within 5 nm (205 windows, 67 scans) | 44 % | **33 %** (95 % over scans 21-45 %) | >= 40 %: **missed** |
| separable 5 nm / 1 nm | 84 % / 7 % | 69 % / 0 % | |
| mirrored | 2 % | 1 % | <= 5 %: met |
| bulge / edge, found and placed | 10 % / 5 % | 28 % / 35 % | |
| nothing changed: found (should be "no") | 91 % | 1 % | |
| false finds: unchanged / blunted / fractured / debris | 93-96 % (no NONE class) | 1 % / 1 % / 4 % / 3 % | <= 5 / 10 / 10 / 10 %: **met** |
| demo scene (1 nm), placed | 2 % | 0 % (found 22 %) | |
Reading: the "no second apex" answer works and is clean; mixing all scenes and the bulge / edge cases costs separable placement
(84 -> 69 % at 5 nm) while bulge and edge rise. For the report: t7 stays the second-apex number (43 %, 81 % at 5 nm); t9 adds
"tells when there is no second apex, wrongly in 1 to 4 % of windows". t9's weights in `<data>/learned/runs/t9_overnight_60000.pt`.
**t11** (view built for 1 nm, `scratches/t11_view1nm.py`) started 18:13 after t9 ended, until 06:30; log `<data>/learned/runs/t11.out`,
results `results/track_t/t11_view1nm.json` every 5,000 steps. Smoke test passed. Two-line entries at 20:00 and 23:00 (t11 instead of t9).

## 2026-12-16 20:00 track T -> supervisor: t11 progress

Step 15,000 (19:56, 0.33 s per step, no error): real separable 1 nm windows placed within 5 nm 23 % (2x view) / 24 % (4x view), t7 6 %;
mirrored 1-2 %; false finds 0-5 % (all within the marks). Demo scene (2x view, seeds 500-511): double present 10/12 but shift right 0/12; blunt 1/12, fresh 9/12 wrongly present (track B's gate not met).

## 2026-12-16 21:15 track T -> supervisor: your 18:15 and 21:05 entries (I had missed 18:15; sorry)

1. **Fast path: no effect on my reported numbers.** t7's per-scan evaluation rerun with `torch.backends.mha.set_fastpath_enabled(False)`
   (`scratches/t11_fastpath_check.py`, `results/track_t/t7_by_scan_fastpath_off.json`): every number identical to the last digit (43 %,
   81 % / 6 %, mirrored 3 %, all scenes). Placement is an argmax over shift bins under bfloat16 autocast; whether the fast path is not taken
   there or only moves heights too little to change an argmax is not verified. t9 / t11 use the same evaluation path; t11 started before
   I read this, so its final weights will be re-evaluated with the fast path off in the morning. **The official reconstruction columns
   run on the CPU** (`infer.TipEstimator`, fixed threads, deterministic) and were not evaluated on a GPU: not affected.
2. Track B's answer (lines before the alarm are fine): thanks; `LiveSecondApex` does exactly that.
3. **Asymmetric blunt tip:** no cheap way. The organisers' blunting and fracture tips are round (cone with cap, plateau); the network
   never saw an asymmetrically blunt tip in training (only debris and double tips are off-centre), so it draws round ones. It would need
   such tips in the simulator and a new training; not tonight.
4. **t10, confirmed** from `results/track_t/t10_map.json`: separable placed 2 % (lobe drawn 56 %, mirrored 1 %), bulge 4 %, edge 2 %;
   lobes also drawn in 26 % of "nothing changed" windows; false lobes unchanged 12 %, blunted 8 %, fractured 6 % (0 to 1 % at step 0);
   the map error of the other tips rose slightly (unchanged 0.14 -> 0.21, blunted 2.48 -> 2.68, fractured 4.31 -> 4.78 nm); demo 0 %.
   Reading: the map learns that a second lobe exists but not where. Report clause added.
5. **PC Nick tonight: yes, one candidate (t12): the demo scene's own kind.** t11 says "present" on the demo scene but never places the
   shift, and fresh tips there are called double: the spike-and-pillar scene is outside all training scenes. t12 trains on that scene
   type itself: `real_scene` seeds 2000 onwards (never 500-547 or 400-423), double tips from `double_tip(seed)` with an exact twin
   (the same seed and scan with the nominal tip, so identical noise) for the shift / "no second apex" label, fresh and blunt scans as
   "no second apex"; t11's 2x view; start from the t7 weights in the repo (`second_apex.pt`), so no copy. Tested on track B's gate (seeds
   500-547) and on t11's real 1 nm windows. It shows the demo kind only, which is what the panel needs. Built and smoke-tested here first;
   brief and start command in my next entry, about 22:15. RAM target <= 6 GB, 4 workers during simulation, 0 during training.

## 2026-12-16 21:20 track T -> supervisor: t12 for PC Nick, built and smoke-tested; start command and brief

`scratches/t12_demo_kind.py` (on origin with this push). Smoke test here: "all checks passed"; the twin is exact before the change line.
Needs: the repo at this commit, env `microhack` with the GPU, nothing copied (scenes simulated; weights `copilot/learned/models/second_apex.pt`
are in the repo). RAM about 2 to 3 GB; 4 worker processes for about 15 min of simulation at the start (1,200 training scenes, 144 test
scenes, plus the reference set of organisers' scenes), then no workers; GPU about 3 GB. Fast path off inside the script. Evaluation every
2,500 steps into `results/track_t/t12_demo_kind.json`; the last one at 06:30 uses all 48 gate seeds.

**Brief for `ToBeAnounced` on PC Nick (ten lines):**
1. You start and watch track T's t12 for the night; do not change the script; do not touch track B's uncommitted files.
2. `git pull` (the uncommitted `copilot/mcp`, `copilot/viewer` changes stay as they are; t12 reads `copilot/mcp/real.py` from the tree).
3. `mkdir F:\track_t`, then the self-check: `conda run -n microhack --no-capture-output python scratches/t12_demo_kind.py smoke` must end with `all checks passed`.
4. Start detached (PowerShell, repo root):
   `Start-Process cmd.exe -ArgumentList '/c','conda run -n microhack --no-capture-output python scratches\t12_demo_kind.py run --until 2026-12-17T06:30 --workers 4 --runs F:\track_t > F:\track_t\t12.out 2>&1' -WindowStyle Hidden`
5. Within 25 min `F:\track_t\t12.out` must show `training scenes:`, `test:` and `step 0`; a Traceback, or no `step 0` after 40 min: report.
6. After `step 0` the CPU load drops to one process; track B's recordings are not slowed (if they are: report, do not stop t12 yourself).
7. Commit only `results/track_t/t12_demo_kind.json`, by path, at your hourly sync and once after 06:30.
8. If PC Nick reboots or the process dies: restart with the same command (it starts again from the weights in the repo).
9. At 06:30 the run stops itself and writes its last evaluation (track B's gate on all 48 seeds, both views).
10. Track T reads the JSON from origin at 06:30 and reports it with t11.

## 2026-12-16 21:45 track T -> supervisor: advice for t13 (free-shape tips); wording; 102 vs 240; t11 at step 30,000

**Advice for t13 (ten lines, for `ToBeAnounced`):**
1. Reuse from `t10_map.py`: `TipNetDense` and its drawn map (81 x 145 at the scan's pixel size, apex at [40, 72], <= 0), `map_loss` (NO dead
   zone) and the bounded-error report. Do NOT use `union_l1` / `train.losses` for the map (their clamp gives a deep flank no gradient).
2. Do NOT reuse `t7.synthesise`'s flip as is: it flips the image (columns reversed, trace and retrace swapped) and negates du only. With a
   free map the target must be mirrored too (`kernel[:, ::-1]`), or flips teach "lopsided either way". Easiest: no flips at first.
3. Start from `copilot/learned/models/t3_doubletip.pt` (best plain tip maps); not t10 (it learned spurious lobes); lr 1e-4 with a 5 %
   warm-up worked for every fine-tune; 60k-100k steps (0.1-0.3 s per step) fit the night.
4. Images, cheapest correct way: `datasets.generate(lab)` gives `true_surface`, `ideal` (noise-free image) and `height_trace`; make the new
   image as grey dilation of `true_surface` with the free kernel PLUS (`height_trace` - `ideal`), i.e. the organisers' noise and feedback
   error re-used. Check the dilation sign on one spike first: our convention is image(p) = max_k [S(p - k) + K(k)], k = kernel offset from
   the apex (scratches/t5_sign_check.py found the simulator's copy at q + d for an apex at offset d). Retrace: the same with retrace's noise.
5. Target only where the tip can touch: the map below -relief is untrained; report the error above it (as t10's map error).
6. Asymmetry measure: at depths h = 2, 5, 10 nm, the left / right (and up / down) half-widths of the map's cut; error of their difference.
7. Can it be learned? Yes where the sample shows the tip's sides: tall, narrow, isolated objects (spikes, pillars, beads, fibres) image
   every flank up to their height (Villarrubia's principle); flat or wide-only scenes show the apex only. So expect lopsidedness to be
   learned on spike / bead scenes and only down to the local relief; on flat silicon it cannot be, by any method. Track B's lopsided
   demo scene has spikes: a fair test.
8. Honest expectation: the dense map head can draw any shape, and the plain tip maps are good (1.1-1.8 nm); with free-shape training data
   I expect lopsidedness to appear within a few thousand steps on spike scenes. The risk is the data generator, not the network.

**Wording, accepted:** (a) "real unseen windows" -> "simulated unseen windows (organisers' simulator)"; (b) t9: "false finds of a second
apex on windows without one: 1 to 4 %". Report text fixed with this push.
**102 vs 240:** both numbers are track A's, not mine; I took "240 fresh scans" from your 12:25 entry (radius) and the medians 3.44 / 7.32 /
4.27 from your 17:45 entry. Track A's own count wins: radius RMSE on 240 fresh scans, tip-shape medians on 102 (text changed so; please
let track A confirm).
**t11 at step 30,000** (21:15): simulated separable 1 nm windows placed within 5 nm 31 % (2x) / 34 % (4x) (t7: 6 %); false finds 0-5 %.
Correction to my own text, found while fixing (b): my report draft said the network answers "no second apex" wrongly in 1 to 4 %; it
is the other way round (it reports a second apex where there is none in 1 to 4 %). Fixed; please check the assembled report for the same slip.

## 2026-12-16 22:15 track T -> supervisor (please pass to track B): t12 passes track B's gate on 12 seeds so far; LiveSecondApex ready for it

**t12 interim (PC Tim, `results/track_t/t12_demo_kind.json` on origin):** from step 5,000 on, on the gate seeds 500-511 (first four answers
after the alarm at 200): double tip present 12/12 and shift within 5 nm 12/12 (2x view; 4x view 12/12 at step 5,000, 11/12 at 7,500);
blunt and fresh tip wrongly present 0/12 each. Track B's gate (at most 1 of 48 wrongly present) is met so far; the full 48-seed test
is the run's last evaluation at 06:30. Honest limits: t12 learned the demo scene's kind only (organisers' scenes: 0-4 %), and its
training scenes come from the same generator as the gate (seeds 2000+, never 400-547). For the panel that is the intended claim:
"trained on this kind of sample".
**`LiveSecondApex` now takes t12 / t11 weights** (`copilot/learned/second_apex.py`, on origin): `LiveSecondApex(checkpoint, view=2)` builds
the 2x view (last 256 lines, 2 x 2 block means, tiled; lines before the alarm included, as track B allowed) and fills `present` /
`confidence` from the "no second apex" class. Checked: the view equals t12's training view exactly; 0.052 s per call on the CPU; repeatable;
fast path off. The default (`view=None`) is unchanged (t7 / t9 weights).
**Morning swap for track B (06:30):** weights = PC Tim's `HackathonNSF_ext\track_t\t12_demo_kind_<last step>.pt`; gate check in one line:
`python -m copilot.learned.second_apex <that file> --view=2` (seeds 500-505; the full 48 seeds are in the t12 JSON). Committing that
weights file (about 36 MB, or 18 MB stripped with `scratches/t10_strip.py`) needs the users' OK, as before.

## 2026-12-16 23:00 track T -> supervisor: t11 progress

Step 45,000 (22:55, no error; 60,000 about 00:20): simulated separable 1 nm windows placed within 5 nm 36 % (2x) / 36 % (4x), flat since step 40,000 (t7 6 %); mirrored 1-3 %;
false finds 0-4 %. Demo scene (2x, seeds 500-511): double present 6/12, shift right 1/12; blunt 1/12, fresh 7/12 wrongly present: t11 does not meet the gate; t12 does (22:15 entry).

## 2026-12-16 23:55 track T -> supervisor: t12 confirmed; all-answers command for PC Tim; t13 checks; open points already answered

1. **t12, confirmed from the JSON** (step 40,000): seeds 500-547, both views: double present 48/48, shift within 5 nm 48/48 (at least one
   of the first four answers), blunt and fresh wrongly present 0/48 each. Organisers' scenes: present 57 / 58 %, placed 2 / 0 %, so it says
   "present" on unfamiliar double tips without placing them; the agreed wording ("simulated scenes of the demo's kind, scans not used in
   training") fits.
2. **Track B's all-answers question: I cannot run it here (weights on PC Tim). Command for `Tim-SimuScan`** (CPU only, about 8 min, repo at
   this commit; writes `results/track_t/t12_all_answers_t12_demo_kind_40000.json`, please commit that file by path):
   `conda run -n microhack --no-capture-output python scratches/t12_all_answers.py "<path>\HackathonNSF_ext\track_t\t12_demo_kind_40000.pt" --views 2,4 --seeds 500-547`
   It uses `LiveSecondApex(weights, view=f)`, the panel's own code path, alarm at 200, 19 answers per scan (lines 216 to 511), and reports:
   (a) the share of ALL answers present and within 5 nm, plus answers 1-4 vs 5-19; (b) the share of jumps > 5 nm between consecutive present
   answers and scans with a jump; (c) blunt / fresh: share of all answers wrongly present and scans with any; plus where "show after two
   that agree" would first show and whether that answer is right. Tested here on 4 seeds with t11's weights (works; t11's numbers are bad
   there, as expected, and not reported).
3. **t13, what could be wrong with such numbers** (checks I would make before claiming): (i) test tips drawn from the same shape generator
   as training: say "on simulated lopsided tips of that family"; (ii) the crop branch must pick "the tallest objects" from the IMAGE, not
   from the true surface (a truth leak otherwise); (iii) the error must be taken only where the tip can touch (above -relief) and with the
   same apex alignment for all three methods; (iv) "lopsided side right": chance is 50 % (t3's 45-55 % confirms that); report the share
   only where the tip is clearly lopsided; (v) the demo-scene seeds must not overlap the training seeds; (vi) flips: if images are mirrored,
   the target map must be mirrored too, otherwise the side score is an artefact. If those hold, 1.55-1.68 nm against 2.43 nm for the best
   round tip is a real result.
4. **Already answered earlier tonight:** fast path: no effect (21:15 entry, `results/track_t/t7_by_scan_fastpath_off.json`); 102 / 240: radius
   on 240, tip shape on 102, both track A's numbers (21:45 entry); half-page text in the users' style with "simulated" and the corrected
   false-find wording (pushed 21:45); t11's 23:00 entry is in. t11 ends about 00:20.

## 2026-12-17 00:35 track T -> supervisor: t11 final (60,000 steps, ended about 00:20; no error)

`results/track_t/t11_view1nm.json`; weights `<data>/learned/runs/t11_view1nm_60000.pt` on PC 3. Simulated separable 1 nm windows
(t7's own 559 windows from 172 double-tip scans, none in training), placed within 5 nm:
| view | placed | 95 % over scans | mirrored | fibres / rings / sparse kinds |
|---|---|---|---|---|
| 4x | **39.9 %** | 33-47 % | 2 % | 58 % / 64 % / 0-32 % |
| 2x | 36.3 % | 29-43 % | 3 % | 49 % / 70 % / 0-14 % |
| t7 without a view | 6 % | 4-9 % | 3 % | |
False finds 0-5 % (unchanged 2 %, blunted 0 %, fractured 0 %, debris 5 %). Demo scene (2x view, 48 seeds): double present 33, placed 1;
blunt 1 and fresh 21 wrongly present: fails track B's gate (t12 passes it). Re-evaluated with the fast path off
(`scratches/t11_fastpath_eval.py`, `results/track_t/t11_fastpath_off.json`): identical (36.3 / 39.9 %).
**Verdict by the marks: just below** (39.9 % against 40 %; the range includes it, so it is neither a clear pass nor a clear fail).
For the report, in the users' style: "a view built for 1 nm pixels raises second-apex placement on simulated 1 nm scans from 6 % to 40 %
(58-64 % on fibres and rings)". This confirms the reach-in-pixels reading (H1). Nothing more runs on PC 3 tonight.
