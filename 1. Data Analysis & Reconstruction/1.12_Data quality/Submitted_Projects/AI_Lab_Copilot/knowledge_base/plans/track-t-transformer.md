# Track T: transformer tip estimator

## Initial command for the next session (paste this)

> You are track T on PC 3 (transformer tip estimator). git pull first. Read in this order: `CLAUDE.local.md`,
> `knowledge_base/protocol.md`, `knowledge_base/current-task.md`,
> `knowledge_base/sessions/2026-12-16-104436-pc3-track-t-double-tip-diagnosis.md`, the sections "Double tips only" to
> "Decided by the users" in `knowledge_base/plans/track-t-transformer.md`, and both files in `knowledge_base/messages/`.
> First three actions: (1) read `t4_position.out` and `t4_hold.out` in `..\HackathonNSF_ext\copilot_data\learned\runs\`,
> record both results and append them to `knowledge_base/messages/t-to-supervisor.md`, commit that file by path, push.
> (2) Decide about the double-tip pilot by the rule in the plan; the supervisor OKed
> the plan with its marks (nothing more to ask for); outside those marks ask first. (3) Hold option: switch the default on only if it helps on the
> check scans, and tell track B's session either way. There is no direct route to the supervisor any more: messages
> go through the two append-only files, fetch at every sync, at least every 20 minutes while waiting, and when the users say
> "check messages". Recreate one hourly /git-sync job (only track T's own files by explicit path; do not stop or change
> running trainings). Deadline 18:00: either a passed check and ONE overnight run with the result Thursday 07:00, or stop.

Status: all three night runs done and fairly evaluated; live tip maps and track A's hook delivered; double tips diagnosed; position test on unseen windows failed (7 %), so the pilot is stopped by the plan's rule and there is no track T overnight run; hold option stays off; the supervisor's bounded synthetic run (12:15) and the last one with an autocorrelation input (12:50) failed on real windows (11 and 12 % vs 40 %); double-tip network work closed at 12:50, then reopened by the users (14:02): the separable-only run t7 passed the marks (43 %, mirrored 3 %; 81 % at 5 nm pixels, 6 % at 1 nm), users approved the next steps (supervisor 15:52): binned view does not close the 1 nm gap (6 -> 11 %), presence from t7 outputs insufficient (t8); evening runs t9 to t13 (section "Evening and night 2026-12-16" below): t9 (no-second-apex answer) clean, t10 (map route) failed fairly, t11 (1 nm view) 36 %, t12 (demo kind, PC Tim) passes track B's gate on 12 seeds, t13 (free shape, PC Nick, other session); report draft `results/track_t/report_text_track_t.md`. Updated: 2026-12-16 23:30 (first written by the
planning session on PC Nick as the starting brief). This page is the handoff of track T. The session that runs the
track keeps the "State" section current; other sessions do not edit this page.

## Start here
Read, in this order: [protocol](../protocol.md), [current task](../current-task.md),
[milestone plan](2026-12-15-milestone-plan.md) (rules, packages P0.3, T1-T3, overnight mode),
the overview sections "Tip estimation" and amendments 4 and 9 in [overview](2026-12-15-scan-copilot-overview.md),
the critique section "Tip estimation" in [critique](2026-12-15-overview-critique.md),
[gotchas](../gotchas.md) (PyTorch and OpenMP), [Auburn tip emulator](../concepts/auburn-tip-emulator.md).

## Scope
A learned tip estimator, built in parallel to the guaranteed classical system, mostly unattended and overnight on
PC 3. It is not on the never-dropped list. Decision on Wednesday 18:00 how it enters the results: main estimator,
one more measurement for the detector, or outlook.

## Owns
`copilot/learned/` (data pipeline, model, training and evaluation scripts) and its trained models (on the data
drive or the shared network drive, not in git). Uses track A's seed lists and the shared tip description.

## Packages, in order
1. P0.3 verify PyTorch with numpy and numba in one process (`scratches/torch_check.py`), then add it to
   `environment.yml`; set up PC 3 (environment, repository, Auburn package, `AUBURN_ROOT`).
2. T1 data pipeline and first training run. T2 repeatability on CPU and first accuracy number. T3 comparison with
   Villarrubia and ColabBTR on the tuning scans.

## Design decided so far
- Tip as the maximum of K lobes (offset, recess, two curvature radii, angle; main apex with cone angle and plateau
  radius). Loss on the rendered kernel, only down to the depth the scene can reach. A sine description is an
  optional comparison.
- Input: a thin stripe of the newest lines (trace and retrace) with earlier lines as context; about 130 lines of
  context at 1 nm/px; the network answers for the newest stripe. Outputs: lobe parameters, confidence, "stripe is
  valid". Convolution stem plus transformer encoder.
- Tracker and alarm stay outside the network (track A). Stretch: the network receives the current guess and outputs
  an update. A learned quality estimate for track Q is a second stretch.
- Lobes pointing at rows not yet scanned cannot be seen earlier: a latency floor of up to 40 lines.
- For the official harness: CPU inference with deterministic settings, fixed shapes, no state between scans; test
  with the replay audit before any number is reported.

## State
Updated 2026-12-15 about 17:15 by the track T session on PC 3.

**PC 3 set up (2026-12-15), P0.3 done on this PC:**
- Repo cloned on `main`, in sync with `origin` at `5aa3404`. Untracked `CLAUDE.local.md` holds the local paths.
- Env `microhack` created from `environment.yml` with conda 22.9 (classic solver, 19 min).
- PyTorch 2.15.0 conda-forge build `cuda134_mkl` (plus `libtorch`, cuDNN, `cuda-*` 13.4; 36 packages, 2 GB, nothing
  upgraded or removed; numpy 2.5.5 and scipy 1.18.1 unchanged) installed with a standalone micromamba (solve 10 s;
  the classic conda solver took more than 10 min for the same solve on PC Nick). GPU RTX 3080 10 GB, driver 621.14
  (CUDA up to 13.5).
- `scratches/torch_check.py` passes in both import orders under `conda run -n microhack`: numpy BLAS, numba
  `prange` (layer tbb), torch CPU matmul, CUDA available, GPU matmul and conv bit-identical on repeat. The OpenMP
  clash of the pip wheel ([gotchas](../gotchas.md)) does not occur with this build.
- Auburn zip downloaded from the challenge's Box link: 1,682,038,263 bytes, SHA-256 matches; extracted to the
  default `../HackathonNSF_ext/auburn/src`, so `AUBURN_ROOT` is not needed.
- Self-checks pass on PC 3 (all "ok" or "all checks passed"): `scripts/dt_feedback.py`, `scripts/auburn_fast.py`
  (bit-identical), `scripts/afm_loop.py`, `scripts/auburn_pid.py`, `copilot.sim.dilate`, `copilot.sim.afm_sim`,
  `copilot.tip.villarrubia`, `copilot.features.lines`, `copilot.e2e`, `copilot.official.datasets`,
  `copilot.features.build`, `copilot.official.scoring` (baseline: 38 of 40 missed, median latency 357.5 lines).
  These run with PyTorch installed in the env.

**Install gotchas seen here (proposed for the shared gotchas page at the next merge):**
- micromamba's default package cache (`AppData\Roaming\mamba\pkgs\https\conda.anaconda.org\...`) pushes a file of
  `scikit-build-core` (a PyTorch dependency) past the Windows 260-character path limit (`LongPathsEnabled` = 0):
  the first install stopped halfway (10 small noarch packages linked, no rollback). Fix: a short cache via
  `CONDA_PKGS_DIRS`, then rerun; it completed.
- `copilot` modules must be run as `python -m copilot.<module>` from the repo root; `python copilot/x.py` fails
  with `ModuleNotFoundError: copilot`.

**`environment.yml`:** lists `pytorch=*=cuda*` (conda-forge) since 2026-12-15. PC Nick and PC Tim: run
  `conda env update -n microhack -f environment.yml --prune` (or the micromamba command in the file's comment), then
  `scratches/torch_check.py` in both import orders and the self-checks.

**Open (setup):** PC Nick and PC Tim verify their env after the update.

### T1: data pipeline and first training run (2026-12-15, PC 3)
Code (all self-checks print "all checks passed" on PC 3; run as `python -m copilot.learned.<module>`):
- `copilot/learned/tipnet.py`: tip packing (`pack_tip`/`unpack_tip`, cone apex + up to 6 lobes), a torch renderer
  equal to `contracts.render_tip` (max diff 7e-13 nm, 1 and 5 nm/px), kernel loss clipped at the reachable depth,
  `lobe_loss`, and `TipNet` (conv stem -> 6-layer transformer encoder, dim 192, 3.7 M parameters -> mean/max pooling
  over all tokens and the newest stripe -> heads: apex, 6 lobe slots, class, own-error estimate). About 90 ms per
  training step at batch 32 on the RTX 3080.
- `copilot/learned/data.py`: windows of 128 lines x 512 columns (trace, retrace, row medians removed, float16) cut
  from scans regenerated from track A's lists, 12 per scan, half of them within 200 lines after the onset. Truth
  per window: tip of the newest line, reachable relief, class state, effective radius. Built for train (6000),
  train_sparse (3000), tune (600), tune_sparse (600): 129,600 windows, 30 GB in
  `<data>/learned/windows/`, about 10 min with 12 workers.
- `copilot/learned/train.py`: resumable, time budget, picks up new shards, logs JSONL, keeps `best.pt` by eval kernel
  error on every 3rd tune window (4800). Diagnostic: `scratches/t1_overfit.py` (overfit 64 windows).

Findings while building (2026-12-15):
- Design change: learned query tokens (one per head) learned nothing in 4000 steps (class accuracy stayed at the
  majority share 0.365; eval kernel error equal to the nominal tip). Causes found with the overfit test: slots
  that start absent sit below the clip depth and get no gradient from the kernel loss (fixed by `lobe_loss`), the
  fixed input scale (fixed by per-window normalisation with the scale as a token input, GroupNorm in the stem), and
  the query tokens themselves (replaced by pooling + MLP; then the 64-window kernel error fell 6.7 -> 3.7 nm in 300 steps).
- Sanity run `sanity2` (6000 steps, about 11 min): eval kernel error 4.65 nm against 4.88 nm for the nominal tip
  (after a tip change 7.30 against 7.69), class accuracy 0.43, macro-F1 0.25; radius error not yet below the
  nominal (5.4 nm). Still improving at the end. Training diagnostics only, not a T2 result.

Running: `t1_run1`, started 2026-12-15 17:37 as a detached process (not tied to a Claude session): 250,000 steps or
9 h, eval every 5000 steps. Output in `<data>/learned/runs/t1_run1/` (`log.jsonl`, `best.pt`, `last.pt`) and
`runs/t1_run1.out`. Restarting the same command resumes it.

### T2 part 1: repeatable CPU inference (2026-12-15, PC 3)
`copilot/learned/infer.py`: `TipEstimator(checkpoint).estimate_line(trace, retrace, line, pixel_nm)`, stateless, CPU,
float32, `torch.use_deterministic_algorithms(True)`, 4 threads, fixed batch shape (both 512-column halves of the
line in one batch of 2; `best` = the half with the lower own-error estimate). The input is `data.prepare`, the same
function that cut the training windows. Self-check passes with a random-init model and with `sanity2/best.pt`:
repeated calls, a fresh estimator and two fresh (spawned) processes are bit-identical; rows after the newest line
do not change the answer. Also identical with 1 and 8 threads; not identical as batch 1 against batch 2 (hence the
fixed shape). CPU time 135-180 ms per line with training running on the same PC: a call on every line of the 40 val
scans would take about 1.7 h, so the official detector should call it every k lines. Answer relayed by the orchestrator (track A, 2026-12-15
evening): every line is allowed; the challenge package states no runtime limit, and at 2 Hz a real instrument has
about 500 ms per line. Call it as often as it measurably improves detection (tune the interval on tune, not val).

**Official harness (2026-12-15 about 18:30, PC 3):** `copilot/learned/detector.py`, `LearnedTipDetector`:
the network as a 3.10 detector (call every 16 lines; score = 1 - p(clean) of the half with the lower own-error
estimate, mean of the last 3 calls; p_deg = running max, 0 before line 103; same convention as track A). Its
self-check runs 2 val scans with 2 audit cuts each: replay audit passed. Full val (40 scans, audit on, tau
calibrated on val's clean scans like track A's number), model `t1_run1` at step 20,000 (snapshot
`runs/t1_run1_snapshot.pt`, eval kernel 3.97 nm; chosen on tune, val unseen), 6 min with 4 workers:

| detector on official val | tau | FAR | missed of 40 | valid | latency median / mean | macro-F1 |
|---|---|---|---|---|---|---|
| organisers' baseline (track A's P0.4) | 0.8555 | 0.00 | 38 | 2 | 357.5 / 408.8 | 0.102 |
| track A, A2 before its refit (track A page) | 0.9977 | 0.00 | 28 | – | 268.5 / 302 | 0.411 |
| track A, A2 after its refit (current task, 2026-12-15 18:02) | – | – | 13 | – | median 63 | 0.642 |
| network, step 20,000 of `t1_run1` | 0.9990 | 0.00 | 26 | 14 | 223.5 / 303.2 | 0.339 |

A first comparison only: one snapshot of a run that is 8 % through, one value each for the call interval and
smoothing, no tuning; val tau is probably set by the clean SimuScan bacteria scans as for track A (not checked).
Rerun with the final model. Correction (18:40): the network is well behind track A's refitted A2 (13 missed, F1
0.642); the first report to the user compared only with the older A2 row.

Why macro-F1 is low (official `evaluation/metrics.py`, read 2026-12-15): a scan without a trigger counts as
predicted clean, so the 26 missed damaged scans all enter macro-F1 as "clean" (low recall for classes 1-4, low
precision for class 0); only the 14 triggered scans can earn a damage class; 5 val double tips are never observable
(overview amendment 8). Misses dominate, and they follow from tau 0.999, which (as for track A) is probably set by
the clean SimuScan bacteria scans our lists lack. Ideas for T2/T3, by expected gain (proposals, not tried):
1. train on non-analytic scenes (track A has the afMLevel source images in `../HackathonNSF_ext/afmlevel-data/`;
   SimuScan availability Not verified), so official clean scans stop scoring near 1;
2. use the final `t1_run1` model instead of the step-20,000 snapshot;
3. take the class from the end of the scan (the metric uses the final class probabilities) instead of from the
   call with the highest score, as `detector.py` does now;
4. tune the call interval (16) and smoothing (3) on tune, not on val.
Gotcha seen again: `conda run -n microhack python -c "<multi-line code>"` hangs here too (known from PC Nick); use a
script file.

**Figures (2026-12-15 about 19:10, model `t1_run1` step 40,000, snapshot `runs/t1_run1_snapshot2.pt`; 4800 tune
windows):** `results/track_t/t1_figures.py` writes `t1_error_estimate.png`, `t1_accuracy.png`, `t1_tip_gallery.png`;
`results/track_t/t1_training_data.py` writes `t1_training_examples.png`, `t1_training_mix.png`. Findings:
- The own-error estimate works as a confidence: rank correlation 0.71 with the actual kernel error; the 20 % of
  windows it trusts most have a median error near 0, the 20 % it trusts least about 8 nm.
- After a tip change: 61 % of windows within 5 nm kernel error (nominal tip 53 %), 40 % within 1 nm (nominal 35 %);
  mean 5.50 nm against 7.69 nm. With the tip unchanged both are near 0 (most windows).
- **The radius head is not used:** for fractured and debris tips the network draws the broad shape with a
  paraboloid lobe at the apex and keeps the apex radius near 2 nm (gallery rows 3 and 5; scatter: predicted radius
  rarely above 20 nm). So the kernel can be close while the official radius number is wrong. Fix for the next run
  (proposal): read the radius from the rendered kernel (curvature at the top) rather than from the apex parameter,
  or keep lobes away from the apex position.
- Typical (median) blunting and double-tip windows are still predicted as the nominal tip.
- Training mix: 108,000 windows, 40 % with the tip unchanged, 17 k per damage class; 17.7 % flat (< 1 nm relief).

**Fair evaluation (2026-12-15 about 20:00, `results/track_t/t2_fair_eval.py`, model `t1_run1` step 40,000):** all
1,200 tune and tune_sparse scans regenerated (sparse version 2), 12 windows each (14,400). Visibility of the change
in the newest stripe as track A's `vis` (> 0.3 nm = visible). Error = mean |estimate - truth| over the pixels where
either tip reaches above the relief (bounded; the training loss divides by the true tip's pixels only and explodes
for broad estimates). Villarrubia (`copilot.tip.villarrubia.estimate_tip`, partial, 3 sigma) is told where the change
happened, the network is not. Mean error, nm:

| windows | n | network | nominal tip | Villarrubia, window | Villarrubia, whole scan |
|---|---|---|---|---|---|
| change visible | 6811 | **6.87** | 10.21 | 19.23 | 16.56 |
| change not visible | 2322 | 1.22 | 1.32 | 3.88 | 3.37 |
| tip unchanged | 5267 | 0.03 | 0 | – | – |

Visible, per class (1 / 5 nm/px): blunting 6.4 / 6.0 (nominal 9.3 / 12.1), fracture 7.6 / 8.1 (11.2 / 11.6), debris
7.0 / 6.7 (11.2 / 12.2), double tip 6.0 / 6.5 (5.9 / 6.4: no gain). Figure `t2_fair_eval.png`, numbers
`t2_fair_eval.json`.
- The network removes about a third of the error where the change is visible, except double tips.
- Villarrubia with these settings is a valid outer bound (checked: no pixel below the truth by > 0.5 nm on 6 scans,
  `scratches/t2_vill_check.py`) but stays 10-22 nm too blunt on windows and on the whole scan since the change.
  Smaller thresh (1.5 sigma) carves below the truth on debris; full mode is 300-500x slower with no gain at 3 sigma
  (`scratches/t2_vill_modes.py`). Track A's per-segment Villarrubia (`copilot/detect/segment_tip.py`, merged 20:00)
  may use better settings: compare before calling this a fair Villarrubia number.

**Dense tip model (2026-12-15 about 20:10, agreed with the user):** `tipnet.TipNetDense` draws the kernel
(81 x 145 px) directly as a height map from the trunk vector (linear -> 64 x 11 x 19 -> three upsampling conv
blocks; depth = softplus, centre forced to 0, so kernel <= 0 with the apex at the centre); apex, class and
own-error heads stay. Loss: the bounded `tipnet.union_l1` (no lobes, no smooth maximum). `train.py --model dense`
(best.pt by `union_nm`), `--union-train` (train lists from every `--data` folder: both sparse versions; evaluation
lists from the last folder: version 2). `infer.TipEstimator` and `t2_fair_eval.py` read the model type from the
checkpoint (`raw["kernel"]` for the dense model). Self-checks pass (`tipnet`, `train`).
- Overfit test (`scratches/t2_overfit_dense.py`, 64 fixed windows, 600 steps): lobe model 7.8 -> 1.26 nm bounded
  error, dense 25.2 -> 1.22 nm, both 100 % class accuracy. So capacity is not what limits the lobe model; the blur
  on unseen windows is averaging under uncertainty. Whether the dense head generalises better is open: sanity run
  `sanity_dense` (6000 steps, both sparse versions) started about 20:13 next to `t1_run1`.

**Lobe vs dense at equal training (2026-12-15 about 20:33; `t2_fair_eval.py` without Villarrubia, `T2_NO_VILL=1`;
`t2_fair_eval_sanity2.*`, `t2_fair_eval_sanity_dense.*`):** both 6,000 steps. Mean bounded error, nm, change visible:
lobe model 9.25, dense 8.55, nominal 10.21 (gain over nominal 0.96 vs 1.67). Per class (1 / 5 nm/px) dense vs lobe:
blunting 7.4 / 9.8 vs 8.7 / 10.1, fracture 8.5 / 9.0 vs 10.5 / 9.3, debris 9.1 / 10.3 vs 10.7 / 10.5, double tip
6.6 / 7.0 vs 6.0 / 6.9 (nominal 5.9 / 6.4: neither helps). Tip unchanged: dense 0.18, lobe 0.03. Confounded: the dense
run also trained on both sparse versions.

**Running: `t2_dense1`** (started 2026-12-15 20:37, detached, next to `t1_run1`): `--model dense --union-train --data
<data>/learned/windows,<data>/learned/windows_v2 --steps 200000 --hours 11 --eval-interval 5000 --workers 4`. Train
lists: train (v1 folder, unchanged), train_sparse from both folders; evaluation on tune and tune_sparse version 2.
Output `<data>/learned/runs/t2_dense1/`, `runs/t2_dense1.out`. Both runs share the GPU: each about 5.7 steps/s, so
correction at 21:37: `t1_run1` slowed to 3.4 steps/s (step 100,000, eval kernel 2.89 nm, nominal 4.88), so its 9 h
budget stops it about 02:40 near step 160,000; `t2_dense1` runs 6.2 steps/s (step 20,000, bounded 4.08 nm, nominal
5.06) and should reach 200,000 steps about 05:40. `best.pt` is written at every evaluation in both.
Dense inference checked 21:45: `python -m copilot.learned.infer <sanity_dense/best.pt>` passes (bit-identical across
calls, fresh estimators and processes; causal).
`environment.yml` update (scikit-learn, mcp) waits until no heavy job runs on this PC (rule of 19:20).

**Radius from the dense map (2026-12-16 09:56, simulation; regroup point 4):** `copilot/learned/radius.py`, numbers in
`results/track_t/t2_radius_rmse.json` (per window, blunting and fracture after the change, RMSE in nm):

| `t3_doubletip/best.pt` | tune | tune_sparse |
|---|---|---|
| constant 18 nm | 9.88 | 9.47 |
| apex head (before) | 8.06 | 13.19 |
| map, closest cap or plateau tip | 6.88 | 11.68 |
| the same, 18 nm where the map says < 4 nm | **6.52** | **8.38** |
| 95 % range (over scans) of the last row minus the constant | -4.02 to -2.72 | -1.56 to -0.64 |

- Curvature at the apex was tried and rejected: even on the TRUE tips it is 24 / 25 nm off, because a fractured tip is flat
  on top and its official radius is the plateau's. The closest-tip reader is 2.0 / 2.3 nm off on the true tips.
- The map alone still loses on `tune_sparse`. The win there needs the fallback: 17 % (`tune`) and 35 % (`tune_sparse`) of
  the windows look nominal to the network and get the constant. The fallback may only be used after an alarm or known
  change; the constant 18 nm is told the same. So on sparse samples the estimate is "network where it sees something,
  else 18 nm", and must be described that way.
- Choice of settings: 15 nm depth is the best depth on the true tips; the 4 nm limit is the best one on `tune`. Chosen on
  `tune_sparse` instead (18 nm) it gives 7.20 on `tune`, still better than the constant. `t2_dense1`, not used while
  choosing, gives 6.69 / 8.52. Not checked: per scan as in track A's bar (9.93 / 11.54), with the real alarm's delay
  and false alarms, and on the official val scans.

**Image with the tip removed (2026-12-16 09:56, simulation):** `results/track_t/t3_tip_removed.py` / `.json`, 960 damaged
scans, 717 where the change alters the image by > 0.3 nm. RMS difference to the true surface, median over scans, nm:

| class | n | raw image | nominal tip removed | network's tip removed | true tip removed (limit) |
|---|---|---|---|---|---|
| blunting | 182 | 0.99 | 0.96 | **0.71** | 0.60 |
| fracture | 195 | 1.41 | 1.38 | **0.69** | 0.56 |
| debris | 191 | 2.08 | 2.08 | **0.99** | 0.77 |
| double tip | 149 | 1.44 | 1.44 | 1.44 | 0.60 |

The network's version beats the raw image in 91 to 94 % of the scans for the first three. Uses 40 rows after the estimate's
line (finished image, not the live edge) and windows at least 60 lines after the onset.

**Double tips (same script):** no gain on any sample kind, also not on beads (9.83 against nominal 9.75, n 18) and sparse
blobs (8.18 against 7.80, n 21), where separate features should show the ghost. So a hidden second apex is not the whole
explanation; likely (not verified) the averaging loss prefers "no second apex" while its position is uncertain.

**Figures (10:01):** `t3_tip_removed.png` (one typical scan per class, chosen by rule, `t3_tip_removed_figure.py`) and
`t3_double_tip_maps.png`. In 20 random visible double tips the map shows nothing at the second apex in 15; in 2 it is
raised there and not at the mirrored place (offsets mostly along the fast axis; too few to conclude); in the other 3 the
map is a blunt round tip that covers both places. So the network mostly draws one round tip, not a blurred second apex: this does
not support the blur explanation as it stood. No route to a visible double-tip result by Thursday 10:00 (supervisor agreed).

**`copilot/learned/detector.py` (users' decision of 2026-12-16, H2 and M2):** the fixed 103-line onset is gone; the only
warm-up is the 128 lines the network needs, so the output did not change (old and new identical line by line on 3 tune
scans, `scratches/t3_detector_same.py`; replay audit passes). Environment variables replaced by the constructor arguments
`checkpoint` (default `t3_doubletip/best.pt`) and `every`; other variants are scored through a subclass.

**Shared record `TipMap` (agreed in substance with tracks A and B 2026-12-16; track B adds it to `copilot/contracts.py`):**
`TipMap(line, first_line, pixel_size_nm, kernel, valid_depth_nm, radius_nm, radius_is_fallback, class_probs, error_nm, source)`,
a log record type of its own, proposed every 16 lines. Kernel odd-sized (ours 81 x 145), finite, <= 0, 0 at the centre, second
apex at `kernel[40 + dv/px, 72 + du/px]` (tested, `scratches/t3_map_facts.py`).
- `valid_depth_nm`: below the scene's relief the map is untrained. The true relief is unknown in use; stand-in: 0.1 to
  99.9 % height range of the input window. 80 % of windows within 0.8 to 1.3 of the true relief on `tune` and 0.5 to 1.5 on
  `tune_sparse` where the relief is > 10 nm; often far too large on nearly flat scenes.
- `error_nm` = exp(log_err) - 0.05, cut at 0: good for ranking only (rank correlation 0.6), far too small as a number
  (blunting / fracture after the change: mean 0.68 / 0.50 nm estimated, 2.74 / 2.61 nm real on `tune` / `tune_sparse`).
- Track A's hook: `segment_tip.reconstruct(..., estimate=f)`, `f(trace, retrace, first, last, split, pixel_size_nm)` -> tip map or
  None, once per 128-line block after the alarm. Track A compares per scan with the official metric (constant 18 nm, its
  present method, ours); it needs the model file, which is only on PC 3.

**Hook for track A and per-scan radius (2026-12-16):** `copilot/learned/tip_map.py`, `block_estimate(...)` -> `TipMap`; model in
the repo, `copilot/learned/models/t3_doubletip.pt` (36 MB, weights only, identical answers; user approved the push).
`results/track_t/t3_block_radius.py`: 240 blunting and fracture scans per list, track A's 128-line blocks and its
combination rule, split at the TRUE onset. Pooled RMSE over the lines after it: 5.46 nm on `tune` (constant 18 nm: 9.75) and
7.76 on `tune_sparse` (9.57); 95 % ranges of the difference -5.14 to -3.46 and -2.67 to -1.01. The rule for choosing among
windows hardly matters (at most 0.2 nm). Open: the real alarm (delay, misses), done by track A with the official metric.

**Live tip for the demo (2026-12-16, simulation):** `tip_map.LiveTipMap` (reset, step per line record, a map every 16 lines from
line 127; slowest call 0.15 s on the CPU). On the demo scene (`results/track_t/t4_demo_scene.py`, seeds 0 to 3, radius 2 -> 15 nm
at line 200; tip error as in `copilot/viewer/tip_compare.py`, nominal tip 8.74 nm after the change): before the change at most
0.53 nm; first map after it (line 207) 2.2 to 6.9 nm, lines 223 to 271 mostly 2 to 5 nm, after about line 330 mostly 4 to
6.7 nm with the radius drawn too small (6 to 14 instead of 15 nm). The rise comes when the window no longer holds lines
from before the change; that this missing comparison is the cause is likely, not tested.

**Headline table (2026-12-16, simulation; `results/track_t/t3_tip_removed.json`, "table"):** medians over scans where the change
is visible, 95 % range in brackets, nm. Tip-shape error: rms height difference down to the scene's relief, apexes aligned.

| class (scans) | tip shape: nominal | tip shape: network | image: raw | image: network's tip removed | image: true tip removed |
|---|---|---|---|---|---|
| blunting (182) | 12.3 (10.2-14.4) | **1.2** (0.9-1.4) | 0.99 (0.76-1.52) | **0.71** (0.59-0.83) | 0.60 (0.55-0.76) |
| fracture (195) | 13.6 (11.8-15.6) | **1.8** (1.3-2.6) | 1.41 (0.91-1.79) | **0.69** (0.58-0.90) | 0.56 (0.49-0.62) |
| debris (191) | 12.1 (9.9-14.4) | **1.1** (0.9-1.2) | 2.08 (0.88-3.17) | **0.99** (0.76-1.24) | 0.77 (0.61-1.05) |
| double tip (149) | 10.7 (7.9-11.5) | 10.7 (8.5-11.5) | 1.44 (0.93-2.24) | 1.44 (0.89-1.97) | 0.60 (0.51-0.65) |

Scans differ a lot, so compare within scans: median change of the image error by the network, blunting -0.34 (-0.99 to
-0.15), fracture -0.42 (-0.68 to -0.26), debris -0.39 (-0.75 to -0.09), double tip -0.01.

**Double tips only (2026-12-16, `scratches/t4_double_only.py`):** 400 visible double-tip windows, dense model from scratch, 2,500
steps: the error on those same windows falls only from 8.85 (nominal) to 6.16 nm, the second apex is drawn in 18 % of them.
The second part (11,385 visible windows, from t3) was stopped at step 4000: 2 % on unseen windows. Same loss with the
dead zone, so this says nothing about whether double tips can be learned.
**Position map instead (`scratches/t4_position_head.py`):** the same 400 windows and backbone, asked for the offset of the
second apex in 5 nm bins: 100 % within one bin after 1,000 steps.

Why double tips are not learned (Fable advisor plus track T's tests):
- The loss `union_l1` cuts the drawn map off at the sample's relief. Below that limit it gives no correction at all. The
  second apex starts below it, so nothing pulls it up. Advisor's measurement on 300 visible double-tip windows: 93 % of the
  pixels the second apex should raise get no correction; blunting 26 %, fracture 33 %, debris 20 %, because those grow
  outwards from the main apex. Track T has not repeated the measurement; that the code cuts off this way is certain.
- It fits the memorise test: 400 windows, same backbone, 2500 steps each: height map 18 % right, position map 100 %.
- A loss without the dead zone alone does not place the apex (advisor, only the map head trained: 1 %, error 6.61 nm
  against nominal 7.20).
- Open: does the position answer work on unseen scans? **Answered 2026-12-16 10:55: no.**

**Position test on unseen windows (2026-12-16 10:43 to 10:55, `scratches/t4_position_head.py all`, log
`<data>/learned/runs/t4_position.out`, weights `t4_position.pt`):** 11,385 visible double-tip windows (train lists, both data
versions), 1,500 unseen (tune lists), backbone trained from scratch, 10,000 steps. Within one 5 nm bin: training 84 %, unseen
**7 %** (best constant guess 10 %), mirrored place 9 %; unseen cross-entropy rose 6.4 -> 17.6 throughout (memorising only).
Decision by rule 1 below (< 15 %): **stop**; pilot not started, no track T overnight run. Not tried, outside the marks: the
same test from the trained `t3_doubletip` backbone. Double tips stay with the classical route (Tim-SimuScan) or the illustration.
Moot since about 11:30: the classical route passed (24 of 24 on seeds 400-423, reported by Hack_Supervisor, recorded on the
[track B page](track-b-sim-control.md) `7c581cc`) and goes into the demo; track B has the hold-off and network-stopped notes.

**Bounded synthetic run (supervisor's 11:50 entry on the users' request; 2026-12-16 11:48 to 12:10, `scratches/t5_synth_double.py`,
`results/track_t/t5_synth_double.json`, weights `<data>/learned/runs/t5_synth.pt`):** double tips synthesised on the fly from all
22,802 clean windows (relief > 5 nm, 4,986 scans; train_sparse once, from `windows_v2/`), offset U(5, 40) nm, dz U(0, 3), x-flip;
`t3_doubletip` backbone, 15,000 steps. Sign checked first against the simulator (`scratches/t5_sign_check.py`): image
x(p) = max(S(p), S(p - d) - dz). Result at the end: synthetic tune windows 34 % within 5 nm (gratings 62 %); **real unseen windows
without gratings 11 %** (mark 40 %), mirrored 4 %, loss 7.71 -> 5.83 but flat from step 3,000; dz not learned (MAE 0.74 = constant
guess). Stopped, no tuning, no overnight run. Next step named by the supervisor, not started: a local autocorrelation input channel.
Confirmed for the supervisor: `union=True` over `windows,windows_v2` counts `train_sparse` twice (t4 tests were affected).

**Last bounded run, autocorrelation input (supervisor's 12:25 entry; 2026-12-16 12:26 to 12:49, `scratches/t6_ac_double.py`,
`results/track_t/t5_synth_double_ac.json`):** t5 unchanged plus a 4th stem channel, the normalised 2-D autocorrelation of the trace
window (new weights start at zero; step 0 identical to t5, checked). End: synthetic 35 % (gratings 58 %), **real unseen without
gratings 12 %**, mirrored 4 %, loss flat from step 3,000; no measurable change against t5. Failed; by the supervisor's rule no
further double-tip run and no overnight run. **Double-tip network work is closed**; the open problem as stated for the report:
about a third of synthetic and one in nine real double tips placed, height difference not learned.

**Answers given to the supervisor 2026-12-16 (message file 12:40 and 12:45):** `block_estimate` runs on CPU without a GPU
(`scratches/t6_cpu_time.py`: 2.4 to 3.8 s per damaged scan for the whole reconstruction); `copilot/detect/submission.py` uses it
correctly; no track T number needs a rerun with model_v3 (none sits behind an alarm); the network has no scan-speed input, the
line rate varies 1.0 to 2.5 Hz in all lists and the tip error does not rise with it (`scratches/t6_speed_table.py`); a 90 degree
rescan would likely help the second apex's slow-axis offset (opinion, not built).

**Double tips reopened by the users: separable-only run t7 (supervisor's 14:02 entry; 2026-12-16 14:12 to 15:13,
`scratches/t7_separable.py`, `results/track_t/t7_separable.json`, per scan `t7_by_scan.json`, weights `<data>/learned/runs/t7_separable.pt`).**
Users' hypothesis: most training double tips have no separate ghost copy (maximum rule; objects wider than the shift), see
`results/supervisor/double_tip_organisers_examples.md`. Separable window: with-minus-without difference (real: clean twin = same label
with class 0, exact, `scratches/t7_twin_check.py`) > 1 nm on >= 50 pixels that are background in the clean image and also halfway back
along the shift, >= 3/4 of all raised pixels. Scenes: fibres, rings, four sparse kinds. Train: synthetic separable only (11 % of
candidates), t3 backbone, 15,000 steps. Real test: 1,081 windows from 279 of 1,160 double-tip scans (tune and train lists, none in
training). **Result: 43 % within 5 nm (95 % over scans 37-48 %), mirrored 3 %: passes the fixed marks**; 5 nm pixels 81 %, 1 nm pixels 6 %;
fibres 48 %, rings 57 %, sparse kinds 0-21 %; height difference learned (MAE 0.38 nm). Not tested: a "no double tip" answer and the
false-find rate (the network always proposes a shift); windows were chosen with the truth. Recommendation sent: report statement yes,
live view not tonight; next step would be a presence test, not more training. Waits for the users via the supervisor.

**Hold option result (2026-12-16 10:55, `results/track_t/t4_hold_check.json`):** demo scene new seeds 10-21 (12): 4.88 -> 3.86 nm,
difference -1.02 (-1.45 to -0.62); gradual blunting (24): 2.89 -> 12.49, +9.61 (6.05 to 13.28), hold better in 4 of 24;
fracture (24): 5.60 -> 6.04, +0.44 (-3.46 to 3.90). Fails the users' rule (must help on >= 24 non-demo scans incl. gradual
blunting): **default stays off**. Told track B via [messages](../messages/t-to-supervisor.md) (11:00 entry; no direct route to PC Nick).

Plan (OKed by the supervisor 2026-12-16 about 10:45, with the marks below; they were written and fixed before any
result on unseen windows was read; nothing started):
1. Go on only if the second apex is placed within one 5 nm bin in at least 40 % of unseen windows (best constant guess:
   10 %). Between 15 and 40 %: one retry of about 45 min from the trained backbone (30,000 steps). Below 15 %: stop.
2. Pilot of about 2 h this afternoon, starting from `t3_doubletip`: extra output for the second apex's position, depth and
   radius; cross-entropy on the position for visible double tips only; loss without the dead zone (where the true tip is
   above the limit |drawn - true| uncut, elsewhere only what sticks out above it); full mix with `--double-share 0.33`.
   Map shown = the higher of the drawn map and the second apex, only if the double tip is likely.
3. Check before 18:00: placed right in at least 50 % of unseen visible windows, at the mirrored place in at most 5 %, other
   classes at most 0.2 nm worse than now (visible-change error 3.83 nm). Passed: one overnight run, result Thursday 07:00.
   Not passed: stop; the double tip stays with the classical route or the illustration.
4. After the pilot also report the two headline metrics on double tips (tip-shape error and image error after tip removal,
   against the nominal tip): the users' pass mark for the demo is "found in at least 20 of 24 demo runs and tip error better
   than the nominal tip".

Users' closing decisions, relayed by the supervisor 2026-12-16 (its regroup page follows after about 13:00):
- P1 Double tip, two routes. (1) Track T as planned here. (2) A classical route by session Tim-SimuScan on PC Tim with its own
  files: a demo scene with a double tip, a check for the double image, the two-peak tip read from isolated spikes; hard stop
  18:00. For scenes with isolated sharp objects only, not for the official table. Whichever passes goes into the demo; if
  neither, an illustration, named as an open problem.
- P2 Video: live view as an operator sees it (scan, live tip picture, tip-removed image), no truth during the scan; one
  "check against truth" frame at the end, with the error curve. Tables and images against the truth go into the document.
- P3 Metrics: the radius goes into the official table; headline numbers for the tip shape are tip-shape error (rms height
  difference, apexes aligned) and image error after tip removal.
- P4 Viewer layout: track B's proposal A, "operator's screen" (built).
- Order today: alarm, demo chain, quality score, critic's fixes, graphite. Demo chain complete tonight, recording Thursday 08:00
  to 10:00, numbers and clean-up until 12:00. SimuScan not run, no message to the organisers, no publishing by any session.


**Decided by the users (relayed by the supervisor 2026-12-16):** no more work on the radius number for other tip kinds; tip shape
stays a core deliverable; double tips are the centrepiece of the presentation and are pursued: advisor discussion and
an overfit test on pure double-tip windows first, plan to the supervisor before any long training.

**Call time:** one call (both 512-column halves) 105 ms on the CPU (4 threads), 6 ms on the GPU.

**`t3_doubletip` result (2026-12-16 09:45):** ended 09:20 after all 120,000 steps; `best.pt` = step 100,000 (bounded
2.11 nm, nominal 5.06). Fair evaluation (`results/track_t/t2_fair_eval_t3_doubletip.json`): double tips 6.31 / 7.09 nm
(1 / 5 nm/px), no change from `t2_dense1` (6.28 / 7.11), still worse than the nominal tip (5.89 / 6.40); so more double
tips in the mix is not the fix. Other classes and the radius gain slightly: change visible 4.01 -> 3.83 nm, radius RMSE
8.06 (`tune`) / 13.19 (`tune_sparse`) against 9.88 / 9.47 for the constant 18 nm tip. `t3_doubletip/best.pt` is the best
dense model now. Figures redrawn with t3. Details: [morning report](2026-12-16-track-t-morning-report.md), addendum.
Next (regroup point 4): radius from the dense map until 18:00; if it does not beat the constant tip on both `tune` and
`tune_sparse`, the network is used as tip-shape picture in the demo only.

**Handoff 2026-12-16 09:01 (session cleared after this):** [session](../sessions/2026-12-16-090100-pc3-track-t-before-clear.md).
Overview figures: `results/track_t/t2_results_overview.png`, `t2_training_curves.png` (`t2_overview.py`; re-run
after `t3_doubletip` ends at 09:50 to add it). Next steps are in the handoff.

**Morning report 2026-12-16 08:35: [track T morning report](2026-12-16-track-t-morning-report.md)** (fair evaluation of both night models per class, radius vs track A's 18 nm bar).

**Night state (2026-12-16 05:07, hourly sync from PC 3):**
- `t1_run1` (lobe model) ended at its 9 h budget at step 147,093 (about 02:37). Last eval: kernel error 2.69 nm
  (nominal 4.88), class accuracy 0.665, radius MAE 3.89 nm. `best.pt` = step 125,000 (kernel error 2.62 nm).
- `t2_dense1` (dense model) at step 195,000 of 200,000, ends about 05:15: bounded error 2.21 nm (nominal 5.06), radius
  MAE 2.75 nm (5.05 at step 20,000: the radius head now learns), class accuracy 0.68. Train error 1.43 nm vs eval
  2.21: overfitting begins; `best.pt` is kept by eval error.
- Next (with a person, from 08:00): fair evaluation per class of both (`T2_NO_VILL=1 python results/track_t/t2_fair_eval.py
  <runs>/<run>/best.pt 0 _<run>`), double tips as their own row; then decide on `t3_doubletip` (plan below).
  `environment.yml` update once no training runs. The `train.py` options for `t3` are still uncommitted, untested.

**Done: `t3_doubletip`** (ran 2026-12-16 06:12 to 09:20, detached; started once both night runs had ended, memory
was free and the new options passed their self-check; the wait-then-start script was no longer needed):
`python -m copilot.learned.train t3_doubletip --model dense --union-train --data <data>/learned/windows,<data>/learned/windows_v2
--double-share 0.33 --init <data>/learned/runs/t2_dense1/best.pt --lr 1e-4 --steps 120000 --eval-interval 5000
--workers 4 --until 2026-12-16T09:50` (resumable with the same command; ends at 09:50 at the latest).
- Data mix (`config.json` "mix"): 144,000 windows, 90,571 with a changed tip, 22,635 of them double tips (25.0 %),
  15,828 with the second apex visible by the proxy (70 % of the double tips). Visible double-tip windows weighted
  1.684, so double tips are 33.0 % of the changed-tip windows drawn (visible ones 26.3 %). Nothing dropped.
- Start point: `t2_dense1/best.pt`; learning rate 1e-4 (a 300-step smoke run `smoke_t3` at 3e-4 rose from 2.21 to
  2.34 nm bounded error, so a gentler rate for fine-tuning).
- Smoke checks 2026-12-16 06:10: `python -m copilot.learned.train` "all checks passed" (with 24 GB RAM free it ran in
  seconds; last night's stall was memory), smoke run 300 steps.
- How to read: `runs/t3_doubletip/log.jsonl` (bounded error `union_nm`, class accuracy); the real test is the fair
  evaluation per class with double tips as their own row, against `t2_dense1` and `t1_run1`:
  `T2_NO_VILL=1 python results/track_t/t2_fair_eval.py <runs>/t3_doubletip/best.pt 0 _t3_doubletip`. The class head
  sees more double tips than the real mix, so its double-tip probability is biased upward (note for detector use).

**Earlier: `t3_doubletip` not queued (2026-12-15 about 23:40; supervisor's request relayed by the user at about 22:00, with
"if this cannot be made safe in about an hour, do not queue it").** Why:
- Memory: at 23:35 the PC had 1.1 of 31.7 GB RAM and 2.1 GB page file free with `t1_run1` and `t2_dense1` running;
  `t2_dense1`'s four loader workers hold 5.0-5.7 GB working set each, `t1_run1`'s six about 0.8 GB (cause of the
  large worker sets Not verified: memory-mapped shards of both data folders are a candidate). A second dense run on
  the same data next to `t2_dense1` would need about the same again and does not fit even after `t1_run1` ends at
  about 02:40; paging or an out-of-memory failure could also stop `t2_dense1`.
- No smoke test possible: the training self-check stalled for an hour under that memory pressure (stack dumps:
  inside the loss, with 15 s of CPU in 11 min, i.e. paging), so the new code could not be tested; untested code is
  not queued for an unattended night. The two trainings were not touched.
Built (`copilot/learned/train.py`; tested and committed 2026-12-16 06:15):
- `--double-share 0.33`: sampling weights that raise double tips to that share of the windows with a changed tip,
  by weighting double-tip windows whose second apex is visible (proxy `double_tip_visible`: newest stripe's relief
  above the second apex's recess + 0.3 nm, and lines since the onset x pixel size >= |dv|); nothing dropped; the mix
  before and after is written to `config.json`. Before: double tips about 25 % of the changed-tip windows (4 classes
  about equal, 108,000 windows lobe data; 144,000 with both sparse versions).
- `--init <checkpoint>`: model weights of another run as the start (retries, since `best.pt` is written in place).
- `--until YYYY-MM-DDTHH:MM`: time budget to an end time.
Plan for 2026-12-16 (proposal): once both runs have ended, run `python -m copilot.learned.train` (self-check, now
covering these options), a smoke run of a few hundred steps, then `t3_doubletip`:
`python -m copilot.learned.train t3_doubletip --model dense --union-train --data <data>/learned/windows,<data>/learned/windows_v2
--double-share 0.33 --init <data>/learned/runs/t2_dense1/best.pt --steps 60000 --eval-interval 5000 --workers 2
--until 2026-12-16T18:00` (fewer loader workers for memory). The bar from track A's benchmark (constant 18 nm tip:
9.9 / 11.5 nm on tune / tune_sparse) must first be matched to our error measure: check track A's definition.

**Stale data:** the `train_sparse` and `tune_sparse` windows (3,600 scans) were built from sparse scenes version 1.
Track A's `2355566` (merged 2026-12-15 about 17:57) added a pixel-scale texture (version 2), so `t1_run1` trains and
evaluates its sparse part on the old surfaces. Version 2 sparse windows are built (2026-12-15 about 18:05, 72 shards,
11 GB, no errors; differ from version 1 as expected) in `<data>/learned/windows_v2/`, the old ones stay in place
for `t1_run1`. The next run needs the non-sparse shards of `windows/` and the sparse ones of `windows_v2/`: either
use `train.py --data <data>/learned/windows,<data>/learned/windows_v2` (done 18:25).
Orchestrator, relayed by the user (2026-12-15 about 20:00): `t1_run1` trains on older data than the rest of the
project (sparse version 1). The user's view: that can help as well. So the next run may train on both versions
(more variety) instead of replacing version 1; `data.shards` currently takes each list from one folder only, so this
needs a small change (both folders for the sparse lists, evaluation on version 2).

**Open (T1/T2):** read `t1_run1` and `t2_dense1` in the morning; fair evaluation of both final models; rerun the official val score with the better one; the next run
uses `--data <data>/learned/windows,<data>/learned/windows_v2`; the macro-F1 ideas above; the first accuracy
number on the tune scans (tip, T2) and the comparison with Villarrubia and ColabBTR (T3); a "stripe valid" head
needs invalid examples; the windows hold no DNA-like low-relief scenes (track A's lists have none). Both people look after PC 3.

## Evening and night 2026-12-16 (track T, PC 3; details and numbers in `../messages/t-to-supervisor.md`, entries 16:12 to 23:00)
- **t8** (no training): a 5x5-binned view lifts t7 at 1 nm only from 6 to 11 %; presence from t7's own outputs is not separable enough
  (AUC 0.76-0.88). `scratches/t8_*.py`, `results/track_t/t8_*.json`.
- **t9** (shift bins + "no second apex", all scenes, real twin-labelled double tips; 16:45-18:12): separable 33 % found and placed
  (95 % 21-45 %; mark 40 % missed), false finds 1-4 % (marks met). `scratches/t9_overnight.py`, `results/track_t/t9_overnight.json`.
- **t10** (map route on observable cases, users' question; PC Tim): lobe drawn but placed in 2 %; the separate shift output is justified.
  `scratches/t10_map.py`, `results/track_t/t10_map.json`.
- **1 nm cause** (`scratches/t10_questions.py`): placement falls from ~80 % to ~10 % beyond about 8 px of shift at both pixel sizes;
  t3's double-tip windows were 2 % separable, 37 % unchanged.
- **t11** (view built for 1 nm, users' H1; started 18:21 here, until 06:30 or 60,000 steps about 00:20): 36 % at step 45,000 (t7 6 %),
  false finds 0-4 %, fails track B's demo gate. `scratches/t11_view1nm.py`, `results/track_t/t11_view1nm.json`, log `<data>/learned/runs/t11.out`.
  To do in the morning: re-evaluate its final weights with the fast path off (fast path had no effect on t7: `t7_by_scan_fastpath_off.json`).
- **t12** (demo kind: spikes and pillars, PC Tim, started by `Tim-SimuScan`): track B's gate met on seeds 500-511 from step 5,000
  (double present and placed 12/12, blunt and fresh 0/12); final 48-seed test at 06:30. Specialised (organisers' scenes 0-4 %).
  `scratches/t12_demo_kind.py`, `results/track_t/t12_demo_kind.json`; weights on PC Tim `HackathonNSF_ext\track_t\`.
- **t13** (free tip shapes for lopsided tips; users' order; built and run by session `ToBeAnounced` on PC Nick from track T's advice,
  21:45 entry): `copilot/learned/free_shape.py`, `scratches/t13_*.py`, `results/track_t/t13_free_shape.json` (not track T's own code).
- **`LiveSecondApex`** (`copilot/learned/second_apex.py`): track B's interface; `view=2` for t11 / t12 weights; t7 weights committed as
  `copilot/learned/models/second_apex.pt` (users' OK). Committing t12's weights needs the users' OK.
- Report text `results/track_t/report_text_track_t.md` in the users' style; architecture answer in the 18:10 entry.
- **Done at 00:35:** t11 final 39.9 % (4x view; 33-47 %; t7 6 %), fast path off identical; t12 final passes the gate on 48 seeds
  (23:55 entry); report text updated. **Morning (06:30):** read t13 (origin, PC Nick) and track B's all-answers numbers for t12 (command
  for PC Tim in the 23:55 entry); weights of t12 into the repo only with the users' OK;
  the panel switch is track B's and the users' call.
