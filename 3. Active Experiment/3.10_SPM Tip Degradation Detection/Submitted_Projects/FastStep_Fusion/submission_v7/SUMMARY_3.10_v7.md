# Challenge 3.10 — FastStep-Fusion summary (Fusion2 + classifier2)

**Team MoteForge** — Peter Zhou, Houxi Zhou

## Overview

This detector finds SPM tip degradation online, line by line, from the streamed trace/retrace
rows of a 1024-line scan, and returns (i) a calibrated per-line degradation probability
`p_deg(y)`, (ii) final class probabilities over {clean, gradual blunting, abrupt fracture,
double tip, debris pickup}, and (iii) a post-scan reconstruction of the effective tip radius
per line and the deconvolved surface height map. Inference is NumPy/SciPy-only (no PyTorch,
no scikit-learn, no joblib at inference time) plus the Python standard library;
deterministic and strictly causal: row `y` uses only rows `0..y`, and only `finalize()` sees
the whole scan. At `p_deg >= TAU` (0.19943460553660383, official pooled-40 clean
calibration) a scan is flagged, onset is the first crossing, and the predicted class is
`1 + argmax(class_probs[1:])` at the last line.

## How it works

- **Morphological cascade (earlier v6 detector, reimplemented in NumPy):** causal features
  from `detector_core.py`, `online_feats.py`, `online_levels.py` feed exported HistGBDT
  models evaluated by `hgb_fast.py`, combined with **FastStep**, a physics branch that
  detects abrupt tip changes at 0-1-line latency from persistent row-to-row innovation
  statistics.
- **SynthSeq streaming expert:** a 5-class row-sequence MLP (`477 -> 96 -> 48 -> 5`, 39
  causal row features x 12 memory blocks + 9 context features) trained on 1,200 simulator
  strips (analytic + procedural look-alike surfaces) plus the 150 public training scans with
  scan-grouped out-of-fold validation. Its logit margin
  `raw_seq = log(sum(p[1:]) / p[0])` is used as evidence only after `k_seq = 3` consecutive
  rows above a train-only floor `q_seq = 7.3906`.
- **Double-tip ghost expert:** a causal shifted cross-row correlation + two-block
  persistence model (`ghost.py`, `ghost_feats.py`, `ghost_model_synth0.npz`) whose evidence
  is admitted only when the base evidence has approached its trigger
  (`cummax(e_base) >= 0.7895`).
- **Fusion2 (`fusion2.py`):** a shared-exceedance mapping
  `E = max(p_v6/tau_v6, p_fast/tau_fast, e_seq, e_gsolo)`,
  `p_deg = clip(E * 0.196405, 0, 1)`, with guards and constants selected on train and `tau`
  fixed by the official pooled-40 rule. Complementary experts therefore contribute without
  independently inflating the calibrated threshold.
- **Trigger-aligned classifier2 (`classifier2.py`):** a `530 -> 64 -> 32 -> 4` MLP
  (ensemble weight 0.15 with a frozen v6-synthetic classifier) applied at the Fusion2
  anchor line. Its 530 features combine 484 anchor-aligned shape/context features (including
  expert-channel summaries) with 46 Fusion2 evidence and compatibility features. It replaces
  the earlier v1 classifier (validation macro-F1 0.619 -> 0.639; class 3/4 recall improved).
- **Reconstruction (`recon_v7.py`):** a shape-constrained monotone fit to the causal radius
  curve (rolling median + least-squares ramp, clipped to [2, 80] nm) and a Villarrubia
  erosion deconvolution (ladder 1.25, depth 12 nm; shape-fit kernel when the predicted class
  is 1/2 and shape r2 >= 0.4, else a time-constant kernel).

## Verified official results

All numbers below were reproduced independently with the organizers' `score.py` / `metrics.py`
on the official gated validation and train runs and the raw + causality-audit synthetic
holdout run (`../reports/final_certification_310.md`).

| split | tau | clean FA | valid / prem / miss | mean / median latency | macro-F1 | radius RMSE nm | surface RMSE nm |
|---|---|---|---|---|---|---|---|
| val (50, gated) | 0.19943460553660383 | 2/10 (`val_001`,`val_024`; pooled 2/40 = 5.0%) | **31 / 3 / 6** | **106.73 / 1.0** | **0.6394** | **5.663** (n=20) | **3.230** (n=34) |
| train (150, gated) | same | 0/30 | 97 / 6 / 17 | 113.09 / 5.0 | 0.8486 (in-sample) | 5.728 (n=60) | 2.796 (n=104 sha-verified; 2.776 n=105) |
| synth holdout (80, raw + audit) | same | 4/16 | **59 / 0 / 5** | **70.63 / 1.0** | **0.6753** | 4.857 (n=32) | 3.667 (n=64) |

- Official `score.py calibrate` on the runtime val+train predictions returns tau =
  0.19943460553660383, identical to the embedded constant. It differs by 1.406e-9 from the
  offline Fusion2 tau 0.199434606942551; trigger sets and anchors are identical on all 280
  val/train/holdout scans, and all official metrics are identical at either tau.
- Runtime vs offline Fusion2: val max |delta p| 3.1e-6, 0/50 trigger or class differences;
  holdout 1.6e-6, 0/80 trigger differences. The runtime train run uses the full
  SynthSeq/classifier2 models (100/6/14 OOF reference -> 97/6/17 runtime, mean 110.32 ->
  113.09) because a few weak `raw_seq` rows near `q_seq` shift between fold and full models;
  train macro-F1 0.8486 is in-sample and not a generalization estimate.
- Validation per-class F1: [0.667, 0.737, 0.667, 0.421, 0.706]; confusion and per-class
  tables are in `../reports/v7_2_official.md`. Radius c1/c2: val 4.66/6.67, train 4.61/6.85,
  holdout 4.54/5.18 nm.
- Runtime: 43.9 s/scan (val mean, 4 workers), 50.1 s/scan (train, 5 workers), 44.0 s/scan
  (holdout, 4 workers with audit replay); 32.4 s standalone; runtime guard OK with
  `blocked_modules_used = NONE`.
- Gain vs the official baseline (validation, same metric code): 16/1/23, mean 283.2,
  macro-F1 0.251, radius 12.07, surface 3.64 -> **+15 valid, -17 missed, mean -62%,
  macro-F1 +0.388, radius -53%, surface -11%** (same 34 analytic scans).
- FastStep-Fusion vs the intermediate build (v6 + FastStep, earlier classifier): validation
  29/2/9, mean 142.1, macro-F1 0.562 -> 31/3/6, mean 106.7, macro-F1 0.639; holdout
  56/0/8, mean 95.8, clean FA 3/16 -> 59/0/5, mean 70.6, clean FA 4/16.

## Verification and protocol

- **Official harness only:** official `score.py run` (prediction-gated for val/train, raw
  path with `--audit-cuts 1` for holdout), official `score.py calibrate`, official
  `score.py score --truth`; score JSONs are stored under `../reports/`.
- **Causality:** the official decoy-replay causality audit passes on all 80 holdout scans;
  an independent audit on validation confirms bit-exact prefix replay. No scan-id, label,
  ordering or filename features are used.
- **Train-only selection:** guards, floors and model seeds were chosen on train (grouped OOF
  CV and train clean peaks); the official pooled-40 tau is the only validation-informed
  constant, as required by the protocol; validation and holdout were each scored as frozen
  checks.
- **Fresh synthetic holdout:** 80 scans generated with unseen seeds, never used for
  selection, scored on the raw path with truth. It exposed the main risk (clean FA 4/16).
- **Reproducibility and blind test:** `run_blind_sharded.py` streams the organizers'
  `blind_submit.py` over 4 shards with `--detector detector_v7:Detector --tau
  0.19943460553660383 --shards 4`; 50 predictions were written in 317 s and validated
  against the manifest and template (12 exact columns, sha256 match, all range/probability/
  flag invariants pass). File (not redistributed here): `predictions_v7.csv`, MD5
  `d5a3a59b77d5597b788c0336ee33e13e`. Blind statistics: 39 flagged / 11 clean; class counts
  9/9/10/11; onset median 462 (mean 473.0, range 119-902); 42/50 flag agreement with the
  earlier v6 detector and a strict superset (8 newly flagged, 0 dropped). No tuning used
  blind data.

## Limitations

- **Clean false alarms:** public pooled FAR is exactly at the 5% budget (val 2/10 = 20%;
  train 0/30). Fresh synthetic holdout clean FA is 4/16 = 25% (one new false alarm,
  `scan_syn_02075`, from the SynthSeq/ghost branch). Unseen clean scans with extreme natural
  row transitions can fire; blind flags (39) exceed v6 (31), so hidden clean scans are the
  main blind risk. Raising `q_seq` or using the intermediate build is the conservative
  fallback, at a cost in weak sequence catches.
- **Classifier:** validation macro-F1 0.6394 is below the 0.72 stretch target; class 3
  (double tip) F1 is 0.421; source transfer is weak (validation analytic 68% vs non-analytic
  44%; leave-source-out accuracy 0.20 on 15 train scans). A third classifier variant (train
  CV 0.75) did not transfer to validation (0.615); blunt, ghost-ensemble and real-source
  ghost variants were not adopted.
- **Train metrics are in-sample** for SynthSeq/classifier2 and show a small full-vs-fold
  discrepancy (97/6/17 runtime vs 100/6/14 OOF); validation and holdout are the
  generalization evidence.
- **Reconstruction:** radius 5.66 nm misses the 4.5 nm target (class-2 amplitude bias
  dominates); surface is unchanged within noise vs the earlier v6 detector (class 3/4
  kernel-limited, 3.6-6.6 nm on validation).
- **Runtime:** 44-50 s/scan under contention (~32 s standalone), slower than the intermediate
  build; hidden-test timeout risk depends on organizer hardware and worker count.
- **Small samples:** validation n=50 (one scan = 2% F1, one clean scan = 10% validation
  FAR); classifier seed variance is about +/-0.02; one train truth surface (`scan_train_146`)
  fails its manifest sha check and is reported separately.

## Files

Runtime: `detector_v7.py` (`Detector`) and supporting modules in `submission_v7/` (see
`README_v7_2.md` for the full list). Certification: `../reports/final_certification_310.md`,
`../reports/certification_checks.json`, `../reports/official_score_*_cert.json`.
Blind output (submitted separately; not redistributed here): `predictions_v7.csv`
(MD5 `d5a3a59b77d5597b788c0336ee33e13e`).
