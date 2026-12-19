# submission_v7 — FastStep-Fusion runtime package (Fusion2 + classifier2)

Challenge 3.10 (SPM tip degradation detection). NumPy/SciPy-only inference (no PyTorch, no
scikit-learn, no joblib at inference time) plus the Python standard library; deterministic;
strictly causal (row y uses only rows 0..y; finalize uses all rows).

## Components

- **Detection fusion — Fusion2** (`fusion2.py` + `fusion2_calib.json`):
  `E = max(e_base, e_seq, e_gsolo)`, `p = clip(E * scale, 0, 1)`, `TAU = 0.19943460553660383`
  (official pooled-40 clean calibration; see below).
- **Morphological cascade.** Exported HistGBDT models `det_synth_v2` / `det_synth_v3`
  evaluated by `hgb_fast.py` (NumPy tree evaluator) on 158 causal features from
  `detector_core.py`, `online_feats.py`, `online_levels.py`.
- **SynthSeq row-sequence expert** (`synthseq/`): streaming 5-class MLP
  (`SynthSeqDetector`, `synthseq/models/synthseq_mlp.npz`),
  `raw_seq = log(sum(probs[1:])/probs[0])`, admitted for `k_seq = 3` consecutive rows at or
  above `q_seq = 7.390645734881858`.
- **Double-tip ghost expert** (`ghost.py`, `ghost_feats.py`, `ghost_model_synth0.npz`):
  `GhostExpert` raw logit admitted when `raw >= 3.5` and causal
  `cummax(e_base) >= 0.7895214406122943`.
- **Classifier2** (`classifier2.py`, `classifier2_model.npz`): MLP 530 -> 64 -> 32 -> 4
  (L2 alpha 3) blended with weight 0.15 with a frozen v6-synthetic HistGBDT, on 530 features
  at the Fusion2 anchor (484 anchor-aligned plus 46 fusion extras). The earlier classifier
  (`classifier.py`, v1 feature builder) is kept as a fallback (`USE_CLS2=False`).
- **v6 compatibility features.** `v6_cls.py` + `v6_cls_model.npz` (float64 export of the
  earlier v6 classifier) and `det_synth_v1_model.npz` reproduce the earlier detector's
  last-line class probabilities (`x_v6_last_q_*`).
- **Expert-channel features.** `online_expert.py` matches the cached batch extractors
  (`a_smax` uniform_filter1d, `a_q99` np.quantile, `ac_fix_r20` lags 11..20).
- **Reconstruction.** `recon_v7.py`, `radius_features.py`, `radius_v1_model.npz`,
  `radius_v2_model.npz`: per-line tip radius (shape-constrained monotone fit) and
  Villarrubia erosion deconvolution.
- **Not imported by `detector_v7.py`:** `fusion.py`, `fusion_calib.json` (earlier fusion
  rule kept for reference only).

## Files

Runtime code: `detector_v7.py` (entry `Detector`), `detector_core.py`, `online_feats.py`,
`online_levels.py`, `online_raw.py`, `online_expert.py`, `faststep.py`, `fast_abrupt.py`,
`hgb_fast.py`, `export_gbdt.py`, `fusion2.py`, `fusion2_calib.json`,
`synthseq/{stream,features,model_numpy}.py`, `synthseq/models/synthseq_mlp.npz`,
`ghost.py`, `ghost_feats.py`, `ghost_model_synth0.npz`, `classifier.py`, `classifier2.py`,
`classifier_features.py`, `classifier_hgb.npz`, `classifier_meta.npz`,
`classifier_v6_synth.npz`, `classifier2_model.npz`, `v6_cls.py`, `v6_cls_model.npz`,
`det_synth_v1_model.npz`, `det_synth_v2_model.npz`, `det_synth_v3_model.npz`,
`radius_v1_model.npz`, `radius_v2_model.npz`, `radius_features.py`, `recon_v7.py`,
`online_names.npy`, `levels_names.npy`, `run_blind_sharded.py`.
Provenance only: `fusion.py`, `fusion_calib.json`.

## Detection score (Fusion2, `fusion2.py`)

```
e_base(y)  = max(p_v6(y)/0.9752239584922792, p_fast(y)/0.45550024509429937)
raw_seq(y) = log(sum(class_probs_seq[1:]) / max(class_probs_seq[0], 1e-300))
run_seq(y) = k_seq (=3) consecutive rows with raw_seq >= q_seq (=7.390645734881858)
e_seq(y)   = TAU_E + (raw_seq(y) - q_seq)      if run_seq(y) >= k_seq else 0
e_gsolo(y) = TAU_E + (raw_gsolo(y) - 3.5)      if raw_gsolo(y) >= 3.5 and cummax_{t<=y} e_base(t) >= 0.7895214406122943 else 0
TAU_E      = 1.0154256233657182
E(y)       = max(e_base(y), e_seq(y), e_gsolo(y))
p_deg(y)   = 0 if y < 103 else min(E(y) * 0.19640493833660347, 1.0)
TAU        = 0.19943460553660383
```

`TAU` is the official `score.py calibrate` value on the runtime validation + train
predictions (pooled 40 clean scans; nextafter of the third-highest clean peak, so the
runtime float32 clean peak gives 0.19943460553660383). It differs by 1.406e-9 from the
offline float64 Fusion2 value 0.199434606942551; triggers and anchors are identical on all
280 validation + train + holdout scans. All constants are in `fusion2_calib.json`; guards
and constants were fixed on train-only statistics plus the official pooled-40 clean
calibration rule (see `../reports/v7_2_official.md`).

## Classifier2 features (at last line, anchor from `fusion2.anchor_of(p_deg, TAU)`)

530 features in `classifier2_model.npz['names']` order:

1. 484 anchor-aligned features = `classifier_features.extract(d, j, pitch, meta)` (319) +
   `extract_h(h_arrays, j)` (165, expert-channel features from `online_expert.ExpertRows`);
2. 46 Fusion2 extras: anchor/triggered/evidence for base/seq/gsolo, SynthSeq probabilities
   at the last line and anchor (`x_seq_q_*`), v6 detector last-line class probabilities
   (`x_v6_last_q_*`), and frozen v6-synthetic HGB probabilities at the Fusion2 anchor
   (`x_q6_*`).

`probs[0] = 1 - p_last`, `probs[1:] = p_last * q` (normalised), `p_last = p_deg[-1]`.
Predicted class = 0 if untriggered, else `1 + argmax(probs[1:])`.

Note on `x_q6_*`: the frozen classifier2 pipeline used the cached v6 feature rows for scans
whose Fusion2 anchor/triggered equal the base-fusion anchor/triggered (interleaved
`lev_d_i, lev_post_i` feature order) and recomputed rows for moved anchors (grouped order).
`detector_v7.py` reproduces that convention (`changed` flag from the base-fusion score), so
the runtime q4 on the validation scans matches the offline classifier2 outputs to < 1e-6.

## Runtime checks

- SynthSeq streaming probabilities vs batch features: max |diff| 1.2e-7..1.0e-6 (float32
  softmax rounding); GhostSolo streaming logit vs the batch extractor: max |diff| 1.4e-6
  (`val_018`) / 1.9e-6 (`val_003`).
- Full detector streaming vs offline Fusion2 arrays: max |diff| `p_deg` 1.3e-8..1.1e-6 on
  five validation scans, trigger sets identical.
- All 50 validation scans, runtime vs offline arrays: max |p diff| 3.1e-6, max |q4 diff|
  6.9e-7, 0/50 predicted-class differences, macro-F1 0.639422 == offline.
- Runtime guard (see `../reports/runtime_guard_v7_2.txt`):
  `OK detector_v7:Detector: 1024 lines in 32.4s; p_max=0.1978; finalize_keys=[tip_radius_per_line, surface]; blocked_modules_used=NONE`.
- Holdout runtime vs offline: max |p diff| 1.64e-6, 0/80 trigger-presence differences.
- Final threshold check (embedded TAU): `val_029` and `val_005` reproduce the saved run
  outputs bit-exactly (`p_diff=0.0`, `cls_diff=0.0`; `val_005` peak 0.1994346055366038 <
  TAU, untriggered).

Official results, exact numbers and caveats: `../reports/v7_2_official.md` and
`../reports/v7_2_official_results.json`.

## Official results (validation / train / holdout runs)

| split | tau | clean FA | valid / prem / miss | mean / median latency | radius RMSE nm | surface RMSE nm | macro-F1 |
|---|---|---|---|---|---|---|---|
| val (50, gated) | 0.19943460553660383 | 2/10 (`val_001`,`val_024`) | 31 / 3 / 6 | 106.7 / 1.0 | 5.66 (n=20) | 3.23 (n=34) | 0.6394 (cls2) |
| train (150, gated) | 0.19943460553660383 | 0/30 | 97 / 6 / 17 | 113.1 / 5.0 | 5.73 (n=60) | 2.78 (n=105) | 0.8486 (in-sample) |
| synth_holdout (80, raw + audit) | 0.19943460553660383 | 4/16 | 59 / 0 / 5 | 70.6 / 1.0 | 4.86 (n=32) | 3.67 (n=64) | 0.6753 (cls2) |

Causality audit passed on all 80 holdout scans (`../reports/causality_audit.json`).
Val runtime matches offline Fusion2/classifier2 exactly (0/50 class differences; macro-F1
0.639422). Train is in-sample for SynthSeq/classifier2 (non-in-sample OOF references:
100/6/14, mean 110.3; macro-F1 0.6722). Holdout clean FA 4/16 = 25% (new `scan_syn_02075`
from the sequence/ghost gate) is the main blind-test risk. Full report:
`../reports/v7_2_official.md`; all numbers: `../reports/v7_2_official_results.json`.

## Disclosures and limitations

- During the Fusion2 candidate search, the grid scripts printed candidate validation metrics
  next to train metrics; the selection sort key was train-only (train mean latency, valid,
  premature, clean FA). Final constants (`q_seq`, `k_seq`, `q_gsolo`, `b0_gsolo`, `tau_E`,
  `scale`, `tau_p`) were fixed from train clean/pre-onset statistics and the official
  pooled-40 clean calibration rule, not chosen on validation; the visibility of validation
  metrics during the search is disclosed here.
- The runtime train run uses the full SynthSeq/classifier2 models (in-sample for train
  scans), so its macro-F1 (0.8486) is in-sample and its detection (97/6/17) differs slightly
  from the offline out-of-fold reference (100/6/14, macro-F1 0.6722 seed 0) because a few
  weak `raw_seq` values near `q_seq` differ between fold and full models. Validation and the
  fresh synthetic holdout are not affected.
- `x_q6_*` follows the offline classifier2 training convention (interleaved
  `lev_d_i/lev_post_i` ordering for scans whose Fusion2 anchor/triggered equals the
  base-fusion anchor, grouped otherwise); this was required to reproduce classifier2's
  validation output exactly.
- `class_probs[0] = 1 - p_deg[last]` can be large on triggered scans that fired earlier; the
  official class rule ignores `probs[0]` when triggered, so metrics are unaffected.
- Limitations: class-3 F1 0.421; non-analytic source transfer weak; synthetic holdout clean
  FA 4/16; validation clean FA 2/10; macro-F1 0.639 (below the 0.72 stretch target);
  about 32-50 s per scan.

## Certification and blind-test checks

- Independent official re-score (`../reports/official_score_*_cert.json`) confirms: val
  31/3/6, mean 106.725, median 1.0, macro-F1 0.639422, FAR 2/10; train runtime 97/6/17,
  mean 113.092, median 5.0, macro-F1 0.8486 in-sample (offline OOF reference 100/6/14,
  mean 110.32); holdout 59/0/5, mean 70.625, median 1.0, macro-F1 0.6753, FAR 4/16, radius
  4.857 nm (n=32), surface 3.667 nm (n=64). Radius/surface: val 5.663 / 3.230 (n=34), train
  5.728 / 2.796 (n=104 sha-verified; 2.776 including sha-unverified `scan_train_146`).
- `score.py calibrate` on runtime val+train = 0.19943460553660383 (embedded, exact). The
  offline Fusion2 tau 0.199434606942551 differs by 1.406e-9; trigger and anchor sets are
  identical on all 280 validation + train + holdout scans; all official metrics are identical
  at both taus.
- Blind test: `run_blind_sharded.py` in this folder streams the official `blind_submit.py`
  over 4 manifest shards. Use `--detector detector_v7:Detector --tau 0.19943460553660383
  --shards 4` (the built-in defaults already target `detector_v7:Detector` and this tau;
  the flags can also be passed explicitly); 50 scans completed in 317 s wall and were
  merged in manifest order. The
  submitted file (not redistributed here) has **MD5 `d5a3a59b77d5597b788c0336ee33e13e`** and
  SHA-256 `3db5b3dccb7873ee46e9dbbc17263f140d2fa58ecfb671d82f6bd1f588733774`. Validation:
  50 rows, 12 exact columns, manifest/template IDs and sha256 match, all invariant checks
  pass. 39 flagged / 11 clean; degraded classes c1 9, c2 9, c3 10, c4 11; onset median 462,
  mean 473.0, range 119-902; flag agreement with the earlier own detector (v6) is 42/50, a
  strict superset (8 newly flagged, 0 dropped).
- See `SUMMARY_3.10_v7.md` and `../reports/final_certification_310.md` for the full table
  and residual risks.
