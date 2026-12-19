# Challenge 3.10 — SPM Tip Degradation Detection: results report (superseded v6 detector)

> **Status: superseded.** This is the v6 results report, kept for history. Its numbers are
> not current results; see [`../README.md`](../README.md) for the current detector.

All numbers are on the public splits of the official participant package. The hidden test
(50 scans) is not in the participant release; the blind-test procedure is in
[`../README.md`](../README.md) (Reproduce the blind submission).
Official scorer: `code/evaluation/score.py` (prediction = first line with p_deg ≥ τ, or −1;
missed/premature latency = 1024 − y0; predicted class = argmax of classes 1–4 on the last line;
τ calibrated on the pooled 40 public clean scans, train 30 + val 10, FAR ≤ 5%).

## 1. Headline results (detector_v6)

| Metric | Official baseline | **v6 — val (50)** | **v6 — train (150)** |
|---|---:|---:|---:|
| valid / premature / missed (degraded) | 16 / 1 / 23 (val) | **26 / 2 / 12** | **75 / 9 / 36** (120 degraded) |
| latency mean / median (lines) | 283.2 / 184.0 | **200.25 / 168.5** | **226.96 / 126.0** |
| valid-trigger latency mean / median | 108.7 / 104.5 (n=16) | 128.4 / 65.5 (n=26) | 72.6 / 47.0 (n=75) |
| 5-class macro-F1 | 0.251 | **0.6102** | **0.5849** |
| per-class F1 (0..4) | [0.429, 0.480, 0.182, 0.000, 0.167] | [0.581, 0.857, 0.588, 0.400, 0.625] | [0.611, 0.698, 0.615, 0.333, 0.667] |
| tip-radius RMSE mean / median (classes 1–2) | 12.07 / 9.58 nm (n=20) | **6.00 / 4.87 nm** (n=20) | **5.95 / 4.67 nm** (n=60) |
| surface RMSE mean / median (analytic degraded, truth SHA-verified) | 3.64 / 2.58 nm (n=34, same-subset recompute) | **3.19 / 1.28 nm** (n=34) | **2.72 / 1.76 nm** (n=105) |
| FAR on that split's clean scans | 0.10 (val 1/10) | 0.10 (1/10) | 0.033 (1/30) |
| τ | 0.5000 (from train) | **0.9752239588496892** | same |

Notes:
- **Official full-val baseline surface RMSE is 3.19 / 1.04 nm over all 40 degraded val scans.**
  The 3.64 / 2.58 in the table is the baseline recomputed on the 34 analytic degraded scans where truth can be regenerated locally
  (SHA-matched); v6 is also measured on those same 34 scans. The remaining 6 degraded val scans
  (SimuScan / afMLevel) have no local true surface, so v6's full-40 surface RMSE is not known; the
  baseline is very good on those 6 (mean ≈ 0.64 nm by subtraction), so v6's surface advantage on
  the hidden test is **not established**.
- The official `score.py score` (no `--truth`) reports `false_alarm_rate_clean = 0.10` and
  `meets_far_target = false` for val because it evaluates only the 10 val clean scans; the protocol
  τ is calibrated on the pooled 40 clean scans, where it yields 2/40 = 5% (`runs/calibrate_v6_pooled40.json`).
- Runtime (during the v6 val run under CPU contention): mean 47.1 s/scan with 5 workers; earlier
  uncontended v5 run: mean 30.2 s/scan with 5 workers (median 27.9, range 21.8–46.7). Baseline on
  the same machine: mean 14.4 s/scan at 1 worker (median 10.2). **v6 is not faster than the baseline.**

## 2. Classifier change in v6 (anchor rule and training set)

Compared with the earlier v5 build, v6 changes **only** the 4-class classifier's anchor rule and training set; the detector
ensemble, radius and surface modules are unchanged, so all detection/latency/FAR/radius/surface
numbers are identical (verified by official scorer on val).

- **v5 anchor inconsistency**: the classifier featured anchor-aligned windows around the first line
  where the det-v1 model's p_deg ≥ 0.9894; when no such line existed, deployment used a constant
  512 (never seen in training), while offline training used the true onset as anchor. 21/40
  degraded val scans had no det-v1 anchor. Offline anchor extraction could also pick lines < 103
  where offline features use future rows (51 of 820 synthetic training rows had anchors < 103).
- **v6 anchor rule (identical in training, offline evaluation and deployment)**:
  `ystar = first y ≥ 103 with det-v1 p_deg(y) ≥ 0.9894, else argmax_{y ≥ 103} det-v1 p_deg(y)`.
  Classifier retrained on the 820 synthetic degraded scans whose anchor lies at y ≥ 103
  (`cls_synth_v3_model.joblib`, `train_synth_cls_v2.py` / `cls_v3_experiments.py`).
- **Result (official val scorer)**: macro-F1 **0.5532 → 0.6102** (+0.057), per-class F1
  [0.581, **0.857**, **0.588**, 0.400, **0.625**] (cls1 +0.12, cls2 +0.14, cls4 +0.15;
  cls3 −0.04). On train: 0.5440 → 0.5849. On synthetic holdout (320 degraded): 0.596 → 0.578 macro
  with all anchors by the new rule (hit-only subset 0.735) — slightly lower than v5's offline
  holdout, so the gain is specific to real-scan anchor behaviour (real scans are where v5's
  constant-512 fallback was inconsistent).
- Old v5 model and v5 predictions are kept in `runs/v5_val/` for comparison.

## 3. Uncertainty (scan-level bootstrap, 2000 stratified resamples)

| 95% CI | val (50 scans) | train (150 scans) |
|---|---:|---:|
| valid count | 21 – 31 | 65 – 85 |
| latency mean | 149 – 253 | 184 – 272 |
| latency median | 67 – 257 | 86 – 173 |
| macro-F1 | 0.475 – 0.732 | 0.507 – 0.658 |
| radius RMSE mean | 4.23 – 7.93 nm | 4.83 – 7.16 nm |
| surface RMSE mean | 2.09 – 4.38 nm | 2.21 – 3.29 nm |
| FAR (clean scans of split) | 0.00 – 0.30 | 0.00 – 0.10 |

## 4. Per-class and per-source breakdown (v6)

| True class | val outcomes | train outcomes |
|---|---|---|
| 0 clean | 9 clean_ok, 1 false alarm (`scan_val_005`) | 29 clean_ok, 1 false alarm |
| 1 gradual blunting | 10 valid | 24 valid, 1 prem, 5 missed |
| 2 abrupt fracture | 5 valid, 1 prem (`val_000`), 4 missed | 19 valid, 3 prem, 8 missed |
| 3 double / multi-tip | 3 valid (`val_018/046/047`), 1 prem (`val_023`), 6 missed | 9 valid, 1 prem, 20 missed |
| 4 debris pickup | 8 valid, 2 missed | 23 valid, 4 prem, 3 missed |

| Source | val (n; degraded: valid/prem/miss; FA) | train (n; degraded: valid/prem/miss; FA) |
|---|---|---|
| analytic | 41; 34: 23/1/10; FA 0 | 132; 105: 72/6/27; FA 1 |
| SimuScan | 6; 3: 1/1/1; FA 1 | 8; 7: 3/3/1; FA 0 |
| afMLevel | 3; 3: 2/0/1; FA 0 | 10; 8: 0/0/8; FA 0 |

Key weaknesses: class 3 double-tip is the hardest (F1 0.40 val / 0.33 train; 4/10 and
10/30 triggered); the training set is 100% analytic synthetic surfaces, while real data include
12–18% non-analytic (afMLevel/SimuScan) scans — all 8 afMLevel degraded train scans are missed and
SimuScan produces the top clean peaks (val_005 0.9903 false alarm, train_069 0.9810) and 3/7
premature triggers on train. The residual margin of τ above the third-highest clean peak
(`train_013`, 0.9752239588496890) is 4.1e-8; any change in numerical libraries or float
storage can flip that scan and move pooled FAR from 2/40 (5%) to 3/40 (7.5%). τ was reproduced
end-to-end with the official `score.py calibrate` on the gated train + val predictions
(`runs/calibrate_v6_pooled40.json`: τ = 0.9752239588496892, n_clean_scans = 40, FAR = 0.05).

## 5. τ sensitivity on val (val p_deg curves; val class probabilities at each τ)

| τ | pooled clean FAR (40) | val clean FAR (10) | valid/prem/miss | latency mean/median | macro-F1 |
|---|---:|---:|---:|---:|---:|
| 0.9673 | 7.5% (3/40) | 10% | 26/2/12 | 196.25 / 168.5 | 0.6102 |
| **0.9752239588496892 (protocol)** | **5.0% (2/40)** | 10% | 26/2/12 | 200.25 / 168.5 | 0.6102 |
| 0.978 | 5.0% | 10% | 23/2/15 | 212.78 / 168.5 | 0.5816 |
| 0.9810 | 2.5% | 10% | 23/1/16 | 213.95 / 168.5 | 0.5544 |
| 0.985 | 2.5% | 10% | 23/0/17 | 214.95 / 168.5 | 0.5339 |
| 0.9903 | 2.5% | 10% | 21/0/19 | 231.53 / 168.5 | 0.4864 |
| 0.995 | 0% | 0% | 18/0/22 | 278.7 / 212.5 | 0.4635 |

The protocol τ is the smallest threshold meeting pooled FAR ≤ 5% (official `calibrate_threshold`);
higher τ trades valid detections for fewer false alarms.

## 6. Protocol and model-selection disclosure (selection bias)

- **Calibration** (official pooled rule): τ from the 40 pooled clean scans (train 30 + val 10) with the
  official `score.py calibrate` on the gated train + val predictions → τ = 0.9752239588496892,
  FAR 0.05, n_clean = 40 (`runs/calibrate_v6_pooled40.json`).
- **Model selection was done on val** (feature set 105→158, zeroing p_deg before line 103, choice of
  max-ensemble over 8 candidates, anchor/classifier choice, radius v1+v2 average, surface params,
  surface depth). Validation numbers are therefore mildly optimistic. Quantification: the 8
  ensemble candidates scored 22–26 valid on val (mean 23.4; selected max = 26, +2.6 over the mean)
  but 73–76 on train (mean 74.75; selected 75, +0.25) and a similar pattern on synthetic holdout
  — i.e. val overstates the max-ensemble benefit by ~2 valid scans.
- **Independent evidence not used for selection**:
  - the **train split** (150 scans, 120 degraded; only its 30 clean scans enter the pooled τ
    calibration; no model was fitted on train) — see §1, §4;
  - a **fresh-seed synthetic holdout** (indices 2000–2079, seeds disjoint from the 0–1999 training
    draws; raw `.npz` scans evaluated through the official `score.py run` raw path, which also runs
    the replay causality audit on every scan, `--audit-cuts 1`) — see §7.

## 7. Fresh-seed synthetic holdout (independent of development)

**Setup.** `make_synth_holdout.py --n 80 --start 2000` draws 80 new scans (indices 2000–2079;
PCG64 seeds `[20261215, idx]` disjoint from the 0–1999 scans used for training; 16 per class:
16 clean + 64 degraded; 6 analytic surfaces; pitch 1/5 nm). They are written as raw `.npz` scans
with manifest and truth (`synth_holdout/`) and evaluated through the official **raw** harness path
`score.py run --detector detector_v6:Detector --manifest synth_holdout/manifest.json --scans
synth_holdout/scans --out runs/holdout_v6 --workers 5`, which also runs the **replay causality
audit** on every scan (`--audit-cuts 1`, audit seed 20261203): `causality_audit: passed`, 80/80
scans with audit records (`runs/holdout_v6/run.json`). Score: `score.py score --labels
synth_holdout/manifest.json --truth synth_holdout/truth --tau 0.9752239588496892 --per-scan`.

| Metric (80 scans: 16 clean + 64 degraded) | Value | 95% CI (stratified bootstrap, 2000 reps) |
|---|---:|---:|
| valid / premature / missed (64 degraded) | **44 / 1 / 19** | valid 38–50; premature 0–3; missed 13–25 |
| latency mean / median (lines) | **209.6 / 51.0** | mean 147–272; median 26–137 |
| valid-trigger latency mean / median | 58.6 / 23.5 (n=44) | — |
| 5-class macro-F1 | **0.6020** | 0.494–0.696 |
| per-class F1 (0..4) | [0.627, 0.710, 0.462, 0.522, 0.690] | — |
| FAR on 16 clean scans | **0/16 = 0.0** | 0–0 |
| radius RMSE mean / median (classes 1–2, n=32) | **4.99 / 3.78 nm** | mean 3.70–6.28 |
| surface RMSE mean / median (all 64 degraded) | **3.62 / 2.50 nm** | mean 2.74–4.54 |

Per-class outcomes: clean 16 clean/0 FA; class 1 13 valid/1 prem/2 miss; class 2 13/0/3;
class 3 6/0/10; class 4 12/0/4. Runtime 52.5 s/scan mean with 5 workers (includes the replay audit).

Interpretation: the fresh holdout is consistent with val and train (valid fraction 44/64 = 68.8%
vs val 26/40 = 65.0% and train 75/120 = 62.5%; macro-F1 0.602 vs 0.610 val / 0.585 train). The
surface RMSE on the fresh holdout (3.62 / 2.50 nm) is higher than the val 34-scan subset
(3.19 / 1.28 nm), showing that the val subset was somewhat favourable; it is still comparable to
the baseline's val-subset mean (3.64 nm). The holdout has 0/16 clean false alarms whereas val had
1/10 (SimuScan), so the pooled-FAR calibration margin remains a hidden-test risk. Because the
holdout uses the same simulator, it does not cover afMLevel/SimuScan surfaces.

## 8. Training data and reproducibility

- Synthetic data: `synth_gen.py` draws 2000 scans with `PCG64([20261215, idx])` (5 classes × 400,
  6 analytic surface kinds, pitch 1/5 nm, exact onset/class/radius/surface). Training/holdout split
  by `(idx // 5) % 5`: 1600 train / 400 holdout. Detector v2/v3, classifier v3, radius v1/v2 are
  fitted on synthetic train scans only (det v1: 1000-scan batch, 800 train; det v3: 1600 train;
  cls v3: 820 anchor-present degraded train scans; radius v1: 800 train; radius v2: 1600 train).
  Real train/val are used only for τ calibration and evaluation (never for fitting).
- Inference: `detector_v6.py` + `detector.py` (adapted official baseline functions, see
  `ATTRIBUTION.md`), `online_feats.py`, `online_levels.py`, `stream_features.py`,
  `featlib_synth.py`, `featlib_levels.py`, `models/{det_synth_v1,det_synth_v2,det_synth_v3,cls_synth_v3,radius_v1,radius_v2}_model.joblib`.
- Environment: Python 3.12.10, numpy 2.3.5, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1,
  joblib 1.6.0 (`requirements.txt`); models are sklearn 1.9.1 pickles.
- Commands:
  - val gated run: `PYTHONPATH=<submission> python code/evaluation/score.py run --detector detector_v6:Detector --manifest data/gated/val/manifest.json --scans data/gated/val --out runs/v6_val --workers 5`
  - train gated run: same with `data/gated/train` → `runs/train_v6`
  - calibrate: `score.py calibrate --pred runs/train_v6 --labels data/release/train/manifest_train.json --pred runs/v6_val --labels data/release/val/manifest_val.json`
  - score: `score.py score --pred runs/v6_val --labels data/release/val/manifest_val.json --tau 0.9752239588496892`
  - rigor tables: `python rigor_report.py --split val --run runs/v6_val ... --bootstrap 2000 --sensitivity`
  - classifier v3: `python train_synth_cls_v2.py` and `python cls_v3_experiments.py` (anchor rule study)
  - fresh holdout: `python make_synth_holdout.py --n 80 --start 2000 --workers 4` then `score.py run` raw path + `score.py score --truth synth_holdout/truth`.
