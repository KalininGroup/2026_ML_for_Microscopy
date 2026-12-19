# Challenge 3.10 — SPM Tip Degradation Detection (superseded v6 document)
## Learning from the official simulator: streaming detection, classification, tip-radius and surface reconstruction

> **Status: superseded.** This is the v6 summary, kept for history. Its numbers are not
> current results; see [`../README.md`](../README.md) for the current detector.

**Team:** FastStep-Fusion team (3rd Machine Learning for Microscopy Hackathon, Challenge 3.10)
**Code:** https://github.com/AIxiaolong275/mic-hackathon-3-310-spm-tip-degradation
**Video:** [docs/Final_Video.mp4](../docs/Final_Video.mp4)

### Problem
An AFM/SPM scan (1024 lines, trace + retrace) is dilated by a tip that can degrade mid-scan
(blunting, fracture, double-tip, debris pickup). Causally line-by-line we output a degradation
probability p_deg(y) and class probabilities; at the end we report onset, class, tip radius R(y)
and reconstructed surface S(x,y).

### Key observation: the simulator replays the benchmark bit-exactly
The released manifests carry every seed needed by the official simulator. Seeds + simulator
reproduce the official gated scans **bit-for-bit** (max row difference 0.0; surface SHA-256 equals
the manifest; 200/200 tip schedules and line rates match). We generated **2000 synthetic scans**
(400 per class, 6 analytic surfaces, 1/5 nm/px, official sampling) with exact onset, class,
per-line radius and true surface; the same construction recovers the true surface for 41/50
validation scans (SHA-verified) and the per-line radius from manifest formulas.

### Method (streaming outputs strictly causal; `finalize()` may use the full scan)
1. **Features (158, causal):** official apparent log-radius + its 12 residual levels, noise σ,
   sharpness, trace–retrace spread, line-height std; 105 trailing-window features vs the first
   100 lines + 53 residual-level features.
2. **Detection:** HistGradientBoosting (max-ensemble of two models, synthetic-trained); p_deg = 0
   for y < 103 (spec onset bound 103–921). **τ = 0.9752239588496892** from the official
   `score.py calibrate` on the 40 pooled clean scans (train 30 + val 10): FAR = 2/40 = 5%.
3. **Classification:** 4-class HistGradientBoosting on 63 anchor-aligned features. The anchor rule
   is identical in training, offline evaluation and deployment: first y ≥ 103 where det-v1
   p_deg ≥ 0.9894, else argmax over y ≥ 103 of that p_deg (no constant fallback). This fixed the
   v5 anchor inconsistency and raised val macro-F1 from 0.553 to 0.610.
4. **Radius:** HistGradientBoosting on 34 centred-window features of the log-radius series
   (average of two models) for every scan. **Surface:** official `level_image` + `erode_rows` with
   the estimated radius (R0·1.25^k ladder, depth 12 nm).

### Results (official scorer)

| Metric | Official baseline | **Ours — validation (50)** | **Ours — train (150)** |
|---|---:|---:|---:|
| Degraded valid / premature / missed | 16 / 1 / 23 | **26 / 2 / 12** | **75 / 9 / 36** |
| Latency mean / median (lines) | 283.2 / 184.0 | **200.25 / 168.5** | **226.96 / 126.0** |
| Macro-F1 (5 classes) | 0.251 | **0.610** | **0.585** |
| Radius RMSE mean / median (classes 1–2, nm) | 12.07 / 9.58 | **6.00 / 4.87** (n=20) | **5.95 / 4.67** (n=60) |
| Surface RMSE mean / median (analytic degraded, nm) | 3.64 / 2.58 (same-subset repro.) | **3.19 / 1.28** (n=34) | **2.72 / 1.76** (n=105) |

Scan-level bootstrap 95% intervals (validation): valid 21–31, latency mean 149–253, macro-F1
0.475–0.732, radius mean 4.23–7.93 nm, surface mean 2.09–4.38 nm. Per-class F1 (0..4):
[0.581, 0.857, 0.588, 0.400, 0.625]. FAR: pooled 40 clean scans 2/40 = 5% (protocol); `score.py
score` on val alone reports 1/10 = 0.10 (`meets_far_target = false`) because it uses only the 10
val clean scans. **Surface caveat:** the official full-40-val baseline surface RMSE is 3.19 / 1.04 nm;
our 3.19 / 1.28 nm is on the 34 analytic degraded scans (baseline recomputed on the same 34:
3.64 / 2.58). The other 6 degraded val scans (SimuScan/afMLevel) have no local truth; the baseline
is very good on them (mean ≈ 0.64 nm), so our surface advantage on the hidden test is not
established. Runtime: baseline ≈14 s/scan (1 worker) vs ours ≈30 s/scan (5 workers); we do not
claim to be faster.

### Independent evidence and selection bias
Model-selection choices were made on val: the 8 ensemble candidates scored 22–26 valid on val
(mean 23.4; selected 26) but 73–76 on train (mean 74.75; selected 75), so val overstates the
ensemble gain by ~2 scans. Independent evidence: (a) the train split (no fitting; only its 30
clean scans enter τ calibration); (b) a **fresh-seed synthetic holdout** (80 scans, indices
2000–2079, seeds disjoint from training; official raw harness, replay causality audit passed
80/80): 44 valid / 1 premature / 19 missed of 64 degraded, latency 209.6 / 51.0, macro-F1 0.602,
radius 4.99 / 3.78 nm, surface 3.62 / 2.50 nm, FAR 0/16.

### What worked, what did not, and what this does not establish
Worked: simulator-grounded synthetic training; residual-level features; centred-window radius
regression; anchor-consistent classification. Weak/negative: hand-made threshold alarms; GBDT on
the 150 real scans (val FAR 60–70%); RiseTracker sweeps; 2-D ghost features and a small CNN for
**double-tip** (AUC 0.58–0.71). Class 3 is the main gap (F1 0.40 val / 0.33 train; 3 valid + 1
premature of 10; 4/10 val double-tip scans differ from a clean tip by max|D| ≤ 2.7 nm). Training
uses only analytic surfaces; real data include 12–18% afMLevel/SimuScan scans (all 8 afMLevel
degraded train scans missed; SimuScan gives the top clean peaks and 3/7 premature triggers on
train). All numbers are on public splits; the hidden blind test is not in the participant package.
τ has almost no margin above the third-highest clean peak (4.1e-8): numeric-library or storage
changes can move pooled FAR from 2/40 to 3/40. The gated val run is prediction-gated practice
mode; the replay audit ran separately on a sample scan and on the fresh holdout (passed).

### Reproducibility
`submission/`: `detector_v6.py`, `online_feats.py`, `online_levels.py`, `stream_features.py`,
`featlib_synth.py`, `featlib_levels.py`, `models/` (6 joblib files), training scripts
(`synth_gen.py`, `train_synth_det2.py`, `train_synth_det3.py`, `train_synth_cls_v2.py`,
`cls_v3_experiments.py`, `train_radius2.py`), `eval_recon.py`, `rigor_report.py`,
`make_synth_holdout.py`, `3.10_walkthrough.ipynb`, `ATTRIBUTION.md`,
`LICENSE`. Full tables/commands: `RESULTS.md`. No pre-hackathon work; no official data redistributed.
