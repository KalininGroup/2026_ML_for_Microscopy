# Team Atomos: streaming AFM tip-degradation detector (Challenge 3.10)

**Team Atomos:** Adry (detector and evaluation code) and Eryn (materials science: tip physics and the shape tests).

This repository has our entry for **Challenge 3.10, SPM tip degradation detection**. It is a strictly causal,
line-by-line detector. As an AFM image is scanned, it says *whether* the tip has been damaged, *when*, and
*how*: gradual blunting, abrupt fracture, a double tip, or debris pickup.

- Entry point: `team.detector:TeamDetector`, `step(y, row_trace, row_retrace) -> (p_deg, class_probs[5])`
- Threshold used for the blind test: `tau = 0.6007161235940992`
- Submitted version: git tag **`submission-v1`** in this repo (the detector code is identical to what produced our blind-test CSV)
- Run time: NumPy + SciPy only (no scikit-learn, no network). Deterministic: two blind-test runs gave
  byte-identical CSVs.

## Results (validation split, official scorer)

`tau` is set at FAR ≤ 5% on the 40 pooled train+val clean scans, as the organisers' `score.py calibrate` does.
Latency counts the scan lines after the true onset; missed or premature alarms cost `1024 - y0`.

| detector | tau | latency mean / median | valid / premature / missed | macro-F1 |
|---|---|---|---|---|
| organisers' baseline | 0.50003 | 283.2 / 184.0 | 16 / 1 / 23 | 0.251 |
| our alarm v1 (+ placeholder classes) | 0.60072 | 278.5 / 220.5 | 14 / 2 / 24 | 0.173 |
| v1 + damage-type classifier | 0.60072 | 278.5 / 220.5 | 14 / 2 / 24 | 0.404 |
| + grating edge (T7) + parallel partners (T4c) | 0.60072 | 247.3 / 197.5 | 16 / 2 / 22 | 0.478 |
| **+ lower-flank slope (T11) = submitted** | 0.60072 | **227.6 / 164.0** | **19 / 2 / 19** | 0.465 |

Compared with the baseline, the submitted detector cuts mean latency by 56 lines and median latency by 20 lines,
catches 3 more damaged val scans, and nearly doubles macro-F1.
Per-class F1 on val (clean / blunting / fracture / double tip / debris): 0.474 / 0.444 / 0.533 / 0.167 / 0.706.
These val numbers use a classifier trained on **train only**, so they are honest. For the blind test the classifier
was refitted on train+val (scan-grouped CV F1 ≈ 0.51 at simulated alarm lines, onset + 30/80/150/250). Train split: 274.0 / 178.5, 61 / 12 / 47.

## How it works

The detector runs once per scan line and keeps only lines `0..y` in memory.

### 1. Per-line "tip camera" features (`features.py`)

Every line gives a few numbers that depend on the tip's shape. The main ones are the apparent radius of the
sharpest bumps (`log_radius`; a blunter tip makes every bump look wider and rounder) and the fine-scale
roughness (a blunter tip smooths fine detail away).

### 2. Alarm: evidence `E` and `p_deg = E / (E + 1)` (`detector.py`)

- **Rise trackers** (the idea comes from the organisers' baseline): `log_radius` should go up and roughness
  should go down. For each, a low quantile of the last 96 informative lines is compared with the 90% quantile of
  the scan's own lagged history. Because the comparison is with a *moving* history, samples that change down
  the image don't trigger it. Each rise is divided by its 90th percentile on clean train scans, so the terms are
  comparable.
- **Eryn's physics tests as extra evidence.** Each is computed as a stream, and each is gated so it only speaks
  where it is reliable:

  | term | what it measures | where it is used | weight |
  |---|---|---|---|
  | T4c | rate of weaker *parallel* partner bumps (copies made by a second apex or by debris) | all scans | 6 |
  | T7 | shift of grating edges, in pixels | scans recognised as gratings | 3 |
  | T11 | lower-flank slope ratio of tall round features (blunting / debris widen the base) | scans recognised as TALL-ROUND or GRATING, flank-spread gate < 2.5 | 1.5 |

  `E = max(E_v1, 6·T4c, 3·T7, 1.5·max(T11 − 1, 0))`.
- **Sample-type recogniser** (`shape_tests.sample_type`): this decides GRATING, PORES, TALL-ROUND or THIN
  from lines 0–96 only, using the data itself and never the metadata.
- `p_deg = 0` before line 103, because the rules guarantee the onset is in lines 103–921. `p_deg` never
  saturates at 1, since only the *ranking* of `p_deg` matters to the scorer.

The weights were chosen on **train** with a safety margin: each extra term's worst clean-scan value stays well
below the evidence level at which the v1 alarm fires. On val they were only checked.

### 3. Damage type (`fingerprint.py`, `classifier.py`)

At the last line, if the alarm fired, a **28-number fingerprint** compares the scan after the alarm with the
scan before it. It covers radius and roughness changes, ghost/partner statistics, flat tops (T9), lopsided bumps
(T5c), weaker partners (T4b) and grating change speed (T7b). A multinomial logistic regression (C = 1) turns
the fingerprint into blunting / fracture / double tip / debris. It was trained offline with scikit-learn, and its
weights are exported to `classifier_params.json` and applied with plain NumPy (checked to match scikit-learn
to within 1e-9, checked by `tools/export_logreg.py`; we saw about 1e-15). Output: `class_probs = [1 − p, p·q1, …, p·q4]`.

We picked LogReg in a scan-grouped bake-off. Official val F1: LogReg 0.404, random forest 0.403, LDA 0.380,
nearest centroid 0.345. LogReg is the simplest to export.

## What did *not* work (kept for honesty)

- Bump radius `R = w²/4h` (T1) in the alarm: clean scans of straight fibres spike, which pushes `tau` up.
- T4b (weaker-partner rate) in the alarm: spikes on two clean val scans. It is kept as a classifier feature only.
- T11 on every sample type: a clean straight-fibre scan passes its gate. Hence the TALL-ROUND/GRATING restriction.
- Hand-written class rules on top of the classifier, and gating features by sample type: these helped on train
  but hurt val.
- Shorter tracker windows, CUSUM against the first 96 lines, and ghost detection by autocorrelation were all
  worse or weak.

## Limitations

- **Double tips** remain hard: F1 0.167, and many are missed, especially on circular fibres and beads.
  Blunting on bacteria and most damage on DNA are also missed.
- **Tip–sample reconstruction** (Expected Output 2: `R̂(y)`, 2-D tip map, deconvolved surface) was **not
  attempted**. We focused on detection latency and classification.
- The 90° perpendicular diagnostic scan was not used.

## Repository layout

| path | what it is |
|---|---|
| `code/team/` | **the detector package** (this is what runs): `detector.py`, `features.py`, `alarm_t4c.py`, `alarm_t7.py`, `alarm_t11.py`, `shape_tests.py`, `fingerprint.py`, `classifier.py`, `v1_params.json`, `classifier_params.json` (train+val, used for the blind test), `classifier_params_trainonly.json` (train only, for the honest val table); `my_detector.py` is our first starter detector (row 2 of `RESULTS.md`), not used by `TeamDetector` |
| `tools/` | development scripts. Pipeline: `dump_rows.py`, `cache_features.py`, `offline_eval.py`, `tune_v1.py`, `build_fingerprints_v3.py`, `bakeoff_v3.py`, `export_logreg.py`, `sim_alarm_extras.py`, `t11_gate_check.py`; port check: `check_shape_tests.py`. Experiments behind results in `RESULTS.md` (incl. rejected ideas): `sim_v1_plus_t4b.py`, `gate_test.py`, `run_t9_all.py`, `run_t4b_t5c_all.py` |
| `notebooks/` | Eryn's tip-physics notes (`damage_notes.md`) and the test scripts behind them, including tests that did not make it into the detector (see the notes), plus `02_scan_viewer.ipynb` (outputs cleared: the data is gated) |
| `RESULTS.md` | log of every experiment, including negative results |

## Reproduce

The organisers' package (code + gated data) is **not** included here. Put this repository's `code/team/`,
`tools/` and `notebooks/` inside the extracted challenge folder, next to the organisers' `code/evaluation/` and
`data/`. Run the package's setup once (`.\setup_env.cmd` on Windows, `sh setup_env.sh` on Linux/macOS).
`detector.py` and `features.py` import `evaluation.baseline` from the organisers' code. The scripts in `tools/`
and `notebooks/` expect to be run from that challenge folder.

**Official validation score** (Windows PowerShell; on Linux/macOS replace `.\setup_env.cmd` with `sh setup_env.sh`):

The val table above was made with the **train-only** classifier. To reproduce it exactly, first copy
`code/team/classifier_params_trainonly.json` over `code/team/classifier_params.json`. The shipped
`classifier_params.json` is the train+val refit used for the blind test. With it the latencies are the same, but
val F1 is optimistic, because the classifier has seen val.

```
.\setup_env.cmd python code/evaluation/score.py run --detector team.detector:TeamDetector --manifest data/gated/train/manifest.json --scans data/gated/train --out runs/v3_train --workers 1
.\setup_env.cmd python code/evaluation/score.py run --detector team.detector:TeamDetector --manifest data/gated/val/manifest.json --scans data/gated/val --out runs/v3_val --workers 1
.\setup_env.cmd python code/evaluation/score.py calibrate --labels data/release/train/manifest_train.json --pred runs/v3_train --labels data/release/val/manifest_val.json --pred runs/v3_val
.\setup_env.cmd python code/evaluation/score.py score --pred runs/v3_val --labels data/release/val/manifest_val.json --tau 0.6007161235940992
```

`calibrate` should print `tau = 0.6007161235940992`. `score` gives the latency and F1 numbers (the optional
`--truth` flag is only for the reconstruction metrics, which we did not attempt). As a cross-check with extra
diagnostics (per-class outcomes, costliest misses), run `tools/dump_rows.py` once to build the local cache,
then `.\setup_env.cmd python tools/offline_eval.py --pred runs/v3`.

**Blind test** (from the blind-test package folder, with `<DIR>` = the folder that contains `team/`; PowerShell):

```
$env:PYTHONPATH="<DIR>"; .\setup_env.cmd python code/evaluation/blind_submit.py --detector team.detector:TeamDetector --manifest data/blind_test/manifest.json --scans data/blind_test --out predictions.csv --tau 0.6007161235940992
```

Our `predictions.csv` had SHA-256 `7a9bf1e3e1838612c22369f10cf9c930770049c8938d7b2e909415286b772a1e`
(Windows x64, Python 3.12.16, numpy 2.5.5, scipy 1.18.1), and two separate runs gave identical files. A run took
about 13 minutes for 50 scans on our laptop CPU.

**Development pipeline** (optional, needs the gated data):
- Alarm: `tools/dump_rows.py` → `cache/rows/` → `tools/cache_features.py` → `tools/tune_v1.py`. `tune_v1.py`
  tunes only the rise-tracker `weights`/`norms`, and it rewrites `v1_params.json` without `w_t4c`, `w_t7` and
  `w_t11`. Re-add those three keys (6, 3, 1.5) afterwards, or the extra terms switch off. The extra weights
  were chosen with `tools/sim_alarm_extras.py` and `tools/t11_gate_check.py`.
- Classifier: `tools/build_fingerprints_v3.py` → `tools/bakeoff_v3.py` / `tools/export_logreg.py [--trainval]`.
  These need scikit-learn, for development only; the detector itself does not.
- The cache never contains blind-test scans.

## Rules we follow

- Strictly causal: at line `y` only lines `0..y` are used.
- The detector never reads labels, `sample_category`, `sample_source` or `tip_params`. Sample type is
  recognised from the image itself.
- NumPy + SciPy only at run time, deterministic, no network or API calls.

## Credits

Challenge 3.10 organisers: the emulator, the scoring code and the baseline `RiseTracker` idea we build on.
Experimental topographies come from
[Heath-AFM-Lab/afMLevel-data](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data) (CC-BY-4.0).

## License

MIT (see `LICENSE`), Team Atomos (Adry, Eryn). This covers our code and notes only; the organisers' package and data are not included and keep their own terms.
