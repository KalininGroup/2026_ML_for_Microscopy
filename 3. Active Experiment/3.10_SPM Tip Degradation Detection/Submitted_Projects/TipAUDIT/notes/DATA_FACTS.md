# Data facts — Challenge 3.10 (Phase 0)

Everything here comes from the organizers' package in `data/challenge_3_10/` (their README,
`CHALLENGE.md`, `NOTATION.md`, `workstreams/`, and the code in `code/`) or from
`scripts/phase0_explore.py`. Numbers are in `results/phase0_stats.json`.

## 1. What we were given

| Item | Detail |
| --- | --- |
| Package | `challenge_3_10_participants_gated_only.zip`, 1.68 GB, SHA-256 matches the README |
| Scans | 150 train + 50 val, as `.afmr` files in `data/gated/{train,val}/` |
| Labels | `data/release/{train,val}/manifest_{split}.json` |
| Simulator | `code/simulator/` (surfaces, tips, digital twin, 90° rescan) |
| Scoring | `code/evaluation/` (`score.py`, `metrics.py`, `harness.py`, `baseline.py`) |
| Not included | The 50 grading scans (separate "blind-test" package), and the ground-truth arrays `true_surface`, `tip_radius_per_line`, `tip_kernel_pre/post` |

All 200 scans are **simulated acquisitions**: a surface (synthetic or a real AFM image used as
the surface) is scanned by the digital twin with a tip that changes at the onset line.

## 2. There are five classes, not four

| ID | Name | What changes at onset `y0` |
| --- | --- | --- |
| 0 | `clean` | Nothing. `onset_line = -1` |
| 1 | `gradual_blunting` | Radius grows `R(y) = R0 + rate·(y − y0)` up to a maximum. **Line `y0` itself is still sharp; the first changed line is `y0 + 1`** |
| 2 | `abrupt_fracture` | Radius jumps to 2–39 nm and/or the apex is cut flat (plateau, 20 of 30 train scans) |
| 3 | `double_tip` | A second apex appears, offset by up to ±36 nm (x) and −35…+40 nm (y), recessed 0–3 nm |
| 4 | `debris_pickup` | One of 10 fixed debris shapes sticks to the tip. No height jump is forced |

The nominal tip is R0 = 2 nm, cone half-angle 15°. Every change persists to the end of the scan
(`detach_line = -1` everywhere).

## 3. Balance and splits

- Train: 30 scans per class. Val: 10 per class. Within each class, half are 1 nm/px and half 5 nm/px.
- The hidden test set uses the same five classes and both pixel sizes; its class mix is not disclosed.
- Base surfaces do not repeat between splits.
- Surface types (train + val): beads 30, pores 30, grating 32, circular fibers 30, linear fibers 27,
  bacteria 28, and a few DNA / geometric / mixed scans. 13 scans use real AFM images
  (`afMLevel`, DNA) as the surface.

## 4. Onset positions

- Onset is drawn uniformly from lines **103–921** (10 %–90 % of the image). So the first 103 lines
  are always healthy: a free "normal" reference for each scan.
- Observed train medians by class: 455 / 628 / 514 / 545 (classes 1–4).
- See `results/figures/phase0_onsets.png`.

### Onset is not always visible straight away

The labels include `first_observable_line`: the first line where the degraded image differs from
the healthy one by more than 0.3 nm. Latency is still counted from `onset_line`.

| Class | Train: lines from onset to first visible (median / max) | Never visible |
| --- | --- | --- |
| gradual_blunting | 7 / 141 | 0 of 30 |
| abrupt_fracture | 0 / 38 | 0 of 30 |
| double_tip | 0 / 76 | **4 of 30** (val: 1 of 10) |
| debris_pickup | 0 / 0 (val: one scan at 79) | 0 of 30 |

Consequences:
- Blunting cannot be caught at latency 0; some lines must pass before anything changes.
- A change only shows where the line crosses a feature. Sparse scenes (pores, bacteria) can have
  feature-free stretches after onset.
- Some double-tip scans are undetectable in principle. They stay in the latency average, with the
  full penalty unless flagged after onset.

## 5. Image properties

- 1024 × 1024, float32, heights in nm, **raw**: no levelling or plane removal has been applied.
- Trace and retrace are both stored left-to-right by position.
- Relief varies about 30× between surface types (median, row-levelled): fibers and DNA 3–8 nm,
  gratings / pores / geometric 23–28 nm, beads 44 nm, bacteria 97 nm.
- Confounders drawn per scan: height drift, tilt (±2 nm), bow (±3 nm in x), 1/f line offsets
  (0.03–0.3 nm rms), pixel noise (0.02–0.15 nm rms), and "parachuting" (the feedback can only
  descend 2–8 nm per pixel at 2 Hz, leaving tails behind steep drops; opposite sides in trace
  and retrace).
- Line rate: 1.5–2.5 Hz at 1 nm/px, exactly 1 Hz at 5 nm/px.
- Trace − retrace is mostly noise (median rms 0.1–0.2 nm). It is large only on steep edges
  (gratings up to 4 nm rms). In one debris example on a grating the mismatch disappears after
  onset, because the degraded tip smooths the edges below the slew limit.

Figures (training scans only, typical rather than easiest):
`results/figures/phase0_class{1..4}_*.png`.

## 6. The emulator / streaming API

A detector is a class with this contract (from `code/evaluation/harness.py`):

```python
detector = Detector(scan_info)                                 # a fresh one per scan
p_deg, class_probs = detector.step(y, row_trace, row_retrace)  # y = 0, 1, …, 1023
outputs = detector.finalize()                                  # optional, after the last line
```

- `scan_info`: `scan_id`, `pixel_size_nm`, `fov_nm`, `nominal_R0_nm`, `nominal_alpha_deg`,
  `n_lines`, `n_columns`, `scan_angle_deg`, plus `sample_source` and `sample_category`.
  **The last two are stripped from the blind test**, so the detector must not rely on them.
- `p_deg` must be in [0, 1]. `class_probs` must be 5 probabilities summing to 1. Anything else
  raises `ProtocolError`.
- `finalize()` may return `tip_radius_per_line` (1024,) and `surface` (1024, 1024) in nm. It runs
  after the scan and may use every line the detector stored.
- Rows arrive as read-only copies. `.afmr` files are encrypted row by row, and row `y` is only
  released after the prediction for row `y − 1` has been submitted (`open_rows` → `next_line()` /
  `submit()`).
- The harness can also audit causality: it replays the scan with later lines replaced by decoys
  and requires bit-identical outputs. **The detector must therefore be deterministic.**

### The 90° perpendicular scan

- It exists **only in the simulator**: `simulator.twin.rescan_perpendicular(surface, tip_or_schedule,
  pixel_size_nm, seed=…, after_line=…)`. It needs the true surface and the tip schedule, which we
  have only for scans we generate ourselves.
- There is **no way to request it through `step()`** or the `.afmr` streamer. All 200 practice
  scans have `scan_angle_deg = 0`.
- No cost or limit is stated anywhere.
- What it does: the tip stays fixed in the lab frame while fast and slow axes swap. Tip artifacts
  rotate with the sample; feedback tails and line noise follow the new scan axes.

## 7. Official scoring (`code/evaluation/metrics.py`)

- **Predicted onset** = first line where `p_deg ≥ τ`, or −1 if never.
- **Latency per degraded scan:**
  - flag at or after the true onset → `flag − onset` lines
  - flag **before** the onset (premature) → penalty `1024 − onset`
  - no flag (missed) → penalty `1024 − onset`
- Reported: **mean and median latency** over all degraded scans, by class, and for valid triggers only.
- **False-alarm rate** = fraction of clean scans whose highest `p_deg` reaches τ. Must be ≤ 5 %.
- **τ** is calibrated on the 40 public clean scans (train + val): 2 of 40 may trigger.
- **Class** = `clean` if never flagged, else the most probable of classes 1–4 **on the last line**.
  Scored by macro-F1 over 5 classes.
- **Radius RMSE** (classes 1–2 only) and **surface RMSE** (all degraded scans), post-onset rows.
- Blind test: we run `code/evaluation/blind_submit.py` on the blind package and return
  `predictions.csv` (columns: scan_id, file, sha256, degraded, predicted_class, onset_line,
  p_deg_max, p_class_0…4). It has no columns for radius or surface.

### What this means for strategy

- A premature flag costs exactly as much as a miss, so early false triggers on degraded scans hurt
  as much as silence.
- Because the penalty is `1024 − onset`, misses on early-onset scans dominate the mean; the median
  rewards being fast on most scans.
- Only the class probabilities on the last line count, so classification can use the whole scan.

## 8. Baseline to beat (organizers' numbers, validation, 50 scans)

| | Baseline, τ = 0.855 (FAR 0 %) | Baseline, τ = 0.50 (FAR 10 %, fails) | Do nothing |
| --- | --- | --- | --- |
| Valid / premature / missed (of 40) | 2 / 0 / 38 | 16 / 1 / 23 | 0 / 0 / 40 |
| Latency mean / median (lines) | 408.8 / 357.5 | 283.2 / 184.0 | 429.2 / 384.0 |
| Macro-F1 | 0.102 | 0.251 | 0.067 |

The baseline tracks an "apparent apex radius" per line over a 96-line window. It misses nearly all
double tips and takes ~100 lines even when it triggers. Runtime: about 2 s per scan.

## 9. Environment

- Organizers' pinned environment: Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2,
  JupyterLab. Built by `setup_env.cmd` on this Windows machine without changes.
- No scikit-learn, PyTorch or LightGBM in it. We add our own extras later if needed.
- Organizers' test suite: 93 of 94 pass. The one failure (`test_keygen_private_and_exclusive`)
  checks POSIX file-permission bits, which Windows does not have. It concerns organizer key files
  and does not affect us.
