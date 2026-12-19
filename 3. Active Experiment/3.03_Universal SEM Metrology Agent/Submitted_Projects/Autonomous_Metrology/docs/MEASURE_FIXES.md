# Measure: what's wrong and what to fix

For: Ahadu (measure owner). From: Brendan (orchestrator). Date: 2026-12-16.
Data: fake microscope, dev seeds 1-3. All code refs are `src/microscopy/measure/edges.py` unless noted.

## TL;DR

Measure is the main reason we lose points. Even with the stage put **exactly on the target** (harness oracle),
`measure` gets **8 / 48** cases right. The two that pass (asic-pad, lens-diameter) are big isolated objects.
The errors repeat across seeds, so these are **method bugs, not noise**: averaging more frames won't fix them.

Ranked by points recovered:

1. **Edge bias**: bright features measured too wide, gaps too narrow (Otsu threshold). 4+ challenges.
2. **Wrong field of view for periodic features**: pitch comes out 70-85 % low. 3 challenges. Claude fixed 2 of them by zooming.
3. **ASIC M1-M4: no band selection**: measures "median of all runs", not "the Nth band from the left". 4 challenges.
4. **Pitch with a skipped finger**: `2 × median(diffs)` breaks when diffs alternate. 1 challenge.
5. **Placeholder formulas**: cladding ratio, tilt height, duty. 3 challenges.

## How to reproduce (offline, no key, ~1 min)

```bash
uv run python -m microscopy.harness --module measure --seeds 1 2 3
```

`--module measure` drives the stage to the true target first, so every error below is measure's own.
Signed errors: `rel_err = (measured - true) / true` from `runs/harness-*/results.jsonl`.

## The numbers

| challenge | tol | signed error, seeds 1 / 2 / 3 (measure only) | agent, seed 1* | diagnosis |
|---|---|---|---|---|
| um-asic-pad | 1.5 % | +0.3 / +0.2 / +0.4 % ✅ | ✅ | fine |
| um-lens-diameter | 1.0 % | +0.4 / +0.4 / +0.4 % ✅ | ✅ | fine |
| um-mems-width | 2 % | **+10 / +12 / +15 %** | +11 % | 1. edge bias (too wide) |
| um-mems-gap | 3 % | **−14 / −14 / −13 %** | −16 % | 1. edge bias (gap too narrow), mirror of width |
| um-pic-grating-duty | 3 % | +31 / −44 / −33 % | +59 % | 1. edge bias + 2. FOV (duty = width / pitch, both wrong) |
| um-pic-grating-pitch | 1 % | **−84 / −79 / −82 %** | ✅ −0.1 % | 2. FOV: fixed 10 µm view is wrong |
| um-pic-spiral-pitch | 2 % | **−69 / −73 / −71 %** | ✅ −1.7 % | 2. FOV: Claude used 2000× + BSE and got it |
| um-lens-period | 1.5 % | **−84 / −87 / −86 %** | placeholder† | 2. FOV / pixel size too coarse for the lattice |
| um-asic-m1-width | 4 % | **+111 / +134 / +152 %** | +30 % | 3. no band selection (merges or picks the wrong band) |
| um-asic-m2-width | 4 % | **+122 / +107 / +146 %** | +52 % | 3. same |
| um-asic-m3-width | 2.5 % | −28 / −27 / −42 % | +8.7 % | 3. same; then 1. once the band is isolated |
| um-asic-m4-width | 2 % | −38 / −42 / −56 % | +5.1 % | 3. same; then 1. once the band is isolated |
| um-mems-pitch | 1 % | −0.2 / **+19.8** / +0.2 % | −14 % | 4. `2 × median` bug |
| um-lens-pillar-diameter | 3 % | −66 / −72 / −71 % | ×129† | 5. / FOV: pillars a few px wide at 8 µm view |
| um-pic-cladding | 4 % | **+514 / +732 / +896 %** | −29 % | 5. ratio = longest / shortest run (placeholder) |
| um-tilt-height | 3 % | **+531 / +625 / +324 %** | −11 % | 5. "cartoon" `/ sin(tilt)` |

\* Agent = Claude choosing zoom, focus and repeats, using `measure_feature` for every number (`--mode agent`).
Where it beats measure-only, the fix is mostly **choosing a better view**: worth copying into `solve`.
† Locate didn't find the metalens test lattice (Langa's side), so these are not measure's fault in agent mode.

## Fixes, with code pointers

### 1. Edge bias: find the edge, not a threshold crossing (highest value)

**Symptom:** bright features too wide (mems-width +10-15 %, M3/M4 +5-9 % once isolated), gaps too narrow
(mems-gap −14 %). Width and gap err in opposite directions by about the same amount, so the pitch is right and
the **edge position** is wrong.

**Cause (lines 49-54):** `denoise(…, 2.0)` blurs the edges, then `threshold_otsu` cuts at one global level.
Otsu sits wherever it separates the two populations best, not at the 50 % point of each edge. SEM edges are also
brighter than the plateau (edge bloom), which drags the crossing outward. Then `mask.mean(axis) > 0.5` votes
per column, which adds whole-pixel rounding.

**Fix:**
- Build a 1-D profile perpendicular to the lines: average the **raw intensity** along the line direction
  (not the thresholded mask).
- For each edge, fit an erf (or take the peak of a derivative-of-Gaussian) on the profile, and use its
  **sub-pixel centre**. Rising and falling edges are fitted separately.
- Width = falling edge − rising edge. Gap = next rising − this falling. Report the spread over all features in view.
- The docstring (lines 3-5) already lists this. It fixes mems-width and mems-gap and part of duty and M1-M4.

### 2. Field of view per challenge: pick it from the pitch, not a constant

**Symptom:** grating-pitch, spiral-pitch and lens-period are 70-87 % low with the fixed `FOV_M` table
(`measure/__init__.py`). Claude got grating-pitch to −0.1 % at 8000× and spiral-pitch to −1.7 % at 2000×
(BSE detector) by zooming until 10-25 periods filled the frame.

**Fix:**
- Take one coarse frame, estimate the period from the FFT / autocorrelation of the profile, then set mag so that
  **~15-25 periods** are in view and each period is **≥ 20 px**. Measure there.
- Pitch from the FFT peak (or autocorrelation peak, refined with a parabola) is threshold-free and sub-pixel.
  Use it for every `pitch` quantity.

### 3. ASIC M1-M4: select the band

**Symptom:** M1/M2 +107-152 %, M3/M4 −27-56 % in measure-only. `px = median(widths)` (line 62) mixes all bands.
When Claude zoomed to isolate one band, errors fell to +5-52 %, and the rest is edge bias (item 1).

**Fix:** the hint says "Nth band from the left at zero rotation". Require `srot = 0` (or rotate the image),
list the bands left to right in the stepped window, take band N (`m1` → index 0), then fit its two edges (item 1).

### 4. Pitch with a skipped fixed finger (line 70)

`2 × median(diff(starts))` is right only if the diffs are equal. With moving and fixed fingers the diffs alternate
a, b, a, b, …; the median then picks a or b, depending on the count. Seed 2 shows it: +19.8 %.
**Fix:** `pitch = median(starts[i+2] − starts[i])`, or the FFT period of the moving-finger sub-lattice.

### 5. Placeholder formulas

- **cladding ratio (lines 82-85):** `longest run / shortest run` is a placeholder (+500-900 %). Needs: find
  the SiN block and the oxide wall in the cross-section, measure both heights from the buried oxide, then divide.
- **tilt height (line 64):** marked "cartoon" (+320-630 %). Needs the real projection: at stage tilt θ the
  sidewall's apparent extent is h·sin θ, so h = apparent / sin θ. Measure the **sidewall band** only (not the
  whole finger), and check the sign and axis of tilt against `ro["stage"]["tilt"]`.
- **duty (lines 79-81):** = width / pitch, so it inherits items 1 and 2. Fix those, then compute duty from the
  fitted edges of the **same** teeth.

## How to check a fix

```bash
uv run python -m microscopy.harness --module measure --seeds 1 2 3        # before / after, put both in the PR
uv run python -m microscopy.harness --module measure --source fixtures   # recorded sandbox frames (real noise)
```

Target: every row inside tolerance on seeds 1-3, **same sign of error ≠ fixed** (look at signed `rel_err`, not
just pass/fail). Don't tune on holdout seeds (seed % 5 == 0).

Keep `measure_feature(img, ro, spec) -> Measurement` as is: Claude calls it as a tool, so every improvement
there goes straight into agent mode.

## Not yours (for context)

- Metalens test lattice not found by locate (lens-period, pillar-diameter in agent mode): Langa.
- Claude's tilt-corrected height was blocked by the orchestrator's "within 10 % of a tool measurement" rule:
  Brendan is fixing that on the orchestrator side.
