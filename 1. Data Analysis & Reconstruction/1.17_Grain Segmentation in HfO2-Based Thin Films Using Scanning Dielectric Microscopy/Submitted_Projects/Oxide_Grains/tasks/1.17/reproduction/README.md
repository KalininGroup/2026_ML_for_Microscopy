# Task 1.17 — recorded-result reproduction (scramble test of candidate grain counts on AFM height maps)

[Six-counter solver and calibration source](../solutions/frane-release/) · [Direct scramble test](../solutions/frane-release/scramble_test.py)

The offline replay below requires no additional inputs. The measured-data driver needs the original licensed TIFFs and the original plan files for its historical freeze check. The included Park reader comes from this repository's baseline. The independent scramble test accepts a 2D array and a counter. The reported counts are candidate statistics only.


Run from anywhere, no arguments, Python 3.10+ standard library only:

```
python3 -I replay.py
```

It prints `PASS 1.17 replay: ...` and a `SCOPE:` line on success, or `FAIL 1.17 replay: <reason>` with exit status 1.
It takes well under a second. It uses no network, writes nothing, and does not read the current directory.

## What the replay reproduces

It verifies size and SHA-256 of every file in `evidence/` against digests embedded in `replay.py` (extra, missing, linked or
altered files fail), then recomputes from recorded numbers:

| Recorded result | Recomputed here |
|---|---|
| 480 synthetic records | 240 (original fixed 12 px watershed, trials 0–19) + 240 (supplemental threshold + distance counter at 12 px, trials 1–20); 3 sizes × 4 contrasts × 20 per grid, all distinct |
| Verdict rule | positive = phase p ≤ .025 **and** IAAFT p ≤ .025 (each p is a multiple of 1/41, floor 1/41 = 0.0244); near truth = |count − truth| / truth ≤ 20%; joint = both; every stored flag, relative error, cell rate and cell median error recomputes and matches the stored summary tables |
| Fixed counter, 180 nonzero-contrast trials | 3/180 joint successes; at 20 px and contrast 2 all 20 counts are near truth but 0/20 are joint successes |
| Supplemental counter | 29/180 joint successes; 13/20 at 20 px contrast 1 and 15/20 at contrast 2; no cell reaches 80% |
| Grainless controls (contrast 0) | fixed 1/60 false positives (one-sided 95% upper bound 7.7%); supplemental 0/60 (4.9%) |
| Seed overlap | the two grids share 228 of 240 image seeds (trials 1–19 in all 12 cells), so they cannot be pooled as 480 independent fields |
| Six held-out measured fields | passing both surrogate families at p ≤ .025 and BH q ≤ .05: 0/6; phase family alone 0/6; IAAFT family alone 4/6. HZO position 2 candidate counts 89 / 43 / 14 at 6 / 12 / 20 px, with surrogate medians 44 and 43 at 12 px |
| Candidate boundaries | 251 interior watershed candidates, 0 survive both per-field Benjamini–Yekutieli corrections at .05 (smallest recorded q: phase 0.126, IAAFT 0.067) |
| Freeze manifests | 40 phase and 40 IAAFT twins per field, seed 117400, supplemental counter `threshold:12` frozen before validation trials 1–20 |

The six measured-field numbers are **candidate counts from a counter**, not physical grain counts. Nothing in this package derives,
supports or reports a physical grain count or size.

## Honest scope

* Arithmetic replay of saved p values, flags and counts. It does not re-run AFM image loading, surrogate generation
  (phase / IAAFT), the watershed counters, the BH and BY corrections, or synthetic-image generation.
* A failed test means the count lacks support under this rule and these settings. It is not evidence that the films have no grains;
  grain presence stays unresolved. With 40 twins per family the smallest empirical p is 1/41, so a field must beat every twin in both
  families; this limits power even where synthetic counts are near truth.
* Synthetic grains are a model, not measured truth. All synthetic images use the same single HZO position-1 texture source, so other
  materials may behave differently. Neither counter reached 80% joint success in any cell; supplemental values exceed the original
  ones, but the supplemental counter was chosen after measured positions 2–3 were scored (the measured-data verdict stays as frozen).
* The v4 split alone cannot show that earlier rounds never saw these specimens. Boundary nulls pool dependent candidates and fall back
  to all areas below 100 matches; local power and actual false-discovery rate are unknown.
* No surviving boundaries exist, so backward-height and PFM corroboration were not run. No human labels. No physical size calibration.
* Trial 0, used to choose the supplemental counter, is excluded from that counter's validation. Its validation images (trials 1–20) still
  coincide with 19 of the original grid's 20 images per cell, although surrogate seeds differ.

## Deeper-run recipe (not executed here)

Needs the original acquisition folder (AFM height scans, not included) and the saved frozen code archive (`code/` of the saved 1.17
evidence: `analysis.py`, `scramble_test.py`, `park.py`, `synthetic_calibration.py`, `positive_control.py`, the two freeze manifests).

1. Place the code beside an `organiser/` folder laid out as `<material>/Position <n>/SDM/*Z Height_Forward*.tiff` (and `_Backward`). The code
   resolves this path from its own location. Install NumPy, SciPy, scikit-image, tifffile and Matplotlib (the versions used are not pinned in
   the saved archive; record yours).
2. Check frozen hashes: `analysis.py` refuses the held-out run if `PLAN.md`, `park.py`, `scramble_test.py` or `analysis.py` differ from
   `freeze.json`. Note that `synthetic_calibration.py` is not hashed separately by the original manifest.
3. Stages: `python analysis.py development`, `python analysis.py freeze`, `python analysis.py final` (held-out measured run; refused if hashes changed),
   `python synthetic_calibration.py` (chunked via `--max-trials`), then `python positive_control.py` (supplemental counter, also `--max-trials`). Each synthetic trial runs 40 phase and 40 IAAFT twins; cost
   grows with 240 images per grid and was run chunked under a one-thread, 2 GB limit. Runtime for a full rerun was not measured for this package.
4. Expected: the p values and joint rates are seed-deterministic given the same data and library versions; different NumPy / scikit-image
   versions may move individual watershed counts and hence a few verdicts. Compare with the recorded tables here rather than expecting
   byte-equal files. To test independent power, use new seeds and a new frozen plan, since indices 0–20 are already used.

No part of this recipe was run for this package.

## Gaps

* No measured image, boundary geometry or acquisition metadata is staged. `boundary_survival.csv` keeps only each candidate's recorded
  p, q and survival flag; the source's area and boundary-contrast columns were dropped.
* The six measured-field rows are carried as recorded (a digest-checked copy); only the threshold decisions recompute.
* The anchor for the evidence is the digest table inside `replay.py`. Compare the SHA-256 of `replay.py` and the evidence files with those
  reported alongside this package.

See `ATTRIBUTION.md` for sources.
