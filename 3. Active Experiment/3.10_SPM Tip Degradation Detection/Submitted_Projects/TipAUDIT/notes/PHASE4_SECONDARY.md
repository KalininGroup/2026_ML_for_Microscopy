# Phase 4 - damage type, tip radius, surface, tip shape

Numbers: [results/metrics.md](../results/metrics.md) (real scans),
[results/phase4_classification.md](../results/phase4_classification.md),
[results/phase4_reconstruction.md](../results/phase4_reconstruction.md) (simulated scans),
[results/phase4_tip_reconstruction.md](../results/phase4_tip_reconstruction.md).
Figures: `results/figures/phase4_confusion.png`, `results/figures/phase4_tip_reconstruction.png`.
Reproduce everything with `.\scripts\reproduce.ps1`.

Nothing in this phase changes when the alarm fires: detection is exactly as in Phase 3
(validation 33 / 1 / 6 caught / premature / missed, mean 112.7, median 2.5 lines).

## 1. Damage type

**How.** After the alarm, a second small network (`EventNet` in `src/tipdet/model.py`,
266 k parameters) looks at a window of 224 lines around the alarm line (128 before, 96
from it on) and names one of the four damage types. It also sees the line-to-line change
of height, where an abrupt tip change shows up as one bright line whose shape differs by
type. The type is only scored on the last line of a scan, by which time all those lines
have been scanned, so this does not look ahead. It is trained on the same simulated
strips as the alarm network (`scripts/train_event_classifier.py`), never on public scans.

**Result** (streamed, organizers' scoring: no alarm = clean; macro-F1 over five classes):

| Scans | Two-rule baseline | Phase 3 detector | Ours now | Ceiling (every alarmed scan typed correctly) |
| --- | --- | --- | --- | --- |
| Training (150) | 0.40 | 0.49 | 0.73 | 0.86 |
| Validation (50) | 0.40 | 0.54 | 0.78 | 0.87 |

The two-rule baseline is "spike alarm -> debris, otherwise -> blunting". The organizers'
baseline detector scores 0.29 / 0.25. The ceiling is below 1 because a damaged scan with
no alarm counts as "clean" whatever the classifier says.

Validation confusion matrix (rows: true type, columns: our answer):

| True type | clean | blunting | fracture | double tip | debris |
| --- | --- | --- | --- | --- | --- |
| clean | 9 | 0 | 0 | 1 | 0 |
| blunting | 1 | 9 | 0 | 0 | 0 |
| fracture | 1 | 1 | 7 | 0 | 1 |
| double tip | 3 | 0 | 0 | 7 | 0 |
| debris | 1 | 0 | 1 | 1 | 7 |

Weakest type: double tip. On the training scans 14 of 30 never raise an alarm (so they
count as clean) and 5 are called fracture.

## 2. Tip radius per line

**How.** The alarm network also guesses a tip radius for every line. Those guesses are
noisy, so `fit_radius_curve` (`src/tipdet/reconstruct.py`) replaces them by one simple
curve: nominal radius up to some line, a linear rise over L lines (L = 1 is a fracture, a
long L is blunting), then constant. Without an alarm the radius stays nominal.

**Result** (official radius RMSE: classes 1-2, lines from the true onset to the end; mean
over scans, nm; true radii rebuilt from the labels' tip parameters):

| Scans | Nominal 2 nm (no estimate) | Organizers' baseline detector | Ours |
| --- | --- | --- | --- |
| Real, training (60) | 18.5 | 10.2 | 9.4 |
| Real, validation (20) | 16.9 | 11.4 | 11.6 |
| Simulated (16) | 16.6 | 12.1 | 13.6 |

So the estimate removes about a third to a half of the error, and is on par with the
organizers' baseline (which has its own estimator), not better. Its two weaknesses: it
stays nominal when we raise no alarm, and it underestimates very blunt tips (30-40 nm).

## 3. Surface

**How** (`reconstruct_surface`): (a) combine trace and retrace by their pointwise minimum,
which drops the feedback tail behind steep drops; (b) level the image: per-line offsets
from line-to-line differences on flat pixels, then tilt and bow across the image, then
re-anchor every line on the substrate; (c) undo tip broadening by erosion with the
organizers' tip model at each line's estimated radius (Villarrubia's surface
reconstruction, one tip per line). Radii are rounded down, never up: a tip assumed too
blunt would carve into the real surface (a test checks this).

**Result.** The public scans have no true surface, so this can only be scored on scans
we simulate (32 scans, organizers' simulator; official surface RMSE, mean / median, nm):

| No reconstruction | Organizers' baseline detector | Levelled only | Ours | Ours with the true radius |
| --- | --- | --- | --- | --- |
| 3.49 / 1.74 | 2.79 / 0.72 | 3.05 / 0.72 | 2.71 / 0.69 | 2.57 / 0.50 |

Again on par with the organizers' baseline. Most of the gain comes from levelling. The
tip correction would add more with a better radius ("true radius" column), and it cannot
remove the ghost features of a double tip or debris, because it assumes a single apex.

## 4. Tip shape: blind tip reconstruction

**How** (`blind_tip`): Villarrubia's method. No feature in an image can be sharper than
the tip that drew it, so every image point bounds the tip from outside. Starting from an
infinitely blunt tip, the estimate is carved down until it is consistent with the image.
We run it twice per scan: on the lines before our alarm and on the lines after it.

**Result** (`results/figures/phase4_tip_reconstruction.png`, one public bead scan per
type; width of the tip along the scan line, 5 nm below the apex):

| Scan | Damage type | Estimated before | Estimated after | True before | True after |
| --- | --- | --- | --- | --- | --- |
| scan_train_040 | gradual blunting | 14 nm | 28 nm | 6 nm | 30 nm |
| scan_train_050 | abrupt fracture | 13 nm | 65 nm | 6 nm | 36 nm |
| scan_val_046 | double tip | 11 nm | 14 nm | 6 nm | 6 nm |
| scan_train_104 | debris pickup | 15 nm | 54 nm | 6 nm | 46 nm |

From the image alone it recovers the blunted tip, the flat end of the fractured tip and
the cross shape of the debris flake, and it shows the double tip as a lobe on the side of
the second apex. Limits, all properties of the method:

- It is an outer bound: the estimate is never sharper than the true tip but can be wider
  (fracture: 65 nm against 36 nm).
- It needs features sharper than the tip. Beads work; gratings and pores (flat tops, wide
  pits) tell it nothing, and fibers only reveal the tip down to their own height.
- It runs on a 5 nm grid here, which is why the sharp tip before the alarm reads as
  11-15 nm instead of 6 nm.

It is a report tool for now (`scripts/phase4_tip_reconstruction.py`); the detector's
surface estimate does not use it yet.

## Cost

About 2 ms per line while scanning, plus about 1 second once after the last line for the
reconstruction (up to about 10 s on a 1 nm/px scan with tall features and a very blunt
tip). `results/metrics.md` shows 12.5 ms per line for the combined detector because that
table spreads the one-off reconstruction over the lines and was measured with ten scans
running in parallel.

## Still open

- How reconstruction is graded: `predictions.csv` has no columns for radius or surface.
- Using the blind tip estimate inside the surface correction would let it remove
  double-tip and debris ghosts on scenes with sharp features. Not done.
