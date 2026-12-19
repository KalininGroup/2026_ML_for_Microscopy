---
id: T029
title: "FIB-SEM missing cracks: thin dark lines in the lamella with no crack label"
owner: max
status: done
branch: max/T029-fibsem-missing-cracks
depends: [T011]
---

## Goal
Close the FIB-SEM blind spot found in T013: deleted cracks are never caught (0.51 on held-out copies, even when seen).
No current check notices a missing crack. A crack is a thin dark line inside the lamella, so it can be found in the
image alone and compared with the label.

## Done when
- An image-only crack detector inside the main lamella-GIS-crack object (`fibsem_checks._main_object`): black top-hat
  or ridge filter at the crack width in nm (pixel size from the TIFF), thresholded per image.
- Feature `unlabelled_crack_share` (negated: higher is better) in `fibsem_features.py`: detected crack pixels that the
  label calls lamella, over the lamella area. Optionally `labelled_crack_support`: share of labelled crack pixels the
  detector also finds.
- A per-pixel map in the CheckResult style, so `scripts/fibsem_errormaps.py` and the review list pick it up.
- Damage test, pass rule fixed before the run: the feature drops in at least 80% of `cracks_deleted` and
  `crack_as_vacuum` copies, and stays put (median move under 0.25 IQR) under the image nuisances. Results written here.

## Results (2026-12-17, max)
Code: check 7 in `src/hack/features/fibsem_checks.py` (`crack_candidates`, `crack_axis`, `detected_cracks`,
`unlabelled_cracks`; map `cracks` in `run_image_checks`), features `unlabelled_crack_share` (share of the lamella
zone, negated) and `labelled_crack_support` (higher is better) in `fibsem_features.py`, `scripts/fibsem_crack_test.py`,
`tests/test_fibsem_cracks.py` (7 tests), notebook `notebooks/max/10_missing_cracks.py`. `make_copies.py` is untouched:
`features()` computes the candidates itself when they are not passed, so the copies of T031 get the columns as they are.

Labelled cracks (all 676 labels, labels only): 243 pieces in 151 labels of 50 images. They are slits, not lines: median
260 nm wide and 0.9 um tall, up to 1.4 um wide. 80% of their area runs away from the GIS edge, and a tenth are specks
no darker than the lamella.

Detector, tuned on recall of labelled crack pieces and on lamella flagged in the 119 images that no label gives a
crack (never on copies or the key):
- a disk top-hat at the crack width flags 5-15% of the lamella in crack-free images: broad shading, curtaining, dark
  bands along the edges and horizontal milling steps all look dark;
- kept: a grey closing with a 400 nm line across the crack direction (along the rows of the label's own view), a dip of
  at least 0.4 of the way to the vacuum level, 3.5 x the noise of the smoothed image, a 60 nm rim left out, pieces from
  5000 nm^2. It finds 88% of crack pieces >= 0.02 um2 (81% of all) and flags a median 0.27% of the lamella in
  crack-free images (90th percentile 1.6%);
- missed = the pixels of a detected piece that no labelled crack touches, plus the pixels of a touched piece more than
  60 nm from the labelled crack. A crack drawn a little thinner than its slit is not an error here (the edge checks
  judge outlines), but a crack drawn only in part is: img_0012 slot D (two short pieces with a gap) scores 0.0020,
  the other three slots 0.0002. Counting untouched pieces only (run 2) hid that case. Counting every pixel (first quick
  run) made the move under damage 5 times smaller.

Damage test (`$RESULTS_DIR/max/fibsem/crack_test.csv`, 2 draws per label, damage and strength, 169 images; the rule
was never changed):
| | run 1 | run 2 | run 3 (final) | dark_lamella_share |
|---|---|---|---|---|
| drops under `cracks_deleted` (604 copies) | 92% | 91% | **91%** | 76% |
| drops under `crack_as_vacuum` (604 copies) | 89% | 91% | **90%** | 29% |
| largest median move under an image nuisance | 0.94 IQR (mild blur): FAIL | 0.19 IQR | **0.19 IQR** (strong gamma) | |
- run 1 estimated the noise from the raw pixel-to-pixel differences. A slightly blurred image has almost none of those,
  so the threshold collapsed. From run 2 on, the noise is measured on the smoothed image itself, with k set again on
  the tuning numbers above (not on the test);
- run 3 adds the parts of cracks drawn in part (above).
**Pass** on all three parts in run 3. Drops by crack area changed: 83-85% under 0.02 um2, 88-93% above. Runs 1 and 2
are kept as `crack_test_run1.csv` / `crack_test_run2.csv` with their logs.

Outputs refreshed with check 7: `fibsem/features.parquet` (2 new columns, the 106 old ones identical), `errormaps/`
and `fibsem/review.parquet` / `review.csv` (3476 `cracks` regions >= 0.02 um2). The T011 versions are kept as
`features_before_T029.parquet`, `review_before_T029.*` and `errormaps_before_T029/`. The frozen combiners read only
their own columns, so their scores do not change.

What it does not do:
- The moves under damage are small next to the spread across originals: median -0.02 to -0.09 IQR (dark_lamella
  -0.04 to -0.06). That spread is mostly the image's own false alarms, which all four labels of an image share. It
  cancels when picking within an image, but a combiner trained on pooled copies may still give it little weight.
  Possible follow-up: an image-only context column with the candidate share of the image, so the combiner can condition
  on it.
- Vertical dark bands along the side walls of the lamella run in the crack direction and are flagged (img_0028,
  img_0059, img_0128: up to 2.8% of the lamella). Real cracks also sit next to the walls, so the walls cannot be cut.
- Wide or faint cracks are hardly found: img_0015 (wider than the 400 nm line) and img_0067 (54 nm, no darker than the
  lamella) have `labelled_crack_support` near 0. Specks the image does not show cannot be found by any image check.
- img_0013 has two dark slits across the lamella that no label calls crack. They run across the crack direction and
  are mostly not flagged. Worth a look by eye.
- `fibsem_copies.parquet` does not have the columns yet: T031 must remake the copies for the combiner to use them.

## Notes
- The FIB-SEM paper reports small cracks as the weakest class (IoU just over 0.6) and lipid droplets labelled as holes:
  look at detections by eye on images from every pixel size (19.5 to 54 nm) and bit depth.
- T011 noted that deleted cracks raise `dark_lamella` in 60% of labels: start from that signal.
- Never read `key.csv`.
