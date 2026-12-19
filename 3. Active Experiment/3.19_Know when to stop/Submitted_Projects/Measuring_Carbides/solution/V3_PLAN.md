# v3 plan (written 2026-12-16, before any v3 run)

v3 is post-hoc: it was planned after the v1 and v2 held-out results were known. This file
records the design and the comparisons before the runs, so the result cannot steer them.

## Question

v2 fails mainly through specimen shift: 48 images, 3 specimens, two of them used for
training in each fold. Does training on every labelled image of the two training
specimens in the full HCCI dataset (774 labelled images in total: 4 microscopes, 5, 10
and 20 kV) make the measurement and its error bound more reliable on the held-out
specimen? The full dataset adds no new specimens, so the expected gain is robustness to
contrast and acquisition conditions, not to new specimen states.

## Design (fixed)

- **Network, augmentation, loss, 1500 iterations, batch 8, bound, stop rule:** v2, unchanged.
- **Training images (v3 only):** every labelled image of the training specimens
  from SE, BSE or ABS detectors (InLens has no test-time counterpart). One region per
  microscope × voltage × specimen × region type × etching. Full frames, prepared like v2,
  no resampling (see the amendment below). Regions are drawn uniformly.
- **Leakage rule:** every image of the held-out specimen is excluded, from every
  microscope and voltage. The script asserts this per fold.
- **Kept on the starter's 1024 px crops in both variants:** the calibration targets
  (cross-specimen and spatial hold-out), the novelty reference set, the training mean,
  and the 12 test regions.
- **Spatial hold-out calibration model:** trained on the top half of every training
  image, scored on the bottom halves of the starter crops.
- **Seeds:** v2 and v3 are each run with seeds 0–4. For seed s, the calibration and final
  models use seeds 100 s + {1, 2, 0}, so v2 seed 0 is the original v2 run (on a different GPU).

## What will be reported, whatever the outcome

1. For each variant, the mean ± SD over the 5 seeds of:
   - MAE with fixed views: BSE low, BSE low + SE low, and all four views;
   - stop rule at 5 and 10 pp: coverage, conditional MAE and wrong stops;
   - bound coverage (nominal 80 %) and the Spearman correlation between bound and error.
2. **A 5-seed ensemble for each variant.**
   - The fraction is the mean over the seeds.
   - The bound adds one signal, the SD of the fractions across seeds:
     u = q · max(0.01, b0 + b1·nov + b2·unc + b3·sd).
   - It is fitted with b ≥ 0 by NNLS on the pooled training calibration rows only (seed means). q is the split-conformal 80 % quantile.
   - The view order comes from the ensemble's cross-specimen errors (same greedy rule).
   - Then the same metrics as in item 1.
3. Per-region errors, so that changes on individual regions are visible (for example AsCast_Detail_Nital).

The comparison that matters is v3 against v2 under the same seeds. With 12 test regions
from three specimens, a difference smaller than the seed-to-seed SD is not a result.

## Amendment (same day, before any v3 result existed)

The first plan resampled each image by its metadata pixel size. Checking the prepared data
showed that the dataset registers every acquisition of a region onto the Helios NanoLab
frame with one shared mask: all 137 groups have their region's Helios frame shape, and
the carbide fractions agree across microscopes and voltages. So the metadata pixel size
describes the acquisition, not the registered frame, and resampling would have shrunk
the other microscopes' images. Resampling was removed, the data were prepared again, and
a v3 job that had started on the first data was cancelled before it produced any result.

This also means the full dataset adds acquisition conditions (4 microscopes, 3 voltages)
and the area outside the starter's central 1024 px crop, but no new physical regions:
each fold still trains on the same 8 regions of 2 specimens.
