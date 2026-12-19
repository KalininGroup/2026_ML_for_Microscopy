---
id: T011
title: "FIB-SEM loader and rules: layer order, class appearance, boundaries on edges"
owner: max
status: done
branch: max/T011-fibsem-rules
depends: [T007]
---

## Goal
Score each FIB-SEM label on its own, from the image and that label only, with checks that follow from what a lamella
image must look like. Each check gives a count (a feature for T013) and a map (an error map for the review).
No agreement: a label is never compared with the other three labels of its image. Old id C8.

## Done when
- A loader in `src/hack/features/fibsem.py`: `load_fibsem(image_id)` returns the image (float, normalised per image,
  since 8-bit and 16-bit images are mixed), its pixel size in nm (TIFF JSON), and the 4 labels by slot. The key
  (`key.csv`) is read by a separate function and never enters a feature.
- The checks below as functions `check(label, image, pixel_nm) -> CheckResult(values, map)`: `values` a dict of
  named features, sizes in nm or nm^2, not pixels; `map` float32, 0 where the label looks fine. A region list
  (connected suspect pixels, sorted by area in nm^2) turns any map into the review order.
- `scripts/fibsem_features.py` writes `results/<user>/fibsem/features.parquet`: one row per (image_id, slot), the
  check counts plus the T009 per-class structure features (`class_structure_features`). No key column in it.
  Done: `hack.features.fibsem_features.features(image, label, pixel_nm)` gives quality features (higher is better,
  NaN where they do not apply) and `ctx_` context columns, the layout T013 and T015 read
  (notes/max_combining_draft.md). 676 labels, 66 quality features, 37 context columns (image-only: noise, dark and
  bright levels, Otsu split, signal to noise, slow drift, edge sharpness, saturation), 2.6 min on 8 cores.
- Done: `scripts/fibsem_errormaps.py` writes one error map per label (CONTRACTS.md layout, number of checks flagging
  each pixel, zlib, 8 MB in all) and the review list `fibsem/review.parquet` / `.csv` (regions of at least
  20000 nm^2 per check, ranked by area within each label; median 18 per label). 7.5 min on 8 cores.
- `notebooks/max/06_fibsem_rules`: each check shown on images by eye, then the damage test, then the key check last.

## The checks
Label only (what the layout must be). The layout, seen by eye on 12 images from every group and in the column orders
of all 676 labels (notebook 06, sections 1-6): a vertical window of vacuum, bridged by the lamella, with the GIS as a
thin strip on the lamella's front edge (the bottom of the image in every group), background on both sides.
1. Forbidden neighbours: crack-background boundary length in nm. Every other class pair occurs in real lamellae
   (a crack can cross the whole lamella and meet vacuum and GIS), so it is the only pair forbidden outright.
2. Cracks outside the lamella: crack pixels outside the main lamella-GIS-crack object (its largest piece), in nm^2.
   The FIB-SEM paper reclassifies such cracks as vacuum (notes/sam.md, section 5).
3. Stray pieces: lamella or GIS outside the main object, and vacuum outside the two largest vacuum pieces (the
   windows above and below the lamella; 205 of 676 labels have some, e.g. a speck in a hole of the bulk in img_0015),
   in nm^2 and pieces.
4. Sequence across the band: turn the label so that its own GIS lies below its lamella (flips and transposes, so
   rotated or flipped images still work), then read each column as runs of classes, crack counted as lamella. The
   expected sequence is vacuum, lamella, GIS, vacuum, with background only at the ends. Flag background inside the
   window (img_0169: background over undetected lamella) and the three short order breaks (lamella over vacuum,
   vacuum over GIS, GIS over lamella; each kept as its own feature, since they mix label errors and real notches),
   blaming the shorter of the two runs. Score by area in nm^2, so that a spot of a few pixels weighs little.

With the image (does the label follow the image):
5. Class appearance: per image, the intensity and local texture of each class under this label. Score = how well
   the label separates the classes (between-class over within-class spread); map = pixels whose value fits another
   class better.
6. Boundaries on edges: sam's edge score (`notebooks/sam/05_placenta_texture_contrast`, section 8), in 2D and per
   class pair: gradient on the boundary over gradient on the boundary moved a few pixels. sam's earlier raw edge
   strength was at chance on FIB-SEM; the moved-boundary version is untested here.

## How to check, in this order
1. By eye: each map over the image, on images from every pixel size and bit depth.
2. Damage test, no key needed: take any label, apply a known damage (move the GIS-lamella boundary by 2-5 px, add a
   crack blob in vacuum or in the background, add a vacuum speck in the bulk, delete part of a crack, add speckles)
   and check that the matching check fires and grows with the damage. Some damages leave the layout valid (a thicker
   GIS, a missing crack, as in img_0012 slot D): checks 1-4 must stay silent there, and checks 5-6 must catch them.
3. Key last: how often each check fires on proofread vs on each model, per model and not pooled, with images
   grouped by look-alike group. A check that only fires on one model recognises that model, not a bad label.

## Notes
- The four labels differ on about 0.5% of pixels, mostly 1-2 px lines on class boundaries and crack blobs. Checks
  must be local and precise to the pixel; means over the whole image will drown the difference.
- Files sit one folder deeper than `data.csv` says; `paths.fibsem_path()` handles it.
- Do not use Zenodo record 21804785. Do not match slots across repeat exposures of a lamella. Do not use the slot-A
  bias (proofread in A 59 times of 169).
- T013 combines these with a model trained on copies of the labels (T015), not on the key.
- Direction test of the feature table (2026-12-16, 29 labels, 7 damages): every damaged label has at least one quality
  feature that drops. The features that rise come in pairs or move for geometric reasons: "looks a as b" and
  "looks b as a" trade against each other when a boundary moves, and growing one class changes which pixels the
  edge and separation features measure. Lamella holes were the exception (removing cracks removes holes), so they
  are context now.
