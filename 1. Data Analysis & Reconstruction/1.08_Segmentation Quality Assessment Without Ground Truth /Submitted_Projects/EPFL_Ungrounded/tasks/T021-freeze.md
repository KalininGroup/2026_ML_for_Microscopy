---
id: T021
title: "Freeze: figures, video, Drive document, README"
owner: max
status: doing
branch: max/T021-freeze
depends: [T010, T013]
---

## Goal
Hand in: ranking CSVs (3D), FIB-SEM picks, a short video, a Google Drive document describing the work and a link
to the code. Done by both people in the last 4 hours; max keeps this file.

## Done when
- Final ranking CSVs written from the final `scores.parquet`; FIB-SEM picks in the organisers' format.
- Error maps of every prediction (CONTRACTS.md format) with their region lists: FIB-SEM from T011
  (`errormaps/img_*_pred_<slot>.tif`, `fibsem/review.csv`), cryo-ET and placenta from T035
  (`errormaps/<volume>_pred_<id>.tif`, `errormaps_3d/<dataset>_regions.csv`); `scripts/deliverables.py` writes the
  maps of the picked predictions into `3_quality/maps/`. T035's figure (`errormaps_3d/figure.png`) goes in the
  document.
- Figures, including the design-space grid with the real results filled in.
- Video, Drive document and README done and linked.

## Notes
- No new methods during the freeze; bug fixes only.
