# common (shared)

Shared by both people. Changes here are small, in their own commit, and announced to the other person before pushing.
- `paths.py`: DATA_DIR, dataset folders, `*_root()` finders that cope with an extra zip folder level,
  `fibsem_path()` (resolves the relative paths in the FIB-SEM CSVs), `results()`.
- `io.py`: `read_tiff` (memmap if possible), `tiff_info`, `group_predictions` (`<vol>_pred_<id>.tif`),
  `find_duplicates`, `dice`, `iou`.
- `roi.py`: `load_roi(dataset, volume)` -> lazy `ROI` (image memmap, predictions one at a time, GT or None),
  `list_rois`, `gt_rois`, `ROI.duplicates()`.
- `combine.py`: `fit(copies) -> Combiner` (shallow monotone gradient boosting on quality + `ctx_` columns, trained
  on copies, never on GT), `Combiner.score(rows)`, `save`/`load`, `split_columns`, `EqualRank` baseline.
  `combine_checks.py`: `group_cv`, `leave_kind_out`, `partial_dependence`, `importance`, `spectral_weights`,
  `fake_copies`. Tests: `uv run --with pytest pytest tests/test_combine.py`.
- `damage.py`: `damage(label, kind, level, rng, pixel_nm=None)`, `misregister(...)`, `vary_image(image, kind, level, rng)`
  and `KINDS[dataset]` (mild, strong levels), for the training copies (T015) and the damage tests;
  `EXAM_KINDS[dataset]`: exam damages never used in training (T031, `make_copies.py --exam`). FIB-SEM damages
  themselves stay in `hack.features.fibsem_damage`.
Do not add subject-specific logic here; put it in an area folder.
