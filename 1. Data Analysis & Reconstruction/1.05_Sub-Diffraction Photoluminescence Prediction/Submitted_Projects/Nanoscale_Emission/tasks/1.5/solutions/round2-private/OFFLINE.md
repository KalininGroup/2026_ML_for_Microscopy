# 1.5 | Private integration notes

## Evidence boundary

The organizer asks for registered optical and atomic force measurements and a predicted fine-scale light emission map, ideally with uncertainty. The local score measures prediction of optical counts. The saved field has no independent nanoscale reference or official scalar score.

All numbers below come from the frozen lead and reviewer summaries. Staging used file hashes and saved records only. No inputs or predictions were opened. No new computation is authorized. The checkout contains code and aggregates only.

| Saved split | Pixels | Amplitude RMSE | Scaleamp RMSE | Surface RMSE | Scaleamp coverage |
|---|---:|---:|---:|---:|---:|
| Development, model selection | 640 | 70.8091 | 59.6090 | 72.9103 | 93.28% |
| Corner confirmation | 240 | 86.6988 | 83.0278 | 89.1145 | 80.00% |
| Separate review partition | 880 | 72.9494 | 63.0682 | 75.9239 | 92.27% |

RMSE is root mean squared error in optical counts. Lower is better. Coverage counts observations inside the original nominal 90% intervals. The review reduction of **13.55%** uses unrounded amplitude and scaleamp errors on the same split. Scaleamp won 8 of 10 blocks. Its mean interval width was 231.09 counts versus 244.05 for amplitude. The mean interval score was 275.43 versus 305.91. Full precision, the two matched controls, every block, and retrospective equal-coverage widths are in `summary.json`. The latter widths use known errors and must stay diagnostic.

* Review block 9 covers rows 11 through 21 and columns 32 through 39. Scaleamp lost by 15.96 counts, with a bias of −45.21 counts and 76/88 intervals covering versus 88/88 for amplitude. All 88 centers were within the measured AFM grid. Nearest-edge extrapolation alone cannot account for this loss. Block 7 lost by 1.18 counts.
* The outermost row or column had 103/120 hits (85.83%) for each of scaleamp and amplitude. Scaleamp had 709/760 hits in the interior. Shifted centers outside the AFM grid had 98/116 hits for scaleamp versus 83/116 for amplitude. These groups overlap the geometric border. Do not sum them.
* The separate lower-right confirmation corner lost by 26.57 counts and covered only 68.33% versus 96.67% for amplitude. Across all corners the 4.23% error reduction came with a five percentage point coverage loss. Leaving out one corner can reverse the error advantage.

One UW field supplied all results. The four corners were excluded throughout this round's development. Each confirmation fit could train on other corners beyond the gap. A separate reviewer used a previously reserved partition of the historically exposed field. Historical rows and columns, including corner intensities, had already informed earlier work. Do not pool splits or infer independent-field accuracy.

## Standalone offline replay after separate approval

Use a fresh private directory on the authorized data host. Keep all generated files there. Set absolute environment variables `PL` and `MAPS` to the permitted files in `delivery.json`, and `OUT` to a new empty private output directory outside this package. The exact optical ROI and cached feature archive are required. The raw HDF5 file, the earlier team's published-array replay, a recreated subset of the archive and the singular output `map.npz` cannot replace `maps.npz`. No download step is available for that cache.

Use the pre-existing Python 3.12 environment matching `requirements.txt`, a single assigned CPU, one thread and the approved memory limit. Work offline. Run from this package root. The static manifest covers every file except itself. Stop on any mismatch. The small `freeze.json` contains only the original arm list, winner, timestamp and provenance. The source freeze digest refers to the full private original.

```sh
set -eu
umask 077
unset PYTHONOPTIMIZE PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never PIP_NO_INDEX=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
shasum -a 256 -c SHA256SUMS
```

Record a new charge before **each** authorized invocation, including repeats and failures. Choose one line per charge. The original implementation checks both input hashes and opens the destination exclusively. Keep assertions enabled. Use a fresh destination for every repeat.

```sh
nice -n 15 python3 -B package/replay.py review amplitude "$PL" "$MAPS" "$OUT/review-amplitude.json"
nice -n 15 python3 -B package/replay.py review surface "$PL" "$MAPS" "$OUT/review-surface.json"
nice -n 15 python3 -B package/replay.py review scaleamp "$PL" "$MAPS" "$OUT/review-scaleamp.json"
```

The interface accepts one split, one frozen method, optical ROI, cache and new output path in that order. The historical split names are `dev`, `confirm` and `review`. Review is the only split used for the headline. Replaying a different split or generating a map requires its own approval. Never run the templates `run.py` or `score.py` directly. The standalone interface passes the split explicitly.

Each review output file holds private block predictions. Standard output gives aggregate JSON. Require ten nonoverlapping blocks of 88 targets, row cut 11, column cuts 8, 16, 24 and 32, three-pixel exclusion, all 880 once. Compare `rmse` at six significant digits to the review row. Compare `coverage`, `width`, `interval_score`, block origins, shifts and errors against `summary.json → review → models → METHOD`. Standalone `inside` means `in_support`. The built-in arithmetic check requires agreement within 1e-8 counts. Separate reviewer border, deletion and equal-coverage diagnostics are preserved as aggregates only. The standalone replay does not regenerate them.

## Original Hillclimb verification after separate approval

This alternative needs a fresh isolated copy of the complete frozen review workspace, including its offline cache, problem definition, data and Hillclimb 0.8.2. That workspace is excluded. On its original host, compare the copied review problem files and package against `review_harness_sha256` and `code_sha256` in `delivery.json`. The review baseline is the identical amplitude file. The locked runner and scorer have the literal `PANEL_NAME` replaced with `review`. Do not change methods, masks or scorer. Retain the original offline settings above, use a fresh private temporary directory and the copied runtime cache. Run from that copy's root with the approved single CPU and 6 GiB limit. Here `CPU` denotes the assigned CPU number. Verify the version first. The historical Linux commands below cost three, one and one starts respectively. Precharge separately before each batch. Do not run both routes on one budget.

```sh
nice -n 15 taskset -c "$CPU" timeout -k 5 465 hillclimb verify review --repeat 3
nice -n 15 taskset -c "$CPU" timeout -k 5 155 hillclimb verify review --solution "$PWD/package/surface.py"
nice -n 15 taskset -c "$CPU" timeout -k 5 155 hillclimb verify review --solution "$PWD/package/scaleamp.py"
```

The saved amplitude outputs were identical across three repeats. The reviewer recounted 10 outer and 116 inner masks and checked common shifts. Recorded wall times were 84.54 seconds for five reviewer starts and 225.28 seconds for 18 lead starts including development and the map. The original host-specific launcher and reviewer recount are excluded. No optimizer is needed.

## Descriptive reconstruction

The original all-data export is separate from predictive evaluation. If separately authorized, run from a fresh private working directory on the data host with the two exact inputs available under `problems/confirm/data/pl.npy` and `problems/confirm/data/maps.npz`. Check their hashes against `delivery.json` first. Set `STAGE` to this package's absolute root. The saved entry point is `nice -n 15 python3 -B "$STAGE/package/export.py" scaleamp`. It uses only `field.forward` and `field.ambiguity` from the field module. Avoid the unused legacy `field.reconstruct` interface. The original independent map check is `nice -n 15 python3 -B "$STAGE/package/verify_map.py"`. Neither command is part of review replay.

Keep the resulting `map.npz` private. It contains measurements, the registration mask, sampled centers, a 64 × 128 estimate, deletion sensitivity, a second positive image and the optical projection with intervals. Saved shift [−6, −2] placed 100 of 880 centers outside support. The two fine maps differed by 100 counts RMS, yet the maximum projected difference was below 1e-7 count. The optical intervals and deletion sensitivity cannot bound the unseen fine detail. No map, image or demo is cleared for publication.
