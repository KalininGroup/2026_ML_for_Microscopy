# 3.5 · Map tip and surface interaction energy

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L673-L686) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Paused** · [Frane](../../team/FRANE.md) · P2 · high effort · Baseline

Separate tip-apex and bulk contributions to a potential energy map from limited simulated measurements.

[Baseline](../../tasks/3.5/baseline) · [Research](../../tasks/3.5/research) · [active-b notes](../../shared/active-b/BASELINE.md)

**Local evidence** · Cleaned CoPc scan. Near-surface spacing reduced interpolation error from 0.03365 to 0.01284 Hz. On three shifted grids it reduced error by factors of 2.67 to 3.43.

The independent implementation used 31 heights at all 40,000 pixels. Shifted grids share the same cleaned scan, so they check sensitivity to height placement only. Some distant heights regressed. The raw corner-region noise statistic does not bound interpolation error on cleaned data. No result here establishes performance on a new specimen, acquisition time or separation of the tip apex and bulk contributions.

Last review [27](../../archive/swarm/karla-reports/reviews/27.md) · blocked or inconclusive.

## Scoring

Compare energy accuracy, uncertainty and acquisition time. Historical interpolation checks frequency error at omitted points and relative error of derived contrast.

## Data and access

The 286 MB CoPc HDF5 file is on Fabijan’s laptop and passed integrity checks. Filter 32000 is the LZF codec bundled with h5py. One 40×40×64 chunk of each map read cleanly with stock h5py 3.16.0 and no plugin. Karla also verified the 286,240,479-byte file against the pinned SHA256.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-5) · [Submission checklist](../../SUBMISSION.md)

Run python3 research/public-1217/equal.py COPC_HDF5 with Python 3.11 or newer, h5py, NumPy and SciPy. Compare full-grid, common missing and integrated contrast errors. For the shifted-grid check run python3 research/public-1217/review.py COPC_HDF5 1 5 9.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.5 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Measure the cost of changing height schedules and test on a separate scan with raw, independent measurements.
2. Compare a shape-preserving depth interpolation against trilinear and a displaced control at matched sampling.
3. Claim no apex or bulk separation without independently labelled maps.

## Delivery requirements

An energy reconstruction with separated contributions, confidence estimates and acquisition costs is outstanding.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
