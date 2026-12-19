# Reproducing the high-to-medium registration scores

We used the organisers’ scoring function to compare each high-magnification field with TS014 sampled at its fitted position. The [published matrices](../results/G04_L15_display_transforms_zyx.csv) map zero-based high-magnification voxel centres `[z, y, x, 1]` into TS014. The [replay script](replay.py) keeps these matrices fixed and skips the two [TS014-to-TS016 fits](../src/medium_low/README.md).

## Which fields enter the comparison?

Twelve fields passed the automated checks. We used those same 12 fields at every stage of the [method comparison](../results/README.md). TS006 and TS008 appear in Figure 2 at their initial positions as auxiliary markers. Including those two fields gives the descriptive mean for all 14 positions.

| Group | Fields | Mean SSIM | Mean projection SAD |
| --- | ---: | ---: | ---: |
| Passed automated checks | 12 | 0.14156033 | 491,904.388 |
| All displayed positions | 14 | 0.12896967 | 493,966.897 |

To check field IDs, acceptance status, matrix geometry, centre coordinates and score ranges, run the following command from the repository root. It uses only the Python standard library and calculates the means from the stored scores.

```sh
python evaluation/replay.py --check
```

## Recompute the scores from the images

Use Python 3.13 in a fresh virtual environment. The commands below load the [organisers’ scoring code](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3/tree/07daee431579a27525445f765c48aade109fe9da/src/hackathon_alignment) from a sibling checkout. If that version is already installed, omit the clone and checkout commands and the `--scorer-src` argument.

```sh
python -m pip install -r evaluation/requirements.txt
git clone https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3.git ../ML4MicroscopyHackathon3
git -C ../ML4MicroscopyHackathon3 checkout 07daee431579a27525445f765c48aade109fe9da
```

Obtain the G04_L15 IsoNet archives for [high](https://doi.org/10.5281/zenodo.24986409) and [medium](https://doi.org/10.5281/zenodo.24981332) magnification, released by Nikolai Juraschko and Tobias Starborg under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Place both original `.tar.zst` files in `archives/`. The [extractor](../src/prepare.py) verifies the SHA-256 digests of the 15 selected MRC files, which occupy about 1.92 GB.

```sh
python -m pip install zstandard==0.26.0
python src/prepare.py --archives archives --data data --isonet-only
```

If you already have the `*_corrected_iter30.mrc` files from `warp_tiltseries/reconstruction/corrected_tomos/`, skip extraction. The replay script searches `data/` recursively and accepts each original filename or its short equivalent, such as `TS001.mrc`. Keep only one copy of each volume under that directory.

For a single field, the replay needs just two float32 volumes.

| Input for TS001 | Shape in Z, Y, X |
| --- | --- |
| `G04_L15_ts_001_11__00Apx_corrected_iter30.mrc` | 68 × 552 × 552 |
| `G04_L15_ts_014_40__00Apx_corrected_iter30.mrc` | 150 × 1122 × 1122 |

```sh
python evaluation/replay.py --data data --scorer-src ../ML4MicroscopyHackathon3/src --field TS001
```

For TS001, expect SSIM 0.11556718 and mean projection SAD 472,482.969. To score all 14 fields, include TS001 through TS013 and TS015 alongside TS014.

```sh
python evaluation/replay.py --data data --scorer-src ../ML4MicroscopyHackathon3/src
```

The script opens data files read-only. It passes a fresh copy of each high-magnification volume to `check_correlations_3d` because the scorer normalises slices in place. The replay reports the signed differences from the stored scores and exits with an error if the absolute difference exceeds 0.000001 for SSIM or 1 for SAD.

## Interpreting the scores

The scorer compares projections over sections 18–28, 29–38 and 39–49 of the high-magnification grid, giving each slab equal weight. Higher structural similarity (SSIM) and a lower sum of absolute differences (SAD) indicate closer agreement, but the two measures can change in opposite directions. In field 007, the second contour search improved SSIM in all three slabs. SAD increased only in the slab where image data replaced zero padding.

The [registration procedure](../src/README.md) uses SSIM to select the final lateral scale. At fixed centres and angles, changing that scale by just 1% of the nominal ratio reduced mean SSIM by about 8% ([Fig. S3](../docs/Supplementary_Information.pdf)). This sensitivity limits the use of SSIM as a measure of localisation accuracy. Independent landmarks would let us measure errors in nanometres.
