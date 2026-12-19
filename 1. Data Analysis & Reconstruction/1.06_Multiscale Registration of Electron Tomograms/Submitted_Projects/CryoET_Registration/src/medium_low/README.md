# Locating TS014 in the low-magnification survey

When we registered TS014 (4 nm voxels) to the low-magnification survey TS016 (14 nm voxels), several depths gave similar correlations. We fitted two ranges of sections to test how strongly the estimated depth depended on the structures included ([Section S4 and Fig. S5](../../docs/Supplementary_Information.pdf)).

## How the two fits differed

We located the survey by 3D normalised cross-correlation on a 28 nm grid, then estimated the local position and in-plane angle at 14 nm sampling. The first fit used 17 central resampled planes to refine translation, angle and a common scale for all three axes. For the broader fit, we used 39 planes, scanned TS016 sections 480–541 and refined the best depth candidate. We evaluated SSIM separately after fitting.

| Planes used | x (voxels) | y (voxels) | z (section) | SSIM |
| --- | ---: | ---: | ---: | ---: |
| 17 central | 516.79 | 652.54 | 523.49 | 0.476 |
| 39 across the volume | 516.83 | 652.93 | 504.62 | 0.382 |

The centres differed by 5.6 nm laterally and 264 nm axially. The central fit gave higher SSIM on the scoring slabs, which span TS014 sections 59–90. Those sections cover only part of the survey. We retained both transforms to document the uncertainty in depth.

## Reproduce the fits

Run the [script](register.py) from the repository root using the [main Python environment](../README.md). The CPU calculation uses NumPy and SciPy with the original float32 IsoNet volumes. Archive extraction also requires `zstandard`.

| Local file | Original filename | Source |
| --- | --- | --- |
| `data/TS014.mrc` | `G04_L15_ts_014_40__00Apx_corrected_iter30.mrc` | [Medium](https://doi.org/10.5281/zenodo.24981332) |
| `data/TS016.mrc` | `G04_L15_ts_016_140__00Apx_corrected_iter30.mrc` | [Low](https://doi.org/10.5281/zenodo.24980867) |

Nikolai Juraschko and Tobias Starborg of the Rosalind Franklin Institute released both volumes under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [medium](../inputs.json) and [low](input_016.json) manifests give the archive paths and SHA-256 digests.

```sh
python src/medium_low/register.py --data data --output runs/medium_low
```

Use the short filenames above or add `--archives archives` to extract missing files from the original archives. Add `--verify-only` to stop after checking both inputs.

The script writes the fit diagnostics to `refined.json` and `depth.json`. In `transforms.json`, `central_17` and `broad_39` each contain forward and inverse 4 × 4 matrices. Each forward matrix maps a zero-based TS014 column vector `[z, y, x, 1]` to TS016. Compare the matrices with the last two rows of the [published table](../../results/G04_L15_display_transforms_zyx.csv) by matching the labels. The table also includes the separately calculated challenge scores.
