# Locating high-magnification fields in TS014

To locate the 14 high-magnification fields of G04_L15 in TS014, we used greyscale correlation to narrow the search. A contour can match several sections by chance. We therefore checked whether surrounding features also coincided at the proposed depth. No manually labelled correspondences were needed.

## How scale changes the choice of depth

Field 004 illustrates why we checked the surrounding structures. At the nominal scale, only two of four peripheral sectors matched at section 27. The first search selected section 20. When we enlarged the high-magnification mask by 4%, all four sectors matched at section 27. This changed the estimated depth by 28 nm. After the same greyscale refinement, SSIM rose from 0.09406 to 0.14481 ([Figs. S1 and S2](../docs/Supplementary_Information.pdf)).

1. [Find the region](float_search.py). We searched the filtered float32 volumes by 3D normalised cross-correlation on an 8 nm grid. For peaks below 0.10, we estimated the lateral position from microscope image shifts calibrated against the stronger peaks. A local search at 4 nm sampling refined position and in-plane angle.
2. [Compare contours](contours.py). We tested 150 sections, a 33 × 33 translation grid and 16 scales from 0.5 to 2.0 times the nominal ratio of 1.1/4 = 0.275. We ranked matches by chance-corrected overlap. Holding each candidate fixed, we checked peripheral sectors and neighbouring sections. Candidates that passed both checks proceeded to screening against 21 tilt views.
3. **Reassess depth.** Once a coarse candidate passed, we repeated the search between the two highest-ranking distinct scales in steps of 0.01, including both endpoints. If no coarse candidate passed, we tried eight neighbouring regions and the original correlation peak. For TS006 and TS008, we also tested three manually selected patches in each high-magnification field. Neither field passed. If a repeat run accepts an alternative, the script stops for review.
4. [Refine the fit](refine.py). At the selected depth, we fitted lateral translation, rotation and scale to greyscale projections. We then varied lateral scale alone at the fitted centre, selecting the scale that maximised SSIM. This makes the reported SSIM an in-sample measure of agreement.
5. [Test sensitivity to displacement](tilts.py). We calibrated the detector using TS014 and all 41 measured tilts. We screened candidates on the even indices and reserved the 20 odd indices to compare each fit with shifts of ±8 nm along each axis. The views contributed to the reconstruction, so this check cannot establish absolute localisation error.

## Set up the environment

Run these commands from the repository root in a fresh Python 3.13 environment. The CPU tests use synthetic inputs. The full search uses the [organisers’ scoring code](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3/tree/07daee431579a27525445f765c48aade109fe9da). Reuse the checkout from the [score replay](../evaluation/README.md) if available.

```sh
python -m pip install -r src/requirements.txt
python src/smoke_test.py
git clone https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3.git ../ML4MicroscopyHackathon3
git -C ../ML4MicroscopyHackathon3 checkout 07daee431579a27525445f765c48aade109fe9da
```

## Prepare the volumes and tilt images

Place the original archives in `archives/`. Nikolai Juraschko and Tobias Starborg of the Rosalind Franklin Institute released the data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Input | Archive size | Files used |
| --- | ---: | --- |
| [IsoNet high](https://doi.org/10.5281/zenodo.24986409) | 41.10 GB | 14 float32 `corrected_iter30` volumes |
| [IsoNet medium](https://doi.org/10.5281/zenodo.24981332) | 23.23 GB | TS014 float32 `corrected_iter30` volume |
| [Warp processing](https://doi.org/10.5281/zenodo.24967910) | 116.67 GB | TS014 tilt stack and XML geometry |

```sh
python src/prepare.py --archives archives --data data
```

The extractor writes only the selected files to `data/` (about 2.12 GB) and verifies their SHA-256 digests. The [manifest](inputs.json) records paths, hashes and image shifts. Keep the published spelling `WarProcessed` in the Warp archive name. If you already extracted the inputs, use the short names `TS001.mrc` through `TS015.mrc`, `TS014.st` and `TS014.xml` in `data/`.

To reproduce the initial correlation search alone, skip the Warp download and run these commands with the two IsoNet archives.

```sh
python src/prepare.py --archives archives --data data --isonet-only
python src/register.py --data data --output runs/initial --initial-only
```

## Run the registration

The first command refines TS001. The second processes all 14 fields. Both use all 15 IsoNet volumes for the initial search and image-shift calibration.

```sh
python src/register.py --data data --output runs/sample --fields 001 --scorer-src ../ML4MicroscopyHackathon3/src
python src/register.py --data data --output runs/full --scorer-src ../ML4MicroscopyHackathon3/src
```

If the specified scorer version is installed, omit `--scorer-src`. Keep Python assertions enabled. The default is one worker. Increasing `--workers` runs more fits in parallel and uses more memory. The shared float64 spline coefficients occupy about 1.51 GB, and each official score requires resampling TS014.

## Check the output

For TS001, the fitted centre was (687.93, 785.41, 4) in TS014 voxel coordinates (x, y, z), with SSIM 0.11557. Twelve fields passed the automated checks. We retained TS006 and TS008 at their initial positions as auxiliary markers and excluded them from paired comparisons.

| Output | What to inspect |
| --- | --- |
| `search.json` | Initial estimates for all fields |
| `*_coarse.json`, `*_fine.json`, `*_alternatives.json` | Ranked candidates, checks and any retries. Compare the coarse and fine results for 004. |
| `*_gray.json`, `*_scale.json` | Greyscale fit and final scale search for accepted fields |
| `*_result.json` | Initial and displayed scores, plus the projection checks for accepted fields |
| `transforms.csv` | Matrices and scores for comparison with the [published results](../results/G04_L15_display_transforms_zyx.csv) |

Apply each row-major 4 × 4 matrix to a zero-based high-grid column vector `[z, y, x, 1]` to obtain TS014 sampling coordinates. Positive angles rotate clockwise with y increasing downwards. The thresholds and search windows reflect this acquisition. Numerical differences between systems can affect where the optimiser stops.

See the [medium-to-low registration](medium_low/README.md) for the two transforms from TS014 to TS016.
