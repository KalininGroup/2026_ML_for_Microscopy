# Registration across magnifications

Similar contours appeared at several depths in TS014. To distinguish them, we checked nearby structures, adjacent sections and tilt views. [Figure 2](../docs/Project_Summary.pdf) shows the 12 fields that passed these checks and two auxiliary markers at the initial positions of TS006 and TS008. We compared methods on the same 12 accepted fields throughout.

## How scale affected depth selection

At the nominal scale, only two of four peripheral regions of TS004 matched section 27. The first search selected section 20. Enlarging the mask by 4% brought all four regions into agreement at section 27, shifting the estimated depth by 28 nm. After identical greyscale refinement, the structural similarity index (SSIM) rose from 0.09406 to 0.14481. [Figures S1 and S2](../docs/Supplementary_Information.pdf) show the masks and the corresponding projections.

The second search improved SSIM in four fields. TS004 accounted for two-thirds of the net gain. Mean SSIM rose by 4.7%, while the mean sum of absolute differences (SAD) between projections rose by 1.7%, largely due to TS005 and TS007.

In TS007, SSIM improved across all three scoring slabs. SAD rose only in the first slab, where the second fit replaced nine zero-padded sections with image data. In the other two slabs, SAD fell.

## Reading the scores

Each row of [scores.csv](scores.csv) gives the organisers’ scores for one field and one registration stage, averaged over high-magnification sections 18–28, 29–38 and 39–49 with equal weight. Higher SSIM indicates closer structural agreement. Lower SAD indicates smaller pixelwise intensity differences. Compare `single` with `final` to isolate the effect of the second contour search.

| Stage | Fit evaluated in Table S1 | Mean SSIM | Mean SAD |
| --- | --- | ---: | ---: |
| `initial` | Initial 3D correlation | 0.08245 | 519,778 |
| `control` | Direct refinement of the initial position | 0.13695 | 492,587 |
| `single` | One contour pass followed by refinement | 0.13520 | 483,819 |
| `mask` | Two contour passes before greyscale fitting | 0.12086 | 502,556 |
| `gray` | Two contour passes and greyscale fitting | 0.14136 | 491,887 |
| `final` | Two passes with fitting and final scale selection | 0.14156 | 491,904 |

TS006 and TS008 have only an `initial` row. Including those positions alongside the 12 final fits gives a descriptive mean SSIM of 0.12897 and a mean SAD of 493,967 across the 14 positions shown in Figure 2.

We used SSIM to choose the final lateral scale. Even at fixed centres and angles, a change of 1% of the nominal scale reduced mean SSIM by about 8% (Figure S3). This sensitivity complicates the use of SSIM as a measure of localisation accuracy.

## Reconstructing the comparisons on the project page

[contour_passes.csv](contour_passes.csv) contains two records per accepted field from the original search and scoring runs. Pair rows by `field`. The `passes` column identifies the first search alone (1) or the first search followed by the finer scale search (2).

- `section_TS014` is the selected zero-based depth. `contour_scale` and `final_scale` are multiples of the nominal lateral ratio (1.1/4). Depth stays fixed during refinement.
- `centre_kappa`, `sectors_passed` and `screening_ncc` describe the selected contour match before refinement. They give the central overlap corrected for chance, the number of passing peripheral sectors out of four and the mean normalised cross-correlation over the 21 screening views.
- The `contour_`, `greyscale_` and `final_` score columns give SSIM and projection SAD before greyscale fitting, after fitting and after the final scale selection. The paired final scores correspond to `single` and `final` in [scores.csv](scores.csv).
- The columns ending in `18_28`, `29_38` and `39_49` give the final scores and counts of fully zero-padded planes for each scoring slab. Those ranges refer to high-magnification sections, inclusive.

The [field comparison](../docs/figures/field-comparison.svg) plots two-pass SSIM minus one-pass SSIM before rounding. The 4.7% gain is the ratio of the two group means minus one. Field 004's share of the net gain divides its SSIM change by the sum of all 12 signed changes.

[scale_sensitivity.csv](scale_sensitivity.csv) contains 11 samples per field from the final scale search. An `offset_pct_nominal` of +1 adds 0.01 to the fitted scale factor while holding the centre and angle fixed. For example, TS004 moves from 1.0368 to 1.0468 times nominal. In the [scale plot](../docs/figures/scale-sensitivity.svg), each thin line divides a field's SSIM by its value at zero offset. The dark line divides the group mean at each offset by the group mean at zero. Both are shown as percentages.

## How well did the tilt images constrain depth?

[tilt_by_angle.csv](tilt_by_angle.csv) contains one row per field and reserved angle. Each row compares the fitted position and six displacements with the same measured image. The near-zero column on the project page uses the 12 rows at +0.98°. The full comparison uses all 240 rows, giving each angle and each field equal weight. Average the four x and y shifts for the lateral result and the two z shifts for the axial result.

[tilt_checks.csv](tilt_checks.csv) gives the mean normalised cross-correlation over 20 tilt views withheld from candidate screening. We shifted each fit by 8 nm (two TS014 voxels) in either direction along each axis, holding all other parameters fixed. Eleven of 12 fits gave higher correlations than all four lateral shifts. Only five exceeded both axial shifts. Near zero tilt, movement along the beam barely changes where a feature appears on the detector. The tilt images also contributed to the reconstruction, so this comparison cannot establish absolute localisation error.

## Using the transformations

[G04_L15_display_transforms_zyx.csv](G04_L15_display_transforms_zyx.csv) gives the 14 positions in Figure 2 and two estimates of the TS014 position in the low-magnification survey TS016 (Section S4).

| Status | Rows | Interpretation |
| --- | ---: | --- |
| `automatic` | 12 | Accepted high-magnification fields mapped into TS014 |
| `auxiliary_initial_position` | 2 | Initial positions of TS006 and TS008 in TS014 |
| `broad_39` | 1 | TS014 mapped into TS016 using 39 planes |
| `central_17` | 1 | Alternative TS014 to TS016 fit using 17 central planes |

The centre columns give **x, y, z** in zero-based reference voxels. The matrix uses **z, y, x** order. Read `T00` through `T33` row by row into a 4 × 4 matrix. For each source voxel, multiply its column vector by the matrix, `T @ [z, y, x, 1]`, to obtain the sampling position in the reference volume. Positive in-plane angles are clockwise with y increasing downwards. For high-to-medium fits, divide `xy_ratio` by the nominal voxel ratio of 1.1/4 = 0.275 to obtain the relative lateral scale.

From the repository root, run `python results/summary.py` to reproduce the stage means and displacement counts from the published tables. To recalculate image similarity from the float32 volumes, follow the [scoring instructions](../evaluation/README.md).
