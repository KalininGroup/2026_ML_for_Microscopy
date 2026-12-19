# Multiscale Registration of Cryo-Electron Tomograms

Qingsong Jiang, Chunying Wang, Shimao Deng and Yanhao Ren<br>
2026 Hackathon Microscopy

[Project video](https://github.com/ta1krelax/cryoet-multiscale-registration/blob/802d4b9eed18252e878f745c12765394aedb020c/docs/Project_Video.mp4) · [Summary](docs/Project_Summary.pdf) · [Full report](docs/Full_Report.pdf) · [Supplementary information](docs/Supplementary_Information.pdf)

## Where do these 14 close-ups belong?

Look at the short row of dark particles near the top of the right-hand image. Can you find it in the survey on the left?

<table>
  <thead>
    <tr>
      <th width="50%">Low magnification · TS016 · 14.06 µm across</th>
      <th width="50%">Medium magnification · TS014 · 4.49 µm across</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="docs/figures/challenge/TS016.png" alt="Survey of the frozen specimen with a short row of dark particles just below the centre"></td>
      <td><img src="docs/figures/challenge/TS014.png" alt="The same row near the upper edge of the medium-magnification image, with a larger particle at its right end"></td>
    </tr>
  </tbody>
</table>

Just below the centre of the survey, the same row slopes gently upwards to the right and ends in a large particle. It spans about **1.1 µm**, nearly twice the width of a high-magnification image.

The 14 close-ups below were recorded separately. Each covers roughly **152 × 152 pixels** in TS014. Try placing TS010 using the curve on its left edge. Several membranes in TS014 follow much the same arc.

<table>
  <tbody>
    <tr>
      <td width="25%" align="center"><strong>TS001</strong><br><img src="docs/figures/challenge/TS001.jpg" alt="A dark curved outline in the upper left"></td>
      <td width="25%" align="center"><strong>TS002</strong><br><img src="docs/figures/challenge/TS002.jpg" alt="A small circle above a dark patch in the lower half"></td>
      <td width="25%" align="center"><strong>TS003</strong><br><img src="docs/figures/challenge/TS003.jpg" alt="Oblique edges near the upper right"></td>
      <td width="25%" align="center"><strong>TS004</strong><br><img src="docs/figures/challenge/TS004.jpg" alt="A ring at the lower right and curved lines at the lower left"></td>
    </tr>
    <tr>
      <td width="25%" align="center"><strong>TS005</strong><br><img src="docs/figures/challenge/TS005.jpg" alt="Faint outlines scattered across the field"></td>
      <td width="25%" align="center"><strong>TS006</strong><br><img src="docs/figures/challenge/TS006.jpg" alt="A faint rounded patch near the bottom"></td>
      <td width="25%" align="center"><strong>TS007</strong><br><img src="docs/figures/challenge/TS007.jpg" alt="Fine grain with few distinct edges"></td>
      <td width="25%" align="center"><strong>TS008</strong><br><img src="docs/figures/challenge/TS008.jpg" alt="Thin dark specks against a grainy background"></td>
    </tr>
    <tr>
      <td width="25%" align="center"><strong>TS009</strong><br><img src="docs/figures/challenge/TS009.jpg" alt="A small loop below the centre"></td>
      <td width="25%" align="center"><strong>TS010</strong><br><img src="docs/figures/challenge/TS010.jpg" alt="A broad curve at the left and a smaller ring near the bottom"></td>
      <td width="25%" align="center"><strong>TS011</strong><br><img src="docs/figures/challenge/TS011.jpg" alt="An arc on the left and parallel lines near the centre"></td>
      <td width="25%" align="center"><strong>TS012</strong><br><img src="docs/figures/challenge/TS012.jpg" alt="Several small round outlines"></td>
    </tr>
    <tr>
      <td width="25%" align="center"><strong>TS013</strong><br><img src="docs/figures/challenge/TS013.jpg" alt="Diagonal outlines crossing the field"></td>
      <td width="25%" align="center"><strong>TS015</strong><br><img src="docs/figures/challenge/TS015.jpg" alt="A dark diagonal feature near the bottom edge"></td>
      <td colspan="2">Each field is <strong>607 nm</strong> across. The scale bars mark 100 nm. TS014 is the medium-magnification view above.</td>
    </tr>
  </tbody>
</table>

*Mean projections from G04_L15. The survey and medium view cover the depth range of TS014 sections 15–36. The [high-magnification views](docs/Supplementary_Information.pdf) average sections 23–44 of each volume. Contrast is adjusted separately for each image.*

## Challenge 1.6

*From the 2026 Microscopy Hackathon booklet, p. 8.*

> **Multiscale Registration for Electron Tomograms**
>
> Michele Darrow, Mark Basham, Angus Kirkland, Rosalind Franklin Institute
>
> **Challenge**
>
> It is possible to collect tilt series at different magnification levels sequentially as a way to provide low resolution, large field of view context followed by high resolution, narrow field of view data for subsequent sub-tomogram averaging. These tilt series are then reconstructed into multiple volumetric datasets which overlap. Alignment of these multiresolution datasets at both the raw micrograph stage, as well as at the resulting tomographic stages is the aim of this project, alongside the quantification of quality of the output.
>
> **Input**
>
> Electron microscopy images and reconstructed tomograms acquired at different magnifications.
>
> **Expected output**
>
> - Automated registration of multiscale datasets.
> - Aligned 2D images and/or 3D volumes.
> - Quantitative assessment of registration accuracy and reliability.

<details>
<summary>Starter notebook and dataset from the original brief</summary>

> **Starter notebook**
>
> An initial Jupyter notebook has been developed. It has basic functions for inputting image stacks from MRC files, reading the voxel size, and MDOC metadata. The notebook contains a function called 'check_correlations_3d' for checking the correlation. It does this by taking the inverse of the transform provided and applying that to the lower magnification volume. It then sums the central 30 frames of the higher magnification volumes and the transformed lower magnification volume, creating three 2D images of 10 frames, which are then pairwise compared by taking the mean structural similarity. A structural similarity score is given per high magnification volume, as well as an overall average. The ‘align’ function provides the transforms for assessment and is incomplete.
>
> **Dataset**
>
> - 3D cryoET tomograms at 3 different magnifications are provided.
> - There is 1 low mag reconstruction, 1 medium mag reconstruction and 14 high mag reconstructions. The high mag data can be co-registered with the medium mag and the medium mag can be co-registered with the low mag. The priority is co-registration of the high and medium mag data.
> - Each reconstruction has been completed 2x, once with a standard back-projection approach (WARP) and once with an AI-assisted missing-wedge filling reconstruction approach (IsoNet). Feel free to work with either.

The brief describes 30 central frames. The [released scoring code](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3/blob/07daee431579a27525445f765c48aade109fe9da/src/hackathon_alignment/utils.py#L39-L49) groups 32 frames into sets of 11, 10 and 11. We used those groups to [compute SSIM and SAD](evaluation/README.md).

</details>

## How deep is field 004?

In [cryo-electron tomography](https://doi.org/10.1083/jcb.201304193), we combine images taken at different tilt angles to reconstruct a frozen specimen in 3D. The resulting volume is called a tomogram. Our first task was to locate each of the 14 high-magnification tomograms within TS014 and judge how much we could trust each match.

Each close-up spans about **75 nm in depth**, equivalent to just **19 of the 150 sections** in TS014. Once we had located field 004 in the plane, we still had to work out which sections it covered.

The two views on the right show the same patch of a frozen cell, just 28 nm apart in depth. **Which one best matches the close-up on the left?**

<table>
  <thead>
    <tr>
      <th width="33.33%">Field 004</th>
      <th width="33.33%">Section 20</th>
      <th width="33.33%">Section 27</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="docs/figures/field004-high.jpg" alt="High-magnification view of field 004 with a dark ring near the lower right"></td>
      <td><img src="docs/figures/field004-z20.jpg" alt="Projection centred on section 20, where the ring is hard to distinguish"></td>
      <td><img src="docs/figures/field004-z27.jpg" alt="Projection centred on section 27, where the ring is visible again"></td>
    </tr>
  </tbody>
</table>

Follow the curved lines at the lower left and either view looks plausible. The small ring near the lower right is easier to see in section 27. Yet our first contour search picked **section 20**.

## Finding the same place at three magnifications

To trace that ring back to the survey, we first had to locate field 004 in TS014, then place TS014 in TS016. The distance between neighbouring pixels changes at each step.

| Tomogram | Grid (x × y × z) | Voxel size |
| --- | ---: | ---: |
| Each high-magnification field | 552 × 552 × 68 | 1.1 nm |
| TS014, medium magnification | 1,122 × 1,122 × 150 | 4 nm |
| TS016, low magnification | 1,004 × 1,004 × 982 | 14 nm |

To compare the close-ups with TS014, we sampled both on an 8 nm grid. [3D normalised cross-correlation](src/float_search.py) located regions with similar patterns of light and dark. We refined the position and angle on a 4 nm grid. Picking a depth was harder because the same membrane can trace a similar arc through several of the 150 sections in TS014.

## Why we passed over section 27

We ranked the sections by how closely their contours matched the outlines at the centre of the close-up. For each candidate, we held the alignment fixed and checked the features above, below and on either side. At least three of those four regions had to match. We also checked nearby sections and 21 tilt images.

In field 004, the central contours matched better in section 27 than in section 20. Their overlap scores, corrected for chance, were **0.191 and 0.180** respectively. But only two surrounding regions lined up in section 27. Section 20 passed with three.

The mismatch at the edges gave us a reason to revisit the scale. Our starting point was the voxel size ratio, 1.1/4 = 0.275. Enlarging the close-up by 4% leaves the centre fixed but shifts a feature 250 nm away by 10 nm.

The first contour search jumped straight from 1.00× to 1.10× the nominal scale. In a [second pass](src/contours.py), we tested the scales in between at intervals of 0.01×. At **1.04×**, the central overlap score for section 27 rose to **0.272** and all four regions lined up.

[![Contour overlap for field 004 at sections 27 and 20 at nominal scale, then at section 27 with the high-magnification mask enlarged by 4%](docs/figures/field004.png)](docs/Supplementary_Information.pdf)

*Dark pixels mark overlapping contours. Dashed edges mark failed checks. In the middle panel the ring is mostly orange. In the right panel it turns dark as the two outlines coincide.*

<details>
<summary>How a candidate passed the checks</summary>

We averaged high-magnification sections 31–36 to extract the central contours. For each TS014 section we tested a 33 × 33 grid of offsets at 16 scales from 0.50× to 2.00×. The finer search covered the interval between the two highest-ranked distinct scales. Both passes used the [same acceptance criteria](src/contours.py).

| Check | Requirement |
| --- | --- |
| Central contour | Chance-corrected overlap κ ≥ 0.14 |
| Surrounding features | At least 3 of 4 sectors with κ > 0.05 |
| Nearby sections at offsets ±2 and ±4 | κ > 0.06 in at least half the available sections, with at least 2 passing |
| 21 tilt views | Mean normalised correlation ≥ 0.05 and at least 4 views ≥ 0.10 |

Each passing sector and nearby section also had to exceed the 95th percentile of comparisons at displaced positions. [Section S1](docs/Supplementary_Information.pdf) describes the controls. The [paired records](results/contour_passes.csv) give the selected section, scale and screening results for each field.

</details>

The two fits eventually reached almost identical scales, 1.0374× and 1.0368×. Why did they still end up **28 nm apart**? Our [greyscale refinement](src/refine.py) could shift, rotate and resize the image in the plane, but it held depth fixed. By the time refinement began, the two searches had already picked different sections.

## Did the rest of the image agree?

The [challenge scorer](evaluation/README.md) compares three projections spanning high-magnification sections 18–28, 29–38 and 39–49. Each contributes equally. Higher structural similarity (SSIM) means closer agreement in local patterns. A lower sum of absolute differences (SAD) means closer agreement in pixel intensities.

For field 004, **SSIM rose by 54% and SAD fell by 3.9%** from one pass to two. Both measures improved in all three projections, and both fits covered every scored section.

**Twelve of the 14 fields passed the automated checks** without hand-labelled landmarks or a trained registration model. Fields 006 and 008 remained unresolved. We evaluated all four methods on the same 12 fields using the supplied float32 IsoNet reconstructions.

| Method | Field 004 SSIM ↑ | Mean SSIM ↑ | Mean SAD ↓ |
| --- | ---: | ---: | ---: |
| Initial 3D correlation | 0.06607 | 0.08245 | 519,778 |
| Direct refinement of the initial position | 0.13780 | 0.13695 | 492,587 |
| One contour pass, then refinement | 0.09406 | 0.13520 | **483,819** |
| Two contour passes, then refinement | **0.14481** | **0.14156** | 491,904 |

Direct refinement already raised mean SSIM from 0.08245 to 0.13695. One contour pass fell slightly short of that baseline. **Two passes improved mean SSIM by 3.4% over direct refinement and 4.7% over one pass.**

Could fitting the scale to the score explain that gain? **Before we optimised scale for SSIM**, greyscale fitting had already brought the one-pass mean to 0.13484 and the two-pass mean to 0.14136. The last scale adjustment added just 0.00020 to the two-pass mean.

<details>
<summary>Compare the two searches at each stage of refinement</summary>

| Stage | One pass SSIM | Two passes SSIM | One pass SAD | Two passes SAD |
| --- | ---: | ---: | ---: | ---: |
| Contours alone | 0.07729 | 0.12086 | 510,265 | 502,556 |
| After greyscale fitting | 0.13484 | 0.14136 | 482,939 | 491,887 |
| After final scale selection | 0.13520 | 0.14156 | 483,819 | 491,904 |

These are means from [24 search records](results/contour_passes.csv), two per field. The [data guide](results/README.md#reconstructing-the-comparisons-on-the-project-page) explains how to reproduce each comparison. [Table S1](docs/Supplementary_Information.pdf) gives the original stage means.

Including the two unverified starting positions alongside the 12 final fits gives descriptive means of 0.12897 SSIM and 493,967 SAD for all 14 positions on the map.

</details>

## Which fields benefited?

The second pass changed the selected depth in **7 of 12 fields**. SSIM rose in four of those seven and fell in three. In the five fields that stayed at the same depth, the largest absolute change in SSIM was just 0.00021.

[![Paired SSIM and depth for 12 fields. Four improved, six declined and two were unchanged. The largest gain was in field 004 and the largest loss in 005.](docs/figures/field-comparison.svg)](results/contour_passes.csv)

*Across all 12 fields, SSIM rose in four, fell in six and stayed the same in two. The mean change was +0.00636. The median was effectively zero. We calculated differences before rounding.*

Field 004 accounted for **two-thirds of the net gain**. Field 005 went the other way. Its centre moved from section 3 to 8, and SSIM fell from 0.11503 to 0.09831. Across all 12 fields, mean SAD increased by **1.7%**, mainly because of fields 005 and 007.

<details>
<summary>Why did field 007 show better structural agreement but larger intensity differences?</summary>

The centre moved from section 2 to 11. In the first projection, nine of the eleven planes had fallen outside TS014 and were filled with zeros. The second fit brought all eleven into view.

| High-magnification sections | SSIM, one → two passes | SAD, one → two passes |
| --- | ---: | ---: |
| 18–28 | 0.09186 → 0.11404 | 350,226 → 594,973 |
| 29–38 | 0.07634 → 0.11055 | 557,745 → 534,191 |
| 39–49 | 0.08006 → 0.11998 | 571,811 → 566,690 |

Only the first projection had a larger SAD. Both coverage and position changed, so we cannot isolate the effect of replacing zeros with image data. [Figure S8](docs/Supplementary_Information.pdf) shows the corresponding images.

</details>

## How much does the score tell us about position?

We kept every centre and angle fixed and varied only the lateral scale. A change of 1% of the nominal ratio shifts the sampling point at the middle of a field edge by **3.03 nm**. Reducing the fitted scale by that amount lowered mean SSIM by **7.79%**. Increasing it lowered mean SSIM by **8.44%**. The score changed even though every centre stayed put.

[![Scale sensitivity for the 12 fits. At offsets of minus and plus one percent of nominal scale, the mean score retained 92.21% and 91.56% of its fitted value.](docs/figures/scale-sensitivity.svg)](results/scale_sensitivity.csv)

*Each thin line follows one field. The dark line divides the mean SSIM at each offset by the mean at the fitted scales. [Figure S3](docs/Supplementary_Information.pdf) shows the same test.*

That 3.03 nm displacement at the edge amounts to just **0.76 pixels on the TS014 grid**. When the signal-to-noise ratio is low, a drop in SSIM can be hard to interpret. Is the ring in field 004 less distinct, or does it fall on different pixels because of a small shift or a mismatch in scale?

To see whether the recorded images could distinguish nearby positions, we moved each fit by **8 nm** along one axis at a time. We compared the predicted projections with the 20 tilt images withheld from screening. Near zero tilt, moving a feature along the electron beam barely changes its position on the detector.

| Mean normalised correlation across 12 fields | Near zero tilt (+0.98°) | All 20 reserved views |
| --- | ---: | ---: |
| Fitted position | 0.3762 | 0.1696 |
| Shifted sideways (±x, ±y) | 0.1342 | 0.0790 |
| Shifted in depth (±z) | 0.3761 | 0.1510 |

The [table](results/tilt_by_angle.csv) averages the four lateral or two axial shifts. Looking at the 20-view means for each direction separately, [11 of 12 fits](results/tilt_checks.csv) had higher correlation than all four lateral shifts. Only **5 of 12** exceeded both axial shifts. All 41 views contributed to reconstruction, so these checks measure consistency with the recorded images.

## From the close-ups to the survey

[![Map of the fourteen fields in TS014 with field 004 left of centre and field 001 enlarged at right](docs/figures/TS014.png)](docs/Project_Summary.pdf)

*Field 004 lies just left of centre. The orange box marks field 001, shown at both magnifications on the right. Fields 006 and 008 appear only at their estimated starting positions.*

The same uncertainty in depth appeared when we used TS014 as a template to [locate it in TS016](src/medium_low/README.md). Fitting 17 central planes put the centre at section 523.49. Widening the window to 39 planes put it at 504.62. The estimates differed by **5.6 nm laterally** and **264 nm in depth**.

<table>
  <thead>
    <tr>
      <th width="33.33%">TS014</th>
      <th width="33.33%">TS016 · 17 planes</th>
      <th width="33.33%">TS016 · 39 planes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="docs/figures/TS014-reference.jpg" alt="Mean projection of TS014 sections 15–36 with curved outlines on the right"></td>
      <td><img src="docs/figures/TS016-central.jpg" alt="Corresponding region in TS016 after fitting the central 17 planes"></td>
      <td><img src="docs/figures/TS016-broad.jpg" alt="Corresponding region in TS016 after fitting 39 planes, with the curved outlines visible on the right"></td>
    </tr>
  </tbody>
</table>

*The curved outlines on the right of TS014 are easier to follow in the 39-plane fit. These images show TS014 sections 15–36 and the corresponding TS016 regions. The challenge scorer samples a different part of the volume, sections 59–90.*

The 17-plane fit scored higher on those central sections (SSIM **0.476 vs 0.382**). But when we held the lateral alignment fixed and followed fine detail through 37 planes, the average correlation favoured section 505 over section 523 (**0.175 vs 0.090**). We retained [both transforms](results/G04_L15_display_transforms_zyx.csv) because the two tests favoured different depths. [Section S4](docs/Supplementary_Information.pdf) describes the comparison.

## What we learned

The ring in field 004 explains why it pays to check scale **while we can still change the depth**. A 4% adjustment brought all four surrounding regions into agreement at section 27. Across the 12 fields, that second search raised average structural similarity, though the gains came from just four fields.

We can now trace each of those 12 close-ups into the wider survey. The tilt measurements give us more confidence in where those features sit across the cell than in how deep they lie.

**For noisy reconstructions, we recommend against ranking methods by SSIM alone.** We would compute SSIM over the same region of overlap and report how sensitive the score is to small, known pixel shifts and scale changes. Where independent landmarks are available, we would also report lateral and depth errors separately in nanometres.

> **A note from @ta1krelax**
>
> I’m currently working on **4π spherical CT reconstruction**. In the paper, I plan to discuss how to distinguish small alignment errors from genuine differences in reconstruction quality. You’re welcome to [follow my work on GitHub](https://github.com/ta1krelax).

---

## Explore the data

<details>
<summary>Open the offline viewer</summary>

[Download the repository ZIP](https://github.com/ta1krelax/CryoET-Multiscale-Registration/archive/refs/heads/main.zip), extract it and open `viewer/index.html`. Keep the `viewer` folder together. The [viewer](viewer/README.md) runs offline in browsers with `DecompressionStream` support.

[![Offline viewer showing TS014, a crop of the selected region and high-magnification field 002](docs/figures/viewer.png)](viewer/README.md)

In **field 002**, follow the small circle above the dark patch as you change **Mid Z**. **Blink** alternates between the two views. The viewer starts from initial estimates on 8-bit previews and keeps the scale fixed. The [published fits](results/README.md) use the original float32 volumes and allow scale to vary.

完整解压 ZIP 后打开 `viewer/index.html`，点击右上角「中文」切换语言。标注保存在当前浏览器中，可导出 JSON 或 CSV。

</details>

<details>
<summary>Reproduce the scores and registration</summary>

For a lightweight checkout without the preview volumes, run the following commands. Skip this step if you already extracted the ZIP.

```sh
git clone --depth=1 --filter=blob:none --sparse https://github.com/ta1krelax/CryoET-Multiscale-Registration.git
cd CryoET-Multiscale-Registration
git sparse-checkout set src evaluation results
```

From the repository root, use the Python standard library to check the stored matrices and reproduce the stage means and displacement counts.

```sh
python evaluation/replay.py --check
python results/summary.py
```

- [Recompute SSIM and SAD from the original images](evaluation/README.md)
- [Run the high-to-medium registration](src/README.md)
- [Repeat the medium-to-low fit with both depth windows](src/medium_low/README.md)
- [Interpret the matrices, scores and tilt checks](results/README.md)
- [Verify or regenerate the viewer previews](viewer/README.md#optional-checks-and-regeneration)

</details>

<details>
<summary>Data, credits and downloads</summary>

N. Juraschko and T. Starborg of the Rosalind Franklin Institute released VC001 G04_L15 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zenodo hosts the [high](https://doi.org/10.5281/zenodo.24986409), [medium](https://doi.org/10.5281/zenodo.24981332) and [low](https://doi.org/10.5281/zenodo.24980867) magnification data and the [Warp tilt data](https://doi.org/10.5281/zenodo.24967910). We generated the 8-bit previews, projections, annotations and transformations from the supplied data.

Our approach drew on [multiscale X-ray tomography](https://doi.org/10.1038/s41598-025-20372-4). We evaluated the fits with the Rosalind Franklin Institute’s [Challenge 1.6 scorer](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3/tree/07daee431579a27525445f765c48aade109fe9da).

The team designed the registration method, wrote the initial code and inspected candidate regions. OpenAI Codex assisted with implementation, experiments, analysis, figures and writing.

[Download the video (MP4, 74 MB)](https://raw.githubusercontent.com/ta1krelax/CryoET-Multiscale-Registration/main/docs/Project_Video.mp4)

</details>
