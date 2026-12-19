# Exploring candidate positions in TS014

We first placed boxes by hand on the medium-magnification survey. A contour that matched in a thick projection could lose its apparent alignment in a thinner slice. We therefore designed the algorithm to check nearby structures and adjacent sections before refining each fit. The automated search used no manually labelled correspondences.

You can repeat this comparison for all 14 fields. The viewer starts from 3D correlation estimates on the previews. See the [registration results](../results/) for the published fits and scores.

## Run locally

[Download the ZIP](https://github.com/ta1krelax/CryoET-Multiscale-Registration/archive/refs/heads/main.zip) and extract it, or clone the repository. Keep the entire `viewer` folder together. Double-click **`viewer/index.html`** to open it in a browser with built-in `DecompressionStream` support. The viewer runs offline. Choose **中文** to switch to Chinese.

The previews occupy 408 MB on disk. The browser loads the selected field and the required TS014 slices on demand, about 30 MB for the first view. If your browser blocks local scripts, run `python -m http.server 8000 --bind 127.0.0.1` from the repository root and open [the local viewer](http://127.0.0.1:8000/viewer/).

## Follow a landmark in field 002

1. Select **002**. Click or drag on the TS014 map to position the box. The centre panel enlarges the boxed region. Select **All fields** to see the other proposed locations.
2. Set **Slab** to **~28 nm**. Find the dark patch near the bottom of both close-ups and the small circle above it to the left. Click a landmark on the right, then its counterpart in the centre. Scroll to zoom both images. Drag the centre image or use the arrow keys to adjust the match.
3. Vary **Mid Z**. Reduce the slab to **~12 nm** or **Single slice** and check whether both features remain aligned. With **Link depths** enabled, each step in **High Z** advances the medium coordinate by 0.275. Adjust **Angle** and try **Red / cyan**, **Blend** or **Blink** to inspect the remaining displacement.
4. Click **Save** to record each candidate. You can keep several positions for one field. **Export** includes the transform for each saved record and omits unsaved drafts. Choose JSON for a backup or CSV for analysis. Open **Records** to restore a candidate or import a JSON backup.

Annotations stay in the current browser. Export them before clearing storage, moving the folder or switching devices. Press **?** for the complete guide.

## Comparing a manual position with the published fit

The viewer fixes the voxel ratio at 1.1/4 = 0.275. The algorithm varies lateral scale and fits the original float32 data. For TS004 the viewer suggests section 26. The first contour search selected section 20 and the finer search selected section 27. [Figures S1 and S2](../docs/Supplementary_Information.pdf) show why the scale affected the depth estimate.

Asterisks mark weak hints for TS006 and TS008. We used the other 12 fields to relate microscope image shifts to positions in TS014 and narrow the search for these two fields. Both remain auxiliary markers in Figure 2.

## Data and coordinates

The viewer includes every slice of the G04_L15 IsoNet `corrected_iter30` high- and medium-magnification volumes.

| Volume | Dimensions in X × Y × Z | Voxel size |
| --- | --- | --- |
| 14 high fields, TS001–TS013 and TS015 | 552 × 552 × 68 | 1.1 nm |
| Medium reference TS014 | 1122 × 1122 × 150 | 4 nm |

Each high-magnification field spans 607.2 nm, or 151.8 pixels in TS014. The manual transform allows translation and in-plane rotation. Coordinates start at zero with x increasing to the right, y downwards and positive angles clockwise. The exported `T_zyx` matrix maps a high-grid column vector `[z, y, x, 1]` to TS014. Its depth offset is `mid_z − 0.275 × high_z`. When comparing a CSV export with the [published matrix table](../results/G04_L15_display_transforms_zyx.csv), use `high_center_z_in_mid` for the depth of the field centre. The `z_mid` column gives the depth of the selected slice.

For display, we mapped float32 intensities to `clip(round((value + 2) × 64), 0, 255)` and compressed the resulting 8-bit previews losslessly. The voxel grid and slice count are unchanged. Thumbnails average high-magnification slices 29–39. Each panel adjusts contrast independently. Use the [original float32 volumes for scoring](../evaluation/README.md).

N. Juraschko and T. Starborg released the G04_L15 [high](https://doi.org/10.5281/zenodo.24986409) and [medium](https://doi.org/10.5281/zenodo.24981332) reconstructions on Zenodo in 2026 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Optional checks and regeneration

With Python and NumPy installed, run these commands from the repository root. The first checks all 29 decoded preview chunks against their SHA-256 digests. The second regenerates those data chunks in a new directory from the extracted high and medium MRC files, retaining the original filenames.

```sh
python viewer/previews.py
python viewer/previews.py --mrc-root /path/to/extracted/data --output /path/to/new-preview-data
```

The viewer stores the high volumes individually and TS014 in ten-slice chunks. Each chunk encodes byte differences along Z and Y, then uses zlib compression and base64 so that local files can load on demand.
