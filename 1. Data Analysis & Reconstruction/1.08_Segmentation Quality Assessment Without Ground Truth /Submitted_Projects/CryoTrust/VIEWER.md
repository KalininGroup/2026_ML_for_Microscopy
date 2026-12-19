# CryoTrust review viewer

Discovery in Focus · Challenge 1.8 · Dataset 3

Use this local viewer to compare four candidate masks against one SEM image, inspect disagreements and record a human decision. Each letter follows the original mask in `data.csv`, even when the ranking changes.

## Reviewing 16-bit images

The amber note flags every 16-bit SEM for a manual check. Compare visible boundaries and vacuum against the original image. When Boundary Blend and Chelsea 50/40/10 have different unique leaders, inspect both masks. The note stays separate from ties and missing lamellae. It never changes scores, order, priority or saved decisions.

The method comparison counts 16-bit images after filtering. Figures and case reports preserve the caution. Independent review shows it only after the reviewer locks a choice and reveals the rankings. The separate offline evaluation dashboard shows how each component affects the ranking.

## Start from the repository root

For a fresh checkout with extracted TIFFs, use `python3 demo.py`. See the [guided demo](DEMO.md) for setup and a six-step walkthrough. The **Figure** button exports the two visible panels at canvas resolution with vector labels, class colors, crop coordinates, method ID and provenance. A marker follows the displayed cursor. This export omits decisions and notes.

With an existing project environment, run the following command and open [the viewer](http://127.0.0.1:8765/). Use Ctrl+C in the terminal to stop it.

```sh
.venv/bin/python app.py
```

For manual setup, create the environment first. Supply the extracted TIFFs under `dataset3/` using the relative paths in `dataset3/data.csv`. Use `--data /path/to/extracted-dataset3` if the manifest and images are elsewhere.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest
```

## First review in one minute

1. Start on **img_0015**. Under **Combined score** the starter orders the masks B, D, A, C. Click A and then B to compare their overlays. Adjust the opacity slider to check the boundary against the SEM.
2. Switch on **Disagreement** and click **Inspect example**. At row 612, column 917 (zero-based), A marks a crack or hole and B, C and D mark vacuum. One dissenting mask out of four gives **25% pixel disagreement**. The image-wide mean is about 0.33%.
3. Hover over any panel to compare labels at the same coordinates. Scroll to zoom, drag to pan and double-click to reset. The zoom controls also reset when you click the magnification value.
4. Select **A–D** or **Defer** under **Review decision**. Add an optional note and click **Save review**. Clicking a thumbnail alone only changes the overlay.
5. In saved mode, click **First case** to clear the filters and open the highest-priority case. The starter combined queue begins with **img_0023**, a tie between A and B. Switch to **Boundary contrast** to see A lead alone. On **img_0014**, a 16-bit case, the leading letter changes from D to B.

## Inspect individual crack and hole disagreements

Open **Mask profiles → Cracks & holes**. Pink highlights one connected region where one to three masks assign class 3. This includes disagreements along the edge of a shared opening. Pixels where all four masks agree stay outside the region. The viewer keeps diagonal neighbors together, retains single pixels, and orders regions by decreasing area, then by the first pixel in row order. No region panel appears when there is no dispute.

1. Use the arrows or dropdown to visit each region, even when several occupy the same columns. For example, `img_0096` has 29 regions in two column bands. **Next split** still visits one point per band.
2. **Center** fits the region and marks a member nearest the box center. **Top** and **Bottom** select the leftmost disputed pixel in the first and last rows. **Run start** and **Run end** select the ends of the longest contiguous horizontal run. Ties use the first run in row order. Use **View on SEM** to scroll back to the main comparison. The initial overlay uses the first matching A–D letter at the probe.
3. Check the same point against the SEM and all masks. The area counts disputed pixels. The box gives width × height, and coordinate ranges are zero-based and inclusive. A–D counts show how many pixels inside this region each mask labels as class 3. These numbers describe disagreement. They cannot establish the presence, width or severity of a physical crack.
4. **Region CSV** exports one row per dispute with the image and experiment IDs, area, bounds, frame contact, probe coordinates, run length and A–D counts. Navigation leaves scores, saved points and decisions unchanged.

With extracted Dataset 3 TIFFs and the browser dependencies below, run `python check_defect_regions.py` in the development checkout. It checks defect regions and probes against SciPy, then compares vacuum measurements, disputed column counts and the first split across A–D with an independent calculation from the original images and candidate masks. No reference key is needed.

## Compare coating and defect labels by column

Under **Mask profiles**, choose **GIS coating** (class 1), **Cracks & holes** (class 3) or **Vacuum** (class 4). Each track shows how many pixels in each source column have the selected label. All four tracks share the same vertical scale. Changing the class or image recalculates that scale.

1. Move the column slider with the mouse or arrow keys. The right edge shows the exact count for each mask. Locking a pixel in the main viewer also sets the column.
2. Click a colored part of a track to inspect a labeled pixel in the SEM. Keyboard users can focus a track and press Enter at the selected column. The viewer picks the lower median row among the matching pixels, so a gap between separate segments cannot become the target.
3. **Next split** moves through adjacent groups of columns with disputed pixels. A pixel is disputed for the selected class when one, two or three masks mark that class. Each stop uses the first disputed row in the middle column of a group. The highlighted mask is the first matching letter in A–D order. Inspect the other overlays at the same location.
4. **Column CSV** exports the selected class across the full image, including zero-count columns, the experiment ID and disputed pixel counts. **Case report** includes the current column reading. These describe full source columns even when the image is zoomed.

A vertical count can include disconnected segments. Orientation, clipping and visibility affect it. Treat it as a mask measurement in pixels. It cannot establish physical film thickness, confirm a crack or determine whether a candidate is correct. Empty tracks mean that no pixels with that label occur in that mask. These controls never change candidate scores or saved decisions.

## Compare vacuum consistency

Open **Mask profiles → Vacuum** on `img_0015`. Purple marks pixels all four masks label as vacuum. Amber marks pixels this mask labels as vacuum where at least one other mask disagrees. Compare the same location across A–D before drawing conclusions about a boundary.

1. Choose **Next split** to zoom all four previews to the same disputed pixel. The arrows visit one point per contiguous band of disputed columns. Select a preview to inspect that mask at the marked point on the main SEM. **Full image** restores the overview.
2. Each card summarizes **all** vacuum pixels in that mask, even while zoomed. Lower population standard deviation (SD) means more uniform intensity. A small or misplaced region can also be uniform. **No vacuum** means no labeled pixels and no measurement. An SD of zero means the selected intensities are identical after scaling.
3. **Vacuum CSV** saves one row per mask. **Column CSV** counts each disputed pixel once in its column. The same pixel can be amber in several masks, so adding the four card counts would double-count some disagreements. **Case report** includes the measurements when Vacuum is selected.

The viewer uses the original TIFF before preview conversion. It subtracts the whole-image 1st percentile, divides by the 99th minus 1st percentile with a minimum divisor of 1, then clips to 0–1. The mean and SD use this shared scale across A–D. The research trial uses negative SD for scoring. The viewer displays ordinary SD for inspection and leaves the ranking unchanged.

## Inspect structural diagnostics

In the ranked viewer, open **Mask evidence → Structural diagnostics**. Try `img_0023`. For lamella, C has a mean Dice of 0.841 against A, B and D. Those three average 0.960 among themselves. This triggers a flag for C. Inspect the overlay before drawing a conclusion. Three masks can share the same error.

These full-image measurements adapt [Chelsea Zhao’s structural trial](https://github.com/rulangyuezhao-cmd/microscopy-hackathon-3-1.8/blob/19c85b6/experiments/visible_damage/structural_trial.py). They are independent of the active ranking method and zoom. They never enter scores, ties, priority queues or independent review.

| Measurement | How to read it |
| --- | --- |
| Lamella and GIS Dice | Each class needs at least three masks containing it. **Own** averages the three pairs involving this mask. **Peers** averages the three pairs excluding it. For lamella, flag when peers ≥ 0.95 and peers − own ≥ 0.05. For GIS, use ≥ 0.85 and ≥ 0.10. Tests use unrounded values. |
| Film span and thin columns | Follow each column down to its last lamella or defect pixel. Skip columns with no such pixel or with that pixel on the bottom border. Count consecutive GIS pixels immediately below. Within the first and last attached film columns, count eligible columns and those with less than 0.25 µm of coating, including gaps. |
| Exposed lamella and edge defects | Within the span, count lamella columns facing vacuum and columns ending in a defect separately. A supported edge defect faces vacuum or touches positive film below 0.25 µm. The supported share (`gis`) divides supported columns by defect edge columns. Interior holes count toward total defect area. They are excluded from edge contact. |
| Defect area | All class 3 pixels × horizontal × vertical spacing. TIFF ImageDescription supplies x and y in metres. The CSV uses µm per pixel and µm² for area. Invalid or missing calibration leaves physical measurements and support blank. |
| Signed SEM contrast | At horizontal and vertical lamella–defect transitions, subtract the average absolute jump on either side from the absolute jump at the boundary. Average across transitions with both neighbours, using the same native-image scaling as vacuum consistency. Positive values indicate stronger local contrast. |

**Structural CSV** exports four rows in A–D order. **Case report** includes the table. A dash or empty CSV field indicates an unavailable measurement, including a share without edge columns or contrast without samples. Zero is a measured value. The flags and contact criteria are review cues. They cannot establish physical damage or mask correctness.

To export every case from the extracted blind data, choose a new output filename. This reads the manifest and TIFFs without loading rankings or the answer key.

```sh
python structural_diagnostics.py dataset3 structure.csv
```

## Compare ranking methods

Open **Methods** with a saved run. The full starter pair supports Combined score, Boundary contrast, Peer Dice, Edge support, Shape and Starter score. With an older pair, the viewer offers only methods with complete columns. Local preview offers Combined score and Boundary contrast for one image at a time.

1. Choose a reference method and a comparison. Filter by acquisition batch, bit depth and whether any candidate marks a crack or hole. The totals separate matching unique leaders, different unique leaders and shared first places. Combined and Boundary contrast share first within `1e-12` of the highest score, even when the displayed gap is positive. Cases with no lamella in any candidate go to manual review.
2. Select a cell in **Leader pairs** to list one pair of unique winners. Choose **Inspect** to open the image under the comparison method. Use the per-image leader buttons to switch methods without changing the image. Use **Viewer** or Escape to return without opening a new case.
3. Choose **Export comparison** for the filtered rows and **Download run manifest** for the full method definitions and input hashes. A small nonzero gap may reflect rounding. Check the original values before drawing conclusions. Agreement alone cannot tell you which mask is correct.

See the [algorithm integration guide](INTEGRATION.md) to add rankings and features, verify TIFFs or freeze a reproducible snapshot.

## Compare two masks on the same crop

1. Open **Compare**. Pick the left and right mask above each panel. Choosing the opposite panel’s letter swaps the masks. A thumbnail changes the right panel. Both panels use the same zoom, pan, pixel and opacity. Switching scoring methods keeps the current pair and updates the ranks.
2. Enable **Differences only** to remove the mask color where both labels agree. The count includes every pixel with unequal class IDs in the full image. It stays constant as you zoom. Enable **Edges** to show pixels that differ from an immediate horizontal or vertical neighbor. The two controls can be combined.
3. Try **img_0085 → Compare lower boundary**. This opens B and D at 2× around row 758, column 764. B marks background there, while A, C and D mark lamella. Inspect the grayscale detail before making a decision. This shortcut changes the view only.
4. Read **Mask evidence** below the images. Each row belongs to its original slot. Blue marks the active overlay and tan marks the left reference. Peer Dice, contrast, coating coverage and continuity use a 0–1 bar scale. Pixel counts and connected pieces use whole-image measurements. A dash means unavailable or undefined. See [the feature calculations](quality.py).

## Locate and record a disagreement

**Inspect → Disagreement** colors non-unanimous pixels by the fraction of the four masks outside the most common class. Orange marks 25%, red 50% and purple 75%. A 50% pixel can have two labels tied 2–2 or three labels split 2–1–1. Unanimous pixels retain the SEM grayscale. The legend shows whole-image counts at each level.

For **img_0015**, compare three different quantities from the released images.

| Quantity | Result | Interpretation |
| --- | ---: | --- |
| A vs B | 7,485 pixels | Pixels where A and B disagree, irrespective of C and D |
| At least one split among A–D | 17,636 pixels (1.12%) | Fraction of the complete image with any dissent |
| Mean disagreement | 0.33% | Mean of the per-pixel disagreement values including zeros |

Use **Next split region** to cycle through an 8 × 8 grid, starting with the cell with the most total dissent. Within each cell the viewer jumps to the first pixel with the largest split. It skips unanimous cells. This shortcut helps navigation and does not affect the ranking.

Enter a zero-based row and column and choose **Go**, or click a large image to lock the pointer. Click again to unlock. **Attach pixel to review** adds one location to the current decision. Choose a mask or **Defer**, then save. The coordinate button restores the saved point. To remove it, click × and save again. The review CSV adds `row`, `column`, `pixel_disagreement` (0–0.75) and `pixel_labels`. Older saved decisions remain readable.

## Export a case report

Choose **Case report** to download the displayed crop as a standalone HTML page with six embedded PNGs, the legend, visible ranking, measurements, run ID and saved decision. The report records zero-based inclusive crop bounds and the displayed cursor separately from any saved review location. It omits free-text notes and unsaved decisions. The exported images are display copies. Open the report offline or use the browser print dialog to save as PDF.

## Which results am I seeing?

| Display | Source and behavior |
| --- | --- |
| Prepared run | `demo.py` or `app.py --prepare` builds the six methods from the extracted TIFFs. A plain `app.py` does this automatically when the legacy saved pair is absent. |
| Local preview | With `--preview`, the server computes [starter scores](quality.py) for the open image only. The browser follows manifest order. |
| Saved run | The server reads the extended `ranking.csv` and `priority.csv` from `outputs/viewer-run/` or an explicit `--run` directory. The combined order and scores come from those files. |
| Reordered from saved evidence | The viewer derives a separate queue for each available evidence column. |
| Imported run | A validated bundle adds methods or measurements keyed by image and original A–D slot. |

The queue puts cases where every mask lacks lamella first, then smaller top-two gaps, then higher mean disagreement. A tie keeps all leaders marked. A score gap measures separation within one method. Neither a gap nor a vote count estimates the probability that a mask is correct. Four masks can agree and still be wrong.

Expand **How to read these scores** to check the selected mask’s peer Dice, boundary contrast and pixel counts. The 16-bit display uses percentile scaling on a copy. Scores use the original source data. The disagreement layer uses [pixel votes](review.py) and the viewer never needs the answer key.

## Load a different run

Keep the two CSVs from one execution together. To generate them with [quality.py](quality.py), point the first argument at a directory containing the matching `data.csv` and original `data.zip`. Choose a new output directory. Skip the generation step if a teammate supplied both files.

```sh
.venv/bin/python quality.py /path/to/archive-directory outputs/trial-01
.venv/bin/python app.py --run outputs/trial-01
```

The baseline CSVs produced by `dataset3.py` use a different format. If validation fails, check the case IDs, slots, ranks, gap, batch, bit depth and mask counts. Use the same image release as the saved run. The run ID fingerprints the manifest and saved inputs. The experiment manifest adds source and environment fingerprints. Use `--verify-images` to include a separate decoded-pixel hash and record the Git revision with your handoff.

## Keep predictions and decisions separate

- **Export CSV** downloads the four ranked rows for the current image and method. Use `method_score` for the displayed ranking. The `score` column always contains the original combined score.
- **Export reviews** downloads saved decisions for this run across all methods. Each record includes image ID, method, run ID, choice, note and UTC timestamp. Saving again replaces that image’s decision for the same method.
- Reviews stay in this browser profile at this local address. Export before switching browsers, hosts, ports or runs, or clearing site data. The viewer does not synchronize with teammates. Keep private notes outside the repository.
- The server listens only on this computer. To share the demo, use a screenshot or recording, or give collaborators the code and setup instructions.

Images and labels adapted from [Berger and Darrow, Dataset 3 v1](https://zenodo.org/records/24786597) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Display changes include grayscale scaling, PNG conversion, class colors, crop, zoom and overlays.

## Run the pull request checks locally

The CryoTrust checks workflow in the development repository runs on pull requests targeting `develop` or `main` and pushes to either branch. It skips the released dataset and generates a small 16-bit TIFF, four masks and a fresh ranking in a temporary directory.

Use a separate environment to reproduce the checks from the repository root. The browser test starts its own local server on an available port and closes it afterward.

```sh
python3.14 -m venv .venv-ci
.venv-ci/bin/python -m pip install -r requirements-ci.txt
.venv-ci/bin/python -m unittest discover -v
.venv-ci/bin/python -m playwright install --only-shell chromium
.venv-ci/bin/python -m unittest -v viewer_smoke
```

On Linux, add `--with-deps` to the browser installation command if system libraries are missing. The smoke tests cover mask selection, a tied ranking, method-specific scores, edge and difference overlays, pixel attachment, a deferred review after reload, CSV downloads, method comparisons, an imported signed score and measurement, and the offline case report. Use the real-image walkthrough above for scientific review.
