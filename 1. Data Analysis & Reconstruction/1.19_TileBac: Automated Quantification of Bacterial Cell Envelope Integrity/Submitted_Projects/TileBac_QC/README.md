# TileBac-QC
**Giti Ghazi-Soltani | ML for Microscopy Hackathon 3 | Challenge 1.19**

## Purpose
This notebook screens the annotated cell envelope of *Pantoea* sp. YR343 for sustained weak contrast in ultralow-dose cryo-EM images. It uses the supplied inner and outer contours. It does not train or run a segmentation model. It identifies locations for expert review and cannot establish physical membrane rupture.

## Run the submitted analysis
1. Extract this ZIP, then open TileBac_QC.ipynb in Google Colab or Jupyter.
2. Leave REBUILD set to False and run all cells. The image-processing blocks are skipped. The notebook reads 12 embedded CSV tables, checks the region identifiers and reproduces the summaries, displacement plot and bootstrap intervals. Only NumPy, pandas, Matplotlib and IPython are required for this mode.
3. For raw-image processing, start a fresh Colab runtime, install the packages listed in requirements.txt if missing, set REBUILD to True and run all cells. Use an empty working directory because the notebook writes TileBac CSV and PNG outputs. It downloads public training tiles from Hugging Face and requires internet. The dataset is not pinned to a revision. Changes upstream can affect results.

The author ran the original workflow on Colab. The cleaned notebook was tested in snapshot mode. The full remote image route has not been independently rerun.

## Method and interpretation
From 272 training tiles, 93 provided 100 cells with a single inner polygon inside a single outer polygon at least 30 px from the tile edge. At 400 locations per outer contour, the analysis averages five parallel traces, smooths them and compares the central intensity with flanking intensities. Weak sites have non-positive contrast at four or more of five offsets from −4 to 0 px. Length is the number of consecutive sites multiplied by the outer contour sampling interval, including runs across the contour origin.

At 25 px the screen flagged 44 regions in 27 cells. Weak signals in both membranes coincided for at least 25 consecutive px in two regions. See images 121 and 134 in figures/TileBac_joint_signal_loss.png. Image 121 contains more than one cell. The relevant outer annotation is 274.

The exploratory recovery check searches 16 offsets outside the initial range. A qualifying shift requires positive mean contrast, at least 75% positive sites and at least 10 px clearance from the annotated inner contour at every site. The control draws 1,000 random groups of weak sites per region within the same cell, matching the site count. It tests spatial grouping. It cannot estimate a biological false-positive rate.

For cells with aspect ratio ≥1.25, polar zones comprise the outer fifth at each end of the principal axis. The analysis assigns regions by majority and sums lengths by individual site. Curvature comes from smoothed annotation geometry. Bootstrap intervals use 20,000 whole-tile draws with replacement and seed 42. One spatial ratio draw lacked polar events and was omitted. Multiple tiles may share a parent montage. These comparisons are exploratory and use training data.

## Files
- data/ contains the 12 CSV exports from the analysed Colab run. Results and shift_analysis differ by two best-shift columns.
- Join regions by Image ID, OM ID and Region. Select a smoothing scale for curvature. OM annotation ID in the shift table corresponds to OM ID.
- figures/ contains the paired membrane review panel and two annotated examples for image 244. All distances are in pixels.
- The notebook embeds the same tables for standalone use. The report and narrated video are separate submission items.

## AI-assisted development
ChatGPT (OpenAI) helped design the workflow, generated and debugged Python code and performed statistical analyses.

## Sources
- [TileBac training data and COCO annotations](https://huggingface.co/datasets/LynnMass/tilebac-ULDM-benchmark-dataset), 2048p training split. Original images and annotations come from the challenge dataset.
- [Associated TileBac preprint](https://doi.org/10.64898/2026.06.08.731030)
- Python packages are listed in requirements.txt. No pretrained model weights are included.
