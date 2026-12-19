# Figure bank — round 2 (challenge 3.19, TrustSEM)

All figures are built by `../figuras_ronda2.py` (and `../confusion_ronda2.py` for the `fig_confusion_*` ones) from `data/processed_data.zip` (crops of 1024x1024 px), the predictions already in `benchmark/results/externo_B_baja|alta/filas.csv` and `data/kv_examples/`. No model was run and no evaluation was repeated. PNG at 300 dpi (8-bit greyscale, except the four `fig_confusion_*` files, which are 256-colour because of the blue mask outline; their white and black marks stay distinct in greyscale), and a PDF of each figure. Width 7.1 in (full width of an A4 page). All figures are grey-only, so they stay distinguishable in grayscale. No scale bar: the pixel size is not in the data files we were given, so we did not invent one.

**Data credit (put it in every caption):** HCCI SEM dataset v1, Bachmann, Stiefel, Müller and Mücklich, Zenodo 10.5281/zenodo.21931379, CC BY 4.0. Expert masks are approximate. Images shown are derived crops of that dataset.

## Figures for the PDF (two-column or full-width)

| File | What it is | Regions | Made from |
|---|---|---|---|
| `fig_regions_AsCast_bse_low_high_mask` | BSE low dwell, BSE high dwell, and BSE high dwell with the expert-mask outline; 4 rows | AsCast (4 regions) | `processed/images/<region>__bse_low\|bse_high.npy`, `processed/labels/<region>.npy` |
| `fig_regions_Q980_0h_WC_bse_low_high_mask` | same | Q980_0h_WC (4 regions) | same |
| `fig_regions_Q980_9h_AC_bse_low_high_mask` | same | Q980_9h_AC (4 regions) | same |
| `fig_examples_hits_misses_dwell` | 8 representative regions, each as a BSE low / BSE high pair with outline. Rows: close to truth, large error, high dwell reduced the error most, high dwell increased it most. True fraction, cheap and expensive predictions and errors written above each pair | Q980_0h_WC_Detail_Nital, Q980_0h_WC_Detail_Vilella, AsCast_Detail_Nital, Q980_9h_AC_Detail_Vilella, Q980_9h_AC_Overview_Vilella, Q980_9h_AC_Overview_Nital, AsCast_Overview_Nital, AsCast_Overview_Vilella | processed crops + `externo_B_baja/filas.csv`, `externo_B_alta/filas.csv`; numbers in `../tablas/table_representative_examples.csv` |
| `fig_kv_overview_5_10_20kV` | BSE at 5, 10 and 20 kV of the same field, and the expert mask; a square marks the zoom window | AsCast, Q980_0h_WC, Q980_9h_AC (one field each) | `data/kv_examples/<specimen>_BSE_<kV>kV.png`, `<specimen>_expert_mask.png`, `INDEX.csv` |
| `fig_kv_zoom_edges_5_10_20kV` | 256x256 px window on a carbide edge at 5, 10 and 20 kV, with mask outline | same | same |
| `fig_se_vs_bse_detail_vilella` | SE low, SE high, BSE low, BSE high of the same field, with outline | AsCast_Detail_Vilella, Q980_0h_WC_Detail_Vilella, Q980_9h_AC_Detail_Vilella | processed crops |
| `fig_se_vs_bse_grey_histograms` | Grey-level histograms inside and outside the mask for the four views; P(carbide darker) in each panel | same three regions | processed crops; all 12 regions in `../tablas/table_se_bse_separability_by_region.csv` |
| `fig_confusion_AsCast_all_views` | 4 regions x 4 views (BSE low, BSE high, SE low, SE high). Image dimmed to mid-grey; **white** = carbide pixel that looks like matrix, **black** = matrix pixel that looks like carbide, after applying the single best grey-level cut of that image (light blur, sigma 2 px). Blue line = mask outline. BA = balanced accuracy of the cut | AsCast (4 regions) | all four `processed/images/<region>__<view>.npy`, `processed/labels/<region>.npy`; numbers in `../tablas/table_carbide_matrix_confusion_by_image.csv` |
| `fig_confusion_Q980_0h_WC_all_views` | same | Q980_0h_WC (4 regions) | same |
| `fig_confusion_Q980_9h_AC_all_views` | same | Q980_9h_AC (4 regions) | same |
| `fig_confusion_summary_by_view` | One dot per region and view (12 per view): A balanced accuracy of the best cut on raw pixels, B after the blur, C share of the confused pixels that lie within 8 px of the mask edge (dashed line = share of the image that zone covers) | all 12 regions | `../tablas/table_carbide_matrix_confusion_by_image.csv` |

## Clean tiles for the video (1024x1024 px, no text)

Native resolution, no title, no labels: add captions in the video editor. Each region has three tiles: `_bse_low`, `_bse_high`, `_bse_high_outline` (white line with black edge = expert mask).

| File prefix | Region | Why it is here |
|---|---|---|
| `fig_video_AsCast_Detail_Nital_*` | AsCast_Detail_Nital (true 62.0 %, predicted 27.6 %) | largest error of the held-out run |
| `fig_video_Q980_0h_WC_Detail_Nital_*` | Q980_0h_WC_Detail_Nital (true 41.7 %, predicted 41.6 %) | error below 1 pp |
| `fig_video_Q980_9h_AC_Overview_Vilella_*` | Q980_9h_AC_Overview_Vilella (true 21.6 %) | the expensive view reduced the error from 14.3 to 9.2 pp |

## Captions (English, ready to paste)

- **fig_regions_<specimen>:** "BSE views of the four regions of <specimen>. Left: low dwell (0.3 µs Nital, 0.5 µs Vilella). Centre: high dwell (10 µs). Right: high dwell with the outline of the expert carbide mask. Carbide fraction of the mask is given for each region. The mask is approximate."
- **fig_examples_hits_misses_dwell:** "Representative regions. Each pair shows BSE low dwell (cheap view) and BSE high dwell (about 25 times more costly) with the mask outline. Numbers: true carbide fraction, and prediction (absolute error in percentage points) of the pixel forest on the held-out specimen for each view. Rows, top to bottom: error below 1 pp with the cheap view; large error; high dwell reduced the error most; high dwell increased it most. Selection by error, not by appearance; 12 regions in total."
- **fig_kv_overview:** "BSE images of the same field at 5, 10 and 20 kV (Vilella etch, 5000x, high dwell), and the expert mask. These are different acquisitions of the same fields, one per specimen and voltage, so they are not independent samples."
- **fig_kv_zoom:** "Enlarged 256x256 px window on a carbide edge at 5, 10 and 20 kV, same window in each row, with the mask outline. Visual comparison only."
- **fig_se_vs_bse_detail_vilella:** "SE and BSE images of the same field at low and high dwell, Detail regions with Vilella etch, with the mask outline. Same display range in every tile."
- **fig_se_vs_bse_grey_histograms:** "Grey-level histograms inside (solid) and outside (dashed) the expert mask. P(carbide darker) is the probability that a random carbide pixel is darker than a random matrix pixel; 0.5 means the two overlap completely. Spikes at 0 or 255 are saturated pixels."
- **fig_confusion_<specimen>_all_views:** "Where carbide and matrix look alike, in the four views of each region of <specimen>. After a light blur (sigma 2 px), the single grey-level cut that best separates carbide from matrix in each image is applied; white marks carbide pixels that fall on the matrix side, black marks matrix pixels that fall on the carbide side. The image is dimmed so the marks stand out. BA: balanced accuracy of that cut (1 = fully separable, 0.5 = chance). Blue line: expert-mask outline. The mask was used only to look. Data: HCCI SEM dataset v1 (Bachmann et al., Zenodo 10.5281/zenodo.21931379, CC BY 4.0)."
- **fig_confusion_summary_by_view:** "Per view, one dot per region (12). A, B: balanced accuracy of the best single grey-level cut, on raw pixels and after a light blur. C: share of the confused pixels within 8 px of the mask edge; the dashed line is the share of the image that this edge zone covers. Bars: median. Descriptive; no model. Data: HCCI SEM dataset v1 (Bachmann et al., Zenodo 10.5281/zenodo.21931379, CC BY 4.0)."

## Provenance of each view (dataset file ids from `processed/index.json`)

Dwell: low 0.3 µs for Nital and 0.5 µs for Vilella; high 10 µs in all regions.

| Region | BSE low | BSE high | SE low | SE high |
|---|---|---|---|---|
| AsCast_Detail_Nital | 636 | 635 | 634 | 633 |
| AsCast_Detail_Vilella | 240 | 239 | 238 | 237 |
| AsCast_Overview_Nital | 630 | 629 | 628 | 627 |
| AsCast_Overview_Vilella | 234 | 233 | 232 | 231 |
| Q980_0h_WC_Detail_Nital | 672 | 671 | 670 | 669 |
| Q980_0h_WC_Detail_Vilella | 276 | 275 | 274 | 273 |
| Q980_0h_WC_Overview_Nital | 666 | 665 | 664 | 663 |
| Q980_0h_WC_Overview_Vilella | 270 | 269 | 268 | 267 |
| Q980_9h_AC_Detail_Nital | 708 | 707 | 706 | 705 |
| Q980_9h_AC_Detail_Vilella | 312 | 311 | 310 | 309 |
| Q980_9h_AC_Overview_Nital | 702 | 701 | 700 | 699 |
| Q980_9h_AC_Overview_Vilella | 306 | 305 | 304 | 303 |

kV images (dataset ids in `data/kv_examples/INDEX.csv`): AsCast 9, 21, 33 (5, 10, 20 kV); Q980_0h_WC 45, 57, 69; Q980_9h_AC 81, 93, 105. Helios G4 PFIB CXe, 5000x, high dwell, Vilella, Detail, centre-cropped to 1024x1024.

## Not provided

- No SVG: the figures are mostly micrographs, so an SVG would only embed the same raster images. Use the PDF.
- No scale bar (pixel size unknown, see above).
