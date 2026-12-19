# Visual observations — round 2 (challenge 3.19, TrustSEM)

What we see in these images, nothing more. With 3 specimens (and one image per specimen and voltage in the kV set) we cannot say why anything happens: «appears», «in these images». Numbers are descriptive and computed on the images shown, using the expert masks only to look (exploratory). No model was run. Figures are in `figuras_listas/`; tables in `tablas/`.

## 1. Expert mask against the BSE images (12 regions)

- In BSE the carbide appears as a smooth, darker grey phase; the surrounding matrix is brighter and more textured.
- AsCast Detail (Nital and Vilella): a thin black band runs along the carbide edge. In these images the mask outline follows the grey phase and the black band lies outside the line.
- AsCast Detail Vilella: the matrix has many small dark pits, in both low and high dwell.
- Q980_0h_WC Detail Nital: two round black spots. One sits on the carbide edge, the other in the matrix far from the carbide.
- Q980_9h_AC Detail Nital: a round black spot inside the carbide, and small dark spots at the carbide edge.
- Q980_9h_AC Overview (Nital and Vilella): in several places the outline appears wider than the dark grey phase and encloses a lighter margin around it. The small outlined islands next to large carbides are also grey in the BSE image, though lighter.
- Low against high dwell (BSE): the high-dwell image looks smoother and its brightness range differs from the low-dwell one of the same region (matrix lighter in several Overview regions). The outline sits on the same edges in both views.

## 2. Representative examples (selection by error, 12 regions in total)

Predictions are the held-out ones already in the repo (pixel forest, cheap view = BSE low, expensive view = BSE high). Table: `tablas/table_representative_examples.csv`.

| Group | Region | True % | Cheap pred % (err pp) | Expensive pred % (err pp) | What we see |
|---|---|---|---|---|---|
| Close to truth | Q980_0h_WC_Detail_Nital | 41.7 | 41.6 (0.1) | 41.2 (0.5) | one large grey carbide, clear edge, two round dark spots |
| Close to truth | Q980_0h_WC_Detail_Vilella | 40.0 | 40.6 (0.6) | 38.2 (1.8) | large grey carbide, matrix with many dark pits near the edge |
| Large error | AsCast_Detail_Nital | 62.0 | 27.6 (34.4) | 27.4 (34.6) | grey phase occupies most of the field, with a thick black rim and bright matrix islands |
| Large error | Q980_9h_AC_Detail_Vilella | 19.3 | 41.2 (21.8) | 37.9 (18.5) | one carbide corner in the field; the matrix is covered with bright particles |
| High dwell reduced error | Q980_9h_AC_Overview_Vilella | 21.6 | 35.9 (14.3) | 30.8 (9.2) | several dark grey carbides, matrix with fine texture in high dwell |
| High dwell reduced error | Q980_9h_AC_Overview_Nital | 20.9 | 37.5 (16.6) | 33.7 (12.9) | same type of field, smoother matrix |
| High dwell increased error | AsCast_Overview_Nital | 41.1 | 31.1 (10.0) | 26.6 (14.5) | elongated grey carbides on a bright matrix; the matrix is lighter in high dwell |
| High dwell increased error | AsCast_Overview_Vilella | 32.5 | 26.1 (6.4) | 22.4 (10.1) | similar field; carbide and matrix are closer in grey |

Across the 12 regions the expensive view lowered the error in 6 and raised it in 6 (`externo_B_baja|alta/filas.csv`). The groups were chosen by the error, not because they look alike, so we do not read a cause into them.

## 3. 5, 10 and 20 kV (exploratory)

One BSE image per specimen and voltage (Helios G4 PFIB CXe, Detail, Vilella, 5000x, high dwell), plus the expert mask. Figures: `fig_kv_overview_5_10_20kV`, `fig_kv_zoom_edges_5_10_20kV`. Table: `tablas/table_kv_descriptive.csv`.

**What we see**
- The carbide interior is the smooth grey region at all three voltages in the three specimens.
- Matrix appearance changes with voltage. Q980_9h_AC: the matrix looks finely textured at 5 kV and smoother at 20 kV, with small bright particles standing out more. AsCast: the matrix between carbides looks much brighter at 20 kV, and the dark pits look less contrasted than at 5 kV. Q980_0h_WC: at 20 kV a bright halo appears on the matrix side of the carbide edge (visible in the zoom, upper tip).
- The black band along the AsCast carbide edge is present at 5, 10 and 20 kV.
- The mask outline follows the grey phase edge in the three windows at all voltages; we see no obvious shift between voltages.
- Noise looks lowest at 20 kV in the three specimens.

**Numbers on these 9 images** (contrast = p99 − p1 of grey levels; noise = median absolute neighbour difference / √2, the same measures as in Task 1; P = probability that a random carbide pixel is darker than a random matrix pixel):

| Specimen | kV | Contrast | Noise | P(carbide darker) |
|---|---|---|---|---|
| AsCast | 5 / 10 / 20 | 163 / 176 / 189 | 4.24 / 3.54 / 2.83 | 0.81 / 0.85 / 0.89 |
| Q980_0h_WC | 5 / 10 / 20 | 165 / 205 / 137 | 4.24 / 5.66 / 2.83 | 0.78 / 0.86 / 0.93 |
| Q980_9h_AC | 5 / 10 / 20 | 184 / 186 / 143 | 6.36 / 4.95 / 4.24 | 0.74 / 0.85 / 0.97 |

Contrast has no common trend. P grows with voltage in all three. This agrees in direction with the dark-pixel-threshold result in `submission/SUMMARY_EN.md` (error 18.9, 12.4, 5.0 pp at 5, 10, 20 kV) but it is one image per cell, so it is a coincidence of direction, not a test. We do not say why.

## 4. SE against BSE

Figures: `fig_se_vs_bse_detail_vilella`, `fig_se_vs_bse_grey_histograms`. We used the three Detail Vilella regions, where the Task 1 check found SE/BSE shifts of 0 to 3 px (up to 15 px in some Nital regions). Table for all 12 regions: `tablas/table_se_bse_separability_by_region.csv`.

**What we see**
- BSE: the carbide is a uniform darker grey, easy to tell from the matrix by eye. SE: in AsCast Detail Vilella the carbide interior looks about as grey as the matrix, and the edge shows up as a bright rim; in the two Q980 regions the carbide is slightly darker than the matrix.
- SE low dwell is the noisiest view and the edge is harder to see; SE high dwell is much cleaner (median noise from Task 1: SE low 12.0, SE high 4.2, BSE low 7.8, BSE high 4.2).
- SE shows features that BSE does not: horizontal streaks and darker patches in AsCast Detail Vilella (SE high), and many bright particles in the Q980 matrix (BSE shows some of the particles too). Scratch lines are visible in both detectors.
- Where carbide resembles background: in SE for AsCast Detail Vilella (histograms overlap almost completely), and in SE low dwell generally. In BSE the matrix histogram has a long tail towards dark values, so some matrix pixels (pits, grooves, dark spots) are as dark as the carbide.
- A few pixels are saturated (0 or 255): spikes in the AsCast histograms and at the dark end of BSE high.

**P(carbide darker) over the 12 regions** (mean; lowest value):

| View | Mean | Lowest |
|---|---|---|
| BSE low | 0.83 | 0.76 |
| BSE high | 0.87 | 0.77 |
| SE low | 0.67 | 0.46 (AsCast_Detail_Vilella) |
| SE high | 0.78 | 0.46 (AsCast_Detail_Vilella) |

Only SE has values below 0.5, in the same region. Raw grey level only: this is not the result of any model.

## 5. Where carbide and matrix look alike (48 images)

Figures: `fig_confusion_AsCast_all_views`, `fig_confusion_Q980_0h_WC_all_views`, `fig_confusion_Q980_9h_AC_all_views`, `fig_confusion_summary_by_view`. Table per image: `tablas/table_carbide_matrix_confusion_by_image.csv` (medians by view: `table_carbide_matrix_confusion_median_by_view.csv`). Script: `confusion_ronda2.py`.

**How it was measured.** In each of the 48 images (12 regions x 4 views) we compare the grey levels of the pixels inside the expert mask with those outside it. We find the single grey-level cut that separates them best (balanced accuracy, BA; 1 = fully separable, 0.5 = chance), and mark the pixels left on the wrong side: white = carbide pixel that looks like matrix, black = matrix pixel that looks like carbide. It is done on raw pixels and after a light blur (sigma 2 px) that removes most of the noise. The mask is used only to look; the cut is chosen with the mask itself, so BA is the best a single grey cut could do in that image. It is not a model and it is not a held-out result.

**Median over the 12 regions**

| View | BA raw | BA after blur | Carbide pixels that look like matrix (%) | Matrix pixels that look like carbide (%) | Confused pixels within 8 px of the edge (%) |
|---|---|---|---|---|---|
| BSE low | 0.79 | 0.87 | 11.9 | 12.4 | 42 |
| BSE high | 0.84 | 0.87 | 12.5 | 9.5 | 53 |
| SE low | 0.64 | 0.81 | 21.7 | 17.1 | 25 |
| SE high | 0.81 | 0.84 | 20.0 | 10.7 | 30 |

The 8 px edge zone covers 11 % of the image, so a share above 11 % means the confusion sits near the carbide edge more than chance would put it.

**What we see**
- BSE: after the blur, BA lies between 0.80 and 0.98 in the 12 regions, for both dwells. The lowest is AsCast_Detail_Vilella (0.80, 0.80); the highest is Q980_9h_AC_Detail_Nital (0.98, 0.98). SE: BA between 0.56 and 0.89 (low dwell) and 0.58 and 0.91 (high dwell); the lowest is again AsCast_Detail_Vilella (0.56 and 0.58).
- Raw pixels against blurred ones: the blur raises BA most in SE low dwell (median 0.64 to 0.81) and least in BSE high dwell (0.84 to 0.87). In these images the high-dwell views are less noisy, and the gap between SE low and SE high mostly closes after the blur.
- In BSE, white marks form a thin band along the inside of many carbide edges: carbide pixels at the rim are lighter than the interior. In the Q980_9h_AC Overview regions this band is wide (carbide pixels that look like matrix: 20.7 % in Nital and 31.5 % in Vilella, BSE high). The expert outline there also appears wider than the dark grey phase (see section 1).
- In AsCast Detail (BSE) the black marks form a band just outside the outline, where the thin black band of section 1 lies.
- In BSE, black marks are also scattered small dark pits and round dark spots in the matrix, far from the carbide: AsCast_Detail_Vilella, Q980_0h_WC Detail and Q980_9h_AC_Detail_Vilella. In those regions only 14 % to 31 % of the confused pixels (BSE high) are near the edge. In the six Overview regions, 53 % to 84 % are near the edge.
- SE: large dark mottled areas in the matrix are marked black (AsCast_Overview_Vilella, lower right; Q980_9h_AC_Detail_Nital, left of the carbide; Q980_0h_WC_Overview_Vilella, upper right). In SE low dwell the carbide interior is often speckled white (noise on the cut).
- AsCast_Detail_Vilella in SE is the only case where the best cut is "carbide brighter than matrix" (SE low and SE high); there most of the carbide is marked white and BA stays near 0.56 to 0.58. In the other 11 regions the carbide is the darker side in both detectors.

**Limits.** One image per region and view; 3 specimens; the masks are approximate. We describe where the grey levels overlap, we do not say why. The physics explanation for the summary should come from the coordinators, not from these pictures.
