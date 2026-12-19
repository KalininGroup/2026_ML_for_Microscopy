# Notes — round 2 (@ErikaCA99): visual evidence, figures, video

Written in English as the round asked. Date: 17 Dec 2026. Status: **first version, not committed or pushed.**

## What was done

1. Visual comparison of the 12 regions: BSE low | BSE high | BSE high with the expert-mask outline, one figure per specimen.
2. Representative examples (8 regions) chosen by the held-out error: close to truth, large error, high dwell helped, high dwell did not help.
3. 5, 10 and 20 kV (BSE, one field per specimen): overview and a zoom on a carbide edge, plus a descriptive table (contrast, noise, grey levels inside and outside the mask).
4. SE against BSE: images of the three Detail Vilella regions, grey-level histograms inside and outside the mask, and a separability table for all 12 regions.
5. Figure bank `figuras_listas/` (PNG 300 dpi + PDF, 12 figures, plus 9 clean tiles for the video) with `INDEX.md` (what, region, source file, caption, provenance of every view).
6. `storyboard.md`: 2-minute video, 7 shots, 285 words, with `[[FILL]]` placeholders.
7. `OBSERVATIONS.md`: everything we see, with no causal explanation.
8. Where carbide and matrix look alike (pending item "compare carbide and background brightness in each image and mark where they get confused"): all 48 images, 3 figures (one per specimen, 4 regions x 4 views, with the confused pixels marked) and one summary figure, plus two tables. Section 5 of `OBSERVATIONS.md`. It describes where grey levels overlap; it does not give the physical reason (see "What is missing").
9. `figuras_ronda2.py` and `confusion_ronda2.py` rebuild all figures and tables; `tablas/` holds the five CSV files.

## What we observed (details in OBSERVATIONS.md)

- In BSE the carbide appears as a smooth darker grey phase; in AsCast Detail a black band lies just outside the mask outline.
- With the cheap view the held-out error is below 1 pp in 2 regions of Q980_0h_WC and 34.4 pp in AsCast_Detail_Nital. The expensive view lowered the error in 6 regions and raised it in 6.
- In the kV images the separability of carbide from matrix by raw grey level goes up with voltage in all three specimens (P = 0.74–0.81 at 5 kV, 0.89–0.97 at 20 kV); noise looks lowest at 20 kV. One image per cell, so no conclusion and no cause.
- Confusion map (48 images): after a light blur, the best single grey cut separates carbide from matrix with balanced accuracy 0.80 to 0.98 in BSE and 0.56 to 0.91 in SE; the lowest in all four views is AsCast_Detail_Vilella. In BSE the confused pixels lie more often near the carbide edge (median 42 to 53 %, against 11 % of the image for that zone) than in SE (25 to 30 %); in the Detail regions with many small dark pits they are mostly away from the edge.
- SE low dwell is the noisiest view. In SE the carbide of AsCast Detail Vilella is about as grey as the matrix (P = 0.46); BSE is 0.76 or higher in all 12 regions.

## Images selected and why

- **The 12 regions** (three figures): the task asks for all of them; one figure per specimen keeps each figure readable at A4 width.
- **Examples:** the top two of each group by error (see `tablas/table_representative_examples.csv`). They were chosen by the numbers, not by how they look.
- **kV:** the 9 images of `data/kv_examples/`; the zoom window is chosen automatically where the mask edge is longest, so it was not picked by eye.
- **SE vs BSE:** the three Detail Vilella regions, because the Task 1 check found SE/BSE shifts of 0 to 3 px there (up to 15 px in some Nital regions), so the same outline can be overlaid on both detectors with little offset.
- **Video tiles:** one hit, one miss and one case where high dwell helped.

## What is missing or not done

- **No scale bar:** the processed data (`index.json`) holds no pixel size or field width, and `kv_examples/INDEX.csv` gives only the magnification (5000x), which does not fix the pixel size by itself. I could not open the Zenodo record from here. Add the bar if someone finds the calibration in the original metadata.
- **Physics explanation:** the task says to describe without causes, so the confusion maps do not explain why carbide and matrix overlap. If the summary needs that, the coordinators should write it and cite a source; I can add the observations as supporting figures.
- **Confusion maps use the masks** to choose the best cut, so the balanced accuracies are an upper bound of what one grey cut can do in each image, not a result of any method.
- **No SVG:** the figures are mostly micrographs, so an SVG would embed the same rasters. PDF provided.
- **Nobody else has looked at the figures yet.** I checked each one rendered, but a second person should review the captions and the visual observations before they go into the PDF.
- The kV conclusions are limited to the 9 images of the exploratory set. We did not use the other kV images of the dataset.
- The storyboard has not been timed by reading it aloud (285 words). Placeholders `[[FILL]]` are in shots 3, 6 and 7.
- Predictions are those already in the repo; none was recomputed.

## Things that do not match (not corrected, please check)

- `submission/VIDEO-guion.md`, named in the task, does not exist. The base script I found is `archive/contributions/coordinacion/borradores/GUION.md`.
- That script is older than `submission/SUMMARY_EN.md`: it says the external results are not run yet and quotes the internal figures 14.00 and 13.20; the summary reports the held-out run (cheap 11.82, expensive 11.13, mean 14.26). The storyboard follows the summary.
- "25x" in the summary is the ratio of mean costs. Per region it is 33x (Nital, 0.3 µs low dwell) or 20x (Vilella, 0.5 µs). The storyboard says "about 25 times".
- The held-out result is not independent of development, as the summary itself states; the storyboard says so on screen in shot 3 (train on 2 specimens, test on the 3rd).

## AI used and for what

Claude (Anthropic) wrote `figuras_ronda2.py` and `confusion_ronda2.py`, generated the figures and tables, drafted `INDEX.md`, `OBSERVATIONS.md`, `storyboard.md` and these notes, and checked every figure rendered. Numbers come from `externo_B_baja|alta/filas.csv`, `processed/` and `data/kv_examples/`; I compared the held-out numbers with `submission/SUMMARY_EN.md` and `submission/figC_paired_prediction.png` (6 regions improved, 6 worsened; all matched). The human check of the visual observations is still pending.

## Rebuild

```bash
python figuras_ronda2.py --processed RUTA/processed --repo RUTA/TrustSEM --out figuras_listas --tables tablas
python confusion_ronda2.py --processed RUTA/processed --out figuras_listas --tables tablas
```

Needs numpy, scipy, pandas, matplotlib and Pillow; takes about 20 s and 30 s. The `fig_confusion_*.png` files in the repo were also reduced to 256 colours (Pillow `quantize`) to save space; the script itself writes full-colour PNG. It does not run any model or evaluation. Data: HCCI SEM dataset v1, Bachmann, Stiefel, Müller and Mücklich, Zenodo 10.5281/zenodo.21931379, CC BY 4.0.
