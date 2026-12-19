# Segmentation Quality Assessment Without Ground Truth

**Hackathon:** Machine Learning for Microscopy Hackathon 3  
**Challenge:** 1.8 — Segmentation Quality Assessment Without Ground Truth  
**Project:** Lamiaceae  
**Dataset:** Cryo-FIB-SEM segmentation dataset (Zenodo record 24786597)

## Project overview

This project examines the consistency of four segmentation outputs (A–D) across 169 Cryo-FIB-SEM images in the absence of ground-truth annotations.

Rather than treating agreement as proof of correctness, the analysis uses complementary measurements to describe where segmentation outputs agree and where they differ. The foreground labels are referred to as **Class 1, Class 2, and Class 4** because biological meanings for these numeric labels were not provided in the dataset metadata.

## Dataset

- 169 Cryo-FIB-SEM image IDs.
- Four segmentation outputs per image: A, B, C, and D.
- Three foreground labels: 1, 2, and 4; background label: 0.
- Image and mask dimensions: 1024 × 1536 pixels.
- Image format: TIFF.

**Dataset source:** https://zenodo.org/records/24786597

The dataset is not included in this repository/notebook package. Download it from the source above and place the ZIP file where the notebook can access it, or update the dataset path in the notebook.

## Methods

The analysis was carried out in Python in Google Colab and included:

1. **Pairwise agreement:** Dice and Intersection over Union (IoU) were calculated for all six pairs of segmentation outputs and for each foreground class.
2. **Class area:** The percentage of image area occupied by each foreground class was calculated for each output.
3. **Boundary and interior disagreement:** Disagreement was quantified separately in boundary and interior regions. For each pair, the boundary region was based on the union of the two segmentation boundaries, expanded by a three-pixel dilation.
4. **Statistical assessment:** Friedman tests were used to explore differences in class-area measurements across outputs. Paired Wilcoxon signed-rank tests compared boundary and interior disagreement, with Holm correction across the three classes.
5. **Visual inspection:** Images with relatively high inter-output variability were selected for closer inspection.

## Main findings

- Class 4 showed the highest pairwise agreement, while Class 1 showed the lowest.
- Class 2 showed the greatest mean boundary disagreement.
- Boundary disagreement was higher than interior disagreement for all three classes; the paired Wilcoxon tests remained significant after Holm correction (**adjusted p < 0.001**).
- Some individual images showed substantial variation in class area, but the Friedman tests did not detect statistically significant overall class-area differences among the four outputs.
- The analysis measures **consistency**, not absolute accuracy. Without ground-truth annotations or independent validation, it is not possible to determine which segmentation output is closest to the true biological structures.

## Repository contents

The main deliverable is the Jupyter/Google Colab notebook:

- `Lamiaceae_Challenge_1.8.ipynb` — analysis workflow and code.

Additional result files may be provided separately, including CSV tables, visual results, and the short project summary PDF.

## How to run

1. Download the dataset ZIP from https://zenodo.org/records/24786597.
2. Open the notebook in Google Colab.
3. Upload the dataset to your Colab session or Google Drive.
4. Set the dataset path in the notebook to the location of the downloaded ZIP file.
5. Run the notebook cells in order.

The notebook was developed in Google Colab. It uses common Python scientific-computing and image-analysis libraries, including NumPy, pandas, SciPy, Matplotlib, and tifffile. If a library is missing in a fresh runtime, install it in Colab before running the relevant cells.

## Limitations

- No ground-truth segmentation masks were available.
- Numeric class labels are retained because their biological interpretation was not specified in the supplied metadata.
- High agreement between outputs does not establish that the shared segmentation is correct.
- Visual inspection of selected images is exploratory and does not replace independent expert validation.

## Citation and acknowledgement

Please cite the original dataset using the citation information provided on its Zenodo record:

https://zenodo.org/records/24786597
