# TileBac project notes

Local single-image Streamlit demo for the TileBac cryo-EM hackathon. Upload one tile for a YOLOv11 segmentation overlay and a table of candidate membrane discontinuities. The application processes uploads in memory, using local CPU inference.

## Interpretation

The detector checks local IM intensity and searches outward from the IM contour for OM mask support. It retains OM candidate gaps at CNR ≥ 1.25 after border filtering. OM arcs describe the IM reference path. These signals can also arise from noise or segmentation errors. The model cannot verify biological damage or detect unsupported input domains.

The app reports candidates if either assessable layer has retained events. Without retained events it reports an inconclusive result for missing or incomplete coverage, skipped components or excluded signals. A negative screen only applies to assessed cells. A missing OM mask cannot establish an OM break. These conservative UI rules supplement the notebook measurements.

## Project map

- `notebooks/TileBAC_Experiments.ipynb` contains the original Colab experiment with its own setup and Drive paths.
- `src/` contains segmentation, the two notebook measurement functions, assessment rules and overlay rendering.
- `results/` contains the experimental JSON snapshots. Uploaded images do not modify these files.
- Run `.venv/bin/python -m unittest discover -s tests` after setup to test inference and missing masks.

Before publishing, review notebook outputs for personal details and check model and dataset redistribution terms. The environment, checkpoint, sample image and cache are excluded from Git.
