# MembraneTrust AI — Beyond Dice

Machine Learning for Microscopy Hackathon 3 | Challenge 1.19 (TileBac)

## Problem and approach

A high region-overlap score does not guarantee that a thin membrane is locally supported by a segmentation prediction. This prototype uses pretrained YOLOv11 and U-Net, traces the expected membrane from U-Net, and projects nearby original YOLO pixels onto sampled contour bins. Unsupported arcs are measured and ranked for expert review using local image evidence and tolerance sensitivity. Reconstructed masks are used only for region-overlap benchmarking, not as evidence that a membrane is intact.

## Results

- 52 designated test images and 8 development images evaluated for segmentation.
- 72 development and 153 test paired artificial mask-omission experiments, on 8 and 17 eligible predicted cells respectively.
- Test arc-level F1: 0.980402 versus 0.872698 for the distance-based baseline.
- Test mean absolute gap-length error: 2.299561 versus 15.273561 pixels (84.94% reduction).
- Test outer membrane region Dice: 0.913353 after representation harmonization; U-Net: 0.897554. Raw YOLO OM and enclosed reference masks have different representations.
- 37 test OM candidates: 22 possible segmentation omissions, 11 tolerance-sensitive, 4 expert review required.
- 32 controlled local artifact/mask conditions on eight development cells. Mean relative image evidence: 1.199427 for original images and 0.411833 for simulated local contrast loss.
- Fixed-contour robustness experiment: worst absolute support change 3.54 percentage points under the tested global image perturbations.

## How to run

1. Upload `MembraneTrust_AI_TileBac.ipynb` into Google Colab. A GPU runtime is recommended for inference; the contour analysis itself is CPU compatible.
2. Run cells in order; authorize Google Drive at `/content/gdrive`. The notebook creates `/content/gdrive/MyDrive/TileBac_Hackathon` and downloads model weights and selected images from Hugging Face. Use a clean project folder for a fresh run, or back up existing output files before running.
3. Keep the model thresholds fixed: YOLO confidence 0.25, U-Net probability 0.5, radial tolerance 8 px, minimum gap 10 px. The notebook includes exploratory alternative tolerances for sensitivity analysis.
4. Run the widget cell to explore the saved predictions for eligible test cells. This is a notebook-based demo, not an application for arbitrary new uploads.
5. `MembraneTrust_AI_Results.zip` contains the original generated figures and CSVs. `Executed_Original.ipynb` preserves the actual executed notebook. The cleaned notebook removes redundant cells and clears outputs; it has not been rerun end-to-end after cleanup. Exact dependency versions and remote repository revisions were not pinned in the original run.

## Interpretation and limitations

The controlled experiments measure recovery of synthetic segmentation omissions, not biological membrane-break accuracy. Only 17 predicted cells from 16 of 52 test images passed complete-cell eligibility screening. There were 52 exclusion records, including 41 near tile boundaries and two image-level missing U-Net predictions; these records are not 52 distinct excluded cells. The perturbations are repeated measures, not independent biological replicates. Gap injection and truth use the same expected contour, so validation is conditional on contour accuracy and supported-region selection. The filename leakage check found no matching training source tile names, but montage-level independence and augmented duplicates are not established. Image degradation robustness holds the expected contour fixed; artifact-only local experiments hold masks fixed. The review score is heuristic, not a calibrated probability or a complete active-learning system. IM gap flags reflect model boundary disagreement; envelope width is a nearest-boundary estimate, not bilayer thickness. The 2.128 nm/pixel conversion is provisional and assumes unrescaled source crops; primary results remain in pixels. Explicit stitching-seam detection and expert-labelled real break validation remain future work.

## Upstream data and models

Credit the TileBac data and model authors and the challenge proposers, Sita Sirisha Madugula, Lynnicia N. Massenburg and Alexis N. Williams. The project uses the organizers' pretrained models without new model training.

- Dataset: https://huggingface.co/datasets/LynnMass/tilebac-ULDM-benchmark-dataset
- YOLOv11: https://huggingface.co/LynnMass/640-YOLOv11-ULDM
- U-Net: https://huggingface.co/LynnMass/640-U-Net-ULDM
- Manuscript DOI provided by the challenge: https://doi.org/10.64898/2026.06.08.731030

## Our Contribution

MembraneTrust AI introduces a geometry-guided framework for automated membrane integrity quantification, arc-projection-based gap measurement, and uncertainty-aware assessment of bacterial cell envelopes.

Our approach achieved an 84.94% reduction in gap-length measurement error and an arc-level F1 score of 98.04% in controlled test-set experiments.

All upstream data and model licenses remain applicable.
