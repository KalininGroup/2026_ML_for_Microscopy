# Adaptive Lattice Fitting for WSe₂ Vacancy Detection from Sparse STEM Measurements

Submission for **Problem 1.25, Reconstruction-Free Defect Detection from Sparse STEM Measurements**, in the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/).

**Team** — William Kent, Gabriel Trindade dos Santos, Zhi Li, and Prahlad Pandav.

The notebook fits a pristine WSe₂ lattice to an initial set of sparse scanning transmission electron microscopy (STEM) measurements. It samples the predicted atomic column centers, refits the lattice, and takes additional readings around Se sites whose vacancy scores remain ambiguous. The method uses the measured intensities and the predicted contrast of intact columns to locate vacancy candidates.

## Repository contents

| Path | Contents |
| --- | --- |
| [WSe2_Adaptive_Lattice_Vacancy_Detection.ipynb](WSe2_Adaptive_Lattice_Vacancy_Detection.ipynb) | Main notebook with the detector, synthetic calibration, grouped EMSeek evaluation, timing and mask robustness checks, and the border-error analysis. |
| [WSe2_Vacancy_Detection_Submission_Summary.docx](WSe2_Vacancy_Detection_Submission_Summary.docx) | Two-page manuscript covering the method, results, limitations, and next steps for experimental STEM. |
| [wse2_submission_results/](wse2_submission_results/) | Saved calibration, benchmark, localization and timing CSVs, plus the budget, failure-case and image-edge figures. The notebook can regenerate these outputs. |
| [wse2_submission_results/predicted_bbox/](wse2_submission_results/predicted_bbox/) | Predicted vacancy locations for all 107 images using the locked EMSeek-refined setting, in the same text format as EMSeek's reference boxes. |
| [EMSeek/atomic_defects/WSe2/](EMSeek/atomic_defects/WSe2/) | [EMSeek WSe₂ data](https://huggingface.co/datasets/gary23ai/EMSeek/tree/main/atomic_defects/WSe2). The notebook reads STEM images from `image/` and reference box centers from `bbox/`. The dataset also provides pixel-wise annotations in `label/`. |
| [LICENSE](LICENSE) | License for the repository code. See the EMSeek dataset card for the dataset license and citation. |

## Run the notebook

From the repository root, install the notebook dependencies into the Python environment you will use as your Jupyter kernel.

```sh
python -m pip install jupyterlab numpy scipy pandas "matplotlib>=3.7" pillow torch huggingface_hub
```

For close reproduction of the bundled per-image counts, use Python 3.10 and PyTorch 2.13.0. Small numerical differences across PyTorch builds can change individual vacancy calls near the cutoff.

The expected data layout is `EMSeek/atomic_defects/WSe2/image/<id>.png` and `EMSeek/atomic_defects/WSe2/bbox/<id>.txt`, with 107 matching image and annotation files. If those directories are missing from your checkout, download the WSe₂ subset from the repository root.

```sh
hf download gary23ai/EMSeek --repo-type dataset \
  --include 'atomic_defects/WSe2/**' --local-dir EMSeek
```

Start JupyterLab from the repository root, open the notebook, and run the cells in order.

```sh
jupyter lab WSe2_Adaptive_Lattice_Vacancy_Detection.ipynb
```

The notebook finds the bundled data relative to the kernel's working directory. If your data live elsewhere, set `WSE2_ROOT` to the absolute path of the `WSe2` directory before starting Jupyter. It writes outputs to `wse2_submission_results/` by default. Set `WSE2_RESULTS_DIR` to a separate directory to keep a new run apart from the supplied results.

The complete run includes repeated fits over multiple starting masks. For a shorter timing audit, set `AUDIT_FRAMES_PER_GROUP = 2` in Section 7. The main benchmark and edge analysis still use all 77 retrospective test frames.

## Exported predictions

Section 10 of the notebook regenerates the [prediction files](wse2_submission_results/predicted_bbox/).
The export includes development and retrospective test frames using the initial sampling draw from the
main benchmark. Each frame has a matching filename, such as
[`87.txt`](wse2_submission_results/predicted_bbox/87.txt), with one row per predicted vacancy.

Rows contain `class_id x_center y_center width height`. Coordinates and dimensions are normalized
by image size. Class `0` represents a vacancy call. Each predicted center has a nominal 7 × 7 pixel
box, which shrinks symmetrically near image edges to stay in frame. The box size follows the annotation
convention, and the detector estimates the center.

## Main result

The EMSeek-refined setting achieved **0.941 F1 at 2.91% mean pixel coverage** on 77 retrospective test frames, with **95.1% precision**, **93.1% recall**, and **0.47 px median localization error** for matched detections. The manuscript reports a median software time of **0.98 s per 1024 × 1024 frame** from a 16-frame Apple silicon audit. The [bundled timing CSV](wse2_submission_results/emseek_standalone_timing.csv) records **0.74 s** for the refined setting in a separate 77-frame run with PyTorch 2.13.0. False positives were about **17 times as frequent per fitted Se site** within 8 pixels of an image edge as they were farther in.
