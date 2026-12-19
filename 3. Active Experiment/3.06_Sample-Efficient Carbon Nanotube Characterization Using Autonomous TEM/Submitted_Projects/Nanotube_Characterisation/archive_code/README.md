# archive_code — analysis, report builders and archived originals

This folder holds the scripts that generated the Challenge 3.6 deliverables, the evaluation scripts, and unmodified copies of the original archived solution for audit. For the judge reading guide and headline results start with the [root README](../README.md); for setup see [SETUP.md](../SETUP.md).

All commands below are run **from the repository root**.

## Rebuild the deliverables

| Command | Output |
|---|---|
| `~/temenv/bin/python archive_code/build_summary_figures.py` then `~/temenv/bin/python archive_code/build_guides.py` | `output/HACKATHON_2Page_Summary.pdf` (2 pages; runs a page-count check) |
| `~/temenv/bin/python archive_code/build_full_report.py` | `output/CNT_3_6_Full_Report.pdf` (40 pages, including Section 16 two-approach comparison and Section 17 imaging artifacts) |
| `~/temenv/bin/python archive_code/build_protocol_report.py` | `output/TEM_Diameter_Protocol_Report.pdf` (6 pages) |
| `~/temenv/bin/python archive_code/build_pdf.py` | `output/CNT_3_6_Explanation_and_Improvements.pdf` (20-page technical guide, earlier baseline) |
| `~/temenv/bin/python archive_code/build_solution.py` | Executes and exports the earlier baseline analysis notebook: `output/cnt_3_6_solution.ipynb`, `output/cnt_3_6_solution.html` |
| `~/temenv/bin/python archive_code/build_video.py` | `output/CNT_3_6_video.mp4` (macOS `say` + `imageio-ffmpeg`; earlier iteration) |
| `~/temenv/bin/python archive_code/build_summary_artifact_figure.py --artifact-dir DIR` | Rebuilds `output/visualisations/summary_artifacts.png` from the raw artifact frames |

Requirements:

- **Report PDFs** (`build_guides.py`, `build_full_report.py`, `build_protocol_report.py`, `build_pdf.py`): `reportlab`, `Pillow` (plus `matplotlib`/`numpy` for some figure scripts). See `requirements.txt` or `~/temenv/bin/pip install reportlab Pillow`.
- **Notebook/HTML** (`build_solution.py`): `numpy scipy matplotlib opencv nbformat nbconvert ipykernel markdown`.
- **Summaries**: `build_summary_figures.py` reads JSON in `output/results_data/` and writes `summary_results.png`, `summary_profile.png`; `build_guides.py` reads those plus the committed `summary_artifacts.png`. It asserts the result stays exactly 2 pages.
- **Artifact montage**: `build_summary_artifact_figure.py` needs the raw temtwin frame archives (`defocus_frames.npz`, `damage_frames.npz`, `tilt_frames.npz`, `explore_S1_*.npy`) kept with the artifact study outside git; the rendered PNG is committed.
- **Full report**: the report reads `output/results_data/*.json|CSV` and existing PNGs in `output/visualisations/`; it does not rerun the simulator.

## Contents

| File | Role |
|---|---|
| `build_guides.py` | Builds the submission-ready 2-page hackathon summary |
| `build_summary_figures.py` | Builds the two result figures used by the 2-page summary |
| `build_summary_artifact_figure.py` | Builds the 8-panel artifact montage from raw artifact frames |
| `build_full_report.py` | Builds the 40-page full report for a general/SEM-EDS reader |
| `build_protocol_report.py` | Builds the standalone 6-page diameter-protocol and validation report |
| `build_pdf.py` | Builds the 20-page technical explanation and improvement guide (earlier baseline) |
| `build_method_figures.py` | Builds the data, prior, survey and measurement figures in `output/visualisations/method_*.png` (needs `temtwin` and `--cnt-data`) |
| `build_review_figures.py` | Builds the review-response figures (`output/visualisations/rec_*.png`) from live data; skips figures whose source data are missing |
| `build_solution.py` | Generates, executes and exports the earlier baseline notebook/HTML |
| `analysis.py` | Core analysis imported by the notebook: organizer-score/trace/tubes loading, recomputation, safe synthetic measurement, synthetic demo run and plots |
| `multiseed_eval.py` | 3-seed evaluation with bootstrap CIs and paired comparisons; writes `output/results_data/multiseed_eval.json` and `multiseed_per_specimen.csv` (`--detector protocol` or `legacy`) |
| `detector_calibration.py` | Legacy detector recall and width-bias calibration on simulator-labelled training frames (needs `temtwin`) |
| `survey_length_eval.py` | Compares survey-frame length tracing with ground-truth tube lengths; writes `output/results_data/survey_lengths.json` |
| `benchmark_physics.py` | Offline benchmark of the opt-in physics layer on the archived legacy active detections; writes `output/results_data/physics_benchmark*.{json,csv}` |
| `build_video.py` | Builds the ~2-minute submission video from report figures |
| `agent.py`, `synthetic_scope.py`, `run.py` | Copies of the top-level runnable baseline agent, synthetic scope and runner used for the archived analysis |
| `original_solution/` | Unmodified copies of the archived simulator solution (`agent.py`, `measure.py`, `prior.py`, `report.py`, `calibrate.py`, `fit_calibration.py`, `check_measure.py`, `run.sh`, `README.md`, `calibration.json`) |

## Notes / known issues found while reproducing

- The archived organizer benchmark outputs live in `solution/results/benchmark/` and are analysed from those stored files. The artifact study notebook uses `analysis.py`'s `safe_measure_frame`, which caps skeleton iterations and rejects masks covering >45% of the frame; detection logic itself is unchanged.
- Top-level `agent.measure_frame` has a fallback (Canny + morphological close) that can fill an entire sparse frame; `_skeletonize` then never terminates (eroding an all-white frame stays all-white) — `python3 run.py --synthetic` hangs. `analysis.safe_measure_frame` guards this. Originals here are kept unmodified for audit.
- `solution/.runtime/` and local virtual environments are git-ignored; the `temtwin` Rust extension must be built from source on your platform (see [`../SETUP.md`](../SETUP.md)). The environment used for the committed runs is `~/temenv`.
- The earlier baseline notebook, technical guide and video predate the protocol detector update; the current results are in the 2-page summary, full report, protocol report, artifact study and `output/results_data/multiseed_eval.json`.
