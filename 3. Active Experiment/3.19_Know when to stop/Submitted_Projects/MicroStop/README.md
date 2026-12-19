# MicroStop — Know when to stop
**ML for Microscopy Hackathon 3 · Challenge 3.19**  
Lighittha PR and Prithivraj Selvakumar

MicroStop estimates eutectic-carbide area fraction from sequential SEM observations, quantifies diagnostic uncertainty, and accepts, acquires, or flags the measurement. The primary submission is the V10 boundary-bridge policy, selected retrospectively from development variants.

![Real registered microstructure and BSE-derived verification contour](figures/bridge_overlay.jpg)

## Results (actual Kaggle run, not synthetic)
| Track / policy | All-region MAE (pp) | Accepted MAE (pp) | Accepted | Wrong stops | Cost (% all views) |
|---|---:|---:|---:|---:|---:|
| **Extended: MicroStop V10** | **1.697** | **1.697** | **12/12** | **0** | **3.205** |
| Extended: exact equal-cost random | 2.072 | 2.072 | 12/12 | 0 | 3.205 |
| Extended: fixed low pair | 1.750 | 1.750 | 12/12 | 0 | 3.846 |
| Extended: fixed BSE low | 2.428 | 2.428 | 12/12 | 0 | 1.923 |
| Extended: fixed all four | 1.665 | 1.665 | 12/12 | 0 | 100 |
| **Standard: MicroStop V10** | **2.588** | **2.471** | **11/12** | **0** | **3.245** |
| Standard: fixed all four | 2.331 | 2.331 | 12/12 | 0 | 100 |
| Standard: Otsu low | 15.668 | 15.668 | 12/12 | 9 | 1.923 |
| Standard: training mean | 14.259 | 14.259 | 12/12 | 12 | 1.923 |

![Measured cost-accuracy relationship](figures/tradeoff.png)

The extended policy uses 3.205% of the total four-view cost (96.795% reduction), 18.09% lower MAE than exact equal-cost random, and does not request high dwell on any held-out ROI. The cost proxy is dwell in microseconds × registered crop pixels, **not physical microscope elapsed time or dose**. Wrong stop: accept with absolute fraction error greater than 5 pp. Accepted MAE is computed only on accepted ROIs; all-region MAE includes flagged estimates for diagnostic comparison.

## Reproduce
Python 3.13.16 (recorded environment); no GPU required. Create an environment and run from the repo root:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data/assemble_compact.py
jupyter notebook MicroStop.ipynb
```
The compact archive is stored losslessly in 13 chunks in the GitHub repository; the command above reconstructs and verifies it (the full downloadable submission ZIP already includes the assembled archive). Run All. The bundled compact archive defaults to **standard**; all output is written to `microstop_v10_final/`. Headless option:
```bash
jupyter nbconvert --to notebook --execute MicroStop.ipynb --output MicroStop_executed.ipynb --ExecutePreprocessor.timeout=-1
```
Extended track: download the original 4.3 GB archive using [the data instructions](data/README.md), then:
```bash
export MICROSTOP_FULL="$PWD/data/HCCI Dataset .zip"
export MICROSTOP_TRACKS=standard,extended
jupyter nbconvert --to notebook --execute MicroStop.ipynb --output MicroStop_extended_executed.ipynb --ExecutePreprocessor.timeout=-1
```
The notebook automatically recognizes the original Kaggle inputs `/kaggle/input/datasets/lighitthapr/mlformic` and `/kaggle/input/datasets/lighitthapr/mlformicp2` if mounted. Override using MICROSTOP_COMPACT and MICROSTOP_FULL. MICROSTOP_OUT changes output base path. On Windows set the same variables in PowerShell with `$env:MICROSTOP_FULL = "..." `. The configuration cell is the only change to the actual V10 notebook; the algorithm cells are unchanged. Run may take substantial CPU time and disk space for full archive checks; numerical reproducibility can depend on package versions.

## What is novel?
- Phase-aware measurement: acquisition-balanced supervised area learners and physically informed three-component intensity model distinguish shadow-like contrast from bulk phases.
- Conditional cheap SE bridge: blend paired physical estimates only within the BSE-derived contour band (±2 pooled pixels); require IoU ≥0.25. Preserve bulk BSE evidence. Escalate if the bridge fails.
- Selective replay: evaluate diagnostically estimated error and expected extra-view gain against cost; accept, request another available view, or flag. No unrequested test image contributes to the online estimate.
- Exact equal-cost random comparator: enumerate cost-matched acquisition schedules by specimen; distinguish all-estimate MAE, accepted MAE, coverage and wrong stops.

## Protocol and evidence
12 registered ROIs × 4 views, 3 specimen groups; leave-one-specimen-out (2 groups train, 1 group test). Standard uses the compact data only; extended uses the full dataset for additional verified training-specimen views (726 distinct verified auxiliary views across folds). No independent external validation.
- `results/submission_scorecard.csv`: main scorecard and secondary comparisons
- `results/roi_results.csv`: every per-ROI estimate, reference, cost, accepted flag and policy
- `results/traces.json`: actual ordered decisions, estimated fractions, diagnostic risk, interval widths, gains
- `results/official_summary.csv`: the starter's baselines, including training mean
- `results/metrics_per_specimen.csv`: group-level results
- `results/auxiliary_view_audit.csv` and `results/run_metadata.json`: provenance and verified auxiliary images
- `results/*spatial_audit.png`: actual derived predictions and reference images for post-hoc audit
- `docs/MicroStop_Two_Page_Report.pdf`: scientific submission summary
- `docs/MicroStop_2_Minute_Video_Script.txt`: timed narrative
- `verify_results.py`: check recorded claims from the bundled real run without retraining

## Limitations and development disclosure
Only three independent specimens; 12 reference ROIs. Multiple registered images reuse the same underlying labels. Public benchmark repeatedly informed development (V1–V12), so the V10 selection is developmental rather than blind. Initial prototype/data setup preceded the official launch; AI assistance was used for implementation and documentation. The uncertainty intervals are empirical residual intervals from the training specimens, not guaranteed confidence intervals; observed extended coverage was 11/12, standard 12/12. The diagnostic risk gate is not a calibrated probability of error. More independent samples and prospective instrument replay are needed. No claim of competition rank, physical time/dose, or error below 1.6 pp.

## Attribution and license
- Dataset: Bachmann, Stiefel, Müller & Mücklich (2026), DOI [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), CC BY 4.0; see [data provenance](data/README.md).
- Official starter: [DL4EM/michack3-reliable-sem](https://github.com/DL4EM/michack3-reliable-sem), MIT license; its license notice is preserved in LICENSE. New code is provided with the submission under the same MIT terms; original dataset and its derived images remain CC BY 4.0.
