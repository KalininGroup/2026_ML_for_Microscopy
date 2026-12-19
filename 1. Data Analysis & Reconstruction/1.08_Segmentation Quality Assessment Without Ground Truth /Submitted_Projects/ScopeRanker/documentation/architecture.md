# Architecture
```mermaid
flowchart LR
  A[Files: tif/png/npy/npz/mrc] --> B[ROISpec lazy loader + validation]
  B --> C[Preprocessing: normalise, gradient, noise, contrast]
  C --> D[Metrics: structure / boundary / spatial]
  B --> E[Agreement across variants]
  E --> F[Uncertainty maps + regions]
  C --> G[Patch anomaly detection]
  D & E & G --> H[Robust scaling -> group scores -> weighted composite]
  H --> I[Rank + rank intervals + explanations + triage + ROI review priority]
  I --> J[CSV / PDF / Streamlit]
  K[Permitted GT] -.evaluation only.-> L[Validation: Spearman, Kendall, pairwise acc, ablation, AUROC]
  I -.-> L
```
Packages: `src/data_loader, preprocessing, quality_metrics, uncertainty, anomaly_detection, ranking, evaluation,
visualisation`, plus `src/pipeline.py` (orchestration) and `src/reporting.py`. The app is a single-page tabbed
Streamlit file (`app/main.py`) instead of `app/pages/` because tabs share one cached analysis.
