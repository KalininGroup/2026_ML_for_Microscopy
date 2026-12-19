# attic — abandoned first problem (not part of the submission)

These modules were written for problem **1.11** (segmentation / foundation models) before
the entry pivoted to problem **1.10**, where the released data has no ground-truth masks.

Kept only as provenance. **They are not runnable**: they import `torch` and `cellpose`,
which are deliberately absent from `requirements.txt`. `attic/app.py` is the old 1.11 demo.

The submitted entry point is **`../app_tem.py`**, and the 1.10 code is
`src/tem_series.py`, `src/tem_model.py`, `src/tem_experiment.py`.
