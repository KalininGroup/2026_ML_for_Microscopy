# -*- coding: utf-8 -*-
"""Rebuild and execute 3.10_walkthrough.ipynb for detector_v6 (streams one gated val scan)."""
import base64
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"
NB_PATH = HERE / "3.10_walkthrough.ipynb"

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.strip("\n").splitlines(keepends=True)})


md("""# Challenge 3.10 — SPM Tip Degradation Detection (walkthrough, detector_v6)

This notebook demonstrates the submission detector (`detector_v6.py`) on one public validation
scan (`scan_val_046`), using the official gated streamer (prediction-gated practice mode) and
public ground truth. It is causal: `Detector.step(y, row_trace, row_retrace)` sees rows one at a
time; reconstruction runs in `finalize()` after the last line.

**Method in one paragraph.** The official simulator replays the benchmark bit-exactly from the
manifest seeds, so we generated 2000 synthetic scans (400 per class) with exact onset, class,
per-line effective radius and true surface. Four models trained only on synthetic data are
combined: (i) a streaming HistGBDT detector on 158 causal per-line features (official apparent
log-radius + its 12 residual levels, sharpness, noise, relative windows), ensembled as
max(det v2, det v3); (ii) a 4-class HistGBDT classifier anchored consistently in training,
offline evaluation and deployment: `ystar = first y ≥ 103 with det-v1 p_deg ≥ 0.9894, else
argmax_{y ≥ 103} det-v1 p_deg`; (iii) a per-line tip-radius regressor on centred windows of the
log-radius series (average of two models); (iv) erosion surface reconstruction. See `RESULTS.md`
for the full tables, uncertainty intervals and limitations.""")

code("""import hashlib, json, sys, time
from pathlib import Path
import numpy as np

# locate the extracted official package and this submission folder
SUB = Path.cwd() if (Path.cwd() / 'detector_v6.py').exists() else Path('submission').resolve()
WS = SUB.parent
EX = WS / 'data' / 'extracted'
sys.path.insert(0, str(SUB)); sys.path.insert(0, str(EX / 'code'))

from evaluation import metrics, row_container as rc
from detector_v6 import Detector

TAU = 0.9752239588496892   # official calibrate on 40 public clean scans (train 30 + val 10): FAR = 2/40 = 5%
sid = 'scan_val_046'       # change to any scan_val_XXX
rel = json.load(open(EX / 'data/release/val/manifest_val.json', encoding='utf-8'))
gat = json.load(open(EX / 'data/gated/val/manifest.json', encoding='utf-8'))
e = next(x for x in rel if x['scan_id'] == sid)
g = next(x for x in gat if x['scan_id'] == sid)
print('scan', sid, '| true class', e['degradation_class'], '| true onset', e['onset_line'],
      '| pitch', e['pixel_size_nm'], '| max |D|', round(e['max_abs_D_nm'], 1), 'nm')""")

code("""# stream the scan line by line (strictly causal Detector.step)
t0 = time.time()
with rc.open_rows(EX / f"data/gated/val/{g['file']}", g, master=None) as rows:
    det = Detector(dict(rows.info))
    n = rows.shape[0]
    p = np.empty(n); probs = np.empty((n, 5))
    for y in range(n):
        yy, tr, rt = rows.next_line()
        p[y], probs[y] = det.step(yy, tr, rt)
        rows.submit(yy, (p[y], probs[y]))
out = det.finalize()
stream_seconds = time.time() - t0

hits = np.flatnonzero(p >= TAU)
trig = int(hits[0]) if len(hits) else -1
true_cls = int(e['degradation_class']); y0 = int(e['onset_line'])
pred_cls = 0 if trig < 0 else int(1 + np.argmax(probs[-1][1:]))
print(f"streaming took {stream_seconds:.1f} s; p_deg max {p.max():.4f} at line {int(p.argmax())}; trigger at tau: line {trig}")
print(f"predicted class {pred_cls} (true {true_cls}); last-line class probs {np.round(probs[-1], 3)}")
print(f"anchor ystar used by the classifier: {det.ystar if det.ystar >= 0 else 'none -> det-v1 peak'}")
if true_cls > 0:
    lat = (trig - y0) if (trig >= 0 and trig >= y0) else (1024 - y0)
    print('latency (official formula, lines):', lat)""")

code("""# reconstruction quality against public ground truth
R0 = 2.0
def true_radius(e):
    n = 1024; y0 = int(e['onset_line']); c = int(e['degradation_class']); tp = e['tip_params']
    R = np.full(n, R0)
    if c == 1:
        y = np.arange(n)
        R = np.where(y >= y0, np.minimum(R0 + tp['rate_nm_per_line'] * (y - y0), tp['max_radius_nm']), R0)
    elif c == 2:
        R[y0:] = max(tp.get('radius_nm') or R0, tp.get('plateau_radius_nm', 0.0) or 0.0)
    return R

print('radius shape', out['tip_radius_per_line'].shape, '| surface shape', out['surface'].shape)
if true_cls in (1, 2):
    print('radius RMSE (nm): %.2f' % metrics.radius_rmse(out['tip_radius_per_line'], true_radius(e), y0))
# true surface for analytic scans is regenerated from the manifest seed and SHA-256 verified
if e['sample_source'] == 'analytic':
    from simulator import surfaces
    S_true = surfaces.generate_surface(e['sample_category'], seed=int(e['surface_seed']), pixel_size_nm=float(e['pixel_size_nm']))
    sha = hashlib.sha256(S_true.astype('<f4').tobytes()).hexdigest()
    print('surface SHA-256 matches manifest:', sha == e['surface_sha256'])
    print('surface RMSE (nm): %.3f' % metrics.surface_rmse(out['surface'], S_true, y0))
else:
    print('non-analytic surface: true surface not available locally')""")

md("""## Validation summary (50 scans, 10 per class; τ = 0.9752239588496892 from the 40 pooled clean scans)

| Metric | Official baseline | detector_v6 |
|---|---:|---:|
| valid / premature / missed (of 40 degraded) | 16 / 1 / 23 | **26 / 2 / 12** |
| latency mean / median (lines) | 283.2 / 184.0 | **200.25 / 168.5** |
| 5-class macro-F1 | 0.251 | **0.6102** |
| tip-radius RMSE mean / median (classes 1–2, 20 scans, nm) | 12.07 / 9.58 | **6.00 / 4.87** |
| surface RMSE mean / median (34 analytic degraded scans, nm) | 3.64 / 2.58 (baseline recomputed on the same 34) | **3.19 / 1.28** |

Notes: the official full-val baseline surface RMSE over all 40 degraded scans is 3.19 / 1.04 nm;
v6's full-40 surface RMSE is unknown (6 non-analytic degraded scans have no local truth). FAR:
pooled 40 clean scans 2/40 = 5% (matches the protocol); `score.py score` on val alone reports
1/10 = 0.10 (`meets_far_target=false`). The same detector scores 75/9/36 valid/premature/missed,
latency 226.96/126.0, macro-F1 0.5849, radius 5.95/4.67 nm on the 150-scan train split. See
`RESULTS.md` for bootstrap intervals, per-class/per-source breakdowns and τ sensitivity.

To reproduce the full official validation run:

```bash
cd <extracted participant package>
PYTHONPATH="<abs path to submission>" python code/evaluation/score.py run --detector detector_v6:Detector \\
  --scans data/gated/val --manifest data/gated/val/manifest.json --out <new_out_dir> --workers 5
python code/evaluation/score.py calibrate --pred <train_out_dir> --labels data/release/train/manifest_train.json \\
  --pred <new_out_dir> --labels data/release/val/manifest_val.json
python code/evaluation/score.py score --pred <new_out_dir> --labels data/release/val/manifest_val.json --tau 0.9752239588496892
```
Environment: see `requirements.txt` (pandas / scikit-learn / joblib are not in the official
pinned runtime; install them). Blind-test procedure: see the repository README, section 8.""")


def main():
    import matplotlib
    matplotlib.use("Agg")
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"}},
          "cells": []}
    ns = {"__name__": "__main__"}
    exec_n = 0
    os.chdir(HERE)
    for c in cells:
        cell = {"cell_type": c["cell_type"], "metadata": {}, "source": c["source"]}
        if c["cell_type"] == "code":
            exec_n += 1
            src = "".join(c["source"])
            buf = io.StringIO()
            t0 = time.time()
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"<cell {exec_n}>", "exec"), ns)
            text = buf.getvalue()
            outs = []
            if text:
                outs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
            cell["execution_count"] = exec_n; cell["outputs"] = outs
            print(f"cell {exec_n}: {time.time()-t0:.1f}s, {len(text)} chars")
        nb["cells"].append(cell)
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", NB_PATH, "cells", len(nb["cells"]))


if __name__ == "__main__":
    main()
