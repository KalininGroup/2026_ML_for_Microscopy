# -*- coding: utf-8 -*-
"""Quick demo: stream one official gated validation scan with detector_v6 and
compare predictions against the public ground truth (val only).

Usage (from this legacy folder, with the extracted challenge package available as in README_v6.md):
  PYTHONPATH="code_v6" python demo_quickstart_v6.py [scan_val_000]

Environment: Python 3.10+, numpy, scipy, pandas, scikit-learn, joblib.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EX / "code"))

from evaluation import metrics, row_container as rc  # noqa: E402
from detector_v6 import Detector  # noqa: E402

TAU = 0.9752239588496892  # official calibrate on 40 public clean scans (train+val), FAR = 2/40 = 5%
R0 = 2.0


def true_radius(e):
    n = 1024; y0 = int(e["onset_line"]); c = int(e["degradation_class"]); tp = e["tip_params"]
    R = np.full(n, R0)
    if c == 1:
        y = np.arange(n)
        R = np.where(y >= y0, np.minimum(R0 + float(tp["rate_nm_per_line"]) * (y - y0),
                                         float(tp["max_radius_nm"])), R0)
    elif c == 2:
        R[y0:] = max(float(tp.get("radius_nm") or R0), float(tp.get("plateau_radius_nm", 0.0) or 0.0))
    return R


def main():
    sid = sys.argv[1] if len(sys.argv) > 1 else "scan_val_000"
    rel = json.load(open(EX / "data/release/val/manifest_val.json", encoding="utf-8"))
    gat = json.load(open(EX / "data/gated/val/manifest.json", encoding="utf-8"))
    e = next(x for x in rel if x["scan_id"] == sid)
    g = next(x for x in gat if x["scan_id"] == sid)
    with rc.open_rows(EX / f"data/gated/val/{g['file']}", g, master=None) as rows:
        info = dict(rows.info)
        det = Detector(info)
        n = rows.shape[0]
        p = np.empty(n); probs = np.empty((n, 5))
        for y in range(n):
            yy, tr, rt = rows.next_line()
            p[y], probs[y] = det.step(yy, tr, rt)
            rows.submit(yy, (p[y], probs[y]))
    out = det.finalize()
    hits = np.flatnonzero(p >= TAU)
    trig = int(hits[0]) if len(hits) else -1
    true_cls = int(e["degradation_class"]); y0 = int(e["onset_line"])
    pred_cls = 0 if trig < 0 else int(1 + np.argmax(probs[-1][1:]))
    print(f"scan {sid}  true class {true_cls}  onset {y0}  D={e['max_abs_D_nm']:.1f} nm")
    print(f"  p_deg max {p.max():.4f} at line {int(p.argmax())};  trigger at tau={TAU}: line {trig}")
    print(f"  predicted class {pred_cls} (true {true_cls});  probability vector {np.round(probs[-1], 3)}")
    if true_cls in (1, 2):
        R_true = true_radius(e)
        print(f"  radius RMSE {metrics.radius_rmse(out['tip_radius_per_line'], R_true, y0):.2f} nm")
    if e["sample_source"] == "analytic":
        tp = WS / "cache" / "truth" / f"val_{sid}.npz"
        if tp.exists():
            S_true = np.load(tp)["surface"]
            print(f"  surface RMSE {metrics.surface_rmse(out['surface'], S_true, y0):.3f} nm")
    else:
        print("  (non-analytic surface: true surface not regenerable locally)")


if __name__ == "__main__":
    main()
