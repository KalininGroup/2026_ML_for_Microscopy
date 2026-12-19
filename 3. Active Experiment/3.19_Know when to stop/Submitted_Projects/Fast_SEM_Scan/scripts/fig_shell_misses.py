"""Figure: what the main (starter-only, outer) models miss on the fast scan of the two Q980_9h_AC Overviews.

    .venv/Scripts/python.exe scripts/fig_shell_misses.py     # results/e16_shells/missed_9h_overviews.png

Left: slow BSE image. Right: the same with labelled carbide missed by at least two of the three trainings on the
fast scan in red, and the label edge in yellow. Upper half of the 1024 crop. Diagnosis after all decisions; uses
held-out labels (listed in logs/held_out_looks_timeline.md once added).
"""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = []
for roi in ("Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella"):
    maps = [np.load(ROOT / f"cache/probs/outer_Q980_9h_AC/seed{s}/{roi}__bse_low.npy").astype(np.float32) > 0.5
            for s in range(3)]
    pred = np.sum(maps, 0) >= 2
    lab = np.load(ROOT / f"data/processed/labels/{roi}.npy") > 0
    a = cv2.cvtColor(np.load(ROOT / f"data/processed/images/{roi}__bse_high.npy"), cv2.COLOR_GRAY2BGR)
    o = a.copy()
    contours, _ = cv2.findContours(lab.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, contours, -1, (0, 220, 255), 1)
    o[lab & ~pred] = (0, 0, 255)
    print(roi, f"missed {100 * (lab & ~pred).mean():.2f} points of area, false carbide {100 * (pred & ~lab).mean():.2f}")
    rows.append(np.hstack([a[:560], np.full((560, 8, 3), 255, np.uint8), o[:560]]))
cv2.imwrite(str(ROOT / "results/e16_shells/missed_9h_overviews.png"),
            np.vstack([rows[0], np.full((8, rows[0].shape[1], 3), 255, np.uint8), rows[1]]))
