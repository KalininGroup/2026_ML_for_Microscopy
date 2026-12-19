"""Lines of the 40 Nanosurf silicon scans that do not fit their neighbours. Run from the repo root, isolated (untrusted data):
conda run -n microhack python -I results/track_q/line_check_real.py <data folder>

No label exists: this shows how often the warning would appear on real scans, not whether it is right."""
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from copilot.quality import nhf
from copilot.quality.line_check import LineCheck

total = lines = 0
for path in nhf.list_files(Path(sys.argv[1])):
    d = nhf.load_nhf(path)
    T, R, check, found = d["height_trace"], d["height_retrace"], LineCheck(), []
    for y in range(len(T)):
        n = check.step(SimpleNamespace(line=y, height_trace=T[y], height_retrace=R[y]))
        if n is not None:
            jump = [float(np.median(X[n] - 0.5 * (X[n - 1] + X[n + 1]))) for X in (T, R)]
            found.append(f"line {n} (offset {check.score[0]:.1f}, shape {check.score[1]:.1f}; {jump[0]:+.2f} / {jump[1]:+.2f} nm)")
    total, lines = total + len(found), lines + len(T)
    if found:
        print(d["name"], "; ".join(found), flush=True)
print(f"{total} of {lines} lines flagged")
