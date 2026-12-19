"""T11 lower-flank slope, line by line (alarm safety check), for damage_notes.md.
Usage: python notebooks/flank_alarm_check.py scan_train_069 scan_train_022 ...
Causal: at line y, ratio(y) = median flank slope over the last W lines (W = 60 at
1 nm/px, 30 at 5 nm/px; >= 30 flank values) / median over lines 0-96 (>= 30 values).
Also prints the candidate gate values from lines 0-96: spread of flank slopes (90th / 10th percentile), flank values per line and the median slope.
Prints the max ratio over lines >= 103 (clean: sets tau) and the first line where the
ratio exceeds 1.3 / 1.5 / 1.8. NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
C = Path('cache/rows')
exec(open(Path(__file__).parent / 'flank_test.py').read().split("for sid in sys.argv")[0])

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    Pbig = max(3 * P, 0.3 * np.percentile(z[:97], 99.5))
    F = [flanks(z[y], P, Pbig, pix) for y in range(1024)]
    base = [f for y in range(97) for f in F[y]]
    if len(base) < 30: print(f"{sid} c{cls}: no baseline ({len(base)})"); continue
    b = np.median(base); W = 60 if pix == 1 else 30
    spread = np.percentile(base, 90) / max(np.percentile(base, 10), 1e-6)
    per_line = len(base) / 97.0
    ratio = np.full(1024, np.nan)
    for y in range(103, 1024):
        win = [f for yy in range(max(0, y - W + 1), y + 1) for f in F[yy]]
        if len(win) >= 30: ratio[y] = np.median(win) / b
    rm = np.nanmax(ratio) if np.isfinite(ratio).any() else np.nan
    first = [int(np.argmax(np.nan_to_num(ratio, nan=0) > lev)) if np.nanmax(np.nan_to_num(ratio, nan=0)) > lev else -1 for lev in (1.4, 1.6, 2.0)]
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} | gate: spread {spread:.2f}, flanks/line {per_line:.1f}, median slope {b:.2f} | max ratio {rm:.2f} | first >1.4/1.6/2.0: {first[0]}/{first[1]}/{first[2]}", flush=True)
