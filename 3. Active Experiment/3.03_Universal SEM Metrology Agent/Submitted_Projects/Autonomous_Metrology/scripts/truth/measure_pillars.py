"""True pillar diameter, seed 1, from zoomed-in sandbox views (metalens test lattice, 4 um wide, 2.5 kV ETD).

    PYTHONPATH=src uv run python scripts/truth/measure_pillars.py      (pictures in runs/truth/metalens/1, from scout.py)

128 rays from each pillar's centre. Outer edge: A halfway between ring and background, B steepest fall.
Inner edge of the bright ring (grey top face): halfway between ring and centre level.
A picture with no pillars (pillars_0 came out blank) is reported and skipped.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import center_of_mass, gaussian_filter, label, map_coordinates

from microscopy.instrument.fixtures import load_u16


def sub(p, i, lvl):
    a, b = p[i] - lvl, p[i + 1] - lvl
    return i + a / (a - b) if a != b else float(i)

def steep(g, k):
    y0, y1, y2 = np.abs(g[k - 1:k + 2]); den = y0 - 2 * y1 + y2
    return k + 0.5 * (y0 - y2) / den if den else float(k)


out = {}
d = Path('runs/truth/metalens/1')
th = np.linspace(0, 2 * np.pi, 128, endpoint=False)
for r in map(json.loads, (d / 'shots.jsonl').read_text().splitlines()):
    a = load_u16(d / f"{r['name']}.png").astype(float); px = r['readouts']['pixel'] * 1e9
    bg = np.median(a); ring = a > bg + 0.6 * (a.max() - bg)
    lab, n = label(ring)
    if n < 5: print(r['name'], 'no pillars'); continue
    D = {"A": [], "B": [], "top": []}
    for k in range(1, n + 1):
        cy, cx = center_of_mass(lab == k)
        if (lab == k).sum() < 300 or not (60 < cx < 964 and 150 < cy < 708): continue  # whole rings, not in stale rows
        t = np.arange(0, 60, 0.25)
        P = map_coordinates(gaussian_filter(a, 0.8), [cy + np.outer(np.sin(th), t), cx + np.outer(np.cos(th), t)], order=1)
        rA, rB, rT = [], [], []
        for p in P:
            g = np.gradient(p); kf = int(np.argmax(-g[40:])) + 40  # steepest fall outward = outer edge
            lv = (p[kf - 12:kf - 4].mean() + np.median(p[-30:])) / 2
            j = kf
            while j < len(p) - 2 and p[j + 1] > lv: j += 1
            while j > 0 and p[j] < lv: j -= 1
            rA.append(sub(p, j, lv) * 0.25); rB.append(steep(g, kf) * 0.25)
            ki = int(np.argmax(g[:kf - 4]))  # steepest rise from the grey centre to the ring
            lv2 = (p[:ki - 6].mean() + p[ki + 4:kf - 4].mean()) / 2 if ki > 10 else np.nan
            j = ki
            while j > 0 and p[j] > lv2: j -= 1
            rT.append(sub(p, j, lv2) * 0.25 if np.isfinite(lv2) else np.nan)
        for m, v in (("A", rA), ("B", rB), ("top", rT)):
            v = np.array(v); D[m].append(2 * np.nanmedian(v) * px)
    D = {m: np.array(v) for m, v in D.items()}
    out[r['name']] = {m: [float(v.mean()), float(v.std()), len(v)] for m, v in D.items()}
    print(f"{r['name']:24s}" + "  ".join(f"{m}: {v.mean():.1f}±{v.std():.1f} nm (n {len(v)})" for m, v in D.items()))
Path('runs/truth/pillars_seed1.json').write_text(json.dumps(out, indent=1))
