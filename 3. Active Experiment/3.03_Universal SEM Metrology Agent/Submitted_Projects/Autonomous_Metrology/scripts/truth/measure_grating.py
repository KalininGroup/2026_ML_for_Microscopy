"""True grating duty, seed 1. Every tooth edge has a dark dip (shadow) next to it; on the tooth side the dip rises steeply to
the tooth's bright rim, on the trench side it rises slowly. Edge = steep side of each dip.
Side of the tooth: the one that rises higher and faster.
A: halfway between the dip bottom and the top of the steep rise. B: steepest change. Pitch: mean spacing of same-side edges.
Profiles: median down 6 blocks of rows (top 150 rows skipped)."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def steep(g, k):
    y0, y1, y2 = np.abs(g[k - 1:k + 2]); den = y0 - 2 * y1 + y2
    return k + 0.5 * (y0 - y2) / den if den else float(k)

d = Path('runs/truth/photonic/1'); out = {}
for r in map(json.loads, (d / 'shots.jsonl').read_text().splitlines()):
    a = load = None
    from microscopy.instrument.fixtures import load_u16
    a = load_u16(d / f"{r['name']}.png").astype(float); px = r['readouts']['pixel'] * 1e6
    res = {"A": [], "B": []}
    for blk in np.array_split(np.arange(150, 768), 6):
        s = gaussian_filter1d(np.median(a[blk], 0), 1.0); g = np.gradient(s)
        span = np.percentile(s, 95) - np.percentile(s, 5)
        dips, _ = find_peaks(-s, prominence=0.35 * span, distance=15)
        dips = dips[(dips > 25) & (dips < 999) & (s[dips] < np.percentile(s, 5) + 0.25 * span)]  # real shadows are deep
        for m, acc in res.items():
            L, R = [], []  # tooth's left edges (tooth to the right of the dip) and right edges
            for k in dips:
                rl, rr = s[k - 20:k].max() - s[k], s[k + 1:k + 21].max() - s[k]
                gl, gr = -g[k - 20:k].min(), g[k + 1:k + 21].max()   # steepness on each side
                right_side = gr > gl
                if right_side:
                    top = k + 1 + int(np.argmax(s[k + 1:k + 21])); kk = k + int(np.argmax(g[k:top + 1]))
                else:
                    top = k - 20 + int(np.argmax(s[k - 20:k])); kk = top + int(np.argmin(g[top:k + 1]))
                if m == "B":
                    x = steep(g, kk)
                else:
                    lv = (s[k] + s[top]) / 2; i0, i1 = sorted((k, top))
                    seg = s[i0:i1 + 1]; j = i0 + np.flatnonzero(np.diff(np.sign(seg - lv)))[0]
                    x = j + (s[j] - lv) / (s[j] - s[j + 1])
                (L if right_side else R).append(x)
            L, R = np.array(L), np.array(R)
            pitch = np.mean(np.r_[np.diff(L), np.diff(R)][np.r_[np.diff(L), np.diff(R)] > 50])
            w = [rr - l for l in L for rr in R if 0 < rr - l < pitch]
            acc.append((np.mean(w) * px, pitch * px, np.mean(w) / pitch, len(w)))
    o = {m: np.array(v) for m, v in res.items()}
    out[r['name']] = {m: v.mean(0).tolist() for m, v in o.items()}
    print(f"{r['name']:24s}" + "  ".join(f"{m}: tooth {v[:,0].mean():.4f} um pitch {v[:,1].mean():.4f} um duty {v[:,2].mean():.4f}±{v[:,2].std():.4f} ({int(v[:,3].mean())} teeth)" for m, v in o.items()))
Path('runs/truth/grating_seed1.json').write_text(json.dumps(out, indent=1))
