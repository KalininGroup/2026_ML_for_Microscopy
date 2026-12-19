"""True MEMS finger width and narrow gap from 14 um-wide sandbox views (fingers run left-right).

Profile down the image (median over a block of columns). Edges found two ways, on the steep outer side of each finger:
A: where brightness crosses halfway between the gap floor and the finger interior; B: steepest change (sub-pixel).
Also: inner end of the bright rim (alternative edge definition). 8 column blocks give the spread.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from microscopy.instrument.fixtures import load_u16


def cross(p, i0, i1, level):
    """sub-pixel index where p crosses level between i0 and i1 (searching from i0 toward i1)."""
    step = 1 if i1 > i0 else -1
    for i in range(i0, i1, step):
        a, b = p[i] - level, p[i + step] - level
        if a == 0: return float(i)
        if a * b < 0: return i + step * a / (a - b)
    return np.nan

def steepest(g, i0, i1):
    lo, hi = sorted((i0, i1)); k = lo + int(np.argmax(np.abs(g[lo:hi])))
    y0, y1, y2 = np.abs(g[k - 1:k + 2])
    return k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) else float(k)

def fingers(p):
    """[(top, bottom)] index ranges of the two fingers: rough, from the smoothed profile."""
    s = gaussian_filter1d(p, 6); thr = (np.percentile(s, 20) + np.percentile(s, 80)) / 2
    on = np.r_[False, s > thr, False]; e = np.flatnonzero(np.diff(on.astype(int)))
    runs = [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a > 150]
    return runs

rows = []
d = Path('runs/truth/soimems/1')
for r in map(json.loads, (d / 'shots.jsonl').read_text().splitlines()):
    a = load_u16(d / f"{r['name']}.png").astype(float); px = r['readouts']['pixel'] * 1e6
    res = {"A": [], "B": [], "rim": []}
    for blk in np.array_split(np.arange(1024), 8):
        p = np.median(a[:, blk], 1); g = np.gradient(gaussian_filter1d(p, 1.0))
        f = fingers(p)
        if len(f) != 2: break
        (t1, b1), (t2, b2) = f
        floor = np.median(p[b1 + 25:t2 - 25])
        edges = {}
        for name, (t, b) in (("f1", (t1, b1)), ("f2", (t2, b2))):
            mid = (t + b) // 2; inner = np.median(p[t + 40:b - 40]); lvl = (inner + floor) / 2
            peak_t, peak_b = t - 12 + int(np.argmax(p[t - 12:t + 25])), b - 25 + int(np.argmax(p[b - 25:b + 12]))
            # A: from the rim peak outward to the first crossing of lvl; B: steepest change between rim peak and outside
            edges[name] = {"A": (cross(p, peak_t, peak_t - 30, lvl), cross(p, peak_b, peak_b + 30, lvl)),
                           "B": (steepest(g, peak_t - 15, peak_t + 1), steepest(g, peak_b, peak_b + 16)),
                           # rim's inner end: halfway between rim shelf and interior, going inward from the peak
                           "rim": (cross(p, peak_t + 4, mid, (np.median(p[peak_t + 4:peak_t + 12]) + inner) / 2),
                                   cross(p, peak_b - 4, mid, (np.median(p[peak_b - 12:peak_b - 4]) + inner) / 2))}
        for m, acc in res.items():
            w1 = edges["f1"][m][1] - edges["f1"][m][0]; w2 = edges["f2"][m][1] - edges["f2"][m][0]
            gap = edges["f2"][m][0] - edges["f1"][m][1]
            acc.append((w1 * px, w2 * px, gap * px))
    if not res["A"]:
        print(r['name'], 'fingers not found'); continue
    out = {m: np.array(v) for m, v in res.items()}
    rows.append((r['name'], out))
    print(f"{r['name']:28s}" + "  ".join(f"{m}: w1 {v[:,0].mean():.4f}±{v[:,0].std():.4f} w2 {v[:,1].mean():.4f}±{v[:,1].std():.4f} gap {v[:,2].mean():.4f}±{v[:,2].std():.4f}" for m, v in out.items()))
Path('runs/truth/mems_seed1.json').write_text(json.dumps({n: {m: v.mean(0).tolist() for m, v in o.items()} for n, o in rows}, indent=1))
for m in ("A", "B", "rim"):
    W = np.concatenate([np.r_[o[m][:, 0], o[m][:, 1]] for _, o in rows]); G = np.concatenate([o[m][:, 2] for _, o in rows])
    print(f"ALL {m}: width {W.mean():.4f} um (sd {W.std():.4f}, n {len(W)}), gap {G.mean():.4f} um (sd {G.std():.4f})")
