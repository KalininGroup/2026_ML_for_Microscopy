"""Sample-type recogniser from lines 0-96 only (the blind test removes sample_category).
Usage: python notebooks/sample_type_test.py  (runs on all train scans; the true category
is printed only to check the result, never used as an input).
Types: GRATING (Adry's gate), PORES (holes much deeper than bumps are tall), TALL-ROUND
(steep, consistent lower flanks: T11 gate), THIN (everything else: fibres, DNA, ...).
Each tip number is then used only where its physics applies:
  T7/T7b gratings; T8 pores; T5, T5c, T9, T11 tall-round; T4b/T4c thin. NumPy only."""
import json, sys, collections
import numpy as np
from pathlib import Path
sys.path.insert(0, 'notebooks')
C = Path('cache/rows')
exec(open('notebooks/flank_test.py').read().split("for sid in sys.argv")[0])   # flanks()

def crossings(s, mid):
    a = s - mid; i = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    return i[a[i + 1] > a[i]]                      # rising edges only: their spacing = the period

def kind(sid):
    d = np.load(C / f'{sid}.npz'); t = d['trace'][:97].astype(float); r = d['retrace'][:97].astype(float)
    pix = float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z, axis=1))) / np.sqrt(2)
    med = np.median(z, 0)
    corr = np.median([np.corrcoef(z[y], med)[0, 1] for y in range(97)])
    s = np.convolve(med, np.ones(3) / 3, 'same'); lo, hi = np.percentile(s, 10), np.percentile(s, 90)
    xi = crossings(s, (lo + hi) / 2); sp = np.diff(xi)
    if corr > 0.95 and xi.size >= 6 and sp.size > 2 and sp.std() / sp.mean() < 0.10 and (hi - lo) / max(noise, 1e-6) > 10:
        return 'GRATING'
    down = -np.percentile(z, 0.5); up = np.percentile(z, 99.5)
    if down > 2.0 and down > 5 * max(up, 0.1):
        return 'PORES'
    P = max(5 * noise, 0.3); Pbig = max(3 * P, 0.3 * up)
    f = [v for y in range(97) for v in flanks(z[y], P, Pbig, pix)]
    if len(f) >= 30:
        m = np.median(f); spread = np.percentile(f, 90) / max(np.percentile(f, 10), 1e-6)
        if m < 1.2 and spread < 2.5: return 'TALL-ROUND'
    return 'THIN/OTHER'

m = json.load(open('data/release/train/manifest_train.json')); L = m if isinstance(m, list) else m.get('scans', m)
tab = collections.defaultdict(collections.Counter)
for e in L:
    tab[e['sample_category']][kind(e['scan_id'])] += 1
for cat, c in sorted(tab.items()):
    print(f"{cat:18s} " + "  ".join(f"{k}: {v}" for k, v in c.most_common()))
