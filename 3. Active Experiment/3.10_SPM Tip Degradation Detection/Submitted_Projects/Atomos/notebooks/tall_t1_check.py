"""T1 on TALL-feature scans only (beads, bacteria): is it safe for the alarm there?
Usage: python notebooks/tall_t1_check.py scan_train_022 scan_train_027 ...
Gate (from lines 0-96 only): 90th percentile of bump prominence > 6 nm (tall) AND >= 3 bumps per line (dense, so feature-size variation averages out) (fibres
and DNA are 1-2 nm tall, so they are shut out; their slanted crossings are what made T1
false-alarm). T1 per line as in section 5.2 (averaged trace + retrace, R = w^2/(4h),
10th percentile over the last W lines), every 2nd line; robust z vs lines 0-96, capped
at +-5; CUSUM S = max(0, S + z - 1). Prints the gate value and, for lines >= 103, the
max of S (clean: sets tau) and the first line where S exceeds 20 / 50 / 100. NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def bumps(z, P):
    s = np.convolve(z, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    out = []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        prom = h - max(s[l0:k + 1].min(), s[k:r0 + 1].min())
        if prom < P: continue
        lv = h - prom / 2
        lb = np.where(s[:k] < lv)[0]; rb = np.where(s[k + 1:] < lv)[0]
        if lb.size and rb.size: out.append((prom, ((k + 1 + rb[0]) - lb[-1]) ** 2 / (4 * prom)))
    return out

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    lines = list(range(0, 1024, 2)); B = {y: bumps(z[y], P) for y in lines}
    proms = [p for y in lines if y < 97 for p, _ in B[y]]
    gate = float(np.percentile(proms, 90)) if proms else 0.0
    per_line = len(proms) / 49.0                       # bumps per baseline line (every 2nd line of 0-96)
    W = 8 if pix == 1 else 4
    ys, v = [], []
    for y in lines:
        pool = [rr for yy in lines if y - W < yy <= y for _, rr in B[yy]]
        if len(pool) >= 3: ys.append(y); v.append(np.log(np.percentile(pool, 10)))
    ys = np.array(ys); v = np.array(v); b = v[ys < 97]
    tp = json.loads(str(d['tip_params']))
    if b.size < 8: print(f"{sid} c{cls} {pix:.0f}nm | gate {gate:5.1f} nm | no baseline"); continue
    zz = np.clip((v - np.median(b)) / max(1.4826 * np.median(np.abs(b - np.median(b))), 0.02), -5, 5)
    S = 0.0; Smax = 0.0; first = {20: -1, 50: -1, 100: -1}
    for y, zv in zip(ys, zz):
        S = max(0.0, S + zv - 1)
        if y >= 103:
            Smax = max(Smax, S)
            for lev in first:
                if first[lev] < 0 and S > lev: first[lev] = int(y)
    tag = ("TALL" if gate > 6 else "thin") + (" dense" if per_line >= 3 else " sparse")
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} | gate {gate:5.1f} nm, {per_line:4.1f} bumps/line {tag} | S max {Smax:6.0f} | first S>20/50/100: {first[20]}/{first[50]}/{first[100]} | {str(tp)[:45]}", flush=True)
