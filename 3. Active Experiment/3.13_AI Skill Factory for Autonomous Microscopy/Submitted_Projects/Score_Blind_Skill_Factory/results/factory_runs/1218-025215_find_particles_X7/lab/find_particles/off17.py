import json
import numpy as np
D = json.load(open("results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/exp11_s390.json"))
T = np.array(D["T"]); C = np.array(D["C"])
tol = 0.5 * T[:, 2] + 5
dist = np.hypot(C[:, None, 0] - T[None, :, 0], C[:, None, 1] - T[None, :, 1])
hit = dist <= tol[None, :]
ch = hit.any(1)
print("cand", len(C), "matched cand", int(ch.sum()), "true with cand", int(hit.any(0).sum()), "of", len(T))
for name, mk in (("matched", ch), ("unmatched", ~ch)):
    c = C[mk]
    print(name, len(c), "z q", np.percentile(c[:, 4], [10, 50, 90]).round(1), "d_mf q", np.percentile(c[:, 7], [10, 50, 90]).round(0),
          "eq q", np.percentile(c[:, 2], [10, 50, 90]).round(0), "interior frac", c[:, 6].mean().round(2), "weak frac", c[:, 5].mean().round(2))
# sweeps: z threshold x eq window
best = []
for zt in (4.5, 5, 5.5, 6, 7, 8):
    for lo, hi in ((36, 132), (40, 120), (44, 110), (48, 100)):
        mk = (C[:, 4] < -zt) & (C[:, 2] >= lo) & (C[:, 2] <= hi) & (C[:, 6] > 0) & (C[:, 3] < 2.0)
        sel = np.where(mk)[0]
        used = set(); tp = 0
        for i in sel:
            for j in np.where(hit[i])[0]:
                if j not in used:
                    used.add(j); tp += 1; break
        prec = tp / max(len(sel), 1); rec = tp / len(T); f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        best.append((f1, zt, lo, hi, len(sel), tp))
for b in sorted(best, reverse=True)[:8]:
    print("f1 %.3f z<-%.1f eq[%d,%d] n=%d tp=%d" % b)
# true wanted: distribution of their own d_mf at the nearest candidate
j = np.where(hit.any(0))[0]
print("true diam of those with a candidate (q10,50,90)", np.percentile(T[j, 2], [10, 50, 90]).round(0), "all", np.percentile(T[:, 2], [10, 50, 90]).round(0))
ratio = []
for jj in j:
    i = np.where(hit[:, jj])[0]
    i = i[np.argmin(C[i, 4])]
    ratio.append(C[i, 2] / T[jj, 2])
print("eq / true diameter of matched (q10,50,90)", np.percentile(ratio, [10, 50, 90]).round(2))
