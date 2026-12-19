import json, math
import numpy as np
D = json.load(open("results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/exp8_s390.json"))
T = np.array(D["T"]); C = np.array(D["C"])
print("true", len(T), "cand", len(C))
tol = 0.5 * T[:, 2] + 5
dist = np.hypot(C[:, None, 0] - T[None, :, 0], C[:, None, 1] - T[None, :, 1])
hit = dist <= tol[None, :]
cand_hit = hit.any(1)
print("candidates matching a true wanted:", int(cand_hit.sum()), "true wanted with any candidate:", int(hit.any(0).sum()))
# among all candidates: eq / aspect / z of matched vs unmatched
for name, mk in (("matched", cand_hit), ("unmatched", ~cand_hit)):
    c = C[mk]
    print(name, len(c), "z quantiles", np.percentile(c[:, 4], [10, 25, 50, 75, 90]).round(1),
          "eq q", np.percentile(c[:, 2], [10, 50, 90]).round(0), "asp q", np.percentile(c[:, 3], [10, 50, 90]).round(2))
# precision / recall vs z threshold with size filter
for zt in (4, 5, 6, 7, 8, 10, 12, 15):
    for use_filter in (False, True):
        mk = C[:, 4] < -zt
        if use_filter:
            mk &= (C[:, 2] > 36) & (C[:, 2] < 132) & (C[:, 3] < 2.0)
        sel = np.where(mk)[0]
        tp_true = set()
        tp = 0
        for i in sel:
            js = np.where(hit[i])[0]
            for j in js:
                if j not in tp_true:
                    tp_true.add(j); tp += 1; break
        prec = tp / max(len(sel), 1); rec = tp / len(T)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        print("z<-%d filter=%d  n=%d tp=%d prec=%.2f rec=%.2f f1=%.2f" % (zt, use_filter, len(sel), tp, prec, rec, f1))
# truth: how many true wanted have a candidate with z< -4 at any size
print("true diam quantiles", np.percentile(T[:, 2], [10, 50, 90]).round(0))
# recall by true diameter
for lo, hi in ((40, 60), (60, 80), (80, 120)):
    mk = (T[:, 2] >= lo) & (T[:, 2] < hi)
    print("diam", lo, hi, "n", int(mk.sum()), "with candidate", int((hit.any(0) & mk).sum()))
