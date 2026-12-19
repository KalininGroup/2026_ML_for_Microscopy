"""Where the RMSD comes from, on the 350 validation crystals: in the plane (visible), in height (invisible), or a wrong arrangement. python errors.py TAG"""
import collections, json, sys
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from solve import ROOT, split, structure
D = {d["id"]: d for d in split()[1]}; R = json.load(open(ROOT / f"outputs/2.08/solve_val{sys.argv[1] if len(sys.argv) > 1 else ''}.json"))
m = StructureMatcher(stol=.5, angle_tol=10, ltol=.3, primitive_cell=False); rows = []
for i, p, e, t, s in R:
    d = D[i]
    if p is None: rows.append((i, d["formula"], len(d["el"]), None)); continue
    T = structure(d["abc"], d["ang"][2], d["el"], d["x"], *d["ang"][:2]); P = structure(p["abc"], p["gam"], p["el"], p["x"])
    if s["rmsA"] is None: rows.append((i, d["formula"], len(d["el"]), None)); continue
    v = (T.volume / len(T)) ** (1 / 3)
    Q = m.get_s2_like_s1(T, P) if len(T) == len(P) else None               # our crystal on the cell and site order of the true one
    if Q is None or len(Q) != len(T): rows.append((i, d["formula"], len(d["el"]), (s["rmsA"], np.nan, np.nan, 0, 0, s["a"]))); continue
    f = Q.frac_coords - T.frac_coords; f -= f.round(); u = f @ T.lattice.matrix; u -= u.mean(0)
    true_h, got_h = np.ptp(d["x"][:, 2]) * d["abc"][2], np.ptp(np.array(p["x"])[:, 2]) * p["abc"][2]
    rows.append((i, d["formula"], len(d["el"]), (s["rmsA"], np.sqrt((u[:, :2] ** 2).sum(1).mean()), np.sqrt((u[:, 2] ** 2).mean()), true_h, got_h, s["a"])))
k = [r for r in rows if r[3]]; A = np.array([r[3] for r in k], float); n = np.array([r[2] for r in k])
print("answers with a match", len(k), "of", len(rows)); print("mean RMSD %.3f median %.3f" % (A[:, 0].mean(), np.median(A[:, 0])))
o = np.isfinite(A[:, 1]); print("in plane: mean %.3f median %.3f | height: mean %.3f median %.3f (%d crystals)" % (A[o, 1].mean(), np.median(A[o, 1]), A[o, 2].mean(), np.median(A[o, 2]), o.sum()))
print("share of the summed RMSD held by the worst crystals:", {q: round(float(np.sort(A[:, 0])[::-1][:q].sum() / A[:, 0].sum()), 2) for q in (10, 20, 35, 70, 100)})
b = A[:, 0] > .25; print("above .25 A:", b.sum(), "| in-plane error dominates:", int((b & (A[:, 1] > A[:, 2])).sum()), "| height dominates:", int((b & (A[:, 1] <= A[:, 2])).sum()))
print("mean if height were perfect %.3f, if plane were perfect %.3f" % (A[o, 1].mean(), A[o, 2].mean()))
for q in sorted(set(n)): print(q, "atoms:", (n == q).sum(), "crystals, mean RMSD %.3f, in plane %.3f, height %.3f" % tuple(np.nanmean(A[n == q, :3], 0)))
for j in np.argsort(-A[:, 0])[:30]: print(k[j][0][:24], k[j][1], k[j][2], "rmsd %.2f plane %.2f height %.2f | thickness true %.2f ours %.2f | a err %.2f" % k[j][3])
