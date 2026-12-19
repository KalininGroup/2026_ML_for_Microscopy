"""Real curves and maps for the figures and the video. Development rows 0-69 only. Writes results/examples.json.
Every rebuilt curve comes from a model that never saw its row block. The example curves are the ones with the
median error in their group, so they are typical and not the best ones.   python results/examples.py"""
import json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(1, str(HERE.parent / "new_material"))
import numpy as np, reproduce as P
S = P.S; F, r = S.curves("Forward", "dev"); M = 15; lin = P.METHODS["straight lines"]
R = {"linear": np.empty_like(F), "ours": np.empty_like(F)}; pos = np.empty((len(F), M), int)
for k in range(7):
    tr = (r < 10 * k - 5) | (r >= 10 * k + 15); te = r // 10 == k
    i = P.a.positions(M, F[tr]); R["ours"][te] = P.a.fit_predict(F[tr], F[te][:, i], i); pos[te] = i
    u = S.uniform(M); R["linear"][te] = lin[1](F[tr], F[te][:, u], u)
E = {n: S.errors(x, F) for n, x in R.items()}; adh = -F.min(1); typical = lambda ix, e: int(ix[np.argsort(e[ix])[len(ix) // 2]])
rd = lambda v, n=2: np.round(np.asarray(v, float), n).tolist(); o = {"curves": {}}
for nm, sel in (("sticky", adh > np.median(adh)), ("less sticky", adh <= np.median(adh))):
    j = typical(np.flatnonzero(sel), E["ours"]["rmse"]); o["curves"][nm] = dict(curve=j, row=int(r[j]), full=rd(F[j]), ours_points=pos[j].tolist(), even_points=u.tolist(), linear=rd(R["linear"][j]), ours=rd(R["ours"][j]),
        error_linear=round(float(E["linear"]["rmse"][j]), 2), error_ours=round(float(E["ours"]["rmse"][j]), 2))
o["sample_curves"] = rd(F[np.linspace(37, len(F) - 1, 36).astype(int)], 1)          # evenly picked over the map, not selected
o["adhesion_map_nN"] = {"full": rd(adh.reshape(70, 100), 1), "linear": rd(-R["linear"].min(1).reshape(70, 100), 1), "ours": rd(-R["ours"].min(1).reshape(70, 100), 1)}
# the loss: the SIMPLE learned version (one Gaussian, even points) trained on one material, tested on the other, as in new_material/stress.py
import lib as D
Z = (F - F[:, :37].mean(1, keepdims=True)) / np.ptp(F, axis=1)[:, None]; c = Z[[adh.argmin(), adh.argmax()]]
for _ in range(50): lab = ((Z[:, None] - c) ** 2).sum(2).argmin(1); c = np.stack([Z[lab == k].mean(0) for k in (0, 1)])
B = np.full_like(F, np.nan)
for tr, te in D.folds(r):
    g = D.G(F[tr & (lab == 0)], r[tr & (lab == 0)], M, "u"); B[te & (lab == 1)] = g.pred(F[te & (lab == 1)][:, g.idx])
ix = np.flatnonzero(lab == 1); e = np.full(len(F), np.nan); e[ix] = S.errors(B[ix], F[ix])["rmse"]; j = typical(ix, e)
print("check against new_material.json: linear, simple =", np.median(E["linear"]["rmse"][ix]).round(2), np.median(e[ix]).round(2))
o["new_material_curve"] = dict(curve=j, row=int(r[j]), full=rd(F[j]), points=u.tolist(), linear=rd(R["linear"][j]), simple=rd(B[j]), error_linear=round(float(E["linear"]["rmse"][j]), 2), error_simple=round(float(e[j]), 2))
o["note"] = "nN against sample number (150 per curve). Development rows 0-69 of the nanosurf 2.0.7 example map (MIT licence)"
(HERE / "examples.json").write_text(json.dumps(o) + "\n"); print((HERE / "examples.json").stat().st_size, "bytes", {k: (v["curve"], v["error_linear"], v["error_ours"]) for k, v in o["curves"].items()}, o["new_material_curve"]["error_linear"], o["new_material_curve"]["error_simple"])
