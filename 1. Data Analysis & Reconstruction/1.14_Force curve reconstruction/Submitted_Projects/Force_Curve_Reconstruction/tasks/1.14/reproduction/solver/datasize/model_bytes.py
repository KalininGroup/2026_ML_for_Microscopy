# /// script
# requires-python = "==3.12.*"
# dependencies = ["nanosurf==2.0.7", "numpy>=2.3,<2.6", "scipy==1.18.1", "h5py==3.16.0"]
# ///
"""How many bytes does the final method (a/a.py, 8-part mixture, 15 points) need as a stored model?
Development rows 0-69 only (7,000 Forward curves). Nothing is scored on rows 75-99.

    uv run datasize/model_bytes.py      writes datasize/model_bytes.json  (about 1 minute)

The model needs, per component: its weight, the mean curve (150 values) and the covariance of every sample with the 15 kept samples (150 x 15).
The 15 x 15 block among the kept samples is a part of that 150 x 15 block. We store all of it as float32, rebuild the prediction from the stored
float32 numbers only, and check that it gives the same curves as a/a.py (float64) before counting the bytes."""
import json, os, pathlib, sys, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "2")
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path[:0] = [str(ROOT / d) for d in ("common", "a")]
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import a
import score114 as S

F, r = S.curves("Forward", "dev"); assert r.max() < 70 and len(F) == 7000
M = 15; idx = np.sort(np.asarray(a.positions(M, F)))
# the noise level a.fit_predict picks on 4 inner blocks of the training curves (same code as a._fit_predict)
n = len(F); E = {g: np.empty(n) for g in a.SIG}
for b in np.array_split(np.arange(n), 4):
    G = a.Gauss(F[np.setdiff1d(np.arange(n), b)], 8)
    for g in a.SIG: E[g][b] = np.sqrt(((G.predict(F[np.ix_(b, idx)], idx, g) - F[b]) ** 2).mean(1)) / a.rng_(F[b])
sig = min(a.SIG, key=lambda g: np.median(E[g])); G = a.Gauss(F, 8)
store = dict(idx=idx.astype(np.uint8), sigv=np.float32(sig * G.v), w=np.array([c[0] / G.tot for c in G.comp], "f4"),
             mu=np.stack([c[1] for c in G.comp]).astype("f4"), cidx=np.stack([c[2][:, idx] for c in G.comp]).astype("f4"))
nbytes = sum(v.nbytes for v in store.values())

def predict(Y):
    mu = store["mu"].astype(float); ci = store["cidx"].astype(float); w = store["w"].astype(float); i = store["idx"].astype(int); sv = float(store["sigv"])
    out = []; L = []
    for k in range(len(w)):
        cf = cho_factor(ci[k][i] + sv * np.eye(len(i)), lower=True); d = Y - mu[k][i]; al = cho_solve(cf, d.T)
        out.append(mu[k] + (ci[k] @ al).T); L.append(np.log(w[k]) - np.log(np.diag(cf[0])).sum() - .5 * (d.T * al).sum(0))
    L = np.array(L); p = np.exp(L - L.max(0)); p /= p.sum(0); R = sum(pk[:, None] * o for pk, o in zip(p, out)); R[:, i] = Y; return R

T = F[::7]; ref = G.predict(T[:, idx], idx, sig); got = predict(T[:, idx])
e_ref = S.errors(ref, T)["rmse"]; e_got = S.errors(got, T)["rmse"]; diff = float(np.abs(e_ref - e_got).max())
assert diff < 0.01, diff
o = dict(points=M, components=len(G.comp), floats_per_component=1 + 150 + 150 * M, dtype="float32", positions_bytes=int(store["idx"].nbytes), noise_scalar_bytes=4,
         final_method_total_bytes=int(nbytes), kilobytes=round(nbytes / 1e3, 2), rows_used="development rows 0-69, 7,000 Forward curves",
         check=dict(curves_checked=len(T), median_curve_error_float64=round(float(np.median(e_ref)), 4), median_curve_error_from_stored_float32=round(float(np.median(e_got)), 4),
                    largest_difference_of_one_curve_pct_points=round(diff, 5)),
         note="payload only: weights, means, covariance columns, positions, one noise scalar. No file header.")
assert o["final_method_total_bytes"] == len(G.comp) * (1 + 150 + 150 * M) * 4 + M + 4, o
(HERE / "model_bytes.json").write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o, indent=1))
