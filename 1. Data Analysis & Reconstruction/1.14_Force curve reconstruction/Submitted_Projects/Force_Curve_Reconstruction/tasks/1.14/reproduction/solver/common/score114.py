"""Shared scorer for 1.14. Do not edit; import it.
DEV rows 0-69, BUFFER rows 70-74 (unused), LOCKED rows 75-99 (final test, once, after the finalists are frozen)."""
import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from nsdata import load
N = 150
def curves(seg="Forward", part="dev", _c={}):
    if seg not in _c:
        D = load(seg); _c[seg] = (D["force_nN"], np.arange(D["nx"] * D["ny"]) // D["nx"])
    F, r = _c[seg]
    m = {"dev": r < 70, "locked": r >= 75}[part]
    return F[m], r[m]
def uniform(m):
    return np.unique(np.round(np.linspace(0, N - 1, m)).astype(int))
def errors(R, F):
    """Per-curve errors, % of that curve's full range. All 150 samples count, kept ones included."""
    g = np.ptp(F, axis=1) / 100
    base = lambda A: A[:, :N // 4].mean(1, keepdims=True)
    neg = lambda A: np.clip(base(A) - A, 0, None).sum(1)      # area below the baseline (adhesion-work proxy, sample units)
    return dict(rmse=np.sqrt(((R - F) ** 2).mean(1)) / g, peak=np.abs(R.max(1) - F.max(1)) / g,
                adhesion=np.abs(R.min(1) - F.min(1)) / g, adh_area_rel=100 * np.abs(neg(R) - neg(F)) / neg(F))
def table(R, F, name=""):
    e = errors(R, F)
    print(f"{name:22s} rmse med {np.median(e['rmse']):6.3f} mean {e['rmse'].mean():6.3f} p95 {np.percentile(e['rmse'],95):6.3f} | "
          + " | ".join(f"{k} med {np.median(e[k]):6.3f} p95 {np.percentile(e[k],95):6.3f}" for k in ("peak","adhesion","adh_area_rel")))
    return e
if __name__ == "__main__":
    F, r = curves(); B, _ = curves("Backward"); x = np.arange(N)
    print("dev forward", F.shape, "nan", np.isnan(F).sum(), "argmax idx 5/50/95 %", np.percentile(F.argmax(1), [5, 50, 95]), "argmin", np.percentile(F.argmin(1), [5, 50, 95]))
    print("same-pixel forward vs backward RMS difference, median % of range:", np.median(errors(B, F)["rmse"]).round(3))
    q = F.reshape(-1, 100, N); print("neighbour pixel difference, median %:", np.median(errors(q[:, 1:].reshape(-1, N), q[:, :-1].reshape(-1, N))["rmse"]).round(3))
    for m in (8, 15, 38):
        i = uniform(m); table(np.stack([np.interp(x, i, f[i]) for f in F]), F, f"linear uniform {m}")
