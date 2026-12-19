"""Guarded C3 current post-fit with the image posterior as prior."""
import copy, numpy as np
from . import l3_current_fast as F
from scipy.optimize import least_squares
SIGS = [1e-6, 1e-7, 1e-8, 5e-9, 3e-9, 2e-9, 1e-9]; GUARD = 1e-8; N_READS = 68
_FM = None
def model():
    global _FM
    if _FM is None: _FM = F.Model()
    return _FM
def postfit(sub, cur):
    fm = model(); keys = [tuple(k) for k in fm.keys]; des, y = np.array(cur["design"]), np.array(cur["log_ratio"])
    assert len(des) == N_READS and sub["level"] == "L2"
    idx = [i for i, k in enumerate(keys) if k[0] == "c3_lens" and k[1] in ("z_mm", "half_width_mm", "gain")]
    u0 = np.array([(sub["estimates"][keys[i][0]][keys[i][1]][0] - fm.base[i]) / fm.prior[i] for i in idx])
    def full(v):
        u = np.zeros(len(keys)); u[idx] = v; return u
    s0 = np.array([max(abs(sub["estimates"][keys[i][0]][keys[i][1]][1]) / fm.prior[i], 1e-6) for i in idx])
    res = lambda v, nz: np.r_[(fm.pred(full(v), des) - y) / nz, (v - u0) / s0]
    jac = lambda v, nz: np.r_[F.jac_pred(fm, full(v), des)[:, idx] / nz, np.diag(1 / s0)]
    v = u0.copy()
    for nz in SIGS:
        v = least_squares(res, v, jac=jac, args=(nz,), method="trf", max_nfev=200, xtol=1e-15, ftol=1e-15, gtol=1e-15).x
    rms = float(np.sqrt(np.mean((fm.pred(full(v), des) - y) ** 2))); info = dict(data_rms=rms, guard_fired=bool(rms > GUARD))
    out = copy.deepcopy(sub)
    if not info["guard_fired"]:
        Jt = jac(v, SIGS[-1]); sd = np.sqrt(np.diag(np.linalg.inv(Jt.T @ Jt)))
        for j, i in enumerate(idx):
            out["estimates"][keys[i][0]][keys[i][1]] = [float(fm.base[i] + v[j] * fm.prior[i]), float(sd[j] * fm.prior[i])]
            out.setdefault("identifiability", {})[f"{keys[i][0]}.{keys[i][1]}"] = "well" if sd[j] < 0.1 else ("coarse" if sd[j] < 0.5 else "not")
    out["acquisitions"] = int(sub.get("acquisitions", 0)) + N_READS
    return out, info
