"""Fit one candidate cascade to one observed map: profiled misfit, minimised over the instrument parameters.

Three kinds of instrument parameters, three treatments:
  * linear ones are profiled in closed form: the per-column scale (set point, jitter, glitches) and the transmission
    x tip DOS, written as a free Legendre series tau(V) of degree 5 (it contains the generator's
    exp(kappa V/100)(1 + c1 V + c2 V^2) to ~1e-7) -> objective.varpro. No local minima from them;
  * the gate map (V_cnp, lever arm, c_nl) acts only through the nearest theory filling: table search + exact local
    refinement (gatemap.py);
  * the rest (bias offset, tip gating, T, lock-in, Gaussian broadening, nu smear, c weight) by bounded least squares,
    from two starts of the broadening-like ones (weak, strong), which have local minima.
Steps (b) and (c) alternate. If the best misfit per column stays above `restart_above`, a second pass with a finer
table (local around the best gate map, and a wider global one) and more starts runs. The pipeline asks for it only
on its best candidates (second_pass=False elsewhere), because a wrong candidate always fits badly. The misfit of
the true cascade with the true parameters is zero to float32 precision (test G1), so a large best misfit flags a
failed fit, not a bad map.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import least_squares
from .nuisance import LO, HI, STARTS, to_params
from .objective import varpro, misfit_columns
from . import gatemap

FREE = np.array([3, 4, 8, 9, 10, 11, 12])          # dE0, gamma_tip, T_exp, V_mod, sigma_E, sigma_nu, r_cf
K_TAU = 6
COARSE_FALLBACK = dict(V_cnp=np.arange(-2.5, 2.5001, 0.05), lever=np.arange(-12.0, 12.0001, 0.25) / 100,
                       c_nl=np.arange(-0.2, 0.2001, 0.01))


def local_grid(q):
    """Fine gate-map grid centred on the current estimate (second pass)."""
    from .nuisance import SCALE
    vc = q[0] * SCALE["V_cnp"]; lv = SCALE["dV"] * q[1]; cn = q[2] * SCALE["c_nl"]
    return dict(V_cnp=vc + np.arange(-0.3, 0.3001, 0.01), lever=lv + np.arange(-1.0, 1.0001, 0.05) / 100,
                c_nl=cn + np.arange(-0.03, 0.03001, 0.0025))
EXTRA_STARTS = {"mid": np.r_[np.zeros(8), [0.5, 0.5, 0.5, 0.5], 0.5],
                "T-only": np.r_[np.zeros(8), [0.8, 0.02, 0.02, 0.3], 0.3],
                "gauss-only": np.r_[np.zeros(8), [0.02, 0.02, 0.8, 0.3], 0.3]}
# Tip gating couples to the gate map (both move features along nu), and from gamma_tip = 0 the fit can stall in a
# wrong (gamma, gate map) basin at level hard, where |gamma_tip| reaches 1.3 meV per nu (dev map pe_2730: the true
# cascade fitted at 2.6e-2 per column from the usual starts, at 6e-4 from gamma = +1.2). Used by the pipeline's rescue.
GAMMA_STARTS = {f"{b} gamma{s:+.1f}": np.r_[np.zeros(4), [s], np.zeros(3), br]
                for s in (-1.2, 1.2) for b, br in (("weak", [0.02, 0.02, 0.02, 0.02, 0.02]),
                                                    ("strong", [1.2, 1.2, 1.2, 1.2, 1.0]))}


@dataclass
class Fit:
    misfit: float                  # sum over columns of 1 - cos^2 (0 = perfect)
    q: np.ndarray                  # parameter vector (nuisance.KEYS); kappa, c1, c2 unused (see tau)
    tau: np.ndarray                # Legendre coefficients of the transmission, normalised to tau(0) = 1
    n_cols: int
    evals: int = 0
    passes: int = 1
    history: list = field(default_factory=list)

    @property
    def per_column(self):
        return self.misfit / max(self.n_cols, 1)

    @property
    def params(self):
        return to_params(self.q)


def profiled(op, y, gate, q, b0=None):
    """Misfit with transmission and column scales profiled; returns (misfit, residual vector, tau coefficients)."""
    M, _ = op.render_basis(to_params(q), gate, K_TAU)
    r, b = varpro(y, M, b0)
    return float(r @ r), r, b


def _ls(op, y, gate, q, b, nfev):
    state = {"b": b}

    def f(x):
        qq = q.copy(); qq[FREE] = x
        _, r, bb = profiled(op, y, gate, qq, state["b"])
        if np.all(np.isfinite(bb)):
            state["b"] = bb
        return r

    r = least_squares(f, np.clip(q[FREE], LO[FREE], HI[FREE]), bounds=(LO[FREE], HI[FREE]), diff_step=1e-4,
                      max_nfev=nfev, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    qq = q.copy(); qq[FREE] = r.x
    o, _, bb = profiled(op, y, gate, qq, state["b"])
    return o, qq, bb, int(r.nfev)


def _one_start(op, y, gate, q0, grid, rounds, nfev, keep, b0=None):
    q, b = q0.copy(), b0
    obj, ev = np.inf, 0
    if b is None:
        _, _, b = profiled(op, y, gate, q)
    for _ in range(rounds):
        g = local_grid(q) if grid == "local" else grid
        cands = gatemap.table_search(op, y, gate, q, grid=g, keep=keep, tau_coef=b)
        _, q = gatemap.refine(op, y, gate, q, cands[:3], tau_coef=b)
        o, q, b, n = _ls(op, y, gate, q, b, nfev)
        ev += n
        if o > obj * (1 - 1e-3):          # no more progress
            obj = min(obj, o)
            break
        obj = o
    return obj, q, b, ev


def _norm(b):
    t0 = np.polynomial.legendre.legval(0.0, b)
    return b / t0 if abs(t0) > 1e-12 else b


def fit(op, y, gate, rounds=3, nfev=40, keep=8, restart_above=2e-4, starts=None, second_pass=True):
    """Fit candidate (render.Operator `op`) to observed current y (n_bias, n_col) at gate voltages `gate`."""
    y = np.asarray(y, float); gate = np.asarray(gate, float)
    best = None; hist = []; ev = 0
    for name, q0 in (starts or STARTS).items():
        o, q, b, n = _one_start(op, y, gate, q0, gatemap.COARSE, rounds, nfev, keep)
        ev += n; hist.append((name, o))
        if best is None or o < best[0]:
            best = (o, q, b)
    passes = 1
    if second_pass and best[0] / y.shape[1] > restart_above:          # failed-fit flag: second, finer pass
        passes = 2
        qb = best[1]
        reset_br = qb.copy(); reset_br[[8, 9, 10, 11, 12]] = EXTRA_STARTS["mid"][[8, 9, 10, 11, 12]]
        jobs = [(n_, q0, COARSE_FALLBACK, None) for n_, q0 in EXTRA_STARTS.items()]       # wider gate range
        jobs += [("from-best", qb, "local", best[2]), ("best-mid-broadening", reset_br, "local", best[2])]
        for name, q0, grid, b0 in jobs:
            o, q, b, n = _one_start(op, y, gate, q0, grid, rounds, 3 * nfev, keep, b0)
            ev += n; hist.append((name + "/fine", o))
            if o < best[0]:
                best = (o, q, b)
    return Fit(misfit=best[0], q=best[1], tau=_norm(best[2]), n_cols=y.shape[1], evals=ev, passes=passes,
               history=hist)


def misfit_map(op, y, gate, f):
    """Per-column misfit of a fitted candidate (for diagnostics and residual maps)."""
    return misfit_columns(np.asarray(y, float), op.render(to_params(f.q), gate, f.tau)["current"])
