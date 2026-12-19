"""Exact, fast forward operator: theory cascade + instrument parameters -> noise-free current and dI/dV.

`render(params, gate)` returns the same arrays as
    make_pseudo(cascade, params, Grid(bias, gate), clip_gate=False, noise=False)
(checked to ~1e-12 relative by tests/test_hunt.py and `python -m cascade_hunters.hunt.checks g1`), but is
organised for fitting:

  * the broadening is linear, so it is applied once to every theory filling (cached per broadening setting),
    and each gate column is a weighted sum of those rows (nearest theory filling, Gauss-Hermite smear in nu);
  * every step is vectorised over gate columns;
  * `bank(params)` returns the model column of every theory filling, for the gate-map table search (gatemap.py).

The order of operations is the generator's: nearest filling (+ smear) -> f + r_cf c -> broadening -> shift by
dE0 + gamma_tip nu -> transmission -> cumulative trapezoid -> I(0) = 0 -> setpoint normalisation.
"""
import numpy as np
from .._pseudoexp import broaden, gate_to_nu, Grid, make_pseudo

_XS, _WS = np.polynomial.hermite_e.hermegauss(7)
CROP_MARGIN = 60.0          # meV, see Operator.__init__
_WS = _WS / _WS.sum()


class Operator:
    def __init__(self, cascade, bias=None, cache_size=6):
        self.c = cascade
        self.cache_size = cache_size
        self.w = np.asarray(cascade.w, float)
        self.tnu = np.asarray(cascade.nu, float)
        self.bias = Grid.like("wong2020-low").bias if bias is None else np.asarray(bias, float)
        dw = np.diff(self.w)
        self.uniform = np.allclose(dw, dw[0], rtol=1e-9, atol=1e-12)
        # The broadening needs the whole w grid, but the tip only samples V - shift with |shift| = |dE0 + gamma_tip nu|
        # far below CROP_MARGIN (<= 3 + 3 |nu| meV within the fit bounds), so the broadened rows are cropped to the
        # bias window plus that margin: same values, about 3x less work in the gather and the interpolation.
        lo = np.searchsorted(self.w, self.bias.min() - CROP_MARGIN, side="right") - 1
        hi = np.searchsorted(self.w, self.bias.max() + CROP_MARGIN, side="left") + 1
        self._crop = slice(max(lo, 0), min(hi, len(self.w)))
        self.wc = self.w[self._crop]
        self._cache = {}

    #  spectra
    def _lb(self, T_exp, V_mod, sigma_E, r_cf, gap_d=0.0, gap_w=3.0):
        """Broadened f + r_cf c for every theory filling, (n_nu, n_w); cached.

        gap_d, gap_w: optional phenomenological dip at E_F, A(w) -> A(w) [1 - d exp(-w^2 / 2 gap_w^2)], applied before
        the broadening (real data only, task 3: the symmetric-phase IPT and QMC cascades cannot open a gap at E_F;
        the generator of the pseudo-experiments has none, so task 2 always uses d = 0)."""
        key = (round(T_exp, 12), round(V_mod, 12), round(sigma_E, 12), round(r_cf, 12), round(gap_d, 12),
               round(gap_w, 12))
        lb = self._cache.get(key)
        if lb is None:
            if len(self._cache) >= self.cache_size:
                self._cache.pop(next(iter(self._cache)))
            L = self.c.Af + r_cf * self.c.Ac
            if gap_d > 0:
                L = L * (1.0 - gap_d * np.exp(-0.5 * (self.w / gap_w) ** 2))[None, :]
            with np.errstate(over="ignore"):
                lb = np.ascontiguousarray(broaden(L, self.w, T_exp, V_mod, sigma_E)[:, self._crop])
            self._cache[key] = lb
        return lb

    def nearest(self, q):
        """Index of the nearest theory filling, ties to the lower index (as np.argmin in the generator)."""
        t = self.tnu
        q = np.clip(q, t[0], t[-1])
        i = np.clip(np.searchsorted(t, q), 1, len(t) - 1)
        return np.where(np.abs(t[i - 1] - q) <= np.abs(t[i] - q), i - 1, i)

    def _weights(self, nu, sigma_nu):
        """Sparse mixing of theory rows for each column: (idx (n_col, k), wts (n_col, k))."""
        if sigma_nu > 0:
            pts = nu[:, None] + sigma_nu * _XS[None, :]
            return self.nearest(pts), np.broadcast_to(_WS, pts.shape)
        return self.nearest(nu)[:, None], np.ones((len(nu), 1))

    def _shift_interp(self, rows, shifts):
        """rows (n_col, n_w) evaluated at V - shift_j for every column j -> (n_bias, n_col), as np.interp."""
        V = self.bias
        x = V[:, None] - shifts[None, :]                       # (n_bias, n_col)
        w = self.wc
        if self.uniform:
            f = (x - w[0]) / (w[1] - w[0])
            i = np.clip(np.floor(f).astype(int), 0, len(w) - 2)
            t = f - i
        else:
            i = np.clip(np.searchsorted(w, x) - 1, 0, len(w) - 2)
            t = (x - w[i]) / (w[i + 1] - w[i])
        cols = np.arange(rows.shape[0])[None, :]
        out = rows[cols, i] * (1 - t) + rows[cols, i + 1] * t
        out = np.where(x <= w[0], rows[cols, 0], out)
        return np.where(x >= w[-1], rows[cols, -1], out)

    #  measurement
    def tau(self, p, tau_coef=None):
        """Transmission x tip DOS: the generator's form, or a Legendre series (coefficients from objective.varpro)."""
        V = self.bias
        if tau_coef is not None:
            return np.polynomial.legendre.legval(V / np.max(np.abs(V)), tau_coef)
        return np.exp(p["kappa"] * V / 100.0) * (1 + p["c1"] * V + p["c2"] * V ** 2)

    def _measure(self, rows, nu, p, tau_coef=None):
        """LDOS rows at the tip (n_col, n_w) and true fillings -> current (nA), didv (nS), (n_bias, n_col)."""
        V = self.bias
        Ltip = self._shift_interp(rows, p["dE0"] + p["gamma_tip"] * nu)
        tau = self.tau(p, tau_coef)
        g = np.clip(tau, 1e-3, None)[:, None] * Ltip
        I = np.concatenate([np.zeros((1, g.shape[1])), np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(V)[:, None], 0)])
        I = I - _interp_rows(0.0, V, I)[None, :]
        Iset = _interp_rows(p["V_set"], V, I)
        s = p["I_set"] / np.where(np.abs(Iset) > 1e-12, Iset, np.nan)
        return I * s[None, :], 1e3 * g * s[None, :]

    def render(self, p, gate, tau_coef=None):
        """dict(current, didv, nu) for gate voltages `gate` (no clipping, no noise). With tau_coef, the transmission
        is that Legendre series instead of the generator's exp(kappa V/100)(1 + c1 V + c2 V^2)."""
        gate = np.asarray(gate, float)
        nu = gate_to_nu(gate, p["V_cnp"], p["dV_per_nu"], p["c_nl"])
        lb = self._lb(p["T_exp"], p["V_mod"], p["sigma_E"], p["r_cf"], p.get("gap_d", 0.0), p.get("gap_w", 3.0))
        idx, wts = self._weights(nu, p["sigma_nu"])
        rows = np.einsum("jk,jkw->jw", wts, lb[idx]) if idx.shape[1] > 1 else lb[idx[:, 0]]
        cur, didv = self._measure(rows, nu, p, tau_coef)
        return dict(current=cur, didv=didv, nu=nu)

    def render_basis(self, p, gate, K=6):
        """Current for a free transmission tau(V) = sum_k b_k P_k(V / Vmax) (Legendre, k < K):
        returns M (n_bias, n_col, K) with I = sum_k b_k M[..., k] up to a per-column scale, and nu.
        The generator's transmission exp(kappa V/100)(1 + c1 V + c2 V^2) lies in this span to ~1e-7 for K = 6,
        and the coefficients b enter linearly, so they are profiled (objective.varpro) instead of searched."""
        gate = np.asarray(gate, float)
        nu = gate_to_nu(gate, p["V_cnp"], p["dV_per_nu"], p["c_nl"])
        lb = self._lb(p["T_exp"], p["V_mod"], p["sigma_E"], p["r_cf"], p.get("gap_d", 0.0), p.get("gap_w", 3.0))
        idx, wts = self._weights(nu, p["sigma_nu"])
        rows = np.einsum("jk,jkw->jw", wts, lb[idx]) if idx.shape[1] > 1 else lb[idx[:, 0]]
        V = self.bias
        Ltip = self._shift_interp(rows, p["dE0"] + p["gamma_tip"] * nu)          # (n_bias, n_col)
        P = np.polynomial.legendre.legvander(V / np.max(np.abs(V)), K - 1)       # (n_bias, K)
        g = Ltip[:, :, None] * P[:, None, :]
        I = np.concatenate([np.zeros((1,) + g.shape[1:]), np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(V)[:, None, None], 0)])
        i0 = _interp_rows(0.0, V, I.reshape(len(V), -1)).reshape(g.shape[1:])
        return I - i0[None], nu

    def bank(self, p, tau_coef=None):
        """Model column at every theory filling (gate map ignored, sigma_nu ignored): current (n_bias, n_nu)."""
        lb = self._lb(p["T_exp"], p["V_mod"], p["sigma_E"], p["r_cf"], p.get("gap_d", 0.0), p.get("gap_w", 3.0))
        cur, didv = self._measure(lb, self.tnu, p, tau_coef)
        return cur, didv

    def clear(self):
        self._cache.clear()

    def reference(self, p, gate, max_nu_gap=0.31):
        """The generator itself (slow), for checks."""
        pe = make_pseudo(self.c, p, Grid(self.bias, np.asarray(gate, float)), clip_gate=False, noise=False,
                         max_nu_gap=max_nu_gap)
        return dict(current=pe["current"], didv=pe["didv"])


def _interp_rows(x0, V, A):
    """np.interp(x0, V, A[:, j]) for every column j (V increasing)."""
    if x0 <= V[0]:
        return A[0].copy()
    if x0 >= V[-1]:
        return A[-1].copy()
    i = int(np.searchsorted(V, x0)) - 1
    t = (x0 - V[i]) / (V[i + 1] - V[i])
    return A[i] * (1 - t) + A[i + 1] * t
