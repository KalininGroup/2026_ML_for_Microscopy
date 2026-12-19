"""Per-map inversion: which theory cascade, under which gate map and bias shifts, best explains a measured map.

Evidence of one column against one template: F = -log(1 - rho^2), the profile log-likelihood of a Gaussian
model with free column scale, offset and noise (rho: Pearson correlation, clipped to [0, 0.9995]).
A hypothesis = cascade x resolution variant x gate map (V_cnp, lever arm, non-linearity) x bias shift
(offset dE0 + tip gating gamma * nu). Its evidence is the sum over columns. For every cascade we keep the
maximum over all nuisance hypotheses (profile likelihood), found exactly by a bounded search in C.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .library import SMOOTH
from . import _c

G0 = np.linspace(-50.0, 50.0, 101)     # gate grid of every pseudo-experiment (Wong 2020, low resolution)
DV = 9.5                               # V per unit filling: nominal gate calibration given to participants


def frange(a, b, step):
    n = int(round((b - a) / step))
    return np.round(a + step * np.arange(n + 1), 6)


# Hypothesis ranges cover the challenge's 'miscalibrated' family at level x2 (hard) with jitter 1.3, plus margin.
PSEUDO = dict(
    V_cnp=frange(-1.4, 1.4, 0.1),            # V; hard: |V_cnp| <= 0.5 * 2 * 1.3 = 1.3
    rel=frange(-0.08, 0.08, 0.004),          # relative lever-arm error; hard: 0.03 * 2 * 1.3 = 0.078
    c_nl=frange(-0.14, 0.14, 0.01),          # V per nu^2; hard: 0.05 * 2 * 1.3 = 0.13
    dE0=frange(-1.4, 1.4, 0.2),              # meV; hard: 0.5 * 2 * 1.3 = 1.3
    gamma=frange(-1.4, 1.4, 0.1),            # meV per nu; hard: 0.5 * 2 * 1.3 = 1.3
    shifts=frange(-6.6, 6.6, 0.3),           # mV: |dE0| + 4 |gamma| <= 6.5
)


def nu_of_gate(g, V_cnp, dV, c_nl):
    """Inverse of V_g = V_cnp + nu dV + c_nl nu^2 (the forward model's gate map), broadcasting."""
    g, V_cnp, dV, c_nl = np.broadcast_arrays(g, V_cnp, dV, c_nl)
    out = (g - V_cnp) / dV
    nz = np.abs(c_nl) > 1e-12
    if nz.any():
        a, b, c = c_nl[nz], dV[nz], V_cnp[nz] - g[nz]
        out = out.copy()
        out[nz] = (-b + np.sqrt(np.clip(b * b - 4 * a * c, 0, None))) / (2 * a)
    return out


class Hypotheses:
    def __init__(self, cfg=PSEUDO, gates=G0):
        self.cfg = cfg
        Vc, R, C = np.meshgrid(cfg["V_cnp"], cfg["rel"], cfg["c_nl"], indexing="ij")
        self.gmap = np.stack([Vc.ravel(), DV * (1 + R.ravel()), C.ravel()], 1)          # (H, 3)
        self.gates = np.asarray(gates, float)
        self.Nu = nu_of_gate(self.gates[None, :], self.gmap[:, :1], self.gmap[:, 1:2], self.gmap[:, 2:3])
        A, Gm = np.meshgrid(cfg["dE0"], cfg["gamma"], indexing="ij")
        self.smod = np.stack([A.ravel(), Gm.ravel()], 1)                                  # (S, 2)
        self.shifts = np.asarray(cfg["shifts"], float)


def prep(didv, bias, V, highpass=None):
    """Measured map -> centred unit columns on the compared bias points V (nV, J). NaN columns become zero.
    highpass (meV): subtract a Gaussian-smoothed copy of that width, as the bank does for its templates."""
    b = np.round(np.asarray(bias, float), 1)
    order = np.argsort(b)
    X = np.asarray(didv, float)[order]
    b = b[order]
    X = np.where(np.isfinite(X), X, 0.0)
    db = float(np.median(np.diff(b)))
    X = gaussian_filter1d(X, SMOOTH / db, axis=0)
    if highpass:
        X = X - gaussian_filter1d(X, highpass / db, axis=0)
    pos = {v: i for i, v in enumerate(b)}
    if all(v in pos for v in V):
        X = X[[pos[v] for v in V]]
    else:
        X = np.stack([np.interp(V, b, col) for col in X.T], 1)
    X = X - X.mean(0, keepdims=True)
    n = np.linalg.norm(X, axis=0, keepdims=True)
    return (X / np.where(n > 0, n, 1.0)).astype(np.float32)


def nearest_rows(nu_rows, q):
    """Index of the nearest theory row (ties -> lower index, like numpy argmin), q clipped to the row range."""
    q = np.clip(q, nu_rows[0], nu_rows[-1])
    pos = np.clip(np.searchsorted(nu_rows, q), 1, len(nu_rows) - 1)
    lo, hi = nu_rows[pos - 1], nu_rows[pos]
    return np.where(np.abs(q - lo) <= np.abs(hi - q), pos - 1, pos).astype(np.int32)


def shift_index(hyp, nu_rows):
    """kidx[s, i]: bias-shift index of theory row i under shift model s (dE0 + gamma * nu)."""
    d = hyp.smod[:, :1] + hyp.smod[:, 1:2] * nu_rows[None, :]
    step = hyp.shifts[1] - hyp.shifts[0]
    return np.clip(np.round((d - hyp.shifts[0]) / step), 0, len(hyp.shifts) - 1).astype(np.int32)


def gate_sequences(hyp, nu_rows, col_gate_idx, kept_mask=None):
    """Distinct row sequences (U, J) over all gate maps, the gate-map ids they stand for, and the inverse map.

    kept_mask: for pseudo-experiments, the forward model drops every gate whose filling falls outside the
    theory range, so a gate map is admissible only if it keeps exactly the published columns."""
    Nu = hyp.Nu
    ok = np.ones(len(Nu), bool)
    if kept_mask is not None:
        inside = (Nu >= nu_rows[0] - 1e-9) & (Nu <= nu_rows[-1] + 1e-9)
        ok = (inside == kept_mask[None, :]).all(1)
    else:
        sub = Nu[:, col_gate_idx]
        ok = ((sub >= nu_rows[0] - 1e-9) & (sub <= nu_rows[-1] + 1e-9)).all(1)
    hid = np.where(ok)[0]
    if len(hid) == 0:
        return None, None, None
    seqs = nearest_rows(nu_rows, Nu[np.ix_(hid, col_gate_idx)])
    useq, first, inv = np.unique(seqs, axis=0, return_index=True, return_inverse=True)
    return np.ascontiguousarray(useq, np.int32), hid, inv.ravel()


class Matcher:
    def __init__(self, bank, hyp):
        self.bank, self.hyp = bank, hyp
        self.kidx = {}
        for ci, nr in enumerate(bank.nu_rows):
            key = tuple(np.round(nr, 3))
            if key not in self.kidx:
                self.kidx[key] = shift_index(hyp, nr)

    def evidence(self, M):
        """F[variant] (K, N, J) float32 for unit columns M (nV, J)."""
        out = {}
        K, N = len(self.bank.shifts), self.bank.N
        for vname, Tk in self.bank.T.items():
            R = (Tk.reshape(K * N, -1) @ M).reshape(K, N, -1)
            np.clip(R, 0.0, 0.9995, out=R)
            np.multiply(R, R, out=R)
            np.negative(R, out=R)
            np.log1p(R, out=R)
            np.negative(R, out=R)
            out[vname] = R
        return out

    def fit(self, didv, bias, gate, kept=True, return_F=False, avail=None):
        """Profile log-evidence of every cascade and its best nuisance hypothesis.

        avail: for a map measured only in part (self-driving STS), the gates of the whole accessible window; the
        kept-gate constraint then uses them, while the evidence uses only the measured columns (gate)."""
        bank, hyp = self.bank, self.hyp
        M = prep(didv, bias, bank.V, getattr(bank, "highpass", None))
        J = M.shape[1]
        gate = np.asarray(gate, float)
        gidx = np.abs(hyp.gates[None, :] - gate[:, None]).argmin(1)
        assert np.allclose(hyp.gates[gidx], gate, atol=1e-3), "gates of the map are not in the hypothesis grid"

        kept_mask = None
        if kept:
            kept_mask = np.zeros(len(hyp.gates), bool)
            if avail is None:
                kept_mask[gidx] = True
            else:
                aidx = np.abs(hyp.gates[None, :] - np.asarray(avail, float)[:, None]).argmin(1)
                kept_mask[aidx] = True
        F = self.evidence(M)
        Fmax = {v: F[v].max(0) for v in F}
        K, N = len(bank.shifts), bank.N
        seq_cache = {}
        nC = len(bank.names)
        best = np.full(nC, -np.inf)
        info = [None] * nC
        for ci in range(nC):
            nr = bank.nu_rows[ci]
            key = tuple(np.round(nr, 3))
            if key not in seq_cache:
                seq_cache[key] = gate_sequences(hyp, nr, gidx, kept_mask)
            useq, hid, inv = seq_cache[key]
            if useq is None:
                continue
            kidx = self.kidx[key]
            sl = bank.block(ci)
            I = sl.stop - sl.start
            cols = np.arange(J)
            for vname in bank.T:
                Fv = F[vname]
                blk = Fv[0, sl.start:, :]
                ub = Fmax[vname][sl][useq, cols[None, :]].sum(1).astype(np.float32)
                order = np.argsort(-ub).astype(np.int32)
                sc, u, s, nv = _c.search(blk, N * J, K, I, J, useq, order, np.ascontiguousarray(ub), kidx)
                if u >= 0 and sc > best[ci]:
                    h = hid[np.where(inv == u)[0]]
                    g = hyp.gmap[h]
                    best[ci] = sc
                    info[ci] = dict(variant=vname, u=int(u), s=int(s), rows=useq[u].copy(),
                                    shifts=hyp.shifts[kidx[s][useq[u]]],
                                    V_cnp=float(np.median(g[:, 0])), dV=float(np.median(g[:, 1])),
                                    c_nl=float(np.median(g[:, 2])), n_gate_maps=int(len(h)),
                                    dE0=float(hyp.smod[s, 0]), gamma=float(hyp.smod[s, 1]), visited=int(nv))
        out = dict(L=best, info=info, J=J)
        if return_F:
            out["F"], out["M"] = F, M
        return out
