# -*- coding: utf-8 -*-
"""v6: birth-death HMM with LPS depletion, additive noise and model selection by BIC.

Builds on v5 (`v5_hmm/hmm_v5.py`, which reuses `v2_hmm/hmm_v2.py`) and fixes what v5
leaves out:

  1. Emission.  v5 reused the `off` parameter of v2 as the series friction `c` and was
     left WITHOUT an additive term: localization noise and wobble have nowhere to go.
     v6:   var(k, s) = 2 dt s e / (k / D_anchor + c)  +  off
     (off does not scale with s: position noise enters once per step, however long it is).

  2. LPS depletion.  v5 fits a constant kon, which comes out as an average over the
     movie, while what is asked for is kon at the start (c = 1).  v6 uses
         kon(t) = kon * c(t),   c(t) = 1 - (1 - c_fin) * A(t) / A(T)
     with A(t) = integral of the bonds of ALL particles (the labelled ones / label_fraction),
     taken from the decoding of the movie itself.  The movie is cut into time blocks
     and each step uses the expm(Q dt s) table of its block.
     Landings give a second clock for the same c(t): they are a Poisson process with rate
     proportional to c(t), and their likelihood is added to the HMM one when fitting c_fin.

  3. kdig.  Only digestion consumes LPS:  dc/dt = -kdig * B(t) / L0, so
         kdig = (1 - c_fin) * L0 / A(T),   L0 = L_ref * rel_lps_conc
     (that is done in `armar_v6.py`; here only c_fin and A(T) are measured).

  4. BIC per movie.  As in the free HMM + BIC, the data decide the complexity: the model is
     fitted without depletion (c_fin = 1) and with depletion, and the one with lower BIC is kept.

Never reads the `bonds` column.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize, minimize_scalar

AQUI = Path(__file__).resolve().parent
for _p in (AQUI.parent / "v0_hmm", AQUI.parent):
    if (_p / "hmm_pelicula.py").exists():
        sys.path.insert(0, str(_p))
        break
import hmm_pelicula as H  # noqa: E402

LOGE = np.linspace(-0.48, 0.48, 9)        # grid of ln(D scale per track), as in v2
ESC = np.exp(LOGE)
# Per-particle rate heterogeneity (optional, `het=True`): the problem statement says each
# particle draws its rates around those of the movie (~ +-20 %). Integrated with 3 Gauss-Hermite
# nodes of a lognormal with fixed sigma = 0.2, for kon and for koff + kdig.
SIG_TASAS = 0.2
GH_X = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
GH_W = np.log(np.array([1 / 6, 2 / 3, 1 / 6]))
N_D_HET = 5                               # with heterogeneity, coarser D grid (5) by default;
                                          # with 9 (the one used for bonds) ONE fit serves for all


class Rejilla:
    """Combinations (D scale e, kon multiplier u, S multiplier w) per track."""

    def __init__(self, het, n_d=N_D_HET):
        if het:
            loge_het = np.linspace(-0.48, 0.48, n_d)
            le, lu, lw = np.meshgrid(loge_het, SIG_TASAS * GH_X, SIG_TASAS * GH_X, indexing="ij")
            pu, pw = np.meshgrid(GH_W, GH_W, indexing="ij")
            self.loge = le.ravel(); self.u = np.exp(lu.ravel()); self.w = np.exp(lw.ravel())
            self.lp_tasas = np.tile((pu + pw).ravel(), n_d)
            self.nU = 9
        else:
            self.loge = LOGE.copy(); self.u = np.ones(len(LOGE)); self.w = np.ones(len(LOGE))
            self.lp_tasas = np.zeros(len(LOGE))
            self.nU = 1
        self.esc = np.exp(self.loge)
        self.nQ = len(self.loge)
        # distinct (u, w) pairs and which pair each point belongs to
        pares = np.c_[self.u, self.w]
        self.uw, self.iuw = np.unique(pares.round(12), axis=0, return_inverse=True)
        self.iuw = self.iuw.ravel()

    def prior(self, sigma):
        lp = -0.5 * (self.loge / sigma) ** 2
        # normalize over the D dimension (the rates already carry their Gauss-Hermite weight)
        ue = np.unique(self.loge)
        z = np.log(np.exp(-0.5 * (ue / sigma) ** 2).sum())
        return lp - z + self.lp_tasas
N_BLOQUES = 12                            # time blocks for kon(t)
C_MIN = 0.02
OFF_MIN = 1e-7
MARGEN_ATERR = 10                         # landings < 10 frames before the end do not count
NM = dict(xatol=1e-6, fatol=1e-7, maxiter=800)


# ------------------------------------------------------------------ data
def preparar(df, n_frames, dt):
    d = H.preparar(df, n_frames)
    fr = df.frame.to_numpy().astype(np.int64)
    d["frame"] = fr
    # mid time of the step leaving each row -> block
    t_mid = (fr + 0.5 * d["s"]) * dt
    T = n_frames * dt
    d["bloque"] = np.minimum((t_mid / T * N_BLOQUES).astype(np.int64), N_BLOQUES - 1)
    ini = np.array([i for i, _ in d["tramos"]])
    d["t_aterr"] = fr[ini] * dt
    d["frame_ini"] = fr[ini]
    return d


def prior_escala(sigma, rej=None):
    if rej is not None:
        return rej.prior(sigma)
    lp = -0.5 * (LOGE / sigma) ** 2
    return lp - np.log(np.exp(lp).sum())


# ------------------------------------------------------------------ bond load and c(t)
def carga_enlaces(d, kmed, n_frames, dt, label_fraction):
    """A(t): integral of the bonds of all particles (bond*s), per frame.

    kmed: posterior mean bonds of each row. Gaps inside a track are filled
    by linear interpolation. Divided by label_fraction (only a fraction is visible)."""
    B = np.zeros(n_frames + 1)
    fr = d["frame"]
    for i, j in d["tramos"]:
        f = fr[i:j]
        k = kmed[i:j]
        if j - i == 1:
            B[f[0]] += k[0]
            continue
        todos = np.arange(f[0], f[-1] + 1)
        B[todos] += np.interp(todos, f, k)
    B = B[:n_frames] / label_fraction
    A = np.r_[0.0, np.cumsum(B) * dt]                 # A at the frame edges
    return A


def c_de_t(t, A, dt, c_fin):
    tt = np.arange(len(A)) * dt
    a = np.interp(t, tt, A) / max(A[-1], 1e-12)
    return np.maximum(1.0 - (1.0 - c_fin) * a, C_MIN)


def c_bloques(A, dt, n_frames, c_fin):
    T = n_frames * dt
    tm = (np.arange(N_BLOQUES) + 0.5) * T / N_BLOQUES
    return c_de_t(tm, A, dt, c_fin)


def ll_aterrizajes(d, A, dt, n_frames, c_fin):
    """Likelihood of the landing times (Poisson with rate proportional to c(t))."""
    if c_fin >= 1.0:
        return 0.0
    ok = (d["frame_ini"] > 0) & (d["frame_ini"] < n_frames - MARGEN_ATERR)
    t = d["t_aterr"][ok]
    if len(t) == 0:
        return 0.0
    tg = np.linspace(dt, (n_frames - MARGEN_ATERR) * dt, 400)
    integ = np.trapezoid(c_de_t(tg, A, dt, c_fin), tg)
    integ1 = tg[-1] - tg[0]
    return float(np.log(c_de_t(t, A, dt, c_fin)).sum() - len(t) * np.log(integ / integ1))


# ------------------------------------------------------------------ model
def tablas(N, kon, S, cb, dt, saltos, uw=None):
    """A[p, iS, b] = expm(Q(u_p kon c_b, w_p S) dt s)[1:,1:];  sal[p, b] = P(leave within one dt | k).

    p runs over the (u, w) pairs of rate multipliers (a single one, (1, 1), without heterogeneity).
    The block of states 1..N of the birth-death generator is tridiagonal and reversible:
    with D diagonal, D Q D^-1 is symmetric, so expm(Q t) = D^-1 U exp(L t) U^T D with a single
    decomposition (eigh) per (pair, block) for all step lengths. Since 0 is absorbing, the block
    1..N of expm(Q t) is expm of the sub-generator, and P(leave) = 1 - row sum."""
    if uw is None:
        uw = np.ones((1, 2))
    if N > 8:              # with N = 18 the ratios d_j/d_i lose precision: direct expm
        return tablas_expm(N, kon, S, cb, dt, saltos, uw)
    ks = np.arange(1, N + 1, dtype=float)
    kon_e = (uw[:, 0:1] * kon) * np.asarray(cb)[None, :]               # (nP, B)
    S_e = np.broadcast_to(uw[:, 1:2] * S, kon_e.shape)
    lam = kon_e[..., None] * (N - ks)[None, None, :]                    # up rate from k (k=1..N)
    mu = S_e[..., None] * ks[None, None, :]                             # down rate from k
    diag = -(lam + mu)
    up = np.maximum(lam[..., :-1], 1e-300)                              # k -> k+1, k = 1..N-1
    dn = np.maximum(mu[..., 1:], 1e-300)                                # k+1 -> k
    off = np.sqrt(up * dn)
    Sym = np.zeros(kon_e.shape + (N, N))
    i = np.arange(N)
    Sym[..., i, i] = diag
    Sym[..., i[:-1], i[1:]] = off
    Sym[..., i[1:], i[:-1]] = off
    L, U = np.linalg.eigh(Sym)                                          # (nP, B, N), (nP, B, N, N)
    logd = np.concatenate([np.zeros(kon_e.shape + (1,)),
                           np.cumsum(0.5 * (np.log(up) - np.log(dn)), axis=-1)], axis=-1)
    razon = np.exp(np.clip(logd[..., None, :] - logd[..., :, None], -700, 700))   # d_j / d_i
    tt = dt * np.asarray(saltos, float)
    E = np.exp(L[:, :, None, :] * tt[None, None, :, None])             # (nP, B, nS, N)
    P = np.einsum("pbil,pbsl,pbjl->pbsij", U, E, U) * razon[:, :, None]
    A = np.maximum(np.moveaxis(P, 2, 1), 1e-300)                        # (nP, nS, B, N, N)
    E1 = np.exp(L * dt)
    P1 = np.einsum("pbil,pbl,pbjl->pbij", U, E1, U) * razon
    sal = np.maximum(1.0 - P1.sum(-1), 1e-300)
    return A, sal


def tablas_expm(N, kon, S, cb, dt, saltos, uw=None):
    """Direct version with scipy.linalg.expm (to check `tablas`)."""
    if uw is None:
        uw = np.ones((1, 2))
    A = np.empty((len(uw), len(saltos), N_BLOQUES, N, N))
    sal = np.empty((len(uw), N_BLOQUES, N))
    for ip, (u, w) in enumerate(uw):
        for b in range(N_BLOQUES):
            Q = H.generador(N, u * kon * cb[b], w * S)
            sal[ip, b] = np.maximum(expm(Q * dt)[1:, 0], 1e-300)
            for q, s_ in enumerate(saltos):
                A[ip, q, b] = np.maximum(expm(Q * dt * int(s_))[1:, 1:], 1e-300)
    return A, sal


def varianza(N, th, dt, saltos, esc=ESC):
    ks = np.arange(1, N + 1, dtype=float)
    inv_D = ks[None, None, :] / th["D_anchor"] + th["c"]
    return (2 * dt * np.asarray(saltos, float)[:, None, None] * esc[None, :, None] / inv_D
            + th["off"])


def paso_e(d, N, th, pi, dt, saltos, cb, final=False, rej=None):
    """Compiled E-step (fb_numba). `paso_e_py` is the Python version, same result."""
    from fb_numba import paso_e_nb
    rej = rej or Rejilla(False)
    A, salida = tablas(N, th["kon"], th["S"], cb, dt, saltos, rej.uw)
    V = varianza(N, th, dt, saltos, rej.esc)
    C0 = -np.log(2 * np.pi * V)
    I2 = 1 / (2 * V)
    lpr = prior_escala(th["sigma_D"], rej)
    nP = len(rej.uw)
    assert (rej.iuw == np.tile(np.arange(nP), rej.nQ // nP)).all()
    tr = np.asarray(d["tramos"], dtype=np.int64)
    r2 = np.nan_to_num(d["r2"])
    LL, X, E, P0, W, R, We, G, ew = paso_e_nb(
        tr[:, 0].copy(), tr[:, 1].copy(), np.asarray(d["se_fue"], np.bool_),
        np.searchsorted(saltos, d["s"]).astype(np.int64), d["bloque"].astype(np.int64), r2,
        C0, I2, np.ascontiguousarray(A), np.ascontiguousarray(salida), np.asarray(pi, float), lpr, nP, final)
    if final:
        return dict(LL=LL, moda=(G.argmax(1) + 1).astype(np.int8),
                    mediana=((np.cumsum(G, 1) >= 0.5).argmax(1) + 1).astype(np.int8),
                    kmed=G @ np.arange(1, N + 1), escala=ew @ rej.esc)
    X *= A
    return dict(LL=LL, X=X, E=E, P0=P0, W=W, R=R, We=We)


def paso_e_py(d, N, th, pi, dt, saltos, cb, final=False, rej=None):
    rej = rej or Rejilla(False)
    A, salida = tablas(N, th["kon"], th["S"], cb, dt, saltos, rej.uw)
    iuw = rej.iuw                                   # (nQ,) rate pair of each point
    V = varianza(N, th, dt, saltos, rej.esc)
    C0 = -np.log(2 * np.pi * V)
    I2 = 1 / (2 * V)
    lpr = prior_escala(th["sigma_D"], rej)
    nS, nQ, nP = len(saltos), rej.nQ, len(rej.uw)
    nE = nQ // nP
    # points are ordered as (D scale, rate pair): the rate pair of point q is q % nP
    assert (iuw == np.tile(np.arange(nP), nE)).all()
    AT = np.ascontiguousarray(np.swapaxes(A, -1, -2))
    si = np.searchsorted(saltos, d["s"])
    bl = d["bloque"]
    r2 = d["r2"]
    X = np.zeros((nP, nS, N_BLOQUES, N, N)); E = np.zeros((nP, N_BLOQUES, N))
    P0 = np.zeros(N)
    W = np.zeros((nS, nQ, N)); R = np.zeros((nS, nQ, N)); We = np.zeros(nQ)
    LL = 0.0
    if final:
        moda = np.empty(d["n"], np.int8); mediana = np.empty(d["n"], np.int8)
        kmed = np.empty(d["n"]); escala = np.empty(len(d["tramos"]))
    for m, (i, j) in enumerate(d["tramos"]):
        L = j - i
        ss = si[i:j]; bb_ = bl[i:j]
        lb = C0[ss] - r2[i:j, None, None] * I2[ss]
        lb[-1] = 0.0
        mx = lb.max(axis=2, keepdims=True)
        b = np.exp(lb - mx)
        al = np.empty((L, nQ, N)); c = np.empty((L, nQ))
        a = pi * b[0]
        c[0] = a.sum(1); a = a / c[0][:, None]; al[0] = a
        for t in range(1, L):
            At = A[:, ss[t - 1], bb_[t - 1]]                     # (nP, N, N)
            a = np.matmul(a.reshape(nE, nP, 1, N), At).reshape(nQ, N) * b[t]
            z = a.sum(1); c[t] = z
            a = a / z[:, None]; al[t] = a
        fin = salida[iuw, bb_[-1]] if d["se_fue"][m] else np.ones((nQ, N))
        lq = mx[:, :, 0].sum(0) + np.log(c).sum(0) + np.log((al[-1] * fin).sum(1)) + lpr
        mq = lq.max(); w = np.exp(lq - mq); sw = w.sum(); w /= sw
        LL += mq + np.log(sw)
        be = np.empty((L, nQ, N)); nor = np.empty((L, nQ))
        v = fin; be[-1] = v
        for t in range(L - 2, -1, -1):
            AtT = AT[:, ss[t], bb_[t]]
            v = np.matmul((b[t + 1] * v).reshape(nE, nP, 1, N), AtT).reshape(nQ, N)
            z = v.sum(1); nor[t] = z
            v = v / z[:, None]; be[t] = v
        g = al * be
        sg = g.sum(2)
        g /= sg[:, :, None]
        g *= w[None, :, None]
        if final:
            G = g.sum(1)
            moda[i:j] = G.argmax(1) + 1
            mediana[i:j] = (np.cumsum(G, 1) >= 0.5).argmax(1) + 1
            kmed[i:j] = G @ np.arange(1, N + 1)
            escala[m] = float(w @ rej.esc)
            continue
        We += w
        P0 += g[0].sum(0)
        if d["se_fue"][m]:
            np.add.at(E, (iuw, bb_[-1]), g[-1])
        if L > 1:
            izq = al[:-1] * (w[None, :] / (nor[:-1] * sg[:-1]))[:, :, None]
            der = b[1:] * be[1:]
            su = ss[:-1]; bu = bb_[:-1]
            key = su * N_BLOQUES + bu
            for kk in np.unique(key):
                u = key == kk
                q, bq = divmod(int(kk), N_BLOQUES)
                xq = np.einsum("tqn,tqm->qnm", izq[u], der[u])     # (nQ, N, N)
                if nP == 1:
                    X[0, q, bq] += xq.sum(0)
                else:
                    np.add.at(X, (iuw, q, bq), xq)
            for q in np.unique(su):
                u = su == q
                gu = g[:-1][u]
                W[q] += gu.sum(0)
                R[q] += np.tensordot(r2[i:j - 1][u], gu, 1)
    if final:
        return dict(LL=LL, moda=moda, mediana=mediana, kmed=kmed, escala=escala)
    X *= A
    return dict(LL=LL, X=X, E=E, P0=P0, W=W, R=R, We=We)


def _logit(u):
    u = np.clip((u - C_MIN) / (1 - C_MIN), 1e-6, 1 - 1e-6)
    return np.log(u / (1 - u))


def _expit(z):
    return C_MIN + (1 - C_MIN) / (1 + np.exp(-z))


def paso_m(e, N, th, dt, saltos, ctx):
    """ctx: dict with A (bond load), n_frames, d and agotar (bool)."""
    A_c, nf, d = ctx["A"], ctx["n_frames"], ctx["d"]

    def menos_tasas(z):
        kon, S = np.exp(z[0]), np.exp(z[1])
        c_fin = _expit(z[2]) if ctx["agotar"] else 1.0
        cb = c_bloques(A_c, dt, nf, c_fin) if ctx["agotar"] else np.ones(N_BLOQUES)
        A, sal = tablas(N, kon, S, cb, dt, saltos, ctx["rej"].uw)
        v = -(e["X"] * np.log(A)).sum() - (e["E"] * np.log(sal)).sum()
        if ctx["agotar"]:
            v -= ll_aterrizajes(d, A_c, dt, nf, c_fin)
        return v

    z0 = [np.log(th["kon"]), np.log(th["S"])]
    if ctx["agotar"]:
        z0.append(_logit(th["c_fin"]))
    y = minimize(menos_tasas, z0, method="Nelder-Mead", options=NM).x
    nuevo = dict(th, kon=float(np.exp(y[0])), S=float(np.exp(y[1])),
                 c_fin=float(_expit(y[2])) if ctx["agotar"] else 1.0)

    def menos_em(z):
        v = varianza(N, dict(D_anchor=np.exp(z[0]), c=np.exp(z[1]), off=np.exp(z[2])), dt, saltos, ctx["rej"].esc)
        return (e["W"] * np.log(v) + e["R"] / (2 * v)).sum()

    x = minimize(menos_em, np.log([th["D_anchor"], max(th["c"], 1e-3), max(th["off"], 1e-5)]),
                 method="Nelder-Mead", options=NM).x
    nuevo.update(D_anchor=float(np.exp(x[0])), c=float(np.exp(x[1])), off=float(max(np.exp(x[2]), OFF_MIN)))
    lg = minimize_scalar(lambda u: -(e["We"] @ prior_escala(np.exp(u), ctx["rej"])), bounds=np.log([0.04, 0.6]),
                         method="bounded").x
    nuevo["sigma_D"] = float(np.exp(lg))
    pi = np.maximum(e["P0"] / e["P0"].sum(), 1e-6)
    return nuevo, pi / pi.sum()


CLAVES = ("kon", "S", "D_anchor", "c", "off", "sigma_D", "c_fin")


def _vec(th):
    v = [np.log(max(th[k], OFF_MIN)) for k in CLAVES[:-1]]
    return np.array(v + [_logit(th["c_fin"])])


def _dic(v, agotar):
    th = dict(zip(CLAVES[:-1], np.exp(v[:-1]).astype(float)))
    th["sigma_D"] = float(np.clip(th["sigma_D"], 0.04, 0.6))
    th["off"] = max(th["off"], OFF_MIN)
    th["c_fin"] = float(_expit(v[-1])) if agotar else 1.0
    return th


def ajustar(d, N, dt, th, pi, ctx, max_pasos=150, tol=0.2, verboso=False):
    """EM + SQUAREM (as in v2). Stops when a cycle gains less than `tol` in logL."""
    saltos = ctx["saltos"]
    hist, n = [], 0

    def ll_total(e, th):
        extra = ll_aterrizajes(d, ctx["A"], dt, ctx["n_frames"], th["c_fin"]) if ctx["agotar"] else 0.0
        return e["LL"] + extra

    def E(th, pi):
        nonlocal n
        n += 1
        cb = c_bloques(ctx["A"], dt, ctx["n_frames"], th["c_fin"]) if ctx["agotar"] else np.ones(N_BLOQUES)
        e = paso_e(d, N, th, pi, dt, saltos, cb, rej=ctx["rej"])
        e["LLT"] = ll_total(e, th)
        hist.append(dict(it=n, loglik=e["LLT"], **th))
        if verboso:
            print(n, "LL %.1f" % e["LLT"], {k: round(v, 5) for k, v in th.items()}, flush=True)
        return e

    e0 = E(th, pi)
    convergio = False
    while n < max_pasos:
        th1, pi1 = paso_m(e0, N, th, dt, saltos, ctx)
        e1 = E(th1, pi1)
        th2, pi2 = paso_m(e1, N, th1, dt, saltos, ctx)
        v0, v1, v2 = _vec(th), _vec(th1), _vec(th2)
        r, v = v1 - v0, (v2 - v1) - (v1 - v0)
        a = -np.linalg.norm(r) / max(np.linalg.norm(v), 1e-12)
        a = float(np.clip(a, -10, -1))
        vs = np.clip(v0 - 2 * a * r + a * a * v, v2 - 0.7, v2 + 0.7)
        ths = _dic(vs, ctx["agotar"])
        es = E(ths, pi2)
        if not np.isfinite(es["LLT"]) or es["LLT"] < e1["LLT"]:
            ths = th2
            es = E(ths, pi2)
        gana = es["LLT"] - e0["LLT"]
        th, pi, e0 = ths, pi2, es
        if gana < tol:
            convergio = True
            break
    return th, pi, e0["LLT"], hist, convergio


def arranque(d, N, dt, previo):
    """Start from a row of previous estimates (v5) or, if there is none, from the data."""
    pi = np.zeros(N); pi[0] = 0.95; pi[1:] = 0.05 / (N - 1)
    if previo is not None:
        th = dict(kon=float(previo["kon_c"]), S=float(previo["koff_kdig"]),
                  D_anchor=float(previo["D_anchor"]), c=float(max(previo["c"], 1e-3)),
                  off=1e-3, sigma_D=float(previo["sigma_D"]), c_fin=1.0)
        return th, pi
    pos = np.zeros(d["n"], np.int64)
    for i, j in d["tramos"]:
        pos[i:j] = np.arange(j - i)
    sel = (pos <= 3) & (d["s"] == 1) & ~d["ultimo"]
    v0 = float(d["r2"][sel].mean() / 2)
    d1 = max(v0 / (2 * dt), 1e-3)
    return dict(kon=0.01, S=0.01, D_anchor=1.25 * d1, c=0.2 / d1, off=1e-3, sigma_D=0.15, c_fin=1.0), pi


def n_param(N, agotar):
    # kon, S, D_anchor, c, off, sigma_D + pi (N-1) [+ c_fin]
    return 6 + (N - 1) + (1 if agotar else 0)


def procesar(ruta, N, dt, n_frames, label_fraction, salida, previo=None, movie_id=None,
             agotamiento=True, verboso=False, het=False, n_d=N_D_HET):
    """Fits one movie: model M0 (no depletion) and M1 (with depletion), chooses by BIC.

    Writes params/<id>.json, bonds/<id>.parquet and escalas/<id>.parquet."""
    ruta, salida = Path(ruta), Path(salida)
    movie_id = movie_id or ruta.stem
    fj = salida / "params" / f"{movie_id}.json"
    if fj.exists():
        return json.loads(fj.read_text())
    t0 = time.time()
    df = H.cargar(ruta)
    d = preparar(df, n_frames, dt)
    saltos = np.unique(d["s"])
    n_obs = int((~d["ultimo"]).sum())
    th, pi = arranque(d, N, dt, previo)
    rej = Rejilla(het, n_d)
    ctx = dict(A=np.zeros(n_frames + 1), n_frames=n_frames, d=d, agotar=False, saltos=saltos, rej=rej)

    # M0: no depletion (v5 plus the additive term)
    th0, pi0, ll0, h0, conv0 = ajustar(d, N, dt, th, pi, ctx, verboso=verboso)
    f0 = paso_e(d, N, th0, pi0, dt, saltos, np.ones(N_BLOQUES), final=True, rej=rej)
    A = carga_enlaces(d, f0["kmed"], n_frames, dt, label_fraction)
    res = dict(M0=dict(th=th0, LL=ll0, vueltas=len(h0), convergio=conv0,
                       BIC=-2 * ll0 + n_param(N, False) * np.log(n_obs)))
    elegido, th_f, pi_f, f_f = "M0", th0, pi0, f0
    if agotamiento:
        ctx1 = dict(ctx, A=A, agotar=True)
        th1 = dict(th0, c_fin=0.8)
        th1, pi1, ll1, h1, conv1 = ajustar(d, N, dt, th1, pi0, ctx1, verboso=verboso)
        # the logL of M0 already includes the landings with c = 1 (constant): comparable
        ll0_land = ll0
        bic1 = -2 * ll1 + n_param(N, True) * np.log(n_obs)
        res["M1"] = dict(th=th1, LL=ll1, vueltas=len(h1), convergio=conv1, BIC=bic1)
        res["dLL"] = ll1 - ll0_land
        if bic1 < res["M0"]["BIC"]:
            elegido, th_f, pi_f = "M1", th1, pi1
            cb = c_bloques(A, dt, n_frames, th1["c_fin"])
            f_f = paso_e(d, N, th1, pi1, dt, saltos, cb, final=True, rej=rej)
    for sub in ("bonds", "params", "escalas"):
        (salida / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(track_id=df.track_id.to_numpy(), frame=df.frame.to_numpy(),
                      moda=f_f["moda"], mediana=f_f["mediana"],
                      kmed=f_f["kmed"].astype(np.float32))).to_parquet(
        salida / "bonds" / f"{movie_id}.parquet", index=False)
    pd.DataFrame(dict(track_id=[df.track_id.iat[i] for i, _ in d["tramos"]], escala=f_f["escala"])).to_parquet(
        salida / "escalas" / f"{movie_id}.parquet", index=False)
    th1 = res.get("M1", res["M0"])["th"]
    out = dict(movie_id=movie_id, N=int(N), dt=float(dt), n_frames=int(n_frames), het=bool(het),
               escalas_D=int(rej.nQ // rej.nU),
               label_fraction=float(label_fraction), filas=int(d["n"]), trazas=len(d["tramos"]),
               n_obs=n_obs, elegido=elegido, **th_f, pi=pi_f.tolist(),
               A_T=float(A[-1]), c_fin_M1=float(th1["c_fin"]), kon_M1=float(th1["kon"]),
               S_M1=float(th1["S"]), kon_M0=float(th0["kon"]), S_M0=float(th0["S"]),
               modelos={k: (dict(v, th=v["th"]) if isinstance(v, dict) else v) for k, v in res.items()},
               segundos=round(time.time() - t0, 1))
    tmp = fj.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, default=float))
    tmp.rename(fj)
    return out
