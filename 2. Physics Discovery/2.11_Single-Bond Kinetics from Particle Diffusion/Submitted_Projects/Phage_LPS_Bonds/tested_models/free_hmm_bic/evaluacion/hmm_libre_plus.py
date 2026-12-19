# -*- coding: utf-8 -*-
"""HMM gaussiano libre mejorado para los casos difíciles del reto 2.11.

Cambios respecto al HMM libre del repositorio (`bdhmm.py`), cada uno dirigido a un caso difícil:

  1. Huecos sin cortar la traza: el paso de s fotogramas usa M^s y varianza s·v_j.        [tramos cortos]
  2. Estado por POSICIÓN (la posición t emite el paso t -> t+1): todas las filas reciben
     etiqueta directa, sin rellenar.
  3. Salida de la superficie: estado absorbente de salida con probabilidad x_j por fotograma;
     las trazas que terminan antes del final de la película se multiplican por x_j.   [k = 1 al final]
     La distribución inicial solo se aplica al aterrizaje (no tras cada hueco).
  4. Escala de D por traza (e = D_traza / D_película) marginalizada sobre una rejilla, con pesos
     aprendidos: absorbe el ±20 % por partícula.                                     [partículas lentas/rápidas]
  5. Opcional, semi-libre: escalera de varianzas v_j = c/(j + delta) (2 parámetros en vez de K),
     con c y delta aprendidos. Evita estados degenerados y nombra j = j enlaces.     [k altos, dt = 5 s, N = 18]

Transiciones libres con banda (1 = solo j±1, 2 = hasta j±2). No usa la columna bonds.
"""
import time

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ datos
def preparar(d, n_frames, margen=10):
    d = d.sort_values(["track_id", "frame"]).reset_index(drop=True)
    tid = d.track_id.to_numpy(); fr = d.frame.to_numpy().astype(np.int64)
    x = d.x_um.to_numpy(float); y = d.y_um.to_numpy(float)
    n = len(d)
    ultimo = np.r_[tid[1:] != tid[:-1], True]
    s = np.ones(n, np.int64); r2 = np.full(n, np.nan)
    s[:-1] = fr[1:] - fr[:-1]
    r2[:-1] = (x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2
    r2[ultimo] = np.nan; s[ultimo] = 1
    ini = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1]])
    lens = np.diff(np.r_[ini, n])
    se_fue = fr[ini + lens - 1] < n_frames - margen
    return d, r2, s, ini, lens, se_fue


def lotes(r2, s, ini, lens, se_fue, G, K, presupuesto=1.2e7):
    """Agrupa trazas de largo parecido; cada lote cabe en ~presupuesto celdas (T·S·G·K)."""
    orden = np.argsort(lens)
    out = []; i = 0
    while i < len(orden):
        j = i + 1
        while j < len(orden) and (j - i + 1) * lens[orden[j]] * G * K <= presupuesto:
            j += 1
        ids = orden[i:j]; L = lens[ids]; T = int(L.max()); S = len(ids)
        R = np.full((T, S), np.nan); Sg = np.ones((T, S), np.int64); src = np.full((T, S), -1)
        for c, k in enumerate(ids):
            a, l = ini[k], lens[k]
            R[:l, c] = r2[a:a + l]; Sg[:l, c] = s[a:a + l]; src[:l, c] = np.arange(a, a + l)
        out.append(dict(R=R, Sg=Sg, L=L, sale=se_fue[ids], src=src))
        i = j
    return out


# ------------------------------------------------------------------ forward-backward con rejilla de escalas
def _potencias(M, smax):
    P = {1: M}
    for k in range(2, smax + 1):
        P[k] = P[k - 1] @ M
    return P


def fb_lote(b, v, Mp, x, pi, e, logw, est):
    R, Sg, L, sale = b["R"], b["Sg"], b["L"], b["sale"]
    T, S = R.shape; G = len(e); K = len(v)
    SG = S * G
    valido = ~np.isnan(R)
    dentro = np.arange(T)[:, None] < L[None, :]
    var = (Sg[:, :, None] * e[None, None, :])[..., None] * v[None, None, None, :]          # T,S,G,K
    Rz = np.where(valido, R, 0.0)
    logB = -np.log(2 * np.pi * var) - Rz[:, :, None, None] / (2 * var)
    logB = np.where(valido[:, :, None, None], logB, 0.0)
    lx = np.log(np.maximum(x, 1e-300))
    cols = np.flatnonzero(sale)
    logB[L[cols] - 1, cols] += lx[None, :]
    logB = logB.reshape(T, SG, K)
    del var
    dc = np.repeat(dentro, G, axis=1); sc = np.repeat(Sg, G, axis=1)
    hay_hueco = ((Sg != 1) & dentro).any(1)                  # fotogramas con algún paso de s > 1
    todos = dc.all(1)                                        # fotogramas donde ninguna traza terminó
    mx = logB.max(2, keepdims=True); B = np.exp(logB - mx); off = mx[..., 0]; del logB
    alpha = np.empty((T, SG, K)); c = np.ones((T, SG))
    a0 = pi[None, :] * B[0]; c[0] = a0.sum(1); alpha[0] = a0 / c[0][:, None]
    M1 = Mp[1]
    for t in range(1, T):
        prev = alpha[t - 1]
        tmp = prev @ M1
        if hay_hueco[t - 1]:
            st = sc[t - 1]; m = dc[t]
            for sv in np.unique(st[m]):
                if sv != 1:
                    q = (st == sv) & m
                    tmp[q] = prev[q] @ Mp[int(sv)]
        a = tmp * B[t]; ct = a.sum(1)
        if todos[t]:
            alpha[t] = a / ct[:, None]; c[t] = ct
        else:
            m = dc[t]
            alpha[t] = np.where(m[:, None], a / np.where(m, ct, 1.0)[:, None], prev)
            c[t] = np.where(m, ct, 1.0)
    llc = (np.log(c) + np.where(dc, off, 0.0)).sum(0).reshape(S, G)
    lp = logw[None, :] + llc
    mxl = lp.max(1, keepdims=True)
    llt = (mxl[:, 0] + np.log(np.exp(lp - mxl).sum(1)))
    rho = np.exp(lp - llt[:, None]); rc = rho.reshape(-1)
    beta = np.ones((T, SG, K))
    M1T = M1.T
    XI = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        bb = B[t + 1] * beta[t + 1]
        tmp = bb @ M1T
        if hay_hueco[t] or not todos[t + 1]:
            m = dc[t + 1]; st = sc[t]
            if hay_hueco[t]:
                for sv in np.unique(st[m]):
                    if sv != 1:
                        q = (st == sv) & m
                        tmp[q] = bb[q] @ Mp[int(sv)].T
            beta[t] = np.where(m[:, None], tmp / c[t + 1][:, None], beta[t + 1])
            sel = m & (st == 1)
            if sel.any():
                wa = alpha[t][sel] * (rc[sel] / c[t + 1][sel])[:, None]
                XI += wa.T @ bb[sel]
        else:
            ic = 1.0 / c[t + 1]
            beta[t] = tmp * ic[:, None]
            XI += (alpha[t] * (rc * ic)[:, None]).T @ bb
    est["XI"] += XI * M1
    gam = alpha * beta; del alpha, beta, B
    gam /= np.maximum(gam.sum(2, keepdims=True), 1e-300)
    g4 = gam.reshape(T, S, G, K) * rho[None, :, :, None]
    gpos = g4.sum(2)                                                                     # T,S,K
    w_r = np.where(valido, Rz / Sg, 0.0)
    est["num"] += np.einsum("tsgk,ts,g->k", g4, w_r, 1.0 / e)
    est["den"] += np.einsum("tsgk,ts->k", g4, valido.astype(float))
    est["EX"] += gpos[L[cols] - 1, cols].sum(0) if len(cols) else 0.0
    est["pi"] += gpos[0].sum(0)
    est["w"] += rho.sum(0)
    est["ll"] += llt.sum()
    est["n_tr"] += S
    return gpos, rho


# ------------------------------------------------------------------ emisión por transición (desenfoque)
def fb_lote_par(b, v, Mp, x, pi, e, logw, est):
    """Como fb_lote, pero el paso t -> t+1 se emite con los DOS estados (i en t, j en t+1):
    varianza (v_i + v_j)/2 · s · e. Recoge el desenfoque cuando k cambia dentro del fotograma."""
    R, Sg, L, sale = b["R"], b["Sg"], b["L"], b["sale"]
    T, S = R.shape; G = len(e); K = len(v); SG = S * G
    valido = ~np.isnan(R)
    dentro = np.arange(T)[:, None] < L[None, :]
    dc = np.repeat(dentro, G, axis=1); sc = np.repeat(Sg, G, axis=1); vc = np.repeat(valido, G, axis=1)
    rc_ = np.repeat(np.where(valido, R, 0.0), G, axis=1)
    ec = np.tile(e, S)
    Vp = 0.5 * (v[:, None] + v[None, :])
    lx = np.log(np.maximum(x, 1e-300))
    ultimo = np.zeros((T, SG), bool)
    cols = np.flatnonzero(sale)
    for cidx in cols:
        ultimo[L[cidx] - 1, cidx * G:(cidx + 1) * G] = True
    hay_hueco = ((Sg != 1) & dentro).any(1)

    def W_t(t):
        """M^s ⊙ exp(log emisión) del paso t, normalizado por columna. Devuelve (W, off)."""
        var = (sc[t] * ec)[:, None, None] * Vp[None]
        lb = -np.log(2 * np.pi * var) - rc_[t][:, None, None] / (2 * var)
        lb = np.where(vc[t][:, None, None], lb, 0.0)
        mxb = lb.max((1, 2)); Bp = np.exp(lb - mxb[:, None, None])
        W = Mp[1][None] * Bp
        if hay_hueco[t]:
            st = sc[t]
            for sv in np.unique(st[dc[t]]):
                if sv != 1:
                    q = st == sv
                    W[q] = Mp[int(sv)][None] * Bp[q]
        return W, mxb

    alpha = np.empty((T, SG, K)); c = np.ones((T, SG)); off = np.zeros((T, SG))
    alpha[0] = pi[None, :]
    for t in range(1, T):
        W, mxb = W_t(t - 1)
        a = np.einsum("ci,cij->cj", alpha[t - 1], W)
        u = ultimo[t]
        if u.any():
            a[u] *= np.exp(lx)[None, :]
        m = dc[t]; ct = a.sum(1)
        alpha[t] = np.where(m[:, None], a / np.where(m, ct, 1.0)[:, None], alpha[t - 1])
        c[t] = np.where(m, ct, 1.0); off[t] = np.where(m, mxb, 0.0)
    llc = (np.log(c) + off).sum(0).reshape(S, G)
    lp = logw[None, :] + llc
    mxl = lp.max(1, keepdims=True)
    llt = mxl[:, 0] + np.log(np.exp(lp - mxl).sum(1))
    rho = np.exp(lp - llt[:, None]); rr = rho.reshape(-1)
    beta = np.ones((T, SG, K))
    XI = np.zeros((K, K)); NP = np.zeros((K, K)); QP = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        W, _ = W_t(t)
        m = dc[t + 1]
        bb = beta[t + 1].copy()
        u = ultimo[t + 1]
        if u.any():
            bb[u] *= np.exp(lx)[None, :]
        tmp = np.einsum("cij,cj->ci", W, bb) / c[t + 1][:, None]
        beta[t] = np.where(m[:, None], tmp, beta[t + 1])
        if m.any():
            wq = (rr[m] / c[t + 1][m])
            xi = alpha[t][m][:, :, None] * W[m] * bb[m][:, None, :] * wq[:, None, None]     # c,K,K
            uno = sc[t][m] == 1
            XI += xi[uno].sum(0)
            NP += xi.sum(0)
            QP += np.einsum("cij,c->ij", xi, rc_[t][m] / (sc[t][m] * ec[m]))
    gam = alpha * beta
    gam /= np.maximum(gam.sum(2, keepdims=True), 1e-300)
    gpos = (gam.reshape(T, S, G, K) * rho[None, :, :, None]).sum(2)
    est["XI"] += XI; est["NP"] += NP; est["QP"] += QP
    est["EX"] += gpos[L[cols] - 1, cols].sum(0) if len(cols) else 0.0
    est["pi"] += gpos[0].sum(0)
    est["w"] += rho.sum(0)
    est["ll"] += llt.sum()
    est["n_tr"] += S
    return gpos, rho


# ------------------------------------------------------------------ ajuste
class HMMPlus:
    def __init__(self, K, dt, banda=1, escala=True, ley=False, n_grid=5, z_max=0.4, delta0=0.24,
                 n_iter=150, tol=1e-6, log=None, salida=True, init="ley", v_init=None, aprender_delta=True,
                 par=False):
        self.K, self.dt, self.banda, self.escala, self.ley = K, dt, banda, escala, ley
        self.par = par
        if par:
            self.ley = ley = True                          # la emisión por par usa la escalera semi-libre
        self.aprender_delta = aprender_delta
        self.salida, self.init, self.v_init = salida, init, v_init
        self.e = np.exp(np.linspace(-z_max, z_max, n_grid)) if escala else np.ones(1)
        self.delta = delta0; self.n_iter, self.tol = n_iter, tol
        self.log = log or (lambda s: None)

    def _iniciar(self, r2, ini, lens):
        K = self.K
        primeros = np.concatenate([r2[a:a + min(3, l - 1)] for a, l in zip(ini, lens) if l > 1])
        v1 = np.nanmean(primeros) / 2                      # varianza por eje con k ~ 1 (aterrizaje)
        self.c = v1 * (1 + self.delta)
        self.v = self.c / (np.arange(1, K + 1) + self.delta)
        if self.init == "geom":                            # el arranque del script original
            self.v = np.nanmean(r2) / 2 * 2.0 * np.geomspace(1, 0.15, K)
        if self.v_init is not None:
            self.v = np.array(self.v_init, float)
        M = np.zeros((K, K))
        for j in range(K):
            nb = [i for i in range(K) if 0 < abs(i - j) <= self.banda]
            M[j, j] = 0.95
            for i in nb:
                M[j, i] = 0.04 / len(nb)
        self.x = np.full(K, 1e-4); self.x[0] = 0.01
        M = M * (1 - self.x)[:, None] / M.sum(1, keepdims=True)
        self.M = M
        self.pi = np.full(K, 0.1 / max(K - 1, 1)); self.pi[0] = 0.9
        G = len(self.e)
        z = np.log(self.e)
        self.w = np.exp(-0.5 * (z / 0.17) ** 2) if G > 1 else np.ones(1)
        self.w /= self.w.sum()

    def _m_ley(self, num, den):
        ks = np.arange(1, self.K + 1)
        if not self.aprender_delta:                        # delta fijo (calibrado con los ejemplos)
            self.c = (num * (ks + self.delta)).sum() / (2 * den.sum())
            return self.c / (ks + self.delta)
        best = None
        for dl in np.r_[np.linspace(0, 2, 81)]:
            c = (num * (ks + dl)).sum() / (2 * den.sum())
            v = c / (ks + dl)
            f = (den * np.log(v) + num / (2 * v)).sum()
            if best is None or f < best[0]:
                best = (f, dl, c)
        _, dl, c = best; h = 0.025
        for _ in range(30):
            for d2 in (dl - h, dl + h):
                if d2 < 0:
                    continue
                c2 = (num * (ks + d2)).sum() / (2 * den.sum()); v = c2 / (ks + d2)
                f = (den * np.log(v) + num / (2 * v)).sum()
                if f < best[0]:
                    best = (f, d2, c2)
            dl, c = best[1], best[2]; h /= 2
        self.delta, self.c = dl, c
        return c / (ks + dl)

    def _m_ley_par(self, NP, QP):
        ks = np.arange(1, self.K + 1)
        def evalua(dl):
            h = 0.5 * (1 / (ks[:, None] + dl) + 1 / (ks[None, :] + dl))
            c = (QP / h).sum() / (2 * NP.sum())
            f = (NP * np.log(c * h) + QP / (2 * c * h)).sum()
            return f, c
        if not self.aprender_delta:
            self.c = evalua(self.delta)[1]
            return self.c / (ks + self.delta)
        best = min((evalua(dl)[0], dl) for dl in np.linspace(0, 2, 81))
        dl = best[1]; h_ = 0.025
        for _ in range(30):
            for d2 in (dl - h_, dl + h_):
                if d2 >= 0:
                    f, _c = evalua(d2)
                    if f < best[0]:
                        best = (f, d2)
            dl = best[1]; h_ /= 2
        self.delta = dl; self.c = evalua(dl)[1]
        return self.c / (ks + dl)

    def _est_vacio(self):
        K, G = self.K, len(self.e)
        return dict(XI=np.zeros((K, K)), num=np.zeros(K), den=np.zeros(K), EX=np.zeros(K), pi=np.zeros(K),
                    w=np.zeros(G), ll=0.0, n_tr=0, NP=np.zeros((K, K)), QP=np.zeros((K, K)))

    def ajustar(self, d, n_frames):
        t0 = time.time()
        d, r2, s, ini, lens, se_fue = preparar(d, n_frames)
        self.d, self.r2 = d, r2
        self._iniciar(r2, ini, lens)
        K, G = self.K, len(self.e)
        if not self.salida:                                # sin modelo de salida: nadie "se va"
            se_fue = np.zeros_like(se_fue); self.x = np.full(K, 1e-12)
            self.M = self.M / self.M.sum(1, keepdims=True)
        self.lotes = lotes(r2, s, ini, lens, se_fue, G, K)
        smax = int(s.max())
        prev = -np.inf; self.hist = []
        for it in range(self.n_iter + 1):
            est = self._est_vacio()
            Mp = _potencias(self.M, smax)
            logw = np.log(np.maximum(self.w, 1e-300))
            fb = fb_lote_par if self.par else fb_lote
            for b in self.lotes:
                fb(b, self.v, Mp, self.x, self.pi, self.e, logw, est)
            ll = est["ll"]; self.hist.append(ll)
            if it == self.n_iter or (it > 0 and abs(ll - prev) < self.tol * abs(ll)):
                break
            prev = ll
            # paso M
            if self.par:
                self.v = self._m_ley_par(est["NP"], est["QP"])
            else:
                self.v = self._m_ley(est["num"], est["den"]) if self.ley else np.maximum(est["num"] / (2 * est["den"]), 1e-8)
            mask = np.abs(np.subtract.outer(np.arange(K), np.arange(K))) <= self.banda
            XI = np.where(mask, est["XI"], 0.0)
            tot = XI.sum(1) + est["EX"]
            self.M = XI / np.maximum(tot, 1e-300)[:, None]
            self.x = np.maximum(est["EX"] / np.maximum(tot, 1e-300), 1e-12)
            self.pi = np.maximum(est["pi"] / est["pi"].sum(), 1e-8); self.pi /= self.pi.sum()
            if G > 1:
                self.w = np.maximum(est["w"] / est["w"].sum(), 1e-6); self.w /= self.w.sum()
            if not self.ley:                                    # mantener el orden rápido -> lento
                o = np.argsort(-self.v)
                if (o != np.arange(K)).any():
                    self.v = self.v[o]; self.M = self.M[np.ix_(o, o)]; self.x = self.x[o]; self.pi = self.pi[o]
        self.ll = ll; self.iters = it; self.est = est; self.segundos = time.time() - t0
        self.log(f"    iter {it} ll {ll:.1f} v {np.round(self.v, 4).tolist()} delta {self.delta:.3f} "
                 f"({self.segundos:.0f}s)")
        return self

    def marginales(self):
        n = len(self.r2); K = self.K
        P = np.zeros((n, K))
        est = self._est_vacio()
        Mp = _potencias(self.M, int(max(b["Sg"].max() for b in self.lotes)))
        logw = np.log(np.maximum(self.w, 1e-300))
        esc = np.zeros(n)
        fb = fb_lote_par if self.par else fb_lote
        for b in self.lotes:
            gpos, rho = fb(b, self.v, Mp, self.x, self.pi, self.e, logw, est)
            ok = b["src"] >= 0
            P[b["src"][ok]] = gpos[ok]
            em = rho @ self.e                                  # escala esperada por traza
            esc[b["src"][ok]] = np.broadcast_to(em[None, :], b["src"].shape)[ok]
        self.est_final = est
        return P, esc

    def D_anchor(self, delta_fijo=0.24):
        em = float(np.exp((self.w * np.log(self.e)).sum()))
        if self.ley:
            return self.c * em / (2 * self.dt)
        return self.v[0] * em * (1 + delta_fijo) / (2 * self.dt)


def promediar_vecino(P, d):
    """La posición t queda entre el paso t-1 -> t (estado t-1) y el paso t -> t+1 (estado t):
    promedia las dos marginales dentro de la misma traza."""
    tid = d.track_id.to_numpy()
    mismo = np.r_[False, tid[1:] == tid[:-1]]
    Q = P.copy()
    Q[mismo] = 0.5 * (P[mismo] + P[np.flatnonzero(mismo) - 1])
    return Q


def decodificar(P):
    moda = P.argmax(1) + 1
    cdf = np.cumsum(P, 1)
    mediana = (cdf < 0.5).sum(1) + 1
    return moda, np.minimum(mediana, P.shape[1])
