# -*- coding: utf-8 -*-
"""Entrenamiento y evaluación del HMM gaussiano libre + BIC (reto 2.11).

Reutiliza el motor del repositorio (`../hmm_libre/bdhmm.py`, forward-backward vectorizado) y le
añade lo que el análisis original dejó como "variantes para probar":

  * varias inicializaciones por K (se queda la de mayor logL)            -> evita mínimos locales
  * decodificación por marginales posteriores (moda) además de Viterbi   -> métrica por posición
  * tres convenciones para pasar etiquetas de pasos a posiciones:
        in  = la posición t toma el paso (t-1 -> t)   [la del script original]
        out = la posición t toma el paso (t -> t+1)
        avg = promedio de las marginales de los dos pasos adyacentes
  * nombrado de estados sin verdad con la ley D(k) = D_a/(k+delta)       -> estado -> nº de enlaces
  * proyección física a posteriori: con K = N estados nombrados 1..N, se ajustan kon·c y
    koff+kdig por máxima verosimilitud sobre las transiciones esperadas del HMM libre (incluida la
    salida de la superficie al final de la traza), y D_anchor = D_estado1·(1+delta).

No lee nunca la columna `bonds` para ajustar; solo para evaluar.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "hmm_libre"))
import bdhmm  # noqa: E402


# ------------------------------------------------------------------ preparación
def tramos(d):
    """Corta cada traza en tramos sin huecos. Devuelve tabla de pasos, r², largos y la marca de
    'último tramo de una traza que se va antes del final de la película'."""
    d = d.sort_values(["track_id", "frame"]).reset_index(drop=True)
    seg = (d.groupby("track_id").frame.diff() != 1).cumsum()
    d = d.assign(seg=seg)
    d["dx"] = d.groupby("seg").x_um.diff()
    d["dy"] = d.groupby("seg").y_um.diff()
    s = d.dropna(subset=["dx"])
    s = s[s.groupby("seg").seg.transform("size") >= 3].copy()
    lens = s.groupby("seg", sort=False).size().to_numpy()
    r2 = (s.dx ** 2 + s.dy ** 2).to_numpy(float)
    return d, s, r2, lens


def n_params(K, trans):
    t = 2 * (K - 1) if trans == "bd" else K * (K - 1)
    return K + t + (K - 1)


# ------------------------------------------------------------------ ajuste con varias semillas
def ajustar(r2, lens, K, trans, n_init=3, n_iter=150, seed=0, batches=None, previo=None):
    """Arranques: (0) el del script original (escalera geométrica), (1) partir el estado más
    ocupado de la mejor solución con K-1 estados (si se da `previo`), (2..) escaleras al azar."""
    g = np.random.default_rng(seed + 17 * K)
    v = np.mean(r2) / 2
    mejor = None; lls = []
    for i in range(n_init):
        if i == 0 or K == 1:
            s2i = None
        elif i == 1 and previo is not None:
            s2p = np.asarray(previo["s2"]); occ = previo["post"].mean(0)
            j = int(np.argmax(occ))
            s2i = np.sort(np.r_[np.delete(s2p, j), s2p[j] * 1.15, s2p[j] / 1.15])[::-1]
        else:
            base = np.geomspace(1, 0.12 + 0.08 * g.random(), K) * np.exp(0.25 * g.normal(size=K))
            s2i = np.sort(v * 2.0 * base)[::-1]
        fr = bdhmm.fit(r2, lens, K, n_iter=n_iter, birth_death=(trans == "bd"), batches=batches, s2_init=s2i,
                       tol=1e-6)
        lls.append(fr["ll"])
        if mejor is None or fr["ll"] > mejor["ll"]:
            mejor = fr
        if K == 1:
            break
    mejor["lls_inits"] = lls
    return mejor


def xi_esperado(fr):
    """Transiciones esperadas entre estados con los parámetros finales (una pasada E)."""
    K = len(fr["s2"]); XI = np.zeros((K, K))
    for R, rr, cc, src in fr["batches"]:
        _, xi, _, _ = bdhmm.forward_backward(R, fr["s2"], fr["A"], fr["pi"])
        XI += xi
    return XI


# ------------------------------------------------------------------ etiquetas
def a_posiciones(d, s, post, conv="in"):
    """Marginales por paso -> marginales por posición (todas las filas de la película)."""
    K = post.shape[1]
    n = len(d)
    P = np.zeros((n, K)); W = np.zeros(n)
    idx_in = s.index.to_numpy()                    # fila t recibe el paso (t-1 -> t)
    if conv in ("in", "avg"):
        P[idx_in] += post; W[idx_in] += 1
    if conv in ("out", "avg"):
        idx_out = idx_in - 1                       # fila t-1 recibe el mismo paso como saliente
        P[idx_out] += post; W[idx_out] += 1
    ok = W > 0
    P[ok] /= W[ok, None]
    # filas sin paso (tramos de < 3 pasos, huecos): rellenar dentro de la traza
    lab = np.where(ok, P.argmax(1) + 1, 0)
    lab = pd.Series(np.where(lab > 0, lab, np.nan)).groupby(d.track_id.to_numpy()).transform(
        lambda v: v.bfill().ffill()).fillna(1).astype(int).to_numpy()
    return lab


def viterbi_posiciones(d, s, r2, fr):
    st = bdhmm.viterbi_all(r2, fr) + 1
    lab = np.full(len(d), np.nan)
    lab[s.index.to_numpy()] = st
    return pd.Series(lab).groupby(d.track_id.to_numpy()).transform(lambda v: v.bfill().ffill()).fillna(1).astype(int).to_numpy()


def nombres_ley(D, delta=0.25, nmax=6):
    """estado j -> k con D(k) = D_a/(k+delta), D_a = D_1·(1+delta)  (sin verdad)."""
    D = np.asarray(D)
    Da = D[0] * (1 + delta)
    k = np.clip(np.rint(Da / D - delta), 1, nmax).astype(int)
    return k


# ------------------------------------------------------------------ métricas
def _ari_nmi(y, p):
    y = np.asarray(y); p = np.asarray(p)
    _, yi = np.unique(y, return_inverse=True); _, pi_ = np.unique(p, return_inverse=True)
    C = np.zeros((yi.max() + 1, pi_.max() + 1)); np.add.at(C, (yi, pi_), 1)
    n = C.sum(); c2 = lambda x: x * (x - 1) / 2
    sij = c2(C).sum(); a = c2(C.sum(1)).sum(); b = c2(C.sum(0)).sum()
    exp = a * b / c2(n); mx = (a + b) / 2
    ari = (sij - exp) / (mx - exp) if mx != exp else 1.0
    Pij = C / n; Pi = Pij.sum(1); Pj = Pij.sum(0)
    nz = Pij > 0
    mi = (Pij[nz] * np.log(Pij[nz] / (Pi[:, None] * Pj[None, :])[nz])).sum()
    hy = -(Pi[Pi > 0] * np.log(Pi[Pi > 0])).sum(); hp = -(Pj[Pj > 0] * np.log(Pj[Pj > 0])).sum()
    nmi = mi / np.sqrt(hy * hp) if hy > 0 and hp > 0 else 0.0
    return float(ari), float(nmi)


def metricas(y, k_pred):
    e = np.abs(np.asarray(k_pred) - np.asarray(y))
    return dict(exacto=float((e == 0).mean()), pm1=float((e <= 1).mean()), mae=float(e.mean()))


def evaluar(y, est, D, nmax, delta):
    """est: estados 1..K por posición. Devuelve métricas con tres nombrados."""
    est = np.asarray(est); y = np.asarray(y)
    out = {}
    out["ordinal"] = metricas(y, np.minimum(est, nmax))
    kl = nombres_ley(D, delta, nmax)
    out["ley"] = metricas(y, kl[est - 1]); out["ley"]["nombres"] = kl.tolist()
    mp = pd.Series(y).groupby(est).agg(lambda v: v.value_counts().idxmax())
    out["mapeo_verdad"] = metricas(y, mp.reindex(est).to_numpy())
    ari, nmi = _ari_nmi(y, est)
    out["ARI"] = ari; out["NMI"] = nmi
    return out


# ------------------------------------------------------------------ proyección física de las transiciones
def _expm_bd(N, kon, mu, t):
    """exp(Q t) para el nacimiento-muerte con estado 0 absorbente (estados 0..N)."""
    Q = np.zeros((N + 1, N + 1))
    for k in range(1, N + 1):
        if k < N:
            Q[k, k + 1] = kon * (N - k)
        Q[k, k - 1] = mu * k
        Q[k, k] = -Q[k].sum()
    return np.maximum(_expm(Q * t), 1e-300)


def _expm(M):
    """exp(M) por escalado y cuadrado con Taylor de orden 14 (estable para generadores pequeños)."""
    nrm = np.abs(M).sum(1).max()
    s = max(0, int(np.ceil(np.log2(nrm / 0.25)))) if nrm > 0 else 0
    A = M / 2 ** s
    E = np.eye(len(M)); T = np.eye(len(M))
    for i in range(1, 15):
        T = T @ A / i; E = E + T
    for _ in range(s):
        E = E @ E
    return E


def cinetica_desde_libre(XI, salidas, N, dt):
    """Máxima verosimilitud de (kon·c, koff+kdig) dadas las transiciones esperadas XI (N×N, estados
    nombrados 1..N) y las salidas esperadas por estado (vector N): búsqueda en rejilla log + refinado."""
    def nll(lk, lm):
        P = _expm_bd(N, np.exp(lk), np.exp(lm), dt)
        return -(XI * np.log(P[1:, 1:])).sum() - (salidas * np.log(P[1:, 0])).sum()
    best = (np.inf, 0, 0)
    for lk in np.linspace(np.log(1e-4), np.log(0.3), 40):
        for lm in np.linspace(np.log(1e-4), np.log(0.3), 40):
            v = nll(lk, lm)
            if v < best[0]:
                best = (v, lk, lm)
    _, lk, lm = best; h = 0.2
    for _ in range(40):                                   # refinado por coordenadas
        mejora = False
        for dk, dm in ((h, 0), (-h, 0), (0, h), (0, -h)):
            v = nll(lk + dk, lm + dm)
            if v < best[0]:
                best = (v, lk + dk, lm + dm); lk, lm = lk + dk, lm + dm; mejora = True
        if not mejora:
            h /= 2
            if h < 1e-4:
                break
    return float(np.exp(lk)), float(np.exp(lm))


def salidas_esperadas(d, s, post, n_frames, margen=10):
    """Para cada traza que termina antes del final de la película, marginal del estado en su último
    paso observado = 'salida' esperada desde ese estado."""
    K = post.shape[1]
    tab = pd.DataFrame(post, index=s.index)
    tab["track_id"] = s.track_id.to_numpy(); tab["frame"] = s.frame.to_numpy()
    last = tab.groupby("track_id").tail(1)
    fin_traza = d.groupby("track_id").frame.max()
    se_fue = fin_traza.reindex(last.track_id).to_numpy() < n_frames - margen
    return last.iloc[:, :K].to_numpy()[se_fue].sum(0)


# ------------------------------------------------------------------ una película completa
def posterior(fr, r2):
    post = np.zeros((len(r2), len(fr["s2"])))
    for R, rr, cc, src in fr["batches"]:
        g, _, _, _ = bdhmm.forward_backward(R, fr["s2"], fr["A"], fr["pi"])
        post[src] = g[rr, cc]
    return post


def ajustar_con_cache(cache, tr, K, r2, lens, batches, n_init, previo):
    """Como `ajustar`, pero guarda/lee el ajuste en <cache>/<tr>_K<K>.npz (para reanudar)."""
    if cache is None:
        return ajustar(r2, lens, K, tr, n_init=n_init, batches=batches, previo=previo)
    f = os.path.join(cache, f"{tr}_K{K}.npz")
    if os.path.exists(f):
        z = np.load(f)
        fr = dict(s2=z["s2"], A=z["A"], pi=z["pi"], ll=float(z["ll"]), iters=int(z["iters"]),
                  lls_inits=list(z["lls"]), batches=batches)
        fr["post"] = posterior(fr, r2)
        return fr
    fr = ajustar(r2, lens, K, tr, n_init=n_init, batches=batches, previo=previo)
    os.makedirs(cache, exist_ok=True)
    tmp = f + ".tmp.npz"
    np.savez(tmp, s2=fr["s2"], A=fr["A"], pi=fr["pi"], ll=fr["ll"], iters=fr["iters"], lls=np.array(fr["lls_inits"]))
    os.replace(tmp, f)
    return fr


def procesar(d, dt, N, Ks=range(1, 9), transs=("bd", "full"), n_init=3, delta=0.25, n_frames=None,
             movie_id="?", log=print, cache=None, batch=128):
    t0 = time.time()
    d, s, r2, lens = tramos(d)
    batches = bdhmm.make_batches(r2, lens, size=batch)
    n = len(r2)
    n_frames = n_frames or int(d.frame.max()) + 1
    filas_bic, evals, cin = [], [], []
    tiene_verdad = "bonds" in d
    for tr in transs:
        fits = {}
        for K in Ks:
            t1 = time.time()
            fr = ajustar_con_cache(cache, tr, K, r2, lens, batches, n_init, fits.get(K - 1))
            p = n_params(K, tr)
            bic = -2 * fr["ll"] + p * np.log(n); aic = -2 * fr["ll"] + 2 * p
            D = fr["s2"] / (2 * dt)
            fits[K] = fr
            filas_bic.append(dict(movie_id=movie_id, dt_s=dt, trans=tr, K=K, n_pasos=n, logL=fr["ll"], BIC=bic, AIC=aic,
                                  D_estados=json.dumps([round(float(x), 4) for x in D]),
                                  ocupacion=json.dumps([round(float(x), 3) for x in fr["post"].mean(0)]),
                                  lls_inits=json.dumps([round(float(x), 1) for x in fr["lls_inits"]]),
                                  iter=fr["iters"], seg=round(time.time() - t1, 1)))
            log(f"  {movie_id} {tr} K={K} logL={fr['ll']:.1f} BIC={bic:.0f} D={np.round(D, 3).tolist()} "
                f"inits={np.round(fr['lls_inits'], 1).tolist()} ({time.time() - t1:.1f}s)")
        sub = [f for f in filas_bic if f["trans"] == tr]
        kb = min(sub, key=lambda f: f["BIC"])["K"]
        ka = min(sub, key=lambda f: f["AIC"])["K"]
        for f in sub:
            f["K_BIC"] = kb; f["K_AIC"] = ka
        # evaluación: K de BIC y K = N
        for K in sorted({kb, min(N, max(Ks))}):
            fr = fits[K]; D = fr["s2"] / (2 * dt)
            if tiene_verdad:
                y = d.bonds.to_numpy()
                for dec in ("viterbi", "post_in", "post_out", "post_avg"):
                    if dec == "viterbi":
                        est = viterbi_posiciones(d, s, r2, fr)
                    else:
                        est = a_posiciones(d, s, fr["post"], conv=dec.split("_")[1])
                    ev = evaluar(y, est, D, N, delta)
                    evals.append(dict(movie_id=movie_id, trans=tr, K=K, elegido_BIC=(K == kb), decod=dec,
                                      exacto_ordinal=ev["ordinal"]["exacto"], pm1_ordinal=ev["ordinal"]["pm1"],
                                      mae_ordinal=ev["ordinal"]["mae"],
                                      exacto_ley=ev["ley"]["exacto"], pm1_ley=ev["ley"]["pm1"], mae_ley=ev["ley"]["mae"],
                                      nombres_ley=json.dumps(ev["ley"]["nombres"]),
                                      exacto_mapeo=ev["mapeo_verdad"]["exacto"], pm1_mapeo=ev["mapeo_verdad"]["pm1"],
                                      ARI=ev["ARI"], NMI=ev["NMI"]))
            if K == N and tr in ("bd", "full"):
                XI = xi_esperado(fr)
                sal = salidas_esperadas(d, s, fr["post"], n_frames)
                kon_c, mu = cinetica_desde_libre(XI, sal, N, dt)
                cin.append(dict(movie_id=movie_id, trans=tr, K=K, kon_c=kon_c, koff_kdig=mu,
                                D1=float(D[0]), D_anchor=float(D[0] * (1 + delta)),
                                D_estados=json.dumps([round(float(x), 4) for x in D])))
    log(f"  {movie_id} listo en {time.time() - t0:.0f}s")
    return pd.DataFrame(filas_bic), pd.DataFrame(evals), pd.DataFrame(cin)
