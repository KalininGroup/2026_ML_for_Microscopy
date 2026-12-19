# -*- coding: utf-8 -*-
"""P1 (fagos), v2: HMM de nacimiento-muerte con escala de difusion por particula.

Igual que la v0 (../hmm_pelicula.py) salvo dos cosas:
  1. Cada traza tiene su propia escala e de D (D = e * D_anchor / k), desconocida:
     ln e ~ Normal(0, sigma_D), integrada sobre una rejilla de Q valores.
     sigma_D se ajusta con los datos de cada pelicula.
  2. M-step EXACTO de las tasas: maximiza  sum_s sum_ij X_s[i,j] log expm(Q dt s)[i,j]
     + sum_k E[k] log P(salir | k). La v0 contaba saltos netos por fotograma y perdia
     los que se cancelan o se acumulan dentro de un paso (tasas bajas, EM no monotono).
     Los huecos (s > 1) entran en las tasas y en la emision.

Nunca lee la columna `bonds`. Arranca del ajuste v0 de la misma pelicula y N si existe.
El EM se acelera con SQUAREM; si un salto baja la verosimilitud, se descarta.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

AQUI = Path(__file__).resolve().parent
for _p in (AQUI.parent, AQUI.parent / "v0_hmm"):
    if (_p / "hmm_pelicula.py").exists():
        sys.path.insert(0, str(_p))
        break
import hmm_pelicula as H  # noqa: E402

LOGE = np.linspace(-0.48, 0.48, 9)       # rejilla de ln(escala)
ESC = np.exp(LOGE)
OFF_MIN = 1e-6
NM = dict(xatol=1e-6, fatol=1e-7, maxiter=600)


def prior_escala(sigma):
    lp = -0.5 * (LOGE / sigma) ** 2
    return lp - np.log(np.exp(lp).sum())


def varianza(N, th, dt, saltos):
    """(S, Q, N): varianza por coordenada del paso de s fotogramas."""
    ks = np.arange(1, N + 1)
    return (2 * th["D_anchor"] * dt * np.asarray(saltos, float)[:, None, None]
            * ESC[None, :, None] / ks[None, None, :] + th["off"])


def paso_e(d, N, th, pi, dt, saltos, final=False):
    """Forward-backward de todas las trazas, con las Q escalas a la vez."""
    A_, salida = H.matrices(N, th["kon_c"], th["koff_kdig"], dt, saltos)
    A = [A_[int(s)] for s in saltos]
    AT = [a.T for a in A]
    V = varianza(N, th, dt, saltos)
    C0 = -np.log(2 * np.pi * V)
    I2 = 1 / (2 * V)
    lpr = prior_escala(th["sigma_D"])
    nS, nQ = len(saltos), len(ESC)
    si = np.searchsorted(saltos, d["s"])
    r2 = d["r2"]
    X = np.zeros((nS, N, N)); E = np.zeros(N); P0 = np.zeros(N)
    W = np.zeros((nS, nQ, N)); R = np.zeros((nS, nQ, N)); We = np.zeros(nQ)
    LL = 0.0
    if final:
        moda = np.empty(d["n"], np.int8); mediana = np.empty(d["n"], np.int8)
        escala = np.empty(len(d["tramos"]))
    for m, (i, j) in enumerate(d["tramos"]):
        L = j - i
        ss = si[i:j]
        lb = C0[ss] - r2[i:j, None, None] * I2[ss]          # (L, Q, N)
        lb[-1] = 0.0                                        # la ultima fila no tiene paso
        mx = lb.max(axis=2, keepdims=True)
        b = np.exp(lb - mx)
        al = np.empty((L, nQ, N)); c = np.empty((L, nQ))
        a = pi * b[0]
        c[0] = a.sum(1); a = a / c[0][:, None]; al[0] = a
        for t in range(1, L):
            a = (a @ A[ss[t - 1]]) * b[t]
            z = a.sum(1); c[t] = z
            a = a / z[:, None]; al[t] = a
        fin = salida if d["se_fue"][m] else np.ones(N)
        lq = mx[:, :, 0].sum(0) + np.log(c).sum(0) + np.log(al[-1] @ fin) + lpr
        mq = lq.max(); w = np.exp(lq - mq); sw = w.sum(); w /= sw
        LL += mq + np.log(sw)
        be = np.empty((L, nQ, N)); nor = np.empty((L, nQ))
        v = np.broadcast_to(fin, (nQ, N)); be[-1] = v
        for t in range(L - 2, -1, -1):
            v = (b[t + 1] * v) @ AT[ss[t]]
            z = v.sum(1); nor[t] = z
            v = v / z[:, None]; be[t] = v
        g = al * be
        sg = g.sum(2)                                       # (L, Q)
        g /= sg[:, :, None]
        g *= w[None, :, None]                               # ya pesa cada escala
        if final:
            G = g.sum(1)
            moda[i:j] = G.argmax(1) + 1
            mediana[i:j] = (np.cumsum(G, 1) >= 0.5).argmax(1) + 1
            escala[m] = float(w @ ESC)
            continue
        We += w
        P0 += g[0].sum(0)
        if d["se_fue"][m]:
            E += g[-1].sum(0)
        if L > 1:
            # xi_t(i,j) = al_t(i) A(i,j) b_{t+1}(j) be_{t+1}(j) / norma,  norma = nor_t * sg_t
            izq = al[:-1] * (w[None, :] / (nor[:-1] * sg[:-1]))[:, :, None]
            der = b[1:] * be[1:]
            su = ss[:-1]
            for q in np.unique(su):
                u = su == q
                X[q] += izq[u].reshape(-1, N).T @ der[u].reshape(-1, N)
                gu = g[:-1][u]
                W[q] += gu.sum(0)
                R[q] += np.tensordot(r2[i:j - 1][u], gu, 1)
    if final:
        return dict(LL=LL, moda=moda, mediana=mediana, escala=escala)
    for q in range(nS):
        X[q] *= A[q]
    return dict(LL=LL, X=X, E=E, P0=P0, W=W, R=R, We=We)


def paso_m(e, N, th, dt, saltos):
    def menos_tasas(z):
        A, sal = H.matrices(N, np.exp(z[0]), np.exp(z[1]), dt, saltos)
        return -sum((e["X"][q] * np.log(A[int(s)])).sum() for q, s in enumerate(saltos)) \
            - (e["E"] * np.log(sal)).sum()

    y = minimize(menos_tasas, np.log([th["kon_c"], th["koff_kdig"]]), method="Nelder-Mead", options=NM).x

    def menos_em(z):
        v = varianza(N, dict(D_anchor=np.exp(z[0]), off=np.exp(z[1])), dt, saltos)
        return (e["W"] * np.log(v) + e["R"] / (2 * v)).sum()

    x = minimize(menos_em, np.log([th["D_anchor"], max(th["off"], 1e-4)]), method="Nelder-Mead", options=NM).x
    lg = minimize_scalar(lambda u: -(e["We"] @ prior_escala(np.exp(u))), bounds=np.log([0.04, 0.6]),
                         method="bounded").x
    pi = np.maximum(e["P0"] / e["P0"].sum(), 1e-6)
    return dict(kon_c=float(np.exp(y[0])), koff_kdig=float(np.exp(y[1])), D_anchor=float(np.exp(x[0])),
                off=float(max(np.exp(x[1]), OFF_MIN)), sigma_D=float(np.exp(lg))), pi / pi.sum()


CLAVES = ("kon_c", "koff_kdig", "D_anchor", "off", "sigma_D")


def _vec(th):
    return np.log([max(th[k], OFF_MIN) for k in CLAVES])


def _dic(v):
    th = dict(zip(CLAVES, np.exp(v).astype(float)))
    th["sigma_D"] = float(np.clip(th["sigma_D"], 0.04, 0.6))
    th["off"] = max(th["off"], OFF_MIN)
    return th


def arranque(d, N, dt, previo):
    """Parametros iniciales: el ajuste v0 de la pelicula, o el arranque fisico de la v0."""
    if previo is not None and Path(previo).exists():
        p = json.loads(Path(previo).read_text())
        if int(p["N"]) == N:
            th = {k: float(p[k]) for k in ("kon_c", "koff_kdig", "D_anchor", "off")}
            th["off"] = max(th["off"], 1e-3)
            pi = np.maximum(np.array(p["pi"]), 1e-6)
            return {**th, "sigma_D": 0.15}, pi / pi.sum(), True
    pos = np.zeros(d["n"], np.int64)
    for i, j in d["tramos"]:
        pos[i:j] = np.arange(j - i)
    sel = (pos <= 3) & (d["s"] == 1) & ~d["ultimo"]
    v0 = float(d["r2"][sel].mean() / 2)
    off = min(0.05, 0.5 * v0)
    pi = np.zeros(N); pi[0] = 0.95; pi[1:] = 0.05 / (N - 1)
    return dict(kon_c=0.01, koff_kdig=0.01, D_anchor=max((v0 - off) / (2 * dt), 1e-3), off=off,
                sigma_D=0.15), pi, False


def ajustar(d, N, dt, previo=None, max_pasos=120, tol=0.2, verboso=False):
    """EM + SQUAREM. Para cuando un ciclo completo gana menos de `tol` en log-verosimilitud."""
    saltos = np.unique(d["s"])
    th, pi, con_previo = arranque(d, N, dt, previo)
    hist, n = [], 0

    def E(th, pi):
        nonlocal n
        n += 1
        e = paso_e(d, N, th, pi, dt, saltos)
        hist.append(dict(it=n, loglik=e["LL"], **th))
        if verboso:
            print(n, "LL %.1f" % e["LL"], {k: round(v, 5) for k, v in th.items()}, flush=True)
        return e

    e0 = E(th, pi)
    convergio = False
    while n < max_pasos:
        th1, pi1 = paso_m(e0, N, th, dt, saltos)
        e1 = E(th1, pi1)
        th2, pi2 = paso_m(e1, N, th1, dt, saltos)
        v0, v1, v2 = _vec(th), _vec(th1), _vec(th2)
        r, v = v1 - v0, (v2 - v1) - (v1 - v0)
        a = -np.linalg.norm(r) / max(np.linalg.norm(v), 1e-12)
        a = float(np.clip(a, -10, -1))
        vs = np.clip(v0 - 2 * a * r + a * a * v, v2 - 0.7, v2 + 0.7)
        ths = _dic(vs)
        es = E(ths, pi2)
        if not np.isfinite(es["LL"]) or es["LL"] < e1["LL"]:      # salto malo: EM normal
            ths = th2
            es = E(ths, pi2)
        gana = es["LL"] - e0["LL"]
        th, pi, e0 = ths, pi2, es
        if gana < tol:
            convergio = True
            break
    return th, pi, hist, convergio, con_previo, saltos


def procesar(ruta, N, dt, n_frames, salida, previo=None, movie_id=None, **kw):
    """Ajusta una pelicula. Escribe params/<id>.json, bonds/<id>.parquet y escalas/<id>.parquet."""
    ruta, salida = Path(ruta), Path(salida)
    movie_id = movie_id or ruta.stem
    fj = salida / "params" / f"{movie_id}.json"
    if fj.exists():
        return json.loads(fj.read_text())
    t0 = time.time()
    df = H.cargar(ruta)
    d = H.preparar(df, n_frames)
    th, pi, hist, conv, con_previo, saltos = ajustar(d, N, dt, previo, **kw)
    f = paso_e(d, N, th, pi, dt, saltos, final=True)
    for sub in ("bonds", "params", "escalas"):
        (salida / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(track_id=df.track_id.to_numpy(), frame=df.frame.to_numpy(),
                      moda=f["moda"], mediana=f["mediana"])).to_parquet(
        salida / "bonds" / f"{movie_id}.parquet", index=False)
    pd.DataFrame(dict(track_id=[df.track_id.iat[i] for i, _ in d["tramos"]], escala=f["escala"])).to_parquet(
        salida / "escalas" / f"{movie_id}.parquet", index=False)
    out = dict(movie_id=movie_id, N=int(N), dt=float(dt), n_frames=int(n_frames), filas=int(d["n"]),
               trazas=len(d["tramos"]), **th, pi=pi.tolist(), loglik=f["LL"], vueltas=len(hist),
               convergio=bool(conv), arranque_v0=bool(con_previo), hist=hist,
               segundos=round(time.time() - t0, 1))
    tmp = fj.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.rename(fj)                        # el .json solo aparece si todo termino bien
    return out
