# -*- coding: utf-8 -*-
"""P1 (fagos), v3: v2 + emision por PAR de estados (mezcla en los pasos donde k cambia).

Igual que la v2 (../v2_hmm/hmm_v2.py: escala de D por traza, paso M exacto, SQUAREM) salvo la emision.
En v2 el paso t -> t+1 se emite con la varianza del estado de la fila t:  v(k_t).
Aqui se emite con la varianza del PAR (k_t, k_t+1):

    V[i, i] = v(i)                                   (no cambia k: igual que v2)
    V[i, j] = (1 - mezcla) * v(i) + mezcla * v(j)    (cambia k: mezcla; 0,5 = promedio 50/50)

con v(k) = 2 D_anchor e dt s / k + off.  mezcla = 0 reproduce la v2 exactamente (prueba de no regresion:
prueba_noregresion.py).  Diagnostico de origen: en los ~5 % de pasos donde k cambia, la mezcla 50/50 da
mejor verosimilitud que v(k_t) en los 3 peliculas con verdad (+0,01 a +0,02 por paso).

Forward:  al_0 = pi;  al_{t+1}(j) = sum_i al_t(i) A(i,j) E_t(i,j)   (la emision pasa a la transicion;
          la ultima fila no emite).   Backward:  be_t(i) = sum_j A(i,j) E_t(i,j) be_{t+1}(j).
Nunca lee la columna `bonds`.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1] / "v2_hmm"))
import hmm_v2 as M2  # noqa: E402  (reutiliza rejilla, prior, arranque y utilidades de SQUAREM)

H = M2.H
LOGE, ESC, OFF_MIN, NM = M2.LOGE, M2.ESC, M2.OFF_MIN, M2.NM
CLAVES, prior_escala, _vec, _dic = M2.CLAVES, M2.prior_escala, M2._vec, M2._dic
MEZCLA = 0.5                    # valor por defecto; 0 = v2
PISO = 1e-300
CHUNK = 256                     # filas por bloque al acumular xi (limita la memoria temporal)


def varianza_par(N, th, dt, saltos, mezcla):
    """(S, Q, N, N): varianza por coordenada del paso s con estado i en la fila t y j en la t+1."""
    Vd = M2.varianza(N, th, dt, saltos)                      # (S, Q, N)
    return (1 - mezcla) * Vd[..., :, None] + mezcla * Vd[..., None, :]


def paso_e(d, N, th, pi, dt, saltos, final=False, mezcla=MEZCLA):
    """Forward-backward de todas las trazas, con las Q escalas a la vez y emision por par."""
    A_, salida = H.matrices(N, th["kon_c"], th["koff_kdig"], dt, saltos)
    Aarr = np.stack([A_[int(s)] for s in saltos])            # (S, N, N)
    V = varianza_par(N, th, dt, saltos, mezcla)
    C0 = -np.log(2 * np.pi * V)
    I2 = 1 / (2 * V)
    lpr = prior_escala(th["sigma_D"])
    nS, nQ = len(saltos), len(ESC)
    si = np.searchsorted(saltos, d["s"])
    r2 = d["r2"]
    E = np.zeros(N); P0 = np.zeros(N)
    W = np.zeros((nS, nQ, N, N)); R = np.zeros((nS, nQ, N, N)); We = np.zeros(nQ)
    LL = 0.0
    if final:
        moda = np.empty(d["n"], np.int8); mediana = np.empty(d["n"], np.int8)
        escala = np.empty(len(d["tramos"]))
    for m, (i, j) in enumerate(d["tramos"]):
        L = j - i
        ss = si[i:j]
        fin = salida if d["se_fue"][m] else np.ones(N)
        al = np.empty((L, nQ, N)); al[0] = pi
        if L > 1:
            s1 = ss[:-1]
            lE = C0[s1] - r2[i:j - 1, None, None, None] * I2[s1]          # (L-1, Q, N, N)
            mx = lE.max(axis=(2, 3), keepdims=True)
            Mt = np.exp(np.maximum(lE - mx, -700.0)) * Aarr[s1][:, None]  # emision x transicion
            del lE
            z = np.empty((L - 1, nQ))
            a = al[0]
            for t in range(L - 1):
                a = np.matmul(a[:, None, :], Mt[t])[:, 0, :]
                zt = np.maximum(a.sum(1), PISO); z[t] = zt
                a = a / zt[:, None]; al[t + 1] = a
            lq = mx[:, :, 0, 0].sum(0) + np.log(z).sum(0)
        else:
            lq = np.zeros(nQ)
        lq = lq + np.log(np.maximum(al[-1] @ fin, PISO)) + lpr
        mq = lq.max(); w = np.exp(lq - mq); sw = w.sum(); w /= sw
        LL += mq + np.log(sw)
        be = np.empty((L, nQ, N)); be[-1] = fin
        v = be[-1]
        for t in range(L - 2, -1, -1):
            v = np.matmul(Mt[t], v[:, :, None])[:, :, 0]
            v = v / np.maximum(v.sum(1), PISO)[:, None]; be[t] = v
        g = al * be
        g /= np.maximum(g.sum(2), PISO)[:, :, None]
        g *= w[None, :, None]                                  # ya pesa cada escala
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
        for a0 in range(0, L - 1, CHUNK):                      # xi_t(i,j) ∝ al_t(i) M_t(i,j) be_{t+1}(j)
            a1 = min(a0 + CHUNK, L - 1)
            xi = al[a0:a1, :, :, None] * Mt[a0:a1] * be[a0 + 1:a1 + 1, :, None, :]
            xi /= np.maximum(xi.sum((2, 3), keepdims=True), PISO)
            xi *= w[None, :, None, None]
            su = ss[a0:a1]
            rr = r2[i + a0:i + a1]
            for q in np.unique(su):
                u = su == q
                xq = xi[u]
                W[q] += xq.sum(0)
                R[q] += np.tensordot(rr[u], xq, 1)
    if final:
        return dict(LL=LL, moda=moda, mediana=mediana, escala=escala)
    return dict(LL=LL, X=W.sum(1), E=E, P0=P0, W=W, R=R, We=We)


def paso_m(e, N, th, dt, saltos, mezcla=MEZCLA):
    def menos_tasas(z):
        A, sal = H.matrices(N, np.exp(z[0]), np.exp(z[1]), dt, saltos)
        return -sum((e["X"][q] * np.log(A[int(s)])).sum() for q, s in enumerate(saltos)) \
            - (e["E"] * np.log(sal)).sum()

    y = minimize(menos_tasas, np.log([th["kon_c"], th["koff_kdig"]]), method="Nelder-Mead", options=NM).x

    def menos_em(z):
        v = varianza_par(N, dict(D_anchor=np.exp(z[0]), off=np.exp(z[1])), dt, saltos, mezcla)
        return (e["W"] * np.log(v) + e["R"] / (2 * v)).sum()

    x = minimize(menos_em, np.log([th["D_anchor"], max(th["off"], 1e-4)]), method="Nelder-Mead", options=NM).x
    lg = minimize_scalar(lambda u: -(e["We"] @ prior_escala(np.exp(u))), bounds=np.log([0.04, 0.6]),
                         method="bounded").x
    pi = np.maximum(e["P0"] / e["P0"].sum(), 1e-6)
    return dict(kon_c=float(np.exp(y[0])), koff_kdig=float(np.exp(y[1])), D_anchor=float(np.exp(x[0])),
                off=float(max(np.exp(x[1]), OFF_MIN)), sigma_D=float(np.exp(lg))), pi / pi.sum()


def arranque(d, N, dt, previo):
    """Como la v2; si `previo` es un ajuste v2 (o v3) se hereda tambien sigma_D."""
    th, pi, con_previo = M2.arranque(d, N, dt, previo)
    if con_previo:
        p = json.loads(Path(previo).read_text())
        if "sigma_D" in p:
            th["sigma_D"] = float(np.clip(p["sigma_D"], 0.04, 0.6))
    return th, pi, con_previo


def ajustar(d, N, dt, previo=None, max_pasos=120, tol=0.2, verboso=False, mezcla=MEZCLA):
    """EM + SQUAREM (igual que la v2). Para cuando un ciclo completo gana menos de `tol` en LL."""
    saltos = np.unique(d["s"])
    th, pi, con_previo = arranque(d, N, dt, previo)
    hist, n = [], 0

    def E(th, pi):
        nonlocal n
        n += 1
        e = paso_e(d, N, th, pi, dt, saltos, mezcla=mezcla)
        hist.append(dict(it=n, loglik=e["LL"], **th))
        if verboso:
            print(n, "LL %.1f" % e["LL"], {k: round(v, 5) for k, v in th.items()}, flush=True)
        return e

    e0 = E(th, pi)
    convergio = False
    while n < max_pasos:
        th1, pi1 = paso_m(e0, N, th, dt, saltos, mezcla)
        e1 = E(th1, pi1)
        th2, pi2 = paso_m(e1, N, th1, dt, saltos, mezcla)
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


def procesar(ruta, N, dt, n_frames, salida, previo=None, movie_id=None, mezcla=MEZCLA, **kw):
    """Ajusta una pelicula. Escribe params/<id>.json, bonds/<id>.parquet y escalas/<id>.parquet."""
    ruta, salida = Path(ruta), Path(salida)
    movie_id = movie_id or ruta.stem
    fj = salida / "params" / f"{movie_id}.json"
    if fj.exists():
        return json.loads(fj.read_text())
    t0 = time.time()
    df = H.cargar(ruta)
    d = H.preparar(df, n_frames)
    th, pi, hist, conv, con_previo, saltos = ajustar(d, N, dt, previo, mezcla=mezcla, **kw)
    f = paso_e(d, N, th, pi, dt, saltos, final=True, mezcla=mezcla)
    for sub in ("bonds", "params", "escalas"):
        (salida / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(track_id=df.track_id.to_numpy(), frame=df.frame.to_numpy(),
                      moda=f["moda"], mediana=f["mediana"])).to_parquet(
        salida / "bonds" / f"{movie_id}.parquet", index=False)
    pd.DataFrame(dict(track_id=[df.track_id.iat[i] for i, _ in d["tramos"]], escala=f["escala"])).to_parquet(
        salida / "escalas" / f"{movie_id}.parquet", index=False)
    out = dict(movie_id=movie_id, N=int(N), dt=float(dt), n_frames=int(n_frames), filas=int(d["n"]),
               trazas=len(d["tramos"]), mezcla=float(mezcla), **th, pi=pi.tolist(), loglik=f["LL"],
               vueltas=len(hist), convergio=bool(conv), arranque_previo=bool(con_previo), hist=hist,
               segundos=round(time.time() - t0, 1))
    tmp = fj.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.rename(fj)                        # el .json solo aparece si todo termino bien
    return out
