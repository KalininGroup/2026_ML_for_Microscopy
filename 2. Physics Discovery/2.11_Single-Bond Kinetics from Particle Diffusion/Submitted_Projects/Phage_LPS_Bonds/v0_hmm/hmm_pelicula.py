# -*- coding: utf-8 -*-
"""P1 (fagos) -- HMM de nacimiento-muerte ajustado a UNA pelicula.

No usa nunca la columna `bonds` (sirve igual para data/, test/ y ejemplos).

Modelo
  estado oculto k = 1..N enlaces (0 = la particula se fue: absorbente)
  Q: k -> k+1 a tasa kon_c (N-k),  k -> k-1 a tasa koff_kdig k
  transicion de s fotogramas:  A[s] = expm(Q dt s) restringida a 1..N
      (sub-estocastica: lo que falta es la probabilidad de irse)
  si la traza acaba antes del final de la pelicula, la ultima fila se
      multiplica por P(irse en un dt | k) = expm(Q dt)[k, 0]
  emision de la fila t = el paso que SALE de t (t -> t+1), gaussiano
      isotropo con varianza por coordenada  2 (D_anchor/k) s dt + off

Ajuste: Baum-Welch (EM suave). M-step de las tasas por maxima verosimilitud
  kon_c     = sum(subidas) / sum(T_k (N-k))
  koff_kdig = sum(bajadas, incluidas las salidas desde k=1) / sum(T_k k)
Emision: recta  Var_k = off + 2 D_anchor dt / k  con los pasos de 1 fotograma.

Decodificacion: marginales posteriores gamma_t(k) -> moda y mediana.

Uso (una pelicula):
  python3 hmm_pelicula.py <parquet> <N> <dt_s> <n_frames> <carpeta_salida>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

MARGEN_FIN = 10          # una traza que acaba > 10 fotogramas antes del final "se fue"


# ---------------------------------------------------------------- datos
def cargar(ruta):
    """Lee SOLO posiciones (nunca bonds) y ordena por traza y fotograma."""
    df = pd.read_parquet(ruta, columns=["track_id", "frame", "x_um", "y_um"])
    return df.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)


def preparar(df, n_frames):
    tid = df.track_id.to_numpy()
    fr = df.frame.to_numpy().astype(np.int64)
    x = df.x_um.to_numpy(np.float64)
    y = df.y_um.to_numpy(np.float64)
    n = len(df)
    ultimo = np.r_[tid[1:] != tid[:-1], True]
    s = np.ones(n, np.int64)
    r2 = np.zeros(n)
    s[:-1] = fr[1:] - fr[:-1]
    r2[:-1] = (x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2
    s[ultimo] = 1
    r2[ultimo] = 0.0
    corte = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1], True])
    tramos = list(zip(corte[:-1], corte[1:]))
    se_fue = np.array([fr[j - 1] < n_frames - MARGEN_FIN for _, j in tramos])
    return dict(n=n, ultimo=ultimo, s=s, r2=r2, tramos=tramos, se_fue=se_fue)


# ---------------------------------------------------------------- modelo
def generador(N, kon_c, koff_kdig):
    Q = np.zeros((N + 1, N + 1))
    for k in range(1, N + 1):
        lam = kon_c * (N - k)
        mu = koff_kdig * k
        if k < N:
            Q[k, k + 1] = lam
        Q[k, k - 1] = mu
        Q[k, k] = -(lam + mu)
    return Q


def matrices(N, kon_c, koff_kdig, dt, saltos):
    Q = generador(N, kon_c, koff_kdig)
    A = {int(s): np.maximum(expm(Q * dt * s)[1:, 1:], 1e-300) for s in saltos}
    salida = np.maximum(expm(Q * dt)[1:, 0], 1e-300)
    return A, salida


def emision(d, N, D_anchor, off, dt):
    ks = np.arange(1, N + 1)
    v = 2 * (D_anchor / ks)[None, :] * (d["s"][:, None] * dt) + off
    logb = -np.log(2 * np.pi * v) - d["r2"][:, None] / (2 * v)
    logb[d["ultimo"]] = 0.0
    return logb


# ---------------------------------------------------------------- forward-backward
def forward_backward(d, N, th, dt, pi, estadisticas=True):
    A, salida = matrices(N, th["kon_c"], th["koff_kdig"], dt, np.unique(d["s"]))
    logb = emision(d, N, th["D_anchor"], th["off"], dt)
    mx = logb.max(axis=1, keepdims=True)
    b = np.exp(logb - mx)
    s = d["s"]
    gamma = np.empty((d["n"], N))
    Tk = np.zeros(N); Nup = np.zeros(N); Ndn = np.zeros(N)
    pi0 = np.zeros(N)
    loglik = float(mx.sum())
    A1 = A[1] if 1 in A else None
    unos = np.ones(N)
    for m, (i, j) in enumerate(d["tramos"]):
        L = j - i
        bb = b[i:j]
        st = s[i:j]
        al = np.empty((L, N))
        c = np.empty(L)
        al[0] = pi * bb[0]
        c[0] = al[0].sum(); al[0] /= c[0]
        for t in range(1, L):
            al[t] = (al[t - 1] @ A[st[t - 1]]) * bb[t]
            c[t] = al[t].sum(); al[t] /= c[t]
        fin = salida if d["se_fue"][m] else unos
        cf = float(al[-1] @ fin)
        loglik += float(np.log(c).sum() + np.log(cf))
        be = np.empty((L, N))
        be[-1] = fin
        for t in range(L - 2, -1, -1):
            v = A[st[t]] @ (bb[t + 1] * be[t + 1])
            be[t] = v / v.sum()
        g = al * be
        g /= g.sum(axis=1, keepdims=True)
        gamma[i:j] = g
        if not estadisticas:
            continue
        pi0 += g[0]
        uno = np.flatnonzero(st[:-1] == 1)
        if len(uno) and A1 is not None:
            xi = al[uno][:, :, None] * A1[None] * (bb[uno + 1] * be[uno + 1])[:, None, :]
            xi /= xi.sum(axis=(1, 2), keepdims=True)
            X = xi.sum(axis=0)
            Nup[:-1] += np.diag(X, 1)
            Ndn[1:] += np.diag(X, -1)
            Tk += g[uno].sum(axis=0)
        if d["se_fue"][m]:                        # la salida es una bajada observada
            Tk += g[-1]
            Ndn[0] += g[-1, 0]
    return dict(gamma=gamma, loglik=loglik, Tk=Tk, Nup=Nup, Ndn=Ndn,
                pi=pi0 / max(pi0.sum(), 1e-12))


# ---------------------------------------------------------------- EM
def ajustar(d, N, dt, max_vueltas=80, tol=2e-3):
    ks = np.arange(1, N + 1, dtype=float)
    # arranque fisico: los primeros pasos de cada traza son con k ~ 1
    pos = np.zeros(d["n"], np.int64)
    for i, j in d["tramos"]:
        pos[i:j] = np.arange(j - i)
    sel = (pos <= 3) & (d["s"] == 1) & ~d["ultimo"]
    v0 = float(d["r2"][sel].mean() / 2)
    off = min(0.05, 0.5 * v0)
    th = dict(kon_c=0.01, koff_kdig=0.01, D_anchor=max((v0 - off) / (2 * dt), 1e-3), off=off)
    pi = np.zeros(N); pi[0] = 0.95; pi[1:] = 0.05 / (N - 1)
    em_sel = (d["s"] == 1) & ~d["ultimo"]
    r2e = d["r2"][em_sel]
    hist = []
    mejor = None
    prev = None
    for it in range(max_vueltas):
        e = forward_backward(d, N, th, dt, pi)
        hist.append(dict(it=it, loglik=e["loglik"], **th))
        if mejor is None or e["loglik"] > mejor[0]:
            mejor = (e["loglik"], dict(th), pi.copy())
            it_mejor = it
        elif it - it_mejor >= 4:          # 4 vueltas sin mejorar: parar
            break
        g = e["gamma"]
        # --- M-step tasas (maxima verosimilitud del proceso de saltos)
        #     T_k cuenta PASOS: el tiempo en segundos es dt * T_k
        nuevo = dict(th)
        nuevo["kon_c"] = float(max(e["Nup"].sum() / max(dt * (e["Tk"] * (N - ks)).sum(), 1e-12), 1e-6))
        nuevo["koff_kdig"] = float(max(e["Ndn"].sum() / max(dt * (e["Tk"] * ks).sum(), 1e-12), 1e-6))
        # --- M-step emision EXACTO: max sum_k W_k(-log v_k) - R_k/(2 v_k),
        #     v_k = 2 D dt / k + off   (pasos de 1 fotograma)
        ge = g[em_sel]
        W = ge.sum(axis=0)
        R = ge.T @ r2e

        def menos_q(z):
            v = 2 * np.exp(z[0]) * dt / ks + np.exp(z[1])
            return float((W * np.log(v) + R / (2 * v)).sum())

        z = minimize(menos_q, np.log([th["D_anchor"], th["off"]]), method="Nelder-Mead",
                     options=dict(xatol=1e-6, fatol=1e-6, maxiter=400)).x
        nuevo["D_anchor"], nuevo["off"] = float(np.exp(z[0])), float(np.exp(z[1]))
        pi = np.maximum(e["pi"], 1e-6); pi /= pi.sum()
        cambio = max(abs(nuevo[k] / th[k] - 1) for k in th)
        th = nuevo
        if cambio < tol:
            break
    # se queda con la vuelta de MAYOR verosimilitud (seguro contra derivas)
    e = forward_backward(d, N, th, dt, pi, estadisticas=False)
    hist.append(dict(it=len(hist), loglik=e["loglik"], **th))
    if e["loglik"] >= mejor[0]:
        final = e
    else:
        _, th, pi = mejor
        final = forward_backward(d, N, th, dt, pi, estadisticas=False)
    return th, pi, final, hist


def decodificar(gamma):
    moda = gamma.argmax(axis=1) + 1
    mediana = (np.cumsum(gamma, axis=1) >= 0.5).argmax(axis=1) + 1
    return moda.astype(np.int8), mediana.astype(np.int8)


def procesar(ruta, N, dt, n_frames, salida, movie_id=None):
    """Ajusta una pelicula y escribe params/<id>.json y bonds/<id>.parquet."""
    ruta, salida = Path(ruta), Path(salida)
    movie_id = movie_id or ruta.stem
    fj = salida / "params" / f"{movie_id}.json"
    if fj.exists():
        return json.loads(fj.read_text())
    t0 = time.time()
    df = cargar(ruta)
    d = preparar(df, n_frames)
    th, pi, final, hist = ajustar(d, N, dt)
    moda, mediana = decodificar(final["gamma"])
    (salida / "bonds").mkdir(parents=True, exist_ok=True)
    (salida / "params").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(track_id=df.track_id.to_numpy(), frame=df.frame.to_numpy(),
                      moda=moda, mediana=mediana)).to_parquet(
        salida / "bonds" / f"{movie_id}.parquet", index=False)
    out = dict(movie_id=movie_id, N=int(N), dt=float(dt), n_frames=int(n_frames),
               filas=int(d["n"]), trazas=len(d["tramos"]), **th,
               sigma=float(np.sqrt(th["off"] / 2)), pi=pi.tolist(),
               loglik=final["loglik"], vueltas=len(hist), hist=hist,
               segundos=round(time.time() - t0, 1))
    tmp = fj.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.rename(fj)                    # el .json solo aparece si todo termino bien
    return out


if __name__ == "__main__":
    ruta, N, dt, n_frames, salida = sys.argv[1:6]
    r = procesar(ruta, int(N), float(dt), int(n_frames), salida)
    print(r["movie_id"], "N", r["N"], "kon_c %.5f koff+kdig %.5f D %.4f off %.4f" % (
        r["kon_c"], r["koff_kdig"], r["D_anchor"], r["off"]), "vueltas", r["vueltas"],
        "%.0f s" % r["segundos"])
