# -*- coding: utf-8 -*-
"""Simulador de películas del reto 2.11 con verdad conocida (bonds por posición).

Reproduce el proceso descrito en el README del reto, incluidas las molestias que el HMM
gaussiano libre NO modela, para poder medir cuánto le cuestan:

  * k = 1..N enlaces; gana a kon·c(t)·(N-k), pierde a (koff+kdig)·k; k = 0 -> la traza termina
  * eventos exactos en tiempo continuo (Gillespie), así que dentro de un fotograma puede haber
    0, 1 o más cambios de k
  * c(t) cae durante la película si hay digestión (c(T) = c_fin)
  * cada partícula sortea sus tasas y su D_anchor alrededor de los de la película (lognormal, ±20 %)
  * difusión del ancla con D_anchor/k integrada exactamente entre eventos
  * wobble (Ornstein-Uhlenbeck alrededor del ancla) + ruido de localización blanco
  * huecos de detección (fotogramas perdidos dentro de la traza)
  * aterrizajes durante toda la película, proporcionales a c(t)

Salida: DataFrame con movie_id, track_id, frame, t_s, x_um, y_um, bonds (mismo formato que los
parquet del reto) y un diccionario con los parámetros verdaderos.
"""
import numpy as np
import pandas as pd


def simular_pelicula(movie_id="SIM", N=6, dt=1.0, T=3600.0, kon=0.012, koff_kdig=0.012,
                     D_anchor=0.45, n_trazas=500, sig_tasas=0.2, sig_D=0.2,
                     sig_loc=0.05, sig_wob=0.15, tau_wob=1.0, p_hueco=0.008,
                     c_fin=1.0, delta=0.0, seed=0):
    """delta: arrastre propio de la partícula, D(k) = D_anchor / (k + delta).
    delta = 0 es la forma literal del README (D_anchor / k)."""
    g = np.random.default_rng(seed)
    nf = int(round(T / dt))
    lam_c = -np.log(c_fin) / T if c_fin < 1 else 0.0
    c = lambda t: np.exp(-lam_c * t)

    # aterrizajes proporcionales a c(t) (aceptación-rechazo)
    lands = []
    while len(lands) < n_trazas:
        t = g.uniform(0, T - 2 * dt)
        if g.random() < c(t):
            lands.append(t)
    lands = np.sort(np.array(lands))

    filas = []
    a_w = np.exp(-dt / tau_wob) if tau_wob > 0 else 0.0
    for tr, t0 in enumerate(lands):
        kon_i = kon * np.exp(sig_tasas * g.normal())
        mu_i = koff_kdig * np.exp(sig_tasas * g.normal())
        D_i = D_anchor * np.exp(sig_D * g.normal())
        # --- Gillespie con adelgazamiento para c(t)
        t, k = t0, 1
        ev_t, ev_k = [t0], [1]
        while k > 0:
            lmax = kon_i * (N - k)
            mu = mu_i * k
            tot = lmax + mu
            t += g.exponential(1 / tot)
            if t >= T:
                break
            u = g.random() * tot
            if u < mu:
                k -= 1
            elif u < mu + lmax * c(t):
                k += 1
            else:
                continue
            ev_t.append(t); ev_k.append(k)
        ev_t = np.array(ev_t); ev_k = np.array(ev_k)
        t_fin = ev_t[-1] if ev_k[-1] == 0 else T
        f0 = int(np.ceil(t0 / dt)); f1 = int(np.ceil(t_fin / dt)) - 1   # últimos fotograma visible
        f1 = min(f1, nf - 1)
        if f1 - f0 < 1:
            continue
        fr = np.arange(f0, f1 + 1)
        tf = fr * dt
        # k en cada fotograma
        idx = np.searchsorted(ev_t, tf, side="right") - 1
        kf = ev_k[idx]
        # integral de 1/k(t) entre fotogramas (difusión exacta con k variable)
        seg_t = np.r_[ev_t, T + 10 * dt]
        inv = np.where(ev_k > 0, 1.0 / (np.maximum(ev_k, 1) + delta), 0.0)
        F_ev = np.r_[0.0, np.cumsum(inv * np.diff(seg_t))]
        F = F_ev[idx] + inv[idx] * (tf - ev_t[idx])
        dF = np.diff(F)
        inc = np.sqrt(2 * D_i * dF)[:, None] * g.normal(size=(len(dF), 2))
        anc = np.vstack([np.zeros((1, 2)), np.cumsum(inc, 0)]) + g.uniform(0, 100, size=2)
        # wobble OU
        w = np.empty((len(fr), 2))
        w[0] = sig_wob * g.normal(size=2)
        z = g.normal(size=(len(fr), 2)) * sig_wob * np.sqrt(1 - a_w ** 2)
        for i in range(1, len(fr)):
            w[i] = a_w * w[i - 1] + z[i]
        xy = anc + w + sig_loc * g.normal(size=(len(fr), 2))
        keep = np.ones(len(fr), bool)
        if len(fr) > 2:
            keep[1:-1] = g.random(len(fr) - 2) > p_hueco
        filas.append(pd.DataFrame(dict(movie_id=movie_id, track_id=tr, frame=fr[keep], t_s=tf[keep],
                                       x_um=xy[keep, 0], y_um=xy[keep, 1], bonds=kf[keep].astype(int),
                                       escala_D=D_i / D_anchor, mult_kon=kon_i / kon, mult_off=mu_i / koff_kdig)))
    df = pd.concat(filas, ignore_index=True)
    verdad = dict(movie_id=movie_id, N=N, dt=dt, kon=kon, koff_kdig=koff_kdig, D_anchor=D_anchor,
                  sig_tasas=sig_tasas, sig_D=sig_D, sig_loc=sig_loc, sig_wob=sig_wob, tau_wob=tau_wob,
                  p_hueco=p_hueco, c_fin=c_fin, delta=delta, n_trazas=df.track_id.nunique(), posiciones=len(df),
                  off_teorico=2 * sig_loc ** 2 + 2 * sig_wob ** 2 * (1 - a_w))
    return df, verdad
