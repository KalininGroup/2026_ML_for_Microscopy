# -*- coding: utf-8 -*-
"""v4: simulador de una pelicula con agotamiento de LPS (para entrenar el NPE de koff / kdig).

Modelo (README del reto + lo medido en la rama pabloux/problem-2.11, docs/07):
  - el campo empieza vacio; las particulas aterrizan con k = 1 a ritmo  Lambda * c(t) * (1 + gamma (t/T - 1/2));
  - cada particula gana un enlace a ritmo kon u (N - k) c(t), pierde uno por suelta a ritmo koff v k y por
    digestion a ritmo kdig w k; con k = 0 se va. u, v, w: multiplicadores gamma de media 1 y desviacion tau;
  - cada digestion gasta un LPS:  c(t) = 1 - digestiones / L0  (L0 = L_ref * rel_lps_conc; todas las
    particulas cuentan, marcadas o no);
  - movilidad D(k) = D_anchor e (1 + beta (t/T - 1/2)) / (k + delta), e lognormal de media 1 (sigma_D);
    el desplazamiento de un fotograma es gaussiano con varianza 2 * integral de D dt sobre el camino de k;
  - la particula aterriza en un instante uniforme DENTRO de un fotograma y se observa al FINAL de ese paso
    (real: 3-5 % de las trazas empiezan ya con k = 2; antes se observaba en el aterrizaje, 0,2 %);
  - transitorio inicial de la tasa de subida: kon * (1 + early * exp(-t / tau_e)). Empirico [H]: con el k
    verdadero, la ventana 0 de 8PXAOX y BWPU3Z (esta con kdig = 0) tiene +8 % y +14 %; sin causa conocida;
  - se observa posicion + ruido N(0, sig2) en cada fotograma; cada fotograma se pierde con probabilidad
    p_gap; solo se ven las particulas marcadas (label_fraction); trazas con menos de 5 posiciones, fuera.
Numerica: un paso por fotograma; dentro del paso cada particula sigue un Gillespie exacto con el c del
inicio del paso (c cambia < 1e-3 por paso).  `kon` es la tasa por sitio libre a c = 1 EN ESA PELICULA.
"""
import numpy as np
import pandas as pd

MIN_POS = 5


def _gamma(g, tau, n):
    if tau <= 0:
        return np.ones(n)
    a = 1 / tau ** 2
    return g.gamma(a, 1 / a, n)


def simular(p, semilla):
    """p: dict con N, dt, n_frames, kon, koff, kdig, D_anchor, delta, tau, sigma_D, sig2, beta, gamma, L0,
    aterrizajes (total esperado a c = 1), label_fraction, p_gap, campo.  Devuelve (tracks, info)."""
    g = np.random.default_rng(semilla)
    N, dt, nf = int(p["N"]), float(p["dt"]), int(p["n_frames"])
    T = nf * dt
    kon, koff, kdig, delta = p["kon"], p["koff"], p["kdig"], p["delta"]
    lam = p["aterrizajes"] / T
    cap = int(p["aterrizajes"] * 1.6 + 2000)
    k = np.zeros(cap, np.int64)
    u = np.empty(cap); v = np.empty(cap); w = np.empty(cap); e = np.empty(cap)
    lab = np.zeros(cap, bool); x = np.empty(cap); y = np.empty(cap)
    viv = np.empty(0, np.int64)
    n = 0; cortes = 0; c = 1.0
    rid, rfr, rx, ry, rk = [], [], [], [], []
    carga = 0.0                                              # enlace-segundo de todas las particulas
    sd_n = np.sqrt(p["sig2"])
    early, tau_e = p.get("early", 0.0), p.get("tau_e", 600.0)
    for f in range(nf):
        fr = f / nf
        kon_t = kon * (1 + early * np.exp(-f * dt / tau_e))
        nl = g.poisson(max(lam * c * (1 + p["gamma"] * (fr - 0.5)), 0.0) * dt)
        if nl:
            if n + nl > cap:
                raise RuntimeError("capacidad insuficiente")
            s = slice(n, n + nl)
            k[s] = 1
            u[s] = _gamma(g, p["tau"], nl); v[s] = _gamma(g, p["tau"], nl); w[s] = _gamma(g, p["tau"], nl)
            e[s] = np.exp(p["sigma_D"] * g.normal(size=nl) - 0.5 * p["sigma_D"] ** 2)
            lab[s] = g.random(nl) < p["label_fraction"]
            x[s] = g.random(nl) * p["campo"]; y[s] = g.random(nl) * p["campo"]
            viv = np.concatenate([viv, np.arange(n, n + nl)])
            n += nl
        if not len(viv):
            continue
        acc = np.zeros(len(viv))                             # integral de dt / (k + delta) en el paso
        pos = np.arange(len(viv)); idx = viv; rest = np.full(len(viv), dt)
        if nl:
            rest[-nl:] = dt * g.random(nl)                  # aterrizaje en un instante dentro del fotograma
        while len(idx):
            ki = k[idx]
            up = kon_t * c * u[idx] * (N - ki)
            pe = koff * v[idx] + kdig * w[idx]
            tot = up + pe * ki
            ta = g.exponential(1.0, len(idx)) / tot
            ev = ta < rest
            paso = np.where(ev, ta, rest)
            acc[pos] += paso / (ki + delta)
            carga += float((paso * ki).sum())
            if not ev.any():
                break
            idx, pos, rest, up, pe, tot = idx[ev], pos[ev], rest[ev] - ta[ev], up[ev], pe[ev], tot[ev]
            sube = g.random(len(idx)) * tot < up
            baja = idx[~sube]
            cortes += int((g.random(len(baja)) * pe[~sube] < kdig * w[baja]).sum())
            k[idx[sube]] += 1
            k[baja] -= 1
            q = k[idx] > 0
            idx, pos, rest = idx[q], pos[q], rest[q]
        var = 2 * p["D_anchor"] * e[viv] * (1 + p["beta"] * (fr - 0.5)) * acc
        sd = np.sqrt(np.maximum(var, 0))
        x[viv] += sd * g.normal(size=len(viv)); y[viv] += sd * g.normal(size=len(viv))
        viv = viv[k[viv] > 0]
        o = viv[lab[viv]]                                    # se observa al final del paso
        if len(o):
            rid.append(o); rfr.append(np.full(len(o), f, np.int32)); rk.append(k[o].astype(np.int8))
            rx.append(x[o] + sd_n * g.normal(size=len(o))); ry.append(y[o] + sd_n * g.normal(size=len(o)))
        c = max(1.0 - cortes / p["L0"], 0.0)
    info = dict(c_final=c, cortes=cortes, particulas=n, carga=carga)
    if not rid:
        return pd.DataFrame(columns=["track_id", "frame", "x_um", "y_um", "bonds"]), info
    df = pd.DataFrame(dict(track_id=np.concatenate(rid), frame=np.concatenate(rfr), x_um=np.concatenate(rx),
                           y_um=np.concatenate(ry), bonds=np.concatenate(rk)))
    df = df[g.random(len(df)) >= p["p_gap"]]
    df = df[df.groupby("track_id").frame.transform("size") >= MIN_POS]
    df = df.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
    info["trazas"] = int(df.track_id.nunique()); info["filas"] = len(df)
    return df, info
