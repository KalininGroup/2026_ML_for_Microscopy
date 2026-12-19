# -*- coding: utf-8 -*-
"""v4: resumen de una pelicula calculado con el HMM de la v2 (entrada del NPE).

Mismo calculo para peliculas reales y simuladas:
  1. unas pocas vueltas del EM de la v2 (hmm_v2.ajustar con max_pasos pequeno) desde un arranque cercano
     (reales: el ajuste v2 ya hecho; simuladas: la verdad corregida por los factores de calibracion);
  2. un paso E extra que reparte los estadisticos en W ventanas de tiempo:
       sub[w], baj[w]   subidas y bajadas de k esperadas (incluye las salidas k = 1 -> 0)
       lib[w], enl[w]   exposicion: sitio libre * segundo y enlace * segundo
       r2[w], var[w]    suma de r^2 observada y esperada (movilidad relativa: control de la deriva)
       ini[w]           trazas que empiezan en la ventana (no se usa para kdig: ver README)
La senal de kdig es la caida de sub/lib (= kon * c(t)) frente a la carga de enlaces acumulada.
Nunca lee la columna `bonds`.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1] / "v2_hmm"))
import hmm_v2 as M2  # noqa: E402

H = M2.H
W = 6
ESC = M2.ESC


def paso_e_ventanas(d, frame, N, th, pi, dt, saltos, n_frames):
    """Como hmm_v2.paso_e, pero acumulando por ventana de tiempo."""
    A_, salida = H.matrices(N, th["kon_c"], th["koff_kdig"], dt, saltos)
    A = [A_[int(s)] for s in saltos]
    AT = [a.T for a in A]
    V = M2.varianza(N, th, dt, saltos)
    C0 = -np.log(2 * np.pi * V)
    I2 = 1 / (2 * V)
    lpr = M2.prior_escala(th["sigma_D"])
    nS, nQ = len(saltos), len(ESC)
    si = np.searchsorted(saltos, d["s"])
    r2 = d["r2"]
    ven = np.minimum(frame * W // n_frames, W - 1).astype(np.int64)
    ks = np.arange(1, N + 1.0)
    X = np.zeros((nS * W, N, N))
    kbar = np.zeros(d["n"]); evar = np.zeros(d["n"])
    baj_sal = np.zeros(W); ini = np.zeros(W)
    LL = 0.0
    for m, (i, j) in enumerate(d["tramos"]):
        L = j - i
        ss = si[i:j]
        lb = C0[ss] - r2[i:j, None, None] * I2[ss]
        lb[-1] = 0.0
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
        sg = g.sum(2)
        g /= sg[:, :, None]
        g *= w[None, :, None]
        kbar[i:j] = g.sum(1) @ ks
        evar[i:j] = (g * V[ss]).sum((1, 2))
        ini[ven[i]] += 1
        if d["se_fue"][m]:
            baj_sal[ven[j - 1]] += 1
        if L > 1:
            izq = al[:-1] * (w[None, :] / (nor[:-1] * sg[:-1]))[:, :, None]
            der = b[1:] * be[1:]
            clave = ss[:-1] * W + ven[i:j - 1]
            for q in np.unique(clave):
                u = clave == q
                X[q] += izq[u].reshape(-1, N).T @ der[u].reshape(-1, N)
    dif = np.arange(N)[None, :] - np.arange(N)[:, None]              # j - i
    sub = np.zeros(W); baj = baj_sal.copy()
    for q in range(nS):
        for v_ in range(W):
            x = X[q * W + v_] * A[q]
            sub[v_] += (x * np.maximum(dif, 0)).sum()
            baj[v_] += (x * np.maximum(-dif, 0)).sum()
    paso = ~d["ultimo"]
    seg = d["s"] * dt
    bc = lambda x: np.bincount(ven[paso], weights=x[paso], minlength=W)          # noqa: E731
    return dict(LL=LL, sub=sub, baj=baj, lib=bc((N - kbar) * seg), enl=bc(kbar * seg),
                r2=bc(r2), var=bc(2 * evar), ini=ini, sal=baj_sal, k_medio=float(kbar.mean()))


def resumir(df, N, dt, n_frames, th0, pi0=None, max_pasos=6):
    """df: tracks (track_id, frame, x_um, y_um) ordenado.  th0: dict con kon_c, koff_kdig, D_anchor, off."""
    d = H.preparar(df, n_frames)
    if pi0 is None:
        pi0 = np.r_[0.93, 0.07 * 0.6 ** np.arange(N - 1) / (0.6 ** np.arange(N - 1)).sum()]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(dict(N=N, **{k: float(th0[k]) for k in ("kon_c", "koff_kdig", "D_anchor", "off")},
                       pi=list(map(float, pi0))), f)
    try:
        th, pi, hist, conv, _, saltos = M2.ajustar(d, N, dt, f.name, max_pasos=max_pasos)
    finally:
        Path(f.name).unlink(missing_ok=True)
    e = paso_e_ventanas(d, df.frame.to_numpy(), N, th, pi, dt, saltos, n_frames)
    out = dict(N=int(N), dt=float(dt), n_frames=int(n_frames), filas=int(d["n"]), trazas=len(d["tramos"]),
               **{k: float(v) for k, v in th.items()}, pi=pi.tolist(), vueltas=len(hist), convergio=bool(conv),
               ganancia_final=float(hist[-1]["loglik"] - hist[max(len(hist) - 4, 0)]["loglik"]))
    out.update({k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in e.items()})
    return out


# ---------------------------------------------------------------- vector de entrada del NPE
NOMBRES = (["l_kon_c", "l_suma", "l_D", "l_off", "sigma_D", "k_medio", "l_carga", "l_total", "l_label", "N18",
            "l_dt", "l_rel_lps", "vivas_fin", "pend_sub", "pend_baj", "pend_mov", "l_agot"]
           + [f"sub{w}" for w in range(W)] + [f"baj{w}" for w in range(W)] + [f"mov{w}" for w in range(W)]
           + [f"car{w}" for w in range(W)])


def vector(r, label_fraction, rel_lps):
    """De la salida de `resumir` al vector x (len(NOMBRES)). Tasas por ventana relativas a la global (log)."""
    g = lambda k: np.asarray(r[k], float)                                           # noqa: E731
    sub, baj, lib, enl = g("sub"), g("baj"), g("lib"), g("enl")
    t_sub = (sub + 0.5) / lib; t_baj = (baj + 0.5) / enl
    rs = np.log(t_sub / ((sub.sum() + 0.5) / lib.sum()))
    rb = np.log(t_baj / ((baj.sum() + 0.5) / enl.sum()))
    mov = np.log(g("r2") / g("var"))
    car = (np.cumsum(enl) - enl / 2) / enl.sum()                    # carga acumulada (fraccion) a mitad de ventana
    pes = sub + 0.5

    def pend(yv, wv):
        xm = np.average(car, weights=wv)
        return float((wv * (car - xm) * (yv - np.average(yv, weights=wv))).sum() / (wv * (car - xm) ** 2).sum())

    ps = pend(t_sub / t_sub.mean(), pes)                            # ~ -(1 - c(T)): caida relativa de kon*c
    carga = enl.sum() / label_fraction                              # enlace*s de todas las particulas (estimado)
    # kdig ~ agot * L0 / carga: con L0 desconocido, la red recibe log(agot / carga * rel_lps) "a falta de L_ref"
    agot = max(-ps, 1e-3)
    vivas = 1 - g("sal").sum() / r["trazas"]
    return np.array([np.log(r["kon_c"]), np.log(r["koff_kdig"]), np.log(r["D_anchor"]), np.log(r["off"]),
                     r["sigma_D"], r["k_medio"], np.log(carga), np.log(r["trazas"] / label_fraction),
                     np.log(label_fraction), float(r["N"] == 18), np.log(r["dt"]), np.log(rel_lps), vivas,
                     ps, pend(t_baj / t_baj.mean(), baj + 0.5), pend(mov, np.ones(W)),
                     np.log(agot * rel_lps / carga) + 12.0, *rs, *rb, *mov, *car])
