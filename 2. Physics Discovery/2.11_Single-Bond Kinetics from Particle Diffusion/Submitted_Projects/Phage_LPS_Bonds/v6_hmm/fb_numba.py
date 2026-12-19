# -*- coding: utf-8 -*-
"""E-step of hmm_v6 compiled with numba (same computation as `hmm_v6.paso_e`, loop by loop).

Per-track grid of nQ points; the rate pair of point q is q % nP."""
import numpy as np
from numba import njit


@njit(cache=True)
def paso_e_nb(ini, fin_, se_fue, si, bl, r2, C0, I2, A, salida, pi, lpr, nP, final):
    nS, nQ, N = C0.shape
    B = A.shape[2]
    n = r2.shape[0]
    X = np.zeros((nP, nS, B, N, N)); E = np.zeros((nP, B, N)); P0 = np.zeros(N)
    W = np.zeros((nS, nQ, N)); R = np.zeros((nS, nQ, N)); We = np.zeros(nQ)
    G = np.zeros((n if final else 1, N)); escala_w = np.zeros((len(ini) if final else 1, nQ))
    LL = 0.0
    Lmax = 0
    for m in range(len(ini)):
        if fin_[m] - ini[m] > Lmax:
            Lmax = fin_[m] - ini[m]
    b = np.empty((Lmax, nQ, N)); al = np.empty((Lmax, nQ, N)); be = np.empty((Lmax, nQ, N))
    mx = np.empty((Lmax, nQ)); c = np.empty((Lmax, nQ)); nor = np.ones((Lmax, nQ)); sg = np.empty((Lmax, nQ))
    fin = np.empty((nQ, N)); lq = np.empty(nQ); w = np.empty(nQ); tmp = np.empty(N)
    for m in range(len(ini)):
        i = ini[m]; L = fin_[m] - i
        for t in range(L):
            s = si[i + t]
            for q in range(nQ):
                mm = -1e300
                for k in range(N):
                    v = 0.0 if t == L - 1 else C0[s, q, k] - r2[i + t] * I2[s, q, k]
                    b[t, q, k] = v
                    if v > mm:
                        mm = v
                mx[t, q] = mm
                for k in range(N):
                    b[t, q, k] = np.exp(b[t, q, k] - mm)
        # forward
        for q in range(nQ):
            z = 0.0
            for k in range(N):
                al[0, q, k] = pi[k] * b[0, q, k]; z += al[0, q, k]
            c[0, q] = z
            for k in range(N):
                al[0, q, k] /= z
        for t in range(1, L):
            s = si[i + t - 1]; bk = bl[i + t - 1]
            for q in range(nQ):
                p = q % nP
                z = 0.0
                for k2 in range(N):
                    acc = 0.0
                    for k1 in range(N):
                        acc += al[t - 1, q, k1] * A[p, s, bk, k1, k2]
                    acc *= b[t, q, k2]
                    al[t, q, k2] = acc; z += acc
                c[t, q] = z
                for k2 in range(N):
                    al[t, q, k2] /= z
        bkf = bl[i + L - 1]
        for q in range(nQ):
            p = q % nP
            tot = lpr[q]
            for t in range(L):
                tot += mx[t, q] + np.log(c[t, q])
            z = 0.0
            for k in range(N):
                fin[q, k] = salida[p, bkf, k] if se_fue[m] else 1.0
                z += al[L - 1, q, k] * fin[q, k]
            lq[q] = tot + np.log(z)
        mq = lq.max()
        sw = 0.0
        for q in range(nQ):
            w[q] = np.exp(lq[q] - mq); sw += w[q]
        for q in range(nQ):
            w[q] /= sw
        LL += mq + np.log(sw)
        # backward
        for q in range(nQ):
            for k in range(N):
                be[L - 1, q, k] = fin[q, k]
        for t in range(L - 2, -1, -1):
            s = si[i + t]; bk = bl[i + t]
            for q in range(nQ):
                p = q % nP
                for k2 in range(N):
                    tmp[k2] = b[t + 1, q, k2] * be[t + 1, q, k2]
                z = 0.0
                for k1 in range(N):
                    acc = 0.0
                    for k2 in range(N):
                        acc += A[p, s, bk, k1, k2] * tmp[k2]
                    be[t, q, k1] = acc; z += acc
                nor[t, q] = z
                for k1 in range(N):
                    be[t, q, k1] /= z
        # posteriors (al becomes g, already weighted by w)
        for t in range(L):
            for q in range(nQ):
                z = 0.0
                for k in range(N):
                    z += al[t, q, k] * be[t, q, k]
                sg[t, q] = z
        if final:
            for t in range(L):
                for k in range(N):
                    acc = 0.0
                    for q in range(nQ):
                        acc += al[t, q, k] * be[t, q, k] / sg[t, q] * w[q]
                    G[i + t, k] = acc
            for q in range(nQ):
                escala_w[m, q] = w[q]
            continue
        # xi (before overwriting al)
        for t in range(L - 1):
            s = si[i + t]; bk = bl[i + t]
            for q in range(nQ):
                p = q % nP
                coef = w[q] / (nor[t, q] * sg[t, q])
                for k2 in range(N):
                    tmp[k2] = b[t + 1, q, k2] * be[t + 1, q, k2]
                for k1 in range(N):
                    a1 = al[t, q, k1] * coef
                    for k2 in range(N):
                        X[p, s, bk, k1, k2] += a1 * tmp[k2]
        for q in range(nQ):
            We[q] += w[q]
        for t in range(L):
            for q in range(nQ):
                for k in range(N):
                    g = al[t, q, k] * be[t, q, k] / sg[t, q] * w[q]
                    if t == 0:
                        P0[k] += g
                    if t == L - 1:
                        if se_fue[m]:
                            E[q % nP, bkf, k] += g
                    else:
                        s = si[i + t]
                        W[s, q, k] += g
                        R[s, q, k] += r2[i + t] * g
    return LL, X, E, P0, W, R, We, G, escala_w
