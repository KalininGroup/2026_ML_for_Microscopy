"""Planning probe P2 (15 Dec 2026): prototype pair-emission birth-death HMM. NOT pipeline code.

Piecewise-constant kon(t), exact exp(Q dt) with killing at k = 0, Van Loan bridge-averaged D,
optional per-track D scale (maximum likelihood on a grid), plain EM with first-order event counts.
Known limits (see docs/07): EM far from converged after 12 iterations, ladder beta = 0.8 on D(1).
Run: scripts/py scripts/probes/p2_proto_hmm.py examples_bonds | examples_kinetics
Units: um, s, um^2/s, 1/s. Deterministic (no random numbers).
"""
import sys, time
import numpy as np, pandas as pd, numba as nb
from scipy.linalg import expm
import bondkin as b

def ladder(D1, beta, N):
    return D1 / (1.0 + beta * (np.arange(N)))

def build_tables(N, kon_bins, kloss, Dk, dt, dfs):
    nbin = len(kon_bins); k = np.arange(1, N + 1)
    P = np.zeros((nbin, len(dfs), N, N)); Db = np.zeros_like(P); ex = np.zeros((nbin, N))
    pi0 = np.zeros((nbin, N))
    for i, kon in enumerate(kon_bins):
        Q = np.zeros((N, N))
        for a in range(N):
            up = kon * (N - k[a]); dn = kloss * k[a]
            if a + 1 < N: Q[a, a + 1] = up
            if a >= 1: Q[a, a - 1] = dn
            Q[a, a] = -(up + dn)            # down-step from k=1 is absorption (killing)
        A = np.zeros((2 * N, 2 * N)); A[:N, :N] = Q; A[N:, N:] = Q; A[:N, N:] = np.diag(Dk)
        for j, df in enumerate(dfs):
            E = expm(A * df * dt)
            Pm = np.maximum(E[:N, :N], 1e-300); G = np.maximum(E[:N, N:], 0)
            P[i, j] = Pm; Db[i, j] = np.clip(G / Pm / (df * dt), Dk.min(), Dk.max())
        ex[i] = np.maximum(1 - P[i, 0].sum(1), 1e-300)
        # landing uniformly within the frame before the first observation, k=1 at landing
        acc = np.zeros(N)
        for u in (0.1, 0.3, 0.5, 0.7, 0.9):
            acc += expm(Q * u * dt)[0]
        pi0[i] = acc / acc.sum()
    return P, Db, ex, pi0

@nb.njit(cache=True)
def fb(starts, ends, binidx, dfidx, r2, dts, cens, P, Db, ex, pi0, sgrid, sig2, N, nbin,
       kmode, kmean, s_out):
    ups = np.zeros(nbin); efree = np.zeros(nbin); downs = np.zeros(nbin); ebond = np.zeros(nbin)
    dnum = 0.0; dden = 0.0; ll_tot = 0.0
    ns = len(sgrid)
    for tr in range(len(starts)):
        s0 = starts[tr]; s1 = ends[tr]; L = s1 - s0
        best_ll = -1e300; best_s = 1.0
        alpha = np.zeros((L, N)); cn = np.zeros(L)
        for si in range(ns):
            s = sgrid[si]
            a_prev = pi0[binidx[s0]].copy(); ll = 0.0
            for i in range(1, L):
                p = s0 + i; bi = binidx[p]; di = dfidx[p]; rr = r2[p]; dtt = dts[p]
                a_new = np.zeros(N)
                for a in range(N):
                    if a_prev[a] < 1e-300: continue
                    for bb in range(N):
                        v = 2.0 * s * Db[bi, di, a, bb] * dtt + 2.0 * sig2
                        a_new[bb] += a_prev[a] * P[bi, di, a, bb] * np.exp(-rr / (2 * v)) / (2 * np.pi * v)
                c = a_new.sum(); ll += np.log(c); a_prev = a_new / c
            if cens[tr] == 0:
                e = 0.0
                for a in range(N): e += a_prev[a] * ex[binidx[s1 - 1], a]
                ll += np.log(e)
            if ll > best_ll:
                best_ll = ll; best_s = s
        s = best_s; s_out[tr] = s; ll_tot += best_ll
        # forward with stored alphas
        for a in range(N): alpha[0, a] = pi0[binidx[s0], a]
        cn[0] = 1.0
        for i in range(1, L):
            p = s0 + i; bi = binidx[p]; di = dfidx[p]; rr = r2[p]; dtt = dts[p]
            c = 0.0
            for bb in range(N):
                acc = 0.0
                for a in range(N):
                    v = 2.0 * s * Db[bi, di, a, bb] * dtt + 2.0 * sig2
                    acc += alpha[i - 1, a] * P[bi, di, a, bb] * np.exp(-rr / (2 * v)) / (2 * np.pi * v)
                alpha[i, bb] = acc; c += acc
            for bb in range(N): alpha[i, bb] /= c
            cn[i] = c
        beta = np.ones(N)
        if cens[tr] == 0:
            for a in range(N): beta[a] = ex[binidx[s1 - 1], a]
        z = 0.0
        for a in range(N): z += alpha[L - 1, a] * beta[a]
        # last position posterior
        best = 0; bv = -1.0; mean = 0.0
        for a in range(N):
            g = alpha[L - 1, a] * beta[a] / z; mean += g * (a + 1)
            if g > bv: bv = g; best = a
        kmode[s1 - 1] = best + 1; kmean[s1 - 1] = mean
        if cens[tr] == 0:
            downs[binidx[s1 - 1]] += 1.0      # the detachment is a down-step from the last state
        for i in range(L - 1, 0, -1):
            p = s0 + i; bi = binidx[p]; di = dfidx[p]; rr = r2[p]; dtt = dts[p]
            nbeta = np.zeros(N); tot = 0.0
            xi = np.zeros((N, N))
            for a in range(N):
                for bb in range(N):
                    v = 2.0 * s * Db[bi, di, a, bb] * dtt + 2.0 * sig2
                    w = alpha[i - 1, a] * P[bi, di, a, bb] * np.exp(-rr / (2 * v)) / (2 * np.pi * v) * beta[bb]
                    xi[a, bb] = w; tot += w
            for a in range(N):
                for bb in range(N):
                    w = xi[a, bb] / tot
                    if w < 1e-12: continue
                    nbeta[a] += w
                    if bb > a: ups[bi] += w * (bb - a)
                    elif bb < a: downs[bi] += w * (a - bb)
                    km = 0.5 * (a + bb) + 1.0
                    efree[bi] += w * (N - km) * dtt; ebond[bi] += w * km * dtt
                    dnum += w * rr / (s * Db[bi, di, a, bb]); dden += w * 4.0 * dtt
            # gamma at i-1 = nbeta (already normalised)
            best = 0; bv = -1.0; mean = 0.0
            for a in range(N):
                mean += nbeta[a] * (a + 1)
                if nbeta[a] > bv: bv = nbeta[a]; best = a
            kmode[p - 1] = best + 1; kmean[p - 1] = mean
            # unnormalised beta for next iteration: beta_{i-1}(a) = sum_b P e beta_i(b) / c_i
            nb2 = np.zeros(N)
            for a in range(N):
                acc = 0.0
                for bb in range(N):
                    v = 2.0 * s * Db[bi, di, a, bb] * dtt + 2.0 * sig2
                    acc += P[bi, di, a, bb] * np.exp(-rr / (2 * v)) / (2 * np.pi * v) * beta[bb]
                nb2[a] = acc / cn[i]
            beta = nb2
    return ups, efree, downs, ebond, dnum / dden, ll_tot

def prep(t, dt, nf, nbin):
    tid = t.track_id.to_numpy(); fr = t.frame.to_numpy().astype(np.int64)
    x = t.x_um.to_numpy(); y = t.y_um.to_numpy()
    new = np.r_[True, tid[1:] != tid[:-1]]
    starts = np.flatnonzero(new); ends = np.r_[starts[1:], len(t)]
    df = np.r_[1, fr[1:] - fr[:-1]]; df[new] = 1
    r2 = np.r_[0.0, (x[1:] - x[:-1])**2 + (y[1:] - y[:-1])**2]; r2[new] = 0
    dfs = np.unique(df); dfidx = np.searchsorted(dfs, df)
    # bin of the step = bin of its start time (previous frame); for first position its own frame
    fprev = np.r_[fr[0], fr[:-1]]; fprev[new] = fr[new]
    binidx = np.minimum((fprev * nbin) // nf, nbin - 1).astype(np.int64)
    cens = (fr[ends - 1] >= nf - 1).astype(np.int64)
    return starts, ends, binidx, dfidx.astype(np.int64), r2, df * dt, cens, dfs, fr

def fit(t, dt, nf, N, nbin=12, iters=12, use_scale=True, beta_l=0.8, D1=None, verbose=True, sig2=0.0):
    starts, ends, binidx, dfidx, r2, dts, cens, dfs, fr = prep(t, dt, nf, nbin)
    if D1 is None:   # first displacement of each track, consecutive frames only
        first = starts + 1; ok = (ends - starts > 1)
        D1 = np.mean(r2[first[ok]] / (4 * dts[first[ok]]))
    kon = np.full(nbin, 0.01); kloss = 0.01
    sgrid = np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.45, 1.6]) if use_scale else np.array([1.0])
    kmode = np.zeros(len(t), np.int64); kmean = np.zeros(len(t)); s_out = np.ones(len(starts))
    for it in range(iters):
        Dk = ladder(D1, beta_l, N)
        P, Db, ex, pi0 = build_tables(N, kon, kloss, Dk, dt, dfs)
        ups, efree, downs, ebond, dfac, ll = fb(starts, ends, binidx, dfidx, r2, dts, cens, P, Db, ex, pi0,
                                                sgrid, sig2, N, nbin, kmode, kmean, s_out)
        kon = ups / efree; kloss = downs.sum() / ebond.sum(); D1 = D1 * dfac
        if verbose and (it % 4 == 3 or it == iters - 1):
            print(f"   it{it:2d} ll={ll:.1f} D1={D1:.4f} kloss={kloss:.5f} kon0-2={kon[:3].mean():.5f} konlast3={kon[-3:].mean():.5f}")
    lf_bonds = np.bincount(fr, weights=kmean, minlength=nf)
    return dict(kon=kon, kloss=kloss, D1=D1, kmode=kmode, kmean=kmean, s=s_out, ll=ll, ups=ups, efree=efree,
                downs=downs, ebond=ebond, Bobs=lf_bonds, starts=starts, ends=ends)

if __name__ == "__main__":
    which = sys.argv[1]
    mv = b.load_movies(which)
    cond = b.load_conditions()
    truth = b.load_kinetics_truth().set_index("movie_id") if which == "examples_kinetics" else None
    np.set_printoptions(precision=4, suppress=True, linewidth=170)
    for _, m in mv.iterrows():
        t = b.load_tracks(which, m.movie_id); N = int(cond.loc[m.condition_id, "max_multivalency"])
        print(f"\n===== {which} {m.movie_id} {m.condition_id} N={N} dt={m.dt_s} lf={m.label_fraction} pos={len(t)}")
        for use_scale in (False, True):
            t0 = time.time()
            r = fit(t, m.dt_s, int(m.n_frames), N, use_scale=use_scale, verbose=False)
            msg = f" scale={use_scale}: D1={r['D1']:.4f} kloss={r['kloss']:.5f} ll={r['ll']:.0f} time={time.time()-t0:.1f}s"
            if "bonds" in t:
                kt = t.bonds.to_numpy()
                msg += f" | share_exact(mode)={np.mean(r['kmode']==kt):.4f} MAE(mode)={np.abs(r['kmode']-kt).mean():.4f} share_exact(round mean)={np.mean(np.rint(r['kmean'])==kt):.4f}"
            print(msg)
            print("   kon per 300 s bin:", r["kon"])
        if use_scale:
            print("   per-track scale s: quantiles", np.quantile(r["s"], [0.05, 0.25, 0.5, 0.75, 0.95]), "sd", r["s"].std().round(3))
        cumB = np.cumsum(r["Bobs"]) * m.dt_s / m.label_fraction
        nbin = len(r["kon"]); nf = int(m.n_frames)
        centres = ((np.arange(nbin) + 0.5) * nf / nbin).astype(int)
        X = cumB[centres]; w = r["ups"]
        A = np.c_[np.ones(nbin), -X]; W = np.diag(w)
        coef = np.linalg.solve(A.T @ W @ A, A.T @ W @ r["kon"])
        kon0 = coef[0]; lam = coef[1] / coef[0]
        print(f"   fit kon(t)=kon0*(1-lam*cumB_all): kon0={kon0:.5f} lam={lam:.3e} per bond.s ; total cumB_all={cumB[-1]:.3e} -> c(T)={1-lam*cumB[-1]:.3f}")
        if truth is not None:
            tr = truth.loc[m.movie_id]
            print(f"   TRUTH kon={tr.kon:.5f} koff={tr.koff:.5f} kdig={tr.kdig:.5f} kloss={tr.koff+tr.kdig:.5f} D_anchor={tr.D_anchor:.4f}"
                  f" | est kon0={kon0:.5f} kloss={r['kloss']:.5f} D1={r['D1']:.4f} | implied L0=kdig/lam={tr.kdig/lam if lam>0 else float('nan'):.3e}")
