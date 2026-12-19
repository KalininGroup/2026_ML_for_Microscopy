"""Planning probe P4 (15 Dec 2026): ladder D(k) = D_anchor / (k + delta), fixed point at truth,
bond accuracy with truth-derived parameters, and the per-particle D scale.

Run: scripts/py scripts/probes/p4_ladder_and_scale.py   (in-sample numbers: the three example movies)
"""

import numpy as np, pandas as pd, bondkin as b

from p2_proto_hmm import prep, build_tables, fb
np.set_printoptions(precision=4, suppress=True, linewidth=170)
N = 6; nbin = 12
def lad(Da, delta): return Da / (np.arange(1, N + 1) + delta)
def estep(t, dt, nf, kon_bins, kloss, Dk, sgrid=np.array([1.0])):
    starts, ends, binidx, dfidx, r2, dts, cens, dfs, fr = prep(t, dt, nf, nbin)
    P, Db, ex, pi0 = build_tables(N, kon_bins, kloss, Dk, dt, dfs)
    kmode = np.zeros(len(t), np.int64); kmean = np.zeros(len(t)); s_out = np.ones(len(starts))
    ups, efree, downs, ebond, dfac, ll = fb(starts, ends, binidx, dfidx, r2, dts, cens, P, Db, ex, pi0, sgrid, 0.0, N, nbin, kmode, kmean, s_out)
    return dict(ups=ups, efree=efree, kon=ups / efree, kloss=downs.sum() / ebond.sum(), dfac=dfac, ll=ll, kmode=kmode, kmean=kmean, s=s_out, fr=fr)

print("######## A. examples_kinetics: is truth a fixed point with D(k)=D_anchor/(k+delta)?")
truth = b.load_kinetics_truth().set_index("movie_id")
for _, m in b.load_movies("examples_kinetics").iterrows():
    t = b.load_tracks("examples_kinetics", m.movie_id); tr = truth.loc[m.movie_id]; nf = int(m.n_frames)
    print(f"== {m.movie_id} {m.condition_id} truth kon={tr.kon:.5f} kloss={tr.koff+tr.kdig:.5f} kdig={tr.kdig:.5f} D_anchor={tr.D_anchor:.4f}")
    for delta in (0.0, 0.15, 0.25, 0.35):
        r = estep(t, m.dt_s, nf, np.full(nbin, tr.kon), tr.koff + tr.kdig, lad(tr.D_anchor, delta))
        print(f"   delta={delta:.2f} ll={r['ll']:.1f} M-step kon(1st half)={r['ups'][:6].sum()/r['efree'][:6].sum():.5f} kon(2nd half)={r['ups'][6:].sum()/r['efree'][6:].sum():.5f} kloss={r['kloss']:.5f} Dx{r['dfac']:.4f}")
    # EM on kon bins only (D ladder and kloss at truth, delta=0.25), 10 iterations -> c(t) shape
    kon = np.full(nbin, tr.kon)
    for it in range(10):
        r = estep(t, m.dt_s, nf, kon, tr.koff + tr.kdig, lad(tr.D_anchor, 0.25)); kon = r["kon"]
    Bobs = np.bincount(r["fr"], weights=r["kmean"], minlength=nf); cumB = np.cumsum(Bobs) * m.dt_s / m.label_fraction
    centres = ((np.arange(nbin) + 0.5) * nf / nbin).astype(int); X = cumB[centres]; w = r["ups"]
    A = np.c_[np.ones(nbin), -X]; W = np.diag(w); coef = np.linalg.solve(A.T @ W @ A, A.T @ W @ kon); lam = coef[1] / coef[0]
    print(f"   kon bins after 10 EM its (kloss, D fixed at truth): {kon}")
    print(f"   fit: kon0={coef[0]:.5f} lam={lam:.3e}/bond.s total cumB_all={cumB[-1]:.3e} c(T)={1-lam*cumB[-1]:.3f} implied L0=kdig/lam={(tr.kdig/lam) if lam>0 else float('nan'):.3e}; landings per 600 s: {np.histogram(t.groupby('track_id').frame.min()*m.dt_s, bins=np.linspace(0,3600,7))[0]}")

print("\n######## B. examples_bonds: accuracy with truth-derived parameters, and per-particle D scale")
est = {"8PXAOX": (0.0169, 0.0140, 0.4468), "BWPU3Z": (0.0072, 0.0027, 0.3844), "9HV39E": (0.0101, 0.0107, 0.5549)}  # from probe 1 (truth k)
for _, m in b.load_movies("examples_bonds").iterrows():
    t = b.load_tracks("examples_bonds", m.movie_id); nf = int(m.n_frames); kt = t.bonds.to_numpy()
    kon, kloss, D1 = est[m.movie_id]; Da = 1.25 * D1
    print(f"== {m.movie_id} {m.condition_id}")
    _st = prep(t, m.dt_s, nf, nbin); _tb = build_tables(N, np.full(nbin, kon), kloss, lad(Da, 0.25), m.dt_s, _st[7])
    print(f"   start vector pi0 (k = 1..6) at these rates: {_tb[3][0]}; P(1->2 within one frame)={_tb[0][0, 0, 0, 1]:.4f}")
    for name, sg in (("no scale", np.array([1.0])), ("ML scale grid", np.arange(0.6, 1.61, 0.05))):
        r = estep(t, m.dt_s, nf, np.full(nbin, kon), kloss, lad(Da, 0.25), sg)
        print(f"   {name:14s} share_exact mode={np.mean(r['kmode']==kt):.4f} MAE mode={np.abs(r['kmode']-kt).mean():.4f} | round(mean) exact={np.mean(np.rint(r['kmean'])==kt):.4f} MAE={np.abs(np.rint(r['kmean'])-kt).mean():.4f} | M-step kon={r['ups'].sum()/r['efree'].sum():.5f} kloss={r['kloss']:.5f} Dx{r['dfac']:.4f}")
    # oracle per-track scale from truth k (consecutive, k unchanged steps), method of moments
    tid = t.track_id.to_numpy(); fr = t.frame.to_numpy(); x = t.x_um.to_numpy(); y = t.y_um.to_numpy()
    ok = (tid[1:] == tid[:-1]) & (fr[1:] - fr[:-1] == 1) & (kt[1:] == kt[:-1])
    q = ((x[1:] - x[:-1])**2 + (y[1:] - y[:-1])**2)[ok] / (4 * m.dt_s * lad(Da, 0.25)[kt[:-1][ok] - 1])
    d = pd.DataFrame({"tid": tid[:-1][ok], "q": q}).groupby("tid").q.agg(["mean", "count"])
    d = d[d["count"] >= 100]
    var_true = d["mean"].var() - (d["mean"]**2 / d["count"]).mean()
    z = (d["mean"] - d["mean"].mean()) / d["mean"].std()
    print(f"   oracle per-track D scale (tracks with >=100 same-k steps: {len(d)}): mean={d['mean'].mean():.3f} sd_raw={d['mean'].std():.3f} sd_deconvolved={np.sqrt(var_true):.3f} excess kurtosis raw={float((z**4).mean()-3):.2f} quantiles(1,5,50,95,99%)={np.quantile(d['mean'], [0.01,0.05,0.5,0.95,0.99])}")
    # correlation of scale between k levels within a track (same particle): k=2 vs k=3
    dd = pd.DataFrame({"tid": tid[:-1][ok], "k": kt[:-1][ok], "q": q})
    pv = dd[dd.k.isin([2, 3, 4])].groupby(["tid", "k"]).q.agg(["mean", "count"]).reset_index()
    pv = pv[pv["count"] >= 60].pivot(index="tid", columns="k", values="mean").dropna()
    print(f"   corr of per-track scale between k=2 and k=3: {np.corrcoef(pv[2], pv[3])[0,1]:.3f}; k=3 vs k=4: {np.corrcoef(pv[3], pv[4])[0,1]:.3f} (n={len(pv)})")
