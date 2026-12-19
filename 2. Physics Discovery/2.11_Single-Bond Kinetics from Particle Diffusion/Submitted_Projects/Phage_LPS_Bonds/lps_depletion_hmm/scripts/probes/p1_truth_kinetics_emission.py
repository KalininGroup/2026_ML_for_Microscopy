"""Planning probe P1 (15 Dec 2026): truth-based kinetics and emission facts on examples_bonds.

Evidence for docs/02-dataset.md, docs/04-technical-plan.md and docs/07-model-and-methods.md.
Read-only, deterministic, NOT pipeline code.  Run: scripts/py scripts/probes/p1_truth_kinetics_emission.py
Units: um, s, um^2/s, 1/s.
"""
import numpy as np, pandas as pd
import bondkin as b
np.set_printoptions(precision=4, suppress=True, linewidth=160)
mv = b.load_movies("examples_bonds")
N = 6
for _, m in mv.iterrows():
    t = b.load_tracks("examples_bonds", m.movie_id)
    dt = m.dt_s; nf = m.n_frames; lf = m.label_fraction
    print(f"\n===== {m.movie_id} {m.condition_id} dt={dt} lf={lf} tracks={m.n_tracks} pos={len(t)}")
    g = t.groupby("track_id", sort=False)
    tid = t.track_id.to_numpy(); fr = t.frame.to_numpy(); k = t.bonds.to_numpy()
    x = t.x_um.to_numpy(); y = t.y_um.to_numpy()
    same = tid[1:] == tid[:-1]
    df = (fr[1:] - fr[:-1])
    dk = (k[1:] - k[:-1])
    cons = same & (df == 1)
    # ---------- kinetics with truth, consecutive frames only (exposure approx: k at step start)
    ups = cons & (dk > 0); downs = cons & (dk < 0)
    n_up = dk[ups].sum(); n_down = -dk[downs].sum()
    expo_free = ((N - k[:-1])[cons]).sum() * dt
    expo_bond = (k[:-1][cons]).sum() * dt
    last = g.frame.max(); first = g.frame.min()
    klast = g.bonds.last(); kfirst = g.bonds.first()
    det = (last < nf - 1)
    n_det = int(det.sum())
    print(f"ups={n_up} downs={n_down} detach={n_det} (censored {int((~det).sum())})")
    print(f"naive kon_eff(mean over movie)={n_up/expo_free:.5f}  kloss(with detach)={(n_down+n_det)/expo_bond:.5f}  kloss(no detach)={n_down/expo_bond:.5f}")
    # time-resolved kon_eff: 6 bins of 600 s
    tt = fr[:-1] * dt
    bins = np.linspace(0, nf*dt, 7)
    idx = np.digitize(tt, bins) - 1
    kon_t = []; kl_t = []; nup_t = []
    for i in range(6):
        s = cons & (idx == i)
        u = dk[s & (dk > 0)].sum(); d = -dk[s & (dk < 0)].sum()
        kon_t.append(u / ((N - k[:-1])[s].sum() * dt)); kl_t.append(d / (k[:-1][s].sum() * dt)); nup_t.append(u)
    print("kon_eff(t) per 600 s bin:", np.array(kon_t), "ups", nup_t)
    print("kloss(t)   per 600 s bin (no detach):", np.array(kl_t))
    # bonds on surface B_obs(t)
    Bobs = np.bincount(fr, weights=k, minlength=nf)
    cumB_all = np.cumsum(Bobs) * dt / lf
    centers = ((bins[:-1] + bins[1:]) / 2 / dt).astype(int)
    print("B_obs(t) at bin centres:", Bobs[centers], " cum ∫B_all at centres (bond·s):", cumB_all[centers].round(0), " total:", round(cumB_all[-1]))
    print("B_all(t) = B_obs/label_fraction at bin centres:", (Bobs[centers] / lf).round(0))
    # landings per bin
    land = np.histogram(first.to_numpy() * dt, bins=bins)[0]
    print("landings per 600 s bin:", land)
    # k-dependence of rates: up rate per free site by k, down rate per bond by k
    print("k:  up/(N-k)/s   down/k/s   occupancy")
    for kk in range(1, N + 1):
        s = cons & (k[:-1] == kk)
        ex = s.sum() * dt
        u = (dk[s] > 0).sum(); d = (dk[s] < 0).sum()
        print(f"  {kk}: {u/ex/max(N-kk,1e-9) if kk<N else float('nan'):.5f}  {d/ex/kk:.5f}   {s.sum()}")
    # detachment hazard from k=1: tracks ending early with last k==1 / exposure at k=1 ... compare to kloss
    # multi-step changes
    vals, cnts = np.unique(dk[cons], return_counts=True)
    print("dk over consecutive frames:", dict(zip(vals.tolist(), cnts.tolist())))
    print("first k:", kfirst.value_counts().sort_index().to_dict(), " last k (detached):", klast[det].value_counts().sort_index().to_dict(), " last k (censored):", klast[~det].value_counts().sort_index().to_dict())
    # ---------- gaps
    gaps = df[same]
    vals, cnts = np.unique(gaps, return_counts=True)
    print("frame increments within tracks:", dict(zip(vals.tolist(), cnts.tolist())))
    # missing prob by k (state before gap)
    miss_by_k = [(same & (df > 1) & (k[:-1] == kk)).sum() / max((same & (k[:-1] == kk)).sum(), 1) for kk in range(1, N + 1)]
    print("P(next frame missing | k):", np.array(miss_by_k))
    # ---------- emission
    dx = x[1:] - x[:-1]; dy = y[1:] - y[:-1]
    print("k: n   var_x   var_y   kurt_x   cov_lag1_x  -> D_cve  sigma2")
    Dk_list = []; nk_list = []
    for kk in range(1, N + 1):
        s = cons & (dk == 0) & (k[:-1] == kk)
        vx = dx[s].var(); vy = dy[s].var()
        kur = ((dx[s] - dx[s].mean())**4).mean() / vx**2
        # lag-1 covariance: pairs of consecutive steps both valid and same k
        s2 = s[:-1] & s[1:]
        c1 = (dx[:-1][s2] * dx[1:][s2]).mean(); c1y = (dy[:-1][s2] * dy[1:][s2]).mean()
        v2 = (dx[:-1][s2]**2).mean()
        print(f"  {kk}: {s.sum():7d} {vx:.4f} {vy:.4f} {kur:.3f} {c1:+.5f} {c1y:+.5f} -> D={(v2 + 2*c1)/(2*dt):.4f} sigma2={-c1:.5f}  var/2dt={vx/2/dt:.4f}")
        Dk_list.append((vx + vy) / (4 * dt)); nk_list.append(int(s.sum()))
    # ladder: 1/D(k) = (k + delta)/D_anchor, weighted least squares on the plain step variances (weights n*D^2)
    Dk_arr = np.array(Dk_list); nk_arr = np.array(nk_list); kk_arr = np.arange(1, N + 1)
    Wl = nk_arr * Dk_arr**2; Al = np.c_[kk_arr, np.ones(N)]
    slope, icpt = np.linalg.solve(Al.T @ (Wl[:, None] * Al), Al.T @ (Wl / Dk_arr))
    print(f"  ladder: D(1)/D(k) = {Dk_arr[0] / Dk_arr}; fit 1/D(k) = (k + delta)/D_a -> delta={icpt / slope:.3f} D_a={1 / slope:.4f} um2/s, D(1)/D_a={Dk_arr[0] * slope:.3f}, max rel. residual={np.max(np.abs((1 / slope) / (kk_arr + icpt / slope) / Dk_arr - 1)):.3f}")
    # steps across gaps: variance / (2 * D(k) * df)
    for dd in (2, 3):
        for kk in (1, 3):
            s = same & (df == dd) & (dk == 0) & (k[:-1] == kk)
            if s.sum() > 30:
                print(f"  gap df={dd} k={kk}: n={s.sum()} var_x/df={dx[s].var()/dd:.4f}")
    # per-track heterogeneity of D at k=1..3: ratio of per-track var to movie var, tracks with >=200 same-k steps
    tr = tid[:-1]
    for kk in (1, 2, 3):
        s = cons & (dk == 0) & (k[:-1] == kk)
        d = pd.DataFrame({"tid": tr[s], "v": (dx[s]**2 + dy[s]**2) / 2})
        a = d.groupby("tid").v.agg(["mean", "count"])
        a = a[a["count"] >= 200]
        if len(a) > 5:
            r = a["mean"] / d.v.mean()
            exp_sd = np.sqrt(1.0 / a["count"]).mean()  # chi2 with 2n dof: sd of mean ratio = sqrt(1/n)
            print(f"  per-track D ratio at k={kk}: n_tracks={len(a)} sd={r.std():.3f} (expected from sampling alone ~{exp_sd:.3f}) min={r.min():.2f} max={r.max():.2f}")
    # displacement variance at steps where k changes
    for (ka, kb) in ((1, 2), (2, 1), (2, 3), (3, 2)):
        s = cons & (k[:-1] == ka) & (k[1:] == kb)
        print(f"  step {ka}->{kb}: n={s.sum()} var_x={dx[s].var():.4f}")
    # track length & first frame distribution
    print("first frame quantiles:", np.quantile(first, [0, .1, .5, .9, 1]), "x0 range", t.groupby('track_id').x_um.first().quantile([0, .5, 1]).to_numpy())
