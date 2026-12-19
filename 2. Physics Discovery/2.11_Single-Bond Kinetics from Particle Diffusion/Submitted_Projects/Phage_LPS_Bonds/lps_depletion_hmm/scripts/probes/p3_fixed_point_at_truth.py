"""Planning probe P3 (15 Dec 2026): one E-step at the true parameters of examples_kinetics.

Is the truth a fixed point of the prototype model, and which ladder steepness does the likelihood
prefer when D(1) is forced to equal D_anchor?  Run: scripts/py scripts/probes/p3_fixed_point_at_truth.py
"""

import numpy as np, bondkin as b
from p2_proto_hmm import *
np.set_printoptions(precision=4, suppress=True, linewidth=170)
truth = b.load_kinetics_truth().set_index("movie_id"); mv = b.load_movies("examples_kinetics")
ratios = []
for _, m in mv.iterrows():
    t = b.load_tracks("examples_kinetics", m.movie_id); dt = m.dt_s; nf = int(m.n_frames); N = 6; nbin = 12
    tr = truth.loc[m.movie_id]
    starts, ends, binidx, dfidx, r2, dts, cens, dfs, fr = prep(t, dt, nf, nbin)
    first = starts + 1
    ratios.append(np.mean(r2[first] / (4 * dts[first])) / tr.D_anchor)
    print(f"\n== {m.movie_id} truth kon={tr.kon:.5f} kloss={tr.koff+tr.kdig:.5f} kdig={tr.kdig:.5f} D_anchor={tr.D_anchor:.4f}; D from first step={np.mean(r2[first]/(4*dts[first])):.4f}; from steps 1-3={np.mean([np.mean(r2[starts+j]/(4*dts[starts+j])) for j in (1,2,3)]):.4f}")
    kmode = np.zeros(len(t), np.int64); kmean = np.zeros(len(t)); s_out = np.ones(len(starts))
    for label, kon, kloss, D1, beta_l in (("truth,beta=0.8", tr.kon, tr.koff + tr.kdig, tr.D_anchor, 0.8),
                                           ("truth,beta=0.7", tr.kon, tr.koff + tr.kdig, tr.D_anchor, 0.7),
                                           ("truth,beta=0.9", tr.kon, tr.koff + tr.kdig, tr.D_anchor, 0.9),
                                           ("truth,beta=1.0", tr.kon, tr.koff + tr.kdig, tr.D_anchor, 1.0),
                                           ("half rates", tr.kon / 2, (tr.koff + tr.kdig) / 2, tr.D_anchor, 0.8)):
        P, Db, ex, pi0 = build_tables(N, np.full(nbin, kon), kloss, ladder(D1, beta_l, N), dt, dfs)
        ups, efree, downs, ebond, dfac, ll = fb(starts, ends, binidx, dfidx, r2, dts, cens, P, Db, ex, pi0, np.array([1.0]), 0.0, N, nbin, kmode, kmean, s_out)
        kb = ups / efree
        print(f" {label:16s} ll={ll:.1f} | M-step: kon(first half)={ups[:6].sum()/efree[:6].sum():.5f} kon(second half)={ups[6:].sum()/efree[6:].sum():.5f} kloss={downs.sum()/ebond.sum():.5f} D1x{dfac:.4f} | occupancy {np.bincount(kmode, minlength=7)[1:]/len(t)}")
print(f"\nfirst-step D / true D_anchor per movie: {np.array(ratios)} mean={np.mean(ratios):.3f}")
