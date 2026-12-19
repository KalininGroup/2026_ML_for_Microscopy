import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cone_twin as ct
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
from semhunt.solvers import _metalens as ml
d, pitch, fill, cdeg, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
sp = ct.server_profile(d)
stash = {}; orig = ml.combine_profiles
def comb(parts, **kw):
    pr = orig(parts, **kw); stash["pr"] = pr; return pr
ml.combine_profiles = comb
loc = []
with PageSim(PAGE) as sim:
    for seed in (11, 12):
        local_run(sim, "cone-angle", seed, dust=0.0, astig=(0.545, 0.545), opts={"test_pitch": pitch, "test_fill": fill, "cone_deg": cdeg})
        loc.append(stash["pr"])
np.savez(out + ".npz", sr=sp["r"], sp=sp["p"], sn=sp["n"], l0r=loc[0]["r"], l0p=loc[0]["p"], l1r=loc[1]["r"], l1p=loc[1]["p"])
hi = min(0.5 * pitch * 1000 - 2, pitch * fill / 2 * 1000 + 170)
r = sp["r"]; m = (r >= 2) & (r <= hi)
def fitres(a_r, a_p, b_r, b_p):
    t = np.interp(a_r[m], b_r, b_p); A = np.c_[t, np.ones_like(t)]
    sol, *_ = np.linalg.lstsq(A, a_p[m], rcond=None); return a_p[m] - A @ sol, A @ sol
e_sl, t_sl = fitres(sp["r"], sp["p"], loc[0]["r"], loc[0]["p"])
e_ll, _ = fitres(loc[1]["r"], np.interp(sp["r"], loc[1]["r"], loc[1]["p"]), loc[0]["r"], loc[0]["p"])
fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
ax[0].plot(r[m], sp["p"][m], "k-", lw=1, label="server"); ax[0].plot(r[m], t_sl, "r-", lw=1, label="local twin (scaled)"); ax[0].legend()
ax[1].plot(r[m], e_sl, "b-", label="server - local"); ax[1].plot(r[m], e_ll, "g-", lw=0.8, label="local - local"); ax[1].axvline(pitch * fill / 2 * 1000, color="gray", ls=":"); ax[1].legend(); ax[1].axhline(0, color="gray", lw=0.5)
ax[2].plot(r[m], np.gradient(t_sl, r[m]), "r-", label="d(local)/dr"); ax[2].legend(); ax[2].set_xlabel("r [nm]")
plt.tight_layout(); plt.savefig(out, dpi=75)
