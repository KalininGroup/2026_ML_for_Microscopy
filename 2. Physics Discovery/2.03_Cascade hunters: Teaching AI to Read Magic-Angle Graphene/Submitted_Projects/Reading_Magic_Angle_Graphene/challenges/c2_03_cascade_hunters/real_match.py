"""Each real map beside the best of the 86 cascades, and beside a rival that has no cascade at all: one free spectrum for all fillings, each gate column scaled.
Nothing is fitted again: the best cascades are read from results/real.json and results/real_wide.json (real.py). The share "not explained" is the cost of fit.py.
The same rival on 12 simulated maps made from the accurate theory (the QMC maps of t3_bias.py) tells how generous it is.
python real_match.py -> fig_match.png, results/real_match.json, printed table (one minute)"""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import fit, real, t3, t3_bias
from cascade_hunters._pseudoexp import make_pseudo, Grid
from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS
HERE = pathlib.Path(__file__).resolve().parent; load = lambda n: json.load(open(fit.OUT / f"{n}.json"))
BLUR = ("temperature (K)", "lock-in (mV)", "extra width (mV)")                    # parameters 1 to 3 of fit.Fit


def no_cascade(D, V):
    """The map that real.flat scores."""
    W = fit.weights(D); s = D.mean(1, keepdims=True)
    for _ in range(50): a = (W * s * D).sum(0) / (W * s * s).sum(0); s = ((W * D * a).sum(1) / (W * a * a).sum(1))[:, None]
    return s * a


def qmc_map(i):
    r = np.random.default_rng(20_000 + i); lev = ("easy", "medium", "hard")[i % 3]; prof = list(PROFILES)[(i // 3) % 4]
    q = make_pseudo(t3_bias.SOURCES["qmc2 (no strain)"](), params_for(PROFILES[prof], LEVELS[lev], r, jitter=(.7, 1.3)), Grid.like("wong2020-low"), r, max_nu_gap=.151); return np.asarray(q["didv"], float), q["bias"]


if __name__ == "__main__":
    out = dict(fits=[], fits_wide=[]); R = load("real")
    for key, rows, top in (("fits", R, fit.Fit.HI), ("fits_wide", load("real_wide"), [*fit.Fit.HI[:3], 20])):
        print(f"\n{key}: not explained by the best cascade / by one spectrum without a cascade; blur settings at their limit (limits {[float(v) for v in top[1:4]]})")
        for r in rows:
            b = r["fits"][0]; at = [n for n, v, h in zip(BLUR, b["e"][1:4], top[1:4]) if v > .99 * h]
            out[key].append(dict(ds=r["ds"], panel=r["panel"], site=r["site"], part=r["part"], best=[b["theta"], b["eps"], b["w0w1"]], cascade=b["cost"], worst_of_86=r["fits"][-1]["cost"], no_cascade=r["flat"], at_limit=at))
            print(f"  {r['ds']:16s} {r['panel']:14s} {r['site']} {r['part']:9s} {b['theta']:.2f} / {b['eps']:g} / {b['w0w1']}  {b['cost']:.3f} / {r['flat']:.3f}   at limit: {len(at)} of 3")
        print(f"  the rival is better in {sum(q['no_cascade'] < q['cascade'] for q in out[key])} of {len(out[key])}; all three blur settings at the limit in {sum(len(q['at_limit']) == 3 for q in out[key])}")
    qmc = [r["fits"][0]["cost"] for r in load("t3_bias_fit") if r["source"].startswith("qmc2")]; null = [real.flat(*qmc_map(i)) for i in range(12)]; out["qmc"] = dict(cascade=qmc, no_cascade=null)
    print(f"\n12 maps made from the accurate theory: best cascade {min(qmc):.3f} to {max(qmc):.3f}, no cascade {min(null):.3f} to {max(null):.3f}, better in {sum(a < b for a, b in zip(null, qmc))} of 12")
    json.dump(out, open(fit.OUT / "real_match.json", "w"), indent=1)

    plt.rcParams.update({"font.size": 12.5, "axes.titlesize": 13.5}); f, ax = plt.subplots(2, 3, figsize=(13.2, 9), layout="constrained")
    for row, (ds, pan, bmax, name) in zip(ax, (("wong2020", "fig1c_low_res", 75, "Wong 2020"), ("oh2021", "fig1c", 40, "Oh 2021"))):
        r = next(q for q in R if (q["ds"], q["panel"], q["part"]) == (ds, pan, "all")); b = r["fits"][0]; D, V, G = real.panel(ds, pan, bmax, "all"); fit.TH[b["name"]] = (fit.load_theory(b["name"]),)
        F = fit.Fit(b["name"], D, V, G); M = F.model(np.array(b["e"]), np.array(b["g"])); N = no_cascade(D, V); share = lambda Z: float(((Z - D) ** 2 * F.W ** 2).sum() / F.tot); m = D.mean(0)
        assert abs(share(M) - b["cost"]) < 1e-3 and abs(share(N) - r["flat"]) < 1e-3, (share(M), b["cost"], share(N), r["flat"])
        for x, Z, t in zip(row, (D, M, N), (f"{name}, measured", f"Our best match ({b['theta']:.2f}°, ε {b['eps']:g}, {b['w0w1']})\n{100 * share(M):.0f} % not explained", f"Rival without a cascade\n{100 * share(N):.0f} % not explained")):
            h = x.imshow(Z / m, origin="lower", aspect="auto", extent=(G[0] / 9.5, G[-1] / 9.5, V[0], V[-1]), vmin=0, vmax=3, cmap="magma"); x.set_title(t); x.set_xticks(range(-3, 4)); x.axhline(0, color="white", lw=.8, ls=":")
        row[0].set_ylabel("bias (mV)")
    for x in ax[1]: x.set_xlabel("electrons per moiré cell")
    f.colorbar(h, ax=ax, shrink=.5, label="dI/dV (each column: mean 1)"); f.savefig(HERE / "fig_match.png", dpi=80)
