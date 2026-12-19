"""The focal spread comes out about 0.04 nm too small in the tests. Did the fit stop early in a flat valley, or does the noise really prefer another answer? Fit again from the truth."""
from twin import *
from scipy.optimize import brentq
for i in (3, 5, 4):
    rng = np.random.default_rng(5000 + i); truth = {k: float(rng.uniform(*v)) for k, v in LIM.items()}; obs = {k: rng.poisson(v).astype(float) for k, v in render(truth).items()}; S = focal_spread(truth["Cc"], truth["dE"])
    t = brentq(lambda t: focal_spread(1 + 2 * t, .3 + .9 * t) - S, 0, 1); q = {**{k: v for k, v in truth.items() if k not in ("Cc", "dE")}, "t": t}; N = ("CsUnc", "t", "convTEM", "magCal")
    print(i, "same spread, true pair against our pair: largest difference of the images %.3f counts" % abs(render(truth, ("tem",))["tem"] - render(q, ("tem",))["tem"]).max(), "true spread %.3f convTEM %.4f" % (S, truth["convTEM"]))
    for name, q0 in (("from the truth", q), ("from elsewhere", {**q, "convTEM": q["convTEM"] * 1.08, "t": min(q["t"] * .97, 1)})):
        for step in (3e-3, 2e-2):
            p, c, r = refine(q0, N, obs, ("tem",), step=step, n=25); print("  ", name, "step", step, "chi2 %.1f (at the truth %.1f)" % (2 * r.cost, (residual(render(q, ("tem",))["tem"], obs["tem"]) ** 2).sum()), "spread %.3f convTEM %.4f" % (focal_spread(1 + 2 * p["t"], .3 + .9 * p["t"]), p["convTEM"]), "evaluations", r.nfev, r.message[:50], flush=True)
