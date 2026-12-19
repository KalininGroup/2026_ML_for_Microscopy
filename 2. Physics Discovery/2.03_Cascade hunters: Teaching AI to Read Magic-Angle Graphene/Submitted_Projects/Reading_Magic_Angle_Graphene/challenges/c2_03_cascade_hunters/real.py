"""Where do the real samples sit? Every one of the 86 cascades is fitted in full to each real STM map (fit.py), on the whole map and on parts of it.
If the theory described the sample, the parts would agree with each other. python real.py WORKERS [wide] -> results/real.json or real_wide.json"""
import json, sys, time
import numpy as np
import fit, cascade_hunters as ch

# panel, site, bias window (mV): AA sites see the f electrons; the AB site of Wong and Choi is listed apart, the model has f weight 1 by construction
PANELS = [("wong2020", "fig1c_low_res", "AA", 75), ("wong2020", "fig1c_high_res", "AA", 75), ("oh2021", "fig1c", "AA", 40),
          ("wong2020", "fig3a", "AB", 75), ("choi2021natphys", "fig4a", "AB", 75)]
PARTS = ["all", "holes", "electrons", "inner"]      # inner = bias within 40 mV (30 for Oh)


def panel(ds, pan, bmax, part):
    e = ch.load_experiment(ds, pan); g = e["panel_meta"]["gate_to_filling"]; D, V, G = e["didv"].astype(float), e["bias"], (e["gate"] - g["V_g_cnp"]) / g["V_per_nu"]
    b = np.arange(-bmax, bmax + .1, 1.); s = max(abs(np.diff(V)).mean(), 1.) / 2 + .01                       # 1 mV bins
    D = np.stack([D[abs(V - x) <= s].mean(0) for x in b if (abs(V - x) <= s).any()]); b = np.array([x for x in b if (abs(V - x) <= s).any()])
    lo, hi = max(G.min(), -3.8), min(G.max(), 3.8)
    if part == "holes": hi = min(hi, -.1)
    if part == "electrons": lo = max(lo, .1)
    if hi - lo < 1.5: return None
    n = np.arange(lo, hi, .08); D = np.stack([D[:, abs(G - x) <= max(.04, np.diff(G).mean() * .51)].mean(1) for x in n], 1)
    if part == "inner": k = abs(b) <= (30 if bmax < 75 else 40); D, b = D[k], b[k]
    return np.clip(D, 0, None), b, n * 9.5                # fit.py expects about 9.5 V per electron


def prepare_for(V):
    """fit.prepare for another bias axis."""
    fit.TH.clear()
    for r in fit.IX:
        c = fit.load_theory(r["name"]); k = abs(c.w) < 130; w = c.w[k]; B = [fit.broaden(c.Af + fit.RC * c.Ac, c.w, *b)[:, k] for b in fit.BLUR]
        fit.TH[r["name"]] = (c, [np.stack([np.array([np.interp(V - s, w, q) for q in b]) for s in fit.SHIFT], 1).astype(np.float32) for b in B])


def flat(D, V):
    """Residual of the best cascade WITHOUT any dependence on filling: one spectrum for all columns, each column scaled. The theory has to beat this."""
    W = fit.weights(D) ** .5; s = D.mean(1, keepdims=True)
    for _ in range(50): a = (W ** 2 * s * D).sum(0) / (W ** 2 * s * s).sum(0); s = ((W ** 2 * D * a).sum(1) / (W ** 2 * a * a).sum(1))[:, None]
    return float(((s * a - D) ** 2 * W ** 2).sum() / (W ** 2 * D * D).sum())


def one(a):
    c0, name, g, e, b = a; c, e, g = fit.Fit(name, D, V, G).run(g, e, b)
    return dict(name=name, cost=float(c), coarse=float(c0), e=np.asarray(e).tolist(), g=np.asarray(g).tolist())


if __name__ == "__main__":
    from multiprocessing import get_context
    out, WIDE = [], len(sys.argv) > 2           # wide: much more blur than any instrument has, to ask whether the theory's levels are only too sharp
    if WIDE: fit.Fit.HI = fit.Fit.HI.copy(); fit.Fit.HI[3] = 20; fit.BLUR = ((5., 2.5, 2.), (5., 2.5, 5.), (5., 2.5, 9.))
    if WIDE: PARTS[:] = ["all", "inner"]
    for ds, pan, site, bmax in PANELS:
        for part in PARTS:
            q = panel(ds, pan, bmax, part)
            if q is None: continue
            t = time.time(); D, V, G = q; prepare_for(V)
            with get_context("fork").Pool(int(sys.argv[1])) as p: R = sorted(p.map(one, fit.coarse(D, V, G), chunksize=1), key=lambda r: r["cost"])
            for r in R: r.update({k: i[k] for i in fit.IX if i["name"] == r["name"] for k in ("theta", "eps", "w0w1")})
            f = flat(D, V); out.append(dict(ds=ds, panel=pan, site=site, part=part, shape=D.shape, flat=f, fits=R)); json.dump(out, open(fit.OUT / f"real{'_wide' if WIDE else ''}.json", "w"))
            print(f"{ds} {pan} {site} {part} {D.shape} no-filling residual {f:.4f} | " + " ; ".join("%.2f/%g/%.1f %.4f" % (r["theta"], r["eps"], r["w0w1"], r["cost"]) for r in R[:4]), "| worst %.4f | gate %s energy %s | %.0f s" % (
                R[-1]["cost"], np.round(R[0]["g"], 3), np.round(R[0]["e"][:7], 2), time.time() - t), flush=True)
