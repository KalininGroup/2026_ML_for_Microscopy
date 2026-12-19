"""Pilot of the margin confirmation test. Run BEFORE the lock. It scores no test condition.

1. Geometry and coverage (render only, no fit): every test material x block is rendered; windows must be finite,
   pixel-disjoint, 16 x 100 samples, with the true filling range recorded.
2. Parity with the exploratory control: library 1.04 deg (eps 6, ratio 0.8), noiseless, gate 0..16 V, |bias| <= 40 mV
   must reproduce chi2 per pixel 0.024148207 and relative margin 1.243387 (review_dec17/control/results.jsonl, b40_g0).
3. Timing and mechanics on a material that is not a test material (library 1.06 deg, eps 6, ratio 0.8; seen in the
   exploratory run): one task-condition map with a pilot-only seed, both windows, with and without leave-one-out.

Usage: python pilot.py --offgrid DIR --boundary DIR --out pilot.json
"""
import argparse, json, time
import mcommon as mc
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--offgrid", required=True); ap.add_argument("--boundary", required=True)
ap.add_argument("--out", default="pilot.json"); ap.add_argument("--skip-fits", action="store_true")
a = ap.parse_args()
t0 = time.time()
v, g = mc.axes()
masks = mc.window_masks(v, g)
out = dict(axes=dict(n_bias=len(v), bias=[float(v[0]), float(v[-1])], gate=[float(g[0]), float(g[-1])]),
           windows={}, geometry=[], parity=None, timing=None)
cols = {k: set(np.flatnonzero(mg).tolist()) for k, (mb, mg) in masks.items()}
assert not (cols["w1"] & cols["w2"]), "windows overlap"
for k, (mb, mg) in masks.items():
    out["windows"][k] = dict(n_bias=int(mb.sum()), n_gate=int(mg.sum()), gate=[float(g[mg][0]), float(g[mg][-1])],
                             bias=[float(v[mb][0]), float(v[mb][-1])])
    assert mb.sum() == 100 and mg.sum() == 16
# 1. geometry (render only)
for i, mat in enumerate(mc.MATERIALS):
    cas = mc.cascade_of(mat, a.offgrid, a.boundary)
    nu = np.asarray(cas.nu, float)
    pos = nu[nu >= -1e-9]
    for cond, rep in mc.CONDITIONS:
        Z, p, glitch, nu_true = mc.render(cas, cond, i, rep, v, g)
        row = dict(material=mat["key"], cond=cond, rep=rep, finite=bool(np.isfinite(Z).all()),
                   positive_fraction=float((Z[np.abs(v) <= 40] > 0).mean()),
                   nu_true=[float(nu_true.min()), float(nu_true.max())], n_glitch=len(glitch),
                   theory_nu=[float(nu.min()), float(nu.max())], n_theory_pos=int(len(pos)),
                   max_theory_gap_pos=float(np.diff(pos).max()),
                   beyond_theory=int((nu_true > nu.max() + 1e-9).sum() + (nu_true < nu.min() - 1e-9).sum()))
        for k, (mb, mg) in masks.items():
            row[f"nu_{k}"] = [float(nu_true[mg].min()), float(nu_true[mg].max())]
            row[f"finite_{k}"] = bool(np.isfinite(Z[np.ix_(mb, mg)]).all())
        out["geometry"].append(row)
print("geometry", len(out["geometry"]), "maps; all finite:", all(r["finite"] for r in out["geometry"]),
      "; columns beyond the theory range:", sum(r["beyond_theory"] for r in out["geometry"]),
      "; glitch columns:", sum(r["n_glitch"] for r in out["geometry"]), "; %.1f s" % (time.time() - t0), flush=True)
if not a.skip_fits:
    from chid.fit import Fitter
    t1 = time.time(); fitter = Fitter("hard"); t_init = time.time() - t1
    names, P = mc.lib_labels()
    # 2. parity with the exploratory crop b40_g0 of library 1.04 (gate 0..16 V, 17 columns)
    cas = mc.cascade_of(dict(key="pilot_104", kind="library", src="th1.04_xi10_eps6", truth=(1.04, 6.0, 0.8)))
    Z, p, _, _ = mc.render(cas, "clean", 0, 0, v, g)
    mb = np.abs(v) <= 40; mg = (g >= 0) & (g <= 16)
    t1 = time.time(); T, npix = mc.fit_window(fitter, Z[np.ix_(mb, mg)], v[mb], g[mg]); dt = time.time() - t1
    s = mc.statistics(T, npix, 1.04)
    out["parity"] = dict(loss_pp=s["loss_pp"], margin=s["margin"], expected_loss_pp=0.024148207287860556,
                         expected_margin=1.2433871999010246, npix=npix, seconds=round(dt, 2),
                         ok=bool(abs(s["loss_pp"] - 0.024148207287860556) < 1e-9 and abs(s["margin"] - 1.2433871999010246) < 1e-7))
    print("parity", out["parity"], flush=True)
    # 3. timing and mechanics on a non-test material, pilot-only seed (material_index 999)
    cas = mc.cascade_of(dict(key="pilot_106", kind="library", src="th1.06_xi10_eps6", truth=(1.06, 6.0, 0.8)))
    Z, p, glitch, nu_true = mc.render(cas, "task", 999, 0, v, g)
    rows = []
    for k, (mb, mg) in masks.items():
        for excl in (None, "th1.06_xi10_eps6"):
            t1 = time.time(); T, npix = mc.fit_window(fitter, Z[np.ix_(mb, mg)], v[mb], g[mg], exclude=excl); dt = time.time() - t1
            s = mc.statistics(T, npix, 1.06)
            assert (excl is None) == bool(np.isfinite(T).all()) and np.isnan(T).all(1).sum() == (0 if excl is None else 1)
            rows.append(dict(window=k, exclude=excl, seconds=round(dt, 2), best=s["best"], theta_hat=s["theta_hat"],
                             margin=s["margin"], loss_pp=s["loss_pp"], p_near=s["p_near"], wrong=s["wrong"]))
            print("pilot fit", rows[-1], flush=True)
    out["timing"] = dict(fitter_init_s=round(t_init, 2), rows=rows, params=p, glitch=glitch)
out["elapsed_s"] = round(time.time() - t0, 1)
json.dump(out, open(a.out, "w"), indent=1)
print("written", a.out, "elapsed", out["elapsed_s"])
