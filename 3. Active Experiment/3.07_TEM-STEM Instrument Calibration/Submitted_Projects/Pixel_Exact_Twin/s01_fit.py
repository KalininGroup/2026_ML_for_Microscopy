# Fit the hidden instrument profile by simulation, pixel by pixel.
# The twin renders the same specimen area every time, so each acquisition can be compared with the
# data directly: Poisson likelihood of the counts, mean 200 per pixel, as the data were recorded.
# Three stages, each a small search: diffraction (camLCal, ellipticity), HAADF-STEM (magCal, scan
# aspect, scan shear, source size), TEM focal series (Cs, focal spread, convergence, defocus offset,
# magCal). Each stage: coarse grid, then pattern search, then a numerical Hessian for the errors.
# Usage: python s01_fit.py [dataset_dir ...]   (default: mystery-A)
import json
import os
import sys
import time
import numpy as np
import temview_kit as tk

# --- settings ---
KIT = "/home/claude/next/TEM-view-hackathon-2026"
MYSTERY = KIT + "/challenges/01-twin-vs-reality/data/mystery-A"
DATA_DIRS = sys.argv[1:] if len(sys.argv) > 1 else [MYSTERY]
OUT_ROOT = "results"
MEAN_COUNTS = 200.0
DE_REF = 0.75          # eV, energy spread used while the focal spread is fitted through Cc
N_PRIOR = 100000       # Monte Carlo samples for splitting the focal spread into Cc and dE
SPLIT_SEED = 11
STAGES = ["diff", "stem", "tem"]
N_NEWTON = 4          # Newton refinements after the pattern search

# parameter names, bounds, coarse grid, first step, smallest step, Hessian step
SPEC = {
    "diff": {
        "names": ["camLCal", "ex", "ey"],
        "lo": [0.90, -0.04, -0.04],
        "hi": [1.10, 0.04, 0.04],
        "start": [1.0, 0.0, 0.0],
        "grid": {"camLCal": list(np.round(np.arange(0.90, 1.1001, 0.005), 4))},
        "step": [0.004, 0.006, 0.006],
        "min_step": [0.0002, 0.0002, 0.0002],
        "h": [0.001, 0.001, 0.001],
    },
    "stem": {
        "names": ["magCal", "scanAspect", "scanShear", "sourceSize"],
        "lo": [0.92, 0.95, -3.0, 0.4],
        "hi": [1.08, 1.05, 3.0, 1.5],
        "start": [1.0, 1.0, 0.0, 0.95],
        "grid": {"magCal": list(np.round(np.arange(0.92, 1.0801, 0.005), 4)),
                 "scanAspect": [0.95, 0.975, 1.0, 1.025, 1.05],
                 "scanShear": [-3.0, -1.5, 0.0, 1.5, 3.0]},
        "step": [0.003, 0.006, 0.4, 0.2],
        "min_step": [0.0002, 0.0002, 0.01, 0.005],
        "h": [0.001, 0.001, 0.05, 0.03],
    },
    "tem": {
        "names": ["CsUnc", "CcRef", "convTEM", "df0", "magCal"],
        "lo": [0.8, 0.4, 0.03, -20.0, 0.92],
        "hi": [2.8, 4.5, 0.15, 20.0, 1.08],
        "start": [1.8, 1.8, 0.09, 0.0, 1.0],
        "grid": {"CsUnc": list(np.round(np.arange(0.8, 2.8001, 0.1), 3)),
                 "CcRef": [0.8, 1.6, 2.4, 3.2],
                 "df0": [-10.0, 0.0, 10.0]},
        "step": [0.05, 0.2, 0.02, 3.0, 0.003],
        "min_step": [0.002, 0.005, 0.001, 0.05, 0.0002],
        "h": [0.01, 0.03, 0.004, 0.5, 0.001],
    },
}

tem = tk.connect()
base = tem.profile()

for data_dir in DATA_DIRS:
    t_start = time.time()
    name = os.path.basename(os.path.normpath(data_dir))
    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)
    info = json.load(open(data_dir + "/README.json"))
    tem_info = info["files"]["tem_focal_series.npz"]
    stem_info = info["files"]["stem_haadf_sto.npz"]
    diff_info = info["files"]["diffraction_au.npz"]

    # --- load the data ---
    z = np.load(data_dir + "/tem_focal_series.npz")
    data = {
        "tem": z["images"].astype(np.float64),
        "diff": np.load(data_dir + "/diffraction_au.npz")["pattern"][None].astype(np.float64),
        "stem": np.load(data_dir + "/stem_haadf_sto.npz")["image"][None].astype(np.float64),
    }
    defoci = [float(v) for v in z["defocus_nm_nominal"]]

    fitted = {}      # values carried from stage to stage
    report = {"dataset": name, "stages": {}}

    for stage in STAGES:
        sp = SPEC[stage]
        names = sp["names"]
        n = len(names)
        lo = np.array(sp["lo"], float)
        hi = np.array(sp["hi"], float)
        x = np.array(sp["start"], float)
        if stage == "tem" and "magCal" in fitted:
            x[names.index("magCal")] = fitted["magCal"]
        step = np.array(sp["step"], float)
        min_step = np.array(sp["min_step"], float)
        y = data[stage]
        n_eval = 0
        t0 = time.time()

        # --- coarse grid over the parameters most likely to have several minima ---
        gnames = list(sp["grid"].keys())
        mesh = np.meshgrid(*[np.array(sp["grid"][g], float) for g in gnames], indexing="ij")
        grid_pts = np.stack([m.ravel() for m in mesh], axis=1)
        cands = []
        for gp in grid_pts:
            c = x.copy()
            for j, g in enumerate(gnames):
                c[names.index(g)] = gp[j]
            cands.append(c)

        phase = "grid"
        best_cost = np.inf
        newton_rounds = 0
        while phase != "done":
            # --- evaluate every candidate: simulate, then Poisson negative log-likelihood ---
            costs = []
            for c in cands:
                v = dict(zip(names, [float(t) for t in c]))
                prof = dict(base)
                for k in fitted:
                    prof[k] = fitted[k]
                if stage == "diff":
                    prof["camLCal"] = v["camLCal"]
                    prof["ellip"] = float(np.hypot(v["ex"], v["ey"]))
                    prof["ellipAng"] = float(np.degrees(np.arctan2(v["ey"], v["ex"]) / 2))
                if stage == "stem":
                    for k in names:
                        prof[k] = v[k]
                if stage == "tem":
                    prof["CsUnc"] = v["CsUnc"]
                    prof["Cc"] = v["CcRef"]
                    prof["dE"] = DE_REF
                    prof["convTEM"] = v["convTEM"]
                    prof["magCal"] = v["magCal"]
                tem.set_profile(prof)
                sims = []
                if stage == "diff":
                    tem.set(mode="diff", specimen="au", kV=200,
                            camera_length_mm=diff_info["camera_length_mm_nominal"])
                    sims.append(tem.acquire().arrays["pattern"])
                if stage == "stem":
                    tem.set(mode="stem", specimen="sto", kV=200, corrector=True,
                            convergence_mrad=stem_info["convergence_mrad"],
                            fov_nm=stem_info["fov_nm_nominal"], detector="haadf")
                    sims.append(tem.acquire().arrays["image"])
                if stage == "tem":
                    for df in defoci:
                        tem.set(mode="tem", specimen="au", kV=200, corrector=False,
                                fov_nm=tem_info["fov_nm_nominal"],
                                dose=tem_info["dose_e_per_A2"], defocus_nm=df + v["df0"])
                        sims.append(tem.acquire().arrays["image"])
                nll = 0.0
                for k in range(len(sims)):
                    s = np.asarray(sims[k], np.float64)
                    mu = np.maximum(MEAN_COUNTS * s / s.mean(), 1e-6)
                    nll += float(np.sum(mu - y[k] * np.log(mu)))
                costs.append(nll)
                n_eval += 1

            # --- grid: keep the best point, then search ---
            if phase == "grid":
                i = int(np.argmin(costs))
                x = cands[i].copy()
                best_cost = costs[i]
                phase = "search"
            elif phase == "search":
                # candidates were x ± step along each axis; take the best improvement
                i = int(np.argmin(costs))
                if costs[i] < best_cost - 1e-6:
                    x = cands[i].copy()
                    best_cost = costs[i]
                else:
                    step = step * 0.5
                if np.all(step < min_step):
                    phase = "hessian"
            elif phase == "hessian":
                # --- Hessian and gradient of the negative log-likelihood by central differences ---
                h = np.array(sp["h"], float)
                f0 = costs[0]
                H = np.zeros((n, n))
                g = np.zeros(n)
                idx = 1
                for j in range(n):
                    fp = costs[idx]
                    fm = costs[idx + 1]
                    idx += 2
                    H[j, j] = (fp - 2 * f0 + fm) / h[j] ** 2
                    g[j] = (fp - fm) / (2 * h[j])
                for j in range(n):
                    for k in range(j + 1, n):
                        fpp, fpm, fmp, fmm = costs[idx:idx + 4]
                        idx += 4
                        H[j, k] = (fpp - fpm - fmp + fmm) / (4 * h[j] * h[k])
                        H[k, j] = H[j, k]
                w, V = np.linalg.eigh(H)
                w = np.maximum(w, 1e-9 * max(w.max(), 1e-9))
                cov = (V / w) @ V.T
                newton_rounds += 1
                if newton_rounds <= N_NEWTON:
                    # a Newton step follows the correlated valleys that axis moves miss
                    xn = np.clip(x - cov @ g, lo, hi)
                    cands = [xn]
                    phase = "newton"
                else:
                    phase = "done"
            elif phase == "newton":
                if costs[0] < best_cost - 1e-6:
                    x = cands[0].copy()
                    best_cost = costs[0]
                    phase = "hessian"
                else:
                    phase = "done"

            # --- next candidates ---
            if phase == "search":
                cands = []
                for j in range(n):
                    for sgn in (1.0, -1.0):
                        c = x.copy()
                        c[j] = np.clip(c[j] + sgn * step[j], lo[j], hi[j])
                        cands.append(c)
            if phase == "hessian":
                # central differences: f(x), f(x ± h_i e_i), f(x ± h_i e_i ± h_j e_j)
                h = np.array(sp["h"], float)
                hess_pts = [(0, 0, 0, 0)]
                for j in range(n):
                    hess_pts.append((j, 1, j, 1))
                    hess_pts.append((j, -1, j, -1))
                for j in range(n):
                    for k in range(j + 1, n):
                        for sj in (1, -1):
                            for sk in (1, -1):
                                hess_pts.append((j, sj, k, sk))
                cands = []
                for (j, sj, k, sk) in hess_pts:
                    c = x.copy()
                    if (j, sj, k, sk) != (0, 0, 0, 0):
                        c[j] += sj * h[j]
                        if k != j:
                            c[k] += sk * h[k]
                    cands.append(c)

        # covariance from the last Hessian, taken at the final point (Laplace / Cramér-Rao)
        sd = np.sqrt(np.diag(cov))

        # --- deviance per pixel at the optimum (about 1 if the model explains the data) ---
        npix = y.size
        deviance = 2 * (best_cost - float(np.sum(y - y * np.log(np.maximum(y, 1e-12)))))
        for j, k in enumerate(names):
            fitted_val = float(x[j])
            if stage == "diff" or k not in ("ex", "ey", "CcRef", "df0"):
                fitted[k] = fitted_val
        report["stages"][stage] = {
            "values": dict(zip(names, [float(t) for t in x])),
            "sd": dict(zip(names, [float(t) for t in sd])),
            "cov": cov.tolist(),
            "nll": best_cost, "deviance_per_px": deviance / npix,
            "evals": n_eval, "seconds": round(time.time() - t0, 1),
        }
        print(name, stage, {k: round(float(t), 5) for k, t in zip(names, x)},
              "sd", {k: float("%.2g" % t) for k, t in zip(names, sd)},
              "dev/px %.3f" % (deviance / npix), "evals", n_eval,
              "%.0f s" % (time.time() - t0), flush=True)

    # --- ellipticity and its axis from (ex, ey), with errors by sampling ---
    rs = np.random.default_rng(SPLIT_SEED)
    st = report["stages"]["diff"]
    mean = np.array([st["values"]["ex"], st["values"]["ey"]])
    cov2 = np.array(st["cov"])[1:3, 1:3]
    smp = rs.multivariate_normal(mean, cov2, size=20000)
    e_s = np.hypot(smp[:, 0], smp[:, 1])
    ang_s = np.degrees(np.arctan2(smp[:, 1], smp[:, 0]) / 2)
    ellip = float(np.hypot(mean[0], mean[1]))
    ellip_ang = float(np.degrees(np.arctan2(mean[1], mean[0]) / 2))
    ang_err = (ang_s - ellip_ang + 90) % 180 - 90
    fitted["ellip"] = ellip
    fitted["ellipAng"] = ellip_ang

    # --- magCal: both stages see it; combine by inverse variance ---
    m_s = report["stages"]["stem"]["values"]["magCal"]
    s_s = report["stages"]["stem"]["sd"]["magCal"]
    m_t = report["stages"]["tem"]["values"]["magCal"]
    s_t = report["stages"]["tem"]["sd"]["magCal"]
    w_s = 1 / s_s ** 2
    w_t = 1 / s_t ** 2
    fitted["magCal"] = float((w_s * m_s + w_t * m_t) / (w_s + w_t))
    mag_sd = float(1 / np.sqrt(w_s + w_t))

    # --- split the focal spread into Cc and dE ---
    # The images only see Δ = Cc·rel·sqrt((dE/2.355/E)² + dVV² + 4dII²). Draw (Cc, dE) uniformly in the
    # allowed box, keep the draws consistent with the fitted Δ, and choose the pair that maximizes the
    # expected score over those draws.
    E = 200e3
    rel = (1 + 200 / 511) / (1 + 200 / 1022)
    sig_rel = np.sqrt((DE_REF / 2.355 / E) ** 2 + base["dVV"] ** 2 + 4 * base["dII"] ** 2)
    cc_ref = report["stages"]["tem"]["values"]["CcRef"]
    cc_ref_sd = report["stages"]["tem"]["sd"]["CcRef"]
    D_hat = cc_ref * 1e7 * rel * sig_rel
    D_sd = cc_ref_sd * 1e7 * rel * sig_rel
    cc_lo, cc_hi = info["fit_these"]["Cc"]["allowed"]
    de_lo, de_hi = info["fit_these"]["dE"]["allowed"]
    cc_s = rs.uniform(cc_lo, cc_hi, N_PRIOR)
    de_s = rs.uniform(de_lo, de_hi, N_PRIOR)
    D_s = cc_s * 1e7 * rel * np.sqrt((de_s / 2.355 / E) ** 2 + base["dVV"] ** 2
                                     + 4 * base["dII"] ** 2)
    wgt = np.exp(-0.5 * ((D_s - D_hat) / max(D_sd, 1e-3)) ** 2)
    keep = wgt > 1e-3
    cc_k, de_k, w_k = cc_s[keep], de_s[keep], wgt[keep]
    # the score is a sum over parameters, so Cc and dE are chosen separately
    cc_grid = np.linspace(cc_lo, cc_hi, 101)
    de_grid = np.linspace(de_lo, de_hi, 91)
    es_cc = np.exp(-np.abs(cc_grid[:, None] - cc_k[None, :]) / 0.15).dot(w_k) / w_k.sum()
    es_de = np.exp(-np.abs(de_grid[:, None] - de_k[None, :]) / 0.08).dot(w_k) / w_k.sum()
    cc_best = float(cc_grid[int(np.argmax(es_cc))])
    de_best = float(de_grid[int(np.argmax(es_de))])
    fitted["Cc"] = round(cc_best, 3)
    fitted["dE"] = round(de_best, 3)

    # --- the submission: a full TEM-view profile ---
    prof = dict(base)
    for k in info["fit_these"]:
        prof[k] = fitted[k]
    prof["name"] = "Fitted twin of " + name
    tem.set_profile(prof)
    prof = tem.profile()
    json.dump(prof, open(os.path.join(out_dir, name + ".profile.json"), "w"), indent=1)

    # a second, physically consistent profile: same dE, Cc on the measured focal-spread curve,
    # so the twin reproduces the Thon-ring envelopes exactly (useful as a working twin)
    cons = dict(prof)
    cons["Cc"] = float(D_hat / (1e7 * rel * np.sqrt((de_best / 2.355 / E) ** 2
                                                   + base["dVV"] ** 2 + 4 * base["dII"] ** 2)))
    cons["name"] = "Fitted twin of " + name + " (focal spread kept exact)"
    json.dump(cons, open(os.path.join(out_dir, name + ".consistent.profile.json"), "w"), indent=1)

    report["profile"] = {k: prof[k] for k in info["fit_these"]}
    report["uncertainty_1sd"] = {
        "CsUnc": report["stages"]["tem"]["sd"]["CsUnc"],
        "focal_spread_A": float(D_sd), "focal_spread_A_value": float(D_hat),
        "Cc": float(np.sqrt(np.average((cc_k - cc_best) ** 2, weights=w_k))),
        "dE": float(np.sqrt(np.average((de_k - de_best) ** 2, weights=w_k))),
        "convTEM": report["stages"]["tem"]["sd"]["convTEM"],
        "magCal": mag_sd,
        "camLCal": report["stages"]["diff"]["sd"]["camLCal"],
        "ellip": float(np.std(e_s)),
        "ellipAng": float(np.std(ang_err)),
        "sourceSize": report["stages"]["stem"]["sd"]["sourceSize"],
        "scanAspect": report["stages"]["stem"]["sd"]["scanAspect"],
        "scanShear": report["stages"]["stem"]["sd"]["scanShear"],
        "df0_nm": report["stages"]["tem"]["sd"]["df0"],
    }
    report["df0_nm"] = report["stages"]["tem"]["values"]["df0"]
    report["seconds"] = round(time.time() - t_start, 1)
    json.dump(report, open(os.path.join(out_dir, "fit_report.json"), "w"), indent=1)
    print(name, "profile", {k: round(prof[k], 4) for k in info["fit_these"]},
          "%.0f s" % report["seconds"], flush=True)
