import json
import os
import sys
from time import perf_counter
import numpy as np
from scipy.ndimage import convolve, gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import norm

# --- settings ---
DATASETS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
RUN = sys.argv[2] if len(sys.argv) > 2 else "final"
DATA = "data/"
OUT = "preds/%s/" % RUN
WORK = "work/%s/" % RUN
R = 24                  # covariance lookup radius (px); STEM lattice period ~14 px
K = 32                  # neighbours per kriging system
TREND_SIGMA = 12.0      # local trend = smoothed harmonic fill
JITTER = 1e-2           # diagonal regularisation, fraction of C0
GUARD = 5.0             # kriging falls back to harmonic beyond GUARD*sqrt(C0)
NF_STEM = 8             # lattice frequency pairs in the STEM trend
HARM_ITERS = 300
PSEUDO_FRAC = {"scan_lines": 0.3, "dropped_pixels": 0.33}
CUTOFF_BAND = 0.3       # pseudo cutoff hides this share of the observed rows
SCALES = np.exp(np.linspace(np.log(0.3), np.log(4.0), 60))
SEED = 7

os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
rng = np.random.default_rng(SEED)
cross = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]])
H = W = 256
yy, xx = np.mgrid[:H, :W]
fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
fr = np.hypot(fy, fx)
half = (fy > 0) | ((fy == 0) & (fx > 0))
oy, ox = np.mgrid[-R:R + 1, -R:R + 1]
log = {}

for ds in DATASETS:
    z = np.load(DATA + ds + ".npz")
    man = {e["id"]: e for e in json.load(open(DATA + ds + "_manifest.json"))}
    ids = sorted(man)
    payload = {}
    pseudo = {}
    t0 = perf_counter()
    for sid in ids:
        img = z[sid + "__masked"].astype(float)
        miss = z[sid + "__mask"].astype(bool)
        kind = man[sid]["mask_kind"]

        # --- pseudo task: hide known pixels with the same kind of geometry ---
        obs0 = ~miss
        if kind == "cutoff":
            rows = np.flatnonzero(obs0.any(axis=1))
            r0 = rows.max() + 1
            hide = np.zeros_like(miss)
            hide[int(r0 * (1 - CUTOFF_BAND)):r0] = True
        else:
            dy = int(rng.integers(17, H - 17))
            dx = 0 if kind == "scan_lines" else int(rng.integers(17, W - 17))
            hide = np.roll(miss, (dy, dx), axis=(0, 1))
            if kind == "scan_lines":
                keep_rows = rng.random(H) < PSEUDO_FRAC[kind]
                hide &= keep_rows[:, None]
            if kind == "dropped_pixels":
                hide &= rng.random((H, W)) < PSEUDO_FRAC[kind]
        hide &= obs0

        for task in ["real", "pseudo"]:
            tmiss = miss if task == "real" else (miss | hide)
            target = miss if task == "real" else hide
            obs = ~tmiss
            vals = img[obs]

            # --- harmonic fill: fallback candidate and source of the local trend ---
            f = np.where(obs, img, vals.mean())
            for it in range(HARM_ITERS):
                f = np.where(obs, img, convolve(f, cross, mode="reflect"))
            hm_mean = f[target]

            # --- trend: smoothed harmonic fill; STEM adds a global lattice fit ---
            trend = gaussian_filter(f, TREND_SIGMA)
            if ds == "stem":
                d0 = np.where(obs, img - trend, 0)
                spec = np.abs(np.fft.fft2(d0))
                spec[~half | (fr < 0.02) | (fr > 0.45)] = 0
                basis = []
                for k in range(NF_STEM):
                    py, px = np.unravel_index(np.argmax(spec), spec.shape)
                    ph = 2 * np.pi * (fy[py, px] * yy + fx[py, px] * xx)
                    basis += [np.cos(ph), np.sin(ph)]
                    spec[max(py - 3, 0):py + 4, max(px - 3, 0):px + 4] = 0
                A = np.column_stack([b[obs] for b in basis])
                coef = np.linalg.lstsq(A, (img - trend)[obs], rcond=None)[0]
                trend = trend + np.tensordot(coef, np.array(basis), axes=1)
            res = np.where(obs, img - trend, 0.0)

            # --- empirical covariance of the residual from observed pairs only ---
            P = 2 * H
            Fm = np.fft.fft2(obs.astype(float), (P, P))
            Fr = np.fft.fft2(res, (P, P))
            num = np.real(np.fft.ifft2(np.abs(Fr) ** 2))
            den = np.real(np.fft.ifft2(np.abs(Fm) ** 2))
            cov = np.where(den > 20, num / np.maximum(den, 1), 0.0)
            C = cov[np.mod(oy, P), np.mod(ox, P)]
            # project to a valid (positive-definite) covariance: clip its power spectrum at zero
            S = np.real(np.fft.fft2(np.fft.ifftshift(C)))
            C = np.real(np.fft.fftshift(np.fft.ifft2(np.maximum(S, 0))))
            C0 = C[R, R]

            # --- simple kriging of the residual at every target pixel ---
            oyx = np.argwhere(obs)
            tyx = np.argwhere(target)
            tree = cKDTree(oyx)
            k_use = min(K, len(oyx))
            dist, nb = tree.query(tyx, k=k_use)
            nyx = oyx[nb]                                   # (T, K, 2)
            d_nn = nyx[:, :, None, :] - nyx[:, None, :, :]  # (T, K, K, 2)
            inside = (np.abs(d_nn) <= R).all(axis=-1)
            Kmat = np.where(inside, C[np.clip(d_nn[..., 0], -R, R) + R, np.clip(d_nn[..., 1], -R, R) + R], 0.0)
            Kmat += np.eye(k_use)[None] * (JITTER * C0)
            d_tn = tyx[:, None, :] - nyx
            inside_t = (np.abs(d_tn) <= R).all(axis=-1)
            kvec = np.where(inside_t, C[np.clip(d_tn[..., 0], -R, R) + R, np.clip(d_tn[..., 1], -R, R) + R], 0.0)
            w = np.linalg.solve(Kmat, kvec[..., None])[..., 0]
            rvals = res[nyx[..., 0], nyx[..., 1]]
            kr_mean = trend[target] + (w * rvals).sum(axis=1)
            kr_var = np.maximum(C0 - (w * kvec).sum(axis=1), 0.02 * C0)
            wild = np.abs(kr_mean - hm_mean) > GUARD * np.sqrt(C0)
            kr_mean[wild] = hm_mean[wild]

            # --- cutoff: conditional mean of a stationary field relaxes to the mean with depth ---
            if kind == "cutoff":
                rc = np.flatnonzero(obs.any(axis=1)).max() + 1
                top = img[:rc]
                mu = top.mean()
                a = top - mu
                var = np.mean(a ** 2)
                depth = tyx[:, 0] - rc + 1
                lags = np.arange(1, H + 1)
                rho = np.array([np.mean(a[l:] * a[:-l]) / var if l < rc - 4 else 0.0 for l in lags])
                rho = np.clip(rho, 0, 1)
                bnd = gaussian_filter(gaussian_filter(np.where(obs, img, mu), 8)[rc - 1], 2) if ds == "stem" else gaussian_filter(top[-3:].mean(axis=0), 2)
                rd = rho[np.clip(depth - 1, 0, H - 1)]
                cmean = mu + rd * (bnd[tyx[:, 1]] - mu)
                if ds == "stem":
                    cmean = cmean + (trend - gaussian_filter(f, TREND_SIGMA))[target]
                noise2 = var * max(1 - rho[0], 0.01)
                kr_mean = cmean
                kr_var = var * (1 - rd ** 2) + noise2

            if task == "real":
                payload[sid] = (kr_mean, np.sqrt(kr_var), hm_mean, kind, img, miss)
            else:
                truth = img[target]
                pseudo.setdefault(kind, []).append(dict(
                    sid=sid, err_kr=kr_mean - truth, err_hm=hm_mean - truth,
                    sd=np.sqrt(kr_var), rng=np.nanmax(img) - np.nanmin(img)))

    # --- calibrate per mask kind on the pseudo tasks: choose mean, scale std by CRPS ---
    choice = {}
    for kind, items in pseudo.items():
        e_kr = np.concatenate([it["err_kr"] / it["rng"] for it in items])
        e_hm = np.concatenate([it["err_hm"] / it["rng"] for it in items])
        sd = np.concatenate([it["sd"] / it["rng"] for it in items])
        nr_kr = float(np.sqrt(np.mean(e_kr ** 2)))
        nr_hm = float(np.sqrt(np.mean(e_hm ** 2)))
        use = "krige" if nr_kr <= nr_hm else "harmonic"
        e = e_kr if use == "krige" else e_hm
        best = None
        zq = norm.ppf([0.75, 0.9, 0.95, 0.975])
        for s in SCALES:
            sg = np.maximum(sd * s, 1e-9)
            zz = e / sg
            crps = np.mean(sg * (zz * (2 * norm.cdf(zz) - 1) + 2 * norm.pdf(zz) - 1 / np.sqrt(np.pi)))
            gap = np.mean(np.abs([np.mean(np.abs(zz) <= q) - c for q, c in zip(zq, [0.5, 0.8, 0.9, 0.95])]))
            if best is None or gap < best[2]:
                best = (crps, s, gap)
        s = best[1]
        cov90 = float(np.mean(np.abs(e) <= 1.645 * sd * s))
        choice[kind] = dict(mean=use, scale=float(s), pseudo_nrmse_krige=nr_kr, pseudo_nrmse_harmonic=nr_hm,
                            pseudo_crps=float(best[0]), pseudo_cov90=cov90, n_px=int(len(e)))

    out = {}
    full = {}
    for sid, (km, ksd, hm, kind, img, miss) in payload.items():
        c = choice[kind]
        out[sid + "__mean"] = (km if c["mean"] == "krige" else hm).astype(np.float32)
        out[sid + "__std"] = (ksd * c["scale"]).astype(np.float32)
        m_img = np.where(miss, 0, img)
        m_img[miss] = out[sid + "__mean"]
        s_img = np.zeros_like(img)
        s_img[miss] = out[sid + "__std"]
        full[sid + "__mean"] = m_img.astype(np.float32)
        full[sid + "__std"] = s_img.astype(np.float32)
        full[sid + "__masked"] = img.astype(np.float32)
    np.savez_compressed(WORK + ds + "_full.npz", **full)
    cal = {}
    for kind, items in pseudo.items():
        c = choice[kind]
        e = np.concatenate([it["err_kr"] / it["rng"] for it in items]) if c["mean"] == "krige" else np.concatenate([it["err_hm"] / it["rng"] for it in items])
        sdv = np.concatenate([it["sd"] / it["rng"] for it in items]) * c["scale"]
        cal[kind + "__z"] = (e / np.maximum(sdv, 1e-12)).astype(np.float32)
    np.savez_compressed(WORK + ds + "_pseudo_z.npz", **cal)
    np.savez_compressed(OUT + ds + ".npz", **out)
    log[ds] = choice
    print(ds, "%.0fs" % (perf_counter() - t0), flush=True)
    for kind, c in choice.items():
        print("   %-15s %-8s scale %.2f  pseudo nrmse kr %.4f hm %.4f  crps %.4f cov90 %.3f" % (
            kind, c["mean"], c["scale"], c["pseudo_nrmse_krige"], c["pseudo_nrmse_harmonic"],
            c["pseudo_crps"], c["pseudo_cov90"]), flush=True)
json.dump(log, open(WORK + "calibration_%s.json" % "_".join(d[:4] for d in DATASETS), "w"), indent=1)
