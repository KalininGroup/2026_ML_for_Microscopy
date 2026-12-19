"""C5 features: noise-normalised change profile of registered frames + persistent detector defects."""
import csv, pickle, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter

D = Path("tem-view-hackathon-2026/challenges/05-sample-instrument-beam/data")


def fshift(a, dx, dy):
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def feats(frames, stage_nm, pixA):
    f = frames.astype(float)
    n = len(f)
    px = stage_nm * 10 / pixA
    out = {}
    # --- global stats vs Poisson expectation
    m = f.mean((1, 2))
    N = f[0].size
    out["mean_z"] = float(np.abs(m - m[0]).max() / (np.sqrt(m[0] / N) + 1e-9))
    out["mean_rel"] = float(np.abs(m / m[0] - 1).max())
    # --- registered change profile
    reg = np.stack([fshift(a, *(p - px[0])) for a, p in zip(f, px)])
    t = min(int(np.ceil(np.abs(px - px[0]).max())) + 3, 40)
    r = reg[:, t:-t, t:-t]
    mu = r.mean((1, 2))
    # smooth to suppress noise: signal estimate
    sm = np.stack([gaussian_filter(a, 1.5) for a in r])
    sig2 = sm[0].var()
    prof = []
    for k in range(1, n):
        a = r[0] / mu[0]; b = r[k] / mu[k]
        d = a - b
        noise = (r[0] / mu[0] ** 2 + r[k] / mu[k] ** 2).mean()  # Poisson var of difference
        ex = max(d.var() - noise, 0.0)
        prof.append(ex / (noise + 1e-12))
    out["prof"] = prof
    # smoothed difference energy (less noise-dominated) relative to smoothed noise
    prof2 = []
    for k in range(1, n):
        d = gaussian_filter(r[0] / mu[0] - r[k] / mu[k], 2.0)
        noise = gaussian_filter(np.random.default_rng(0).normal(size=d.shape), 2.0).var() * (r[0] / mu[0] ** 2 + r[k] / mu[k] ** 2).mean()
        prof2.append(d.var() / noise)
    out["prof2"] = prof2
    # consecutive-step excess
    st = []
    for k in range(n - 1):
        d = gaussian_filter(r[k] / mu[k] - r[k + 1] / mu[k + 1], 2.0)
        noise = gaussian_filter(np.random.default_rng(0).normal(size=d.shape), 2.0).var() * (r[k] / mu[k] ** 2 + r[k + 1] / mu[k + 1] ** 2).mean()
        st.append(d.var() / noise)
    out["step"] = st
    # contrast of registered frames (std of smoothed / mean), log ratio to first
    c = np.array([gaussian_filter(a, 1.5).std() / a.mean() for a in r])
    out["contrast_lr"] = np.log(c / c[0]).tolist()
    # --- detector defects: persistent in raw (detector) coords
    z = []
    for a in f:
        loc = median_filter(a, 5)
        z.append((a - loc) / np.sqrt(loc + 1.0))
    z = np.stack(z)
    out["hot_persist"] = int(((z > 4).sum(0) >= 3).sum())
    out["hot_any"] = int((z > 4).sum() / n)
    cols = f.mean(1) / f.mean((1, 2))[:, None]  # (n, W) column profiles
    cp = np.stack([c / median_filter(c, 7) - 1 for c in cols])
    rows = f.mean(2) / f.mean((1, 2))[:, None]
    rp = np.stack([c / median_filter(c, 7) - 1 for c in rows])
    thr = 4 * np.sqrt(1.0 / (f.shape[1] * f.mean()))  # ~noise of a column mean
    out["col_persist"] = float(np.sort(np.abs(cp).min(0))[-1])
    out["row_persist"] = float(np.sort(np.abs(rp).min(0))[-1])
    out["col_thr"] = float(thr)
    out["col_sign_persist"] = float(np.max(np.where(np.sign(cp).min(0) == np.sign(cp).max(0), np.abs(cp).min(0), 0)))
    out["row_sign_persist"] = float(np.max(np.where(np.sign(rp).min(0) == np.sign(rp).max(0), np.abs(rp).min(0), 0)))
    # whether the series appears to drift beyond stage: cross-corr peak shift of registered frames
    sh = []
    for k in range(1, n):
        F = np.fft.fft2(sm[0] - sm[0].mean()) * np.conj(np.fft.fft2(sm[k] - sm[k].mean()))
        cc = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
        y, x = np.unravel_index(cc.argmax(), cc.shape)
        nn = cc.shape[0]
        sh.append(float(np.hypot((x + nn / 2) % nn - nn / 2, (y + nn / 2) % nn - nn / 2)))
    out["resid_shift"] = sh
    return out


if __name__ == "__main__":
    cases = {r["case"]: r for r in csv.DictReader(open(D / "cases.csv"))}
    res = {}
    for c, r in cases.items():
        d = np.load(D / r["file"])
        res[c] = feats(d["frames"], d["stage_nm"], float(r["pixel_A"]))
    pickle.dump(res, open("c5_origin/feat2.pkl", "wb"))
    lab = {r["case"]: r["origin"] for r in csv.DictReader(open(D / "dev_labels.csv"))}
    for c in lab:
        x = res[c]
        print(c, cases[c]["specimen"], lab[c][:4], "mz%.1f" % x["mean_z"], "prof", np.round(x["prof2"], 1), "step", np.round(x["step"], 1),
              "hp", x["hot_persist"], "cs %.3f/%.3f/%.3f" % (x["col_sign_persist"], x["row_sign_persist"], x["col_thr"]), "rs", np.round(x["resid_shift"], 0))
