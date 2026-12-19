"""Task 1.2: line-by-line Kalman filter + Rauch-Tung-Striebel smoother along the slow-scan axis
(after arXiv:2609.10638, Reddy & Kalinin 2026). State per column = (height, slope), integrated random walk
prior, observed rows have noise r, missing rows are predicted. Posterior std = uncertainty, conformally scaled
on the cal split. (q, r) picked by grid search on TRAIN images only.
usage: kalman12.py --scar run12/scar25 --frac 0.25 --out run12/recon25/kalman
"""
import sys, time, argparse, csv, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import lib12 as L
sys.path.insert(0, str(L.ROOT / "kit12")); import scar

def rts(img, miss, q, r):
    """img (H,W) unit range, miss bool (H,W). Vectorised over columns. returns mean, std (H,W)."""
    H, W = img.shape; Fm = np.array([[1., 1.], [0., 1.]]); Q = q * np.array([[1/3, 1/2], [1/2, 1.]])
    x = np.zeros((W, 2)); P = np.tile(np.diag([1.0, 1e-2]), (W, 1, 1))
    xs_p, Ps_p, xs_f, Ps_f = [], [], [], []
    for t in range(H):
        if t: x = x @ Fm.T; P = Fm @ P @ Fm.T + Q
        xs_p.append(x.copy()); Ps_p.append(P.copy())
        obs = ~miss[t]
        if obs.any():
            S = P[:, 0, 0] + r; K = P[:, :, 0] / S[:, None]
            innov = np.where(obs, img[t] - x[:, 0], 0.0)
            x = x + K * innov[:, None]
            Pn = P - K[:, :, None] * P[:, 0, None, :]
            P = np.where(obs[:, None, None], Pn, P)
        xs_f.append(x.copy()); Ps_f.append(P.copy())
    xm, Pm = xs_f[-1], Ps_f[-1]; mean = np.zeros((H, W)); var = np.zeros((H, W))
    mean[-1], var[-1] = xm[:, 0], Pm[:, 0, 0]
    for t in range(H - 2, -1, -1):
        Pf, Pp = Ps_f[t], Ps_p[t + 1]
        C = Pf @ Fm.T @ np.linalg.inv(Pp)
        xm = xs_f[t] + np.einsum("wij,wj->wi", C, xm - xs_p[t + 1])
        Pm = Pf + C @ (Pm - Pp) @ np.transpose(C, (0, 2, 1))
        mean[t], var[t] = xm[:, 0], Pm[:, 0, 0]
    mean = np.where(miss, mean, img)
    return mean, np.sqrt(np.maximum(var, 1e-12))

def fit_qr(frac, seed=0, n=15):
    sp = L.get_split(); rng = np.random.default_rng(seed); best = None
    chans = [L.channels(L.load(L.IMG_DIR / nm))[0] for nm in rng.choice(sp["train"], n, replace=False)]
    masks = [scar.make_mask(c.shape, [("random_rows", {"fraction": frac})], seed=int(rng.integers(1 << 31))) for c in chans]
    for q in 10.0 ** np.arange(-7, -1.9, 1.0):
        for r in (1e-6, 1e-4):
            mse = np.mean([np.mean((rts(c, m, q, r)[0] - c)[m] ** 2) for c, m in zip(chans, masks)])
            if best is None or mse < best[0]: best = (mse, q, r)
    return best

def main(a):
    t0 = time.time(); mse, q, r = fit_qr(a.frac); print(f"grid on train: q={q:.1e} r={r:.1e} train miss-MSE {mse:.3e}")
    rng = np.random.default_rng(123); sig, err = [], []
    for n in L.get_split()["cal"]:
        for ch in L.channels(L.load(L.IMG_DIR / n)):
            m = scar.make_mask(ch.shape, [("random_rows", {"fraction": a.frac})], seed=int(rng.integers(1 << 31)))
            mu, s = rts(ch, m, q, r); sig.append(s[m]); err.append(np.abs(mu - ch)[m])
    k = L.conformal_scale(sig, err); print(f"conformal scale on cal: {k:.3f}")
    out = Path(a.out); uo = Path(str(out) + "_std"); out.mkdir(parents=True, exist_ok=True); uo.mkdir(parents=True, exist_ok=True)
    scard = Path(a.scar); t1 = time.time(); n = 0
    for row in csv.DictReader(open(scard / "manifest.csv")):
        img = L.load(scard / row["output"]); mk = L.load(scard / row["mask"]); mk = (mk[..., 0] if mk.ndim == 3 else mk) > 127
        mx = 65535.0 if L.load(L.ROOT / row["source"].replace("run12/", "run12/", 1) if (L.ROOT / row["source"]).exists() else L.ROOT.parent / row["source"]).dtype == np.uint16 else 255.0
        chans = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[-1])]
        res = [rts(np.nan_to_num(c.astype(np.float64) / mx), mk, q, r) for c in chans]
        mu = np.stack([m * mx for m, _ in res], -1); sd = np.stack([s * k * mx for _, s in res], -1)
        stem = Path(row["output"]).stem
        np.save(out / f"{stem}.npy", (mu[..., 0] if len(res) == 1 else mu).astype(np.float32))
        np.save(uo / f"{stem}.npy", (sd[..., 0] if len(res) == 1 else sd).astype(np.float32)); n += 1
    print(f"{n} images in {time.time()-t1:.1f}s (fit+cal {t1-t0:.1f}s)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scar"); ap.add_argument("--frac", type=float); ap.add_argument("--out")
    main(ap.parse_args())
