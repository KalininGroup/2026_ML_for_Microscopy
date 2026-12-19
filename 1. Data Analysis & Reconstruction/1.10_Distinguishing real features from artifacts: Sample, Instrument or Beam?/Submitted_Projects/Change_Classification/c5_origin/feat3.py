"""C5 features v3: refined registration, change profile, detector-defect maps in detector coordinates."""
import csv, pickle
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

D = Path("tem-view-hackathon-2026/challenges/05-sample-instrument-beam/data")


def fshift(a, dx, dy):
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def refine(ref, img, p0, crop, sig=1.0):
    """find shift p (dx,dy) such that fshift(img, -p) ~ ref ; p0 = logged shift of img relative to ref."""
    A = gaussian_filter(ref, sig)
    B = gaussian_filter(img, sig)
    c = lambda p: ncc(A[crop:-crop, crop:-crop], fshift(B, -p[0], -p[1])[crop:-crop, crop:-crop])
    best = (c(p0), np.array(p0, float))
    for step, rng in ((0.5, 3), (0.1, 5), (0.02, 5)):
        centre = best[1].copy()
        for i in range(-rng, rng + 1):
            for j in range(-rng, rng + 1):
                p = centre + step * np.array([i, j])
                v = c(p)
                if v > best[0]:
                    best = (v, p)
    return best[1], best[0]


def feats(frames, stage_nm, pixA):
    f = frames.astype(float)
    n = len(f)
    N = f[0].size
    px = stage_nm * 10 / pixA  # logged shifts (dx,dy) in px
    px = px - px[0]
    out = {}
    m = f.mean((1, 2))
    out["mean_z"] = float(np.abs(m - m[0]).max() / (np.sqrt(m[0] / N) + 1e-9))
    out["mean_step"] = [float((m[k + 1] - m[k]) / (np.sqrt(m[k] / N) + 1e-9)) for k in range(n - 1)]
    crop = min(int(np.ceil(np.abs(px).max())) + 4, 30)
    # refined shifts, relative to first frame (pairwise to frame 0 using fraction of log as start)
    sh = [np.zeros(2)]
    cc = [1.0]
    for k in range(1, n):
        # reference = frame 0 ; note a frame at stage shift p appears shifted: try both signs of convention
        best = None
        for sgn in (1, -1):
            p, v = refine(f[0], f[k], sgn * px[k], crop)
            if best is None or v > best[0]:
                best = (v, p, sgn)
        sh.append(best[1]); cc.append(best[0])
        out.setdefault("sgn", []).append(best[2])
    sh = np.array(sh)
    out["resid"] = [float(np.hypot(*(sh[k] - out["sgn"][k - 1] * px[k]))) for k in range(1, n)]
    out["ncc0"] = cc[1:]
    reg = np.stack([fshift(f[k], -sh[k][0], -sh[k][1]) for k in range(n)])
    r = reg[:, crop:-crop, crop:-crop]
    mu = r.mean((1, 2))
    prof, st = [], []
    for k in range(1, n):
        d = gaussian_filter(r[0] / mu[0] - r[k] / mu[k], 2.0)
        noise = (r[0] / mu[0] ** 2 + r[k] / mu[k] ** 2).mean() / (4 * np.pi * 2.0 ** 2)
        prof.append(float(d.var() / noise))
    for k in range(n - 1):
        d = gaussian_filter(r[k] / mu[k] - r[k + 1] / mu[k + 1], 2.0)
        noise = (r[k] / mu[k] ** 2 + r[k + 1] / mu[k + 1] ** 2).mean() / (4 * np.pi * 2.0 ** 2)
        st.append(float(d.var() / noise))
    out["prof"] = prof
    out["step"] = st
    # defect maps in detector coords: residual of each raw frame vs specimen estimate (median of registered frames)
    S = np.median(reg, axis=0)
    R = []
    for k in range(n):
        Sk = fshift(S, sh[k][0], sh[k][1])
        R.append((f[k] - Sk * (m[k] / S.mean())) / np.sqrt(np.maximum(Sk, 1.0)))
    R = np.stack(R)
    b = 12
    Rm = R[:, b:-b, b:-b]
    pm = Rm.mean(0) * np.sqrt(n)  # persistent excess, ~N(0,1)
    out["hot_z"] = float(np.abs(pm).max())
    out["hot_n"] = int((pm > 5).sum())
    cm = Rm.mean(1).mean(0) * np.sqrt(n * Rm.shape[1])
    rm = Rm.mean(2).mean(0) * np.sqrt(n * Rm.shape[2])
    out["col_z"] = float(np.abs(cm).max())
    out["row_z"] = float(np.abs(rm).max())
    return out


if __name__ == "__main__":
    cases = {r["case"]: r for r in csv.DictReader(open(D / "cases.csv"))}
    res = {}
    for c, r in cases.items():
        d = np.load(D / r["file"])
        res[c] = feats(d["frames"], d["stage_nm"], float(r["pixel_A"]))
    pickle.dump(res, open("c5_origin/feat3.pkl", "wb"))
    lab = {r["case"]: r["origin"] for r in csv.DictReader(open(D / "dev_labels.csv"))}
    for c in lab:
        x = res[c]
        print(c, cases[c]["specimen"], lab[c][:4], "mz%.1f" % x["mean_z"], "resid", np.round(x["resid"], 2), "ncc", np.round(x["ncc0"], 2),
              "prof", np.round(x["prof"], 1), "step", np.round(x["step"], 1), "hot %.1f/%d col %.1f row %.1f" % (x["hot_z"], x["hot_n"], x["col_z"], x["row_z"]))
