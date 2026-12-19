"""Per-instance joint multi-peak fit around each Si: Si and all C within RFREE of it get free positions, fitted together
on the raw frame (Gaussian peaks, shared widths per species, shared C amplitude, free Si amplitude, background).
Fitting overlapping peaks jointly removes the finder (centroid) bias near the bright Si.
  python multipeak.py synth   -> recovery test on rendered MACE 2-, 3-, 4-fold Si (Airy x Gauss probe, noise as data)
  python multipeak.py data    -> multipeak.json: projected Si-C per instance, by finder coordination (2, 3, 4)"""
import sys, json, numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from common import load, PX

NAMES = ["Si_edge2", "Si_sub3", "Si_DV4"]
RB, RFREE, RFIT, RCTX = 2.15, 2.0, 3.0, 4.2  # Å: bond cutoff, free-position radius, fit disc, context atoms


def model(q, n_si, xy_fixed, YY, XX):
    """q = [b, A_si, A_c, s_si, s_c, (x, y) * free atoms]; first n_si free atoms are Si. Pixel units."""
    b, Asi, Ac, ssi, sc = q[:5]; P = q[5:].reshape(-1, 2); img = np.full(YY.shape, b)
    for i, (y, x) in enumerate(P):
        A, s = (Asi, ssi) if i < n_si else (Ac, sc)
        img += A * np.exp(-((YY - y) ** 2 + (XX - x) ** 2) / (2 * s * s))
    for y, x in xy_fixed:
        img += Ac * np.exp(-((YY - y) ** 2 + (XX - x) ** 2) / (2 * sc * sc))
    return img


def fit_instance(img, rc_all, cl, k):
    """img: frame; rc_all: (N,2) pixel row/col; k: Si index. Returns refined (row, col) of Si and its first shell."""
    d = np.hypot(*(rc_all - rc_all[k]).T) * PX
    free = [k] + [i for i in np.argsort(d) if 0 < d[i] < RFREE]
    fixed = [i for i in np.where((d >= RFREE) & (d < RCTX))[0]]
    h = int(np.ceil(RCTX / PX)); r0, c0 = np.round(rc_all[k]).astype(int)
    if min(r0, c0) < h or max(r0, c0) >= img.shape[0] - h: return None
    yy, xx = np.mgrid[r0 - h:r0 + h + 1, c0 - h:c0 + h + 1].astype(float)
    m = np.hypot(yy - rc_all[k][0], xx - rc_all[k][1]) * PX < RFIT
    data = img[r0 - h:r0 + h + 1, c0 - h:c0 + h + 1]
    n_si = 1 + sum(cl[i] == 1 for i in free[1:]); free = [k] + [i for i in free[1:] if cl[i] == 1] + [i for i in free[1:] if cl[i] == 0]
    P0 = rc_all[free].ravel(); fx = rc_all[fixed]
    q0 = np.r_[np.percentile(data, 5), data.max(), 0.08, 0.35 / PX, 0.45 / PX, P0]
    lb = np.r_[-0.5, 0, 0, 0.12 / PX, 0.2 / PX, P0 - 0.6 / PX]; ub = np.r_[1, 3, 1, 0.8 / PX, 0.9 / PX, P0 + 0.6 / PX]
    res = lambda q: (model(q, n_si, fx, yy, xx) - data)[m]
    r = least_squares(res, q0, bounds=(lb, ub), x_scale=np.r_[0.02, 0.1, 0.02, 0.2, 0.2, np.full(len(P0), 0.3)])
    P = r.x[5:].reshape(-1, 2)
    return dict(P=P, free=free, n_si=n_si, rms=float(np.sqrt(np.mean(r.fun ** 2))), q=r.x[:5])


def si_c(fr, cl_free, n_si):
    """Projected distances (Å) Si -> C neighbours within RB among the refined atoms."""
    P = fr["P"]; d = np.hypot(*(P[n_si:] - P[0]).T) * PX
    return d[d < RB]


# ---------- synthetic recovery test ----------
def synth(n_rep=20, noise=None, seed=0):
    from ase.io import read
    from imgmodel import psf_profile
    rng = np.random.default_rng(seed); S, F = load()
    noise = noise or 0.053
    rp, prof_si = psf_profile(0.30); _, prof_c = psf_profile(0.35)
    out = {}
    for name in NAMES:
        a = read(f"models/coord/{name}.extxyz") if "buckled" in name else read(f"models/{name}.extxyz")
        sym = np.array(a.get_chemical_symbols()); k = int(np.where(sym == "Si")[0][0])
        L = a.cell.diagonal()[:2]; dv = (a.positions[:, :2] - a.positions[k, :2] + L / 2) % L - L / 2
        sel = np.hypot(*dv.T) < 7.0; dv = dv[sel]; cls = (sym[sel] == "Si").astype(int); kk = int(np.argmin(np.hypot(*dv.T)))
        truth = np.sort(np.hypot(*dv.T))[1:][np.sort(np.hypot(*dv.T))[1:] < RB].mean()
        res = []
        for rep in range(n_rep):
            ang = rng.uniform(0, 2 * np.pi); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            c = np.array([30.0, 30.0]) + rng.uniform(-0.5, 0.5, 2)  # pixel centre
            rc = c + (dv @ R.T)[:, ::-1] / PX
            n = 61; yy, xx = np.mgrid[0:n, 0:n].astype(float); img = np.full((n, n), 0.04)
            for (y, x), s in zip(rc, cls):
                rr = np.hypot(yy - y, xx - x) * PX
                img += (0.25 * np.interp(rr, rp, prof_si, right=0) if s else 0.06 * np.interp(rr, rp, prof_c, right=0))
            img += rng.normal(0, noise, img.shape)
            # finder-like start: noise 0.08 Å, first-shell C pulled 0.05 Å toward Si
            st = rc + rng.normal(0, 0.08 / PX, rc.shape)
            dd = np.hypot(*(rc - rc[kk]).T) * PX; sh = (dd > 0) & (dd < RB)
            st[sh] -= 0.05 / PX * (rc[sh] - rc[kk]) / (dd[sh, None] / PX)
            fr = fit_instance(img, st, cls, kk)
            if fr is None: continue
            res.append(si_c(fr, None, fr["n_si"]).mean())
        res = np.array(res); out[name] = dict(truth=float(truth), mean=float(res.mean()), sd=float(res.std()), n=len(res))
        print(f"{name:15s} truth {truth:.3f}  fit {res.mean():.3f} ± {res.std():.3f}  bias {res.mean()-truth:+.3f} Å", flush=True)
    return out


def data(frames=range(50)):
    S, F = load(); rows = []
    for t in frames:
        rc = F[t][:, :2].astype(float); cl = F[t][:, 2].astype(int); tr = cKDTree(rc * PX)
        for k in np.where(cl == 1)[0]:
            nb = [n for n in tr.query_ball_point(rc[k] * PX, RB) if n != k]
            if not nb or any(cl[n] == 1 for n in nb): continue
            cn0 = len(nb)
            if cn0 not in (2, 3, 4): continue
            fr = fit_instance(S[t], rc, cl, k)
            if fr is None: continue
            d = si_c(fr, None, fr["n_si"])
            d0 = np.hypot(*(rc[nb] - rc[k]).T) * PX
            rows.append(dict(t=t, k=int(k), cn_finder=cn0, cn_fit=int(len(d)), d_fit=d.round(3).tolist(), d_finder=d0.round(3).tolist(),
                             rms=fr["rms"], A_si=float(fr["q"][1]), A_c=float(fr["q"][2]), s_si=float(fr["q"][3] * PX), s_c=float(fr["q"][4] * PX)))
        print("frame", t, len(rows), flush=True)
    json.dump(rows, open("multipeak.json", "w"))
    summarize(rows)


def summarize(rows=None):
    rows = rows or json.load(open("multipeak.json")); rng = np.random.default_rng(0); out = {}
    for cn in (2, 3, 4):
        R = [r for r in rows if r["cn_finder"] == cn and r["cn_fit"] == cn]
        if not R: continue
        per = np.array([np.mean(r["d_fit"]) for r in R]); per0 = np.array([np.mean(r["d_finder"]) for r in R]); fr = np.array([r["t"] for r in R])
        # block bootstrap over frames (blocks of 5): the same Si repeats in neighbouring frames
        blocks = [np.where(fr // 5 == b)[0] for b in range(10)]; blocks = [b for b in blocks if len(b)]
        bs = [np.median(per[np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])]) for _ in range(1000)]
        out[cn] = dict(n=len(R), median_fit=float(np.median(per)), lo=float(np.percentile(bs, 16)), hi=float(np.percentile(bs, 84)),
                       median_finder=float(np.median(per0)), iqr_fit=np.percentile(per, [25, 75]).round(3).tolist())
        print(f"CN {cn}: n {len(R)}  projected Si-C fit {np.median(per):.3f} [{out[cn]['lo']:.3f}, {out[cn]['hi']:.3f}]  finder {np.median(per0):.3f}  IQR {out[cn]['iqr_fit']}")
    json.dump(out, open("multipeak_summary.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    {"synth": synth, "data": data, "summary": summarize}[sys.argv[1]]()
