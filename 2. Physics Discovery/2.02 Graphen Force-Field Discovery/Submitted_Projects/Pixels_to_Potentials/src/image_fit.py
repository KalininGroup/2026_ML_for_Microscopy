"""Fit the Si-C bond straight to the pixels: a differentiable image model.

Instead of fitting each atom separately and then averaging (which shrinks the
push, Step 8), we write down one forward model for ALL Si patches at once:

    parameters (projected Si-C length L1, radial push of shells 2-5,
    atom brightness and width, background, per-patch sub-pixel centring)
      -> atom positions around each Si (rotated to that Si's bond direction,
         sites present only where the labels have an atom)
      -> rendered HAADF image
      -> Poisson likelihood of the observed electron counts

and minimise the Poisson negative log-likelihood by gradient descent (Adam, torch).
Error bars come from the curvature of the likelihood (Fisher information) and,
independently, from a bootstrap over movie frames.

Validation (--validate): the same fit on 219 noisy copies of the abTEM multislice
image of the MACE structure (src/abtem_check.py), where the true projected Si-C
length is known (1.591 A).

Usage: python src/image_fit.py <data_dir> <out_dir> [--validate]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)
SCALE = 0.157           # A / px
COUNT = 0.0184          # image units per detected electron (Step 5)
HALF = 22               # patch half-width, px (3.5 A)
A_CC = 1.42


def ideal_shells(rmax=4.4):
    """Ideal graphene sites around a site at the origin, first bond along +u."""
    a1 = np.array([1.5 * A_CC, np.sqrt(3) / 2 * A_CC]); a2 = np.array([1.5 * A_CC, -np.sqrt(3) / 2 * A_CC])
    pts = []
    for i in range(-5, 6):
        for j in range(-5, 6):
            R = i * a1 + j * a2; pts += [R, R + np.array([A_CC, 0.0])]
    pts = np.array(pts); d = np.linalg.norm(pts, axis=1)
    keep = (d > 0.1) & (d < rmax); pts, d = pts[keep], d[keep]
    shell = np.searchsorted(np.array([1.43, 2.47, 2.85, 3.77, 4.27]), d)  # 0..4
    return pts, shell


SITES, SHELL = ideal_shells()


def real_patches(data_dir):
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    P, ctr, phi, occ, frame = [], [], [], [], []
    for t, k in enumerate(sorted(raw)):
        f = raw[k]; rc = f[:, :2]; cls = f[:, 2].astype(int); xy = rc * SCALE
        tree = cKDTree(xy); pairs = tree.query_pairs(1.95, output_type="ndarray")
        coord = np.bincount(pairs.ravel(), minlength=len(xy))
        nb = [[] for _ in xy]
        for a, b in pairs:
            nb[a].append(b); nb[b].append(a)
        for i in np.where((cls == 1) & (coord == 3))[0]:
            if any(cls[j] == 1 for j in nb[i]):
                continue
            r0, c0 = np.round(rc[i]).astype(int)
            if min(r0, c0) < HALF + 2 or max(r0, c0) >= img.shape[1] - HALF - 2:
                continue
            v = rc[nb[i][0]] - rc[i]; ph = np.arctan2(v[0], v[1])      # angle of bond: row vs col
            # site occupancy from labels (shell 1 always present by selection)
            loc = local_to_px(SITES, ph)
            d, _ = tree.query((rc[i] + loc) * SCALE)
            o = (d < 0.7) | (SHELL == 0)
            P.append(img[t, r0 - HALF:r0 + HALF + 1, c0 - HALF:c0 + HALF + 1])
            ctr.append(rc[i] - [r0 - HALF, c0 - HALF]); phi.append(ph); occ.append(o); frame.append(t)
    return (np.array(P), np.array(ctr), np.array(phi), np.array(occ), np.array(frame))


def local_to_px(uv, ph):
    """Local (u along bond, w perpendicular) in A -> (row, col) offsets in px."""
    u, w = uv[:, 0], uv[:, 1]
    return np.c_[u * np.sin(ph) + w * np.cos(ph), u * np.cos(ph) - w * np.sin(ph)] / SCALE


class ImageModel(torch.nn.Module):
    def __init__(self, n, L1=A_CC, push=(0.0, 0.0, 0.0, 0.0)):
        super().__init__()
        self.L1 = torch.nn.Parameter(torch.tensor(L1))
        self.push = torch.nn.Parameter(torch.tensor(push))     # radial shift of shells 2-5, A
        self.logA = torch.nn.Parameter(torch.log(torch.tensor([0.055, 0.23])))   # C, Si peak heights
        self.logS = torch.nn.Parameter(torch.log(torch.tensor([1.9, 2.4])))      # C, Si widths, px
        self.bg = torch.nn.Parameter(torch.tensor(0.08))
        self.off = torch.nn.Parameter(torch.zeros(n, 2))       # per-patch centring, px
        u = torch.tensor(SITES); self.dirs = u / u.norm(dim=1, keepdim=True); self.r0 = u.norm(dim=1)
        self.shell = torch.tensor(SHELL)
        yy, xx = torch.meshgrid(torch.arange(2 * HALF + 1.0), torch.arange(2 * HALF + 1.0), indexing="ij")
        self.yy, self.xx = yy, xx

    def radii(self):
        shift = torch.cat([torch.zeros(1), self.push])[self.shell]
        r = torch.where(self.shell == 0, self.L1, self.r0 + shift)
        return r

    def forward(self, ctr, phi, occ):
        r = self.radii()
        loc = self.dirs * r[:, None]                                  # (S, 2) in A
        s, c = torch.sin(phi)[:, None], torch.cos(phi)[:, None]
        rows = (loc[:, 0] * s + loc[:, 1] * c) / SCALE              # (N, S)
        cols = (loc[:, 0] * c - loc[:, 1] * s) / SCALE
        cen = ctr + self.off
        R = cen[:, 0:1] + rows; C = cen[:, 1:2] + cols
        A = self.logA.exp(); S = self.logS.exp()
        yy, xx = self.yy[None, None], self.xx[None, None]
        g = torch.exp(-((yy - R[..., None, None]) ** 2 + (xx - C[..., None, None]) ** 2) / (2 * S[0] ** 2))
        img = (A[0] * g * occ[..., None, None]).sum(1)
        gs = torch.exp(-((self.yy[None] - cen[:, 0, None, None]) ** 2 + (self.xx[None] - cen[:, 1, None, None]) ** 2)
                       / (2 * S[1] ** 2))
        return self.bg + img + A[1] * gs


def nll(model, X, ctr, phi, occ):
    lam = model(ctr, phi, occ).clamp_min(1e-6) / COUNT
    k = X / COUNT
    return (lam - k * torch.log(lam)).sum() + 0.5 * (model.off ** 2).sum() / 0.5 ** 2   # weak prior: centring within ~0.5 px


def fit(X, ctr, phi, occ, steps=400, start=None, track=False, lr=0.02):
    X, ctr, phi, occ = (torch.as_tensor(a) for a in (X, ctr, phi, occ.astype(float)))
    m = ImageModel(len(X)) if start is None else start
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    path = []
    for it in range(steps):
        opt.zero_grad(); loss = nll(m, X, ctr, phi, occ); loss.backward(); opt.step(); sched.step()
        if track:
            path.append((it, float(loss.detach()), float(m.L1.detach()), *[float(p) for p in m.push.detach()]))
    return m, float(nll(m, X, ctr, phi, occ)), path


def fisher_errors(m, X, ctr, phi, occ):
    """Curvature of the Poisson NLL w.r.t. L1 and the pushes (other parameters at optimum)."""
    X, ctr, phi, occ = (torch.as_tensor(a) for a in (X, ctr, phi, occ.astype(float)))
    theta0 = torch.cat([m.L1.detach()[None], m.push.detach()])

    def f(theta):
        with torch.no_grad():
            pass
        m.L1.data = theta[0]; m.push.data = theta[1:]
        return nll(m, X, ctr, phi, occ)

    # finite-difference Hessian (5x5), robust and cheap
    h = 1e-3; n = len(theta0); H = np.zeros((n, n))
    with torch.no_grad():
        f0 = float(f(theta0.clone()))
        for i in range(n):
            for j in range(i, n):
                def ev(di, dj):
                    t = theta0.clone(); t[i] += di; t[j] += dj; return float(f(t))
                H[i, j] = H[j, i] = (ev(h, h) - ev(h, -h) - ev(-h, h) + ev(-h, -h)) / (4 * h * h)
        f(theta0.clone())
    cov = np.linalg.inv(H)
    return np.sqrt(np.diag(cov)), f0


def abtem_patches(out_dir, n=275, seed=0):
    """Noisy copies of the abTEM image of the MACE structure, scaled to the measured brightness."""
    from ase.io import read
    rng = np.random.default_rng(seed)
    d = np.load(out_dir / "results" / "abtem_image.npz"); im, origin = d["img"], d["origin"]
    atoms = read(out_dir / "results" / "mace_si_graphene_relaxed.xyz")
    sym = np.array(atoms.get_chemical_symbols()); si = int(np.where(sym == "Si")[0][0])
    rel = (atoms.positions[:, :2] - origin) / SCALE
    dist = np.linalg.norm(atoms.positions[:, :2] - atoms.positions[si, :2], axis=1)
    nb = int(np.argsort(np.where(sym == "C", dist, 9e9))[0])
    v = rel[nb] - rel[si]; ph = np.arctan2(v[0], v[1])
    # true projected shell radii, matched to ideal sites by nearest atom
    loc = local_to_px(SITES, ph); tree = cKDTree(rel)
    _, idx = tree.query(rel[si] + loc)
    true_r = np.linalg.norm(atoms.positions[idx, :2] - atoms.positions[si, :2], axis=1)
    truth = dict(L1=float(true_r[SHELL == 0].mean()),
                 push=[float(true_r[SHELL == k].mean() - np.linalg.norm(SITES[SHELL == k], axis=1).mean()) for k in range(1, 5)])
    # brightness: C peak height -> 0.055 above a 0.079 background (Step 5)
    c_peak = np.median([im[tuple(np.round(rel[j]).astype(int))] for j in np.where((sym == "C") & (dist > 2.4) & (dist < 4.5))[0]])
    base = im.min(); img = 0.079 + (im - base) * 0.055 / (c_peak - base)
    sr, sc = np.round(rel[si]).astype(int)
    P, ctr = [], []
    for _ in range(n):
        dr, dc = rng.integers(-3, 4, 2)
        r0, c0 = sr - HALF + dr, sc - HALF + dc
        patch = img[r0:r0 + 2 * HALF + 1, c0:c0 + 2 * HALF + 1]
        P.append(rng.poisson(patch / COUNT) * COUNT); ctr.append(rel[si] - [r0, c0])
    P = np.array(P); ctr = np.array(ctr)
    return P, ctr, np.full(n, ph), np.ones((n, len(SITES)), bool), truth


def validate(out_dir):
    X, ctr, phi, occ, truth = abtem_patches(out_dir)
    # start the fit with the labels' smoothing in mind: centres given to the fit are off by ~0.3 px
    rng = np.random.default_rng(1); ctr_in = ctr + rng.normal(0, 0.3, ctr.shape)
    m, loss, path = fit(X, ctr_in, phi, occ, steps=300, track=True)
    err, _ = fisher_errors(m, X, ctr_in, phi, occ)
    res = dict(truth=truth, fit_L1_A=float(m.L1), fit_L1_err_A=float(err[0]),
               fit_push_A=[float(p) for p in m.push], fit_push_err_A=err[1:].tolist(),
               bias_L1_A=float(m.L1) - truth["L1"],
               width_px_C_Si=[float(s) for s in m.logS.exp()])
    print(json.dumps(res, indent=2))
    (out_dir / "results" / "image_fit_validation.json").write_text(json.dumps(res, indent=2))
    np.save(out_dir / "results" / "image_fit_validation_path.npy", np.array(path))


def bootstrap(data_dir, out_dir, n_boot=10, steps=80, seed=0):
    """Resample movie frames with replacement and refit, warm-started from the full fit."""
    X, ctr, phi, occ, frame = real_patches(data_dir)
    full = ImageModel(len(X)); full.load_state_dict(torch.load(out_dir / "results" / "image_fit_model.pt"))
    rng = np.random.default_rng(seed); frames = np.unique(frame); out = []
    for b in range(n_boot):
        pick = rng.choice(frames, len(frames)); idx = np.concatenate([np.where(frame == f)[0] for f in pick])
        m = ImageModel(len(idx))
        with torch.no_grad():
            for name in ("L1", "push", "logA", "logS", "bg"):
                getattr(m, name).copy_(getattr(full, name))
            m.off.copy_(full.off[torch.as_tensor(idx)])
        m, _, _ = fit(X[idx], ctr[idx], phi[idx], occ[idx], steps=steps, start=m, lr=0.005)
        out.append([float(m.L1), *[float(p) for p in m.push]]); print(b, np.round(out[-1], 4), flush=True)
    out = np.array(out)
    res = dict(n_boot=n_boot, L1_sd_A=float(out[:, 0].std(ddof=1)), push_sd_A=out[:, 1:].std(0, ddof=1).tolist(),
               samples=out.tolist())
    (out_dir / "results" / "image_fit_bootstrap.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2))


def main(data_dir, out_dir):
    t0 = time.time()
    X, ctr, phi, occ, frame = real_patches(data_dir)
    print(f"{len(X)} Si patches, {occ.sum(1).mean():.1f} occupied sites each ({time.time() - t0:.0f}s)")
    m, loss, path = fit(X, ctr, phi, occ, steps=300, track=True)
    err, _ = fisher_errors(m, X, ctr, phi, occ)
    res = dict(n_patches=int(len(X)), L1_A=float(m.L1), L1_err_fisher_A=float(err[0]),
               push_shells_2_5_A=[float(p) for p in m.push], push_err_fisher_A=err[1:].tolist(),
               width_px_C_Si=[float(s) for s in m.logS.exp()], height_C_Si=[float(a) for a in m.logA.exp()],
               bg=float(m.bg), offset_rms_px=float(m.off.detach().norm(dim=1).pow(2).mean().sqrt()),
               final_nll=loss, seconds=time.time() - t0)
    print(json.dumps(res, indent=2))
    (out_dir / "results" / "image_fit.json").write_text(json.dumps(res, indent=2))
    np.save(out_dir / "results" / "image_fit_path.npy", np.array(path))
    torch.save(m.state_dict(), out_dir / "results" / "image_fit_model.pt")


if __name__ == "__main__":
    if "--validate" in sys.argv:
        validate(Path(sys.argv[2]))
    elif "--bootstrap" in sys.argv:
        bootstrap(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
