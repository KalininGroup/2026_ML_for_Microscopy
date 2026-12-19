"""Our own atom finder: a small U-Net trained only on synthetic images.

Training images (generated on the fly, 128 x 128 px at 0.157 A/px):
  graphene lattice at a random angle, ~1% Si plus extra Si along hole edges,
  0.05 A position jitter, random holes (vacuum) and amorphous contamination
  patches (no atoms), atoms drawn with the measured, abTEM-validated shapes
  (+-15% brightness, +-10% width), noise at the measured gain.
Targets: two heat maps (C, Si) with a small Gaussian at every atom.

Inference: peaks in the heat maps -> sub-pixel atom positions and C/Si class.
Outputs:
  results/atom_finder_cnn.pt, results/atom_finder.json (synthetic test scores),
  results/atom_finder_coords.npy (our coordinates for every real frame, same
  format as the provided file: row, col, class).

v2 (--amorphous): contamination patches are drawn as random, unlabelled atom-sized
grains (amorphous carbon), because v1 called real contamination grains atoms.
Outputs then carry the suffix _v2.

Usage: python src/atom_finder.py <data_dir> <out_dir> [--epochs N] [--amorphous]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

torch.set_num_threads(4)
SCALE = 0.157
A_PX = 1.42 / SCALE
AMP = {0: 0.055, 1: 0.23}
SIG = {0: 1.877, 1: 2.385}
BG, VAC = 0.079, 0.03
GAIN = 0.025
N = 128
T_SIG = 1.2              # px, target peak width
AMORPHOUS = False        # v2: contamination drawn as random (amorphous) atoms with no target


def lattice(rng, n=N):
    th = rng.uniform(0, 2 * np.pi)
    a1 = A_PX * np.array([1.5, np.sqrt(3) / 2]); a2 = A_PX * np.array([1.5, -np.sqrt(3) / 2])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    k = int(n / A_PX) + 4; pts = []
    for i in range(-k, k):
        for j in range(-k, k):
            p = i * a1 + j * a2; pts += [p, p + np.array([A_PX, 0.0])]
    pts = np.array(pts) @ R.T + rng.uniform(0, n, 2)
    keep = np.all((pts > -3) & (pts < n + 3), axis=1)
    return pts[keep]


def blobs(rng, n_blobs, rmin, rmax, n=N):
    yy, xx = np.mgrid[:n, :n]; m = np.zeros((n, n), bool)
    for _ in range(n_blobs):
        c = rng.uniform(0, n, 2); r = rng.uniform(rmin, rmax); e = rng.uniform(0.6, 1.4); t = rng.uniform(0, np.pi)
        dy, dx = yy - c[0], xx - c[1]
        u = dy * np.cos(t) + dx * np.sin(t); v = -dy * np.sin(t) + dx * np.cos(t)
        m |= (u / r) ** 2 + (v / (r * e)) ** 2 < 1
    return m


def stamp(img, pos, amp, sig):
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    for (r, c), a, s in zip(pos, amp, sig):
        r0, c0 = int(round(r)), int(round(c)); h = int(4 * s) + 1
        rs, re = max(r0 - h, 0), min(r0 + h + 1, img.shape[0]); cs, ce = max(c0 - h, 0), min(c0 + h + 1, img.shape[1])
        if rs >= re or cs >= ce:
            continue
        img[rs:re, cs:ce] += a * np.exp(-((yy[rs:re, cs:ce] - r) ** 2 + (xx[rs:re, cs:ce] - c) ** 2) / (2 * s ** 2))


def synth(rng):
    pts = lattice(rng)
    hole = blobs(rng, rng.integers(0, 3), 8, 35); cont = blobs(rng, rng.integers(0, 3), 8, 30) & ~hole
    ij = np.clip(np.round(pts).astype(int), 0, N - 1)
    keep = ~hole[ij[:, 0], ij[:, 1]] & ~cont[ij[:, 0], ij[:, 1]]
    pts = pts[keep]
    # coordination -> extra Si at edges
    pairs = cKDTree(pts).query_pairs(A_PX * 1.25, output_type="ndarray")
    coord = np.bincount(pairs.ravel(), minlength=len(pts))
    cls = (rng.random(len(pts)) < np.where(coord < 3, 0.06, 0.01)).astype(int)
    pts = pts + rng.normal(0, 0.05 / SCALE, pts.shape)
    fa, fs = rng.uniform(0.85, 1.15), rng.uniform(0.9, 1.1)
    img = np.full((N, N), BG)
    img[hole] = VAC
    img = gaussian_filter(img, 2.0)
    tex = gaussian_filter(rng.normal(0, 1, (N, N)), 2.5); tex = (tex - tex.min()) / (tex.max() - tex.min())
    img += gaussian_filter(cont.astype(float), 2.0) * rng.uniform(0.08, 0.35) * (0.4 + tex)
    if AMORPHOUS and cont.any():
        # amorphous carbon: random atom-sized grains at 0.7-1.6x graphene density, not labelled
        n_am = rng.poisson(cont.sum() * rng.uniform(0.7, 1.6) / (1.299 * A_PX ** 2))
        cand = np.argwhere(cont)[rng.integers(0, cont.sum(), n_am)] + rng.uniform(-0.5, 0.5, (n_am, 2))
        stamp(img, cand, AMP[0] * fa * rng.uniform(0.5, 1.3, n_am), SIG[0] * fs * rng.uniform(0.9, 1.3, n_am))
    stamp(img, pts, [AMP[c] * fa for c in cls], [SIG[c] * fs for c in cls])
    noisy = rng.poisson(np.clip(img, 0, None) / GAIN) * GAIN
    tgt = np.zeros((2, N, N))
    for c in (0, 1):
        stamp(tgt[c], pts[cls == c], np.ones((cls == c).sum()), np.full((cls == c).sum(), T_SIG))
    inside = np.all((pts >= 0) & (pts < N), axis=1)
    return noisy.astype(np.float32), np.clip(tgt, 0, 1).astype(np.float32), pts[inside], cls[inside]


def norm(x):
    return (x - 0.08) / 0.06


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())
        self.e1, self.e2, self.e3 = blk(1, 16), blk(16, 32), blk(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.u2, self.d2 = nn.ConvTranspose2d(64, 32, 2, 2), blk(64, 32)
        self.u1, self.d1 = nn.ConvTranspose2d(32, 16, 2, 2), blk(32, 16)
        self.out = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1)); d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return torch.sigmoid(self.out(d1))


def peaks(hm, thr=0.3):
    """Atom positions from the two heat maps: local maxima, 3x3 centroid, class by channel."""
    out = []
    both = hm.max(0); cls_map = hm.argmax(0)
    mx = maximum_filter(both, size=5)
    rr, cc = np.where((both == mx) & (both > thr))
    for r, c in zip(rr, cc):
        r0, r1, c0, c1 = max(r - 1, 0), min(r + 2, both.shape[0]), max(c - 1, 0), min(c + 2, both.shape[1])
        w = both[r0:r1, c0:c1]; yy, xx = np.mgrid[r0:r1, c0:c1]
        out.append((float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum()), int(cls_map[r, c])))
    return np.array(out).reshape(-1, 3)


def predict(net, img):
    with torch.no_grad():
        return net(torch.tensor(norm(img))[None, None]).numpy()[0]


def score(found, pts, cls, tol=0.5 / SCALE):
    if len(found) == 0:
        return dict(recall=0.0, precision=0.0)
    d, j = cKDTree(found[:, :2]).query(pts)
    hit = d < tol
    d2, _ = cKDTree(pts).query(found[:, :2])
    prec = float((d2 < tol).mean())
    si_ok = float((found[j[hit & (cls == 1)], 2] == 1).mean()) if (hit & (cls == 1)).any() else np.nan
    c_ok = float((found[j[hit & (cls == 0)], 2] == 0).mean())
    err = (found[j[hit], :2] - pts[hit]) * SCALE
    return dict(recall=float(hit.mean()), precision=prec, si_correct=si_ok, c_correct=c_ok,
                pos_rmse_A=float(np.sqrt((err ** 2).sum(1).mean())), n=int(len(pts)))


def main(data_dir, out_dir, epochs=12, per_epoch=1200):
    t0 = time.time(); rng = np.random.default_rng(0); torch.manual_seed(0)
    net = UNet(); opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train(); tot = 0.0
        for b in range(per_epoch // 16):
            batch = [synth(rng) for _ in range(16)]
            x = torch.tensor(norm(np.stack([s[0] for s in batch])))[:, None]
            y = torch.tensor(np.stack([s[1] for s in batch]))
            p = net(x); w = 1 + 20 * y
            loss = (w * (p - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        print(f"epoch {ep}: loss {tot / (per_epoch // 16):.4f} ({time.time() - t0:.0f}s)", flush=True)
    net.eval()
    sfx = "_v2" if AMORPHOUS else ""
    torch.save(net.state_dict(), out_dir / "results" / f"atom_finder_cnn{sfx}.pt")
    # synthetic test set
    trng = np.random.default_rng(999); sc = []
    for _ in range(100):
        img, _, pts, cls = synth(trng)
        sc.append(score(peaks(predict(net, img)), pts, cls))
    test = {k: float(np.nanmean([s[k] for s in sc])) for k in sc[0]}
    print("synthetic test:", json.dumps(test))
    # real movie
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    ours = {}
    match = []
    for t, k in enumerate(sorted(raw)):
        f = peaks(predict(net, img[t].astype(np.float32)))
        ours[k] = f
        prov = raw[k]
        d, _ = cKDTree(f[:, :2]).query(prov[:, :2]); d2, _ = cKDTree(prov[:, :2]).query(f[:, :2])
        match.append((len(prov), len(f), float((d < 0.5 / SCALE).mean()), float((d2 >= 0.5 / SCALE).sum())))
    match = np.array(match)
    np.save(out_dir / "results" / f"atom_finder_coords{sfx}.npy", ours, allow_pickle=True)
    res = dict(version="v2 (amorphous contamination)" if AMORPHOUS else "v1", epochs=epochs, images_per_epoch=per_epoch, train_seconds=time.time() - t0, synthetic_test=test,
               real=dict(provided_per_frame=float(match[:, 0].mean()), ours_per_frame=float(match[:, 1].mean()),
                         provided_found_by_ours=float(match[:, 2].mean()),
                         ours_not_in_provided_per_frame=float(match[:, 3].mean())))
    (out_dir / "results" / f"atom_finder{sfx}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    AMORPHOUS = "--amorphous" in sys.argv
    ep = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 12
    main(Path(sys.argv[1]), Path(sys.argv[2]), epochs=ep)
