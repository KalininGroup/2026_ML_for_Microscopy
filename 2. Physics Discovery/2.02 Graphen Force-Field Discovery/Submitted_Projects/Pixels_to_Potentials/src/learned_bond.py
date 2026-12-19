"""Learned image-to-bond model: a small CNN reads the Si-C bond length from raw pixels.

Training data are synthetic HAADF patches centred on a substitutional Si, rendered with the
measured atom image shapes and Poisson noise (as in synthetic.py) from structures with a
known projected Si-C length L1 in 1.40-1.80 A. The push field around Si is the MACE field
scaled to L1. Augmentation covers what differs between real frames: lattice rotation,
sub-pixel offset of the centre, brightness and width of the atoms (+-20%, +-10%), random
extra position scatter (0-0.08 A) and missing atoms beyond the first ring (holes).

The network never sees the real data during training. It is tested on held-out synthetic
patches and then applied to every three-coordinated Si in the real movie, giving an estimate
of the Si-C length that does not depend on any atom-finding step (provided or our fits).

Usage: python learned_bond.py <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from synthetic import mace_field, AMP, SIG, BG, COUNT, SCALE  # noqa: E402
from mace_ref import graphene_sheet  # noqa: E402

HALF = 24                      # patch is 49 x 49 px (7.7 A wide)
N_TRAIN, N_VAL, N_TEST = 40000, 4000, 4000
L_LO, L_HI = 1.40, 1.80
RNG = np.random.default_rng(21)
torch.manual_seed(0)
torch.set_num_threads(4)


def local_lattice(rel0, disp):
    """Ideal neighbourhood of an A-site Si (radius 8 A) and the unit MACE push field on it."""
    xy0 = graphene_sheet(6, 10, a_cc=1.42).positions[:, :2]
    c = np.argmin(np.linalg.norm(xy0 - xy0.mean(0), axis=1))
    rel = xy0 - xy0[c]
    rel = rel[np.linalg.norm(rel, axis=1) < 8.0]
    dd = np.linalg.norm(rel[:, None] - rel0[None], axis=2)
    j = dd.argmin(1)
    ok = dd[np.arange(len(rel)), j] < 0.2
    u = np.where(ok[:, None], disp[j], 0.0)
    if ok.sum() < 0.8 * len(rel):        # other sublattice: use the inverted field
        dd = np.linalg.norm(rel[:, None] + rel0[None], axis=2)
        j = dd.argmin(1)
        ok = dd[np.arange(len(rel)), j] < 0.2
        u = np.where(ok[:, None], -disp[j], 0.0)
    r = np.linalg.norm(rel, axis=1)
    centre = int(np.argmin(r))
    first = (r > 1.2) & (r < 1.6)
    u1 = float(np.mean(np.sum(u[first] * rel[first], 1) / r[first]))   # MACE first-shell push
    return rel, u / u1, centre, first


_yy, _xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1].astype(float)


def render_patch(rel, unit_u, centre, first, L1, rng):
    pos = rel + unit_u * (L1 - 1.42)
    # exact first-shell length (the scaled field is radial at shell 1 to good accuracy)
    pos[first] = rel[first] / np.linalg.norm(rel[first], axis=1)[:, None] * L1
    pos += rng.normal(0, rng.uniform(0, 0.08), pos.shape) * (np.arange(len(pos)) != centre)[:, None]
    keep = np.ones(len(pos), bool)
    if rng.random() < 0.6:                                   # a hole beyond the first ring
        hc = rng.normal(size=2); hc *= rng.uniform(3.0, 6.0) / np.linalg.norm(hc)
        keep &= np.linalg.norm(rel - hc, axis=1) > rng.uniform(1.5, 3.5)
        keep[first] = True; keep[centre] = True
    th = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    p = (pos[keep] - pos[centre]) @ R.T / SCALE + rng.uniform(-1, 1, 2)
    is_si = np.zeros(len(pos), bool); is_si[centre] = True; is_si = is_si[keep]
    ac, asi = AMP[0] * rng.uniform(0.8, 1.2), AMP[1] * rng.uniform(0.8, 1.2)
    sc, ssi = SIG[0] * rng.uniform(0.9, 1.1), SIG[1] * rng.uniform(0.9, 1.1)
    img = np.full_like(_xx, BG * rng.uniform(0.9, 1.1))
    for (x, y), s in zip(p, is_si):
        a, w = (asi, ssi) if s else (ac, sc)
        img += a * np.exp(-((_xx - x) ** 2 + (_yy - y) ** 2) / (2 * w ** 2))
    return rng.poisson(img / COUNT) * COUNT


def make_set(n, lat, rng):
    L = rng.uniform(L_LO, L_HI, n)
    X = np.stack([render_patch(*lat, l, rng) for l in L]).astype(np.float32)
    return X, L.astype(np.float32)


def normalise(X):
    m = X.mean(axis=(1, 2), keepdims=True); s = X.std(axis=(1, 2), keepdims=True) + 1e-6
    return ((X - m) / s)[:, None]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
            nn.Flatten(), nn.Linear(64 * 16, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.f(x).squeeze(1)


def real_patches(data_dir):
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    X, frame, nedge = [], [], []
    for t, k in enumerate(sorted(raw)):
        f = raw[k]; rc = f[:, :2]; cls = f[:, 2].astype(int); xy = rc * SCALE
        tree = cKDTree(xy); pairs = tree.query_pairs(1.95, output_type="ndarray")
        coord = np.bincount(pairs.ravel(), minlength=len(xy))
        nb = [[] for _ in xy]
        for a, b in pairs:
            nb[a].append(b); nb[b].append(a)
        for i in np.where((cls == 1) & (coord == 3))[0]:
            r0, c0 = np.round(rc[i]).astype(int)
            if r0 < HALF or c0 < HALF or r0 >= 512 - HALF or c0 >= 512 - HALF:
                continue
            if any(cls[j] == 1 or coord[j] > 3 for j in nb[i]):
                continue
            X.append(img[t, r0 - HALF:r0 + HALF + 1, c0 - HALF:c0 + HALF + 1])
            frame.append(t); nedge.append(sum(coord[j] < 3 for j in nb[i]))
    return np.array(X, np.float32), np.array(frame), np.array(nedge)


def train(lat, lo, hi, seed, n_epochs=25, n_train=N_TRAIN, verbose=True):
    """Train one network on synthetic patches with Si-C uniform in [lo, hi]."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    def mk(n):
        L = rng.uniform(lo, hi, n)
        return np.stack([render_patch(*lat, l, rng) for l in L]).astype(np.float32), L.astype(np.float32)
    Xtr, ytr = mk(n_train); Xva, yva = mk(N_VAL); Xte, yte = mk(N_TEST)
    tr, va, te = (torch.tensor(normalise(X)) for X in (Xtr, Xva, Xte))
    mu, sd = (lo + hi) / 2, (hi - lo) / np.sqrt(12)
    ytr_t, yva_t = torch.tensor((ytr - mu) / sd), torch.tensor((yva - mu) / sd)
    net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_epochs)
    best, best_state, hist = 1e9, None, []
    for ep in range(n_epochs):
        net.train(); perm = torch.randperm(len(tr))
        for b in range(0, len(tr), 256):
            idx = perm[b:b + 256]
            loss = ((net(tr[idx]) - ytr_t[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); net.eval()
        with torch.no_grad():
            v = float(((net(va) - yva_t) ** 2).mean().sqrt()) * sd
        hist.append(v)
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
        if verbose:
            print(f"[{lo:.2f}-{hi:.2f} seed {seed}] epoch {ep}: val RMSE {v:.4f} A", flush=True)
    net.load_state_dict(best_state); net.eval()
    predict = lambda X: net(torch.tensor(normalise(X))).detach().numpy() * sd + mu
    return net, best_state, predict, (Xte, yte, predict(Xte)), hist


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    rel0, disp = mace_field(out_dir)
    lat = local_lattice(rel0, disp)
    Xtr, ytr = make_set(N_TRAIN, lat, RNG)
    Xva, yva = make_set(N_VAL, lat, RNG)
    Xte, yte = make_set(N_TEST, lat, RNG)
    tr, va, te = (torch.tensor(normalise(X)) for X in (Xtr, Xva, Xte))
    mu, sd = 1.6, 0.12
    ytr_t, yva_t = torch.tensor((ytr - mu) / sd), torch.tensor((yva - mu) / sd)

    net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 25)
    best, best_state, hist = 1e9, None, []
    for ep in range(25):
        net.train(); perm = torch.randperm(len(tr))
        for b in range(0, len(tr), 256):
            idx = perm[b:b + 256]
            loss = ((net(tr[idx]) - ytr_t[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); net.eval()
        with torch.no_grad():
            v = float(((net(va) - yva_t) ** 2).mean().sqrt()) * sd
        hist.append(v)
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
        print(f"epoch {ep}: val RMSE {v:.4f} A", flush=True)
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        pte = net(te).numpy() * sd + mu
    torch.save(best_state, out_dir / "results" / "learned_bond_cnn.pt")

    # bias in the middle of the range (edges of the training range are pulled inwards)
    mid = (yte > 1.45) & (yte < 1.75)
    res = dict(n_train=N_TRAIN, n_test=N_TEST, train_range_A=[L_LO, L_HI], val_rmse_history_A=hist,
               test_rmse_A=float(np.sqrt(np.mean((pte - yte) ** 2))),
               test_bias_mid_A=float(np.mean(pte[mid] - yte[mid])),
               test_rmse_mid_A=float(np.sqrt(np.mean((pte[mid] - yte[mid]) ** 2))))
    # calibration slope on the test set (prediction vs truth)
    slope, icpt = np.polyfit(yte[mid], pte[mid], 1)
    res["test_slope"] = float(slope); res["test_intercept"] = float(icpt)

    Xr, fr, ne = real_patches(data_dir)
    with torch.no_grad():
        pr = net(torch.tensor(normalise(Xr))).numpy() * sd + mu
    frames = np.unique(fr)
    boot = []
    for _ in range(500):
        pick = RNG.choice(frames, len(frames))
        boot.append(np.concatenate([pr[fr == f] for f in pick]).mean())
    res.update(n_real_si=int(len(pr)), real_mean_A=float(pr.mean()), real_err_A=float(np.std(boot)),
               real_median_A=float(np.median(pr)), real_sd_A=float(pr.std()),
               real_by_edge_neighbours={int(e): [float(pr[ne == e].mean()), int((ne == e).sum())] for e in np.unique(ne)},
               real_first_half_A=float(pr[fr < 25].mean()), real_second_half_A=float(pr[fr >= 25].mean()))
    # out-of-distribution check: fraction of real predictions near the edges of the training range
    res["real_frac_outside_1.45_1.75"] = float(np.mean((pr < 1.45) | (pr > 1.75)))
    (out_dir / "results" / "learned_bond.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    ex = [Xte[np.argmin(np.abs(yte - v))] for v in (1.45, 1.75)]
    ax[0].imshow(np.hstack([ex[0], np.full((ex[0].shape[0], 3), np.nan), ex[1]]), cmap="gray")
    ax[0].set_title("synthetic training patches\nSi–C = 1.45 Å (left), 1.75 Å (right)", fontsize=9); ax[0].axis("off")
    ax[1].plot(yte, pte, ".", ms=2, alpha=0.3, color="#3B82C4")
    ax[1].plot([L_LO, L_HI], [L_LO, L_HI], "k-", lw=0.8)
    ax[1].set_xlabel("true Si–C (Å)"); ax[1].set_ylabel("network prediction (Å)")
    ax[1].set_title(f"held-out synthetic test: RMSE {res['test_rmse_mid_A']:.3f} Å per patch", fontsize=9)
    ax[2].hist(pr, bins=30, color="#E8743B", alpha=0.8)
    for v, lab, c in ((pr.mean(), f"network mean {pr.mean():.3f} Å", "#E8743B"), (1.556, "provided coords 1.556", "#3B82C4"),
                      (1.609, "our fits 1.609", "0.4"), (1.591, "MACE 1.591", "#4CAF7A")):
        ax[2].axvline(v, color=c, ls="--" if c != "#E8743B" else "-", lw=1.2, label=lab)
    ax[2].set_xlabel("predicted Si–C on real Si (Å)"); ax[2].legend(fontsize=7)
    ax[2].set_title(f"real movie: {len(pr)} Si", fontsize=9)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig8_learned_bond.png", dpi=150)
    print(json.dumps({k: v for k, v in res.items() if k != "val_rmse_history_A"}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
