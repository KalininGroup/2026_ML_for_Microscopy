"""Unsupervised map of Si environments with a small convolutional VAE.

Every Si label in the movie gets a 65x65 px (10 A) image patch, binned 2x2 and
clipped so the bright Si saturates. A variational
autoencoder with a 2-number latent code learns to compress and rebuild these
patches with no labels at all. We then colour the 2D latent map by the Si
coordination number (from the provided coordinates) to see whether the network,
on its own, separates lattice Si (3 C neighbours) from Si at hole edges.

A label audit checks the empty third site of every 2-coordinated Si: does it
look like vacuum (a real edge) or like a C atom the labels missed?

Score: 5-fold cross-validated k-nearest-neighbour accuracy of "3-coordinated vs
not" using only the 2 latent numbers, against the majority-class baseline and
against a simple brightness+local-contrast feature pair.

Usage: python src/si_vae.py <data_dir> <out_dir>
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
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)
SCALE = 0.157          # A per pixel
HALF = int(sys.argv[3]) if len(sys.argv) > 3 else 32   # patch half-width in px (65 px = 10 A)
BIN = 1 if HALF <= 16 else 2                           # 2x2 binning for wide patches
SEED = 0
CLIP = 0.3             # image counts; C atoms ~0.11, vacuum ~0.03
BETA = 0.2
ORANGE, BLUE, GREY = "#E07B39", "#3B6FB6", "0.55"


def si_patches(data_dir):
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    X, coord_si, frame = [], [], []
    for t, k in enumerate(sorted(raw)):
        f = raw[k]; rc = f[:, :2]; cls = f[:, 2].astype(int); xy = rc * SCALE
        pairs = cKDTree(xy).query_pairs(1.95, output_type="ndarray")
        coord = np.bincount(pairs.ravel(), minlength=len(xy))
        for i in np.where(cls == 1)[0]:
            r0, c0 = np.round(rc[i]).astype(int)
            if r0 < HALF or c0 < HALF or r0 >= img.shape[1] - HALF or c0 >= img.shape[2] - HALF:
                continue
            p = img[t, r0 - HALF:r0 + HALF + 1, c0 - HALF:c0 + HALF + 1]
            if BIN == 2:
                p = p[:-1, :-1].reshape(HALF, 2, HALF, 2).mean((1, 3))
                p = np.pad(p, ((0, 1), (0, 1)), mode="edge")
            X.append(p)
            coord_si.append(coord[i]); frame.append(t)
    X = np.array(X, np.float32)
    # clip so the bright Si centre saturates: the network should look at the surroundings
    X = np.clip(X, 0, CLIP) / CLIP
    return X, np.array(coord_si), np.array(frame)


def third_site_audit(data_dir):
    """Image intensity at the empty third site of every 2-coordinated Si.

    If the site is truly empty (hole edge) it should look like vacuum; if the
    label set simply missed an atom it should look like a C atom.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    rng = np.random.default_rng(SEED)
    site, catom, vac = [], [], []
    for t, k in enumerate(sorted(raw)):
        f = raw[k]; rc = f[:, :2]; cls = f[:, 2].astype(int); xy = rc * SCALE
        im = gaussian_filter(img[t].astype(float), 1.0)
        tree = cKDTree(xy); pairs = tree.query_pairs(1.95, output_type="ndarray")
        nb = [[] for _ in xy]
        for a, b in pairs:
            nb[a].append(b); nb[b].append(a)
        pts = rng.uniform(20, img.shape[1] - 20, (300, 2)); d, _ = tree.query(pts * SCALE)
        vac += list(map_coordinates(im, pts[d > 3].T, order=1))
        c = np.where(cls == 0)[0][:50]; catom += list(map_coordinates(im, rc[c].T, order=1))
        for i in np.where(cls == 1)[0]:
            if len(nb[i]) != 2:
                continue
            v = (rc[nb[i][0]] - rc[i]) + (rc[nb[i][1]] - rc[i]); p = rc[i] - v / np.linalg.norm(v) * 1.56 / SCALE
            if 5 < p[0] < img.shape[1] - 5 and 5 < p[1] < img.shape[2] - 5:
                site.append(map_coordinates(im, p[:, None], order=1)[0])
    site, catom, vac = map(np.array, (site, catom, vac))
    c5 = np.percentile(catom, 5)
    return dict(site=site, catom=catom, far=vac, c_p5=float(c5),
                frac_site_C_like=float((site > c5).mean()), frac_site_vacuum_like=float((site < 0.05).mean()),
                frac_far_vacuum=float((vac < 0.05).mean()), frac_far_bright=float((vac > 0.2).mean()))


class VAE(nn.Module):
    def __init__(self, zdim=2):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),       # 16
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),      # 8
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(32 * 8 * 8, 64), nn.ReLU())
        self.mu, self.lv = nn.Linear(64, zdim), nn.Linear(64, zdim)
        self.dec = nn.Sequential(nn.Linear(zdim, 128), nn.ReLU(), nn.Linear(128, 512), nn.ReLU(),
                                 nn.Linear(512, 33 * 33))

    def encode(self, x):
        h = self.enc(x); return self.mu(h), self.lv(h)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return self.dec(z).view(-1, 1, 33, 33), mu, lv


def augment(x):
    """Random 90-degree rotations and flips: the label should not depend on orientation."""
    k = np.random.randint(4)
    x = torch.rot90(x, k, (2, 3))
    return torch.flip(x, (3,)) if np.random.rand() < 0.5 else x


def train(X, epochs=60, beta=BETA):
    torch.manual_seed(SEED); np.random.seed(SEED)
    data = torch.tensor(X[:, None])
    net = VAE(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(data)); tot = 0.0
        for b in range(0, len(data), 64):
            x = augment(data[perm[b:b + 64]])
            rec, mu, lv = net(x)
            loss = ((rec - x) ** 2).sum((1, 2, 3)).mean() * 20 + beta * (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(x)
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep}: loss {tot / len(data):.1f}", flush=True)
    net.eval()
    with torch.no_grad():
        # orientation-averaged latent code (mean over the 8 rotations/flips)
        zs = []
        for k in range(4):
            for fl in (False, True):
                x = torch.rot90(data, k, (2, 3)); x = torch.flip(x, (3,)) if fl else x
                zs.append(net.encode(x)[0].numpy())
        z = np.mean(zs, axis=0)
    return net, z


def main(data_dir, out_dir):
    X, coord, frame = si_patches(data_dir)
    print(f"{len(X)} Si patches; coordination counts {dict(zip(*np.unique(coord, return_counts=True)))}")
    net, z = train(X)
    y = (coord == 3).astype(int)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(15))
    acc_z = cross_val_score(knn, z, y, cv=5).mean()
    # simple hand-made features for comparison: centre brightness and ring contrast
    yy, xx = np.mgrid[-16:17, -16:17]; rr = np.hypot(yy, xx) * SCALE * BIN
    centre = X[:, rr < 0.5].mean(1); ring = X[:, (rr > 1.2) & (rr < 2.0)].mean(1)
    hand = np.c_[centre, ring]
    acc_hand = cross_val_score(knn, hand, y, cv=5).mean()
    base = max(y.mean(), 1 - y.mean())
    print(f"kNN accuracy 3-coord vs not: latent {acc_z:.3f}, hand features {acc_hand:.3f}, majority {base:.3f}")

    # fraction of the 3-coord Si on the 'lattice' side of the map
    # name the main latent axis: correlation with mean brightness of the surroundings (r > 2 A)
    from scipy.stats import spearmanr
    yy2, xx2 = np.mgrid[-16:17, -16:17]; far = np.hypot(yy2, xx2) * SCALE * BIN > 2.0
    surround = X[:, far].mean(1)
    rho = [abs(spearmanr(z[:, j], surround)[0]) for j in range(2)]
    audit = third_site_audit(data_dir)
    print(f"|Spearman| latent vs surrounding brightness: {rho[0]:.2f}, {rho[1]:.2f}")
    print(f"third site of 2-coord Si: {audit['frac_site_C_like']:.0%} C-like, {audit['frac_site_vacuum_like']:.0%} vacuum-like")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.15, 1, 1.05]))
    ax = axs[0]
    labels = {0: "0–1 neighbours", 2: "2 neighbours (edge)", 3: "3 neighbours (lattice)", 4: "4+ neighbours"}
    groups = np.clip(coord, 0, 4); groups[groups == 1] = 0
    cols = {0: "0.75", 2: BLUE, 3: ORANGE, 4: "0.25"}
    for g in (0, 4, 2, 3):
        m = groups == g
        ax.scatter(*z[m].T, s=9, color=cols[g], alpha=0.7, label=f"{labels[g]} ({m.sum()})")
    ax.set_xlabel("latent 1"); ax.set_ylabel("latent 2")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.set_title(f"VAE map of {len(X)} Si patches (no labels used in training)\n"
                 f"neighbours-from-latent accuracy {acc_z:.0%} vs {base:.0%} by guessing", fontsize=9)
    # decoded grid
    ax = axs[1]
    lo, hi = np.percentile(z, [3, 97], axis=0); n = 6
    g1, g2 = np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n)
    canvas = np.zeros((n * 33, n * 33))
    with torch.no_grad():
        for a, u in enumerate(g1):
            for b, v in enumerate(g2[::-1]):
                im = net.dec(torch.tensor([[u, v]], dtype=torch.float32)).view(33, 33).numpy()
                canvas[b * 33:(b + 1) * 33, a * 33:(a + 1) * 33] = im
    ax.imshow(canvas, cmap="magma"); ax.axis("off")
    ax.set_title(f"what the decoder draws across the map: main axis = surroundings\n(same axes as left; each tile {2 * HALF * SCALE:.0f} Å wide; Si clipped)", fontsize=9)
    ax = axs[2]; bins = np.linspace(0, 0.5, 41)
    ax.hist(audit["far"], bins, density=True, color="0.8", label="pixels > 3 Å from any label")
    ax.hist(audit["catom"], bins, density=True, histtype="step", lw=2, color="0.2", label="labelled C atoms")
    ax.hist(audit["site"], bins, density=True, histtype="step", lw=2, color=BLUE,
            label=f"empty 3rd site of 2-neighbour Si ({len(audit['site'])})")
    ax.set_xlabel("image intensity (smoothed)"); ax.set_ylabel("density"); ax.legend(fontsize=8, frameon=False)
    ax.set_title(f"label audit: {audit['frac_site_C_like']:.0%} of 'missing' third sites look like a C atom\n"
                 f"only {audit['frac_site_vacuum_like']:.0%} look like vacuum", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "fig10_si_vae_map.png", dpi=150); plt.close(fig)

    res = dict(n_patches=int(len(X)), coordination_counts={int(k): int(v) for k, v in zip(*np.unique(coord, return_counts=True))},
               knn_accuracy_latent=float(acc_z), knn_accuracy_hand_features=float(acc_hand),
               majority_baseline=float(base), latent_dim=2, epochs=60, patch_px=2 * HALF + 1, binning=BIN,
               spearman_latent_vs_surround=[float(r) for r in rho],
               third_site_audit={k: v for k, v in audit.items() if not isinstance(v, np.ndarray)},
               n_third_sites=int(len(audit["site"])), seed=SEED)
    (out_dir / "results" / "si_vae.json").write_text(json.dumps(res, indent=2))
    np.savez(out_dir / "results" / "si_vae_latent.npz", z=z, coord=coord, frame=frame)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
