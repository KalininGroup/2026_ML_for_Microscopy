"""Why not the textbook method? Boltzmann inversion on real data vs a noise-only twin.

Boltzmann inversion turns a bond-length histogram into an energy curve,
U(r)/kT = -ln(P(r)/r), and the curvature of that well into a stiffness.
It only works if the spread of bond lengths comes from thermal motion.

Test: the digital twin (src/twin_movie.py) has NO thermal motion: every atom
sits still, and the only spread comes from imaging noise. We find atoms the
same way in both movies (our U-Net, src/atom_finder.py v2), invert both
histograms and compare the "stiffness" each gives. If the twin gives a
similar well, the method is measuring noise, not physics.

Outputs: results/boltzmann_compare.json, figures/fig21_boltzmann_vs_ours.png
Usage: python src/boltzmann_compare.py <data_dir> <twin_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from atom_finder import SCALE, UNet, peaks, predict  # noqa: E402

KT = 0.025852            # eV at 300 K (the most generous assumption: no beam heating)
K_MACE = {"C-C": 45.0, "Si-C": 32.0}   # eV/A^2, our force law / MACE-MP-0 (Step 11)
R_CUT = 1.95
BINS = {"C-C": np.linspace(1.0, 1.9, 24), "Si-C": np.linspace(1.0, 2.1, 24)}
ORANGE, BLUE, GREY = "#E07B39", "#3B6FB6", "0.45"


def bond_lengths(frames):
    """C-C and Si-C lengths between 3-coordinated atoms (intact lattice), per frame."""
    out = []
    for f in frames:
        xy, cls = f[:, :2] * SCALE, f[:, 2].astype(int)
        pairs = cKDTree(xy).query_pairs(R_CUT, output_type="ndarray")
        if len(pairs) == 0:
            out.append({"C-C": np.array([]), "Si-C": np.array([])}); continue
        r = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
        typ = cls[pairs[:, 0]] + cls[pairs[:, 1]]
        coord = np.bincount(pairs.ravel(), minlength=len(xy))
        full = (coord[pairs[:, 0]] == 3) & (coord[pairs[:, 1]] == 3)
        out.append({"C-C": r[(typ == 0) & full], "Si-C": r[(typ == 1) & full]})
    return out


def invert(r, bins):
    p, e = np.histogram(r, bins=bins, density=True)
    mid = 0.5 * (e[1:] + e[:-1])
    with np.errstate(divide="ignore"):
        u = -np.log(p / mid)
    u -= np.nanmin(u[np.isfinite(u)])
    return mid, u


def fit(r, bins, u_max=2.5):
    mid, u = invert(r, bins)
    m = np.isfinite(u) & (u < u_max)
    f = lambda x, k, r0, c: 0.5 * k * (x - r0) ** 2 + c
    (kappa, r0, _), _ = curve_fit(f, mid[m], u[m], p0=(1 / np.var(r), np.median(r), 0))
    return kappa, r0


def boot(per_frame, key, n=200, seed=0):
    rng = np.random.default_rng(seed); ks = []
    for _ in range(n):
        idx = rng.integers(0, len(per_frame), len(per_frame))
        try:
            ks.append(fit(np.concatenate([per_frame[i][key] for i in idx]), BINS[key])[0])
        except RuntimeError:
            pass
    return float(np.std(ks))


def find(net, d):
    img = np.load(d / "3DStack13-1-exp.npy")[..., 0]
    return [peaks(predict(net, img[t].astype(np.float32))) for t in range(img.shape[0])]


def main(data_dir, twin_dir, out_dir):
    net = UNet(); net.load_state_dict(torch.load(out_dir / "results" / "atom_finder_cnn_v2.pt")); net.eval()
    movies = {"real": bond_lengths(find(net, data_dir)), "twin": bond_lengths(find(net, twin_dir))}
    res = {}
    for name, pf in movies.items():
        res[name] = {}
        for key in ("C-C", "Si-C"):
            r = np.concatenate([f[key] for f in pf])
            kappa, r0 = fit(r, BINS[key])
            res[name][key] = dict(n=int(len(r)), sd_A=float(r.std()), kappa_per_A2=float(kappa),
                                  kappa_err=boot(pf, key), r0_A=float(r0),
                                  k_eV_A2_at_300K=float(kappa * KT))
    for key in ("C-C", "Si-C"):
        res[f"{key}_twin_over_real_kappa"] = res["twin"][key]["kappa_per_A2"] / res["real"][key]["kappa_per_A2"]
        res[f"{key}_true_k_over_boltzmann_k"] = K_MACE[key] / res["real"][key]["k_eV_A2_at_300K"]
    (out_dir / "results" / "boltzmann_compare.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    figure(movies, res, out_dir)


def figure(movies, res, out_dir):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    for ax, key in zip(axs[:2], ("C-C", "Si-C")):
        for name, col, lab in (("real", BLUE, "real movie"), ("twin", ORANGE, "twin movie: atoms frozen, noise only")):
            r = np.concatenate([f[key] for f in movies[name]])
            mid, u = invert(r, BINS[key])
            ax.plot(mid, u, "o", color=col, ms=5, label=f"{lab} (κ = {res[name][key]['kappa_per_A2']:.0f} Å⁻²)")
            k, r0 = res[name][key]["kappa_per_A2"], res[name][key]["r0_A"]
            x = np.linspace(BINS[key][0], BINS[key][-1], 200)
            ax.plot(x, 0.5 * k * (x - r0) ** 2, color=col, lw=1.5, alpha=0.7)
        r0 = res["real"][key]["r0_A"]; x = np.linspace(r0 - 0.15, r0 + 0.15, 100)
        ax.plot(x, 0.5 * K_MACE[key] / KT * (x - r0) ** 2, color="0.15", lw=2.2,
                label=f"real bond at 300 K (k = {K_MACE[key]:.0f} eV/Å²)")
        ax.set_ylim(0, 5.2); ax.set_xlim(BINS[key][0], BINS[key][-1])
        ax.set_xlabel(f"{key} bond length in the image (Å)"); ax.set_ylabel("U / kT from the histogram")
        ax.set_title(f"{'A' if key == 'C-C' else 'B'}  Boltzmann inversion, {key}", loc="left", fontsize=11)
        ax.legend(frameon=True, framealpha=0.9, fontsize=8.5, loc="upper center")
    ax = axs[2]
    labels = ["C–C", "Si–C"]; x = np.arange(2); w = 0.26
    real = [res["real"][k]["k_eV_A2_at_300K"] for k in ("C-C", "Si-C")]
    twin = [res["twin"][k]["k_eV_A2_at_300K"] for k in ("C-C", "Si-C")]
    true = [K_MACE[k] for k in ("C-C", "Si-C")]
    ax.bar(x - w, real, w, color=BLUE, label="Boltzmann on real movie")
    ax.bar(x, twin, w, color=ORANGE, label="Boltzmann on frozen twin (true answer: no motion)")
    ax.bar(x + w, true, w, color="0.2", label="our force law (MACE, checked vs experiment)")
    for xi, v in zip(np.r_[x - w, x, x + w], real + twin + true):
        ax.text(xi, v * 1.15, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_yscale("log"); ax.set_ylim(0.1, 3000); ax.set_xticks(x, labels)
    ax.set_ylabel("bond stiffness k (eV/Å², log scale)")
    ax.set_title("C  Stiffness: textbook method vs ours", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Boltzmann inversion measures image noise: a movie with frozen atoms gives the same 'spring'", fontsize=13)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig21_boltzmann_vs_ours.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
