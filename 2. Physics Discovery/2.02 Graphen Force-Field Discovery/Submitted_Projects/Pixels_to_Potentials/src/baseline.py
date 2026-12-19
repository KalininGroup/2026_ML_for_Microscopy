"""Day-1 baseline for MIC Hackathon 3, challenge 2.2 (graphene force-field discovery).

Pipeline:
  1. Calibrate the pixel size from the C-C bond (1.42 A).
  2. Check Si labels against raw HAADF brightness.
  3. Collect nearest-neighbour bond lengths (C-C, Si-C) over all 50 frames, keeping only
     bonds between 3-coordinated atoms (substitutional Si in intact lattice).
  4. Boltzmann-invert the bond-length histograms (2D Jacobian r) into U(r)/kT.
  5. Fit a harmonic well U = 1/2 k (r - r0)^2 and bootstrap over frames.

Usage: python baseline.py <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

CC_REF = 1.42          # graphene C-C bond, Angstrom
KT_300K = 0.025852     # eV at 300 K, only used for an illustrative absolute scale
R_CUT = 1.95           # Angstrom, between first (1.42) and second (2.46) neighbours
RNG = np.random.default_rng(0)


def load(data_dir):
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    coords = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    frames = [coords[k] for k in sorted(coords)]
    return img, frames


def calibrate(frames):
    """Angstrom per pixel from the median C-C nearest-neighbour distance."""
    nn = []
    for f in frames:
        c = f[f[:, 2] == 0, :2]
        d, _ = cKDTree(c).query(c, k=4)
        nn.append(d[:, 1:4].ravel())
    nn = np.concatenate(nn)
    nn = nn[nn < 12]  # first-neighbour shell in pixels
    return CC_REF / np.median(nn)


def site_intensity(img, rc, r=1):
    """Mean intensity in a (2r+1)^2 box around each atom position."""
    h, w = img.shape
    out = np.empty(len(rc))
    for i, (y, x) in enumerate(np.round(rc).astype(int)):
        out[i] = img[max(y - r, 0):min(y + r + 1, h), max(x - r, 0):min(x + r + 1, w)].mean()
    return out


def check_si_labels(img, frames):
    """Flag Si labels whose brightness is not above the C distribution."""
    keep, stats = [], []
    for t, f in enumerate(frames):
        inten = site_intensity(img[t], f[:, :2])
        is_si = f[:, 2] == 1
        c_hi = np.percentile(inten[~is_si], 99)
        ok = ~is_si | (inten > c_hi)
        keep.append(ok)
        stats.append(dict(n_si=int(is_si.sum()), n_si_bright=int((is_si & ok).sum()),
                          si_mean=float(inten[is_si].mean()), c_mean=float(inten[~is_si].mean())))
    return keep, stats


def bonds(frames, keep, scale):
    """Per-frame bond lengths by type, plus Si coordination numbers."""
    per_frame = []
    for f, ok in zip(frames, keep):
        f = f[ok]
        xy, cls = f[:, :2] * scale, f[:, 2].astype(int)
        pairs = cKDTree(xy).query_pairs(R_CUT, output_type="ndarray")
        r = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
        typ = cls[pairs[:, 0]] + cls[pairs[:, 1]]
        coord = np.bincount(pairs.ravel(), minlength=len(xy))
        # Keep only bonds between fully bonded (3-coordinated) atoms: this drops atoms at
        # hole edges and next to the excluded amorphous-Si patches, where the lattice is broken.
        full = (coord[pairs[:, 0]] == 3) & (coord[pairs[:, 1]] == 3)
        per_frame.append(dict(cc=r[(typ == 0) & full], sic=r[(typ == 1) & full],
                              sic_all=r[typ == 1], si_coord=coord[cls == 1]))
    return per_frame


def boltzmann_invert(r, bins):
    """U(r)/kT = -ln(P(r)/r), shifted so the minimum is zero."""
    p, edges = np.histogram(r, bins=bins, density=True)
    mid = 0.5 * (edges[1:] + edges[:-1])
    with np.errstate(divide="ignore"):
        u = -np.log(p / mid)
    u -= np.nanmin(u[np.isfinite(u)])
    return mid, u, p


def harmonic(r, kappa, r0, c):
    return 0.5 * kappa * (r - r0) ** 2 + c


def fit_well(r, bins, u_max=2.5):
    """Harmonic fit to the bottom of the Boltzmann-inverted well. kappa = k/kT in 1/A^2."""
    mid, u, _ = boltzmann_invert(r, bins)
    m = np.isfinite(u) & (u < u_max)
    p0 = (1 / np.var(r), mid[np.argmin(np.where(np.isfinite(u), u, np.inf))], 0)
    (kappa, r0, c), _ = curve_fit(harmonic, mid[m], u[m], p0=p0)
    return kappa, r0


def bootstrap(per_frame, key, bins, n=300):
    out = []
    for _ in range(n):
        idx = RNG.integers(0, len(per_frame), len(per_frame))
        r = np.concatenate([per_frame[i][key] for i in idx])
        try:
            out.append(fit_well(r, bins))
        except RuntimeError:
            pass
    return np.array(out)


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    img, frames = load(data_dir)
    scale = calibrate(frames)
    keep, si_stats = check_si_labels(img, frames)
    per_frame = bonds(frames, keep, scale)

    bins = {"cc": np.linspace(1.0, 1.9, 46), "sic": np.linspace(1.0, 1.95, 20)}
    res = {"angstrom_per_pixel": scale, "field_of_view_nm": 512 * scale / 10}
    for key, name in [("cc", "C-C"), ("sic", "Si-C")]:
        r = np.concatenate([p[key] for p in per_frame])
        kappa, r0 = fit_well(r, bins[key])
        bs = bootstrap(per_frame, key, bins[key])
        res[name] = dict(n_bonds=int(len(r)), median_A=float(np.median(r)), std_A=float(np.std(r)),
                         r0_A=float(r0), r0_err=float(bs[:, 1].std()),
                         kappa_per_A2=float(kappa), kappa_err=float(bs[:, 0].std()),
                         k_eV_per_A2_if_300K=float(kappa * KT_300K))
    ratio_bs = []
    for _ in range(300):
        idx = RNG.integers(0, len(per_frame), len(per_frame))
        try:
            kc, _ = fit_well(np.concatenate([per_frame[i]["cc"] for i in idx]), bins["cc"])
            ks, _ = fit_well(np.concatenate([per_frame[i]["sic"] for i in idx]), bins["sic"])
            ratio_bs.append(ks / kc)
        except RuntimeError:
            pass
    res["k_ratio_SiC_over_CC"] = dict(value=res["Si-C"]["kappa_per_A2"] / res["C-C"]["kappa_per_A2"],
                                      err=float(np.std(ratio_bs)))
    coord = np.concatenate([p["si_coord"] for p in per_frame])
    res["si_coordination_counts"] = {str(k): int(v) for k, v in zip(*np.unique(coord, return_counts=True))}
    n_si = sum(s["n_si"] for s in si_stats)
    n_bright = sum(s["n_si_bright"] for s in si_stats)
    res["si_label_check"] = dict(n_si_labels=n_si, n_kept_bright=n_bright,
                                 si_to_c_brightness=float(np.mean([s["si_mean"] / s["c_mean"] for s in si_stats])))
    (out_dir / "results" / "baseline.json").write_text(json.dumps(res, indent=2))

    # Figure 1: raw frame with labelled atoms (full + zoom)
    f0 = frames[0][keep[0]]
    # centre the zoom on a fully bonded (3-coordinated) Si
    xy0 = f0[:, :2] * scale
    c0 = np.bincount(cKDTree(xy0).query_pairs(R_CUT, output_type="ndarray").ravel(), minlength=len(f0))
    si3 = np.where((f0[:, 2] == 1) & (c0 == 3))[0]
    cy, cx = f0[si3[0], :2] if len(si3) else (256, 256)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, win in zip(axes, [None, 30]):
        lo, hi = (0, 512) if win is None else (0, 2 * win)
        ax.imshow(img[0], cmap="gray")
        si = f0[:, 2] == 1
        ax.scatter(f0[~si, 1], f0[~si, 0], s=4 if win is None else 60, c="#3B82C4", label="C")
        ax.scatter(f0[si, 1], f0[si, 0], s=40 if win is None else 300, c="#E8743B", marker="*",
                   edgecolors="white", linewidths=0.5, label="Si")
        if win is None:
            ax.set_xlim(0, 512); ax.set_ylim(512, 0)
        else:
            ax.set_xlim(cx - win, cx + win); ax.set_ylim(cy + win, cy - win)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].set_title(f"Frame 1, {res['field_of_view_nm']:.1f} nm field of view")
    axes[1].set_title(f"Zoom on a substitutional Si, {(60 * scale) / 10:.1f} nm")
    axes[0].legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig1_frame_overlay.png", dpi=150); plt.close(fig)

    # Figure 2: histograms and Boltzmann-inverted wells
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {"cc": "#3B82C4", "sic": "#E8743B"}
    for key, name in [("cc", "C-C"), ("sic", "Si-C")]:
        r = np.concatenate([p[key] for p in per_frame])
        mid, u, p = boltzmann_invert(r, bins[key])
        axes[0].plot(mid, p, "-", color=colors[key], label=f"{name} (n={len(r):,})")
        rr = np.linspace(mid[0], mid[-1], 200)
        d = res[name]
        axes[1].plot(mid, u, "o", color=colors[key], ms=4)
        axes[1].plot(rr, harmonic(rr, d["kappa_per_A2"], d["r0_A"], 0), "-", color=colors[key],
                     label=f"{name}: r0={d['r0_A']:.2f} Å, k/kT={d['kappa_per_A2']:.0f} Å$^{{-2}}$")
    axes[0].set_xlabel("projected bond length r (Å)"); axes[0].set_ylabel("probability density")
    axes[0].set_title("Bond-length histograms, 50 frames"); axes[0].legend()
    axes[1].set_xlabel("projected bond length r (Å)"); axes[1].set_ylabel("U(r) / kT_eff")
    axes[1].set_ylim(-0.3, 5); axes[1].set_title("Boltzmann inversion + harmonic fit"); axes[1].legend()
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig2_baseline_wells.png", dpi=150); plt.close(fig)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
