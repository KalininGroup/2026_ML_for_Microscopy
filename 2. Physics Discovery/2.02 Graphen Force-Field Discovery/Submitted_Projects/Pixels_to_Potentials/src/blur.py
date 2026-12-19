"""Task 1 (16 Dec): how blurry are the atom positions, and how much of the bond-length
spread is real motion?

Two coordinate sets are compared:
  P  - the provided coordinates (centroids of segmented blobs, from the dataset authors)
  G  - our own fixed-width 2D-Gaussian fits on the raw HAADF image (src/positions.py)

Three measurements:
  1. Bootstrap precision of G (sigma_G), from re-fitting synthetic noisy copies of each atom.
  2. Frame-to-frame jitter of tracked C atoms after removing drift/scan distortion with a
     per-frame-pair affine fit. For a static lattice site, jitter variance per axis is
     2 (sigma_loc^2 + sigma_th^2), where sigma_th is the real thermal/beam-driven motion.
  3. Bond-length variance of C-C bonds for P and G.

Combining 1 and 2 for G gives sigma_th; then 2 for P gives sigma_P. The bond spread
expected from noise alone is 2 sigma_loc^2 (two independent atom errors, along the bond).

Usage: python blur.py <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from positions import refine_frame, bootstrap_precision  # noqa: E402

SIGMA_PX = {0: 1.8, 1: 2.3}   # fixed Gaussian widths from the averaged atom images (C, Si)
R_CUT = 1.95                  # bond cut-off, Angstrom
MATCH = 0.7                   # max displacement for frame-to-frame matching, Angstrom
SI_EXCL = 4.5                 # exclude C atoms within this distance of any Si, Angstrom
RNG = np.random.default_rng(0)
KT_300K = 0.025852            # eV
K_CC_LIT = 43.8               # eV/A^2, from the Kalosakas et al. 2013 Morse fit (k = 2 D a^2)


def coordination(xy):
    pairs = cKDTree(xy).query_pairs(R_CUT, output_type="ndarray")
    return np.bincount(pairs.ravel(), minlength=len(xy)), pairs


def clean_c_mask(xy, cls, scale):
    """C atoms with 3 neighbours, away from Si and from the image border."""
    coord, _ = coordination(xy)
    far = np.ones(len(xy), bool)
    if (cls == 1).any():
        d, _ = cKDTree(xy[cls == 1]).query(xy)
        far = d > SI_EXCL
    inside = np.all((xy > 6 * scale) & (xy < (512 - 6) * scale), axis=1)
    return (cls == 0) & (coord == 3) & far & inside


def affine_residuals(a, b):
    """Fit b = a @ M + t by least squares; return residual displacements."""
    A = np.column_stack([a, np.ones(len(a))])
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    return b - A @ coef


def jitter(frames_xy, masks):
    """Per-axis residual displacement of matched clean C atoms between consecutive frames."""
    out = []
    for t in range(len(frames_xy) - 1):
        a, b = frames_xy[t][masks[t]], frames_xy[t + 1][masks[t + 1]]
        # iterate: match, fit affine, re-match on corrected positions
        A = np.column_stack([a, np.ones(len(a))])
        coef = np.vstack([np.eye(2), np.zeros(2)])
        for _ in range(3):
            d, j = cKDTree(b).query(A @ coef)
            m = d < MATCH
            coef, *_ = np.linalg.lstsq(A[m], b[j[m]], rcond=None)
        d, j = cKDTree(b).query(A @ coef)
        m = d < MATCH
        out.append(affine_residuals(a[m], b[j[m]]))
    return np.concatenate(out)


def vacuum_noise(img, rc_px):
    """Noise level and count scale from atom-free, non-amorphous pixels (holes)."""
    from scipy.ndimage import distance_transform_edt
    occ = np.zeros(img.shape, bool)
    r = np.clip(np.round(rc_px).astype(int), 0, 511)
    occ[r[:, 0], r[:, 1]] = True
    hole = (distance_transform_edt(~occ) > 12) & (img < np.percentile(img, 60))
    v = img[hole]
    return float(v.mean()), float(v.var())


def crb_sigma(amp, bg, width_px, count_scale, scale):
    """Cramer-Rao lower bound on per-axis position error (Angstrom) for a Gaussian atom
    image with Poisson noise, intensities converted to counts with count_scale."""
    a, b = amp / count_scale, bg / count_scale
    y, x = np.mgrid[-7:8, -7:8].astype(float)
    g = np.exp(-(x ** 2 + y ** 2) / (2 * width_px ** 2))
    info = ((a * g * x / width_px ** 2) ** 2 / (b + a * g)).sum()
    return scale / np.sqrt(info)


def robust_var(x):
    """Variance from the median absolute deviation, so rare mismatches do not dominate."""
    x = np.asarray(x)
    return (1.4826 * np.median(np.abs(x - np.median(x, axis=0)), axis=0)) ** 2


def bond_lengths(xy, cls, keep):
    coord, pairs = coordination(xy)
    r = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    typ = cls[pairs[:, 0]] + cls[pairs[:, 1]]
    full = (coord[pairs[:, 0]] == 3) & (coord[pairs[:, 1]] == 3) & keep[pairs[:, 0]] & keep[pairs[:, 1]]
    return r[(typ == 0) & full], r[(typ == 1) & full]


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    base = json.loads((out_dir / "results" / "baseline.json").read_text())
    scale = base["angstrom_per_pixel"]
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    frames = [raw[k] for k in sorted(raw)]

    P, G, OK, CLS, PREC = [], [], [], [], []
    for t, f in enumerate(frames):
        cls = f[:, 2].astype(int)
        sig = np.where(cls == 1, SIGMA_PX[1], SIGMA_PX[0])
        rc_fit, p, resid, ok = refine_frame(img[t], f[:, :2], sig)
        P.append(f[:, :2] * scale); G.append(rc_fit * scale); OK.append(ok); CLS.append(cls)
        if t % 5 == 0:
            prec = bootstrap_precision(p, resid, n_rep=12) * scale
            PREC.append((prec[ok & (cls == 0)], prec[ok & (cls == 1)]))

    vac = [vacuum_noise(img[t], frames[t][:, :2]) for t in range(0, len(frames), 5)]
    count_scale = float(np.mean([v / m for m, v in vac]))   # Poisson: var = c * mean
    crb_C = {a: float(crb_sigma(a, 0.081, SIGMA_PX[0], count_scale, scale)) for a in (0.05, 0.065)}

    sig_G_C = float(np.sqrt(np.mean(np.concatenate([q[0] for q in PREC]) ** 2)))
    sig_G_Si = float(np.sqrt(np.mean(np.concatenate([q[1] for q in PREC]) ** 2)))

    masks = [clean_c_mask(P[t], CLS[t], scale) & OK[t] for t in range(len(frames))]
    jit_P = jitter(P, masks)
    jit_G = jitter(G, masks)
    vP = float(robust_var(jit_P).mean() / 2)     # = sigma_P^2 + sigma_th^2
    vG = float(robust_var(jit_G).mean() / 2)     # = sigma_G^2 + sigma_th^2
    sig_th2 = vG - sig_G_C ** 2
    sig_P2 = vP - sig_th2

    cc_P = np.concatenate([bond_lengths(P[t], CLS[t], OK[t])[0] for t in range(len(frames))])
    cc_G = np.concatenate([bond_lengths(G[t], CLS[t], OK[t])[0] for t in range(len(frames))])
    var_cc_P, var_cc_G = float(robust_var(cc_P)), float(robust_var(cc_G))

    res = {
        "vacuum_count_scale": count_scale,
        "crb_sigma_C_A_amp0.05": crb_C[0.05], "crb_sigma_C_A_amp0.065": crb_C[0.065],
        "cc_noise_floor_sd_A": float(np.sqrt(2) * crb_C[0.065]),
        "sigma_G_C_A": sig_G_C, "sigma_G_Si_A": sig_G_Si,
        "jitter_half_var_P_A2": vP, "jitter_half_var_G_A2": vG,
        "jitter_rms_per_axis_P_A": float(np.sqrt(vP)), "jitter_rms_per_axis_G_A": float(np.sqrt(vG)),
        "n_jitter_pairs": int(len(jit_P)),
        "sigma_th_pos2_A2": sig_th2, "sigma_P2_A2": sig_P2,
        "sigma_P_A": float(np.sqrt(max(sig_P2, 0))),
        "cc_bond_var_P_A2": var_cc_P, "cc_bond_var_G_A2": var_cc_G,
        "cc_bond_sd_P_A": float(np.sqrt(var_cc_P)), "cc_bond_sd_G_A": float(np.sqrt(var_cc_G)),
        "cc_noise_var_P_A2": 2 * max(sig_P2, 0), "cc_noise_var_G_A2": 2 * sig_G_C ** 2,
        "cc_thermal_var_from_P_A2": var_cc_P - 2 * max(sig_P2, 0),
        "cc_thermal_var_from_G_A2": var_cc_G - 2 * sig_G_C ** 2,
    }
    (out_dir / "results" / "blur.json").write_text(json.dumps(res, indent=2))

    # Figure 3: C-C bond-length spread against what image noise alone must produce
    sd_P_std = float(np.std(cc_P))
    bars = [
        ("Observed spread,\nprovided coords", np.sqrt(var_cc_P), "#3B82C4"),
        ("Minimum spread from\nimage noise alone (CRB)", res["cc_noise_floor_sd_A"], "#E8743B"),
        ("Observed spread,\nour Gaussian fits", np.sqrt(var_cc_G), "#9AA5B1"),
        ("Thermal spread\nexpected at 300 K", np.sqrt(KT_300K / K_CC_LIT), "#4CAF7A"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(range(len(bars)), [b[1] for b in bars], color=[b[2] for b in bars])
    for i, b in enumerate(bars):
        ax.text(i, b[1] + 0.004, f"{b[1]:.3f} \u00c5", ha="center")
    ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=9)
    ax.set_ylabel("C\u2013C bond-length spread, 1 s.d. (\u00c5)")
    ax.set_title("Provided coordinates are tighter than the image noise allows")
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig3_noise_budget.png", dpi=150); plt.close(fig)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
