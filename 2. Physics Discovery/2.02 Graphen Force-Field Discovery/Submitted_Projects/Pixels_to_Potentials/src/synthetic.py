"""Synthetic recovery test: does the measurement pipeline return a known push?

Ground truth: the in-plane displacement field around Si from the MACE-MP-0 relaxation
(results/mace_si_graphene_relaxed.xyz), copied around ~20 Si per frame in a perfect
80 x 80 A graphene sheet. Frames are rendered as HAADF images with the measured atom image
widths and intensities, then Poisson noise at the measured count level is added. The
pipeline is run exactly as on the real data:

  start positions = ideal lattice (no push) + 0.5 px detection scatter
  -> fixed-width Gaussian fits (positions.refine_frame)
  -> shell displacements around Si minus control C (strain.per_frame_shells)
  -> noise-bias correction (s_Si^2 - s_C^2) / (2 r)

Four versions are compared with the truth: (1) true coordinates (checks the binning and
the superposition of fields), (2) true coordinates + Gaussian position noise of the size
measured on the real data (checks the bias correction), (3) the full image pipeline started from the
ideal lattice and (4) started from positions that already contain the push (like the
provided coordinates). (3) measures how far a windowed Gaussian fit is pulled back towards
its start position at this noise level ("shrinkage").

Usage: python synthetic.py <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).parent))
from mace_ref import graphene_sheet          # noqa: E402
from positions import refine_frame           # noqa: E402
from strain import SHELLS, per_frame_shells  # noqa: E402

SCALE = 0.157          # A / px, as calibrated on the real data
NPX = 512
AMP = {0: 0.055, 1: 0.23}       # peak above background (averaged atom images, Step 5)
SIG = {0: 1.877, 1: 2.385}      # px
BG = 0.079
COUNT = 0.0184                  # image units per detected electron (vacuum Poisson scale)
N_FRAMES, N_SI = 20, 20
RNG = np.random.default_rng(7)


def mace_field(out_dir):
    """Ideal relative position -> in-plane displacement, from the MACE relaxation."""
    m = json.loads((out_dir / "results" / "mace_si_graphene.json").read_text())
    at = read(out_dir / "results" / "mace_si_graphene_relaxed.xyz")
    a = m["C_C_eq_MACE_A"]
    ideal = graphene_sheet(8, 14, a_cc=a).positions[:, :2]
    i = at.get_chemical_symbols().index("Si")
    cell = np.diag(at.cell)[:2]
    d0 = ideal - ideal[i]; d0 -= cell * np.round(d0 / cell)
    d = at.positions[:, :2] - at.positions[i, :2]; d -= cell * np.round(d / cell)
    keep = np.linalg.norm(d0, axis=1) < 10
    return d0[keep] * 1.42 / a, (d - d0)[keep]


def make_frame(rel0, disp):
    """Perfect sheet with N_SI Si sites; returns ideal xy, true xy (A), classes."""
    nx, ny = int(NPX * SCALE / (3 * 1.42)) + 2, int(NPX * SCALE / (np.sqrt(3) * 1.42)) + 2
    xy0 = graphene_sheet(nx, ny, a_cc=1.42).positions[:, :2] - 2.0
    inside = np.all((xy0 > 0.5) & (xy0 < NPX * SCALE - 0.5), axis=1)
    xy0 = xy0[inside]
    cls = np.zeros(len(xy0), int)
    cand = np.where(np.all((xy0 > 8) & (xy0 < NPX * SCALE - 8), axis=1))[0]
    sites = []
    for k in RNG.permutation(cand):
        if all(np.linalg.norm(xy0[k] - xy0[s]) > 10 for s in sites):
            sites.append(k)
        if len(sites) == N_SI:
            break
    cls[sites] = 1
    xy = xy0.copy()
    for s in sites:
        rel = xy0 - xy0[s]
        near = np.where(np.linalg.norm(rel, axis=1) < 9.5)[0]
        best = None
        for sign in (1, -1):              # the two sublattices are related by inversion
            dd = np.linalg.norm(rel[near, None] - sign * rel0[None], axis=2)
            j = dd.argmin(1)
            ok = dd[np.arange(len(near)), j] < 0.2
            if best is None or ok.sum() > best[0]:
                best = (ok.sum(), sign, j, ok)
        _, sign, j, ok = best
        xy[near[ok]] += sign * disp[j[ok]]
    return xy0, xy, cls


def render(xy, cls):
    rc = xy[:, ::-1] / SCALE                 # [row, col] px, x -> column
    img = np.full((NPX, NPX), BG)
    for (r, c), k in zip(rc, cls):
        r0, c0 = int(round(r)), int(round(c))
        rr, cc = np.mgrid[max(r0 - 9, 0):min(r0 + 10, NPX), max(c0 - 9, 0):min(c0 + 10, NPX)]
        img[rr, cc] += AMP[k] * np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * SIG[k] ** 2))
    return RNG.poisson(img / COUNT) * COUNT


def u_from(stats):
    s = sum(x["si"] for x in stats); c = sum(x["c"] for x in stats)
    return s[:, 0] / s[:, 1] - c[:, 0] / c[:, 1]


def boot(stats, n=200):
    return np.array([u_from([stats[i] for i in RNG.integers(0, len(stats), len(stats))]) for _ in range(n)]).std(0)


def main(out_dir):
    out_dir = Path(out_dir)
    blur = json.loads((out_dir / "results" / "blur.json").read_text())
    s_c_real, s_si_real = blur["sigma_G_C_A"], blur["sigma_G_Si_A"]
    rel0, disp = mace_field(out_dir)
    st = {"truth": [], "noise": [], "pipeline": [], "pipeline_start_true": []}
    err_c, err_si = [], []
    for t in range(N_FRAMES):
        xy0, xy, cls = make_frame(rel0, disp)
        topo = xy + RNG.normal(0, 0.1, xy.shape)             # topology from pushed positions, like P
        ok_all = np.ones(len(xy), bool)
        st["truth"].append(per_frame_shells(topo, xy, cls, ok_all, SCALE))
        noisy = xy + RNG.normal(size=xy.shape) * np.where(cls == 1, s_si_real, s_c_real)[:, None]
        st["noise"].append(per_frame_shells(topo, noisy, cls, ok_all, SCALE))
        img = render(xy, cls)
        start = xy0[:, ::-1] / SCALE + RNG.normal(0, 0.5, xy0.shape)
        rc_fit, _, _, ok = refine_frame(img, start, np.where(cls == 1, 2.3, 1.8))
        fit = rc_fit[:, ::-1] * SCALE
        st["pipeline"].append(per_frame_shells(topo, fit, cls, ok, SCALE))
        # same image, but start positions that already contain the push (as the provided ones do)
        rc2, _, _, ok2 = refine_frame(img, xy[:, ::-1] / SCALE + RNG.normal(0, 0.5, xy.shape),
                                      np.where(cls == 1, 2.3, 1.8))
        st["pipeline_start_true"].append(per_frame_shells(topo, rc2[:, ::-1] * SCALE, cls, ok2, SCALE))
        e = np.linalg.norm(fit - xy, axis=1) / np.sqrt(2)
        err_c.append(e[ok & (cls == 0)]); err_si.append(e[ok & (cls == 1)])
    # achieved per-axis precision (rms of the error, which includes any bias)
    s_c = float(np.sqrt(np.mean(np.concatenate(err_c) ** 2)))
    s_si = float(np.sqrt(np.mean(np.concatenate(err_si) ** 2)))

    truth_field = u_from(st["truth"])
    res = {"shell_ideal_A": SHELLS.tolist(), "n_frames": N_FRAMES, "n_si_per_frame": N_SI,
           "precision_synthetic_C_A": s_c, "precision_synthetic_Si_A": s_si,
           "precision_real_C_A": s_c_real, "precision_real_Si_A": s_si_real,
           "truth_u_A": truth_field.tolist()}
    corr_real = (s_si_real ** 2 - s_c_real ** 2) / (2 * SHELLS)
    corr_syn = (s_si ** 2 - s_c ** 2) / (2 * SHELLS)
    for key, corr in (("noise", corr_real), ("pipeline", corr_syn), ("pipeline_start_true", corr_syn)):
        u = u_from(st[key]) - corr
        res[key] = dict(u_A=u.tolist(), err_A=boot(st[key]).tolist(),
                        u_uncorrected_A=(u + corr).tolist(), bias_A=(u - truth_field).tolist())
    # shrinkage of the Gaussian fit towards its start position (start = ideal lattice)
    shrink = 1 - np.array(res["pipeline"]["u_A"][:2]) / truth_field[:2]
    res["shrinkage_towards_start_shells_1_2"] = shrink.tolist()
    # apply to the real data: G fits started from P, so G = P + (1 - s)(true - P)
    real = json.loads((out_dir / "results" / "strain.json").read_text())
    P, G = np.array(real["P"]["u_A"][:2]), np.array(real["G"]["u_A"][:2])
    res["real_shells_1_2_shrinkage_corrected_A"] = (P + (G - P) / (1 - shrink)).tolist()
    (out_dir / "results" / "synthetic.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(SHELLS, truth_field, "s", ms=9, mfc="none", mew=2, color="#4CAF7A", label="truth (MACE field)")
    ax.errorbar(SHELLS - 0.03, res["noise"]["u_A"], yerr=res["noise"]["err_A"], fmt="o", color="#3B82C4",
                capsize=3, label="truth + position noise, corrected")
    ax.errorbar(SHELLS + 0.03, res["pipeline"]["u_A"], yerr=res["pipeline"]["err_A"], fmt="o", color="#E8743B",
                capsize=3, label="full pipeline, start = ideal lattice")
    ax.errorbar(SHELLS + 0.09, res["pipeline_start_true"]["u_A"], yerr=res["pipeline_start_true"]["err_A"],
                fmt="^", color="#8E5BB5", capsize=3, label="full pipeline, start already pushed")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("ideal distance from Si (Å)"); ax.set_ylabel("average outward push u (Å)")
    ax.set_title(f"Synthetic recovery test ({N_FRAMES} frames × {N_SI} Si)")
    ax.legend(); fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig5_synthetic_recovery.png", dpi=150)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
