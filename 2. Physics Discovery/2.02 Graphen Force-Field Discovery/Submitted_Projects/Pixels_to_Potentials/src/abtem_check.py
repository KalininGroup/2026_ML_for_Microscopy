"""Realism check of our synthetic images with a full multislice simulation (abTEM).

Every ML step trains on synthetic HAADF images drawn as Gaussian blobs at the
projected atom positions (src/synthetic.py, src/learned_bond.py). Here we ask
whether that shortcut is physically sound, using the MACE-relaxed Si-in-graphene
structure (Si 1.8 A out of plane) as ground truth:

1. abTEM multislice HAADF image (60 kV, 30 mrad probe, 80-200 mrad detector),
   blurred by an effective source size chosen so the C peak width matches the
   measured one (0.295 A).
2. Peak shapes: is the simulated Si peak wider than C, as in the real data?
   Intensity ratio Si/C (integrated) vs the real data and our renderer.
3. The key test: fit Gaussians to the simulated image and measure the apparent
   projected Si-C distance. If it equals the true projected distance, peaks sit
   at projected positions and our renderer's geometry is right.

Usage: python src/abtem_check.py <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

PX = 0.157                       # A per pixel (data calibration)
SIG_MEAS = {"C": 1.877 * PX, "Si": 2.385 * PX}   # measured peak widths, A (Step 5)
AMP_MEAS = {"C": 0.055, "Si": 0.23}
HALF = 6.0                        # A: scan window half-width around Si
ORANGE, GREY = "#E07B39", "0.3"


def simulate(atoms, si):
    import abtem
    abtem.config.set({"device": "cpu", "fft": "fftw"} if False else {"device": "cpu"})
    a = atoms.copy()
    a.positions[:, 2] -= a.positions[:, 2].min() - 2.0
    a.cell[2, 2] = a.positions[:, 2].max() + 2.0
    c = a.positions[si, :2]
    pot = abtem.Potential(a, sampling=0.05, slice_thickness=1.0, parametrization="lobato",
                          projection="infinite")
    probe = abtem.Probe(energy=60e3, semiangle_cutoff=30, defocus=0)
    probe.grid.match(pot)
    scan = abtem.GridScan(start=c - HALF, end=c + HALF, sampling=PX)
    det = abtem.AnnularDetector(inner=80, outer=200)
    img = probe.scan(pot, scan=scan, detectors=det).compute().array
    return np.asarray(img), c - HALF


def gauss_fit(img, rc0, win=6):
    """Fixed-window 2D Gaussian + flat background fit around pixel (r, c)."""
    r0, c0 = np.round(rc0).astype(int)
    sub = img[r0 - win:r0 + win + 1, c0 - win:c0 + win + 1]
    yy, xx = np.mgrid[r0 - win:r0 + win + 1, c0 - win:c0 + win + 1]

    def res(p):
        A, r, c, s, b = p
        return (A * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * s ** 2)) + b - sub).ravel()
    p = least_squares(res, [sub.max() - sub.min(), rc0[0], rc0[1], 2.0, sub.min()]).x
    return p  # A, r, c, sigma_px, bg


def render(xy_px, kinds, shape, sig, amp):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    out = np.zeros(shape)
    for (r, c), k in zip(xy_px, kinds):
        out += amp[k] * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * (sig[k] / PX) ** 2))
    return out


def main(out_dir):
    atoms = read(out_dir / "results" / "mace_si_graphene_relaxed.xyz")
    sym = np.array(atoms.get_chemical_symbols()); si = int(np.where(sym == "Si")[0][0])
    raw, origin = simulate(atoms, si)              # shape (nx, ny): first axis = x
    # atom positions in pixel coordinates (row = x index, col = y index, matching abTEM's array)
    rel = (atoms.positions[:, :2] - origin) / PX
    inside = np.all((rel > 1) & (rel < np.array(raw.shape) - 2), axis=1)
    d = np.linalg.norm(atoms.positions[:, :2] - atoms.positions[si, :2], axis=1)
    nbrs = np.argsort(np.where(sym == "C", d, 9e9))[:3]
    true_proj = d[nbrs]

    # effective source size: blur until isolated C (> 3 A from Si) matches measured width
    far_c = np.where(inside & (sym == "C") & (d > 2.4) & (d < HALF - 1.2))[0]
    best = None
    for s_src in np.arange(0.0, 0.40, 0.02):
        im = gaussian_filter(raw, s_src / PX) if s_src > 0 else raw
        sig = np.median([gauss_fit(im, rel[j])[3] for j in far_c]) * PX
        if best is None or abs(sig - SIG_MEAS["C"]) < abs(best[1] - SIG_MEAS["C"]):
            best = (s_src, sig)
    s_src = best[0]; img = gaussian_filter(raw, s_src / PX)
    pc = [gauss_fit(img, rel[j]) for j in far_c]
    ps = gauss_fit(img, rel[si]); pn = [gauss_fit(img, rel[j]) for j in nbrs]
    sigC = np.median([p[3] for p in pc]) * PX; sigSi = ps[3] * PX
    intC = np.median([p[0] * p[3] ** 2 for p in pc]); intSi = ps[0] * ps[3] ** 2
    app = np.array([np.hypot(p[1] - ps[1], p[2] - ps[2]) * PX for p in pn])
    # same test on our Gaussian renderer (measured widths/amplitudes), same geometry
    kinds = np.where(sym == "Si", "Si", "C")
    ours = render(rel[inside], kinds[inside], raw.shape, SIG_MEAS, AMP_MEAS)
    idx_in = np.where(inside)[0]
    ps_o = gauss_fit(ours, rel[si]); pn_o = [gauss_fit(ours, rel[j]) for j in nbrs]
    app_o = np.array([np.hypot(p[1] - ps_o[1], p[2] - ps_o[2]) * PX for p in pn_o])
    ratio_meas = AMP_MEAS["Si"] * SIG_MEAS["Si"] ** 2 / (AMP_MEAS["C"] * SIG_MEAS["C"] ** 2)

    res = dict(
        microscope=dict(energy_kV=60, semiangle_mrad=30, detector_mrad=[80, 200], defocus_A=0,
                        potential_sampling_A=0.05, scan_sampling_A=PX),
        source_size_sigma_A=float(s_src),
        sigma_C_A=dict(abtem=float(sigC), measured=SIG_MEAS["C"]),
        sigma_Si_A=dict(abtem=float(sigSi), measured=SIG_MEAS["Si"]),
        sigma_ratio_Si_over_C=dict(abtem=float(sigSi / sigC), measured=SIG_MEAS["Si"] / SIG_MEAS["C"]),
        integrated_ratio_Si_over_C=dict(abtem=float(intSi / intC), measured=float(ratio_meas)),
        true_projected_SiC_A=true_proj.tolist(),
        apparent_SiC_abtem_A=app.tolist(), apparent_SiC_renderer_A=app_o.tolist(),
        bias_abtem_A=float((app - true_proj).mean()), bias_renderer_A=float((app_o - true_proj).mean()),
    )
    (out_dir / "results" / "abtem_check.json").write_text(json.dumps(res, indent=2))
    np.savez(out_dir / "results" / "abtem_image.npz", raw=raw, img=img, ours=ours, origin=origin)
    print(json.dumps(res, indent=2))

    # figure: abTEM vs our renderer, side by side, plus line profile through Si and a neighbour
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6))
    ext = [0, raw.shape[1] * PX, raw.shape[0] * PX, 0]
    for ax, im, t in ((axs[0], img, f"full physics: abTEM multislice (60 kV)\nSi peak width {sigSi:.3f} Å predicted, {SIG_MEAS['Si']:.3f} Å measured"),
                      (axs[1], ours, "our fast renderer used for ML training\n(Gaussian blobs, widths from the real data)")):
        ax.imshow(im / im.max(), cmap="magma", extent=ext, vmax=0.45)
        ax.set_title(t, fontsize=10); ax.set_xlabel("Å"); ax.set_ylabel("Å")
    ax = axs[2]
    j = nbrs[0]
    t = np.linspace(-1.0, 2.0, 200)
    u = (rel[j] - rel[si]) / np.linalg.norm(rel[j] - rel[si])
    from scipy.ndimage import map_coordinates
    pts = rel[si][:, None] + u[:, None] * t[None, :] * true_proj[0] / PX
    for im, lab, col in ((img, "abTEM", "0.2"), (ours, "our renderer", ORANGE)):
        prof = map_coordinates(im, pts, order=1); ax.plot(t * true_proj[0], prof / prof.max(), color=col, lw=2, label=lab)
    ax.axvline(0, color="0.7", ls=":"); ax.axvline(true_proj[0], color="0.7", ls=":")
    ax.set_xlabel("distance along Si–C bond (Å)"); ax.set_ylabel("intensity (Si peak = 1)")
    ax.set_title(f"apparent Si–C: abTEM {app.mean():.3f} Å, renderer {app_o.mean():.3f} Å\n"
                 f"true projected {true_proj.mean():.3f} Å", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig11_abtem_check.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
