"""Figure for the differentiable image fit (src/image_fit.py).

Left: real average of bond-aligned Si patches. Middle: the fitted model rendered
the same way. Right: how the projected Si-C length moves during gradient descent,
on the real movie and on the abTEM validation data (true value dashed).

Usage: python src/image_fit_figure.py <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import image_fit as F  # noqa: E402

ORANGE, BLUE = "#E07B39", "#3B6FB6"


def main(data_dir, out_dir):
    X, ctr, phi, occ, frame = F.real_patches(data_dir)
    m = F.ImageModel(len(X)); m.load_state_dict(torch.load(out_dir / "results" / "image_fit_model.pt"))
    with torch.no_grad():
        pred = m(torch.as_tensor(ctr), torch.as_tensor(phi), torch.as_tensor(occ.astype(float))).numpy()
    # the lattice has the same orientation in every frame, so Si on the same sublattice share
    # their bond directions (modulo 120 deg): average those patches as they are, no rotation
    a = np.degrees(phi) % 120
    hist = np.array([np.sum(np.abs((a - c + 60) % 120 - 60) < 12) for c in range(120)])
    c = hist.argmax(); sel = np.abs((a - c + 60) % 120 - 60) < 12
    real = X[sel].mean(0); model = pred[sel].mean(0); nsel = int(sel.sum())
    res = json.loads((out_dir / "results" / "image_fit.json").read_text())
    boot = json.loads((out_dir / "results" / "image_fit_bootstrap.json").read_text())
    val = json.loads((out_dir / "results" / "image_fit_validation.json").read_text())
    path = np.load(out_dir / "results" / "image_fit_path.npy"); vpath = np.load(out_dir / "results" / "image_fit_validation_path.npy")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    vmin, vmax = np.percentile(real, 1), np.percentile(real, 97)
    ext = [-F.HALF * F.SCALE, F.HALF * F.SCALE, F.HALF * F.SCALE, -F.HALF * F.SCALE]
    axs[0].imshow(real, cmap="magma", vmin=vmin, vmax=vmax, extent=ext)
    axs[0].set_title(f"real: average of {nsel} lattice Si\n(same lattice orientation, no rotation)", fontsize=10)
    axs[1].imshow(model, cmap="magma", vmin=vmin, vmax=vmax, extent=ext)
    axs[1].set_title(f"fitted model, same {nsel} Si (fit uses all {len(X)})\nprojected Si–C {res['L1_A']:.3f} Å", fontsize=10)
    for a in axs[:2]:
        a.set_xlabel("Å"); a.set_ylabel("Å")
        pass
    ax = axs[2]
    ax.plot(path[:, 0], path[:, 2], color=ORANGE, lw=2, label="real movie")
    ax.plot(vpath[:, 0], vpath[:, 2], color=BLUE, lw=2, label="abTEM test data")
    ax.axhline(val["truth"]["L1"], color=BLUE, ls="--", lw=1, label=f"abTEM truth {val['truth']['L1']:.3f} Å")
    ax.axhline(1.42, color="0.6", ls=":", lw=1, label="start: unpushed 1.42 Å")
    ax.set_xlabel("gradient-descent step"); ax.set_ylabel("projected Si–C length (Å)")
    ax.set_title(f"learning the bond from pixels\nreal {res['L1_A']:.3f} ± {boot['L1_sd_A']:.3f} Å (frame bootstrap); "
                 f"test recovers truth to {val['bias_L1_A']:+.3f} Å", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5); ax.set_ylim(1.38, 1.70)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig14_image_fit.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
