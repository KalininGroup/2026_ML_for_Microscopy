"""Standalone black-box replay. Pass --write to regenerate data.json and figure.png."""
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage, signal

HERE = Path(__file__).resolve().parent
vendor = HERE.parents[1] / "data/vendor"
kit = Path(os.environ.get("TEMVIEW_KIT", vendor / "TEM-view-hackathon-2026/kit"))
if kit.is_dir():
    sys.path.insert(0, str(kit))
if (vendor / "TEM-view").is_dir():
    os.environ.setdefault("TEMVIEW_ROOT", str(vendor / "TEM-view"))
with redirect_stdout(sys.stderr):
    import temview_kit as tk


def save(rows):
    print(json.dumps(rows, indent=2, allow_nan=False))
    if "--write" not in sys.argv or "--check-fix" in sys.argv:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (HERE / "data.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    fig, (ax, right) = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    ax.grid(alpha=.2)
    plot(ax, rows)
    panel(right, rows)
    ax.legend(frameon=False)
    fig.savefig(HERE / "figure.png", dpi=180)


def plot(ax, rows):
    for key, label, style in [("effective_A", "Gaussian source model", "o-"),
                              ("export_A", "Exported probe", "s--")]:
        ax.plot([p["source_A"] for p in rows], [p[key] for p in rows], style, label=label)
    ax.set(xlabel="Effective source FWHM (Å)", ylabel="Probe intensity FWHM (Å)",
           title="A   Probe width · 200 kV, 25 mrad")


def width(im, px):
    labels, _ = ndimage.label(im >= im.max()/2)
    peak = labels[np.unravel_index(im.argmax(), im.shape)]
    return 2*px*np.sqrt(np.count_nonzero(labels == peak)/np.pi)


def model(s, n):
    # Independent circular aperture with residual Cs. Real-space pitch 0.025 Å.
    px, lam = .025, .02507934
    k = np.fft.fftfreq(n, px)
    q2 = k[:, None]**2 + k**2
    pupil = (q2 <= (.025/lam)**2)*np.exp(-.5j*np.pi*50000*lam**3*q2**2)
    coherent = abs(np.fft.ifft2(pupil))**2
    blurred = np.fft.ifft2(np.fft.fft2(coherent)*np.exp(-2*np.pi**2*(s/2.35482)**2*q2))
    return width(np.fft.fftshift(blurred.real), px)


def panel(ax, rows):
    x = [r["source_A"] for r in rows]
    sd = [r["image_sd"] for r in rows]
    ax.plot(x, sd, "o-", color="#167769")
    ax.set(xlabel="Effective source FWHM (Å)", ylabel="Image standard deviation (a.u.)",
           ylim=(.04, .09), title="B   The silicon scan loses contrast")
    ax.grid(alpha=.2)
    ax.annotate(f"{100*(1-sd[-1]/sd[0]):.0f}% lower SD", xy=(x[-1], sd[-1]), xytext=(1.65, .077),
                arrowprops=dict(arrowstyle="->", color="#167769"), color="#126554", weight="bold")


# The kit announces its automatic first-run patch on stdout.
with redirect_stdout(sys.stderr):
    tem = tk.connect()
tem.use_preset("generic200")
tem.set(mode="stem")
tem.set(specimen="si", kV=200, corrector=True, defocus_nm=0, convergence_mrad=25,
        detector="haadf", realistic=False)
tem.aberrations(Cs_um=5)
rows = []
for s in [.05, .2, .4, .7, 1, 1.5, 2, 3]:
    tem.set_profile(dict(tem.profile(), sourceSize=s))
    assert tem.profile()["sourceSize"] == s
    shot = tem.acquire()
    if "--check-fix" in sys.argv:
        assert shot.meta["calibration"].get("probe_kind") == "coherent", "unlabelled probe"
        assert shot.meta["calibration"]["source_fwhm_A"] == s
    probe = shot.arrays["probe"]
    if not rows:
        first = probe.copy()
    px = shot.meta["calibration"]["probe_pixel_A"]
    assert np.array_equal(first, probe) and 2*.025/.02507934 < .8/(2*px)
    up = signal.resample(signal.resample(probe.astype(float), 1024, axis=0), 1024, axis=1)
    fine, small = model(s, 1024), model(s, 512)
    assert abs(fine-small) < .03 and fine*4 < px*len(probe)
    rows.append(dict(source_A=s, effective_A=fine, small_box_A=small, export_A=width(up, px/8),
                     image_sd=float(shot.arrays["image"].std()), probe_pixel_A=px))
assert rows[-1]["image_sd"] < .8*rows[0]["image_sd"]
save(rows)
