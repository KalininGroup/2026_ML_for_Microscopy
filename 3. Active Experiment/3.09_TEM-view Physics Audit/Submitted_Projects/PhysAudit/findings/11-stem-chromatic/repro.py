"""Standalone black-box replay for Finding 11. Pass --write to regenerate data.json and figure.png."""
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
vendor = HERE.parents[1] / "data/vendor"
kit = Path(os.environ.get("TEMVIEW_KIT", vendor / "TEM-view-hackathon-2026/kit"))
if kit.is_dir():
    sys.path.insert(0, str(kit))
if (vendor / "TEM-view").is_dir():
    os.environ.setdefault("TEMVIEW_ROOT", str(vendor / "TEM-view"))
with redirect_stdout(sys.stderr):
    import temview_kit as tk


def t_chrom(k, delta_A, alpha=0.022, lam=0.02507934, n=401):
    qa = alpha / lam
    q = np.linspace(-qa, qa, n)
    QX, QY = np.meshgrid(q, q)
    A1 = QX**2 + QY**2 <= qa**2
    A2 = (QX + k) ** 2 + QY**2 <= qa**2
    ph = ((QX + k) ** 2 + QY**2) - (QX**2 + QY**2)
    return float((A1 * A2 * np.exp(-0.5 * (np.pi * lam * delta_A) ** 2 * ph**2)).sum() / A1.sum())


def save(rows):
    print(json.dumps(rows, indent=2, allow_nan=False))
    if "--write" not in sys.argv:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (HERE / "data.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    ds = [r["focal_spread_A"] for r in rows]
    ax.plot(ds, [r["theory_ratio"] for r in rows], "o-", color="#167769", lw=2.2,
            label="Expected chromatic transfer ratio (2.13 Å graphene)")
    ax.plot(ds, [r["observed_ratio"] for r in rows], "s--", color="#c94823", lw=2.0,
            label="TEM-view STEM image amplitude ratio")
    ax.set(xscale="log", xlabel="Reported RMS focal spread Δ (Å)", ylabel="2.13 Å lattice amplitude (rel. to low Δ)",
           title="Graphene HAADF-STEM (200 kV, 22 mrad) • STEM ignores chromatic focal spread")
    ax.set_ylim(-0.05, 1.15)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.savefig(HERE / "figure.png", dpi=180)
    plt.close(fig)


with redirect_stdout(sys.stderr):
    tem = tk.connect()

base = tem.profile()
settings = [("low", 0.05, 0.1), ("default", 0.7, 1.2), ("mid", 1.5, 4.0), ("high", 3.0, 10.0)]
raw = []
for label, dE, Cc in settings:
    tem.set_profile({**base, "sourceSize": 0.05, "dE": dE, "Cc": Cc})
    tem.set(mode="stem", specimen="gr", kV=200, convergence_mrad=22,
            defocus_nm=0, fov_nm=4, detector="haadf", thickness_nm=2, realistic=False)
    tem.fresh_specimen()
    a = tem.acquire()
    im = np.asarray(a.arrays["image"], float)
    px = a.meta["calibration"]["pixel_A"]
    N = im.shape[0]
    w = np.outer(np.hanning(N), np.hanning(N))
    F = np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * w))) / (im.mean() * w.sum())
    f = np.fft.fftshift(np.fft.fftfreq(N, px))
    kx, ky = np.meshgrid(f, f)
    k = np.hypot(kx, ky)
    amp = float(F[(k > 0.44) & (k < 0.50)].max())
    p = np.asarray(a.arrays["probe"], float)
    D = float(a.meta["optics"]["focal_spread_A"])
    raw.append((label, dE, Cc, D, amp, float(p.max() / p.sum()), t_chrom(0.469, D)))

amp0, th0 = raw[0][4], raw[0][6]
rows = [
    dict(label=lb, dE_eV=dE, Cc_mm=Cc, focal_spread_A=D, amp_213A=amp,
         probe_peak_frac=pp, observed_ratio=amp / amp0, theory_ratio=th / th0)
    for lb, dE, Cc, D, amp, pp, th in raw
]
if "--check-fix" in sys.argv:
    assert abs(rows[-1]["observed_ratio"] - rows[-1]["theory_ratio"]) < 0.15, rows[-1]
else:
    assert abs(rows[-1]["observed_ratio"] - rows[-1]["theory_ratio"]) > 0.80, rows[-1]
save(rows)
