"""Standalone black-box replay. Pass --write to regenerate data.json and figure.png."""

import json
from scipy.ndimage import gaussian_filter
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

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

with redirect_stdout(sys.stderr):
    tem = tk.connect()
rows = []
fixed = "--check-fix" in sys.argv
for detector in ("haadf", "adf"):
    for nm in (4, 8, 12, 16):
        tem.set(
            mode="stem",
            specimen="hesi",
            kV=200,
            corrector=True,
            detector=detector,
            convergence_mrad=22,
            fov_nm=8,
            thickness_nm=nm,
            realistic=False,
            dose=400,
            defocus_nm=0,
        )
        a = tem.acquire()
        im = a.arrays["image"].astype(float)
        stats = []
        for sigma in (4, 6, 8):
            lo, hi = np.percentile(gaussian_filter(im, sigma), [2, 98])
            stats.append(
                dict(sigma_px=sigma, matrix=float(hi), relative_dip=float(1 - lo / hi))
            )
        rows.append(
            dict(
                detector=detector,
                nm=nm,
                units=a.meta["arrays"]["image"]["units"],
                pixel_A=a.meta["calibration"]["pixel_A"],
                levels=stats,
            )
        )
tem.close()
print(json.dumps(rows, indent=2))
for group in (rows[:4], rows[4:]):
    for i in range(3):
        first, last = [r["levels"][i] for r in (group[0], group[-1])]
        internal = first["relative_dip"] / last["relative_dip"]
        external = last["matrix"] / first["matrix"]
        assert 3 < internal < 5, internal
        if fixed:
            assert abs(np.log(external / internal)) < 0.3, external
        else:
            assert 0.95 < external < 1.05, external
if "--write" in sys.argv and not fixed:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (HERE / "data.json").write_text(json.dumps(rows, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7.8, 4.2), layout="constrained")
    for group, color in [(rows[:4], "#006F6A"), (rows[4:], "#325AAB")]:
        levels = [r["levels"][1] for r in group]
        x = [r["nm"] for r in group]
        ax.plot(
            x,
            [levels[0]["relative_dip"] / v["relative_dip"] for v in levels],
            "o-",
            c=color,
            label=group[0]["detector"].upper() + " · inverse dip",
        )
        ax.plot(
            x,
            [v["matrix"] / levels[0]["matrix"] for v in levels],
            "s--",
            c=color,
            label=group[0]["detector"].upper() + " · matrix level",
        )
    ax.set(
        title="Helium bubbles in silicon   /   internal contrast and exported scale",
        xlabel="Thickness (nm)",
        ylabel="Ratio to 4 nm",
        xticks=x,
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(HERE / "figure.png", dpi=180, bbox_inches="tight")
