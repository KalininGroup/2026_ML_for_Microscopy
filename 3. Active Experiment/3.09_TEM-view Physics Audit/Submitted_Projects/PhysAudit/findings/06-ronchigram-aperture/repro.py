"""Standalone black-box replay. Pass --write to regenerate data.json and figure.png."""

import json
import math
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
for kv in (80, 200, 300):
    for corrected in (False, True):
        frames = {}
        radii = {}
        for df in (-130, -120):
            for alpha in (12, 24, 36):
                tem.set(
                    mode="ronch",
                    specimen="si",
                    corrector=corrected,
                    realistic=False,
                    kV=kv,
                    defocus_nm=df,
                    convergence_mrad=alpha,
                    camera_length_mm=800,
                )
                shot = tem.acquire()
                state = tem.state()
                assert state["convergence_mrad"] == alpha == shot.meta["state"]["alpha"]
                assert state["defocus_nm"] == df
                frame = shot.arrays["pattern"].astype(float)
                frames[df, alpha] = frame
                radius = math.sqrt((frame > frame.max() * 1e-6).sum() / math.pi)
                assert 5 < radius < min(frame.shape) / 2 - 2
                radii[df, alpha] = radius
                assert frame.std() > 0
                cal = shot.meta["calibration"]
                if fixed:
                    assert "ronchigram_aperture_mrad" in cal, cal
                    assert "independent" in cal["aperture_control"]
                    assert (
                        abs(
                            cal["ronchigram_aperture_mrad"]
                            - radius * cal["detector_mrad_per_px"]
                        )
                        < 0.1
                    )
                else:
                    assert not cal
        # Also compare through-focus differences. Reframing a fixed-size display would
        # rescale the defocus phase increment at equal fractional disc radii.
        delta = {al: frames[-120, al] - frames[-130, al] for al in (12, 24, 36)}
        rms = float(np.sqrt(np.mean(delta[36] ** 2)))
        assert rms > 0.01
        span = float(np.max(np.abs(delta[36] - delta[12])))
        ratio = radii[-130, 12] / radii[-130, 36]
        for df in (-130, -120):
            for al in (12, 24):
                assert np.array_equal(frames[df, al], frames[df, 36])
        assert span == 0
        rows.append(
            dict(
                kV=kv,
                corrected=corrected,
                radius_px=[radii[-130, a] for a in (12, 24, 36)],
                radius_ratio=ratio,
                defocus_change_rms=rms,
                max_difference_between_focus_responses=span,
                wavelength_pm=state["wavelength_pm"],
            )
        )
        if kv == 200 and not corrected:
            example = frames
print(json.dumps(rows, indent=2))
if "--write" in sys.argv and not fixed:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (HERE / "data.json").write_text(json.dumps(rows, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    vmax = np.percentile(example[-130, 12], 99.8)
    for ax, (df, al) in zip(axes, [(-130, 12), (-130, 36), (-120, 36)]):
        ax.imshow(example[df, al], cmap="gray", vmin=0, vmax=vmax)
        ax.set_title(f"{al} mrad   ·   {df} nm", fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax, label in zip(
        axes,
        [
            "Reference",
            "3× angle   ·   identical pixels",
            "10 nm focus shift   ·   changed",
        ],
    ):
        ax.set_xlabel(label, fontsize=10, color="#174661")
    fig.suptitle(
        "Silicon Ronchigrams at 200 kV   /   uncorrected", fontsize=15, weight="bold"
    )
    fig.savefig(HERE / "figure.png", dpi=180)
