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


def radius(cube):
    mean = cube.mean(axis=(0, 1), dtype=float)
    y, x = np.array(mean.shape)//2
    level = np.median(mean[y-3:y+4, x-3:x+4])
    labels, _ = ndimage.label(mean > .5*level)
    assert labels[y, x] != 0
    return np.sqrt(np.count_nonzero(labels == labels[y, x])/np.pi)


with redirect_stdout(sys.stderr):
    tem = tk.connect()
tem.use_preset("generic200")
tem.set(mode="stem")
tem.set(specimen="gr", kV=300, corrector=True, defocus_nm=0, realistic=False)
rows = []
for previous, requested in [(17, 15), (17, 25), (17, 30), (28, 15)]:
    tem.set(mode="stem")
    tem.set(convergence_mrad=previous)
    assert tem.state()["convergence_mrad"] == previous
    tem.set(mode="4d")
    tem.set(convergence_mrad=requested)
    shot = tem.acquire()
    reported = tem.state()["convergence_mrad"]
    bridge = tem.abtem_request()["optics"]["semiangle_mrad"]
    scale = shot.meta["calibration"]["detector_mrad_per_px"]
    cube = shot.arrays["datacube"]
    measured = radius(cube)*scale
    assert 5 < requested/scale < cube.shape[-1]/2-2
    assert abs(measured-requested) < 1.5*scale and bridge == requested
    assert reported == (requested if "--check-fix" in sys.argv else previous), reported
    rows.append(dict(previous_mrad=previous, requested_mrad=requested, state_mrad=reported,
                     measured_mrad=measured, request_mrad=bridge, mrad_per_pixel=scale))
print(json.dumps(rows, indent=2))
if "--write" in sys.argv and "--check-fix" not in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (HERE/"data.json").write_text(json.dumps(rows, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for field, marker, label in [("requested_mrad", "o", "4D command and bridge"),
                                 ("measured_mrad", "x", "Measured disc"), ("state_mrad", "s", "State readback")]:
        ax.plot(range(4), [r[field] for r in rows], marker, ms=10, label=label,
                markerfacecolor="none", markeredgewidth=2)
    ax.set(xticks=range(4), xticklabels=[f'{r["previous_mrad"]} → {r["requested_mrad"]}' for r in rows],
           xlabel="Previous STEM setting → 4D setting (mrad)", ylabel="Semi-angle (mrad)",
           title="4D-STEM records the requested angle but reports the previous STEM value")
    ax.grid(alpha=.2)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.1), ncol=3, frameon=False)
    fig.savefig(HERE/"figure.png", dpi=180)
