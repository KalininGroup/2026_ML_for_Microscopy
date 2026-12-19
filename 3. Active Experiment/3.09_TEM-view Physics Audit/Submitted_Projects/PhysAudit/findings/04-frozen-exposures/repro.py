"""Standalone black-box replay. Pass --write to regenerate data.json and figure.png."""
from contextlib import redirect_stdout
import json
import math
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


def series(mode, key):
    tem.set(mode=mode)
    tem.set(specimen="au", kV=200, dose=100, realistic=False)
    ideal = tem.acquire().arrays[key].astype(float)
    tem.set(realistic=True)
    frames = []
    for steps in [1, 1, 5, 20]:
        tem.step(steps)
        frames.append(tem.acquire().arrays[key].astype(float) - ideal)
    tem.set(realistic=False)
    assert np.array_equal(ideal, tem.acquire().arrays[key])
    tem.set(realistic=True)
    fresh = tem.acquire().arrays[key].astype(float) - ideal
    assert np.std(frames[0]) > 0 and np.ptp(ideal) > 0
    corr = float(np.corrcoef(frames[0].ravel(), fresh.ravel())[0, 1])
    assert abs(corr) < .05, corr
    ratio = float(np.std(np.mean(frames, axis=0)) / np.std(frames[0]))
    equal = all(np.array_equal(frames[0], f) for f in frames[1:])
    if "--check-fix" in sys.argv:
        assert not equal and abs(ratio - .5) < .05, (mode, ratio)
    else:
        assert equal and ratio == 1, (mode, ratio)
    return dict(mode=mode, samples=ideal.size, frames=4, identical=equal,
                averaged_rms_ratio=ratio, predicted=.5, refresh_correlation=corr)


with redirect_stdout(sys.stderr):
    tem = tk.connect()
tem.use_preset("generic200")
rows = [series("oah", "hologram"), series("ltem", "image")]
print(json.dumps(rows, indent=2, allow_nan=False))
if "--write" in sys.argv and "--check-fix" not in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (HERE / "data.json").write_text(json.dumps(rows, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    n = np.arange(1, 5)
    ax.plot(n, 1/np.sqrt(n), "o-", color="#167769", label="Independent exposures")
    ax.plot(n, np.ones(4), "s--", color="#bd461b", label="Holography and Lorentz TEM")
    ax.set(xticks=n, ylim=(.4, 1.1), xlabel="Frames averaged", ylabel="Noise RMS / single-frame RMS",
           title="Four exposures retain the noise of one")
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(HERE / "figure.png", dpi=180)
