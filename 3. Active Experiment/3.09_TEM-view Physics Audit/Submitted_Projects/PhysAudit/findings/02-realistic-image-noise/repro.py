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
    for mode, color in [("tem", "#285493"), ("stem", "#c94823")]:
        pts = [p for p in rows if p["mode"] == mode and "poisson_rms" in p]
        ax.plot([p["dose"] for p in pts], [p["poisson_rms"] for p in pts], "o-", color=color,
                label=f"{mode.upper()} counting control")
    ax.plot([10, 100, 1000], [0]*3, "ks--", label="Both exports")
    ax.set(xscale="log", xlabel="Dose (e⁻/Å²)", ylabel="Single-frame noise RMS (normalized a.u.)",
           title="A   Gold · paired exposures")


def rms(a, b):
    return float(np.std(a.astype(float) - b)/np.sqrt(2))


def panel(ax, rows):
    tests = [r for r in rows if "pair_changed" in r]
    labels = [r["mode"].upper() + (" virtual" if r["array"] == "virtual_image" else "") for r in tests]
    data = np.array([[r["ideal_changed"], r["pair_changed"]] for r in tests], int)
    from matplotlib.colors import ListedColormap
    ax.imshow(data, cmap=ListedColormap(["#f6dfd5", "#c9e8e0"]), aspect="auto", vmin=0, vmax=1)
    ax.set(xticks=[0, 1], xticklabels=["Real vs ideal", "Real vs repeat"],
           yticks=range(len(tests)), yticklabels=labels, title="B   Which exported samples change?")
    for (i, j), value in np.ndenumerate(data):
        ax.text(j, i, "Changed" if value else "Identical", ha="center", va="center", color="#172c3a")


# The kit announces its automatic first-run patch on stdout.
with redirect_stdout(sys.stderr):
    tem = tk.connect()
tem.use_preset("generic200")
rng = np.random.default_rng(39)
rows = []
for mode in ["tem", "stem"]:
    tem.set(mode=mode)
    for dose in [10, 100, 1000]:
        tem.set(specimen="au", kV=200, detector="haadf", dose=dose, realistic=True)
        assert tem.state()["clarity"] == "real" and tem.state()["dose"] == dose
        shot = tem.acquire()
        a = shot.arrays["image"]
        tem.step(1)
        b = tem.acquire().arrays["image"]
        tem.set(realistic=False)
        ideal = tem.acquire().arrays["image"]
        px = shot.meta["calibration"]["pixel_A"]
        ne = dose*px**2
        # Illustrative unit-gain control on the exact same object and pixel grid.
        counts = rng.poisson(np.maximum(ideal.astype(float), 0)*ne, (2, *a.shape))
        control = rms(*counts)/ne
        expected = math.sqrt(float(ideal.mean())/ne)
        rows.append(dict(mode=mode, dose=dose, pixel_A=px, pixels=a.size, incident_e_per_pixel=ne,
                         measured_rms=rms(a, b), ideal_max_difference=float(abs(a-ideal).max()),
                         poisson_rms=control, expected_rms=expected))
        if "--check-fix" in sys.argv:
            assert not np.array_equal(a, b) and not np.array_equal(a, ideal), mode
            assert .7 < rms(a, b)/expected < 1.3, rows[-1]
        else:
            assert np.array_equal(a, b) and np.array_equal(a, ideal)
        assert abs(control/expected - 1) < .05
for mode, spec, keys in [
        ("tem", "au", ["image"]), ("stem", "au", ["image"]),
        ("diff", "au", ["pattern"]), ("cbed", "si", ["pattern"]),
        ("4d", "au", ["datacube", "virtual_image"]), ("ronch", "au", ["pattern"]),
        ("oah", "au", ["hologram"]), ("ltem", "au", ["image"]),
        ("eels", "si", ["spectrum"]), ("eds", "sto", ["spectrum"])]:
    tem.set(mode=mode)
    tem.set(specimen=spec, kV=200, dose=100, realistic=True)
    first = tem.acquire()
    tem.step(1)
    second = tem.acquire()
    tem.set(realistic=False)
    ideal = tem.acquire()
    for key in keys:
        a, b, c = (shot.arrays[key] for shot in (first, second, ideal))
        assert np.ptp(a) > 0 and all(np.isfinite(v).all() for v in (a, b, c))
        pair = not np.array_equal(a, b)
        changed = not np.array_equal(a, c)
        rows.append(dict(mode=mode, specimen=spec, array=key, samples=a.size,
                         pair_changed=pair, ideal_changed=changed))
        if "--check-fix" in sys.argv:
            if mode not in ("oah", "ltem"):  # independent patch 04 covers cached exposures
                assert pair and changed, rows[-1]
            if key == "datacube":
                # In the default unbiased scan CoM must come from the same raw draw.
                weights = a.astype(float).sum(axis=-2)
                total = weights.sum(axis=-1)
                center = np.arange(a.shape[-1]) - a.shape[-1]//2
                com = np.divide(weights @ center, total, out=np.zeros_like(total), where=total > 0)
                np.testing.assert_allclose(com * first.meta["calibration"]["detector_mrad_per_px"],
                                           first.arrays["com_x"], atol=1e-4)
        else:
            assert pair == (mode in ("eds", "eels")), rows[-1]
            assert changed == (mode in ("eds", "eels", "oah", "ltem")), rows[-1]
save(rows)
