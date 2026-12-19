"""Standalone black-box replay for Finding 09. Pass --write to regenerate data.json and figure.png."""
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


def save(rows):
    print(json.dumps(rows, indent=2, allow_nan=False))
    if "--write" not in sys.argv:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (HERE / "data.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    ts = [r["T_K"] for r in rows]
    ax.plot(ts, [r["I200_rel"] for r in rows], "o-", color="#c94823", lw=2.2, label="TEM-view Au (200) intensity")
    ax.plot(ts, [r["I220_rel"] for r in rows], "s-", color="#285493", lw=2.0, label="TEM-view Au (220) intensity")
    ax.axhline(1.0, color="#6b7280", ls="--", lw=1.2, label="Upper bound (must damp below 1.0)")
    ax.set(xlabel="Specimen temperature (K)", ylabel="Intensity relative to 10 K",
           title="Au [001] SAED intensity vs. temperature • Bragg spots brighten on heating")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.savefig(HERE / "figure.png", dpi=180)
    plt.close(fig)


with redirect_stdout(sys.stderr):
    tem = tk.connect()

yy, xx = np.mgrid[0:256, 0:256]
a0 = 4.078
temps = [(10, "lhe"), (100, "ln2"), (300, "room"), (600, "heat"), (900, "heat")]
raw = []
for T, holder in temps:
    tem.set(mode="diff", realistic=False, specimen="au", thickness_nm=2.0,
            zone_axis=[0, 0, 1], holder=holder, temperature_K=T, camera_length_mm=1000)
    a = tem.acquire()
    p = np.asarray(a.arrays["pattern"], float)
    kp = a.meta["calibration"]["k_per_px_invA"]
    d2 = 2 / (kp * a0)
    i200 = float(p[np.hypot(xx - (127.5 + d2), yy - 127.5) < 9].sum())
    i220 = float(p[np.hypot(xx - (127.5 + d2), yy - (127.5 + d2)) < 9].sum())
    raw.append((T, holder, i200, i220))

base200, base220 = raw[0][2], raw[0][3]
rows = [
    dict(T_K=T, holder=h, I200=i200, I220=i220, I200_rel=i200 / base200, I220_rel=i220 / base220,
         ln_I200_ratio=float(np.log(i200 / base200)))
    for T, h, i200, i220 in raw
]
if "--check-fix" in sys.argv:
    assert rows[-1]["I200_rel"] < 1.0, rows[-1]
else:
    assert rows[-1]["I200_rel"] > 1.15, rows[-1]
save(rows)
