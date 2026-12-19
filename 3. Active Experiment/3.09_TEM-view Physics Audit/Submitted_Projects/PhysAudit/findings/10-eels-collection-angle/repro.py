"""Standalone black-box replay for Finding 10. Pass --write to regenerate data.json and figure.png."""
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
    betas = [r["beta_mrad"] for r in rows]
    ax.plot(betas, [r["logratio_tl"] for r in rows], "o-", color="#167769", lw=2.2,
            label="Measured spectrum log-ratio ln(I_tot / I_ZLP)")
    ax.plot(betas, [r["meta_tl"] for r in rows], "s--", color="#c94823", lw=2.0,
            label='Exported meta["calibration"]["t_over_lambda"]')
    ax.set(xscale="log", xlabel="EELS collection semi-angle β (mrad)", ylabel="Relative thickness t / λ",
           title="Si 50 nm at 200 kV • exported t/λ ignores collection semi-angle β")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.savefig(HERE / "figure.png", dpi=180)
    plt.close(fig)


with redirect_stdout(sys.stderr):
    tem = tk.connect()

rows = []
for beta in (5, 10, 20, 50, 100):
    tem.set(mode="eels", specimen="si", realistic=False, eels_range="low",
            eels_dispersion=0.25, thickness_nm=50, kV=200, eels_beta_mrad=beta,
            eels_detector="direct", eels_current_pA=1)
    a = tem.acquire()
    S = np.asarray(a.arrays["spectrum"], float)
    c = a.meta["calibration"]
    E = c["energy_start_eV"] + np.arange(len(S)) * c["energy_eV_per_channel"]
    zl = float(S[(E > -4) & (E < 3.5)].sum())
    tot = float(S[E > -4].sum())
    tl = float(np.log(tot / zl))
    meta_tl = float(c["t_over_lambda"])
    rows.append(dict(beta_mrad=beta, logratio_tl=tl, meta_tl=meta_tl,
                     rel_discrepancy=meta_tl / tl - 1.0))

if "--check-fix" in sys.argv:
    assert abs(rows[-1]["rel_discrepancy"]) < 0.08, rows[-1]
else:
    assert abs(rows[-1]["rel_discrepancy"]) > 0.20 and abs(rows[-1]["meta_tl"] - rows[0]["meta_tl"]) < 1e-6, rows
save(rows)
