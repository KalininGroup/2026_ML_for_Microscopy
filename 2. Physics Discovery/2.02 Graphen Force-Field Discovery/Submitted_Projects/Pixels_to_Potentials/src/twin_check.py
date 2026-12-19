"""Same-pipeline check on the digital twin (src/twin_movie.py).

Runs on the twin exactly the analyses used on the real movie and compares:
  - per-atom Gaussian fits of the Si-C bond (src/bond.py)
  - the pixel-level image fit (src/image_fit.py)
The twin's true projected Si-C length is known (our law: 1.553 A), so each
method's bias in a realistic setting (real atom layout, holes, contamination,
measured noise) is measured and can be removed from the real-data value.
Also compares the per-bond scatter: the twin contains only image noise, so any
extra scatter in the real data is real variation (or something the twin lacks).

Expects: results/bond.json, results/image_fit.json (real) and the same two files
in <twin_out> (e.g. results/twin, from running bond.py and image_fit.py on the twin data).
Writes results/twin_check.json and figures/fig16_twin_check.png.

Usage: python src/twin_check.py <data_dir> <twin_data_dir> <twin_out> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORANGE, BLUE, GREY = "#E07B39", "#3B6FB6", "0.45"


def spread(bond_g):
    out = {}
    for e in ("env0", "env1", "env2"):
        d = bond_g[e]; out[e] = dict(mean=d["Si_C_A"], sd=d["err_A"] * np.sqrt(d["n_bonds"]), n=d["n_bonds"])
    return out


def main(data_dir, twin_dir, twin_out, out_dir):
    truth = json.loads((out_dir / "results" / "twin_movie.json").read_text())["L1_law_A"]
    rb = json.loads((out_dir / "results" / "bond.json").read_text())
    tb = json.loads((twin_out / "bond.json").read_text())
    ri = json.loads((out_dir / "results" / "image_fit.json").read_text())
    ti = json.loads((twin_out / "image_fit.json").read_text())
    boot = json.loads((out_dir / "results" / "image_fit_bootstrap.json").read_text())
    bias_g = tb["G"]["Si_C_all_A"] - truth
    bias_i = ti["L1_A"] - truth
    rs, ts = spread(rb["G"]), spread(tb["G"])
    sd_r = np.sqrt(np.average([v["sd"] ** 2 for v in rs.values()], weights=[v["n"] for v in rs.values()]))
    sd_t = np.sqrt(np.average([v["sd"] ** 2 for v in ts.values()], weights=[v["n"] for v in ts.values()]))
    res = dict(
        twin_truth_L1_A=truth,
        gaussian_fits=dict(twin_A=tb["G"]["Si_C_all_A"], bias_A=bias_g, real_A=rb["G"]["Si_C_all_A"],
                           real_corrected_A=rb["G"]["Si_C_all_A"] - bias_g, real_err_A=rb["G"]["Si_C_all_err_A"]),
        pixel_fit=dict(twin_A=ti["L1_A"], bias_A=bias_i, real_A=ri["L1_A"], real_corrected_A=ri["L1_A"] - bias_i,
                       real_err_A=boot["L1_sd_A"]),
        provided_coordinates=dict(real_A=rb["P"]["Si_C_all_A"], twin_A=tb["P"]["Si_C_all_A"],
                                  note="the twin reuses the provided labels as its layout, so this row is not a test"),
        per_bond_scatter_A=dict(real=float(sd_r), twin_noise_only=float(sd_t),
                                extra_real=float(np.sqrt(max(sd_r ** 2 - sd_t ** 2, 0)))),
        cc_mean_A=dict(real=rb["G"]["C_C_mean_A"], twin=tb["G"]["C_C_mean_A"]),
    )
    (out_dir / "results" / "twin_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # figure: still of real vs twin, then bias calibration, then scatter
    real = np.load(data_dir / "3DStack13-1-exp.npy")[15, 128:384, 128:384, 0]
    tw = np.load(twin_dir / "3DStack13-1-exp.npy")[15, 128:384, 128:384, 0]
    fig = plt.figure(figsize=(15, 4.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.25, 1.1])
    for j, (im, t) in enumerate(((real, "real microscope (frame 16)"), (tw, "digital twin from our law"))):
        a = fig.add_subplot(gs[j]); a.imshow(im, cmap="gray", vmin=0.02, vmax=0.35); a.axis("off"); a.set_title(t, fontsize=10)
    ax = fig.add_subplot(gs[2])
    names = ["per-atom\nGaussian fits", "pixel-level\nfit (ML)"]
    tw_v = [tb["G"]["Si_C_all_A"], ti["L1_A"]]
    re_v = [rb["G"]["Si_C_all_A"], ri["L1_A"]]
    re_c = [res["gaussian_fits"]["real_corrected_A"], res["pixel_fit"]["real_corrected_A"]]
    re_e = [rb["G"]["Si_C_all_err_A"], boot["L1_sd_A"]]
    x = np.arange(2)
    ax.axhline(truth, color=BLUE, ls="--", lw=1, label=f"twin truth {truth:.3f} Å")
    ax.scatter(x - 0.15, tw_v, color=BLUE, s=60, label="measured on twin", zorder=3)
    ax.errorbar(x + 0.15, re_v, yerr=re_e, fmt="o", color="0.6", capsize=3, label="measured on real")
    ax.errorbar(x + 0.3, re_c, yerr=re_e, fmt="o", color=ORANGE, capsize=3, label="real, bias removed")
    ax.set_xticks(x, names); ax.set_ylabel("projected Si–C (Å)"); ax.set_xlim(-0.6, 1.6)
    ax.set_title("same pipeline on twin and real:\neach method's bias measured on the twin", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[3])
    ax.bar([0, 1], [sd_t, sd_r], color=[BLUE, ORANGE], width=0.6)
    ax.set_xticks([0, 1], ["twin\n(image noise only)", "real"]); ax.set_ylabel("scatter of single Si–C bonds (Å)")
    ax.set_title(f"real bonds scatter {sd_r / sd_t:.1f}× more than noise explains\n"
                 f"extra ≈ {res['per_bond_scatter_A']['extra_real']:.2f} Å per bond", fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig16_twin_check.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
