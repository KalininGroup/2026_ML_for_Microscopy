"""Draw the benchmark images: for each condition, the sample's Truth, the twin-default Height,
the chosen challenge's Height and its MaxForce map.
    py -3.14 scripts/plot_images.py            (challenge 1 -> figures/c1_images.png)
    py -3.14 scripts/plot_images.py c3         (any of c1..c4)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "bench"
FIG = ROOT / "figures"


def grid(res, ch, d="Trace"):
    a = np.array([l["data"][ch][d] for l in res["lines"]], float)
    return a


def level(a):
    return a - np.nanmedian(a, axis=1, keepdims=True)        # line-by-line flatten


NAMES = {"c1": "best image under a maximum force", "c2": "stable repulsive mode at the lowest force",
         "c3": "fastest attractive-mode scan", "c4": "self-tuning feedback"}


def ours_title(which, r):
    s = r["score"]
    head = f"{which.upper()}: err {s['feedback_err_nm']:.2f} nm, Fmax {s['fmax_nN']:.2f} nN"
    if which == "c3":
        head = (f"C3: {r.get('final_rate', 1):.2f} Hz, {s['scan_seconds']:.0f} s/frame, "
                f"err {s['feedback_err_nm']:.2f} nm")
    elif which == "c4":
        head += f", gain {r['choice']['gain']:.1f}"
    return head


def main(which="c1"):
    conds = sorted({f.stem.rsplit("_", 1)[0] for f in BENCH.glob(f"*_{which}.json")})
    phase = which in ("c2", "c3")              # the regime is what these two are judged on
    ncol = 5 if phase else 4
    fig, axs = plt.subplots(len(conds), ncol, figsize=(2.75 * ncol, 2.3 * len(conds)))
    for row, c in zip(np.atleast_2d(axs), conds):
        ours = json.loads((BENCH / f"{c}_{which}.json").read_text())
        base = json.loads((BENCH / f"{c}_default.json").read_text())
        truth = level(grid(ours, "Truth")) * 1e9
        lo, hi = np.nanpercentile(truth, [1, 99])
        pad = 0.15 * (hi - lo)
        ext = [0, ours["scan"]["scan_size"] * 1e6] * 2
        s_o, s_b = ours["score"], base["score"]
        flim = ours.get("f_max")
        panels = [
            (truth, "Truth (sample)", "viridis", (lo - pad, hi + pad)),
            (level(grid(base, "Height")) * 1e9,
             f"twin defaults: err {s_b['feedback_err_nm']:.2f} nm, Fmax {s_b['fmax_nN']:.0f} nN", "viridis",
             (lo - pad, hi + pad)),
            (level(grid(ours, "Height")) * 1e9, ours_title(which, ours), "viridis", (lo - pad, hi + pad)),
            (grid(ours, "MaxForce") * 1e9,
             f"{which.upper()} MaxForce" + (f" (limit {flim*1e9:.0f} nN)" if flim else ""), "magma",
             (0, flim * 1e9 if flim else np.nanpercentile(grid(ours, "MaxForce") * 1e9, 99.5))),
        ]
        if phase:
            panels.append((grid(ours, "Phase"),
                           f"{which.upper()} phase: {100*s_o['phase_rep_frac']:.1f} % rep, "
                           f"{100*s_o['phase_att_frac']:.1f} % att", "RdBu_r", (30, 150)))
        for ax, (img, title, cmap, (vmin, vmax)) in zip(row, panels):
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, origin="lower", aspect="auto")
            ax.set_title(title, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=6)
            cb.set_label("nN" if "MaxForce" in title else "deg" if "phase" in title else "nm", fontsize=6)
        p = ours["condition"]["params"]
        row[0].set_ylabel(f"{c}\n{p['depth']*1e9:.0f} nm, R {p['tip_radius']*1e9:.0f} nm", fontsize=8)
    fig.suptitle(f"Challenge {which[1]}: {NAMES[which]}. Final images (1 µm, 128 × 32, trace) vs the "
                 f"twin's default set-up" + ("; phase < 90° = repulsive (blue), > 90° = attractive (red)"
                                            if phase else ""), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    FIG.mkdir(exist_ok=True)
    out = FIG / f"{which}_images.png"
    fig.savefig(out, dpi=140)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "c1")
