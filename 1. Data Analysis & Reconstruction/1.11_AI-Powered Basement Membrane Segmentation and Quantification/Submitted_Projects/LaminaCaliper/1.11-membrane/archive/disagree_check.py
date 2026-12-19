"""Visual check: 12 real profiles where rule (a) and rule (b) disagree by
more than 10 nm (both readable). Chosen at random (seed 0), round-robin over
the 8 finer TEM images. For each: profile with both rules' lines, next to the
clean-image crop with the profile line and the four positions drawn.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

import separation as sep
from profile_check import OUT
from profile_all import CASES
from sens_window import prepare

N_SHOW = 12
CROP_NM = 700
rng = np.random.default_rng(0)


def pick():
    a = pd.read_csv(OUT / "separation_rulea_v2.csv")
    b = pd.read_csv(OUT / "separation_ruleb.csv")
    m = a.merge(b, on=["image", "idx"], suffixes=("_a", "_b"))
    m = m[m.readable_a & m.readable_b & ((m.sep_a - m.sep_b).abs() > 10)
          & m.image.str.startswith("TEM") & (m.image != "TEM 05")]
    pools = {k: list(rng.permutation(g.index)) for k, g in m.groupby("image")}
    chosen, names = [], sorted(pools)
    while len(chosen) < N_SHOW:
        for k in names:
            if pools[k] and len(chosen) < N_SHOW:
                chosen.append(pools[k].pop())
    return m.loc[chosen].reset_index(drop=True)


def main():
    sel = pick()
    cases = {c[0]: c for c in CASES}
    cache = {}
    for i, r in sel.iterrows():
        if r.image not in cache:
            cache[r.image] = prepare(cases[r.image])
        d = cache[r.image]
        k = int(r.idx)
        ro, prof, s = d["rows"][k], d["profs"][k], d["sg"][k]
        px = d["px"]
        y = np.interp(s * sep.GRID, d["t_nm"], prof)
        sm = ndi.gaussian_filter1d(y, px)
        n = np.array([ro["normal_r"], ro["normal_c"]]) * s   # oriented direction
        p0 = np.array([ro["row"], ro["col"]], float)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6),
                                       gridspec_kw=dict(width_ratios=[1.3, 1]))
        ax1.plot(sep.GRID, y, color="0.7", lw=0.8, label="raw profile")
        ax1.plot(sep.GRID, sm, color="k", lw=1.4, label="smoothed (σ = 1 px)")
        for rule, col, ls in (("a", "tab:red", "-"), ("b", "tab:blue", "--")):
            for side in ("left", "right"):
                ax1.axvline(r[f"t_{side}_{rule}"], color=col, ls=ls, lw=1.8,
                            label=f"rule ({rule}): SEP {r[f'sep_{rule}']:.0f} nm" if side == "left" else None)
        ax1.axvspan(-150, -10, color="0.95", zorder=0)
        ax1.axvspan(10, 150, color="0.95", zorder=0)
        ax1.set_xlabel("position across membrane (nm); grey = search window")
        ax1.set_ylabel("grey level")
        ax1.legend(frameon=False, fontsize=8)
        ax1.set_title(f"{r.image} ({px} nm/px), point {k}")

        h = int(round(CROP_NM / px / 2))
        r0, c0 = int(round(p0[0])), int(round(p0[1]))
        img = d["img"]
        crop = img[max(r0 - h, 0):r0 + h + 1, max(c0 - h, 0):c0 + h + 1]
        oy, ox = max(r0 - h, 0), max(c0 - h, 0)
        ax2.imshow(crop, cmap="gray", interpolation="none", vmin=0, vmax=255)
        L = 300 / px
        ax2.plot([p0[1] - ox - L * n[1], p0[1] - ox + L * n[1]],
                 [p0[0] - oy - L * n[0], p0[0] - oy + L * n[0]], color="yellow", lw=0.6)
        ax2.plot(p0[1] - ox - L * n[1], p0[0] - oy - L * n[0], "o", color="yellow", ms=4)
        for rule, col, mk in (("a", "tab:red", "o"), ("b", "tab:blue", "s")):
            for side in ("left", "right"):
                t = r[f"t_{side}_{rule}"] / px
                ax2.plot(p0[1] - ox + t * n[1], p0[0] - oy + t * n[0], mk, mfc="none",
                         mec=col, mew=1.6, ms=9 if rule == "a" else 7)
        ax2.set_title("crop 700 nm; yellow = profile, dot = left end\n"
                      "red circles = rule (a), blue squares = rule (b)", fontsize=9)
        ax2.set_axis_off()
        fig.tight_layout()
        fig.savefig(OUT / f"disagree_{i+1:02d}.png", dpi=130)
        plt.close(fig)
        print(f"disagree_{i+1:02d}: {r.image} point {k}: a {r.sep_a:.0f} nm "
              f"({r.t_left_a:.0f}/{r.t_right_a:+.0f}), b {r.sep_b:.0f} nm "
              f"({r.t_left_b:.0f}/{r.t_right_b:+.0f})")


if __name__ == "__main__":
    main()
