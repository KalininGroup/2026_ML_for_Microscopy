"""Brightness of the molecule's edge sites across a tip-height stack.

    python scripts/edge_sites.py data/raw/HRAFM-exp-images/TOAT-Cl-2Br --trim 15
    python scripts/edge_sites.py data/raw/HRAFM-exp-images/TOAT_exp --heights heights_TOAT_exp.csv

--trim N       drop N pixels from every border (scan-line stripe at the frame edge)
--sites N      keep the N strongest outline protrusions (default: all that are found)
--by brightness  pick sites as the brightest spots around the centre instead of outline
               corners; use for TOAT_exp, whose outline is round (give --sites 3)
--rlo F        inner wedge radius as a fraction of the outline radius. For TOAT_exp use 0.75
               to measure the corner positions beyond the rings, comparable to Cl-2Br
--heights CSV  columns frame,height; frame is the number in the file name.
               Without it the x axis is the frame order, with unknown spacing.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from molgenesis.preprocessing.alignment import align_stack
from molgenesis.preprocessing.loading import frame_number, load_folder
from molgenesis.preprocessing.sites import (find_bright_sites, find_sites, foreground,
                                            outline_radius, site_brightness)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--trim", type=int, default=0)
    ap.add_argument("--sites", type=int, default=None)
    ap.add_argument("--heights", default=None)
    ap.add_argument("--rlo", type=float, default=None,
                    help="inner wedge radius as a fraction of the outline radius")
    ap.add_argument("--by", choices=["outline", "brightness"], default="outline")
    a = ap.parse_args()

    paths, frames = load_folder(a.folder)
    if a.trim:
        t = a.trim
        frames = [f[t:-t, t:-t] for f in frames]
    stack, _ = align_stack(frames)

    centre, R = outline_radius(foreground(stack))
    if a.by == "brightness":
        angles, _ = find_bright_sites(stack, centre, R, a.sites or 3)
    else:
        angles, _ = find_sites(R, a.sites)
    if len(angles) == 0:
        raise SystemExit("no outline protrusions found; try --sites or check the mask")
    sites, core, noise, wedges = site_brightness(stack, centre, R, angles, r_lo=a.rlo or (0.3 if a.by == "brightness" else 0.6))

    nums = [frame_number(p) for p in paths]
    if a.heights:
        with open(a.heights, newline="") as fh:
            h = {int(r["frame"]): float(r["height"]) for r in csv.DictReader(fh)}
        x, xlabel = [h[n] for n in nums], "tip height (as in labels)"
    else:
        x, xlabel = list(range(len(paths))), "frame order (spacing unknown)"

    name = Path(a.folder).name
    print(f"{name}: {len(paths)} frames, {len(angles)} sites at angles "
          f"{np.degrees(angles).round(0).astype(int).tolist()} deg")
    print("brightness in noise sigma above background; core = 90th percentile inside 0.5 R")
    print(f"{'frame':>6}{'core':>8}" + "".join(f"{'site' + str(i):>8}" for i in range(len(angles))))
    for k, n in enumerate(nums):
        print(f"{n:>6}{core[k]:>8.1f}" + "".join(f"{v:>8.1f}" for v in sites[k]))

    Path("results").mkdir(exist_ok=True)
    out_csv = Path("results") / f"edge_sites_{name}.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "x", "noise", "core"] + [f"site{i}" for i in range(len(angles))])
        for k, n in enumerate(nums):
            w.writerow([n, x[k], noise[k], core[k], *sites[k]])

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    mid = stack[len(stack) // 2]
    ax[0].imshow(mid, cmap="gray")
    for i, wedge in enumerate(wedges):
        ax[0].contour(wedge, levels=[0.5], colors=f"C{i}")
        ys, xs = np.nonzero(wedge)
        ax[0].text(xs.mean(), ys.mean(), str(i), color=f"C{i}", fontsize=14)
    ax[0].set_title("middle frame, aligned; wedges = sites")
    ax[0].axis("off")
    for i in range(len(angles)):
        ax[1].plot(x, sites[:, i], "o-", label=f"site {i}")
    ax[1].plot(x, core, "k--", label="core")
    ax[1].set(xlabel=xlabel, ylabel="brightness (noise sigma)", title=name)
    ax[1].legend()
    fig.tight_layout()
    out = Path("figures") / f"edge_sites_{name}.png"
    fig.savefig(out, dpi=120)
    print(f"saved {out} and {out_csv}")
    plt.show()


if __name__ == "__main__":
    main()
