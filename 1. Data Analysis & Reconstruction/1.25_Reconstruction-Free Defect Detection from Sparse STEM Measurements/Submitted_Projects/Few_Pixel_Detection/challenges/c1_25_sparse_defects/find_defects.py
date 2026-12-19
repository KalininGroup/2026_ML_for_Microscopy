"""One image in, three things out: defect list, dose map, one figure.
    python find_defects.py IMAGE [--truth BOXES.txt] [--out FOLDER] [--pixel-pm 20.6] [--current-pA 35] [--dwell-us 20]
The image is a complete atomic-resolution scan of WSe2 (1024 x 1024 pixels are used, from the centre). The program plays the microscope on it: it reads 1 % random pixels,
finds the lattice, sends the beam only to the selenium sites, and stops at each site when the answer is clear. The search never reads the rest of the image; only the check of the input does.
It refuses an image without a lattice, with a lattice that is not hexagonal, or with rows that are not 13.78 pixels apart (WSe2 at 20.6 pm per pixel), and warns when brightness,
the contrast between the two atoms or the number of defects are outside what the calibration images show. It cannot recognise the material by itself.
With --truth (centres in the YOLO format of the data set) the figure also says how many defects are right and missed."""
import argparse, csv, pathlib
import numpy as np
from PIL import Image
import scan
from scan import *

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("image"); a.add_argument("--truth"); a.add_argument("--out", default="defects_out"); a.add_argument("--pixel-pm", type=float, default=PM)
a.add_argument("--current-pA", type=float, default=35.); a.add_argument("--dwell-us", type=float, default=20.); a.add_argument("--seed", type=int, default=0); a.add_argument("--match-brightness", action="store_true", help="rescale grey levels to the calibration images (mean 56, standard deviation 22.6); always done for 16- and 32-bit files")


def contrast(o):
    """Brightness of the weaker atom over that of the stronger one, both above the empty centre of the cell, in the fitted perfect crystal."""
    c, g, u, G, K = o["model"].parts; _, _, se, w = perfect(o["p"], o["v"], G); m = len(HARM); z = lambda q: (lambda a: np.cos(a) @ c[1:m+1] + np.sin(a) @ c[m+1:])(2 * np.pi * HARM @ q); hole = z(2 * se - w); return (z(se) - hole) / (z(w) - hole)


def picture(I, o, vac, unclear, truth, dose, A, file):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10}); ink, grey, blue, orange = "#191919", "#666666", "#257de0", "#f47230"; nm = A.pixel_pm / 1000; S = N * nm
    fig, ax = plt.subplots(1, 3, figsize=(13, 5.1), dpi=140, gridspec_kw=dict(width_ratios=[1, 1, .62], left=.012, right=.985, top=.79, bottom=.12, wspace=.06)); share = o["share"]
    g = np.stack(np.meshgrid(np.arange(140, 900, 60), np.arange(140, 900, 60)), -1).reshape(-1, 2); i = np.argmax([np.sum((np.abs(vac - c) < 125).all(1)) for c in g]); r0, c0 = g[i] - 130      # the 260-pixel window with most vacancies
    z = slice(r0, r0 + 260), slice(c0, c0 + 260); ext = (0, 260 * nm, 260 * nm, 0); p = lambda x: ((x[:, 1] - c0) * nm, (x[:, 0] - r0) * nm)
    inside = lambda x: x[((x > [r0 + 4, c0 + 4]) & (x < [r0 + 256, c0 + 256])).all(1)]
    cm = LinearSegmentedColormap.from_list("dose", ["#f4f7fb", "#9cc4f0", "#257de0", "#0c3566"]); im = ax[0].imshow(dose[z], cmap=cm, extent=ext, vmin=0, vmax=.6); ax[0].set_title("Where the beam went", loc="left", color=ink, fontsize=11)
    cb = fig.colorbar(im, cax=ax[0].inset_axes([.1, -.045, .8, .025]), orientation="horizontal"); cb.set_label("dose, share of a full scan", color=grey, fontsize=9); cb.outline.set_visible(False); cb.set_ticks([0, .2, .4, .6], labels=["0", "20 %", "40 %", "60 %"])
    ax[1].imshow(I[z], cmap="gray", extent=ext, vmin=np.quantile(I, .01), vmax=np.quantile(I, .998)); ax[1].scatter(*p(inside(vac)), s=210, facecolors="none", edgecolors=orange, linewidths=2); ax[1].set_title("What it found (full image only for comparison)", loc="left", color=ink, fontsize=11)
    ax[1].plot([.25, 1.25], [260 * nm - .2] * 2, color="white", lw=3); ax[1].text(.75, 260 * nm - .3, "1 nm", color="white", ha="center", va="bottom")
    if truth is not None:
        hit = match(vac, truth) >= 0; missed = truth[cKDTree(vac).query(truth)[0] > 5]; ax[1].scatter(*p(inside(missed)), s=90, marker="x", color="#ffd400", linewidths=2)
    for x in ax[:2]: x.set_xticks([]); x.set_yticks([]); [s.set_visible(False) for s in x.spines.values()]
    local = at(dose, o["x"]).mean(); y = [2, 1, 0]; v = [100, 100 * local, 100 * share]; ax[2].barh(y, v, color=["#c8c8c8", blue, blue], height=.5); ax[2].set_yticks([]); ax[2].set_xticks([]); ax[2].set_xlim(0, 128); [s.set_visible(False) for s in ax[2].spines.values()]
    for q, w, t in zip(y, v, ("full scan", "aimed: on selenium (100 pm beam)", "aimed: electrons in total")): ax[2].text(0, q + .31, t, color=grey, va="bottom", fontsize=9.5); ax[2].text(w + 2, q, f"{w:.0f} %" if w >= 10 else f"{w:.1f} %", va="center", color=ink, fontsize=13, fontweight="bold")
    ax[2].set_ylim(-.5, 2.75); ax[2].set_title("What it cost", loc="left", color=ink, fontsize=11)
    fig.text(.012, .925, f"{len(vac)} missing selenium atoms reported with {100 * share:.1f} % of the electrons of a full scan", fontsize=16, fontweight="bold", color=ink)
    t = f"Beam played on a stored image.  Orange: reported vacancy" + (f";  yellow cross: missed.  Whole image: {hit.sum()} of {len(vac)} reports are right, {len(missed)} of {len(truth)} marked defects missed" if truth is not None else f".  Whole image: {len(o['x'])} sites visited, {unclear.sum()} reports still uncertain"); fig.text(.012, .872, t, fontsize=10.5, color=grey); fig.savefig(file); plt.close(fig)


if __name__ == "__main__":
    A = a.parse_args(); im = Image.open(A.image); deep = im.mode.startswith(("I", "F")); I = np.array(im if deep else im.convert("L")).astype(np.float32); h, w = I.shape
    if min(h, w) < N: raise SystemExit(f"The image must have at least {N} x {N} pixels, this one has {h} x {w}.")
    r, c = (h - N) // 2, (w - N) // 2; I = I[r:r + N, c:c + N]; truth = None
    if A.match_brightness or deep: I = (I - I.mean()) / I.std() * 22.6 + 56
    if A.truth: b = np.loadtxt(A.truth, ndmin=2); truth = b[:, [2, 1]] * [h, w] - [r, c]
    f = np.fft.fftfreq(N); F = np.abs(np.fft.fft2((I - I.mean()) * np.hanning(N)[:, None] * np.hanning(N))); rr = np.hypot(f[:, None], f[None]); ring = F[(rr > .04) & (rr < .09)]
    if ring.max() < 12 * np.median(ring): raise SystemExit("No crystal lattice with rows 11 to 25 pixels apart was seen. The pixel size must be close to 20 pm.")
    if abs(I.mean() - 56) > 15 or abs(I.std() - 22.6) > 7: print("Warning: brightness or contrast differ from the calibration images; try --match-brightness and check the result by eye.")
    P = np.argwhere(np.ones((N, N), bool)); G = lattice(P, I.ravel()); n = np.linalg.norm(G, axis=1); spot = np.abs(np.exp(-2j * np.pi * P @ np.array([G[0], G[1], G[0] + G[1]]).T).T @ (I.ravel() - I.mean()))
    if spot.min() < .3 * spot.max(): raise SystemExit("The lattice is not hexagonal: one of the three sets of rows of WSe2 seen from above is missing or weak. The tool does not apply.")
    if np.abs(1 / n / PITCH - 1).max() > .02 or abs(A.pixel_pm / PM - 1) > .02:
        raise SystemExit(f"Rows are {1 / n.mean():.2f} pixels apart; the method is calibrated for {PITCH} (WSe2 at {PM:.1f} pm per pixel). If this is WSe2, its pixels are {284.2 * n.mean():.1f} pm (or {284.2 * n.mean() / 3 ** .5:.1f} pm, if a finer set of rows was seen): resample the image to {PM:.1f} pm. If not, the tool does not apply.")
    o = two_pass(I, A.seed); limit = -5.8; k = o["l"] >= limit; x, l = o["x"][k], o["l"][k]; e = spots(o["hit"]); D = e * A.current_pA * 1e-12 * A.dwell_us * 1e-6 / 1.602e-19 / (A.pixel_pm / 100) ** 2; depth = score(o["p"], o["v"], o["x"], o["model"])[0][k]
    ratio = contrast(o)
    if not .65 < ratio < .85: print(f"Warning: the weaker atom has {ratio:.2f} of the contrast of the stronger one, the calibration images 0.71 to 0.78. Another material, stacking or detector? Do not trust the list.")
    if k.mean() > .06: print(f"Warning: {100 * k.mean():.0f} % of the sites are reported, the calibration images have 3 to 4 %. Do not trust the list without a check by eye.")
    out = pathlib.Path(A.out); out.mkdir(parents=True, exist_ok=True); unclear = l < 3
    with open(out / "defects.csv", "w", newline="") as fh:
        q = csv.writer(fh); q.writerow(["row_px", "column_px", "y_nm", "x_nm", "log_odds", "depth_relative_to_typical", "dose_e_per_A2", "answer"])
        for s, b, t, dd in zip(x, l, depth, at(D, x)): q.writerow([f"{s[0] + r:.1f}", f"{s[1] + c:.1f}", f"{(s[0] + r) * A.pixel_pm / 1000:.3f}", f"{(s[1] + c) * A.pixel_pm / 1000:.3f}", f"{b:.1f}", f"{t:.2f}", f"{dd:.0f}", "vacancy" if b >= 3 else "probable"])
    np.save(out / "dose_map_e_per_A2.npy", D.astype(np.float32)); picture(I, o, x, unclear, truth, e, A, out / "defects.png")
    print(f"{len(x)} vacancies ({unclear.sum()} only probable) at {len(o['x'])} selenium sites; {100 * o['share']:.2f} % of the electrons of the full scan; mean dose at a selenium site {at(D, o['x']).mean():.0f} e/A2 against {A.current_pA * 1e-12 * A.dwell_us * 1e-6 / 1.602e-19 / (A.pixel_pm / 100) ** 2:.0f}. Files in {out}/")
