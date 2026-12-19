"""Data figures for the slides (Challenge 1.25, EMSeek WSe2). Plain matplotlib, runs on a laptop.

Usage, from the folder that holds image/, label/ and bbox/ (or give that folder as an argument):
    python make_data_figures.py                      # data in this folder or in emseek/atomic_defects/WSe2
    python make_data_figures.py path/to/WSe2         # data somewhere else
Writes to data_figures/ : data_overview.png, label_gallery.png, measured_pixels.png,
measured_pixels_<pct>.png (one square picture per sampling level, for slides) and data_summary.txt.
Only files are read; nothing is changed in the data folder.
"""
import sys, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import label as cc_label, find_objects

INK, PAPER, TEAL, ORANGE, SOFT = "#14213D", "#F7F6F2", "#0B6E99", "#A9521A", "#4A5568"
SLIDE_W = 13.33                       # inches: a 16:9 slide; smallest text 18 pt at that width
plt.rcParams.update({"font.size": 22, "axes.titlesize": 22, "axes.labelsize": 22, "xtick.labelsize": 18,
                     "ytick.labelsize": 18, "legend.fontsize": 20, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight"})

def find_data(arg=None):
    for p in ([Path(arg)] if arg else []) + [Path("."), Path("emseek/atomic_defects/WSe2"), Path("WSe2")]:
        if all((p/d).is_dir() for d in ("image", "label", "bbox")): return p
    sys.exit("No folder with image/, label/ and bbox/ found. Give its path: python make_data_figures.py path/to/WSe2")

def colour_name(rgb):
    names = {(0, 0, 255): "blue", (0, 255, 0): "green", (255, 0, 0): "red", (255, 255, 0): "yellow", (255, 0, 255): "magenta", (0, 255, 255): "cyan"}
    return names.get(tuple(int(c) for c in rgb), "#%02x%02x%02x" % tuple(int(c) for c in rgb))

def label_spots(path):
    """Coloured spots in a label PNG: list of (x, y, colour_rgb). The commonest colour is the background."""
    m = np.asarray(Image.open(path).convert("RGB")).astype(int)
    vals, cnt = np.unique(m.reshape(-1, 3), axis=0, return_counts=True); out = []
    for k in np.argsort(-cnt)[1:]:
        lab, _ = cc_label((m == vals[k]).all(-1), np.ones((3, 3)))
        for j, sl in enumerate(find_objects(lab), 1):
            yy, xx = np.nonzero(lab[sl] == j)
            if len(yy) >= 5: out.append((xx.mean()+sl[1].start, yy.mean()+sl[0].start, tuple(vals[k])))
    return out

def load(D):
    rows = []
    for f in sorted((D/"image").glob("*.png"), key=lambda p: (len(p.stem), p.stem)):
        img = np.asarray(Image.open(f).convert("L")).astype("f4"); h, w = img.shape
        bfile = D/"bbox"/f"{f.stem}.txt"; lfile = D/"label"/f"{f.stem}.png"
        boxes = [list(map(float, l.split()[:5])) for l in bfile.read_text().splitlines() if len(l.split()) >= 5] if bfile.exists() else []
        spots = label_spots(lfile) if lfile.exists() else []
        defects = []
        for c, x, y, bw, bh in boxes:                    # bbox centre; type = colour of the nearest label spot (within 2 px)
            x, y = x*w, y*h; col = None
            if spots:
                d = [np.hypot(sx-x, sy-y) for sx, sy, _ in spots]; k = int(np.argmin(d))
                if d[k] <= 2: col = spots[k][2]
            defects.append(dict(x=x, y=y, side=(bw*w+bh*h)/2, colour=colour_name(col) if col is not None else "no colour match"))
        rows.append(dict(stem=f.stem, img=img, defects=defects))
    return rows

def fig_overview(rows):
    n_img = len(rows); per = np.array([len(r["defects"]) for r in rows])
    allD = [d for r in rows for d in r["defects"]]; sides = np.array([d["side"] for d in allD])
    types = {}
    for d in allD: types[d["colour"]] = types.get(d["colour"], 0) + 1
    names = sorted(types, key=lambda k: -types[k])
    fig, ax = plt.subplots(1, 3, figsize=(SLIDE_W, 5.2), gridspec_kw=dict(wspace=0.6))
    ax[0].hist(per, bins=min(20, max(5, len(set(per)))), color=TEAL, edgecolor="white")
    ax[0].set_xlabel("labelled defects per image"); ax[0].set_ylabel("images")
    ax[0].set_title(f"Defects per image (n = {n_img})", fontsize=20)
    ax[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
    if np.ptp(per) == 0: ax[0].set_xticks([per[0]])           # all images have the same count
    y = np.arange(len(names)); ax[1].barh(y, [types[k] for k in names], color=[TEAL, ORANGE, SOFT, INK][:len(names)] + [SOFT]*(len(names)-4))
    ax[1].set_yticks(y, [f"{k} in labels" for k in names]); ax[1].invert_yaxis(); ax[1].set_xlabel("defects (all images)")
    for yi, k in zip(y, names): ax[1].text(types[k], yi, f"  {types[k]:,}", va="center", fontsize=18, color=INK)
    ax[1].set_xlim(0, max(types.values())*1.35); ax[1].set_title("Defect types", fontsize=20)
    ax[2].hist(sides, bins=np.arange(sides.min()-0.5, sides.max()+1.5, 1) if np.ptp(sides) < 30 else 20, color=SOFT, edgecolor="white")
    ax[2].set_xlabel("label box side (px)"); ax[2].set_ylabel("defects")
    ax[2].set_title("Label box size", fontsize=20)
    for a in ax: a.margins(x=0.04)
    summary = [f"images: {n_img}", f"image sizes: {sorted({str(r['img'].shape) for r in rows})}",
               f"labelled defects: {len(allD)} (per image: min {per.min()}, median {np.median(per):.0f}, max {per.max()})",
               "defects per label colour: " + ", ".join(f"{k} {types[k]}" for k in names),
               f"label box side: median {np.median(sides):.1f} px (min {sides.min():.1f}, max {sides.max():.1f})"]
    return fig, summary, names

def fig_gallery(rows, names, tile=256, n=6):
    """Crops with labelled defects marked. Prefers crops that show the rarest label colour."""
    rare = names[-1] if len(names) > 1 else None; picks = []
    for r in rows:
        H, W = r["img"].shape
        for y0 in range(0, H-tile+1, tile):
            for x0 in range(0, W-tile+1, tile):
                ds = [d for d in r["defects"] if x0 <= d["x"] < x0+tile and y0 <= d["y"] < y0+tile]
                picks.append((sum(d["colour"] == rare for d in ds), len(ds), r["stem"], y0, x0, ds, r["img"]))
    picks.sort(key=lambda p: (-p[0], -p[1])); chosen, used = [], set()
    for p in picks:                                      # at most one crop per image
        if p[2] not in used: chosen.append(p); used.add(p[2])
        if len(chosen) == n: break
    shown = {"blue": "#5AB4FF", "green": "#35D07F", "red": "#FF6B6B", "yellow": "#FFE066", "magenta": "#F78CFF", "cyan": "#7FF5F0"}
    marker = {k: m for k, m in zip(names, ["o", "s", "D", "^", "v", "P"])}; colr = {k: shown.get(k, "#F2A65A") for k in names}
    fig, ax = plt.subplots(2, 3, figsize=(SLIDE_W, 9.6), gridspec_kw=dict(wspace=0.05, hspace=0.18))
    for a, (_, nd, stem, y0, x0, ds, img) in zip(ax.ravel(), chosen):
        t = img[y0:y0+tile, x0:x0+tile]; a.imshow(t, cmap="gray", vmin=np.percentile(t, 1), vmax=np.percentile(t, 99.5))
        for k in names:
            pts = [(d["x"]-x0, d["y"]-y0) for d in ds if d["colour"] == k]
            if pts: a.plot(*np.array(pts).T, marker[k], mfc="none", mec=colr[k], ms=16, mew=2.5, ls="none")
        a.set_title(f"image {stem} (x={x0}, y={y0})", fontsize=18); a.axis("off")
    for a in ax.ravel()[len(chosen):]: a.axis("off")
    handles = [plt.Line2D([], [], marker=marker[k], mfc="none", mec=colr[k], mew=2.5, ms=16, ls="none", label=f"{k} in labels") for k in names]
    leg = fig.legend(handles=handles, loc="lower center", ncol=len(names), frameon=True, bbox_to_anchor=(0.5, -0.02))
    leg.get_frame().set_facecolor(INK); [tx.set_color(PAPER) for tx in leg.get_texts()]
    return fig

def measured(tile, frac, seed):
    order = np.random.default_rng(seed).permutation(tile.size); m = np.zeros(tile.size, bool); m[order[:int(round(frac*tile.size))]] = True
    return m.reshape(tile.shape)

def fig_measured(rows, fracs=(0.01, 0.05, 0.20, 0.50), tile=128):
    r = max(rows, key=lambda r: len(r["defects"])); img = r["img"]
    ds = np.array([[d["x"], d["y"]] for d in r["defects"]]) if r["defects"] else np.zeros((0, 2))
    best, y0, x0 = -1, 0, 0                              # the crop with the most labelled defects
    for yy in range(0, img.shape[0]-tile+1, tile//2):
        for xx in range(0, img.shape[1]-tile+1, tile//2):
            k = int(((ds[:, 0] >= xx) & (ds[:, 0] < xx+tile) & (ds[:, 1] >= yy) & (ds[:, 1] < yy+tile)).sum())
            if k > best: best, y0, x0 = k, yy, xx
    t = img[y0:y0+tile, x0:x0+tile]; lo, hi = np.percentile(t, [1, 99.5])
    seed = int(hashlib.md5(f"{r['stem']}@{y0},{x0}".encode()).hexdigest()[:8], 16)
    cmap = plt.get_cmap("gray").copy(); cmap.set_bad(INK)
    fig, ax = plt.subplots(1, 1+len(fracs), figsize=(SLIDE_W, 3.9), gridspec_kw=dict(wspace=0.06))
    ax[0].imshow(t, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest"); ax[0].set_title("all pixels", fontsize=20)
    singles = {}
    for a, f in zip(ax[1:], fracs):
        sp = np.where(measured(t, f, seed), t, np.nan)
        a.imshow(np.ma.masked_invalid(sp), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest"); a.set_title(f"{f:.0%} measured", fontsize=20)
        singles[f] = (sp, lo, hi)
    for a in ax: a.set_xticks([]); a.set_yticks([])
    fig.text(0.5, 0.0, f"Image {r['stem']}, {tile}×{tile} px crop at x={x0}, y={y0}. Dark blue = not measured (random mask).", ha="center", fontsize=18, color=SOFT)
    return fig, singles, cmap

def main():
    D = find_data(sys.argv[1] if len(sys.argv) > 1 else None); out = Path("data_figures"); out.mkdir(exist_ok=True)
    print("reading", D.resolve()); rows = load(D)
    fig, summary, names = fig_overview(rows); fig.savefig(out/"data_overview.png"); plt.close(fig)
    fig = fig_gallery(rows, names); fig.savefig(out/"label_gallery.png", dpi=110); plt.close(fig)
    fig, singles, cmap = fig_measured(rows); fig.savefig(out/"measured_pixels.png"); plt.close(fig)
    for f, (sp, lo, hi) in singles.items():              # square pictures without text, for placing on slides
        big = np.kron(sp, np.ones((4, 4)))                # 4x bigger, each pixel kept as a sharp square
        plt.imsave(out/f"measured_pixels_{int(round(f*100)):02d}pct.png", np.ma.masked_invalid(big), cmap=cmap, vmin=lo, vmax=hi)
    (out/"data_summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary)); print("figures written to", out.resolve())

if __name__ == "__main__":
    main()
