"""Figures. Every function saves one PNG and closes it."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"mixed": "#d62728", "composition": "#1f77b4", "not enough data": "#9467bd", "shape": "#2ca02c",
       "flat or hidden": "#7f7f7f", "outside AFM, no contrast": "#c7c7c7", "outside SEM/BSD field": "#ff7f0e", "unknown": "k"}


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def level_fig(raw, bg, lv, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for a_, im, t in zip(ax, (raw, bg, lv), ("raw", "fitted background", "levelled")):
        h = a_.imshow(im, cmap="viridis"); a_.set_title(f"{t} (um)"); a_.axis("off"); fig.colorbar(h, ax=a_, fraction=0.046)
    _save(fig, path)


def maps_fig(maps, crop, path):
    fig, ax = plt.subplots(1, len(maps), figsize=(4.5 * len(maps), 4.2))
    for a_, (k, v) in zip(np.atleast_1d(ax), maps.items()):
        v = v.astype(float).copy(); v[:crop] = np.nan
        h = a_.imshow(v, cmap="viridis" if k == "height" else "magma"); a_.set_title(k); a_.axis("off"); fig.colorbar(h, ax=a_, fraction=0.046)
    _save(fig, path)


def alignment_fig(ref_img, ref, afm_map, href, href_label, path):
    n = 3 if href is not None else 2
    fig, ax = plt.subplots(1, n, figsize=(5 * n, 4.8)); ext = ref.extent()
    ax[0].imshow(ref_img, cmap="gray", extent=ext); ax[0].set_title("SEM SE (reference grid)")
    ax[1].imshow(ref_img, cmap="gray", extent=ext); ax[1].imshow(np.ma.masked_invalid(afm_map), cmap="viridis", alpha=0.6, extent=ext); ax[1].set_title("AFM on reference grid")
    if href is not None:
        ax[2].imshow(href, cmap="cividis", extent=ext); ax[2].set_title(href_label)
    for a_ in ax: a_.set_xlabel("x (um)")
    _save(fig, path)


def difference_fig(a, b, href_label, ref, path):
    v = np.nanpercentile(np.abs(np.r_[a[np.isfinite(a)], b[np.isfinite(b)]]), 99.5); ext = ref.extent()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for a_, im, t, cm in ((ax[0], a, "AFM relief", "RdBu_r"), (ax[1], b, f"{href_label} relief", "RdBu_r"), (ax[2], a - b, "AFM - reference", "PuOr")):
        h = a_.imshow(im, cmap=cm, vmin=-v, vmax=v, extent=ext); a_.set_title(t + " (um)"); fig.colorbar(h, ax=a_, fraction=0.046)
    _save(fig, path)


def decision_fig(ref_img, ref, afm_map, dec, title, path):
    fig, ax = plt.subplots(figsize=(8, 7.5)); ext = ref.extent()
    ax.imshow(ref_img, cmap="gray", extent=ext)
    if afm_map is not None:
        ax.contour(np.isfinite(afm_map).astype(float), levels=[0.5], extent=ext, origin="upper", colors="yellow", linewidths=1)
    for r in dec.itertuples():
        ax.add_patch(plt.Circle((r.x_sem_um, r.y_sem_um), r.radius_um, fill=False, lw=2, color=COL.get(r.conclusion, "k")))
        if r.rank <= 10:
            ax.text(r.x_sem_um + r.radius_um, r.y_sem_um, str(r.rank), color=COL.get(r.conclusion, "k"), fontsize=10, fontweight="bold")
    hs = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=v, mew=2, label=k) for k, v in COL.items() if k in set(dec.conclusion)]
    if afm_map is not None:
        hs.append(plt.Line2D([], [], color="yellow", label="AFM field"))
    ax.legend(handles=hs, loc="lower right", fontsize=9)
    ax.set_xlabel("x (um, SEM frame)"); ax.set_ylabel("y (um, SEM frame)"); ax.set_title(title)
    _save(fig, path)


def tiles_fig(afm_lv, tiles, crop, tp, path):
    grid = np.full((tiles.tile_row.max() + 1, tiles.tile_col.max() + 1), np.nan); grid[tiles.tile_row, tiles.tile_col] = tiles.excess_bits
    ny, nx = afm_lv.shape
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].imshow(afm_lv, cmap="viridis"); ax[0].set_title("levelled AFM")
    h = ax[1].imshow(grid, cmap="magma", extent=[0, grid.shape[1] * tp, crop + grid.shape[0] * tp, crop])
    ax[1].set_xlim(0, nx); ax[1].set_ylim(ny, 0); ax[1].set_title("excess entropy per tile (bits above noise)"); fig.colorbar(h, ax=ax[1], fraction=0.046)
    for r in tiles.head(5).itertuples():
        for a_ in ax:
            a_.text(r.col_px + tp / 2, r.row_px + tp / 2, str(r.rank), color="white", ha="center", va="center", fontsize=11, fontweight="bold")
    for a_ in ax: a_.axis("off")
    _save(fig, path)


def bsd_geometry_fig(h_bsd, refh, okb, ref, afm_map, nd_rows, ho_r, path):
    ext = ref.extent(); v = np.nanpercentile(np.abs(h_bsd), 99.5)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6)); fig.subplots_adjust(wspace=0.45)
    hh = ax[0].imshow(h_bsd, cmap="RdBu_r", vmin=-v, vmax=v, extent=ext)
    ax[0].contour(np.isfinite(afm_map).astype(float), levels=[0.5], extent=ext, origin="upper", colors="k", linewidths=1)
    for r in nd_rows.itertuples():
        ax[0].add_patch(plt.Circle((r.x_sem_um, r.y_sem_um), r.radius_um, fill=False, color="#9467bd", lw=2))
    ax[0].set_title(f"height from 4 BSD quadrants, fitted to AFM (um)\nheld-out r {ho_r}"); fig.colorbar(hh, ax=ax[0], fraction=0.046)
    m = okb & np.isfinite(h_bsd)
    idx = np.random.default_rng(0).choice(m.sum(), min(20000, m.sum()), replace=False)
    av, bv = (refh[m] - refh[m].mean())[idx] * 1e3, (h_bsd[m] - h_bsd[m].mean())[idx] * 1e3
    ax[1].scatter(bv, av, s=2, alpha=0.3, color="#333"); lim = np.percentile(np.abs(np.r_[av, bv]), 99.9)
    ax[1].plot([-lim, lim], [-lim, lim], color="#d62728", lw=1.5, label="1:1"); ax[1].legend(frameon=False)
    ax[1].set_xlabel("BSD-derived height (nm)"); ax[1].set_ylabel("AFM height, high-passed (nm)")
    _save(fig, path)


def profile_fig(z, crop, info, across, along, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].imshow(z, cmap="viridis", vmin=np.nanpercentile(z, 0.5), vmax=np.nanpercentile(z, 99.5))
    if crop: ax[0].axhline(crop, color="w", ls="--", lw=1)
    ax[0].plot(across[2], across[3], "r-", lw=1.5); ax[0].plot(along[2], along[3], "c-", lw=1.5); ax[0].set_title("top feature: profile lines")
    ax[1].plot(across[0], across[1] * 1e3, "r", label="across"); ax[1].plot(along[0], along[1] * 1e3, "c", label="along")
    ax[1].set_xlabel("distance (um)"); ax[1].set_ylabel("height (nm)"); ax[1].legend(frameon=False)
    ax[1].set_title(f"{info['kind']}: {abs(info['amplitude_nm']):.0f} nm, width at half {info['width_half_um']:.2f} um")
    _save(fig, path)


def landmarks_fig(ref_img, ref, base_map, good, path):
    ext = ref.extent(); cols = ["#1f77b4", "#d62728", "#2ca02c"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    ax[0].imshow(ref_img, cmap="gray", extent=ext)
    ax[0].contour(np.isfinite(base_map).astype(float), levels=[0.5], extent=ext, origin="upper", colors="yellow", linewidths=1)
    for (name, g), c in zip(good.groupby("registration"), cols):
        ax[0].quiver(g.x_sem_um, g.y_sem_um, g.dx_um, g.dy_um, color=c, angles="xy", scale_units="xy", scale=0.2, width=0.004, label=name)
        ax[1].scatter(g.dx_um, g.dy_um, color=c, s=40, label=name)
    ax[0].set_title("landmark residuals (arrows x5)"); ax[1].axhline(0, color="0.7"); ax[1].axvline(0, color="0.7"); ax[1].set_aspect("equal")
    ax[1].set_xlabel("dx (um)"); ax[1].set_ylabel("dy (um)"); ax[1].set_title("residual per landmark (0,0 = perfect)")
    if len(good): ax[0].legend(loc="lower right", fontsize=9); ax[1].legend(frameon=False)
    _save(fig, path)
