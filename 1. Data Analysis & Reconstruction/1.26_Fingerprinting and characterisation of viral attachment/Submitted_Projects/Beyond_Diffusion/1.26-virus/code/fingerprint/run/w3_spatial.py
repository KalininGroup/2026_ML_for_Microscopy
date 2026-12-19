"""Task 3 - small spatial pilot from per-trajectory mean coordinates already in the
metadata (no spot scan).  One point per trajectory (long tracks are not counted
repeatedly); movies are analysed one at a time (coordinates are never pooled across
movies).  Descriptive only: a recurrent region is NOT interpreted as a receptor
cluster, membrane domain or attachment site."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from final import common as C

OUT2 = C.CLEANED / "final_interaction_patterns_v1"
TAB, FIG = OUT2 / "tables", OUT2 / "figures"
BIN, MIN_BIN, NPERM = 20.0, 8, 1000
rng = np.random.default_rng(20261217)

DF = C.load_eligible()
DF["group"] = C.group_label(DF)
for c in ("mean_x", "mean_y"):
    assert c in DF.columns, c
DF["restr"] = (DF.time_frac_immobile >= 0.5).astype(float)       # immobile-dominated trajectory
DF["dur_bin"] = DF.dur_bin.astype(str)
sel_pop = (C.pop_mask(DF, "P4a_Calu3_D2_S24") | C.pop_mask(DF, "P5_LLC_D1_S20_t0")) & DF.group.isin(["Wuhan", "NL63_active", "NL63_inactive"])
d = DF[sel_pop & DF.mean_x.notna()]
# rule-based sample: for every well the movie with the median trajectory count (ties: lowest id); no visual selection
mc = d.groupby(["well_id", "group", "movie_id"]).size().reset_index(name="n")
pick = []
for (w, g), x in mc.groupby(["well_id", "group"]):
    x = x.sort_values(["n", "movie_id"]).reset_index(drop=True)
    pick.append(x.iloc[(len(x) - 1) // 2])
pick = pd.DataFrame(pick).reset_index(drop=True)
pick["cell_setting"] = pick.movie_id.map(d.groupby("movie_id").setting.first()) + " / " + pick.movie_id.map(d.groupby("movie_id").cell_line.first())


def grid(m, labels):
    x0, y0 = m.mean_x.min(), m.mean_y.min()
    bx = ((m.mean_x - x0) // BIN).astype(int)
    by = ((m.mean_y - y0) // BIN).astype(int)
    return bx.to_numpy(), by.to_numpy()


def bin_stats(bx, by, y, nx, ny):
    n = np.zeros((ny, nx)); k = np.zeros((ny, nx))
    np.add.at(n, (by, bx), 1); np.add.at(k, (by, bx), y)
    return n, k


def spread(n, k):
    ok = n >= MIN_BIN
    if ok.sum() < 3:
        return np.nan
    p = k[ok] / n[ok]; pbar = k[ok].sum() / n[ok].sum()
    return float((n[ok] * (p - pbar) ** 2).sum() / n[ok].sum())


def split_r(bx, by, y, half, nx, ny):
    n1, k1 = bin_stats(bx[half], by[half], y[half], nx, ny)
    n2, k2 = bin_stats(bx[~half], by[~half], y[~half], nx, ny)
    ok = (n1 >= 5) & (n2 >= 5)
    if ok.sum() < 4:
        return np.nan, int(ok.sum())
    a, b = k1[ok] / n1[ok], k2[ok] / n2[ok]
    if a.std() == 0 or b.std() == 0:
        return np.nan, int(ok.sum())
    return float(np.corrcoef(a, b)[0, 1]), int(ok.sum())


rows, store = [], {}
for r in pick.itertuples():
    m = d[d.movie_id == r.movie_id]
    bx, by = grid(m, None)
    nx, ny = bx.max() + 1, by.max() + 1
    y = m.restr.to_numpy()
    strata = m.dur_bin.to_numpy()
    # early/late split by the movie-absolute start frame of each trajectory (median split)
    sf = m.start_frame.to_numpy()
    half = sf <= np.median(sf)
    n, k = bin_stats(bx, by, y, nx, ny)
    obs = spread(n, k)
    rs, nbins = split_r(bx, by, y, half, nx, ny)
    null_s, null_r = [], []
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    for _ in range(NPERM):
        yp = y.copy()
        for gi in groups:
            yp[gi] = y[rng.permutation(gi)]
        nn, kk = bin_stats(bx, by, yp, nx, ny)
        null_s.append(spread(nn, kk))
        null_r.append(split_r(bx, by, yp, half, nx, ny)[0])
    null_s, null_r = np.array(null_s), np.array(null_r)
    p_s = (1 + np.nansum(null_s >= obs)) / (1 + np.isfinite(null_s).sum())
    p_r = (1 + np.nansum(null_r >= rs)) / (1 + np.isfinite(null_r).sum()) if np.isfinite(rs) else np.nan
    ok = n >= MIN_BIN
    prev = np.where(ok, k / np.maximum(n, 1), np.nan)
    flat_n, flat_p = n[ok], prev[ok]
    xc, yc = np.meshgrid(np.arange(nx), np.arange(ny))
    edge = np.minimum.reduce([xc, nx - 1 - xc, yc, ny - 1 - yc])[ok]
    rho_den = spearmanr(flat_n, flat_p)[0] if ok.sum() >= 5 else np.nan
    rho_edge = spearmanr(edge, flat_p)[0] if ok.sum() >= 5 else np.nan
    durb = m.groupby([by, bx]).duration_s.median()
    md = np.full((ny, nx), np.nan)
    for (yy, xx), v in durb.items():
        md[yy, xx] = v
    rho_dur = spearmanr(md[ok], flat_p)[0] if ok.sum() >= 5 else np.nan
    # fine-scale recurrence: bins in the top decile of prevalence -> distinct tracks and distinct early/late tracks
    top = ok & (prev >= np.nanpercentile(flat_p, 90)) & (prev > 0)
    n_top_bins = int(top.sum())
    tracks_top = int(n[top].sum())
    both_halves = 0
    for yy, xx in zip(*np.where(top)):
        sel = (bx == xx) & (by == yy) & (y == 1)
        if half[sel].any() and (~half[sel]).any():
            both_halves += 1
    rows.append({"well_id": r.well_id, "group": r.group, "movie_id": r.movie_id, "setting_cell": r.cell_setting,
                 "n_trajectories": len(m), "bin_size": BIN, "grid": f"{nx}x{ny}", "bins_with_>=8_tracks": int(ok.sum()),
                 "mean_restricted_fraction": y.mean(), "prevalence_spread": obs, "perm_p_spread": p_s,
                 "split_half_r": rs, "split_half_bins": nbins, "perm_p_split_half": p_r,
                 "spearman_prev_vs_local_sampling": rho_den, "spearman_prev_vs_edge_distance_bins": rho_edge,
                 "spearman_prev_vs_local_median_duration": rho_dur, "top_decile_bins": n_top_bins, "tracks_in_top_bins": tracks_top,
                 "top_bins_with_restricted_tracks_from_both_halves": both_halves,
                 "min_coord_x": m.mean_x.min(), "max_coord_x": m.mean_x.max(), "min_coord_y": m.mean_y.min(), "max_coord_y": m.mean_y.max()})
    store[r.movie_id] = (n, k, ok, r.group, r.well_id, r.cell_setting, len(m), y.mean())
S = pd.DataFrame(rows)
S.to_csv(TAB / "w3_spatial_pilot_summary.csv", index=False)
print(S[["well_id", "group", "n_trajectories", "bins_with_>=8_tracks", "mean_restricted_fraction", "prevalence_spread", "perm_p_spread",
         "split_half_r", "perm_p_split_half", "spearman_prev_vs_local_sampling", "spearman_prev_vs_edge_distance_bins",
         "spearman_prev_vs_local_median_duration", "top_decile_bins", "top_bins_with_restricted_tracks_from_both_halves"]].round(3).to_string(index=False))

# ---------------- Figure 3: four rule-chosen movies (first well in sorted order per condition x cell line)
sel = []
for cl in ("Calu", "LLC"):
    for g in ("Wuhan", "NL63_inactive"):
        c = S[(S.group == g) & S.well_id.str.startswith(cl)].sort_values("well_id")
        if len(c):
            sel.append(c.iloc[0].movie_id)
fig, axs = plt.subplots(len(sel), 3, figsize=(11, 3.1 * len(sel)))
for i, mid in enumerate(sel):
    n, k, ok, g, w, cs, nt, mean_r = store[mid]
    ext = [0, n.shape[1] * BIN, n.shape[0] * BIN, 0]
    a = axs[i, 0].imshow(n, cmap="Greys", extent=ext); axs[i, 0].set_ylabel(f"{g.replace('_', ' ')}\n{w}\n{cs}\nn={nt}", fontsize=7.5)
    plt.colorbar(a, ax=axs[i, 0], fraction=0.046, label="tracks / bin")
    prev = np.where(ok, k / np.maximum(n, 1), np.nan)
    b = axs[i, 1].imshow(np.where(n > 0, k, np.nan), cmap="Purples", extent=ext)
    plt.colorbar(b, ax=axs[i, 1], fraction=0.046, label="immobile-dominated tracks / bin")
    rel = prev / mean_r if mean_r > 0 else prev
    c = axs[i, 2].imshow(rel, cmap="RdBu_r", vmin=0, vmax=2, extent=ext)
    plt.colorbar(c, ax=axs[i, 2], fraction=0.046, label=f"relative prevalence (bins ≥{MIN_BIN} tracks)")
    for j in range(3):
        axs[i, j].tick_params(labelsize=7)
axs[0, 0].set_title("A  trajectory sampling density", fontsize=9); axs[0, 1].set_title("B  immobile-dominated trajectories", fontsize=9)
axs[0, 2].set_title("C  restricted prevalence / movie mean", fontsize=9)
for j in range(3):
    axs[-1, j].set_xlabel("x (stored coordinate units)", fontsize=8)
fig.suptitle("Figure 3 - Spatial pilot (rule-selected movies, one point per trajectory; descriptive, no hotspot interpretation)", fontsize=10, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(FIG / "fig3_spatial_pilot.png", dpi=150)
print("saved fig3", sel)
