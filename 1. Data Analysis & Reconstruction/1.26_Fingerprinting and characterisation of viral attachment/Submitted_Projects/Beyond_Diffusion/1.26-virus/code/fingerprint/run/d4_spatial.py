"""Task 4/8 - spatial distribution of detections.

Asks whether the particles are distributed differently in space on the two
days: concentration per imaged area, spatial heterogeneity, crowding between
simultaneously detected particles, proximity to the image boundary, and
whether detection quality, intensity or local mobility vary across the field.

Everything is normalised to the camera ROI recovered in Task 1, because the
two days used different imaged areas.

No statement is made about where cellular structures are: no microscopy
images are available in this dataset.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from dayfx import io, plots, stats
from dayfx.config import OUT, P, PRIMARY_PAIR, WELLS, ensure_out
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task4_spatial.txt"
LOG.write_text("", encoding="utf-8")

M = io.movies()
FOV = pd.read_csv(OUT / "tables" / "t1_field_of_view.csv").set_index("movie_id")
MOVQ = pd.read_csv(OUT / "tables" / "t3_detection_by_movie.csv")[
    ["movie_id", "intensity_group"]]

pr = Progress("Task 4/8 - spatial distribution", len(M) + 4, LOG)

GRID = 12            # bins per axis for heterogeneity
FRAME_STEP = 10      # subsample frames for the crowding analysis

rows, dens_small, dens_large = [], {}, {}
for mid, wid, day in M[["movie_id", "well_id", "day"]].itertuples(index=False):
    S = io.spots_original(mid, wid)
    roi = float(FOV.loc[mid, "roi_um"])
    area = roi ** 2
    x = S.x.to_numpy(float)
    y = S.y.to_numpy(float)

    # ---- spatial heterogeneity of all detections, on a ROI-relative grid
    H, _, _ = np.histogram2d(x, y, bins=GRID, range=[[0, roi], [0, roi]])
    c = H.ravel()
    occupied = float((c > 0).mean())
    cv = float(c.std(ddof=1) / c.mean()) if c.mean() > 0 else np.nan
    n = c.sum()
    # Morisita index: 1 = random, >1 = clumped (grid-cell based)
    morisita = float(len(c) * np.sum(c * (c - 1)) / (n * (n - 1))) if n > 1 else np.nan

    # ---- crowding between simultaneously detected particles
    nn = []
    for f, g in S[S.frame % FRAME_STEP == 0].groupby("frame"):
        if len(g) < 2:
            continue
        pts = np.column_stack([g.x.to_numpy(float), g.y.to_numpy(float)])
        d, _ = cKDTree(pts).query(pts, k=2)
        nn.append(d[:, 1])
    nn = np.concatenate(nn) if nn else np.array([])

    # ---- proximity to the image boundary
    edge = np.minimum.reduce([x, y, roi - x, roi - y])
    # expected mean edge distance for a uniform square is roi/6
    edge_rel = float(np.median(edge) / (roi / 6))

    # ---- spatial variation of quality and intensity
    def _spatial_cv(col):
        if col not in S or S[col].isna().all():
            return np.nan
        v = pd.to_numeric(S[col], errors="coerce")
        ok = v.notna()
        Hs, _, _ = np.histogram2d(x[ok], y[ok], bins=GRID,
                                  range=[[0, roi], [0, roi]], weights=v[ok])
        Hn, _, _ = np.histogram2d(x[ok], y[ok], bins=GRID,
                                  range=[[0, roi], [0, roi]])
        m = Hn >= 20
        if m.sum() < 5:
            return np.nan
        cell_mean = Hs[m] / Hn[m]
        return float(cell_mean.std(ddof=1) / cell_mean.mean())

    # ---- local mobility: median per-frame step length, spatially binned
    S2 = S.sort_values(["track_id", "frame"])
    dx = S2.groupby("track_id").x.diff()
    dy = S2.groupby("track_id").y.diff()
    df_ = S2.groupby("track_id").frame.diff()
    step = np.sqrt(dx ** 2 + dy ** 2)
    ok = (df_ == 1) & np.isfinite(step)
    step_ok = step[ok].to_numpy(float)
    sx = S2.x.to_numpy(float)[ok.to_numpy()]
    sy = S2.y.to_numpy(float)[ok.to_numpy()]
    if step_ok.size > 100:
        Hs, _, _ = np.histogram2d(sx, sy, bins=GRID, range=[[0, roi], [0, roi]],
                                  weights=step_ok)
        Hn, _, _ = np.histogram2d(sx, sy, bins=GRID, range=[[0, roi], [0, roi]])
        m = Hn >= 20
        mob_cv = float((Hs[m] / Hn[m]).std(ddof=1) / (Hs[m] / Hn[m]).mean()) \
            if m.sum() >= 5 else np.nan
        step_med = float(np.median(step_ok))
    else:
        mob_cv, step_med = np.nan, np.nan

    rows.append({
        "movie_id": mid, "well_id": wid, "day": day, "roi_um": roi,
        "roi_area_um2": area, "n_spots": len(S),
        "detections_per_um2": len(S) / area,
        "occupied_cell_fraction": occupied,
        "count_cv": cv, "morisita": morisita,
        "nn_dist_median_um": float(np.median(nn)) if nn.size else np.nan,
        "nn_dist_p05_um": float(np.quantile(nn, .05)) if nn.size else np.nan,
        "nn_pairs": int(nn.size),
        "edge_dist_median_um": float(np.median(edge)),
        "edge_dist_relative": edge_rel,
        "frac_within_5um_of_edge": float((edge < 5).mean()),
        "quality_spatial_cv": _spatial_cv("quality"),
        "intensity_spatial_cv": _spatial_cv("mean_intensity_ch1"),
        "step_median_um": step_med, "mobility_spatial_cv": mob_cv,
    })
    store = dens_small if roi < 150 else dens_large
    store[mid] = (x, y)
    pr.step(mid, extra=f"{len(S):,} detections, ROI {roi:.0f} um")

SP = pd.DataFrame(rows).merge(MOVQ, on="movie_id", how="left")
SP.to_csv(P("tables", "t4_spatial_by_movie.csv"), index=False)

pr.note("\nspatial summary per well (movie medians, equal weight per movie):\n"
        + SP.groupby(["day", "well_id"])[
            ["detections_per_um2", "nn_dist_median_um", "count_cv", "morisita",
             "occupied_cell_fraction", "edge_dist_relative",
             "quality_spatial_cv", "mobility_spatial_cv", "step_median_um"]]
        .median().round(4).to_string())
pr.step("per-well spatial summary")

cmp_rows = []
for c in ["detections_per_um2", "nn_dist_median_um", "nn_dist_p05_um",
          "count_cv", "morisita", "occupied_cell_fraction",
          "edge_dist_relative", "frac_within_5um_of_edge",
          "quality_spatial_cv", "intensity_spatial_cv",
          "mobility_spatial_cv", "step_median_um"]:
    cmp_rows.append({"metric": c, **stats.compare(SP.loc[SP.day == "D1", c],
                                                  SP.loc[SP.day == "D2", c])})
CMP = pd.DataFrame(cmp_rows)
CMP.to_csv(P("tables", "t4_spatial_day_comparison.csv"), index=False)
pr.note("\nD1 vs D2, movie-level spatial metrics:\n"
        + CMP[["metric", "D1_n", "D1_q50", "D2_n", "D2_q50", "ratio_median",
               "cliffs_delta"]].round(4).to_string(index=False))

wb = []
for c in ["detections_per_um2", "nn_dist_median_um", "morisita",
          "step_median_um", "mobility_spatial_cv"]:
    wb.append({"metric": c, **stats.within_between(SP[c], SP.movie_id,
                                                   SP.well_id, SP.day)})
WB = pd.DataFrame(wb)
WB.to_csv(P("tables", "t4_spatial_within_between.csv"), index=False)
pr.note("\nwithin-well spread versus between-day difference:\n"
        + WB[["metric", "within_well_pooled_sd", "between_day_difference",
              "between_over_within"]].round(4).to_string(index=False))
pr.step("day comparison")

# -------------------------------------------------------------- figures
for name, store, roi in [("small_roi", dens_small, 141.7),
                         ("large_roi", dens_large, 196.47)]:
    if store:
        plots.grid_density(store, P("figures", "spatial",
                                    f"f4_density_{name}.png"),
                           f"Detection density per movie ({name}, "
                           f"{roi:.0f} um per side)",
                           extent=[[0, roi], [0, roi]])
for c, ttl in [("detections_per_um2", "Detections per um2"),
               ("nn_dist_median_um", "Nearest-neighbour distance between "
                                     "simultaneous detections (median, um)"),
               ("morisita", "Morisita clumping index (1 = random)"),
               ("mobility_spatial_cv", "Spatial variation of local step length (CV)"),
               ("step_median_um", "Median single-frame step length (um)")]:
    plots.movie_strip(SP, c, P("figures", "spatial", f"f4_{c}.png"), ttl, c,
                      hue="intensity_group")
plots.scatter_movies(SP, "detections_per_um2", "nn_dist_median_um",
                     P("figures", "spatial", "f4_density_vs_nn.png"),
                     "Detection density versus particle separation",
                     "detections per um2", "median NN distance (um)",
                     annotate=True)
pr.step("figures")
pr.finish()
