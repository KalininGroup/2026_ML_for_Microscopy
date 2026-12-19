"""Builds the lightweight D1/D2 investigation explorer notebook.

Reads only saved tables and figures. No extraction, no clustering, no refit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dayfx.config import OUT, ensure_out

ensure_out()
cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


md(r"""
# Calu-3 D1 vs D2 day-effect investigation - results explorer

Wuhan SARS-CoV-2, the four Calu-3 wells with a recorded inoculum volume of 1 uL
(`Calu3_D1_W1`, `Calu3_D1_W2`, `Calu3_D2_W1`, `Calu3_D2_W2`).

This notebook only reads tables and figures that are already on disk. It does
not extract features, fit or refit any clustering model, or modify any dataset.

**Reading guide.** The day effect is only meaningful relative to the
movie-to-movie spread *inside* a well. Every comparison therefore reports
`js_between_day` next to `js_within_well`; the ratio of the two is the number
to look at, not the between-day distance on its own.
""")

code(r'''
from pathlib import Path
import warnings
import numpy as np, pandas as pd
from IPython.display import display, Image, Markdown
import ipywidgets as W

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 220)

OUT = Path(r"__OUT__")
T = OUT / "tables"
assert OUT.exists(), OUT

def tab(name):
    p = T / name
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)

def show_png(relpath, width=950):
    p = OUT / relpath
    if p.exists():
        display(Image(filename=str(p), width=width))
    else:
        display(Markdown(f"*figure not on disk: `{relpath}`*"))

print("tables available:")
for p in sorted(T.iterdir()):
    print(f"  {p.name}")
'''.replace("__OUT__", str(OUT)))

md("""
## 1. Acquisition: what actually differed between the days

The camera ROI is recovered from the detections, because it is not recorded in
the metadata. ROI size and frame interval are perfectly coupled in this
population.
""")

code(r"""
acq = tab("t1_acquisition_summary.csv")
display(acq)
display(tab("t1_roi_vs_interval.csv"))
display(tab("t1_roi_by_well.csv"))
display(Markdown("**Parameters that are not recoverable from this export "
                 "(nothing below was inferred):**"))
display(tab("t1_unavailable_parameters.csv"))
show_png("figures/acquisition/f1_frame_interval.png")
show_png("figures/acquisition/f1_track_density.png")
""")

md("""
## 2. Tracking, gaps and cleaning retention

`tracks_per_1000um2` is the comparable count, because the two days imaged
different areas.
""")

code(r"""
display(tab("t2_population_by_well.csv").round(3))
display(tab("t2_detection_density.csv")
        .groupby(["day", "well_id"])[["spots_per_frame_median",
                                      "density_per_1000um2_median",
                                      "spots_per_track_median"]]
        .median().round(3))
display(Markdown("**Movie-level spread: between-day difference divided by the "
                 "within-well spread. Below 1 means the day effect is smaller "
                 "than ordinary movie-to-movie variation.**"))
display(tab("t2_within_vs_between_day.csv")[
    ["metric", "within_well_pooled_sd", "between_day_difference",
     "between_over_within"]].round(4))
show_png("figures/tracking/f2_density.png")
show_png("figures/tracking/f2_spots_per_track.png")
show_png("figures/tracking/f2_exclusion_reasons.png")
""")

md("""
## 3. Detection quality and the low-intensity movies

The intensity groups were defined only from the detection features, pooled over
both days, before any clustering or repeatability result was consulted.
""")

code(r"""
mov = tab("t3_detection_by_movie.csv")
display(mov.groupby(["well_id", "intensity_group"]).size()
        .rename("n_movies").reset_index()
        .pivot(index="well_id", columns="intensity_group",
               values="n_movies").fillna(0).astype(int))
display(Markdown("**Low- versus normal-intensity movies.** A pure additive "
                 "offset moves `background_proxy` and the absolute "
                 "intensities but leaves amplitude and contrast alone; "
                 "genuinely poorer images lower SNR, contrast and detection "
                 "quality together."))
display(tab("t3_intensity_group_features.csv")[
    ["metric", "normal_q50", "low_q50", "ratio_median", "cliffs_delta"]].round(3))
display(tab("t3_intensity_group_contribution.csv").round(2))
show_png("figures/detection/f3_offset_vs_signal.png")
show_png("figures/detection/f3_median_intensity_ch1_med.png")
""")

md("""
## 4. Spatial distribution

All densities are normalised to the camera ROI of each movie.
""")

code(r"""
sp = tab("t4_spatial_by_movie.csv")
display(sp.groupby(["day", "well_id"])[
    ["detections_per_um2", "nn_dist_median_um", "morisita",
     "edge_dist_relative", "step_median_um"]].median().round(4))
display(tab("t4_spatial_day_comparison.csv")[
    ["metric", "D1_q50", "D2_q50", "ratio_median", "cliffs_delta"]].round(4))
show_png("figures/spatial/f4_density_small_roi.png")
show_png("figures/spatial/f4_density_large_roi.png")
""")

md("""
## 5. Original DC-MSS classification, before our fingerprint

If a difference is already visible here, it was not introduced by our feature
extraction or clustering.
""")

code(r"""
display(tab("t5_state_prevalence_by_well.csv")
        .query("weighting == 'points'").round(4))
display(tab("t5_multistate_by_well.csv").round(3))
display(Markdown("**Movie-level JS distance between DC-MSS state profiles, "
                 "by pair type:**"))
pj = tab("t5_movie_js_distances.csv")
display(pj.groupby("comparison").js.agg(["count", "median", "mean", "std"]).round(4))
show_png("figures/motion/f5_state_composition_by_movie.png")
show_png("figures/motion/f5_reclassification.png")
""")

md("""
## 6. Our extracted descriptors
""")

code(r"""
display(tab("t5_descriptor_day_comparison.csv")[
    ["descriptor", "D1_n", "D1_q50", "D2_n", "D2_q50", "ratio_median",
     "cliffs_delta"]].round(4))
display(Markdown("**Between-day difference against within-well movie spread:**"))
display(tab("t5_descriptor_within_between.csv")[
    ["descriptor", "within_well_pooled_sd", "between_day_difference",
     "between_over_within"]].round(4))

desc = tab("t5_descriptors_by_movie.csv")
w_desc = W.Dropdown(options=[c for c in desc.columns
                             if c not in ("movie_id", "well_id", "day")],
                    value="D_effective_100ms", description="descriptor:")
def _show_desc(*_):
    show_png(f"figures/motion/f5_movie_{w_desc.value}.png")
    show_png(f"figures/motion/f5_ecdf_{w_desc.value}.png")
display(w_desc)
_show_desc()
""")

md("""
## 7. Progressive matched comparisons

Each row restricts the population one step further. **The ratio
`js_between_day / js_within_well` is the number that matters**: a fall in
`js_between_day` alone can simply mean a more homogeneous subpopulation was
selected. Rows with `reliable == False` have a well reduced to fewer than three
movies and should not be read as evidence.
""")

code(r"""
R = tab("t6_matched_comparisons.csv")
w_ref = W.Dropdown(options=sorted(R.reference.unique()),
                   value="dcmss_dominant_state", description="measured on:")
w_rel = W.Checkbox(value=True, description="reliable subsets only")

def view(*_):
    sub = R[R.reference == w_ref.value]
    if w_rel.value:
        sub = sub[sub.reliable]
    display(sub[["comparison_id", "n_wells", "n_movies", "n_traj",
                 "min_movies_per_well", "reliable", "js_within_well",
                 "js_within_day_between_well", "js_between_day",
                 "ratio_between_day_over_within_well",
                 "well_level_js_D1_vs_D2"]].round(4)
            .style.background_gradient(
                subset=["ratio_between_day_over_within_well"], cmap="RdYlGn_r"))

display(W.HBox([w_ref, w_rel]))
view()
""")

code(r"""
show_png("figures/matched/f6_bars_dcmss_dominant_state.png")
show_png("figures/matched/f6_bars_F2__kmeans__k4.png")
show_png("figures/matched/f6_bars_F3__gmm__k3.png")
""")

code(r"""
display(Markdown("**Retained wells, movies and trajectories per comparison:**"))
display(tab("t6_retained_counts.csv").fillna(0))
display(Markdown("**Physical descriptors under each restriction:**"))
display(tab("t6_descriptor_by_comparison.csv")[
    ["comparison_id", "descriptor", "D1_n", "D1_q50", "D2_n", "D2_q50",
     "ratio_median", "cliffs_delta"]].round(4))
""")

md("""
## 8. Within-D1 acquisition contrast (Task 7)

`Calu3_D1_W1` and `Calu3_D1_W2` each used BOTH acquisition settings on the same
day, in the same well, with the same cells and virus. The two wells are
confounded differently — W2 by imaging order, W1 by acquisition window, and
background subtraction runs in opposite directions — so **agreement between the
two wells is the evidence**, not a result in one well alone.

Setting L = 196.47 µm / 33.10 ms / 1809 frames. Setting S = 141.70 µm /
23.89 ms / 2508 frames. They are perfectly coupled and treated as one factor.
""")

code(r"""
display(Markdown("**Design, and what it is confounded with:**"))
display(tab("t7_within_d1_groups.csv"))
display(Markdown("**Tracking metrics: does the setting fragment tracks?**"))
tr = tab("t7_tracking_by_setting.csv")
display(tr[["well_id", "metric", "S_n", "S_q50", "L_n", "L_q50",
            "signed_diff_L_minus_S", "ratio_median", "cliffs_delta"]].round(4))
display(Markdown("**Direction agreement across the two D1 wells:**"))
display(tab("t7_setting_effect_agreement.csv").round(3))
show_png("figures/roi/f7_tracks_per_1000_detections.png")
show_png("figures/roi/f7_retained_pct_original.png")
""")

code(r"""
display(Markdown("**A / B / C variability.** B = within well, between setting "
                 "(D1 only). C = between day, both at setting S. "
                 "B below A means the acquisition setting contributes nothing "
                 "above movie-to-movie noise."))
abc = tab("t7_ABC_variability.csv")
display(abc.pivot(index="kind", columns="reference", values="median_js").round(4))
display(Markdown("**Signed effects: does the setting move things the way the "
                 "day does?**"))
sg = tab("t7_signed_effects.csv")
w_wt = W.Dropdown(options=sorted(sg.weighting.unique()), value="movie",
                  description="weighting:")
def _sg(*_):
    display(sg[sg.weighting == w_wt.value][
        ["metric", "D1_L_mean", "D1_S_mean", "D2_S_mean",
         "setting_effect_L_minus_S_withinD1", "day_effect_D1S_minus_D2S",
         "raw_day_effect_D1_minus_D2", "same_direction"]].round(4))
display(w_wt)
_sg()
show_png("figures/roi/f7_signed_effects.png")
show_png("figures/roi/f7_ABC.png")
""")

code(r"""
display(Markdown("**Multi-state prevalence: does fragmentation split "
                 "multi-state trajectories?**"))
display(tab("t7_multistate_matched_length.csv").round(3))
display(Markdown("**Saved cluster assignments by setting (nothing refitted):**"))
display(tab("t7_cluster_prevalence_by_setting.csv").round(4))
""")

md("""
## 9. Dataset-wide acquisition survey (Task 8)

All 275 movies, all 23 wells. The ROI is not in the metadata, so it was
measured from the detections and cross-checked against the frame count.
""")

code(r"""
display(Markdown("**The acquisition settings that exist in the dataset:**"))
s = tab("t8_distinct_settings.csv")
display(s[s.n_movies >= 5])
display(Markdown("**Share of each condition's tracks by setting (%):**"))
display(tab("t8_condition_x_setting_tracks.csv").set_index(
    tab("t8_condition_x_setting_tracks.csv").columns[0]).pipe(
    lambda d: (100 * d.div(d.sum(axis=1), axis=0)).round(1)))
display(Markdown("**How setting-matched is each Calu-3 D1 vs D2 comparison?** "
                 "Overlap 1.0 = same settings in the same proportions; "
                 "0.0 = the two days share none."))
display(tab("t8_d1_d2_setting_overlap.csv"))
show_png("figures/roi/f8_condition_x_setting.png")
""")

code(r"""
display(Markdown("**Which wells mix settings** (only these can support a "
                 "within-well acquisition contrast):"))
sw = tab("t8_settings_per_well.csv")
display(sw.sort_values(["experiment", "well_id"]))
display(Markdown("**Per well and acquisition window:**"))
display(tab("t8_setting_by_well_window.csv"))
""")

md("""
## 10. Caveats carried by every number above

- Two experimental days give no replication at the level of the day. Nothing
  here establishes a cause.
- Camera ROI and frame interval are perfectly coupled, so their effects cannot
  be separated in this population.
- An identical recorded inoculum volume does not imply an identical viral
  concentration.
- The confined-to-immobile reclassification threshold is not exported; only the
  rate it produced can be compared.
- Trajectories from one well are not independent biological replicates.
- No microscopy images are available, so no statement is made about focus,
  confluence or cell morphology.
- The within-D1 contrast is itself confounded with imaging order in W2 and
  with acquisition window in W1; only agreement between the two wells counts.
- The Omicron D1/D2 comparison shares no acquisition setting between the days,
  and most of NL63-active does not either. Only NL63-inactive is a fully
  setting-matched replicate comparison.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11.7"}},
      "nbformat": 4, "nbformat_minor": 5}

for dest in [OUT / "reports" / "day_effect_investigation_explorer.ipynb",
             Path(__file__).resolve().parents[1] / "notebooks" /
             "day_effect_investigation_explorer.ipynb"]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {dest} ({len(cells)} cells)")
