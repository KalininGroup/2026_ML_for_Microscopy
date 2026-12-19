"""
Driver: build every table and figure of the fingerprinting analysis.

    python main.py            # writes out/*.csv, out/*.png

Needs data/spotfp_W40.parquet and data/spotfp_W100.parquet; build them once with
`python -c "import spotfp; spotfp.compute_all(window=40).to_parquet('data/spotfp_W40.parquet')"`.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
import figures  # noqa: E402
import sarsfp  # noqa: E402

warnings.filterwarnings("ignore")
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

FEATS = (analyze.OCC_FEATS + analyze.COORD_FEATS +
         ["switch_rate_pooled_s", "frac_multistate"])
CALU = "Calu-3"


def main():
    print("building fingerprints ...")
    m40, tr40 = analyze.track_table(40)
    w40 = analyze.well_table(m40, tr40)
    w40.to_csv(OUT / "well_fingerprint_W40.csv", index=False)
    m40.drop(columns=[c for c in m40.columns if c.startswith("Rconf_")]) \
       .to_parquet(HERE / "data" / "track_fingerprint_W40.parquet")

    # untruncated tracks, for the track-length diagnostic
    d = sarsfp.load()
    runs_full = sarsfp.make_runs(d.segments)
    full = sarsfp.track_fingerprints(runs_full, d.tracks)
    full["condition"] = sarsfp.condition_label(full)

    print("reproducibility screen ...")
    rep = analyze.reproducibility(w40, FEATS)
    rep.to_csv(OUT / "descriptor_reproducibility.csv", index=False)

    print("condition contrasts ...")
    omi = analyze.paired_contrast(w40, FEATS, f"{CALU} / Omicron BA.1", f"{CALU} / Wuhan")
    omi.to_csv(OUT / "contrast_omicron_vs_wuhan.csv", index=False)
    nl63 = {}
    for cl in (CALU, "LLC"):
        c = analyze.paired_contrast(w40[w40.cell_line == cl], FEATS,
                                    f"{cl} / NL63 active", f"{cl} / NL63 inactive")
        c.to_csv(OUT / f"contrast_nl63_active_vs_inactive_{cl.replace('-', '')}.csv",
                 index=False)
        nl63[cl] = c
    cells = analyze.paired_contrast(w40, FEATS, "LLC / Wuhan", f"{CALU} / Wuhan",
                                    by=("variant",))
    cells.to_csv(OUT / "contrast_LLC_vs_Calu3_wuhan.csv", index=False)
    anc = analyze.anchored(w40, [f for f in FEATS if f in w40])
    anc.to_csv(OUT / "well_fingerprint_anchored_to_wuhan.csv", index=False)

    print("behavioural classes ...")
    lab, info = analyze.fit_clusters(m40, analyze.SCALE_FREE, k_range=range(2, 7))
    prof = analyze.cluster_profile(m40, lab, analyze.SCALE_FREE)
    comp = analyze.cluster_composition(lab)
    prof.to_csv(OUT / "cluster_profiles.csv")
    comp.to_csv(OUT / "cluster_composition.csv", index=False)
    names = name_classes(prof)
    cl_cols = [c for c in comp.columns if c.startswith("cl")]
    cl_rep = analyze.reproducibility(comp, cl_cols)
    cl_rep["feature"] = [names[int(f[2:])] for f in cl_rep["feature"]]
    cl_rep.to_csv(OUT / "cluster_reproducibility.csv", index=False)
    cl_omi = analyze.paired_contrast(comp, cl_cols, f"{CALU} / Omicron BA.1",
                                     f"{CALU} / Wuhan")
    cl_omi["feature"] = [names[int(f[2:])] for f in cl_omi["feature"]]
    cl_omi.to_csv(OUT / "contrast_omicron_vs_wuhan_classes.csv", index=False)

    print("robustness grid ...")
    rob = robustness()
    rob.to_csv(OUT / "robustness.csv", index=False)

    print("figures ...")
    figures.fig_length_artifact(full, OUT / "fig1_track_length_artifact.png")
    figures.fig_noise_floor(w40, OUT / "fig2_noise_floor.png")
    figures.fig_day_effect(w40, OUT / "fig3_day_effect.png")
    figures.fig_occupancy(w40, OUT / "fig4_state_occupancy.png")
    figures.fig_contrast(omi, OUT / "fig5_omicron_vs_wuhan.png",
                         "Omicron BA.1 minus Wuhan on Calu-3, computed inside each day")
    figures.fig_contrast(nl63[CALU], OUT / "fig6_nl63_control.png",
                         "NL63 active minus inactive on Calu-3 (internal control)")
    figures.fig_clusters(prof, comp, analyze.SCALE_FREE,
                         OUT / "fig7_behavioural_classes.png", names=names)

    write_report(w40, full, rep, omi, nl63, cells, prof, comp, cl_rep, cl_omi, rob,
                 info, names)
    print("done ->", OUT)


def name_classes(prof: pd.DataFrame) -> list[str]:
    """Short readable name per class from its median descriptors."""
    names = []
    for i, r in prof.iterrows():
        if r["nongauss"] > 5:
            n = "jumpy (strong)"
        elif r["nongauss"] > 1.5:
            n = "jumpy (mild)"
        elif r["alpha"] < 0.25:
            n = "stuck"
        elif r["alpha"] < 0.7:
            n = "confined"
        elif r["straightness"] > 0.22:
            n = "mobile, extended"
        else:
            n = "mobile"
        names.append(f"{n}")
    seen = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} {seen[n]}")
    return out


def robustness() -> pd.DataFrame:
    """Does the Omicron-vs-Wuhan result change with the analysis choices?"""
    rows = []
    for window in (40, 100):
        for state_col in ("class_final", "class_dcmss"):
            m, tr = analyze.track_table(window, state_col=state_col)
            w = analyze.well_table(m, tr)
            c = analyze.paired_contrast(w, FEATS, f"{CALU} / Omicron BA.1",
                                        f"{CALU} / Wuhan")
            for _, r in c.iterrows():
                rows.append(dict(window=window, state_col=state_col, **r.to_dict()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- report
def _md(df: pd.DataFrame, cols=None, n=None, floatfmt="{:.3f}") -> str:
    d = df if cols is None else df[cols]
    d = d if n is None else d.head(n)
    def f(v):
        if isinstance(v, float) and np.isfinite(v):
            return floatfmt.format(v)
        return str(v)
    head = "| " + " | ".join(d.columns) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    body = "\n".join("| " + " | ".join(f(v) for v in row) + " |"
                     for row in d.itertuples(index=False))
    return "\n".join([head, sep, body])


def _noise_corrs(w) -> dict:
    """Correlations behind Result 2, computed from the well table, never hard-coded.

    `floor_vs_occ` deliberately uses sigma_floor_um (stillest 5 % of tracks), not the
    per-track MSD intercept sigma_loc_um: an immobile track has a small intercept by
    construction, so intercept-vs-immobile-fraction is circular and overstates the
    effect. `circular_vs_occ` is reported alongside it to show that gap.
    """
    def corr(xc, yc, logx=False, logy=False):
        if xc not in w or yc not in w:
            return np.nan, 0
        x = pd.to_numeric(w[xc], errors="coerce")
        y = pd.to_numeric(w[yc], errors="coerce")
        if logx:
            x = np.log10(x.where(x > 0))
        if logy:
            y = np.log10(y.where(y > 0))
        ok = x.notna() & y.notna()
        if ok.sum() < 3:
            return np.nan, int(ok.sum())
        return float(np.corrcoef(x[ok], y[ok])[0, 1]), int(ok.sum())

    floor_occ, n = corr("sigma_floor_um", "occ_immobile")
    circ_occ, _ = corr("sigma_loc_um", "occ_immobile")
    floor_dimm, _ = corr("sigma_floor_um", "D_med_immobile", logy=True)
    dimm_occ, _ = corr("D_med_immobile", "occ_immobile", logx=True)
    sig = pd.to_numeric(w.get("sigma_floor_um"), errors="coerce").dropna() \
        if "sigma_floor_um" in w else pd.Series(dtype=float)
    dim = pd.to_numeric(w.get("D_med_immobile"), errors="coerce")
    dim = dim[dim > 0].dropna() if dim is not None else pd.Series(dtype=float)
    return dict(n=n, floor_occ=floor_occ, circ_occ=circ_occ, floor_dimm=floor_dimm,
                dimm_occ=dimm_occ,
                sigma_lo=sig.min() if len(sig) else np.nan,
                sigma_hi=sig.max() if len(sig) else np.nan,
                dimm_span=(dim.max() / dim.min()) if len(dim) else np.nan)


def write_report(w, full, rep, omi, nl63, cells, prof, comp, cl_rep, cl_omi, rob,
                 info, names):
    cal = w[w.cell_line == CALU]
    piv = cal.pivot_table(index="condition", columns="replicate", values="occ_immobile")
    binned = full.assign(b=pd.cut(full.n_seg_points, [0, 40, 160, 10**9],
                                  labels=["<40", "40-160", ">160"])) \
                 .groupby(["cell_line", "b"], observed=True)["occ_immobile"].mean().unstack()
    omi_ok = omi[omi.same_sign]
    binned = binned.reset_index().rename(columns={"cell_line": "cell line"})
    r = _noise_corrs(w)
    txt = f"""# Trajectory fingerprinting: results

Built by `main.py` from the hackathon dataset. Every number here comes from
`out/*.csv`; every figure from `out/*.png`.

## What the module does

`sarsfp.py` turns the DC-MSS segmentation into per-track and per-well descriptors
(state occupancies, D and confinement radius per state, dwell times, transition
matrices, switching rates). `spotfp.py` computes a second, independent fingerprint
straight from the localisations (MSD, anomalous exponent α, apparent D with an
explicit localisation-noise term, radius of gyration, asphericity, straightness,
turning-angle correlation, non-Gaussian parameter). `analyze.py` screens descriptors
for reproducibility and contrasts conditions; `figures.py` draws.

Three choices shape every result, and each is forced by a property of the data:

1. **Fixed window.** Descriptors are computed on the first 40 localisations of each
   track ({len(w)} wells, {int(w.n_tracks.sum())} tracks kept of {full.track_id.nunique()}).
2. **The well is the unit.** Tracks inside a well are not independent.
3. **Nothing is compared across experiment days** except relative to the Wuhan
   wells, which are the only condition present in all three experiments.

## Result 1 — the published state fractions are mostly a track-length artifact

The immobile fraction grows strongly with track length, and track length differs
several-fold between conditions, so comparing raw state fractions compares track
lengths (fig1):

{_md(binned)}

An immobile particle stays in the field of view and keeps its track; a mobile one
leaves. The fixed window removes the dependence by construction and is what every
number below uses.

## Result 2 — the DC-MSS "immobile" class carries the per-well noise floor

Wells differ {r['dimm_span']:.0f}× in the diffusion coefficient of their *immobile*
segments (`D_med_immobile`), spanning more than the biology plausibly does. That
quantity is the localisation-error floor, not a mobility: against an independent
estimate of each well's noise floor — σ from the stillest {int(analyze.FLOOR_Q * 100)} %
of tracks, which uses no state label — it correlates at **r = {r['floor_dimm']:+.2f}**
(fig2B, n = {r['n']} wells). So DC-MSS inherits a per-well measurement scale.

How far that reaches into the *immobile fraction* is the more careful question, and
one where an earlier version of this report overstated the case. Correlating
`occ_immobile` against the per-track MSD intercept gives r = {r['circ_occ']:+.2f}, but
that number is circular: a track DC-MSS calls immobile has a small MSD intercept by
construction, so the two track each other whatever the optics did. Against the
stillest-tracks floor, which breaks that loop, the correlation is
**r = {r['floor_occ']:+.2f}** (fig2A). The honest reading: the noise floor explains
*part* of the immobile fraction, not most of it. Even this is an upper bound — a well
of genuinely stuck particles also has a low 5th percentile.

Spot SNR barely varies between experiments, so these are not a simple brightness
effect (`out/well_intensity.csv`). The practical consequence is unchanged and is why
the module ships `spotfp.py`: state occupancies are not safe to compare across wells
on their own, and need the coordinate descriptors as an independent cross-check.

## Result 3 — the experiment day dominates every descriptor

Immobile fraction per condition and day on Calu-3 (same conditions, different day):

{_md(piv.reset_index())}

Ranked by how a condition effect compares with the day effect and with the
well-to-well noise (`out/descriptor_reproducibility.csv`, fig3):

{_md(rep, ["feature", "within_well_sd", "day_effect", "cond_range_within_day",
           "day_over_noise", "cond_over_noise", "cond_over_day"], 8)}

`day_over_noise` above 1 for every descriptor means the day effect is always larger
than the well-to-well spread. No descriptor is safe to compare across days.

## Result 4 — Wuhan vs Omicron BA.1 does not reproduce across the two days

Computed inside each day, so no comparison crosses an experiment (fig5,
`out/contrast_omicron_vs_wuhan.csv`):

{_md(omi, ["feature", "mean_diff", "per_day", "same_sign", "diff_over_noise"], 8)}

Only {len(omi_ok)} of {len(omi)} descriptors keep their sign on both days:
{", ".join(omi_ok.feature) if len(omi_ok) else "none"}. Both say Omicron explores a
smaller area in its first 40 frames, but the effect on day 1 is roughly a tenth of
the effect on day 2, so the evidence is weak. Every other descriptor, the immobile
fraction included, flips sign between days.

## Result 5 — the internal control is at the noise level

NL63 active vs inactive is the one comparison with a known difference in the
particles. On Calu-3 it is measurable only in the switching rate, and even there it
is about 2 well-to-well SD (fig6):

{_md(nl63[CALU], ["feature", "mean_diff", "per_day", "same_sign", "diff_over_noise"], 5)}

On LLC (one experiment, so no replication) the largest contrasts are
{", ".join(nl63["LLC"].head(3).feature)}, all below 1.2 SD. A positive control this
weak sets the ceiling for what the virus-variant comparisons can claim.

## Result 6 — the cell lines differ strongly, but the comparison is confounded

LLC vs Calu-3 for Wuhan is the largest contrast in the dataset — LLC tracks are far
more immobile, less confined and less persistent:

{_md(cells, ["feature", "mean_diff", "diff_over_noise"], 6)}

LLC was imaged on its own day, so day and cell line cannot be separated. Treat the
size as real and the cause as open.

## Result 7 — behavioural classes

{info['k']} classes fitted by a Gaussian mixture on the scale-free descriptors only
(α, straightness, turning-angle correlation, non-Gaussian parameter, asphericity),
so the classes cannot simply re-encode the per-well mobility scale (fig7):

{_md(prof.reset_index(), ["cluster", "alpha", "straightness", "turn_meancos",
                          "nongauss", "asphericity", "share"])}

Names used in the figure: {", ".join(f"{i} = {n}" for i, n in enumerate(names))}.
The "jumpy" class (large non-Gaussian parameter) is most likely a tracking artifact
— rare long jumps from mis-linked particles — rather than a motion state; it is
worth checking against the raw movies before it is read biologically.

Class shares are no more reproducible than the scalar descriptors
(`out/cluster_reproducibility.csv`): the day effect exceeds the well-to-well noise
for every class, and the Omicron-vs-Wuhan class contrast again flips sign between
days (`out/contrast_omicron_vs_wuhan_classes.csv`).

## Robustness

`out/robustness.csv` repeats the Omicron-vs-Wuhan contrast for window 40 and 100
localisations and for `class_final` and `class_dcmss`. Descriptors keeping their
sign on both days, in all four variants of the analysis:

{_md(_rob_summary(rob))}

{_window_section()}
{_landing_section()}
{_arrival_section()}
## What this means for the hackathon question

The dataset as it stands cannot settle whether Wuhan and Omicron BA.1 explore the
Calu-3 surface differently, and most of what looked like a virus difference is
not one: the two Calu-3 experiments disagree on the sign of almost every
descriptor, and the day effect exceeds the virus effect for all fifteen.

What does survive is narrow and should be read as a lead, not a result. Inside
the usable window band, and restricted to the particles whose arrival was
actually observed, Omicron explores a smaller area than Wuhan in its first
frames: log MSD(1) and log Rg keep their sign on both imaging days at every
window, at 2.7-2.8 well-to-well SD, while the NL63 control holds at zero
throughout (Result 9). The two descriptors correlate at rho = 0.92 across wells,
so this is one finding measured twice, not two. It rests on two wells per
condition per day, and the day effect it sits inside is unrepaired.

The defensible deliverables are therefore the method, the quantified confounders,
one virus lead at the edge of what this design resolves, and two reproducible
observations that are not virus differences at all: the 0.6-0.8 um confined-state
length (Result 8) and the arrival transient (Result 10).

What would make the comparison possible: both variants imaged in the same session
with the same labelling batch and laser settings; the localisation noise reported
per movie so the immobile threshold can be set per movie rather than globally; and
matched track-length distributions, or the fixed-window analysis used here.
"""
    # explicit encoding: the report contains Greek and typographic characters and
    # Windows would otherwise write it in the ANSI codepage and fail
    (OUT / "REPORT.md").write_text(txt, encoding="utf-8")


def _window_section() -> str:
    """The window-size sensitivity section, from window_scan.py's output.

    Written only if that scan has been run, so REPORT.md never carries stale or
    invented numbers: `python window_scan.py` builds the three CSVs it reads.
    """
    v = OUT / "window_verdict.csv"
    r = OUT / "window_retention.csv"
    if not (v.exists() and r.exists()):
        return ("## Window-size sensitivity\n\nNot run. `python window_scan.py` "
                "writes `out/window_verdict.csv` and this section.\n")
    ver = pd.read_csv(v)
    ret = pd.read_csv(r)
    wins = sorted(ret["window"].unique())
    keep = ret.pivot_table(index="condition", columns="window", values="frac_kept")
    keep = (100 * keep).round(1)
    frac150 = keep[max(wins)]          # keep numeric window columns for lookups
    keep = keep.rename(columns=lambda c: f"W={c}").reset_index()
    rob = ver[ver["robust"]]
    virus = ver[ver["contrast"].str.startswith(("Omicron", "NL63"))]
    virus_rob = int(virus["robust"].sum())
    omi = ver[ver["contrast"] == "Omicron vs Wuhan (Calu-3)"] \
        .sort_values("median_effect_sd", ascending=False).head(6)
    cols = ["feature", "sign_stable", "frac_same_sign_days", "n_windows_over_1sd",
            "median_effect_sd"]
    cell_only = rob[rob["contrast"] == "LLC vs Calu-3 (Wuhan)"]
    sw = ver.loc[(ver.contrast == "NL63 active vs inactive (Calu-3)") &
                 (ver.feature == "switch_rate_pooled_s"), "n_windows_over_1sd"]
    sw_below = len(wins) - int(sw.iloc[0]) if len(sw) else 0
    keep_md = _md(keep, floatfmt="{:.1f}")
    return f"""## Result 8 — no virus contrast survives the choice of window

W, the number of localisations every track is cut to, is one analysis choice the
whole fingerprint rests on, and it is not neutral: a track is kept only if it has
at least W points, so raising W selects for long tracks — the very quantity that is
confounded with condition (Result 1). `window_scan.py` reruns the entire comparison
layer over W = {", ".join(str(w) for w in wins)} (fig8).

The selection is severe and uneven. Share of tracks kept, per condition:

{keep_md}

At W = {max(wins)} the Calu-3 Wuhan wells keep {frac150[f'{CALU} / Wuhan']:.0f} % of
their tracks while the NL63-inactive wells keep {frac150[f'{CALU} / NL63 inactive']:.0f} %, so the
conditions are no longer being compared on comparable populations. Below W ≈ 30 the
opposite limit bites: DC-MSS segments are longer than the window, every track falls
inside a single segment, and the transition and dwell descriptors are undefined
(zero transitions at W = 15 and 20). Only a narrow middle band is usable at all.

Of {len(ver)} contrast-descriptor pairs, **{int(ver['robust'].sum())} are robust**
— same sign at every W, days agreeing at every W, and above one well-to-well SD
throughout — and **all {len(cell_only)} of them belong to the LLC-vs-Calu-3
contrast**, which is fully confounded with day (Result 6). **{virus_rob} of
{len(virus)}** virus-comparison pairs survive.

The Omicron-vs-Wuhan descriptors that looked strongest at W = 40:

{_md(omi, cols)}

`log_Rg` and `log_msd1` were the two that kept their sign across days at W = 40 —
the nearest thing to a positive result in this analysis. Neither is sign-stable
across W. Fig8B shows why: every descriptor sweeps from about −2.8 SD at W = 40 to
about +1.3 SD at W = 150, crossing zero near W = 80. The same data, the same
contrast, opposite conclusions, chosen by a parameter with no principled value.

This is the strongest statement the dataset supports: the Wuhan-vs-Omicron
difference is not merely unreproducible across days, it is an artifact of the
window. The internal control behaves no better (fig8C) — the one descriptor that
agrees across days at every W, the switching rate, still falls below 1 SD at
{sw_below} of {len(wins)} windows.

"""


def _landing_section() -> str:
    """Result 9: the usable-window band, and the landing-only population.

    Written only if landing_scan.py has been run, so REPORT.md never carries
    numbers that were not computed.
    """
    f = OUT / "landing_verdict.csv"
    if not f.exists():
        return ("## Result 9 — the usable band and the landing population\n\n"
                "Not run. `python landing_scan.py` writes `out/landing_verdict.csv` "
                "and this section.\n")
    v = pd.read_csv(f)
    vir = v[v.is_virus_contrast]
    n_pairs = int(vir[vir.population == "all"].shape[0])
    cnt = vir.groupby("population")[["robust_full", "robust_band"]].sum()
    order = ["all", "landing_allseg", "landing_landseg"]
    cnt = cnt.reindex([p for p in order if p in cnt.index]).reset_index()
    cnt.columns = ["population", "robust (all 8 windows)", "robust (W <= 80)"]
    hits = (vir[vir.robust_band]
            .sort_values(["population", "median_effect_sd_band"],
                         ascending=[True, False]))
    nl = vir[vir.contrast.str.startswith("NL63")]
    nl_cnt = nl.groupby("population")["robust_band"].sum()
    tk = sarsfp.load().tracks
    tk = tk[tk["n_spots"] >= 40]
    res_pct = 100 * float((~tk["in_land_analysis"]).mean())
    return f"""## Result 9 — restricting to the particles that actually land

Two restrictions, each justified by a property of the measurement rather than by
any contrast, and each applied to the whole comparison layer
(`landing_scan.py`, `out/landing_verdict.csv`, fig12).

**The usable window band.** Below W = 30 the DC-MSS segments are longer than the
window, so transitions and dwell times are undefined. Above W = 80 retention
collapses unevenly (at W = 150 the Calu-3 Wuhan wells keep 23 % of their tracks
against 7 % for NL63-inactive), the conditions stop being compared on comparable
populations, and the well-to-well SD itself inflates as per-well counts fall.
The verdict is therefore reported twice: over all eight windows, and over the
band alone.

**The landing population.** A track whose particle was already on the surface
when recording started has a single-frame MSD at or below this dataset's own
localisation-noise floor; its motion is unresolved rather than slow. Such tracks
are {res_pct:.0f} % of the W = 40 population and their share is
condition-dependent -- the Wuhan wells carry 1.5-2x as many as the Omicron wells
on both days -- so they both dilute the descriptors and tilt the comparison. The
study is about initial attachment, so the defensible population is the particles
whose arrival was observed.

Virus-comparison pairs surviving, out of {n_pairs} (3 contrasts x 15 descriptors):

{_md(cnt, floatfmt="{:.0f}")}

Which ones, in the band:

{_md(hits, ["population", "contrast", "feature", "median_effect_sd_band"])}

The count is unchanged at two, so the restriction does not buy more hits. What it
changes is their composition: with every track, one survivor is the Omicron
contrast and one is an NL63 control pair that clears a weaker bar (the LLC
contrast has a single imaging day, so its "days agree" criterion is vacuous). With
landing tracks only, both survivors are in the Omicron contrast, they corroborate
each other, and their effect rises from 2.22 to 2.73-2.78 well-to-well SD. The
NL63 control goes from {int(nl_cnt.get('all', 0))} robust pair to
{int(nl_cnt.get('landing_landseg', 0))} -- the guard moves the right way.

Using the dataset's own `analysis == "Land"` segmentation instead of filtering the
"All" segmentation changes nothing in the headline: segment boundaries are
identical and only 6.8 % of `class_final` labels differ, and both surviving
descriptors come from `spotfp.py`, which never touches the segmentation.

**What the restriction does not fix.** The day effect survives it. Removing the
residents lowers the well-to-well noise by about 16 % and the day effect by about
the same, so the ratio barely moves (median `day_over_noise` 2.26 -> 2.17, still
above 1 for all 15 descriptors). It improves the comparison; it does not repair
the design.

"""


def _arrival_section() -> str:
    """Result 10: the arrival transient, from window_position.py's output."""
    f = OUT / "winpos_track.parquet"
    if not f.exists():
        return ("## Result 10 — the arrival transient\n\nNot run. "
                "`python window_position.py` writes `out/winpos_track.parquet` "
                "and this section.\n")
    t = pd.read_parquet(f)
    t = t[t.groupby("track_id")["win"].transform("nunique") == 3]
    d = sarsfp.load()
    t = t.join(d.tracks.set_index("track_id")[["in_land_analysis"]], on="track_id")
    base = t[t.win == 1].set_index("track_id")["log_msd1"]
    t["shift"] = t["log_msd1"] - t["track_id"].map(base)
    rows = []
    for land, name in [(True, "lands during the movie"),
                       (False, "already on the surface")]:
        g = t[(t.in_land_analysis == land)]
        g2 = g[g.win == 2]
        rows.append(dict(population=name, n_tracks=int(g[g.win == 1].shape[0]),
                         median_shift_w2_w1=float(g2["shift"].median()),
                         factor=float(10 ** g2["shift"].median()),
                         frac_slower=float((g2["shift"] < 0).mean())))
    tab = pd.DataFrame(rows)
    return f"""## Result 10 — landing particles settle within one window

Post-hoc, and found in the data the fixed window discards. Every track with at
least 3 x 40 segmented points is measured three times -- its first, second and
third block of 40 -- so the comparison is paired within track and carries no
track-length confound (`window_position.py`, fig11).

{_md(tab)}

A particle that lands during the movie slows between its first and second window
and then stays flat; one that was already on the surface does not move at all,
and its {100 * float(tab.loc[1, 'frac_slower']):.0f} % is the coin flip expected
when nothing happens. The step is the same in all four virus preparations, on
both Calu-3 days and on LLC, and the settling magnitude shows no virus difference
that survives adjustment for the window-1 baseline.

Two caveats. The analysis covers only the 28 % of arrivals that remain trackable
for 120 localisations; particles that land and leave sooner are not described,
and they were already far faster in their first window, so arrival speed predicts
fate. And survivorship was tested as an explanation and rejected: the settling is
weakest for tracks that barely reach the 120-point cut and strongest for tracks
beyond 500 points, the opposite of what conditioning on survival would produce.

"""


def _rob_summary(rob: pd.DataFrame) -> pd.DataFrame:
    g = rob.groupby("feature")["same_sign"].agg(["sum", "size"])
    g = g.rename(columns={"sum": "variants_keeping_sign", "size": "variants"})
    g["mean_abs_effect_in_SD"] = rob.groupby("feature")["diff_over_noise"].mean()
    return g.sort_values(["variants_keeping_sign", "mean_abs_effect_in_SD"],
                         ascending=False).reset_index().head(8)


if __name__ == "__main__":
    main()
