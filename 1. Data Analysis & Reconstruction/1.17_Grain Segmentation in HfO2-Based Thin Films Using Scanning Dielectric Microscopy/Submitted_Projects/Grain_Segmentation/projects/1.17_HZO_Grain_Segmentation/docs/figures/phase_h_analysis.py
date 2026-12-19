"""Phase H analysis: physical float values, Forward/Backward scans, Error Signal channels, calibrated sizes.

Inputs : results/phase_h_runs/physical_v1 (from src.segmentation.physical_runner),
         the organizers' final snapshot f4c949c (float values, for registration and roughness),
         results/phase_g_runs/multimodal_v2 (8-bit preview-based masks, for the preview sensitivity check).
Outputs: docs/phase_h_*.csv and docs/figures/phase_h_*.png. Nothing existing is modified.
Sizes: pixels, and nm using the organizer-stated 500 nm / 256 px (1.953 nm per pixel).
Regions are candidate morphological regions, not validated grains. No significance tests.
"""

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile as tf
from scipy.signal.windows import hann
from skimage.registration import phase_cross_correlation
from skimage.segmentation import find_boundaries

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.segmentation.physical_runner import CHANNELS as CH_SRC, NM_PER_PIXEL, find_file, to_uint8  # noqa: E402
from src.smartscan_io import read_smartscan  # noqa: E402

DOCS, FIG = ROOT / "docs", ROOT / "docs" / "figures"
RUN = ROOT / "results" / "phase_h_runs" / "physical_v1"
OLD = ROOT / "results" / "phase_g_runs" / "multimodal_v2"
SNAP = ROOT.parents[1] / "2026_SKKU_Hackathon" / "organizer_upload_f4c949c"

MATERIALS = ["HZO", "HfO2", "ZrO2"]
POSITIONS = ["Position 1", "Position 2", "Position 3"]
FIELDS = [(m, p) for m in MATERIALS for p in POSITIONS]
CHANNELS = list(CH_SRC)
DIRS = ["Forward", "Backward"]
SELECTED = {"otsu": "otsu_open1_close1_min16", "adaptive": "adaptive_b31_o0_open1_close1_min16", "watershed": "watershed_s1_d9_min16"}
PRIMARY = "watershed"
MIN_REGIONS = 30
NULL_SHIFTS = [(16, 0), (0, 16), (24, 24), (-32, 16), (40, -24), (-20, -36)]
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#6b6b6b"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MAT_COLOR = dict(zip(MATERIALS, (BLUE, ORANGE, AQUA)))
TICK = {"SDM Z Height": "SDM\ntopo", "SDM Aux4": "SDM\namp.", "SDM Aux5": "SDM\nphase", "SDM Error": "SDM\nerror",
        "PFM Z Height": "PFM\ntopo", "PFM Aux2": "PFM\namp.", "PFM Aux3": "PFM\nphase", "PFM Error": "PFM\nerror"}
TYPE = {"Z Height": BLUE, "Aux4": ORANGE, "Aux2": ORANGE, "Aux5": AQUA, "Aux3": AQUA, "Error": GREY}
NOTE = "Candidate regions from classical segmentation, not validated grains. nm from the organizer-stated 0.5 um / 256 px."


def tcolor(ch):
    return TYPE[ch.split(" ", 1)[1]]


def foot(fig, x, y, text, width=150, **kw):
    fig.text(x, y, "\n".join(textwrap.wrap(text, width)), va="top", fontsize=7, color=INK2, **kw)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b0b0b0")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def savefig(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def stem(m, p):
    return f"{m}_{p.replace(' ', '_')}"


def mask(channel, d, m, p, cfg, base=RUN):
    slug = f"{channel.replace(' ', '_')}__{d}" if base == RUN else channel.replace(" ", "_")
    return tf.imread(base / "masks" / slug / f"{stem(m, p)}_{cfg}.tiff")


bd = lambda lab: find_boundaries(lab, mode="outer")


def iou_ref(x, y):
    """Boundary IoU of two boolean maps and the mean IoU after circular shifts of y (chance reference)."""
    iou = (x & y).sum() / (x | y).sum()
    ref = np.mean([(x & np.roll(y, s, axis=(0, 1))).sum() / (x | np.roll(y, s, axis=(0, 1))).sum() for s in NULL_SHIFTS])
    return float(iou), float(ref)


def summarize(df, keys):
    g = df.groupby(keys).agg(n=("iou", "size"), iou_mean=("iou", "mean"), iou_min=("iou", "min"), iou_max=("iou", "max"),
                             reference_mean=("reference", "mean"), above=("above", "sum")).reset_index()
    g["excess"] = g.iou_mean - g.reference_mean
    return g.round(4)


# ------------------------------------------------------------------ A. input values and roughness
iv = pd.read_csv(RUN / "tables" / "input_values.csv")
iv.round(6).to_csv(DOCS / "phase_h_input_value_statistics.csv", index=False)
z = iv[iv.channel.str.endswith("Z Height")].copy()
z["rms_nm"] = z["std"] * 1000.0  # Z Height is stored in um; line-flattened, so this is relative roughness only
zs = z.groupby(["channel", "direction", "material"]).rms_nm.agg(position_mean="mean", position_min="min", position_max="max").reset_index()
zs.round(3).to_csv(DOCS / "phase_h_topography_rms_nm_by_material.csv", index=False)
z[["channel", "direction", "material", "position", "rms_nm", "min", "max"]].round(4).to_csv(DOCS / "phase_h_topography_rms_nm_by_field.csv", index=False)

# ------------------------------------------------------------------ B. counts and sizes
diag = pd.read_csv(RUN / "tables" / "segmentation_diagnostics.csv")
areas = pd.read_csv(RUN / "tables" / "region_areas.csv")
marker = pd.read_csv(RUN / "tables" / "marker_refinement_counts.csv")
sel = {v: k for k, v in SELECTED.items()}
counts = diag[diag.config_id.isin(sel)].copy()
counts["method"] = counts.config_id.map(sel)
counts[["channel", "direction", "material", "position", "method", "region_count", "foreground_fraction"]].round(4).to_csv(
    DOCS / "phase_h_channel_region_counts.csv", index=False)
csum = counts.groupby(["channel", "direction", "method"]).region_count.agg(fields="size", min="min", median="median", max="max").reset_index()
csum.to_csv(DOCS / "phase_h_channel_summary_selected_configs.csv", index=False)
counts.groupby(["channel", "direction", "method"]).region_count.apply(lambda s: int((s < MIN_REGIONS).sum())).rename("fields_below_30").reset_index().to_csv(
    DOCS / "phase_h_fields_below_30_regions.csv", index=False)

sa = areas[areas.config_id.isin(sel)].copy()
sa["method"] = sa.config_id.map(sel)
sa["diameter_nm"] = sa.diameter_pixels * NM_PER_PIXEL
rows = []
for (ch, d, meth, m, p), g in sa.groupby(["channel", "direction", "method", "material", "position"]):
    rows.append(dict(channel=ch, direction=d, method=meth, material=m, position=p, regions=len(g),
                     median_diameter_px=g.diameter_pixels.median(), median_diameter_nm=g.diameter_nm.median(),
                     q25_nm=g.diameter_nm.quantile(.25), q75_nm=g.diameter_nm.quantile(.75),
                     edge_band_fraction=g.touches_edge_band.mean(), fewer_than_30=len(g) < MIN_REGIONS))
byfield = pd.DataFrame(rows)
byfield.round(4).to_csv(DOCS / "phase_h_region_stats_by_field.csv", index=False)
rep = byfield.groupby(["channel", "direction", "method", "material"]).median_diameter_nm.agg(
    replicates="size", mean_of_field_medians="mean", min_field_median="min", max_field_median="max").reset_index()
rep.round(2).to_csv(DOCS / "phase_h_replicate_spread_median_diameter_nm.csv", index=False)
pooled = []
for (ch, d, meth, m), g in sa.groupby(["channel", "direction", "method", "material"]):
    pooled.append(dict(channel=ch, direction=d, method=meth, material=m, regions=len(g), median_diameter_px=g.diameter_pixels.median(),
                       median_diameter_nm=g.diameter_nm.median(), iqr_nm=g.diameter_nm.quantile(.75) - g.diameter_nm.quantile(.25),
                       p5_nm=g.diameter_nm.quantile(.05), p95_nm=g.diameter_nm.quantile(.95), edge_band_fraction=g.touches_edge_band.mean(),
                       median_area_nm2=(g.area_pixels2 * NM_PER_PIXEL ** 2).median()))
pd.DataFrame(pooled).round(3).to_csv(DOCS / "phase_h_region_stats_by_material_channel.csv", index=False)

mk = marker.groupby(["channel", "direction"]).agg(fields=("material", "size"), legacy_median=("legacy_regions", "median"), refined_median=("refined_regions", "median"),
                                                   refined_min=("refined_regions", "min"), refined_max=("refined_regions", "max"),
                                                   accepted_merges=("accepted_merges", "sum")).reset_index()
mk.to_csv(DOCS / "phase_h_refinement_summary.csv", index=False)
marker.to_csv(DOCS / "phase_h_refinement_counts_all_fields.csv", index=False)

# ------------------------------------------------------------------ C. Forward vs Backward (same scan, same channel)
fb = []
for ch in CHANNELS:
    for m, p in FIELDS:
        for meth, cfg in SELECTED.items():
            iou, ref = iou_ref(bd(mask(ch, "Forward", m, p, cfg)), bd(mask(ch, "Backward", m, p, cfg)))
            fb.append(dict(channel=ch, material=m, position=p, method=meth, iou=iou, reference=ref, above=iou > ref))
fbd = pd.DataFrame(fb)
fbd.round(4).to_csv(DOCS / "phase_h_forward_backward_boundary_iou.csv", index=False)
fbs = summarize(fbd, ["method", "channel"])
fbs.to_csv(DOCS / "phase_h_forward_backward_boundary_iou_summary.csv", index=False)

# ------------------------------------------------------------------ D. between channels, within modality
def pairs(mod):
    c = [x for x in CHANNELS if x.startswith(mod)]
    return [(a, b) for i, a in enumerate(c) for b in c[i + 1:]]


PAIRS = pairs("SDM") + pairs("PFM")
bw = []
for d in DIRS:
    for m, p in FIELDS:
        for meth, cfg in SELECTED.items():
            maps = {c: bd(mask(c, d, m, p, cfg)) for c in CHANNELS}
            for a, b in PAIRS:
                iou, ref = iou_ref(maps[a], maps[b])
                bw.append(dict(direction=d, material=m, position=p, method=meth, pair=f"{a} vs {b}", iou=iou, reference=ref, above=iou > ref))
bwd = pd.DataFrame(bw)
bwd.round(4).to_csv(DOCS / "phase_h_boundary_iou_between_channels.csv", index=False)
bws = summarize(bwd, ["method", "pair"])
bws.to_csv(DOCS / "phase_h_boundary_iou_between_channels_summary.csv", index=False)
summarize(bwd, ["method", "direction", "pair"]).to_csv(DOCS / "phase_h_boundary_iou_between_channels_by_direction.csv", index=False)

# ------------------------------------------------------------------ E. preview (8-bit) versus physical-value input, Backward scans
pv = []
for ch in [c for c in CHANNELS if not c.endswith("Error")]:
    for m, p in FIELDS:
        for meth, cfg in SELECTED.items():
            iou, ref = iou_ref(bd(mask(ch, "Backward", m, p, cfg)), bd(mask(ch, None, m, p, cfg, base=OLD)))
            old_n = len(np.unique(mask(ch, None, m, p, cfg, base=OLD))) - 1
            new_n = len(np.unique(mask(ch, "Backward", m, p, cfg))) - 1
            pv.append(dict(channel=ch, material=m, position=p, method=meth, iou=iou, reference=ref, above=iou > ref, regions_preview=old_n, regions_physical=new_n))
pvd = pd.DataFrame(pv)
pvd.round(4).to_csv(DOCS / "phase_h_preview_vs_physical_input.csv", index=False)
pvs = summarize(pvd, ["method", "channel"])
pvs["regions_preview_median"] = pvd.groupby(["method", "channel"]).regions_preview.median().reindex(pd.MultiIndex.from_frame(pvs[["method", "channel"]])).to_numpy()
pvs["regions_physical_median"] = pvd.groupby(["method", "channel"]).regions_physical.median().reindex(pd.MultiIndex.from_frame(pvs[["method", "channel"]])).to_numpy()
pvs.to_csv(DOCS / "phase_h_preview_vs_physical_input_summary.csv", index=False)
sat = []
for f in sorted(SNAP.glob("*/Position */*/*.tiff")):
    a = tf.imread(f)
    parts = f.name.split("_")
    sat.append(dict(material=f.parents[2].name, position=f.parents[1].name, modality=f.parent.name, file=f.name,
                    fraction_preview_at_0_or_255=float(np.mean((a == 0) | (a == 255)))))
sat = pd.DataFrame(sat)
sat["channel"] = sat.file.str.extract(r"^\d+_(.*?)_(?:Forward|Backward)")[0]
sat.groupby(["modality", "channel"]).fraction_preview_at_0_or_255.agg(images="size", mean="mean", max="max").round(4).reset_index().to_csv(
    DOCS / "phase_h_preview_saturation.csv", index=False)

# ------------------------------------------------------------------ F. PFM -> SDM registration from line-flattened topography (organizer-recommended method)
win = np.outer(hann(256), hann(256))
topo = lambda mod, d, m, p: read_smartscan(find_file(SNAP, m, p, mod, "Z Height", d)).values
pr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def register(a, b):
    shift, _, _ = phase_cross_correlation((a - a.mean()) * win, (b - b.mean()) * win, upsample_factor=1)
    dy, dx = int(shift[0]), int(shift[1])
    sl = (slice(abs(dy), 256 - abs(dy)), slice(abs(dx), 256 - abs(dx)))
    return dy, dx, sl, pr(a[sl], np.roll(b, (dy, dx), axis=(0, 1))[sl])


TZ = {(d, f, mod): topo(mod, d, *f) for d in DIRS for f in FIELDS for mod in ("SDM", "PFM")}
SHIFT, rr = {}, []
for d in DIRS:
    for f in FIELDS:
        dy, dx, _, r_after = register(TZ[(d, f, "SDM")], TZ[(d, f, "PFM")])
        SHIFT[(d, f)] = (dy, dx)
        mism = [register(TZ[(d, f, "SDM")], TZ[(d, g, "PFM")])[3] for g in FIELDS if g != f]
        rr.append(dict(direction=d, material=f[0], position=f[1], shift_dy_px=dy, shift_dx_px=dx, shift_dy_nm=round(dy * NM_PER_PIXEL, 1),
                       shift_dx_nm=round(dx * NM_PER_PIXEL, 1), pearson_zero_shift=pr(TZ[(d, f, "SDM")], TZ[(d, f, "PFM")]),
                       pearson_after_shift=r_after, mismatched_after_shift_mean=float(np.mean(mism)), mismatched_after_shift_max=float(np.max(mism))))
reg = pd.DataFrame(rr)
reg.round(4).to_csv(DOCS / "phase_h_pfm_sdm_topography_registration.csv", index=False)
agree = reg.pivot_table(index=["material", "position"], columns="direction", values=["shift_dy_px", "shift_dx_px"])
agree.columns = [f"{a}_{b}" for a, b in agree.columns]
agree = agree.reset_index()
agree["forward_backward_shift_difference_px"] = np.hypot(agree.shift_dy_px_Forward - agree.shift_dy_px_Backward, agree.shift_dx_px_Forward - agree.shift_dx_px_Backward).round(2)
agree.to_csv(DOCS / "phase_h_registration_forward_vs_backward_shift.csv", index=False)

CROSS = [("PFM Z Height", "SDM Z Height"), ("PFM Aux2", "SDM Aux4"), ("PFM Aux3", "SDM Aux5"), ("PFM Aux2", "SDM Aux5"), ("PFM Aux3", "SDM Aux4"),
         ("PFM Error", "SDM Error"), ("PFM Error", "SDM Z Height"), ("PFM Z Height", "SDM Error")]
cx = []
for d in DIRS:
    for m, p in FIELDS:
        dy, dx = SHIFT[(d, (m, p))]
        sl = (slice(abs(dy), 256 - abs(dy)), slice(abs(dx), 256 - abs(dx)))
        for meth, cfg in SELECTED.items():
            maps = {c: bd(mask(c, d, m, p, cfg)) for c in CHANNELS}
            for a, b in CROSS:
                x0, y0 = maps[b], maps[a]
                before, _ = iou_ref(x0, y0)
                iou, ref = iou_ref(x0[sl], np.roll(y0, (dy, dx), axis=(0, 1))[sl])
                cx.append(dict(direction=d, material=m, position=p, method=meth, pair=f"{a} vs {b}", iou_unregistered=before, iou=iou, reference=ref, above=iou > ref))
cxd = pd.DataFrame(cx)
cxd.round(4).to_csv(DOCS / "phase_h_boundary_iou_cross_modality_registered.csv", index=False)
cxs = summarize(cxd, ["method", "pair"])
cxs["iou_unregistered_mean"] = cxd.groupby(["method", "pair"]).iou_unregistered.mean().reindex(pd.MultiIndex.from_frame(cxs[["method", "pair"]])).round(4).to_numpy()
cxs.to_csv(DOCS / "phase_h_boundary_iou_cross_modality_registered_summary.csv", index=False)

# ------------------------------------------------------------------ G. figures
# H1: Forward vs Backward repeatability
w = fbs[fbs.method == PRIMARY].set_index("channel").reindex(CHANNELS)
fig, ax = plt.subplots(figsize=(8.5, 3.9))
style(ax)
x = np.arange(len(CHANNELS))
for i, c in enumerate(CHANNELS):
    ax.bar(i, w.loc[c, "iou_mean"], 0.62, color=tcolor(c), hatch="//" if c.startswith("PFM") else None, edgecolor="white", lw=0)
    ax.plot([i - .31, i + .31], [w.loc[c, "reference_mean"]] * 2, color=INK, lw=1.6)
    ax.text(i, w.loc[c, "iou_mean"] + 0.012, f"{w.loc[c, 'iou_mean']:.2f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(x, [TICK[c] for c in CHANNELS], fontsize=8)
ax.set_ylabel("boundary IoU, Forward vs Backward", fontsize=9, color=INK2)
ax.set_ylim(0, max(0.45, w.iou_mean.max() + 0.08))
ax.set_title("Same scan, same channel: how repeatable are the candidate boundaries? (watershed, 9 fields)", fontsize=9.5, color=INK, loc="left")
foot(fig, 0.08, 0.0, "Black bar = mean IoU after circular shifts of the Backward map (chance level). Hatched = PFM. Blue topography, orange amplitude, aqua phase, grey error signal. " + NOTE, 120)
savefig(fig, "phase_h_forward_backward_repeatability.png")

# H2: within-modality channel pairs, excess over chance, three methods
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
mcol = {"otsu": "#999999", "adaptive": INK2, "watershed": INK}
for ax, mod in zip(axes, ("SDM", "PFM")):
    style(ax)
    pl = [f"{a} vs {b}" for a, b in pairs(mod)]
    for j, meth in enumerate(("otsu", "adaptive", "watershed")):
        g = bws[bws.method == meth].set_index("pair").reindex(pl)
        ax.bar(np.arange(len(pl)) + (j - 1) * 0.26, g.excess, 0.24, color=["#c9c9c9", "#8c8c8c", INK][j], label=meth)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(pl)), [p.replace(f"{mod} ", "").replace(" vs ", "\nvs\n").replace("Z Height", "topo") for p in pl], fontsize=7.5)
    ax.set_title(f"{mod} channels", fontsize=9.5, color=INK, loc="left")
axes[0].set_ylabel("mean boundary IoU minus chance reference", fontsize=9, color=INK2)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
foot(fig, 0.06, 0.0, "Both scan directions pooled (18 field-direction pairs per bar). Chance reference from circular shifts. Amp. = Aux4 (SDM) or Aux2 (PFM); phase = Aux5 (SDM) or Aux3 (PFM). " + NOTE, 150)
savefig(fig, "phase_h_boundary_iou_channel_pairs.png")

# H3: median equivalent diameter by field, nm
fig, ax = plt.subplots(figsize=(11, 4.4))
style(ax)
bf = byfield[byfield.method == PRIMARY]
for i, c in enumerate(CHANNELS):
    for j, m in enumerate(MATERIALS):
        for d, mk_ in (("Forward", "o"), ("Backward", "s")):
            g = bf[(bf.channel == c) & (bf.material == m) & (bf.direction == d)]
            xs = i + (j - 1) * 0.27 + (0.05 if d == "Forward" else -0.05)
            ax.scatter([xs] * len(g), g.median_diameter_nm, s=26, marker=mk_, color=MAT_COLOR[m], edgecolor="white", lw=0.6,
                       alpha=1 if not g.fewer_than_30.any() else 1, zorder=3)
ax.set_xticks(range(len(CHANNELS)), [TICK[c] for c in CHANNELS], fontsize=8)
ax.set_ylabel("median equivalent diameter per field (nm)", fontsize=9, color=INK2)
ax.set_title("Candidate-region size by channel and material: one dot per replicate position (watershed)", fontsize=9.5, color=INK, loc="left")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], marker="o", ls="", color=MAT_COLOR[m]) for m in MATERIALS] + [Line2D([], [], marker="o", ls="", color=GREY), Line2D([], [], marker="s", ls="", color=GREY)],
           MATERIALS + ["Forward", "Backward"], loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.03))
foot(fig, 0.08, 0.0, "Positions 1 to 3 are replicate locations on one sample (organizer statement). Material differences are comparable to the spread between replicates and between methods, so no ranking is claimed. " + NOTE, 150)
savefig(fig, "phase_h_equivalent_diameter_nm_by_field.png")

# H4: topography RMS
fig, ax = plt.subplots(figsize=(7.2, 3.8))
style(ax)
for i, (mod, d) in enumerate([("SDM", "Forward"), ("SDM", "Backward"), ("PFM", "Forward"), ("PFM", "Backward")]):
    for j, m in enumerate(MATERIALS):
        g = z[(z.channel == f"{mod} Z Height") & (z.direction == d) & (z.material == m)]
        ax.scatter([i + (j - 1) * 0.2] * len(g), g.rms_nm, s=30, color=MAT_COLOR[m], hatch=None, edgecolor="white", lw=0.6, zorder=3)
ax.set_xticks(range(4), ["SDM\nForward", "SDM\nBackward", "PFM\nForward", "PFM\nBackward"], fontsize=8)
ax.set_ylabel("RMS of line-flattened Z Height (nm)", fontsize=9, color=INK2)
ax.set_title("Topography RMS per field (0.5 um scans)", fontsize=9.5, color=INK, loc="left")
fig.legend([Line2D([], [], marker="o", ls="", color=MAT_COLOR[m]) for m in MATERIALS], MATERIALS, loc="upper right", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.95, 1.02))
foot(fig, 0.1, 0.0, "Z Height is stored in um (x1000 = nm), line-flattened by a first-order fit per scan line, so values are relative roughness, not absolute. One dot per position.", 110)
savefig(fig, "phase_h_topography_rms_nm.png")

# H5: registration: shifts and cross-modality excess
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
ax = axes[0]
style(ax)
for d, mk_ in (("Forward", "o"), ("Backward", "s")):
    g = reg[reg.direction == d]
    ax.scatter(g.shift_dx_px, g.shift_dy_px, s=30, marker=mk_, color=GREY if d == "Forward" else BLUE, edgecolor="white", lw=0.6, label=d, zorder=3)
ax.set_xlabel("dx (px)", fontsize=9, color=INK2)
ax.set_ylabel("dy (px)", fontsize=9, color=INK2)
ax.set_title("PFM-to-SDM shift from topography (9 fields)", fontsize=9.5, color=INK, loc="left")
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
style(ax)
pl = [f"{a} vs {b}" for a, b in CROSS]
for j, meth in enumerate(("otsu", "adaptive", "watershed")):
    g = cxs[cxs.method == meth].set_index("pair").reindex(pl)
    ax.bar(np.arange(len(pl)) + (j - 1) * 0.26, g.excess, 0.24, color=["#c9c9c9", "#8c8c8c", INK][j], label=meth)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xticks(range(len(pl)), [p.replace("PFM ", "").replace("SDM ", "").replace(" vs ", "\nvs\n").replace("Z Height", "topo") for p in pl], fontsize=7)
ax.set_ylabel("registered IoU minus chance", fontsize=9, color=INK2)
ax.set_title("Registered cross-modality boundary agreement", fontsize=9.5, color=INK, loc="left")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
foot(fig, 0.06, 0.0, "Shift from phase correlation of Forward or Backward Z Height (integer pixels), applied to all channels of the same scan, as the organizers recommend. Labels PFM first, SDM second. " + NOTE, 150)
savefig(fig, "phase_h_pfm_sdm_registration.png")

# H6: overlays HZO Position 2, Forward, watershed, all eight channels
fig, axes = plt.subplots(2, 4, figsize=(11.5, 6.2))
for ax, c in zip(axes.ravel(), CHANNELS):
    mod, tok = CH_SRC[c]
    img, _ = to_uint8(read_smartscan(find_file(SNAP, "HZO", "Position 2", mod, tok, "Forward")).values)
    b = bd(mask(c, "Forward", "HZO", "Position 2", SELECTED[PRIMARY]))
    rgb = np.dstack([img] * 3).astype(float) / 255
    rgb[b] = [0.96, 0.447, 0.188]
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title(c.replace("Z Height", "topography").replace("Aux4", "amplitude (Aux4)").replace("Aux5", "phase (Aux5)").replace("Aux2", "amplitude (Aux2)").replace("Aux3", "phase (Aux3)"), fontsize=8.5, color=INK)
    ax.axis("off")
foot(fig, 0.05, 0.03, "HZO Position 2, Forward scan, watershed configuration; orange = candidate boundaries on the contrast-stretched physical values (0.5 to 99.5 percentile). Field chosen for continuity with earlier pilots, not appearance. " + NOTE, 150)
savefig(fig, "phase_h_boundary_overlays_hzo_position2_all_channels.png")

# H7: preview versus physical sensitivity
w = pvs[pvs.method == PRIMARY].set_index("channel")
fig, ax = plt.subplots(figsize=(7.5, 3.8))
style(ax)
pc = [c for c in CHANNELS if not c.endswith("Error")]
for i, c in enumerate(pc):
    ax.bar(i, w.loc[c, "iou_mean"], 0.62, color=tcolor(c), hatch="//" if c.startswith("PFM") else None, edgecolor="white", lw=0)
    ax.plot([i - .31, i + .31], [w.loc[c, "reference_mean"]] * 2, color=INK, lw=1.6)
    ax.text(i, w.loc[c, "iou_mean"] + 0.012, f"{w.loc[c, 'iou_mean']:.2f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(len(pc)), [TICK[c] for c in pc], fontsize=8)
ax.set_ylabel("boundary IoU, 8-bit preview vs physical input", fontsize=9, color=INK2)
ax.set_title("Does using the 8-bit preview instead of the float values change the boundaries? (watershed, Backward)", fontsize=9, color=INK, loc="left")
foot(fig, 0.1, 0.0, "Black bar = chance reference (circular shifts). Preview-based masks are from the earlier Phase G run. A value near 1 would mean the input choice does not matter. " + NOTE, 110)
savefig(fig, "phase_h_preview_vs_physical_input.png")
print("done")
