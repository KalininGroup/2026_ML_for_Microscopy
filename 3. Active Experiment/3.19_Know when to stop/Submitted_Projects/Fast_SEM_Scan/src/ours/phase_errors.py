"""E6: held-out errors by true phase (PREREGISTRATION.md, H5), from cached probability maps.

    python -m ours.phase_errors --data data/processed --raw data/raw --cache-root cache/probs \\
        --seeds 0 1 2 --out results/e6

For each seed, outer fold, held-out region and single view, the mask p > threshold of the
cached map (ours.predict) is compared pixel by pixel with the region's seven-class
annotation: the raw mask <raw>/Masks/<file_id>_Mask.png, cut to the same centred crop as
the starter's prepare() (crop_yxhw in index.json). A false positive is a pixel predicted
carbide whose true class is not carbide; a false negative is a pixel predicted not carbide
whose true class is carbide. Each is counted under its true class, for all pixels and split
by the Euclidean distance to the nearest pixel of the other label class: near (<= k px) and
bulk (> k px), for k = 2 (the training ignore band) and k = 5; image edges are not
boundaries. Pixel counts are summed over regions before any share or ratio is formed.
Numbers only: no verdict on H5 is computed here.

Test labels are used here for diagnosis only, after all decisions were final. Guards as in
ours.evaluate: the preregistration must exist, outer folds only, a complete cache, each
fold's meta.json checked and each map's fraction equal to meta.json's. The cropped class
map, reduced to carbide / not carbide, must equal the region's label file. Never opens an
image and never imports torch.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .common import REPO_ROOT, SETTINGS, VIEWS, code_sha256

# The only names taken from ours.evaluate (kept in one place; they may move).
from .evaluate import (
    IOU_SENTENCE,
    fold_caches,
    load_checked_map,
    prereg_footer,
    start_run,
    write_csv,
    write_json,
)

PREREG_PATH = REPO_ROOT / "PREREGISTRATION.md"
CARBIDE_RGB = (255, 0, 255)  # the starter's label: mask colour (255, 0, 255), reliable_sem.download.prepare()
KS = (2, 5)  # 2 = SETTINGS["band_radius_px"], the training ignore band
ZONES = ("all", "near_k2", "bulk_k2", "near_k5", "bulk_k5")
H5_SPECIMENS = ("Q980_0h_WC", "Q980_9h_AC")  # the two heat-treated specimens
H5_CLASS = {"Detail": "SecondaryCarbides_Q980", "Overview": "TemperedMartensite_Q980_inclSecCarb"}
AS_CAST = "AsCast"
H5_VIEW = "bse_low"
H5_ZONES = ("all", "bulk_k2", "bulk_k5")
LEVELS = {
    "by_specimen": ("specimen",),
    "by_specimen_field": ("specimen", "field"),
    "by_specimen_etchant": ("specimen", "etchant"),
}
TEST_LABEL_SENTENCE = "Test labels are used here for diagnosis only, after all decisions were final."
PALETTE_PATTERN = r'"(\w+)"\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)'  # as scripts/data_checks.py
CSV_FIELDS = (
    "seed", "fold", "specimen", "roi", "field", "etchant", "view", "zone", "class", "is_carbide",
    "n_pixels", "area_share", "fp", "fn", "fp_share", "nonc_area_share", "enrichment",
    "fn_share", "carb_area_share", "fn_enrichment",
)
REGION_FIELDS = (
    "seed", "fold", "specimen", "roi", "field", "etchant", "view", "n_pixels",
    "reference_fraction", "predicted_fraction", "fp", "fn", "signed_error_pp",
    *(f"{q}_{part}_k{k}" for k in KS for part in ("near", "bulk") for q in ("n", "fp", "fn")),
    *(f"signed_{part}_k{k}_pp" for k in KS for part in ("near", "bulk")),
)


# ------------------------------------------------------------- class maps


def read_palette(raw) -> list[dict]:
    """Class names and colours from <raw>/Classes.txt, in file order. Carbide is the class
    with the starter's label colour (255, 0, 255); every other class is not carbide."""
    path = Path(raw) / "Classes.txt"
    if not path.is_file():
        raise SystemExit(f"class palette not found: {path}")
    found = re.findall(PALETTE_PATTERN, path.read_text(encoding="utf-8"))
    classes = [{"class": n, "rgb": (int(r), int(g), int(b))} for n, r, g, b in found]
    rgbs = [c["rgb"] for c in classes]
    if not classes or len(set(rgbs)) != len(rgbs) or rgbs.count(CARBIDE_RGB) != 1:
        raise SystemExit(f"{path}: expected distinct colours with exactly one class of colour {CARBIDE_RGB}")
    for c in classes:
        c["is_carbide"] = c["rgb"] == CARBIDE_RGB
    return classes


def class_index(rgb: np.ndarray, classes: list[dict]) -> np.ndarray:
    """(H, W, 3) mask colours -> (H, W) uint8 class index into `classes`; unknown colours refused."""
    packed = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    codes = np.array([(r << 16) | (g << 8) | b for r, g, b in (c["rgb"] for c in classes)], np.uint32)
    order = np.argsort(codes)
    pos = np.minimum(np.searchsorted(codes[order], packed), len(codes) - 1)
    if not np.array_equal(codes[order][pos], packed):
        raise SystemExit("mask contains a colour outside the class palette")
    return order[pos].astype(np.uint8)


def region_class_map(raw, region: dict, classes: list[dict]) -> np.ndarray:
    """The region's class map on its standard crop. The four views share one mask (the
    starter's prepare() refuses otherwise), so the bse_low mask is read. The window is the
    starter's: top = (h - side_h) // 2, left = (w - side_w) // 2, checked against index.json."""
    fid = region["views"]["bse_low"]["file_id"]
    path = Path(raw) / "Masks" / f"{fid}_Mask.png"
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    h, w = rgb.shape[:2]
    top, left, side_h, side_w = region["crop_yxhw"]
    if [h, w] != list(region["original_hw"]) or side_h > h or side_w > w \
            or (top, left) != ((h - side_h) // 2, (w - side_w) // 2):
        raise SystemExit(f"{path}: frame {h}x{w} and crop {region['crop_yxhw']} are not the "
                         f"starter's centred window of original_hw {region['original_hw']}")
    return class_index(rgb[top : top + side_h, left : left + side_w], classes)


def field_etchant(region: dict) -> tuple[str, str]:
    """Field type (Detail / Overview) and etchant from the region name <specimen>_<field>_<etchant>."""
    roi, specimen = region["roi"], region["specimen"]
    parts = roi[len(specimen) + 1 :].split("_") if roi.startswith(specimen + "_") else []
    if len(parts) != 2:
        raise SystemExit(f"{roi}: expected a region name <specimen>_<field>_<etchant>")
    return parts[0], parts[1]


# ------------------------------------------------------------------ counts


def boundary_distance(label) -> np.ndarray:
    """Euclidean distance (pixel centres) from each pixel to the nearest pixel of the other
    label class: the distance transform of the label on carbide pixels and of its complement
    elsewhere. Image edges are not boundaries; with one class only, every distance is inf."""
    label = np.asarray(label, bool)
    if label.all() or not label.any():
        return np.full(label.shape, np.inf)
    return np.where(label, ndimage.distance_transform_edt(label), ndimage.distance_transform_edt(~label))


def zone_masks(label) -> dict:
    """all, and near_k (distance <= k) / bulk_k (distance > k) for each k in KS."""
    d = boundary_distance(label)
    zones = {"all": np.ones(d.shape, bool)}
    for k in KS:
        zones[f"near_k{k}"] = d <= k
        zones[f"bulk_k{k}"] = d > k
    return zones


def count_region(cls, pred, zones: dict, carbide) -> dict:
    """Per zone: pixel, false-positive and false-negative counts per true class (int arrays)."""
    carbide = np.asarray(carbide, bool)
    cls, pred = np.asarray(cls), np.asarray(pred, bool)
    label = carbide[cls]
    fp, fn = pred & ~label, ~pred & label
    out = {}
    for zone in ZONES:
        z = zones[zone]
        out[zone] = {
            "n": np.bincount(cls[z], minlength=len(carbide)).astype(np.int64),
            "fp": np.bincount(cls[z & fp], minlength=len(carbide)).astype(np.int64),
            "fn": np.bincount(cls[z & fn], minlength=len(carbide)).astype(np.int64),
        }
    for k in KS:  # every pixel is near or bulk, never both
        for q in ("n", "fp", "fn"):
            assert np.array_equal(out[f"near_k{k}"][q] + out[f"bulk_k{k}"][q], out["all"][q])
    return out


def sum_counts(items) -> dict:
    """Pixel counts summed over regions (shares and ratios are formed afterwards)."""
    items = list(items)
    return {zone: {q: sum(c[zone][q] for c in items) for q in ("n", "fp", "fn")} for zone in ZONES}


def ratio(a, b):
    return None if b == 0 else float(a) / float(b)


def enrichment(share, area):
    return None if share is None or not area else share / area


def class_stats(counts: dict, names, carbide) -> list[dict]:
    """Shares and ratios of one zone's counts, one row per class; None where undefined.
    Non-carbide classes: fp_share = fp / all fp, nonc_area_share = n / non-carbide pixels,
    enrichment = fp_share / nonc_area_share. Carbide classes: the same for false negatives."""
    n, fp, fn = (np.asarray(counts[q], np.int64) for q in ("n", "fp", "fn"))
    carbide = np.asarray(carbide, bool)
    n_nonc, n_carb = n[~carbide].sum(), n[carbide].sum()
    rows = []
    for i, name in enumerate(names):
        row = {"class": name, "is_carbide": bool(carbide[i]), "n_pixels": int(n[i]),
               "area_share": ratio(n[i], n.sum()), "fp": int(fp[i]), "fn": int(fn[i]),
               "fp_share": None, "nonc_area_share": None, "enrichment": None,
               "fn_share": None, "carb_area_share": None, "fn_enrichment": None}
        if carbide[i]:
            share, area = ratio(fn[i], fn.sum()), ratio(n[i], n_carb)
            row.update(fn_share=share, carb_area_share=area, fn_enrichment=enrichment(share, area))
        else:
            share, area = ratio(fp[i], fp.sum()), ratio(n[i], n_nonc)
            row.update(fp_share=share, nonc_area_share=area, enrichment=enrichment(share, area))
        rows.append(row)
    return rows


def signed_split(counts: dict) -> dict:
    """Signed fraction error (FP - FN) / n_pixels x 100 per zone, all with the region's (or
    group's) total pixel count as denominator, so near_k + bulk_k = all for each k."""
    total = int(counts["all"]["n"].sum())
    return {zone: 100.0 * (int(counts[zone]["fp"].sum()) - int(counts[zone]["fn"].sum())) / total
            for zone in ZONES}


def region_summary(counts: dict, label, pred) -> dict:
    s = signed_split(counts)
    row = {"n_pixels": int(counts["all"]["n"].sum()), "reference_fraction": float(np.mean(label)),
           "predicted_fraction": float(np.mean(pred)), "fp": int(counts["all"]["fp"].sum()),
           "fn": int(counts["all"]["fn"].sum()), "signed_error_pp": s["all"]}
    for k in KS:
        for part in ("near", "bulk"):
            for q in ("n", "fp", "fn"):
                row[f"{q}_{part}_k{k}"] = int(counts[f"{part}_k{k}"][q].sum())
    for k in KS:
        for part in ("near", "bulk"):
            row[f"signed_{part}_k{k}_pp"] = s[f"{part}_k{k}"]
    return row


# ------------------------------------------------------------- aggregation


def group_record(counts: dict, names, carbide) -> dict:
    """One group's summed counts: per zone the totals and the classes present in the group."""
    s = signed_split(counts)
    present = counts["all"]["n"] > 0
    zones = {}
    for zone in ZONES:
        c = counts[zone]
        zones[zone] = {"n_pixels": int(c["n"].sum()), "fp": int(c["fp"].sum()), "fn": int(c["fn"].sum()),
                       "classes": [r for r, p in zip(class_stats(c, names, carbide), present) if p]}
    return {"signed_error_pp": s["all"], "signed_split_pp": {z: s[z] for z in ZONES[1:]}, "zones": zones}


def aggregate(region_rows: list[dict], counts: dict, names, carbide) -> dict:
    """By specimen, specimen x field and specimen x etchant, per seed and view: counts summed
    over the group's regions first, then shares and ratios."""
    out = {}
    for level, keys in LEVELS.items():
        groups = {}
        for r in region_rows:
            groups.setdefault((r["seed"], r["view"], *(r[k] for k in keys)), []).append(r)
        records = []
        for (seed, view, *values), members in groups.items():
            c = sum_counts(counts[(m["seed"], m["roi"], m["view"])] for m in members)
            records.append({"seed": seed, "view": view, **dict(zip(keys, values)),
                            "rois": [m["roi"] for m in members], "n_regions": len(members),
                            **group_record(c, names, carbide)})
        out[level] = sorted(records, key=lambda g: (g["seed"], VIEWS.index(g["view"]), *(g[k] for k in keys)))
    return out


def find_group(aggregations: dict, level: str, seed: int, view: str, **keys):
    for g in aggregations[level]:
        if g["seed"] == seed and g["view"] == view and all(g[k] == v for k, v in keys.items()):
            return g
    return None


def class_entry(group, zone: str, name: str):
    if group is None:
        return None
    return next((r for r in group["zones"][zone]["classes"] if r["class"] == name), None)


def h5_numbers(aggregations: dict, seeds: list, primary: int, specimens: list) -> dict:
    """Numbers for H5 only (no verdict), bse_low, by specimen x field type: share of false
    positives in a class, the class's share of the non-carbide area and their ratio, for all /
    bulk_k2 / bulk_k5 pixels, at the primary seed and as min / max over the seeds."""

    def numbers(specimen, field, name):
        zones = {}
        for zone in H5_ZONES:
            by_seed = {}
            for s in seeds:
                g = find_group(aggregations, "by_specimen_field", s, H5_VIEW, specimen=specimen, field=field)
                row = class_entry(g, zone, name) or {}
                by_seed[str(s)] = {"fp": row.get("fp"), "fp_total": None if g is None else g["zones"][zone]["fp"],
                                   **{q: row.get(q) for q in ("fp_share", "nonc_area_share", "enrichment")}}
            spread = {}
            for q in ("fp_share", "nonc_area_share", "enrichment"):
                vals = [v[q] for v in by_seed.values() if v[q] is not None]
                spread[q] = {"min": min(vals), "max": max(vals), "n_seeds_defined": len(vals)} if vals else None
            zones[zone] = {**by_seed[str(primary)], "over_seeds": {"by_seed": by_seed, "min_max": spread}}
        return {"specimen": specimen, "field": field, "class": name, "zones": zones}

    fields = list(H5_CLASS)
    heat = [numbers(s, f, H5_CLASS[f]) for s in H5_SPECIMENS if s in specimens for f in fields
            if find_group(aggregations, "by_specimen_field", primary, H5_VIEW, specimen=s, field=f)]
    contrast = []
    for f in fields:
        g = find_group(aggregations, "by_specimen_field", primary, H5_VIEW, specimen=AS_CAST, field=f)
        if g is not None:
            contrast += [numbers(AS_CAST, f, r["class"]) for r in g["zones"]["all"]["classes"] if not r["is_carbide"]]
    return {
        "note": "numbers only; no verdict on H5 is computed here",
        "view": H5_VIEW,
        "seed": primary,
        "seeds_for_min_max": seeds,
        "named_class": H5_CLASS,
        "zones": list(H5_ZONES),
        "definitions": {
            "fp_share": "false positives in the class / all false positives of the group and zone",
            "nonc_area_share": "pixels of the class / non-carbide pixels of the group and zone",
            "enrichment": "fp_share / nonc_area_share (null when undefined)",
            "aggregation": "pixel counts summed over the group's regions before forming any share",
        },
        "heat_treated": heat,
        "as_cast_contrast": contrast,
    }


# ---------------------------------------------------------------- reports


def _pct(x, digits=1):
    return "" if x is None else f"{100 * x:.{digits}f}"


def _num(x, digits=2):
    return "" if x is None else f"{x:.{digits}f}"


def _range(spread, scale=1.0, digits=2):
    if spread is None:
        return "n/a"
    return f"{scale * spread['min']:.{digits}f}-{scale * spread['max']:.{digits}f}"


def format_table(summary: dict, region_rows: list[dict]) -> str:
    seed, specimens = summary["primary_seed"], summary["specimens"]
    agg = summary["aggregations"]
    carbide_names = [c["class"] for c in summary["classes"] if c["is_carbide"]]
    other_names = [c["class"] for c in summary["classes"] if not c["is_carbide"]]
    lines = ["# E6: false carbide pixels by true phase, leave one specimen out", ""]
    if summary["synthetic_demo"]:
        lines += ["**SYNTHETIC DATA: software check, not evidence.**", ""]
    lines += [f"Outer models, seed {seed}, view {H5_VIEW}; standard crop; mask = p > {summary['threshold']}. "
              "Counts are summed over the regions of a group before shares are formed.", ""]

    head = ["Specimen", "Field", "True class", "FP px", "FP share (%)", "Non-carbide area (%)", "Enrichment"]
    for k in KS:
        head += [f"FP share, bulk k={k} (%)", f"Area, bulk k={k} (%)", f"Enrichment, bulk k={k}"]
    lines += ["## False positives by true class (specimen x field type)", "",
              "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for specimen in specimens:
        for g in agg["by_specimen_field"]:
            if g["seed"] != seed or g["view"] != H5_VIEW or g["specimen"] != specimen:
                continue
            for row in g["zones"]["all"]["classes"]:
                if row["is_carbide"]:
                    continue
                name = row["class"]
                mark = " [H5]" if specimen in H5_SPECIMENS and name == H5_CLASS.get(g["field"]) else ""
                cells = [specimen, g["field"], name + mark, f"{row['fp']:,}", _pct(row["fp_share"]),
                         _pct(row["nonc_area_share"]), _num(row["enrichment"])]
                for k in KS:
                    b = class_entry(g, f"bulk_k{k}", name)
                    cells += [_pct(b["fp_share"]), _pct(b["nonc_area_share"]), _num(b["enrichment"])]
                lines.append("| " + " | ".join(cells) + " |")

    head = ["Specimen", "Region", "FP px", "FN px", "Signed error (pp)"]
    head += [f"{part.capitalize()} k={k} (pp)" for k in KS for part in ("near", "bulk")]
    lines += ["", "## Signed fraction error split into near-boundary and bulk pixels (per region)", "",
              "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    rows = [r for r in region_rows if r["seed"] == seed and r["view"] == H5_VIEW]
    for r in sorted(rows, key=lambda r: (specimens.index(r["specimen"]), r["roi"])):
        lines.append("| " + " | ".join(
            [r["specimen"], r["roi"], f"{r['fp']:,}", f"{r['fn']:,}", f"{r['signed_error_pp']:+.2f}"]
            + [f"{r[f'signed_{part}_k{k}_pp']:+.2f}" for k in KS for part in ("near", "bulk")]) + " |")

    lines.append("")
    seeds = summary["seeds_evaluated"]
    if len(seeds) > 1:
        parts = [f"{e['specimen']} {e['field']}, {e['class']}: false-positive share "
                 f"{_range(e['zones']['all']['over_seeds']['min_max']['fp_share'], 100, 1)} %, enrichment "
                 f"{_range(e['zones']['all']['over_seeds']['min_max']['enrichment'])}"
                 for e in summary["h5"]["heat_treated"]]
        spans = []
        for roi in sorted({r["roi"] for r in region_rows}):
            v = [r["signed_error_pp"] for r in region_rows if r["roi"] == roi and r["view"] == H5_VIEW]
            spans.append((max(v) - min(v), roi))
        span, roi = max(spans)
        lines.append(f"Spread over seeds {seeds} ({H5_VIEW}, all pixels), min-max: " + "; ".join(parts)
                     + f". Signed error per region: largest range over seeds {span:.2f} pp ({roi}).")
    else:
        lines.append(f"Spread over seeds: only seed {seed} was evaluated.")
    lines += [
        "",
        f"Class to carbide, as in the starter's prepare() (src/reliable_sem/download.py): the label is "
        f"mask colour {CARBIDE_RGB}, class {', '.join(carbide_names)}; the other classes "
        f"({', '.join(other_names)}) are not carbide.",
        "FP = predicted carbide, true class not carbide; FN = predicted not carbide, true class carbide. "
        "FP share = the class's share of the group's false positives; area = the class's share of the "
        "group's non-carbide pixels (same zone); enrichment = FP share / area. Blank = undefined (no "
        "false positives in the zone, or the class has no pixels there). [H5] = the class named in H5 "
        "for that field type.",
        f"Near k / bulk k: Euclidean distance to the nearest pixel of the other label class <= k / > k px "
        f"(k = {KS[0]} is the training ignore band, k = {KS[1]}); image edges are not boundaries. Signed "
        "error = (FP - FN) / region pixels x 100; near and bulk parts use the same denominator and sum "
        "to it.",
        IOU_SENTENCE,
        TEST_LABEL_SENTENCE,
        prereg_footer(summary),
    ]
    return "\n".join(lines) + "\n"


def write_figure(path: Path, summary: dict) -> None:
    """Stacked bars per specimen x field type (bse_low, primary seed, all pixels): the share of
    false positives by true class next to each class's share of the non-carbide area."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed, agg = summary["primary_seed"], summary["aggregations"]
    groups = [g for s in summary["specimens"] for g in agg["by_specimen_field"]
              if g["seed"] == seed and g["view"] == H5_VIEW and g["specimen"] == s]
    present = {r["class"] for g in groups for r in g["zones"]["all"]["classes"] if not r["is_carbide"]}
    nonc = [c for c in summary["classes"] if not c["is_carbide"] and c["class"] in present]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, g in enumerate(groups):
        for j, (key, tick) in enumerate((("fp_share", "FP"), ("nonc_area_share", "area"))):
            x, bottom = 3 * i + j, 0.0
            for c in nonc:
                row = class_entry(g, "all", c["class"])
                value = 100 * ((row or {}).get(key) or 0.0)
                ax.bar(x, value, bottom=bottom, width=0.8, color=np.array(c["rgb"]) / 255,
                       edgecolor="#333333", linewidth=0.6)
                bottom += value
        fp = g["zones"]["all"]["fp"]
        ax.text(3 * i, 101, f"{fp:,} FP px" if fp else "no FP", ha="center", va="bottom", fontsize=8)
        ax.text(3 * i + 0.5, -0.11, f"{g['specimen']}\n{g['field']}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9)
    ax.set_xticks([3 * i + j for i in range(len(groups)) for j in (0, 1)])
    ax.set_xticklabels(["FP", "area"] * len(groups), fontsize=8)
    ax.set_xlim(-0.8, 3 * max(len(groups), 1) - 1.2)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Share (%): of false-positive pixels (FP) / of non-carbide area (area)")
    ax.set_title(f"False-positive pixels by true class and non-carbide area by class ({H5_VIEW}, seed {seed})")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=np.array(c["rgb"]) / 255, edgecolor="#333333")
               for c in nonc]
    ax.legend(handles, [c["class"] for c in nonc], title="True class", loc="upper left",
              bbox_to_anchor=(1.01, 1), frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def format_console(summary: dict) -> str:
    h5 = summary["h5"]
    out = []
    if summary["synthetic_demo"]:
        out.append("SYNTHETIC DATA: software check, not evidence")
    out.append(f"=== E6: false positives by true class, {h5['view']}, seed {h5['seed']} (numbers only) ===")
    for e in h5["heat_treated"] + h5["as_cast_contrast"]:
        parts = [f"{zone} {_pct(e['zones'][zone]['fp_share'])}% of FP / {_pct(e['zones'][zone]['nonc_area_share'])}% "
                 f"of area = {_num(e['zones'][zone]['enrichment']) or 'n/a'}" for zone in H5_ZONES]
        out.append(f"  {e['specimen']:11s} {e['field']:8s} {e['class']:36s} " + "; ".join(parts))
    return "\n".join(out)


# --------------------------------------------------------------------- run


def run_e6(data, raw, cache_root, seeds, out, prereg=PREREG_PATH) -> dict:
    run = start_run(data, cache_root, seeds, False, prereg)  # preregistration first, complete cache
    classes = read_palette(raw)
    names = [c["class"] for c in classes]
    carbide = np.array([c["is_carbide"] for c in classes])
    threshold = SETTINGS["threshold"]

    truth = {}  # label-only inputs of each held-out region, shared by every seed and view
    for _, _, _, test in run.folds:
        for region in test:
            roi = region["roi"]
            cls = region_class_map(raw, region, classes)
            label = run.dataset.label(roi)
            if label.shape != cls.shape or not np.array_equal(carbide[cls], label):
                raise SystemExit(f"{roi}: the cropped class map reduced to carbide differs from "
                                 f"{Path(data) / 'labels' / (roi + '.npy')}")
            truth[roi] = (cls, label, zone_masks(label), *field_etchant(region))

    counts, csv_rows, region_rows, provenance = {}, [], [], {}
    for seed in run.evaluated:
        provenance[str(seed)] = {}
        for fold, _, test, d, meta in fold_caches(run.folds, cache_root, seed, run.index_sha):
            provenance[str(seed)][fold] = {k: meta.get(k) for k in ("checkpoint", "checkpoint_sha256", "created")}
            entries = meta.get("entries", {})
            for region in test:
                roi = region["roi"]
                cls, label, zones, field, etchant = truth[roi]
                for view in VIEWS:
                    _, pred = load_checked_map(d, region, view, entries, threshold)
                    c = count_region(cls, pred, zones, carbide)
                    counts[(seed, roi, view)] = c
                    key = {"seed": seed, "fold": fold, "specimen": region["specimen"], "roi": roi,
                           "field": field, "etchant": etchant, "view": view}
                    for zone in ZONES:
                        csv_rows += [{**key, "zone": zone, **row} for row in class_stats(c[zone], names, carbide)]
                    region_rows.append({**key, **region_summary(c, label, pred)})

    evaluated = run.evaluated
    primary = 0 if 0 in evaluated else evaluated[0]
    aggregations = aggregate(region_rows, counts, names, carbide)
    summary = {
        "experiment": "E6",
        "description": "False positives / negatives of the outer models by true phase (seven-class "
                       "annotation), all pixels and near / bulk of the label boundary; numbers only",
        "synthetic_demo": run.dataset.synthetic,
        "preregistration": run.prereg,
        "run_time": run.run_time,
        "data": str(data),
        "data_index_sha256": run.index_sha,
        "raw": str(raw),
        "cache_root": str(cache_root),
        "threshold": threshold,
        "views": list(VIEWS),
        "specimens": run.specimens,
        "n_regions": len(truth),
        "seeds_requested": run.seeds,
        "seeds_evaluated": evaluated,
        "primary_seed": primary,
        "classes": [{"class": c["class"], "rgb": list(c["rgb"]), "is_carbide": c["is_carbide"]} for c in classes],
        "carbide_rule": f"as the starter's prepare(): label = mask colour {list(CARBIDE_RGB)}; every other "
                        "class is not carbide",
        "class_map": "raw mask of the region's bse_low file id (the four views share one mask), cut to "
                     "index.json crop_yxhw, which must be the starter's centred window of the frame",
        "label_check": f"cropped class map reduced to carbide equals the label file for {len(truth)} of "
                       f"{len(truth)} regions",
        "zones": {"all": "every pixel",
                  **{f"near_k{k}": f"distance to the other label class <= {k} px" for k in KS},
                  **{f"bulk_k{k}": f"distance to the other label class > {k} px" for k in KS}},
        "distance_rule": "Euclidean distance transform of the label (carbide pixels) and of its complement "
                         "(other pixels); image edges are not boundaries; inf if the label has one class",
        "signed_error_rule": "(FP - FN) / region pixels x 100; near and bulk parts share the denominator",
        "aggregation": "pixel counts summed over the group's regions, then shares and ratios",
        "cache_checks": "as E1: per fold and seed: meta.json fold/seed, predict_rois = held-out regions, "
                        "training_rois = the fold's training regions (disjoint from held-out), "
                        "data_index_sha256 = --data index.json, each map's fraction = meta.json's",
        "cache_provenance": provenance,
        "code_sha256": code_sha256(),
        "iou_note": IOU_SENTENCE,
        "test_label_note": TEST_LABEL_SENTENCE,
        "aggregations": aggregations,
        "h5": h5_numbers(aggregations, evaluated, primary, run.specimens),
    }

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "phase_errors.csv", CSV_FIELDS, csv_rows)
    write_csv(out / "region_summary.csv", REGION_FIELDS, region_rows)
    write_json(out / "summary.json", summary)
    (out / "table_e6.md").write_text(format_table(summary, region_rows), encoding="utf-8")
    write_figure(out / "figure5.png", summary)
    print(format_console(summary))
    print(f"wrote {', '.join(str(out / n) for n in ('phase_errors.csv', 'region_summary.csv', 'summary.json', 'table_e6.md', 'figure5.png'))}")
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/processed", help="standard crops (index.json, labels)")
    ap.add_argument("--raw", default="data/raw", help="Classes.txt and Masks/<file_id>_Mask.png")
    ap.add_argument("--cache-root", default="cache/probs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/e6")
    ap.add_argument("--prereg", default=str(PREREG_PATH),
                    help="preregistration file that must exist (default: the repository's; for tests)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    run_e6(a.data, a.raw, a.cache_root, a.seeds, a.out, a.prereg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
