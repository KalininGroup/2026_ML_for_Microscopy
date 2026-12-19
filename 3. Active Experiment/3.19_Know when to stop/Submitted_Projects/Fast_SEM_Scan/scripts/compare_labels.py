"""Compare human carbide labels from the P3 labelling page with the official masks and the model.

Usage:
    python scripts/compare_labels.py LABELS.json [LABELS.json ...] [--out DIR] [--include-undone]

Inputs are the JSON files downloaded with "Export labels" from tools/label_tiles/index.html
(format "michack3-label-tiles/v1"), one per annotator.

Mask encoding (identical to the CODEC block in tools/label_tiles/template.html):
    "mask_encoding": "rle-rowmajor-start0". Each tile's 256 x 256 binary mask (1 = eutectic
    carbide) is flattened row by row (row 0 first, left to right within a row) and stored in
    "rle" as run lengths that alternate 0-runs and 1-runs, starting with a 0-run (length 0
    if the first pixel is 1). The runs sum to 65536. decode_rle() below inverts it.

Tiles (rule fixed in advance; see scripts/make_label_tiles.py): the central 256 x 256 window
(rows and columns 384:640) of all 12 regions, in the fixed order
numpy default_rng(0).permutation(sorted ROI names), ids T01..T12. A tile counts for an
annotator only if it was marked done in the page (--include-undone also counts tiles that
have paint but were not marked done).

Masks compared on each tile, all cropped to the same 384:640 window:
    person    the annotator's mask from the export
    official  data/processed/labels/<roi>.npy
    model     cache/probs/outer_<specimen>/seed0/<roi>__bse_low.npy > 0.5 (outer model, i.e.
              trained without the tile's specimen; seed 0; single view bse_low; read only)

Reported per tile: each mask's carbide fraction; person vs person (every pair), person vs
official and model vs official: fraction difference in percentage points (pp) and IoU.
The headline table uses only the tiles that every annotator finished, so people and model
are compared on the same tiles. Counts and per-tile numbers only; no p-values.

Writes <out>/summary.md and <out>/comparisons.csv (default out: results/human_benchmark).
"""
import argparse
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_label_tiles import TILE, TILE_RULE, TILES, WIN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "processed" / "labels"
CACHE = ROOT / "cache" / "probs"
DEFAULT_OUT = ROOT / "results" / "human_benchmark"
FORMAT = "michack3-label-tiles/v1"
ENCODING = "rle-rowmajor-start0"
MODEL_VIEW = "bse_low"
MODEL_SEED = 0
TILE_BY_ID = {t["id"]: t for t in TILES}


def decode_rle(runs, size=TILE):
    """Inverse of CODEC.rleEncode in the page: alternating 0/1 runs, starting with 0, row-major."""
    runs = [int(r) for r in runs]
    if any(r < 0 for r in runs) or sum(runs) != size * size:
        raise ValueError(f"run lengths must be >= 0 and sum to {size * size}, got sum {sum(runs)}")
    values = np.arange(len(runs)) % 2
    return np.repeat(values, runs).astype(bool).reshape(size, size)


def encode_rle(mask):
    """Python mirror of CODEC.rleEncode (used by the self-test)."""
    flat = np.asarray(mask, dtype=bool).ravel()
    change = np.flatnonzero(np.diff(flat.astype(np.int8))) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(bounds).tolist()
    return ([0] + runs) if flat[0] else runs


def crop(a):
    return a[WIN[0]:WIN[1], WIN[0]:WIN[1]]


def official_mask(roi):
    return crop(np.load(LABELS / f"{roi}.npy")).astype(bool)


def model_mask(tile):
    p = CACHE / f"outer_{tile['specimen']}" / f"seed{MODEL_SEED}" / f"{tile['roi']}__{MODEL_VIEW}.npy"
    return crop(np.load(p)).astype(np.float32) > 0.5


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float("nan") if union == 0 else float(np.logical_and(a, b).sum() / union)


def pct(m):
    return 100.0 * float(m.mean())


def load_export(path, include_undone):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("format") != FORMAT:
        raise ValueError(f"{path}: format {d.get('format')!r}, expected {FORMAT!r}")
    if d.get("mask_encoding") != ENCODING or d.get("tile_size") != TILE:
        raise ValueError(f"{path}: encoding {d.get('mask_encoding')!r} / tile size {d.get('tile_size')!r} not supported")
    name = str(d.get("annotator", "")).strip()
    if not name:
        raise ValueError(f"{path}: no annotator name")
    tiles, skipped = {}, []
    for tid, rec in d["tiles"].items():
        if tid not in TILE_BY_ID:
            raise ValueError(f"{path}: unknown tile id {tid}")
        if rec["roi"] != TILE_BY_ID[tid]["roi"]:
            raise ValueError(f"{path}: {tid} is {rec['roi']} in the file but {TILE_BY_ID[tid]['roi']} under the tile rule")
        m = decode_rle(rec["rle"])
        n = int(m.sum())
        if n != rec["labelled_pixels"] or abs(n / m.size - rec["labelled_fraction"]) > 1e-9:
            raise ValueError(f"{path}: {tid} decoded {n} px but the file says {rec['labelled_pixels']}")
        if rec["done"] or (include_undone and n > 0):
            tiles[tid] = {"mask": m, "done": bool(rec["done"]), "active_min": rec.get("active_seconds", 0) / 60,
                          "view_seconds": rec.get("view_seconds", {})}
        elif n > 0:
            skipped.append(tid)
    return {"name": name, "file": Path(path).name, "exported_at": d.get("exported_at"),
            "tile_set_id": d.get("tile_set_id"), "tiles": tiles, "skipped": skipped}


def fmt(x, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    s = f"{x:.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def stats(rows):
    """rows: list of (diff_pp, iou). Returns n, mean|d|, median|d|, max|d|, mean d, mean IoU, median IoU."""
    if not rows:
        return None
    d = np.array([r[0] for r in rows], float)
    j = np.array([r[1] for r in rows], float)
    j = j[~np.isnan(j)]
    return {"n": len(rows), "mean_abs": np.abs(d).mean(), "median_abs": float(np.median(np.abs(d))),
            "max_abs": np.abs(d).max(), "mean_signed": d.mean(),
            "mean_iou": j.mean() if j.size else float("nan"),
            "median_iou": float(np.median(j)) if j.size else float("nan")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exports", nargs="+", help="JSON files exported from tools/label_tiles/index.html")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output folder (default results/human_benchmark)")
    ap.add_argument("--include-undone", action="store_true", help="also count painted tiles not marked done")
    args = ap.parse_args(argv)

    people = [load_export(p, args.include_undone) for p in args.exports]
    seen = {}
    for p in people:  # make names unique
        base = p["name"]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            p["name"] = f"{base} ({seen[base]})"
    names = [p["name"] for p in people]

    labelled = [t for t in TILES if any(t["id"] in p["tiles"] for p in people)]
    common = [t["id"] for t in TILES if all(t["id"] in p["tiles"] for p in people)]
    ref = {t["id"]: {"official": official_mask(t["roi"]), "model": model_mask(t)} for t in labelled}

    rows = []

    def add(t, comparison, a, b, ma, mb, extra=None):
        fa = pct(ma)
        fb = pct(mb) if mb is not None else float("nan")
        rows.append({"tile_id": t["id"], "order": int(t["id"][1:]), "roi": t["roi"], "specimen": t["specimen"],
                     "kind": t["kind"], "etching": t["etching"], "common_tile": t["id"] in common,
                     "comparison": comparison, "a": a, "b": b if b else "",
                     "frac_a_pct": fa, "frac_b_pct": fb,
                     "diff_pp": fa - fb if mb is not None else float("nan"),
                     "abs_diff_pp": abs(fa - fb) if mb is not None else float("nan"),
                     "iou": iou(ma, mb) if mb is not None else float("nan"),
                     "a_active_min": (extra or {}).get("active_min", float("nan"))})

    for t in labelled:
        tid, off, mod = t["id"], ref[t["id"]]["official"], ref[t["id"]]["model"]
        add(t, "fraction", "official", None, off, None)
        add(t, "fraction", "model", None, mod, None)
        add(t, "vs_official", "model", "official", mod, off)
        for p in people:
            if tid in p["tiles"]:
                add(t, "fraction", p["name"], None, p["tiles"][tid]["mask"], None, p["tiles"][tid])
                add(t, "vs_official", p["name"], "official", p["tiles"][tid]["mask"], off, p["tiles"][tid])
        for p, q in itertools.combinations(people, 2):
            if tid in p["tiles"] and tid in q["tiles"]:
                add(t, "person_vs_person", p["name"], q["name"], p["tiles"][tid]["mask"], q["tiles"][tid]["mask"],
                    p["tiles"][tid])

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "comparisons.csv", index=False, float_format="%.4f")
    (out / "summary.md").write_text(render(people, names, labelled, common, df), encoding="utf-8")
    print(f"wrote {out / 'summary.md'} and {out / 'comparisons.csv'} "
          f"({len(people)} annotators, {len(labelled)} tiles with labels, {len(common)} labelled by all)")
    return df


def render(people, names, labelled, common, df):
    def get(tid, comparison, a, b=""):
        r = df[(df.tile_id == tid) & (df.comparison == comparison) & (df.a == a) & (df.b == b)]
        return r.iloc[0] if len(r) else None

    def stat_rows(comparison, a, b, tiles):
        out = []
        for tid in tiles:
            r = get(tid, comparison, a, b)
            if r is not None:
                out.append((r.diff_pp, r.iou))
        return stats(out)

    L = []
    L.append("# P3 human benchmark: eutectic-carbide area fraction on fixed tiles")
    L.append("")
    L.append(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `scripts/compare_labels.py`. "
             "Descriptive numbers only (no significance tests).")
    L.append("")
    L.append(f"**Tile rule (fixed in advance):** {TILE_RULE}")
    L.append("")
    L.append("**Masks compared on each tile** (all cropped to rows/cols 384:640): the annotators' masks; the official "
             "mask (`data/processed/labels/<roi>.npy`); the model mask (outer model trained without the tile's "
             f"specimen, seed {MODEL_SEED}, view `{MODEL_VIEW}`, probability > 0.5).")
    L.append("")
    L.append("## Counts")
    L.append("")
    L.append(f"- Annotators: {len(people)}")
    for p in people:
        done = sorted(p["tiles"])
        mins = sum(v["active_min"] for v in p["tiles"].values())
        L.append(f"  - {p['name']} (`{p['file']}`, exported {p['exported_at']}, tile set {p['tile_set_id']}): "
                 f"{len(done)} tiles counted ({', '.join(done) if done else 'none'}); "
                 f"{mins:.0f} active min on them"
                 + (f"; painted but not marked done, not counted: {', '.join(p['skipped'])}" if p["skipped"] else ""))
    sets = {p["tile_set_id"] for p in people}
    if len(sets) > 1:
        L.append(f"  - Note: the exports come from different page builds (tile sets {', '.join(sorted(map(str, sets)))}).")
    L.append(f"- Tiles with at least one human label: {len(labelled)} of {len(TILES)}")
    L.append(f"- Tiles labelled by every annotator (common tiles, used for the headline table): {len(common)}"
             + (f" ({', '.join(common)})" if common else ""))
    npairs = len(df[df.comparison == "person_vs_person"])
    L.append(f"- Person-vs-person comparisons (tile x pair): {npairs}")
    L.append(f"- Person-vs-official comparisons: {len(df[(df.comparison == 'vs_official') & (df.a != 'model')])}; "
             f"model-vs-official on the same tiles: {len(df[(df.comparison == 'vs_official') & (df.a == 'model')])}")
    L.append("")

    L.append("## Headline: same tiles for people and model")
    L.append("")
    if not common:
        L.append("No tile was finished by every annotator, so there is no like-for-like table. See the per-tile tables.")
    else:
        L.append(f"Over the {len(common)} common tiles. |diff| = absolute fraction difference in percentage points; "
                 "signed diff = first minus second.")
        L.append("")
        L.append("| Comparison | tiles | mean abs diff (pp) | median abs diff (pp) | max abs diff (pp) | mean signed diff (pp) | mean IoU | median IoU |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        entries = [(f"{n} vs official", "vs_official", n, "official") for n in names]
        entries.append(("model vs official", "vs_official", "model", "official"))
        entries += [(f"{a} vs {b}", "person_vs_person", a, b) for a, b in itertools.combinations(names, 2)]
        for label, comp, a, b in entries:
            s = stat_rows(comp, a, b, common)
            if s:
                L.append(f"| {label} | {s['n']} | {fmt(s['mean_abs'])} | {fmt(s['median_abs'])} | {fmt(s['max_abs'])} | "
                         f"{fmt(s['mean_signed'])} | {fmt(s['mean_iou'], 3)} | {fmt(s['median_iou'], 3)} |")
    L.append("")

    if len(people) > 1 or any(len(p["tiles"]) > len(common) for p in people):
        L.append("## Each annotator on all tiles they finished (model on the same tiles)")
        L.append("")
        L.append("| Annotator | tiles | person vs official: mean abs diff (pp) | mean IoU | model vs official on those tiles: mean abs diff (pp) | mean IoU |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for p in people:
            tiles = sorted(p["tiles"])
            s = stat_rows("vs_official", p["name"], "official", tiles)
            m = stat_rows("vs_official", "model", "official", tiles)
            if s:
                L.append(f"| {p['name']} | {s['n']} | {fmt(s['mean_abs'])} | {fmt(s['mean_iou'], 3)} | "
                         f"{fmt(m['mean_abs'])} | {fmt(m['mean_iou'], 3)} |")
        L.append("")

    L.append("## Per tile: carbide fraction (% of the 256 x 256 tile)")
    L.append("")
    L.append("| Tile | ROI | official | model | " + " | ".join(names) + " |")
    L.append("|---|---|---:|---:|" + "---:|" * len(names))
    for t in labelled:
        cells = []
        for p in people:
            r = get(t["id"], "fraction", p["name"])
            cells.append(fmt(r.frac_a_pct) if r is not None else "")
        L.append(f"| {t['id']} | {t['roi']} | {fmt(get(t['id'], 'fraction', 'official').frac_a_pct)} | "
                 f"{fmt(get(t['id'], 'fraction', 'model').frac_a_pct)} | " + " | ".join(cells) + " |")
    L.append("")

    L.append("## Per tile: against the official mask (diff = mask minus official, pp; IoU)")
    L.append("")
    cols = ["model"] + names
    L.append("| Tile | " + " | ".join(f"{c} diff | {c} IoU" for c in cols) + " |")
    L.append("|---|" + "---:|---:|" * len(cols))
    for t in labelled:
        cells = []
        for c in cols:
            r = get(t["id"], "vs_official", c, "official")
            cells += [fmt(r.diff_pp), fmt(r.iou, 3)] if r is not None else ["", ""]
        L.append(f"| {t['id']} | " + " | ".join(cells) + " |")
    L.append("")

    if len(people) > 1:
        L.append("## Per tile: person vs person (diff = first minus second, pp; IoU)")
        L.append("")
        L.append("| Tile | ROI | pair | first % | second % | diff (pp) | IoU |")
        L.append("|---|---|---|---:|---:|---:|---:|")
        sub = df[df.comparison == "person_vs_person"]
        for _, r in sub.iterrows():
            L.append(f"| {r.tile_id} | {r.roi} | {r.a} vs {r.b} | {fmt(r.frac_a_pct)} | {fmt(r.frac_b_pct)} | "
                     f"{fmt(r.diff_pp)} | {fmt(r.iou, 3)} |")
        L.append("")

    L.append("## Notes")
    L.append("")
    L.append("- pp = percentage points of tile area. IoU = |A and B| / |A or B|; n/a when both masks are empty.")
    L.append("- A tile counts only if the annotator marked it done in the page (unless `--include-undone` was used).")
    L.append("- Each tile is 256 x 256 px, a small part of its region: these are per-tile numbers, not region-level "
             "area fractions.")
    L.append("- The official mask and the four views are registered only to within a few pixels in some regions "
             "(see `results/data_checks/label_alignment.csv`); such offsets lower IoU more than they change fractions.")
    L.append("- Full numbers: `comparisons.csv` (one row per tile and comparison).")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
