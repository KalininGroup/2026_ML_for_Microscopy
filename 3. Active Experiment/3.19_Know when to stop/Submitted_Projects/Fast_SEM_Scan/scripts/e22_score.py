"""E22: score one person's point count on the 8 images where the stop rule gave no answer.

Choices fixed before the page existed: logs/e22_choices_before_run.md (not changed here).

    .venv/Scripts/python.exe -I scripts/e22_score.py EXPORT.json --check-only   # checks only: no label, no map
    .venv/Scripts/python.exe -I scripts/e22_score.py EXPORT.json                # checks, then the scores

EXPORT.json is the file the page tools/dot_check/index.html downloads. Order of work: (1) the fixed inputs are
rebuilt and compared (the 8 E12 rows, the page order, the dots of results/e22_dot_check/dots.csv, the image key
results/e22_dot_check/images.csv and the slow-image crops the page showed); (2) the export is checked against
them (same page, same 100 dots per image, valid marks, the event log replays to the marks, name and the "seen
before" answer given); only then (3) the official labels and the models' maps are read. --check-only stops
after (2) and prints no estimate. Scoring refuses an export that is incomplete or marked synthetic.

Details the choices file leaves open, fixed here before anyone has marked a dot (16 Dec 2026):
- Mark values: carbide 1, not carbide 0, on the edge / cannot tell 0.5 (the half count).
- The models' value at a dot: per seed, E12's fused map (ours.fuse.fuse_views on the cached fast and slow maps
  of cache/other_sem, fast image as reference, exactly as scripts/e12_seed_agreement_rule.py) thresholded at 0.5,
  as E12's fused fraction counts it; the value is the mean of the three seeds' 0/1 values. If a seed's fusion
  fell back to "fraction_mean" (alignment test failed, no fused map), that seed's value is the mean of its fast
  and slow maps' 0/1 values at the dot, unshifted; its mean over the crop is that seed's fallback fraction.
  Checked: each seed's fused fraction and mode equal E12's row, each seed's per-pixel values average over the
  crop to that fraction, and the mean of the three fractions equals E12's final estimate.
- The model's final estimate: E12's final_estimate for the row (what the rule had when it gave up).
- Standard error: sample standard deviation (n - 1) / sqrt(100), of the marks (count) or of mark minus model
  value (correction). The main estimate is the one with the smaller standard error; on a tie, the count.
- Official fraction: E12's reference_fraction, recomputed here from the label of the fast image's mask file on
  the central crop (what E12 scored; the slow image's mask file must be identical). Error = |estimate - official|
  in percentage points (pp).
- More than 30 dots "on the edge / cannot tell" on an image: the person gives no answer there. That image keeps
  both estimates in the tables but is left out of the reading.
- Reading, over the images the person answered: "helps" if the mean error of the main estimate is at most 5 pp
  and lower than the mean error of E12's final estimate on the same images, and at most one of those images is
  more than 5 pp off. Otherwise "does not help" (also when no image is answered).
- Perfect marks = the official label at the same dots (0 or 1); their count, correction and main estimate by
  the same rules show what 100 dots alone can do. Marks against the label at the same dots: the person's three
  marks by label carbide / not carbide, the share of decided marks (1 or 2) that agree with the label, and the
  person's count minus the perfect count (pp).
Writes results/e22_dot_check/{scores.csv, summary.md, e22_dot_check.png}.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import e22_make_dot_page as P  # noqa: E402  (the fixed selection, order, dots and page id)

FORMAT = "michack3-e22-dots/v1"
MARK_VALUE = {1: 1.0, 2: 0.0, 3: 0.5}
MARK_NAME = {1: "carbide", 2: "not carbide", 3: "on the edge / cannot tell"}
MAX_UNSURE = 30
TOL_PP = 5.0
N_DOTS = P.DOTS_PER_IMAGE
CACHE = ROOT / "cache" / "other_sem"
RAW_MASKS = ROOT / "data" / "other_sem" / "raw" / "Masks"
MASK_CHECK = ROOT / "results" / "other_sem" / "mask_check.csv"
SEM_SLUG = {"Helios G4 PFIB CXe": "helios_g4_pfib", "Zeiss Gemini": "zeiss_gemini", "VEGA3 XMH": "vega3_xmh"}
CARBIDE_RGB = (255, 0, 255)
OUT = P.OUT


# ---------------------------------------------------------------- the arithmetic (no file is read here)


def mark_values(marks) -> np.ndarray:
    """1 carbide -> 1, 2 not carbide -> 0, 3 edge / cannot tell -> 0.5."""
    if any(m not in MARK_VALUE for m in marks):
        raise ValueError(f"marks must be 1, 2 or 3: {sorted(set(marks) - set(MARK_VALUE))}")
    return np.array([MARK_VALUE[m] for m in marks], dtype=float)


def se_of(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1) / math.sqrt(len(x)))


def estimates(values, model_at_dots, final_estimate: float) -> dict:
    """Both estimates and their standard errors from the dots alone; the main one has the smaller SE."""
    v = np.asarray(values, dtype=float)
    m = np.asarray(model_at_dots, dtype=float)
    if v.shape != m.shape or v.ndim != 1 or len(v) < 2:
        raise ValueError("values and model values must be 1-D and the same length (at least 2)")
    diff = v - m
    count, se_count = float(v.mean()), se_of(v)
    corr, se_corr = float(final_estimate + diff.mean()), se_of(diff)
    main = "count" if se_count <= se_corr else "correction"
    return {"count": count, "se_count": se_count, "correction": corr, "se_correction": se_corr,
            "main": main, "main_estimate": count if main == "count" else corr,
            "main_se": se_count if main == "count" else se_corr}


def unsure_count(marks) -> int:
    return sum(1 for m in marks if m == 3)


def answered(marks) -> bool:
    """More than 30 'edge / cannot tell' marks: the person gives no answer for the image."""
    return unsure_count(marks) <= MAX_UNSURE


def agreement(marks, label_at_dots) -> dict:
    """The person's marks against the label at the same dots."""
    lab = np.asarray(label_at_dots).astype(bool)
    mk = np.asarray(marks)
    t = {f"{name}_on_label_{'carbide' if L else 'not'}": int(np.sum((mk == code) & (lab == L)))
         for code, name in ((1, "carbide"), (2, "not_carbide"), (3, "edge")) for L in (True, False)}
    decided = int(np.sum(mk != 3))
    agree = int(np.sum((mk == 1) & lab) + np.sum((mk == 2) & ~lab))
    t["decided"] = decided
    t["agree_share_decided"] = agree / decided if decided else float("nan")
    return t


def image_result(marks, model_at_dots, label_at_dots, final_estimate: float, official: float) -> dict:
    """Everything the choices file asks for one image (fractions 0..1, errors in pp)."""
    v = mark_values(marks)
    lab = np.asarray(label_at_dots, dtype=float)
    est = estimates(v, model_at_dots, final_estimate)
    perfect = estimates(lab, model_at_dots, final_estimate)
    r = {"n_dots": len(marks), "n_carbide": int(sum(m == 1 for m in marks)),
         "n_not_carbide": int(sum(m == 2 for m in marks)), "n_edge": unsure_count(marks),
         "answered": answered(marks), "official": official, "model_final": final_estimate,
         **est,
         **{f"perfect_{k}": val for k, val in perfect.items()},
         **agreement(marks, label_at_dots),
         "count_minus_perfect_pp": 100 * (est["count"] - perfect["count"])}
    for key in ("count", "correction", "main_estimate", "model_final", "perfect_count", "perfect_correction",
                "perfect_main_estimate"):
        val = r[key]
        r[f"signed_error_{key}_pp"] = 100 * (val - official)
        r[f"error_{key}_pp"] = abs(100 * (val - official))
    return r


def reading(rows: list[dict], key: str = "main_estimate", only_answered: bool = True) -> dict:
    """The reading fixed in advance, over the images the person answered."""
    sel = [r for r in rows if r["answered"]] if only_answered else list(rows)
    if not sel:
        return {"n": 0, "verdict": "does not help", "why": "no image answered", "mean_error_pp": None,
                "model_mean_error_pp": None, "n_over_5pp": None}
    err = [r[f"error_{key}_pp"] for r in sel]
    model = [r["error_model_final_pp"] for r in sel]
    mean_e, mean_m = float(np.mean(err)), float(np.mean(model))
    over = sum(e > TOL_PP for e in err)
    ok = mean_e <= TOL_PP and mean_e < mean_m and over <= 1
    why = []
    if mean_e > TOL_PP:
        why.append(f"mean error {mean_e:.2f} pp > {TOL_PP:g}")
    if not mean_e < mean_m:
        why.append(f"mean error {mean_e:.2f} pp not lower than the model's {mean_m:.2f} pp")
    if over > 1:
        why.append(f"{over} images more than {TOL_PP:g} pp off")
    return {"n": len(sel), "verdict": "helps" if ok else "does not help", "why": "; ".join(why) or "all three hold",
            "mean_error_pp": mean_e, "model_mean_error_pp": mean_m, "n_over_5pp": over}


# ---------------------------------------------------------------- the fixed inputs and the export


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_fixed(dots_csv=P.DOTS_CSV, images_csv=P.IMAGES_CSV, rebuild: bool = True) -> dict:
    """dots.csv and images.csv, checked against a fresh rebuild of the selection, the order and the dots."""
    dots = [{k: int(v) for k, v in r.items()} for r in read_csv(dots_csv)]
    images = read_csv(images_csv)
    if len(images) != P.N_IMAGES or [int(r["image"]) for r in images] != list(range(1, P.N_IMAGES + 1)):
        raise SystemExit(f"{images_csv}: expected images 1..{P.N_IMAGES}")
    if len(dots) != P.N_IMAGES * N_DOTS:
        raise SystemExit(f"{dots_csv}: expected {P.N_IMAGES * N_DOTS} dots, got {len(dots)}")
    rows = None
    if rebuild:
        rows = P.select_rows()
        meta = P.file_meta()
        order, offsets = P.order_and_offsets()
        if P.all_dots(offsets) != dots:
            raise SystemExit(f"{dots_csv} differs from the dots fixed by seed {P.SEED}")
        for k, idx in enumerate(order):
            pair = P.check_pair(rows[idx], meta)
            im = images[k]
            if (im["item"], int(im["fast_file_id"]), int(im["slow_file_id"])) != (
                    pair["item"], pair["fast_file_id"], pair["slow_file_id"]):
                raise SystemExit(f"{images_csv}: image {k + 1} is not {pair['item']}")
            if (float(im["offset_x"]), float(im["offset_y"])) != offsets[k]:
                raise SystemExit(f"{images_csv}: image {k + 1} offset differs from seed {P.SEED}")
        rows = [rows[idx] for idx in order]  # page order
    set_id = P.page_set_id([r["png_sha256"] for r in images], dots)
    by_image = {k: [d for d in dots if d["image"] == k] for k in range(1, P.N_IMAGES + 1)}
    return {"dots": by_image, "images": images, "set_id": set_id, "e12_rows": rows}


def check_crops(images: list[dict]) -> None:
    """The slow-image crop each page image showed (SHA-256 of the raw crop bytes, as images.csv records)."""
    shas = P.download_sha()
    meta = P.file_meta()
    for im in images:
        pair = {"slow_file_id": int(im["slow_file_id"]), "frame_h": int(im["frame_h"]),
                "frame_w": int(im["frame_w"]), "crop_top": int(im["crop_top"]), "crop_left": int(im["crop_left"])}
        m = meta[pair["slow_file_id"]]
        if (int(m["crop_top"]), int(m["crop_left"])) != (pair["crop_top"], pair["crop_left"]):
            raise SystemExit(f"image {im['image']}: crop differs from roi_results.csv")
        crop, file_sha = P.slow_crop(pair, shas)
        if file_sha != im["slow_file_sha256"] or P.sha256_hex(crop.tobytes()) != im["crop_sha256"]:
            raise SystemExit(f"image {im['image']}: the slow-image crop differs from images.csv")


def replay(events, n_images: int = P.N_IMAGES, n_dots: int = N_DOTS) -> dict:
    """Rebuild the marks from the page's event log ([time, image, dot, old, new, kind])."""
    marks = {k: [None] * n_dots for k in range(1, n_images + 1)}
    for ev in events:
        if not isinstance(ev, list) or len(ev) != 6:
            raise SystemExit(f"bad event {ev!r}")
        _, k, d, old, new, kind = ev
        if kind in ("mark", "undo"):
            if marks[k][d - 1] != old:
                raise SystemExit(f"event log does not replay: image {k} dot {d} was {marks[k][d - 1]}, log says {old}")
            marks[k][d - 1] = new
        elif not str(kind).startswith("loaded"):
            raise SystemExit(f"unknown event kind {kind!r}")
    return marks


def read_export(path, fixed: dict, require_complete: bool) -> dict:
    """The person's marks, after every check against the page; refuses anything that is not a page export."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"no export file at {path}: run the page, press Export and give that file")
    raw = path.read_bytes()
    try:
        o = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise SystemExit(f"{path}: not a JSON export ({err})")
    if not isinstance(o, dict) or o.get("format") != FORMAT:
        raise SystemExit(f"{path}: not an export of the E22 page (format {o.get('format') if isinstance(o, dict) else None!r})")
    if o.get("page_set_id") != fixed["set_id"]:
        raise SystemExit(f"{path}: made on a different page (set {o.get('page_set_id')!r}, expected {fixed['set_id']})")
    for key in ("exported_at", "user_agent"):
        if not isinstance(o.get(key), str) or not o[key]:
            raise SystemExit(f"{path}: {key} missing")
    imgs = o.get("images")
    if not isinstance(imgs, list) or len(imgs) != P.N_IMAGES:
        raise SystemExit(f"{path}: expected {P.N_IMAGES} images")
    marks, active, times = {}, {}, {}
    for k in range(1, P.N_IMAGES + 1):
        r = imgs[k - 1]
        if r.get("image") != k or r.get("name") != f"Image {k}":
            raise SystemExit(f"{path}: image {k} out of order")
        if r.get("png_sha256") != fixed["images"][k - 1]["png_sha256"]:
            raise SystemExit(f"{path}: image {k} is not the image this page showed")
        dl = r.get("dots")
        if not isinstance(dl, list) or len(dl) != N_DOTS:
            raise SystemExit(f"{path}: image {k} has {len(dl) if isinstance(dl, list) else 'no'} dots, expected {N_DOTS}")
        want = fixed["dots"][k]
        for q, w in zip(dl, want):
            if (q.get("dot"), q.get("x"), q.get("y")) != (w["dot"], w["x"], w["y"]):
                raise SystemExit(f"{path}: image {k} dot {w['dot']} is not at ({w['x']}, {w['y']}) as in dots.csv")
            if q.get("mark") not in (None, 1, 2, 3):
                raise SystemExit(f"{path}: image {k} dot {w['dot']}: mark {q.get('mark')!r}")
        marks[k] = [q["mark"] for q in dl]
        active[k] = r.get("active_seconds")
        times[k] = (r.get("first_mark_at"), r.get("last_mark_at"))
    events = o.get("events")
    if not isinstance(events, list):
        raise SystemExit(f"{path}: event log missing")
    if replay(events) != marks:
        raise SystemExit(f"{path}: the event log does not give the marks in the file")
    missing = {k: [i + 1 for i, m in enumerate(v) if m is None] for k, v in marks.items()}
    out = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "annotator": str(o.get("annotator") or "").strip(),
           "seen_before": o.get("seen_before"), "seen_notes": str(o.get("seen_notes") or "").strip(),
           "exported_at": o["exported_at"], "user_agent": o["user_agent"], "synthetic": bool(o.get("synthetic")),
           "marks": marks, "active_seconds": active, "times": times, "missing": missing, "n_events": len(events)}
    if require_complete:
        if out["synthetic"]:
            raise SystemExit(f"{path}: marked synthetic (a test file); scoring needs the person's own export")
        if not out["annotator"]:
            raise SystemExit(f"{path}: no name; who marked must be recorded")
        if out["seen_before"] not in ("no", "yes"):
            raise SystemExit(f"{path}: the 'seen before' question is not answered")
        n_missing = sum(len(v) for v in missing.values())
        if n_missing:
            where = "; ".join(f"Image {k}: {len(v)}" for k, v in missing.items() if v)
            raise SystemExit(f"{path}: {n_missing} dots are not marked ({where}); all 800 are needed (none may be "
                             "dropped). The person can load the export into the page, finish and export again.")
    return out


def export_like_page(marks: dict, fixed: dict, annotator="test", seen_before="no", synthetic=True) -> dict:
    """An export in the page's format (for tests): marks {image: [100 marks or None]}; the event log is one
    'mark' event per marked dot."""
    events, images = [], []
    for k in range(1, P.N_IMAGES + 1):
        dl = []
        for d, m in zip(fixed["dots"][k], marks[k]):
            t = "2026-12-16T00:00:00.000Z" if m is not None else None
            if m is not None:
                events.append([t, k, d["dot"], None, m, "mark"])
            dl.append({"dot": d["dot"], "x": d["x"], "y": d["y"], "mark": m, "marked_at": t})
        c = {"carbide": marks[k].count(1), "not_carbide": marks[k].count(2), "edge_or_cannot_tell": marks[k].count(3),
             "unmarked": marks[k].count(None)}
        images.append({"image": k, "name": f"Image {k}", "png_sha256": fixed["images"][k - 1]["png_sha256"],
                       "active_seconds": 60, "first_mark_at": None, "last_mark_at": None, "counts": c, "dots": dl})
    o = {"format": FORMAT, "page_set_id": fixed["set_id"], "annotator": annotator, "seen_before": seen_before,
         "seen_notes": "", "exported_at": "2026-12-16T00:00:00.000Z", "user_agent": "test", "codes": MARK_NAME,
         "half_count_code": 3, "dots_per_image": N_DOTS, "width": P.CROP, "height": P.CROP,
         "total_marked": sum(m is not None for v in marks.values() for m in v), "images": images, "events": events}
    if synthetic:
        o["synthetic"] = True
    return o


# ---------------------------------------------------------------- labels and maps (read only after the checks)


def load_mask_carbide(fid: int, shas: dict, frame_hw) -> np.ndarray:
    from PIL import Image
    data = (RAW_MASKS / f"{fid}_Mask.png").read_bytes()
    if P.sha256_hex(data) != shas[(fid, "mask")]:
        raise SystemExit(f"mask {fid}: SHA-256 does not match downloads.csv")
    with Image.open(io.BytesIO(data)) as im:
        rgb = np.asarray(im.convert("RGB"))
    if rgb.shape[:2] != tuple(frame_hw):
        raise SystemExit(f"mask {fid}: frame {rgb.shape[:2]} != {frame_hw}")
    return np.all(rgb == CARBIDE_RGB, axis=-1)


def label_at_dots(im: dict, e12_row: dict, dots: list[dict], shas: dict) -> tuple[np.ndarray, float]:
    """Official label (the fast image's mask, which E12 scored) at the dots, and the official fraction."""
    fast, slow = int(im["fast_file_id"]), int(im["slow_file_id"])
    hw = (int(im["frame_h"]), int(im["frame_w"]))
    lab, lab_slow = load_mask_carbide(fast, shas, hw), load_mask_carbide(slow, shas, hw)
    if not np.array_equal(lab, lab_slow):
        raise SystemExit(f"image {im['image']}: fast and slow mask files differ")
    t, l = int(im["crop_top"]), int(im["crop_left"])
    crop = lab[t:t + P.CROP, l:l + P.CROP]
    official = float(crop.mean())
    if official != float(e12_row["reference_fraction"]):
        raise SystemExit(f"image {im['image']}: official fraction {official} != E12 {e12_row['reference_fraction']}")
    ys, xs = [d["y"] for d in dots], [d["x"] for d in dots]
    return crop[ys, xs].astype(float), official


def seed_pixel_values(fast_map, slow_map):
    """One seed: E12's control fusion of its fast and slow maps (fast = reference) and the 0/1 value per pixel
    whose mean over the crop is that fused fraction (see the docstring for the fallback mode)."""
    from ours import fuse
    from ours.agreement import FAST, SLOW
    f = fuse.fuse_views({FAST: fast_map, SLOW: slow_map}, fuse.REFERENCE, fuse.THRESHOLD)
    if f.mode == "pixel":
        v = (f.fused_map > fuse.THRESHOLD).astype(np.float64)
    elif f.mode == "fraction_mean":
        v = ((np.asarray(fast_map, dtype=np.float32) > fuse.THRESHOLD).astype(np.float64)
             + (np.asarray(slow_map, dtype=np.float32) > fuse.THRESHOLD).astype(np.float64)) / 2
    else:
        raise SystemExit(f"unexpected fusion mode {f.mode}")
    if abs(float(v.mean()) - f.fraction) > 1e-9:
        raise SystemExit("per-pixel values do not average to the fused fraction")
    return v, f


def model_at_dots(im: dict, e12_row: dict, dots: list[dict], meta: dict) -> tuple[np.ndarray, dict]:
    """The three models' mean fused 0/1 value at the dots, from the maps and the fusion E12 used."""
    from ours import fuse
    from ours.agreement import FAST, SEEDS, SLOW, mean3
    fast, slow, sem = int(im["fast_file_id"]), int(im["slow_file_id"]), im["sem"]
    ys, xs = np.array([d["y"] for d in dots]), np.array([d["x"] for d in dots])
    per_seed, fractions, shifts = [], [], []
    for seed in SEEDS:
        maps = {}
        for view, fid in ((FAST, fast), (SLOW, slow)):
            path = CACHE / SEM_SLUG[sem] / f"seed{seed}" / f"{fid}.npy"
            p = np.load(path, allow_pickle=False)
            if p.dtype != np.float16 or p.shape != (P.CROP, P.CROP):
                raise SystemExit(f"{path}: {p.dtype} {p.shape}")
            want = float(meta[(fid, seed)]["predicted_fraction"])
            if float(np.mean(p.astype(np.float32) > fuse.THRESHOLD)) != want:
                raise SystemExit(f"{path}: fraction differs from roi_results.csv")
            maps[view] = p
        v, f = seed_pixel_values(maps[FAST], maps[SLOW])
        if f.fraction != float(e12_row[f"fused_fraction_seed{seed}"]) or f.mode != e12_row[f"fused_mode_seed{seed}"]:
            raise SystemExit(f"image {im['image']} seed {seed}: fusion {f.fraction} ({f.mode}) != E12 "
                             f"{e12_row[f'fused_fraction_seed{seed}']} ({e12_row[f'fused_mode_seed{seed}']})")
        per_seed.append(v[ys, xs])
        fractions.append(f.fraction)
        s = f.shifts[SLOW]
        shifts.append(f"{s.dy:+d},{s.dx:+d}{'' if s.ok else ' (failed)'}")
    if abs(mean3(fractions) - float(e12_row["final_estimate"])) > 1e-12:
        raise SystemExit(f"image {im['image']}: mean of the fused fractions != E12 final estimate")
    vals = (per_seed[0] + per_seed[1] + per_seed[2]) / 3
    return vals, {"fused_modes": "/".join(e12_row[f"fused_mode_seed{s}"] for s in SEEDS),
                  "slow_shift_dy_dx": "; ".join(shifts)}


def roi_meta() -> dict:
    return {(int(r["file_id"]), int(r["seed"])): r for r in read_csv(P.ROI_RESULTS)}


def label_offsets() -> dict:
    return {int(r["file_id"]): r for r in read_csv(MASK_CHECK)}


# ---------------------------------------------------------------- outputs


def f2(x, signed=False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def pct(x) -> str:
    return f"{100 * x:.1f}"


def figure(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, grey, ink = "#257de0", "#f47230", "#666666", "#191919"
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.6, 0.62 * n + 1.9), dpi=150)
    for i, r in enumerate(rows):
        y = n - 1 - i
        ax.axhline(y, color="#e6e6e6", lw=0.8, zorder=0)
        for key, se, col, mk, dy in (("count", "se_count", blue, "o", 0.13), ("correction", "se_correction", orange, "s", -0.13)):
            x, e = 100 * r[key], 196 * r[se]
            main = r["main"] == key
            ax.errorbar(x, y + dy, xerr=e, fmt=mk, ms=7.5, color=col, mfc=col if main else "white", mew=1.6,
                        elinewidth=1.4, capsize=0, zorder=3)
        ax.plot(100 * r["model_final"], y, marker="x", ms=8, mew=1.8, color=grey, ls="none", zorder=4)
        ax.plot(100 * r["official"], y, marker="|", ms=18, mew=2.4, color=ink, ls="none", zorder=5)
    labels = [f"Image {r['image']}" + ("" if r["answered"] else f"\nno answer ({r['n_edge']} unsure)") for r in rows]
    ax.set_yticks(range(n - 1, -1, -1), labels, fontsize=9)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("carbide area fraction of the scored crop (%)", fontsize=9.5, color=ink)
    ax.tick_params(axis="x", labelsize=9, colors=ink)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.grid(axis="x", color="#eeeeee", lw=0.8, zorder=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="|", ms=12, mew=2.4, color=ink, ls="none", label="official label"),
               Line2D([], [], marker="x", ms=7, mew=1.8, color=grey, ls="none", label="rule's estimate when it gave up"),
               Line2D([], [], marker="o", ms=7, color=blue, mfc=blue, ls="-", lw=1.4, label="person: count (95% bar)"),
               Line2D([], [], marker="s", ms=7, color=orange, mfc=orange, ls="-", lw=1.4, label="person: correction (95% bar)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5)
    fig.text(0.01, 0.005, "Filled marker = main estimate (smaller standard error). Bars: plus or minus 1.96 standard "
             "errors from the 100 dots.", fontsize=7.5, color=grey)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


SCORE_FIELDS = ("image", "item", "sem", "specimen", "roi", "n_carbide", "n_not_carbide", "n_edge", "answered",
                "count", "se_count", "correction", "se_correction", "main", "main_estimate", "main_se",
                "official", "model_final", "error_count_pp", "error_correction_pp", "error_main_estimate_pp",
                "error_model_final_pp", "signed_error_main_estimate_pp", "signed_error_model_final_pp",
                "perfect_count", "perfect_correction", "perfect_main", "perfect_main_estimate",
                "error_perfect_count_pp", "error_perfect_correction_pp", "error_perfect_main_estimate_pp",
                "carbide_on_label_carbide", "carbide_on_label_not", "not_carbide_on_label_carbide",
                "not_carbide_on_label_not", "edge_on_label_carbide", "edge_on_label_not", "decided",
                "agree_share_decided", "count_minus_perfect_pp", "active_seconds", "fused_modes", "slow_shift_dy_dx",
                "slow_image_to_label_offset")


def write_outputs(rows: list[dict], export: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rd = reading(rows)
    rd_count, rd_corr = reading(rows, "count"), reading(rows, "correction")
    rd_perfect = reading(rows, "perfect_main_estimate", only_answered=False)
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(SCORE_FIELDS), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SCORE_FIELDS})
    figure(rows, out / "e22_dot_check.png")
    total_s = sum(int(r["active_seconds"] or 0) for r in rows)
    no_ans = [r for r in rows if not r["answered"]]
    md = ["# E22: a person's 100-dot point count on the 8 images where the rule gave no answer", "",
          "Choices fixed before the page existed: `logs/e22_choices_before_run.md`. Details it left open are fixed "
          "in the docstring of `scripts/e22_score.py` (written before anyone marked a dot).", "",
          f"- Marked by: **{export['annotator']}**. Before marking, had seen another marking, map or number for "
          f"these images: **{export['seen_before']}**" + (f" ({export['seen_notes']})" if export["seen_notes"] else "") + ".",
          f"- Export: `{Path(export['path']).name}`, sha256 `{export['sha256'][:16]}`, exported {export['exported_at']}; "
          f"{export['n_events']} logged marks and undos; active time {total_s // 60} min {total_s % 60} s in all.",
          f"- Images with more than {MAX_UNSURE} of 100 dots \"on the edge / cannot tell\" (no answer from the "
          f"person): " + (", ".join(f"Image {r['image']} ({r['n_edge']})" for r in no_ans) or "none") + ".", "",
          "## Reading (fixed in advance)", ""]
    if rd["n"]:
        md.append(f"**{rd['verdict'].upper()}.** Over the {rd['n']} images the person answered: mean error of the "
                  f"main estimate {f2(rd['mean_error_pp'])} pp, the rule's estimate {f2(rd['model_mean_error_pp'])} pp "
                  f"on the same images; images more than {TOL_PP:g} pp off: {rd['n_over_5pp']}. "
                  f"({rd['why']}.)")
    else:
        md.append("**DOES NOT HELP**: the person gave no answer on any image.")
    md += ["", f"Same reading for each estimate alone (descriptive): count {rd_count['verdict']} (mean error "
           f"{f2(rd_count['mean_error_pp'])} pp, {rd_count['n_over_5pp']} over {TOL_PP:g}); correction "
           f"{rd_corr['verdict']} (mean error {f2(rd_corr['mean_error_pp'])} pp, {rd_corr['n_over_5pp']} over "
           f"{TOL_PP:g}).", "",
           "## Per image", "",
           "Fractions in %; standard errors (SE) from the 100 dots alone; errors against the official fraction in pp.", "",
           "| Image | Field, instrument | Carbide / not / edge | Answered | Count ± SE | Correction ± SE | Main | "
           "Official | Rule's estimate | Error count | Error correction | Error main | Error rule | Time |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = int(r["active_seconds"] or 0)
        md.append(f"| {r['image']} | {r['roi']}, {r['sem']} | {r['n_carbide']} / {r['n_not_carbide']} / {r['n_edge']} | "
                  f"{'yes' if r['answered'] else '**no**'} | {pct(r['count'])} ± {pct(r['se_count'])} | "
                  f"{pct(r['correction'])} ± {pct(r['se_correction'])} | {r['main']} | {pct(r['official'])} | "
                  f"{pct(r['model_final'])} | {f2(r['error_count_pp'])} | {f2(r['error_correction_pp'])} | "
                  f"**{f2(r['error_main_estimate_pp'])}** | {f2(r['error_model_final_pp'])} | {s // 60}:{s % 60:02d} |")
    ans = [r for r in rows if r["answered"]]
    if ans:
        md += ["", f"Mean over answered images ({len(ans)}): error count {f2(np.mean([r['error_count_pp'] for r in ans]))}, "
               f"correction {f2(np.mean([r['error_correction_pp'] for r in ans]))}, main "
               f"{f2(np.mean([r['error_main_estimate_pp'] for r in ans]))}, rule's estimate "
               f"{f2(np.mean([r['error_model_final_pp'] for r in ans]))} pp. Over all 8 images: main "
               f"{f2(np.mean([r['error_main_estimate_pp'] for r in rows]))}, rule's estimate "
               f"{f2(np.mean([r['error_model_final_pp'] for r in rows]))} pp."]
    md += ["", "## The person's marks against the official label at the same dots", "",
           "Separates \"the person sees it differently\" from \"100 dots are too few\" (next section).", "",
           "| Image | Carbide marks: on label carbide / not | Not carbide: on label carbide / not | Edge: on label "
           "carbide / not | Decided marks that agree | Person's count minus label count at the dots (pp) |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['image']} | {r['carbide_on_label_carbide']} / {r['carbide_on_label_not']} | "
                  f"{r['not_carbide_on_label_carbide']} / {r['not_carbide_on_label_not']} | "
                  f"{r['edge_on_label_carbide']} / {r['edge_on_label_not']} | "
                  f"{100 * r['agree_share_decided']:.0f}% of {r['decided']} | {f2(r['count_minus_perfect_pp'], True)} |")
    md += ["", "## What perfect marks would give at the same dots (the official label read at each dot)", "",
           "| Image | Perfect count | Perfect correction | Main | Error count | Error correction | Error main |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['image']} | {pct(r['perfect_count'])} | {pct(r['perfect_correction'])} | {r['perfect_main']} | "
                  f"{f2(r['error_perfect_count_pp'])} | {f2(r['error_perfect_correction_pp'])} | "
                  f"{f2(r['error_perfect_main_estimate_pp'])} |")
    md += ["", f"Perfect marks, all 8 images, the same reading (descriptive): {rd_perfect['verdict']} (mean error "
           f"{f2(rd_perfect['mean_error_pp'])} pp against the rule's {f2(rd_perfect['model_mean_error_pp'])} pp; "
           f"{rd_perfect['n_over_5pp']} images over {TOL_PP:g} pp).", "",
           "## Notes and limits", "",
           "- The official labels and the model errors of these fields had been seen before the choices were "
           "written; the person placing dots was asked not to look at any marking, map or number (their answer is "
           "above).",
           "- Several of the 8 images show the same field on two instruments (see the field column), so they are "
           "not 8 independent fields. One person, 100 dots: the sampling error alone is a few points.",
           "- The models' value at a dot is the mean of the three seeds' fused 0/1 values (modes per seed: "
           + "; ".join(f"Image {r['image']} {r['fused_modes']}" for r in rows) + "). Shift of the slow map onto "
           "the fast grid found by the fusion, per seed (dy,dx px): "
           + "; ".join(f"Image {r['image']} {r['slow_shift_dy_dx']}" for r in rows) + ". The page shows the slow "
           "image in the registered frame as is, as E12 scored it.",
           "- Offset of each slow image to the label (results/other_sem/mask_check.csv, edge correlation, "
           "descriptive): " + "; ".join(f"Image {r['image']} {r['slow_image_to_label_offset']}" for r in rows) + ".",
           "- Checks passed before any label or map was read: the 8 E12 rows, the page order, the 800 dots and the "
           "slow-image crops were rebuilt and match dots.csv and images.csv; the export is from this page, its dots "
           "match, its event log replays to its marks. Then: each official fraction equals E12's, each seed's fused "
           "fraction and mode equal E12's, and the mean of the three equals E12's final estimate.", "",
           "## Files", "",
           "- `scores.csv`: one row per image (all numbers above; fractions 0-1, errors in pp).",
           "- `e22_dot_check.png`: per image, the official fraction, the rule's estimate and the person's two "
           "estimates with 95% bars.",
           "- `dots.csv`, `images.csv`: the dots and which file each page image is (written by "
           "`scripts/e22_make_dot_page.py`).", "",
           "---", f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by `scripts/e22_score.py`; "
           f"export sha256 {export['sha256']}."]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rd


def score(export: dict, fixed: dict) -> list[dict]:
    shas = P.download_sha()
    meta = roi_meta()
    offs = label_offsets()
    rows = []
    for k in range(1, P.N_IMAGES + 1):
        im, e12 = fixed["images"][k - 1], fixed["e12_rows"][k - 1]
        if e12["item"] != im["item"]:
            raise SystemExit("internal order mismatch")
        dots = fixed["dots"][k]
        lab, official = label_at_dots(im, e12, dots, shas)
        model, info = model_at_dots(im, e12, dots, meta)
        r = image_result(export["marks"][k], model, lab, float(e12["final_estimate"]), official)
        o = offs.get(int(im["slow_file_id"]))
        r.update({"image": k, "item": im["item"], "sem": im["sem"], "specimen": im["specimen"], "roi": im["roi"],
                  "active_seconds": export["active_seconds"][k], **info,
                  "slow_image_to_label_offset": (f"{int(o['label_offset_dy']):+d},{int(o['label_offset_dx']):+d} "
                                                 f"(peak {float(o['label_offset_peak']):.2f})") if o else "n/a"})
        rows.append(r)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("export", help="the JSON file the page downloaded")
    ap.add_argument("--check-only", action="store_true", help="check the export; read no label or map, print no estimate")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--force", action="store_true", help="replace a summary made from a different export")
    a = ap.parse_args(argv)
    if not Path(a.export).is_file():
        raise SystemExit(f"no export file at {a.export}: the person must mark the dots and press Export first")
    fixed = load_fixed()
    check_crops(fixed["images"])
    export = read_export(a.export, fixed, require_complete=not a.check_only)
    print(f"export checked: page {fixed['set_id']}, name {export['annotator'] or '(none)'}, seen before "
          f"{export['seen_before'] or '(not answered)'}, {export['n_events']} logged events (replay matches)")
    for k in range(1, P.N_IMAGES + 1):
        mk = export["marks"][k]
        n_marked, n_edge = sum(m is not None for m in mk), unsure_count(mk)
        print(f"  Image {k}: {n_marked}/{N_DOTS} marked, {n_edge} on the edge / cannot tell"
              + (" (more than 30: no answer for this image)" if n_edge > MAX_UNSURE else "")
              + f", active {export['active_seconds'][k]} s")
    if a.check_only:
        total_missing = sum(len(v) for v in export["missing"].values())
        print("check-only: no label or map read, no estimate computed." +
              (f" {total_missing} dots still unmarked; scoring needs all 800." if total_missing else
               " All 800 dots marked; ready to score."))
        return 0
    out = Path(a.out)
    if (out / "summary.md").exists() and not a.force:
        old = (out / "summary.md").read_text(encoding="utf-8")
        if export["sha256"] not in old:
            raise SystemExit(f"{out / 'summary.md'} was made from a different export; use --force to replace it")
    rows = score(export, fixed)
    rd = write_outputs(rows, export, out)
    print(f"reading: {rd['verdict']} ({rd['why']}); wrote {out / 'summary.md'}, {out / 'scores.csv'}, "
          f"{out / 'e22_dot_check.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
