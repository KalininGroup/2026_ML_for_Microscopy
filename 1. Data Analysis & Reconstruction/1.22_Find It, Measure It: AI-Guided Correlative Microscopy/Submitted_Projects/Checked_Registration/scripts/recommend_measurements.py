"""Task 3 (second half): where does the slow measurement pay off, judged against the slow measurement.

The field is cut into tiles. Each tile gets scores from FAST channels only (SE, BSD quadrants:
frame "sem" in the stack; the script refuses anything else). Two slow measurements are planned:

- AFM: the truth per tile is its roughness (RMS of the AFM height after removing the tile's own
  plane), i.e. what an AFM scan of that tile would report.
- finer EDS (or FIRE on the polymer): the truth per tile is the share of its pixels that lie on
  a boundary between material classes (class maps from ``classify_phases.py``).

Scores fixed before any result was looked at: ``bsd_slope`` (mean slope magnitude from the
quadrant shares, no fit) for relief where BSD exists, ``se_grad`` where it does not (wire);
``bsd_sum_grad`` for boundaries where BSD exists, ``se_grad`` otherwise. All other scores are
shown for comparison. Baselines: random plans, a uniform grid, the tile's SE standard deviation
("highest SE variance"), and the roughness of the instrument's saved BSD height. One learned
score: ridge regression on the fast tile features, fitted on fields of the OTHER samples only.
The coarse-EDS score uses the same stored map as the truth (binned), so it is an optimistic bound.

Ceiling: the same truth computed from the second AFM scan, used as a score. No fast channel can
be expected to beat a repeat of the slow measurement itself.

Run:  PYTHONPATH=src python scripts/recommend_measurements.py [--stacks data/derived/stacks] [--phases data/derived/phases] [--out outputs/recommend_measurements.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from corrscope import provenance, recommend, register

TILE = 10
SE_FEATURES = ("se_std", "se_grad")
BSD_FEATURES = ("bsd_slope", "bsd_d_std", "bsd_sum_std", "bsd_sum_grad", "saved_height_roughness")
PRIMARY_RELIEF = {True: "bsd_slope", False: "se_grad"}       # keyed by "has BSD"
PRIMARY_BOUNDARY = {True: "bsd_sum_grad", False: "se_grad"}
SECOND_SCANS = {"brass": ["afm_retrace"], "polymer_fine": ["afm_retrace", "fire_topography"], "polymer_broad": ["afm_retrace"], "wire20": ["afm_repeat"]}
BUDGETS = (0.1, 0.2, 0.3)
COARSE_EDS_BIN = {"wire60": 4, "wire20": 6}  # stack pixels per coarse EDS pixel


def fast_features(ch: dict, frame: dict, tile: int) -> dict[str, np.ndarray]:
    """Tile features from the SEM frame only."""
    used = ["se"] + [k for k in ("bsd_sum", "bsd_d1", "bsd_d2", "bsd_slope_abs", "bsd_height_saved") if k in ch]
    wrong = [k for k in used if frame[k] != "sem"]
    if wrong:
        raise ValueError(f"not a fast channel: {wrong}")
    out = {"se_std": recommend.tile_stat(ch["se"], tile, "std"), "se_grad": recommend.tile_stat(recommend.gradient_magnitude(ch["se"]), tile)}
    if "bsd_sum" in ch:
        out["bsd_slope"] = recommend.tile_stat(ch["bsd_slope_abs"], tile)
        out["bsd_d_std"] = np.hypot(recommend.tile_stat(ch["bsd_d1"], tile, "std"), recommend.tile_stat(ch["bsd_d2"], tile, "std"))
        out["bsd_sum_std"] = recommend.tile_stat(ch["bsd_sum"], tile, "std")
        out["bsd_sum_grad"] = recommend.tile_stat(recommend.gradient_magnitude(ch["bsd_sum"]), tile)
        out["saved_height_roughness"] = recommend.tile_stat(ch["bsd_height_saved"], tile, "roughness")
    return out


def boundary_share(classes: np.ndarray, tile: int) -> np.ndarray:
    """Share of each tile's pixels whose right or lower neighbour belongs to another class (NaN where no classes)."""
    ok = np.isfinite(classes)
    edge = np.zeros(classes.shape)
    edge[:, :-1] += (classes[:, :-1] != classes[:, 1:]) & ok[:, :-1] & ok[:, 1:]
    edge[:-1] += (classes[:-1] != classes[1:]) & ok[:-1] & ok[1:]
    return recommend.tile_stat(np.where(ok, (edge > 0).astype(float), np.nan), tile)


def judge(scores: dict[str, np.ndarray], truth: np.ndarray, valid: np.ndarray) -> dict:
    t = truth[valid]
    grid = {str(b): recommend.grid_plans(valid, t, b) for b in BUDGETS}
    for g in grid.values():  # every score at the budget the grid really uses
        at = (g["budget_actually_used"],)
        g["scores_at_that_budget"] = {name: recommend.evaluate(s[valid], t, budgets=at) for name, s in scores.items()}
    out = {"tiles": int(valid.sum()), "scores": {name: recommend.evaluate(s[valid], t, budgets=BUDGETS) for name, s in scores.items()},
           "random_plans": recommend.random_plans(t, budgets=BUDGETS), "oracle": recommend.evaluate(t, t, budgets=BUDGETS),
           "uniform_grid": grid}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, default=Path("data/derived/stacks"))
    parser.add_argument("--phases", type=Path, default=Path("data/derived/phases"))
    parser.add_argument("--out", type=Path, default=Path("outputs/recommend_measurements.json"))
    args = parser.parse_args()
    names = ("brass", "polymer_fine", "polymer_broad", "wire20", "wire60")
    stacks = {n: dict(np.load(args.stacks / f"{n}.npz")) for n in names}
    metas = {n: json.loads((args.stacks / f"{n}.json").read_text()) for n in names}
    result: dict = {"tile_px": TILE, "relief": {}, "boundaries": {}}

    # ---- relief: where to put the AFM ----
    tables = {}
    for name in ("brass", "polymer_fine", "polymer_broad", "wire20"):
        ch = stacks[name]
        feats = fast_features(ch, metas[name]["frame"], TILE)
        truth = recommend.tile_stat(ch["afm"], TILE, "roughness")
        valid = np.isfinite(truth) & np.all([np.isfinite(f) for f in feats.values()], axis=0)
        tables[name] = (feats, truth, valid)
    for name, (feats, truth, valid) in tables.items():
        ch = stacks[name]
        has_bsd = "bsd_slope" in feats
        scores = dict(feats)
        # learned on the other fields only: per-field standardised features, target = rank of the roughness within its field
        keys = SE_FEATURES + BSD_FEATURES if has_bsd else SE_FEATURES
        others = [o for o in tables if o.split("_")[0][:4] != name.split("_")[0][:4] and all(k in tables[o][0] for k in keys)]  # other samples only
        x_train = np.vstack([recommend.standardise(np.column_stack([tables[o][0][k][tables[o][2]] for k in keys])) for o in others])
        y_train = np.concatenate([recommend.rank01(tables[o][1][tables[o][2]]) for o in others])
        coef = recommend.ridge_fit(x_train, y_train, alpha=1.0)
        learned = np.full(truth.shape, np.nan)
        learned[valid] = recommend.ridge_predict(recommend.standardise(np.column_stack([feats[k][valid] for k in keys])), coef)
        scores["learned_on_other_fields"] = learned
        row = judge(scores, truth, valid)
        row.update({"tile_um": round(TILE * metas[name]["pixel_um"], 3), "primary_score": PRIMARY_RELIEF[has_bsd], "learned_trained_on": others,
                    "learned_features": list(keys), "learned_coefficients": coef.round(3).tolist(),
                    "ceiling_second_scan": {s: recommend.evaluate(recommend.tile_stat(ch[s], TILE, "roughness")[valid], truth[valid], budgets=BUDGETS)
                                            for s in SECOND_SCANS[name]}})
        # does the answer depend on the tile size, or on the AFM placement within its registration error?
        primary = PRIMARY_RELIEF[has_bsd]
        row["primary_by_tile_size"] = {}
        for tile in (5, 20):
            f2 = fast_features(ch, metas[name]["frame"], tile)[primary]
            t2 = recommend.tile_stat(ch["afm"], tile, "roughness")
            v2 = np.isfinite(t2) & np.isfinite(f2)
            row["primary_by_tile_size"][str(tile)] = {"tiles": int(v2.sum()), **recommend.evaluate(f2[v2], t2[v2], budgets=BUDGETS)}
        e = int(metas[name]["registration_px"]["afm"])
        moved = []
        for dy, dx in ((-e, 0), (e, 0), (0, -e), (0, e)):
            t2 = recommend.tile_stat(register.shift_map(ch["afm"], dy, dx), TILE, "roughness")
            v2 = np.isfinite(t2) & np.isfinite(feats[primary])
            moved.append(recommend.evaluate(feats[primary][v2], t2[v2], budgets=BUDGETS))
        row["primary_when_afm_moves_by_registration_error"] = {k: [min(m[k] for m in moved), max(m[k] for m in moved)] for k in moved[0]}
        result["relief"][name] = row

    # ---- boundaries: where to put fine EDS (brass, wire) or FIRE (polymer) ----
    for name in ("brass", "wire60", "wire20", "polymer_fine", "polymer_broad"):
        ch = stacks[name]
        classes = dict(np.load(args.phases / f"{name}.npz"))["classes_3x3" if name == "brass" else "classes"]
        feats = fast_features(ch, metas[name]["frame"], TILE)
        truth = boundary_share(classes, TILE)
        valid = np.isfinite(truth) & np.all([np.isfinite(f) for f in feats.values()], axis=0) & (truth >= 0)
        scores = dict(feats)
        if name in COARSE_EDS_BIN:  # optional coarse EDS: the Cu map at a coarser pixel, interpolated back, its gradient per tile
            f = COARSE_EDS_BIN[name]
            small = register.bin_mean(np.nan_to_num(ch["eds_cu"], nan=float(np.nanmean(ch["eds_cu"]))), f)
            back = ndimage.zoom(small, f, order=1, grid_mode=True, mode="nearest")
            coarse = np.full(ch["eds_cu"].shape, np.nan)
            coarse[: back.shape[0], : back.shape[1]] = back
            label = f"coarse_eds_cu_grad ({round(f * metas[name]['pixel_um'], 2)} um pixel; not a fast channel)"
            scores[label] = recommend.tile_stat(recommend.gradient_magnitude(coarse), TILE, min_coverage=0.6)
            valid &= np.isfinite(scores[label])
        if valid.sum() < 30 or truth[valid].sum() == 0:
            result["boundaries"][name] = {"tiles": int(valid.sum()), "note": "too few tiles with class boundaries"}
            continue
        row = judge(scores, truth, valid)
        row.update({"tile_um": round(TILE * metas[name]["pixel_um"], 3), "primary_score": PRIMARY_BOUNDARY["bsd_sum_grad" in feats],
                    "share_of_tiles_with_any_boundary": round(float((truth[valid] > 0).mean()), 4),
                    "truth_from": {"brass": "EDS classes (Zn share, 3x3 average)", "wire60": "EDS classes (k = 3)", "wire20": "EDS classes (k = 3)"}.get(name, "FIRE classes (not EDS)")})
        result["boundaries"][name] = row

    result["provenance"] = provenance.collect({"script": "scripts/recommend_measurements.py", "tile_px": TILE, "budgets": list(BUDGETS)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    for task in ("relief", "boundaries"):
        for name, row in result[task].items():
            if "scores" not in row:
                print(f"\n[{task}] {name}: {row}")
                continue
            r = row["random_plans"]
            print(f"\n[{task}] {name}: {row['tiles']} tiles of {row['tile_um']} um; primary score: {row['primary_score']}")
            print(f"   {'score':42s} {'auc':>6s} {'cap@.1':>7s} {'cap@.2':>7s} {'cap@.3':>7s} {'rec@.1':>7s} {'rec@.2':>7s} {'rec@.3':>7s}")
            lines = list(row["scores"].items()) + [(f"CEILING {k}", v) for k, v in row.get("ceiling_second_scan", {}).items()] + [("ORACLE", row["oracle"])]
            for label, v in lines:
                print(f"   {label:42s} {v['auc']:6.3f} " + " ".join(f"{v[f'capture_at_{b}']:7.3f}" for b in BUDGETS) + " " + " ".join(f"{v[f'recall_top_0.2_at_{b}']:7.3f}" for b in BUDGETS))
            print(f"   {'random plans: mean':42s} {r['auc']['mean']:6.3f} " + " ".join(f"{r[f'capture_at_{b}']['mean']:7.3f}" for b in BUDGETS) + " " + " ".join(f"{r[f'recall_top_0.2_at_{b}']['mean']:7.3f}" for b in BUDGETS))
            print(f"   {'random plans: 95th percentile':42s} {r['auc']['p95']:6.3f} " + " ".join(f"{r[f'capture_at_{b}']['p95']:7.3f}" for b in BUDGETS) + " " + " ".join(f"{r[f'recall_top_0.2_at_{b}']['p95']:7.3f}" for b in BUDGETS))
            for g in (row["uniform_grid"]["0.1"], row["uniform_grid"]["0.2"]):
                used = g["budget_actually_used"]
                mine = g["scores_at_that_budget"][row["primary_score"]]
                print(f"   uniform grid at budget {used}: capture {g['capture']}, recall {g['recall_top_0.2']} | primary score at the same budget: "
                      f"capture {mine[f'capture_at_{used}']}, recall {mine[f'recall_top_0.2_at_{used}']}")
            for extra in ("primary_by_tile_size", "primary_when_afm_moves_by_registration_error", "learned_trained_on", "share_of_tiles_with_any_boundary"):
                if extra in row:
                    print(f"   {extra}: {json.dumps(row[extra])}")


if __name__ == "__main__":
    main()
