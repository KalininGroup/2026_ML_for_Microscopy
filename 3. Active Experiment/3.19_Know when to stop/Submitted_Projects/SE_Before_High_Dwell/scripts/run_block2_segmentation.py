"""Block 2 benchmark: cross-specimen physics-texture segmentation and BSE/SE fusion."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reliable_sem.core import Dataset, Replay, ThresholdModel, iou, normalize
from reliable_sem.features import extract_view_features
from reliable_sem.models import MultiViewSegmenter

VIEW_REGIMES: list[tuple[str, ...]] = [
    ("bse_low",),
    ("se_low",),
    ("bse_low", "se_low"),
    ("bse_high",),
    ("bse_low", "se_low", "bse_high"),
    ("bse_low", "se_low", "bse_high", "se_high"),
]


def _summarize_rows(rows: list[dict], tolerance_pp: float = 5.0) -> dict:
    by_specimen = []
    for specimen in sorted({r["specimen"] for r in rows}):
        grp = [r for r in rows if r["specimen"] == specimen]
        by_specimen.append(
            {
                "specimen": specimen,
                "n_rois": len(grp),
                "mae_pp": float(np.mean([r["error_pp"] for r in grp])),
                "iou": float(np.mean([r["iou"] for r in grp])),
                "wrong_stop_frac": float(
                    sum(r["error_pp"] > tolerance_pp for r in grp) / len(grp)
                ),
                "cost_proxy": float(np.mean([r["cost_proxy"] for r in grp])),
            }
        )
    return {
        "per_specimen": by_specimen,
        "macro_mae_pp": float(np.mean([s["mae_pp"] for s in by_specimen])),
        "macro_iou": float(np.mean([s["iou"] for s in by_specimen])),
        "wrong_stop_frac": float(np.mean([s["wrong_stop_frac"] for s in by_specimen])),
        "cost_proxy": float(np.mean([s["cost_proxy"] for s in by_specimen])),
    }


def run_benchmark(
    data_dir: Path = Path("data/processed"),
    output_dir: Path = Path("results/block2"),
    tolerance_pp: float = 5.0,
) -> dict:
    t0 = time.perf_counter()
    ds = Dataset(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Precompute image-only features per (roi, view) for fast fold iteration.
    # Strictly image-only: extract_view_features never sees labels or other ROIs.
    feature_cache: dict[str, dict[str, np.ndarray]] = {}
    for r in ds.regions:
        roi = r["roi"]
        feature_cache[roi] = {}
        for v in ("bse_low", "bse_high", "se_low", "se_high"):
            feats, _, _ = extract_view_features(ds.image(roi, v), downsample=2)
            feature_cache[roi][v] = feats
    print(f"Extracted image-only physics/texture features for 48 views in {time.perf_counter() - t0:.1f}s")

    # Official Otsu reference on single views via strict LOSO
    otsu_rows_by_view: dict[str, list[dict]] = {"bse_low": [], "se_low": [], "bse_high": []}
    otsu_masks_bse_low: dict[str, np.ndarray] = {}
    for held_out, train, test in ds.folds():
        otsu_model = ThresholdModel("otsu").fit(train, ds.image, ds.label)
        for r in test:
            roi = r["roi"]
            truth = ds.label(roi)
            for v in otsu_rows_by_view:
                replay = Replay(r, ds.image)
                obs = replay.request(v)
                pred = otsu_model.predict(obs.image, v)
                if v == "bse_low":
                    otsu_masks_bse_low[roi] = pred.mask
                otsu_rows_by_view[v].append(
                    {
                        "specimen": held_out,
                        "roi": roi,
                        "pred_fraction": pred.fraction,
                        "ref_fraction": float(truth.mean()),
                        "error_pp": abs(pred.fraction - float(truth.mean())) * 100.0,
                        "iou": iou(pred.mask, truth),
                        "cost_proxy": replay.cost,
                    }
                )

    configs: list[tuple[str, bool]] = [
        ("logreg", True),
        ("hgb", True),
        ("rf", True),
        ("hgb", False),
    ]

    all_summary: list[dict] = []
    all_roi_rows: list[dict] = []
    pred_masks_store: dict[tuple[str, bool, tuple[str, ...], str], tuple[np.ndarray, float, float]] = {}

    for backbone, postproc in configs:
        for views in VIEW_REGIMES:
            rows = []
            for held_out, train, test in ds.folds():
                seg = MultiViewSegmenter(
                    views=views,
                    backbone=backbone,
                    downsample=2,
                    n_samples_per_roi=8000,
                    tune_threshold=True,
                    postprocess=postproc,
                    seed=42,
                ).fit(train, ds.image, ds.label, feature_cache=feature_cache)
                assert held_out not in seg.training_specimens
                for r in test:
                    roi = r["roi"]
                    replay = Replay(r, ds.image)
                    for v in views:
                        replay.request(v)
                    truth = ds.label(roi)
                    pred = seg.predict_from_features(feature_cache[roi], target_hw=truth.shape)
                    err_pp = abs(pred.fraction - float(truth.mean())) * 100.0
                    roi_iou = iou(pred.mask, truth)
                    pred_masks_store[(backbone, postproc, views, roi)] = (
                        pred.mask,
                        err_pp,
                        roi_iou,
                    )
                    row = {
                        "backbone": backbone,
                        "postprocess": postproc,
                        "views": "+".join(views),
                        "held_out_specimen": held_out,
                        "specimen": r["specimen"],
                        "roi": roi,
                        "threshold": pred.threshold,
                        "pred_fraction": pred.fraction,
                        "raw_fraction": pred.raw_fraction,
                        "ref_fraction": float(truth.mean()),
                        "error_pp": err_pp,
                        "iou": roi_iou,
                        "cost_proxy": replay.cost,
                        **pred.uncertainty_stats,
                    }
                    rows.append(row)
                    all_roi_rows.append(row)

            agg = _summarize_rows(rows, tolerance_pp=tolerance_pp)
            all_summary.append(
                {
                    "backbone": backbone,
                    "postprocess": postproc,
                    "views": "+".join(views),
                    **agg,
                }
            )

    # Print comparison table
    print("\n=== BLOCK 2 LOSO SUMMARY (12 ROIs across 3 held-out specimens) ===")
    header = (
        f"{'Model':<14} | {'Views':<30} | {'Cost(M)':>7} | {'MAE(pp)':>7} | "
        f"{'IoU':>5} | {'WS>5pp':>6} | {'AsCast':>6} | {'Q980_0h':>7} | {'Q980_9h':>7}"
    )
    print(header)
    print("-" * len(header))
    for v in ("bse_low", "se_low", "bse_high"):
        s = _summarize_rows(otsu_rows_by_view[v], tolerance_pp=tolerance_pp)
        ps = {x["specimen"]: x["mae_pp"] for x in s["per_specimen"]}
        print(
            f"{'otsu_starter':<14} | {v:<30} | {s['cost_proxy']/1e6:7.2f} | "
            f"{s['macro_mae_pp']:7.2f} | {s['macro_iou']:5.3f} | {s['wrong_stop_frac']:6.2f} | "
            f"{ps['AsCast']:6.2f} | {ps['Q980_0h_WC']:7.2f} | {ps['Q980_9h_AC']:7.2f}"
        )
    print("-" * len(header))
    for entry in all_summary:
        tag = f"{entry['backbone']}{'_raw' if not entry['postprocess'] else ''}"
        ps = {x["specimen"]: x["mae_pp"] for x in entry["per_specimen"]}
        print(
            f"{tag:<14} | {entry['views']:<30} | {entry['cost_proxy']/1e6:7.2f} | "
            f"{entry['macro_mae_pp']:7.2f} | {entry['macro_iou']:5.3f} | {entry['wrong_stop_frac']:6.2f} | "
            f"{ps['AsCast']:6.2f} | {ps['Q980_0h_WC']:7.2f} | {ps['Q980_9h_AC']:7.2f}"
        )

    # Identify best postprocessed backbone on (bse_low, se_low)
    post_fused = [
        e for e in all_summary if e["postprocess"] and e["views"] == "bse_low+se_low"
    ]
    best_bb = min(post_fused, key=lambda e: e["macro_mae_pp"])["backbone"]
    print(f"\n=== PER-ROI BREAKDOWN FOR BEST BACKBONE ({best_bb}) ===")
    for r in ds.regions:
        roi = r["roi"]
        ref_pct = 100.0 * float(ds.label(roi).mean())
        o_row = next(x for x in otsu_rows_by_view["bse_low"] if x["roi"] == roi)
        _, e_bse, i_bse = pred_masks_store[(best_bb, True, ("bse_low",), roi)]
        _, e_se, i_se = pred_masks_store[(best_bb, True, ("se_low",), roi)]
        _, e_fus, i_fus = pred_masks_store[(best_bb, True, ("bse_low", "se_low"), roi)]
        _, e_hi, i_hi = pred_masks_store[(best_bb, True, ("bse_low", "se_low", "bse_high"), roi)]
        print(
            f"  {roi:<28} ref={ref_pct:5.1f}% | "
            f"Otsu_bseL: err={o_row['error_pp']:5.2f} iou={o_row['iou']:.3f} | "
            f"{best_bb}(bseL): err={e_bse:5.2f} iou={i_bse:.3f} | "
            f"{best_bb}(seL): err={e_se:5.2f} iou={i_se:.3f} | "
            f"{best_bb}(bseL+seL): err={e_fus:5.2f} iou={i_fus:.3f} | "
            f"{best_bb}(+bseH): err={e_hi:5.2f} iou={i_hi:.3f}"
        )

    # Save JSON and CSV
    with (output_dir / "per_roi.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_roi_rows[0]))
        writer.writeheader()
        writer.writerows(all_roi_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "best_backbone_bse_se_low": best_bb,
                "otsu_reference": {
                    v: _summarize_rows(otsu_rows_by_view[v], tolerance_pp=tolerance_pp)
                    for v in otsu_rows_by_view
                },
                "models": all_summary,
            },
            indent=2,
        )
        + "\n"
    )

    # Generate 12 x 6 visual comparison
    fig, axes = plt.subplots(12, 6, figsize=(18, 34), constrained_layout=True)
    titles = [
        "bse_low",
        "se_low",
        "GT (on bse_high)",
        "Otsu (bse_low)",
        f"{best_bb} (bse_low)",
        f"{best_bb} (bse_low+se_low)",
    ]
    for c, t in enumerate(titles):
        axes[0, c].set_title(t, fontsize=10, fontweight="bold")

    for row_idx, r in enumerate(ds.regions):
        roi = r["roi"]
        lbl = ds.label(roi)
        bse_l = normalize(ds.image(roi, "bse_low"))[::2, ::2]
        se_l = normalize(ds.image(roi, "se_low"))[::2, ::2]
        bse_h = normalize(ds.image(roi, "bse_high"))[::2, ::2]

        def _overlay(base_img, mask_full, color=(1.0, 0.2, 0.8)):
            rgb = np.stack([base_img, base_img, base_img], axis=-1)
            m = mask_full[::2, ::2]
            rgb[m, 0] = 0.65 * rgb[m, 0] + 0.35 * color[0]
            rgb[m, 1] = 0.65 * rgb[m, 1] + 0.35 * color[1]
            rgb[m, 2] = 0.65 * rgb[m, 2] + 0.35 * color[2]
            return np.clip(rgb, 0, 1)

        axes[row_idx, 0].imshow(bse_l, cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 0].set_ylabel(
            f"{roi}\n({100*lbl.mean():.1f}%)", fontsize=8, rotation=0, ha="right", va="center"
        )
        axes[row_idx, 1].imshow(se_l, cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 2].imshow(_overlay(bse_h, lbl, (1.0, 0.0, 1.0)))

        o_row = next(x for x in otsu_rows_by_view["bse_low"] if x["roi"] == roi)
        axes[row_idx, 3].imshow(_overlay(bse_l, otsu_masks_bse_low[roi], (0.0, 0.9, 1.0)))
        axes[row_idx, 3].set_xlabel(
            f"err={o_row['error_pp']:.1f}pp | IoU={o_row['iou']:.2f}", fontsize=8
        )

        m_bse, e_bse, i_bse = pred_masks_store[(best_bb, True, ("bse_low",), roi)]
        axes[row_idx, 4].imshow(_overlay(bse_l, m_bse, (0.2, 1.0, 0.3)))
        axes[row_idx, 4].set_xlabel(f"err={e_bse:.1f}pp | IoU={i_bse:.2f}", fontsize=8)

        m_fus, e_fus, i_fus = pred_masks_store[(best_bb, True, ("bse_low", "se_low"), roi)]
        axes[row_idx, 5].imshow(_overlay(bse_l, m_fus, (1.0, 0.75, 0.1)))
        axes[row_idx, 5].set_xlabel(f"err={e_fus:.1f}pp | IoU={i_fus:.2f}", fontsize=8)

        for c in range(6):
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])

    fig.savefig(output_dir / "pred_comparison.png", dpi=135, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved outputs to {output_dir} in {time.perf_counter() - t0:.1f}s total.")
    return {"best_backbone": best_bb, "models": all_summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--output", type=Path, default=Path("results/block2"))
    p.add_argument("--tolerance-pp", type=float, default=5.0)
    args = p.parse_args()
    run_benchmark(args.data, args.output, args.tolerance_pp)


if __name__ == "__main__":
    main()
