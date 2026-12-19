"""Put the medium-mag tomogram and every high-mag tomogram into the low-mag frame.

High -> low is the product of the two fitted transforms, M_h->l = M_m->l @ M_h->m.
The low-mag volume (982 x 1004 x 1004) is far larger than the region the medium tomogram
covers, so the volumes are written on a crop of it around the medium footprint (its
origin, in A, is set in the MRC headers, and transforms_low_frame.json gives every
matrix in the full low-mag frame as well as in the crop).

Writes into <out>:
  low_crop.mrc                    the low-mag volume, cropped
  medium_in_low_frame.mrc         medium tomogram resampled onto the low grid (crop frame)
  high_in_low_frame/<name>.mrc    each high-mag tomogram on the low grid (crop frame)
  low_in_medium_frame.mrc         low-mag volume on the medium grid (open next to the medium tomogram)
  mosaic_crop.mrc, mosaic_labels.mrc   low crop with the medium pasted in, then the high-mag
                                  tomograms on top (labels: 1 = medium, 2.. = high, see json)
  mosaic_preview.png, transforms_low_frame.json

    python scripts/chain_to_low.py --low low.mrc --medium medium.mrc --high "data/high_isonet/*.mrc" \
        --m2l results/free_medium_to_low/results.json --h2m results/joint_final_isonet/results.json \
        --out results/low_frame
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from hackathon_alignment.align import voxel_size_zyx
from hackathon_alignment.export import (
    Mosaic,
    footprint_box,
    high_in_low_frame,
    low_in_high_frame,
    physical_transform,
    write_mrc,
)
from hackathon_alignment.utils import get_mrc_stack


def shift(start: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = -np.asarray(start, float)
    return T


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True)
    p.add_argument("--medium", required=True)
    p.add_argument("--high", required=True, nargs="+")
    p.add_argument("--m2l", required=True, help="results.json of the medium -> low fit")
    p.add_argument("--h2m", required=True, help="results.json of the high -> medium joint fit")
    p.add_argument("--margin", type=int, default=24, help="low-mag voxels of context around the medium footprint")
    p.add_argument("--out", required=True)
    p.add_argument("--preview-only", action="store_true", help="re-render mosaic_preview.png from an existing <out>")
    args = p.parse_args()
    if args.preview_only:
        from hackathon_alignment.utils import get_mrc_stack as g

        out = Path(args.out)
        meta = json.loads((out / "transforms_low_frame.json").read_text())
        preview(np.asarray(g(out / "low_crop.mrc"), np.float32), np.asarray(g(out / "mosaic_crop.mrc"), np.float32),
                np.asarray(g(out / "mosaic_labels.mrc")), meta, np.asarray(meta["crop_start_low_zyx"]),
                out / "mosaic_preview.png")
        return

    out = Path(args.out)
    (out / "high_in_low_frame").mkdir(parents=True, exist_ok=True)
    m2l = json.loads(Path(args.m2l).read_text())
    h2m = json.loads(Path(args.h2m).read_text())
    M_ml = np.asarray(next(iter(m2l.values()))["matrix"], float)

    lowmm = get_mrc_stack(args.low)  # memory-mapped or loaded by the starter helper
    v_low, v_med = voxel_size_zyx(args.low), voxel_size_zyx(args.medium)
    medium = np.asarray(get_mrc_stack(args.medium), np.float32)
    lo, hi = footprint_box(M_ml, medium.shape, lowmm.shape)
    start = np.maximum(lo - args.margin, 0)
    stop = np.minimum(hi + args.margin, np.asarray(lowmm.shape))
    low = np.asarray(lowmm[start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]], np.float32)
    del lowmm
    origin_A_xyz = (start * v_low)[::-1]
    write_mrc(out / "low_crop.mrc", low, v_low, origin_A_xyz)
    S = shift(start)
    print(f"low crop start {start.tolist()} shape {list(low.shape)}", flush=True)

    meta = {"low_path": args.low, "low_voxel_A_zyx": v_low.tolist(), "crop_start_low_zyx": start.tolist(),
            "crop_shape": list(low.shape), "note": "voxel_zyx_*_to_low: full low-mag frame; *_crop: crop frame",
            "tomograms": {}}

    # medium: low on the medium grid, medium on the low grid
    write_mrc(out / "low_in_medium_frame.mrc", low_in_high_frame(low, medium.shape, S @ M_ml), v_med)
    crop, cstart = high_in_low_frame(medium, S @ M_ml, low.shape)
    write_mrc(out / "medium_in_low_frame.mrc", np.nan_to_num(crop, nan=float(np.nanmean(crop))), v_low,
              ((start + cstart) * v_low)[::-1])
    stage1 = Mosaic(low)
    stage1.add(crop, cstart, 1)
    meta["tomograms"][Path(args.medium).stem] = {
        "label": 1, "kind": "medium", "voxel_zyx_to_low": M_ml.tolist(), "voxel_zyx_to_low_crop": (S @ M_ml).tolist(),
        **physical_transform(M_ml, v_med, v_low),
        "footprint_start_low_zyx": (start + cstart).tolist(), "footprint_shape_low_zyx": list(crop.shape)}
    base = stage1.result()

    # high-mag: chained transforms, pasted over the medium
    stage2 = Mosaic(base)
    highs = sorted({f for pat in args.high for f in (glob.glob(pat) or [pat])})
    for i, hp in enumerate(highs, start=2):
        name = Path(hp).stem
        if name not in h2m:
            print(f"skip {name}: not in {args.h2m}")
            continue
        r = h2m[name]
        M_hl = M_ml @ np.asarray(r["matrix"], float)
        high = np.asarray(get_mrc_stack(hp), np.float32)
        v_high = voxel_size_zyx(hp)
        hcrop, hstart = high_in_low_frame(high, S @ M_hl, low.shape)
        write_mrc(out / "high_in_low_frame" / f"{name}.mrc", np.nan_to_num(hcrop, nan=float(np.nanmean(hcrop))),
                  v_low, ((start + hstart) * v_low)[::-1])
        rel = r.get("reliability", "n/a")
        if rel != "unreliable":
            stage2.add(hcrop, hstart, i)
        meta["tomograms"][name] = {
            "label": i, "kind": "high", "reliability": rel, "in_mosaic": rel != "unreliable",
            "voxel_zyx_to_low": M_hl.tolist(), "voxel_zyx_to_low_crop": (S @ M_hl).tolist(),
            **physical_transform(M_hl, v_high, v_low),
            "footprint_start_low_zyx": (start + hstart).tolist(), "footprint_shape_low_zyx": list(hcrop.shape)}
        print(f"{i:2d} {name}: footprint start {(start + hstart).tolist()} shape {list(hcrop.shape)} [{rel}]", flush=True)

    mosaic = stage2.result()
    labels = np.where(stage2.labels > 0, stage2.labels, stage1.labels)
    write_mrc(out / "mosaic_crop.mrc", mosaic, v_low, origin_A_xyz)
    write_mrc(out / "mosaic_labels.mrc", labels, v_low, origin_A_xyz)
    (out / "transforms_low_frame.json").write_text(json.dumps(meta, indent=2))
    preview(low, mosaic, labels, meta, start, out / "mosaic_preview.png")
    print("wrote", out)


def preview(low, mosaic, labels, meta, start, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    from scipy.ndimage import map_coordinates

    med = next(t for t in meta["tomograms"].values() if t["kind"] == "medium")
    # the medium tomogram is tilted in the low frame, so sample along its specimen plane
    # (medium z = 20, the middle of its specimen layer) rather than a flat low-mag slab
    Mc = np.asarray(med["voxel_zyx_to_low_crop"])
    gy, gx = np.meshgrid(np.linspace(0, 1121, 12), np.linspace(0, 1121, 12), indexing="ij")
    pts = np.c_[np.full(gy.size, 20.0), gy.ravel(), gx.ravel(), np.ones(gy.size)] @ Mc.T
    coef, *_ = np.linalg.lstsq(np.c_[pts[:, 1], pts[:, 2], np.ones(len(pts))], pts[:, 0], rcond=None)
    yy, xx = np.indices(low.shape[1:], dtype=float)
    zplane = coef[0] * yy + coef[1] * xx + coef[2]

    def plane_mean(vol):
        return np.mean([map_coordinates(vol, [zplane + dz, yy, xx], order=1, mode="nearest") for dz in range(-5, 6)], 0)

    def show(ax, vol, title):
        img = plane_mean(vol)
        img = img - gaussian_filter(img, 30)
        lo, hi = np.percentile(img, [1, 99])
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_axis_off()

    fig, axs = plt.subplots(1, 3, figsize=(16.5, 5.9), dpi=110)
    show(axs[0], low, "Low mag alone (140 Å voxels, crop)")
    show(axs[1], mosaic, "Medium mag pasted in, then high mag on top")
    show(axs[2], mosaic, "Footprints: medium (blue), high (green / amber)")
    for t in meta["tomograms"].values():  # every footprint, projected through the whole depth
        if t["kind"] == "medium" or t["in_mosaic"]:
            lab = (labels == t["label"]).any(0) if t["kind"] == "high" else (labels > 0).any(0)
            col = "#257DE0" if t["kind"] == "medium" else ("#0AAC23" if t["reliability"] == "reliable" else "#FBB315")
            axs[2].contour(lab, levels=[0.5], colors=col, linewidths=1.4 if t["kind"] == "medium" else 1.0)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.03)
    fig.savefig(path)


if __name__ == "__main__":
    main()
