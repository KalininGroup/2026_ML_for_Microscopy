"""Rebuild potential observations from raw images with frozen local encoders.

This is the offline experiment preparation step. It deliberately computes even
unrequested views for counterfactuals. The replay controller pays for each view
before it can read the corresponding arrays.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from .dataset import (
    LONG,
    QUICK,
    SE,
    SIZE,
    crop,
    data_file,
    fields,
    locations,
    pixel_hash,
    scan_id,
    site_key,
)
from .files import check, new_folder, sha, write_csv, write_json
from .models import dinov2, dinov3
from .readouts import TOL, envelope, metrics


def frames(raw, region):
    """Read only the three views used by the experiment."""
    result = {}
    for view in (QUICK, LONG, SE):
        with Image.open(raw / "Images" / f"{scan_id(region, view)}.png") as image:
            frame = np.asarray(image.convert("L"))
        check(list(frame.shape) == region["original_hw"], "Wrong raw geometry")
        result[view] = frame
    return result


def view_crops(images, site):
    result = {}
    for view, image in images.items():
        pixels = crop(image, site).copy()
        check(
            pixel_hash(pixels) == site[view], f"Wrong {view} pixels at {site_key(site)}"
        )
        result[view] = pixels
    return result


def training_label(raw, region):
    """Confirm registration on every view before sampling the central donor crop."""
    binary = None
    for view in region["views"]:
        path = raw / "Masks" / f"{scan_id(region, view)}_Mask.png"
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        current = np.all(rgb == np.array([255, 0, 255], dtype=np.uint8), axis=2)
        check(list(current.shape) == region["original_hw"], "Wrong mask dimensions")
        check(
            binary is None or np.array_equal(binary, current),
            "Carbide layers differ between views",
        )
        binary = current
    with np.load(
        data_file(f"targets/{scan_id(region)}.npz"), allow_pickle=False
    ) as archive:
        check(
            np.array_equal(archive["layer"], np.packbits(binary)),
            "Reference layer mismatch",
        )
    y, x, _, _ = region["crop_yxhw"]
    return binary[y : y + SIZE, x : x + SIZE].copy()


def fit_folds(raw, regions, small_encoder, large_encoder, output):
    """Cache per-image frozen features. Fit all supervised state within each fold."""
    small_features, large_features, labels = {}, {}, {}
    for region in regions:
        name = region["roi"]
        print("Extracting training features", name, flush=True)
        centre = next(p for p in locations(region) if p["panel"] == "centre")
        images = view_crops(frames(raw, region), centre)
        small_features[name] = small_encoder(images[QUICK])
        for view in (QUICK, LONG):
            large_features[name, view] = large_encoder(images[view])
        labels[name] = training_label(raw, region)
    draws = dinov3.positions(regions, seed=17)
    probes, heads, validation, metadata = {}, {}, [], []
    head_dir = output / "heads"
    head_dir.mkdir()
    for held in sorted({r["specimen"] for r in regions}):
        donors = [r for r in regions if r["specimen"] != held]
        with threadpool_limits(limits=1, user_api="blas"):
            probes[held] = dinov2.train(donors, held, small_features, labels)
        for view in (QUICK, LONG):
            pair, info, results = dinov3.train_fold(
                donors, held, view, draws, labels, large_features, head_dir
            )
            heads[held, view] = pair
            metadata.append(info)
            validation.extend(results)
            print(
                f"Held {held}, {view}, selected C = {info['selected_C']:.6g}",
                flush=True,
            )
    write_csv(output / "validation.csv", validation)
    write_json(head_dir / "heads.json", metadata)
    return probes, heads


def score_grids(images, held, small_encoder, large_encoder, probes, heads):
    """Generate the two quick readings, optional filtered logits and alternative views."""
    grids = {}
    with threadpool_limits(limits=1, user_api="blas"):
        probe = probes[held]
        grids["small_prob"], grids["small_knn"] = probe(small_encoder(images[QUICK]))
        grids["se_soft"] = probe(small_encoder(images[SE]), neighbors=False)
    for view, tag in ((QUICK, "quick"), (LONG, "long")):
        embedding = large_encoder(images[view])
        original, fixed = heads[held, view]
        grids[tag + "_original"] = dinov3.grid(original, embedding)
        grids[tag + "_fixed"] = dinov3.grid(fixed, embedding)
    first = envelope(metrics(grids["quick_fixed"]), include_hard=False)
    if first["unresolved"] or first["radius_pp"] > TOL:
        for sigma in (1, 2):
            embedding = large_encoder(dinov3.smooth(images[QUICK], sigma))
            for view, suffix in ((QUICK, "q"), (LONG, "h")):
                grids[f"quick_g{sigma}{suffix}"] = dinov3.grid(
                    heads[held, view][1], embedding
                )
    for tag in ("quick", "long"):
        if np.array_equal(grids[tag + "_fixed"], grids[tag + "_original"]):
            del grids[tag + "_fixed"]
    return grids


def rebuild(raw, v2, v3, output, device, full):
    output = new_folder(output)
    regions = fields()
    print("Loading the local checkpoints and fitting donor probes", flush=True)
    small_encoder = dinov2.descriptor(v2)
    large_encoder = dinov3.Encoder(v3, device)
    probes, heads = fit_folds(raw, regions, small_encoder, large_encoder, output)
    manifest = {
        "device": device,
        "full": full,
        "models": sha(data_file("models.json")),
        "locations": sha(data_file("locations.csv")),
        "files": {},
    }
    for region in regions:
        images = frames(raw, region)
        arrays = {}
        for index, site in enumerate(locations(region)):
            if not full and site["panel"] != "centre":
                continue
            if full and index % 10 == 0:
                print(f"{region['roi']} · position {index + 1}/49", flush=True)
            grids = score_grids(
                view_crops(images, site),
                region["specimen"],
                small_encoder,
                large_encoder,
                probes,
                heads,
            )
            for name, grid in grids.items():
                arrays[f"{site_key(site)}_{name}"] = grid
        path = output / f"{scan_id(region)}.npz"
        np.savez_compressed(path, **arrays)
        manifest["files"][path.name] = sha(path)
        print("Encoded", region["roi"], flush=True)
    write_json(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, required=True, help="Starter data/raw folder"
    )
    parser.add_argument(
        "--dinov2",
        type=Path,
        required=True,
        help="Directory with config.json and model.safetensors",
    )
    parser.add_argument(
        "--dinov3", type=Path, required=True, help="DINOv3 model.safetensors file"
    )
    parser.add_argument("--output", type=Path, required=True, help="New map directory")
    parser.add_argument(
        "--device", choices=("cpu", "mps", "cuda"), default="cpu", help="DINOv3 device"
    )
    parser.add_argument("--full", action="store_true", help="Encode all 588 positions")
    args = parser.parse_args()
    rebuild(args.raw, args.dinov2, args.dinov3, args.output, args.device, args.full)


if __name__ == "__main__":
    main()
