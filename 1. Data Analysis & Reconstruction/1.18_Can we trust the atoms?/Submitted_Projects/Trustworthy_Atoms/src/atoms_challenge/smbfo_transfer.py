"""Audit a frozen detector on published Sm-BFO HAADF-STEM and fitted coordinates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .baseline import predict
from .data import save_dataset
from .failure_audit import CANDIDATES
from .metrics import localization_metrics, pooled
from .run import write_csv
from .wei_confidence import FEATURE_NAMES, error_at_threshold, frame_features, ranking_results, score

SOURCE = "https://doi.org/10.5281/zenodo.4555979"
CHECKSUMS = {
    "Sm_0_1": ("e61dbb466667fb2a4175c56f1d913e99", "ead43153ad4e239f39debc754d667ab7"),
    "Sm_20_0": ("9266c03ba7dd9234f82bd6384d90ce4d", "f44529774fcd72ddbddaf7a41740e1ef"),
}
CROP_SIZE = 256
BORDER = 4


def verified_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != expected:
            raise ValueError(f"{path.name} differs from the published Zenodo checksum.")
    return path


def unique_columns(index, xy):
    ids = np.asarray(index).ravel()
    xy = np.asarray(xy).reshape(2, -1).T
    if len(ids) != len(xy) or not np.isfinite(ids).all() or not np.isfinite(xy).all():
        raise ValueError("Invalid published column annotations.")
    _, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    if not np.allclose(xy, xy[first][inverse], rtol=0, atol=1e-6):
        raise ValueError("Repeated atom IDs have conflicting coordinates.")
    return xy[first]


def crop_origins(shape, xy):
    width_height = np.array(shape[::-1])
    low, high = xy.min(axis=0), xy.max(axis=0)
    for i, x in enumerate((.35, .65)):
        for j, y in enumerate((.35, .65)):
            center = low + np.array([x, y]) * (high - low)
            origin = np.clip(np.round(center).astype(int) - CROP_SIZE // 2, 0, width_height - CROP_SIZE)
            yield f"{i}-{j}", tuple(origin)


def central(xy):
    xy = np.asarray(xy).reshape(-1, 2)
    return xy[((xy >= BORDER) & (xy < CROP_SIZE - BORDER)).all(axis=1)]


def reference_alignment(image, xy):
    """Audit the documented coordinate convention without using detector output."""
    sampled = xy[::5]
    sampled = sampled[((sampled >= 5) & (sampled < np.array(image.shape[::-1]) - 5)).all(axis=1)]
    x, y = sampled.T
    center = map_coordinates(image, (y, x), order=1)
    nearby = np.mean([
        map_coordinates(image, (y + dy, x + dx), order=1)
        for dx, dy in ((4, 0), (-4, 0), (0, 4), (0, -4))
    ], axis=0)
    return len(center), float(np.mean(center > nearby)) if len(center) else 0.


def read_source(directory, field, checksums=CHECKSUMS):
    import h5py

    root = Path(directory)
    raw = verified_file(root / f"{field}_HAADF.h5", checksums[field][0])
    labels = verified_file(root / f"{field}_UCParameterization.h5", checksums[field][1])
    with h5py.File(raw) as stream:
        image = np.asarray(stream["MainImage"]).T
        pixel_scale = np.asarray(stream["Scale"]).ravel()
        units_m = np.asarray(stream["Units(m)"]).item()
    pixel_nm = pixel_scale * units_m * 1e9
    if not np.isfinite(pixel_nm).all() or not np.all(pixel_nm > 0) or not np.allclose(
        pixel_nm[0], pixel_nm[1], rtol=.01, atol=0
    ):
        raise ValueError(f"Unexpected pixel calibration for {field}: {pixel_nm}")
    with h5py.File(labels) as stream:
        # The source arrays come from MATLAB. HDF5 matrix axes appear in
        # reverse order, and published image coordinates start at one.
        xy = unique_columns(stream["atmindex"][()], stream["xy_atms"][()]) - 1
    if np.any(xy < 0) or np.any(xy >= np.array(image.shape[::-1])):
        raise ValueError(f"Coordinates outside the transposed image for {field}.")
    return image, xy, float(pixel_nm.mean())


def run(directory, artifact_path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    artifact = json.loads(Path(artifact_path).read_text())
    if artifact["detector"] != list(CANDIDATES["previous"]):
        raise ValueError("Frozen detector settings differ from the inference implementation.")
    threshold = artifact["research_comparison_threshold"]
    rows, prepared, alignment, all_features = [], [], [], []
    for field in CHECKSUMS:
        image, xy, pixel_nm = read_source(directory, field)
        sampled, fraction = reference_alignment(image, xy)
        alignment.append({"acquisition": field, "sampled_columns": sampled, "brighter_than_neighborhood": fraction})
        if fraction < .8:
            raise ValueError(f"Published reference alignment could not be verified for {field}.")
        for key, (x, y) in crop_origins(image.shape, xy):
            view = image[y:y+CROP_SIZE, x:x+CROP_SIZE].copy()
            labels = xy - [x, y]
            inside = ((labels >= 0) & (labels < CROP_SIZE)).all(axis=1)
            truth = labels[inside]
            if len(central(truth)) < 30:
                raise ValueError(f"Too few annotated sites in prespecified crop {field}-{key}.")
            image_id = f"{field.replace('_', '-')}-{key}"
            prepared.append({
                "image_id": image_id, "image": view, "xy": truth, "group_id": field.replace("_", "-"),
                "split": "test", "domain": "experimental", "noise_level": "original",
                "pixel_size_nm": pixel_nm, "source": SOURCE,
            })
            predicted, features = frame_features(view, pixel_nm)
            all_features.append(features)
            confidence = score(features, artifact["model"]) if len(predicted) else 0.
            for name, points in (
                ("frozen_wei", predicted),
                ("gaussian", predict(view, sigma=1.0)["xy"]),
            ):
                rows.append({
                    "image_id": image_id, "acquisition": field, "origin_x": x, "origin_y": y,
                    "pixel_size_nm": pixel_nm, "method": name,
                    "score": confidence if name == "frozen_wei" else None,
                    **localization_metrics(central(points), central(truth), pixel_size_nm=pixel_nm),
                })
    if not (out / "prepared" / "manifest.csv").exists():
        save_dataset(prepared, out / "prepared", {
            "dataset": "Sm-BFO prespecified crops", "source": SOURCE, "license": "CC-BY-4.0",
            "crop_size_px": CROP_SIZE, "excluded_crop_border_px": BORDER,
            "reference": "Published fitted xy_atms grouped by atmindex.",
        })
    write_csv(out / "frames.csv", rows)
    write_csv(out / "alignment.csv", alignment)
    evaluated = [row for row in rows if row["method"] == "frozen_wei"]
    write_csv(out / "detection.csv", [
        {"method": method, "acquisition": field, **pooled([
            row for row in rows if row["method"] == method
            and (field == "all" or row["acquisition"] == field)
        ])}
        for method in ("frozen_wei", "gaussian") for field in ("all", *CHECKSUMS)
    ])
    write_csv(out / "threshold.csv", [error_at_threshold(evaluated, threshold)])
    write_csv(out / "rank.csv", ranking_results(evaluated))
    model = artifact["model"]
    standardized = (np.asarray(all_features) - model["mean"]) / model["scale"]
    mean_features = standardized.mean(axis=0)
    write_csv(out / "score-diagnostic.csv", [
        {"feature": name, "mean_standardized_feature": mean, "mean_logit_contribution": contribution}
        for name, mean, contribution in zip(
            FEATURE_NAMES, mean_features, mean_features * np.asarray(model["beta"][1:]), strict=True
        )
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.source_dir, args.artifact, args.out)
