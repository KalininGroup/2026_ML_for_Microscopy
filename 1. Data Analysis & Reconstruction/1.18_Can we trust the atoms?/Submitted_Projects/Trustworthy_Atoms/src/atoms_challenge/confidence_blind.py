"""Audit a frozen review threshold on new fitted and model-annotated STEM data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from scipy.ndimage import center_of_mass, label

from .baseline import predict
from .confidence_transfer import bounded_score
from .failure_audit import CANDIDATES
from .metrics import localization_metrics, pooled
from .run import write_csv
from .smbfo_transfer import CROP_SIZE, central, read_source, reference_alignment
from .wei_confidence import error_at_threshold, frame_features, ranking_results, score

NEW_BFO = {
    "Sm_7_2": ("37fc0ed8c4371b4f67814a72c4f6804f", "d50efb0d85314d3e6b9ecdc0a8d445de"),
    "Sm_13_0": ("424870e58fab210a78c49765145fcc77", "ff97f9e8cb373f7634fa706e9869b79d"),
}
GRAPHENE_FRAMES = (0, 7, 14, 21, 28, 35, 42, 49)
GRAPHENE_ARCHIVE = "https://zenodo.org/records/4279127/files/STEM_graphene_chemtransform.npz"
GRAPHENE_CHECKSUMS = Path("results/confidence-v3-graphene-source.sha256")


def fetch_graphene(directory):
    """Fetch the selected slices of the immutable, uncompressed NPZ archive."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    expected = dict(line.split()[::-1] for line in GRAPHENE_CHECKSUMS.read_text().splitlines())
    for frame in GRAPHENE_FRAMES:
        for kind, offset, channels in (("image", 194, 1), ("labels", 52429187, 3)):
            size = 512 * 512 * 4 * channels
            first = offset + frame * size
            last = first + size - 1
            path = root / f"{frame:02d}-{kind}.f32"
            if path.exists() and sha256(path.read_bytes()).hexdigest() == expected[path.name]:
                continue
            request = Request(f"{GRAPHENE_ARCHIVE}?download=1&from_byte={first}",
                              headers={"Range": f"bytes={first}-{last}"})
            with urlopen(request, timeout=60) as response:
                if response.headers.get("Content-Range") != f"bytes {first}-{last}/209715732":
                    raise ValueError(f"Unexpected byte range for {path.name}.")
                data = response.read(size + 1)
            if len(data) != size or sha256(data).hexdigest() != expected[path.name]:
                raise ValueError(f"Checksum mismatch for {path.name}.")
            path.write_bytes(data)



def mask_centroids(probabilities):
    """Match the published use of connected foreground cluster centroids."""
    if not np.isfinite(probabilities).all() or not np.allclose(
        probabilities.sum(axis=-1), 1.0, atol=1e-4
    ):
        raise ValueError("Invalid published class probabilities.")
    classes = probabilities.argmax(axis=-1)
    points = []
    for species in (0, 1):
        components, count = label(classes == species)
        centers = center_of_mass(classes == species, components, range(1, count + 1))
        points.extend((x, y) for y, x in centers)
    return np.asarray(points, dtype=float).reshape(-1, 2)


def views_bfo(directory, checksums=NEW_BFO, grid=(.18, .39, .61, .82)):
    for field in checksums:
        image, xy, pixel_nm = read_source(directory, field, checksums)
        if reference_alignment(image, xy)[1] < .8:
            raise ValueError(f"Unverified reference alignment for {field}.")
        low, high = xy.min(axis=0), xy.max(axis=0)
        for i, u in enumerate(grid):
            for j, v in enumerate(grid):
                center = low + np.array([u, v]) * (high - low)
                x, y = np.clip(np.round(center).astype(int) - CROP_SIZE // 2, 0,
                               np.array(image.shape[::-1]) - CROP_SIZE)
                view = image[y:y+CROP_SIZE, x:x+CROP_SIZE].copy()
                truth = central(xy - [x, y])
                if len(truth) < 30:
                    raise ValueError(f"Insufficient reference coverage in {field}-{i}-{j}.")
                yield f"{field}-{i}-{j}", field, view, truth, pixel_nm


def views_graphene(directory):
    root = Path(directory)
    # The paper reports a 16 nm field of view on a 512 × 512 grid.
    pixel_nm = 16 / 512
    for frame in GRAPHENE_FRAMES:
        image = np.fromfile(root / f"{frame:02d}-image.f32", "<f4").reshape(512, 512)
        maps = np.fromfile(root / f"{frame:02d}-labels.f32", "<f4").reshape(512, 512, 3)
        xy = mask_centroids(maps)
        for x in (0, 256):
            for y in (0, 256):
                view = image[y:y+CROP_SIZE, x:x+CROP_SIZE]
                yield f"graphene-{frame:02d}-{x}-{y}", "one_graphene_movie", view, central(xy - [x, y]), pixel_nm


def run(views, artifact, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if artifact["detector"] != list(CANDIDATES["previous"]):
        raise ValueError("Frozen detector configuration differs from the evaluator.")
    threshold = artifact["comparison_threshold"]
    previous = artifact["previous"]
    rows = []
    for identity, group, image, truth, pixel_nm in views:
        xy, features = frame_features(image, pixel_nm)
        points = central(xy)
        confidence = bounded_score(features, artifact["model"], artifact["clip"]) if len(points) else 0.
        previous_score = score(features, previous["model"]) if len(points) else 0.
        for method, points, metric_score in (
            ("frozen_wei", points, confidence),
            ("gaussian", central(predict(image, sigma=1.)["xy"]), None),
        ):
            rows.append({
                "image_id": identity, "group_id": group, "method": method,
                "score": metric_score, "previous_score": previous_score if metric_score is not None else None,
                **localization_metrics(points, truth, pixel_size_nm=pixel_nm),
            })
    frozen = [row for row in rows if row["method"] == "frozen_wei"]
    write_csv(out / "frames.csv", rows)
    write_csv(out / "detection.csv", [
        {"method": method, **pooled([row for row in rows if row["method"] == method]),
         "failed_views": sum(row["f1"] < .8 for row in rows if row["method"] == method)}
        for method in ("frozen_wei", "gaussian")
    ])
    comparisons = []
    for name in ("adapted", "previous"):
        is_previous = name == "previous"
        cutoff = previous["threshold"] if is_previous else threshold
        evaluated = [{**row, "score": row["previous_score"]} for row in frozen] if is_previous else frozen
        for group in ("all", *sorted({row["group_id"] for row in evaluated})):
            subset = evaluated if group == "all" else [row for row in evaluated if row["group_id"] == group]
            counts = error_at_threshold(subset, cutoff)
            counts["successful_rejected"] = sum(row["f1"] >= .8 and row["score"] < cutoff for row in subset)
            counts["failed_rejected"] = sum(row["f1"] < .8 and row["score"] < cutoff for row in subset)
            comparisons.append({"policy": name, "group_id": group, **counts})
    write_csv(out / "threshold.csv", comparisons)
    write_csv(out / "ranking.csv", ranking_results(frozen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("smbfo", "graphene"), required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fetch-graphene", action="store_true")
    args = parser.parse_args()
    if args.fetch_graphene:
        if args.format != "graphene":
            parser.error("--fetch-graphene requires --format graphene")
        fetch_graphene(args.source_dir)
    artifact = json.loads(Path(args.artifact).read_text())
    source = views_bfo if args.format == "smbfo" else views_graphene
    run(source(args.source_dir), artifact, args.out)
