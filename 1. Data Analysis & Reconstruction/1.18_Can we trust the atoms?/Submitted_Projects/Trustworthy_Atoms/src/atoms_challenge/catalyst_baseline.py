"""Frozen ParticleLocSeg readouts on the catalyst authors' manual atom coordinates."""

import argparse
import csv
from hashlib import md5
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .baseline import predict
from .data import validate_xy
from .metrics import localization_metrics, pooled
from .run import write_csv
from .stability import refine_detections


def run(archive, output):
    with open(archive, "rb") as stream:
        checksum = md5()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != "2a48febd661f82e7da3b6b801eb60203":
        raise ValueError("Unexpected catalyst archive checksum")

    records = []
    with ZipFile(archive) as source:
        for path in sorted(source.namelist()):
            if not (path.startswith("02_Ground_truth/Manual_labels/") and path.endswith(".csv")):
                continue
            identity = Path(path).stem
            with Image.open(io.BytesIO(source.read(f"01_Micrographs/{identity}.tif"))) as tif:
                image = np.asarray(tif)
            with io.TextIOWrapper(source.open(path), encoding="utf-8-sig", newline="") as stream:
                reference = validate_xy([[float(row["X"]), float(row["Y"])]
                                         for row in csv.DictReader(stream)], image.shape)
            raw = predict(image)
            gaussian = predict(image, sigma=1.0)
            refined, _, _ = refine_detections(raw, gaussian)
            for name, points in (("raw", raw["xy"]), ("gaussian", gaussian["xy"]), ("raw_refined", refined)):
                records.append({"image_id": identity, "method": name,
                                **localization_metrics(points, reference, tolerance=2.0)})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "frames.csv", records)
    write_csv(output / "summary.csv", [
        {"method": method, **pooled([row for row in records if row["method"] == method])}
        for method in ("raw", "gaussian", "raw_refined")
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.archive, args.out)


if __name__ == "__main__":
    main()
