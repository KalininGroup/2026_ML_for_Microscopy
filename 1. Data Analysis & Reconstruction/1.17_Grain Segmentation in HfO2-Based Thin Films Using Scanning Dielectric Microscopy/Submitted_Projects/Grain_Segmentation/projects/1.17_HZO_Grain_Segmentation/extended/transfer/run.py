"""Generate full-field candidate summaries in a fresh analysis copy."""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tif
from scipy.spatial import cKDTree

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    project = parser.parse_args().project.resolve()
    sys.path.insert(0, str(project))
    from sizes import describe
else:
    from .sizes import describe
from src.segmentation.boundary_pilot import MIN_AREA, _edges, _near
from src.segmentation.marker_pilot import CHANNELS, LOCAL_GRID, REFERENCE
from src.segmentation.marker_refinement import gradient_relief, watershed_with_markers

out = Path(__file__).resolve().parent
grid = {"legacy": REFERENCE, **LOCAL_GRID, "spacing_zero": (1.5, 0.20, 0.0)}
tables = out / "tables"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values, prefix):
    a, b, c = np.percentile(values, [25, 50, 75])
    return {
        prefix + "_" + key: val
        for key, val in zip(["q25", "median", "q75", "iqr"], [a, b, c, c - a])
    }


def calculate(image):
    trials = {}
    reliefs = {}
    for key, (sigma, h, d) in grid.items():
        if sigma not in reliefs:
            reliefs[sigma] = gradient_relief(image, sigma)
        trials[key] = watershed_with_markers(reliefs[sigma], depth=h, min_distance=d)
    labels, kept, raw = trials["combination"]
    edge = _edges(labels)
    votes = sum(_near(_edges(trials[k][0])).astype(int) for k in LOCAL_GRID)
    flags = ((votes > 0) & (votes < len(LOCAL_GRID))).astype("uint8")
    flags[np.bincount(labels.ravel())[labels] < MIN_AREA] |= 2
    if len(kept) < 2:
        flags |= 8
    measures = {}
    for k, (lab, pts, allpts) in trials.items():
        boundary = _edges(lab)
        assert np.all(lab > 0) and np.unique(lab).size == len(pts)
        measures[k] = (
            len(allpts),
            len(pts),
            (edge & boundary).sum() / (edge | boundary).sum(),
            describe(lab),
        )
    return (
        labels,
        kept,
        raw,
        edge,
        votes.astype("float32") / len(LOCAL_GRID),
        flags,
        trials["legacy"][0],
        trials["spacing_zero"][0],
        measures,
    )


def process(project, material, pos, channel, stem):
    folder = (
        project.parents[1]
        / "2026_SKKU_Hackathon"
        / "Hackathon"
        / material
        / f"Position {pos}"
        / "SDM"
    )
    (source,) = folder.glob(f"*_{channel}*Backward*.tiff")
    image = tif.imread(source)
    assert image.shape == (256, 256) and image.dtype == np.uint8
    sha = digest(source)
    key = f"{material}_P{pos}_{stem}"
    dest = out / "maps" / key
    dest.mkdir(parents=True, exist_ok=True)
    result = calculate(image)
    labels, points, raw, edge, freq, flags, legacy, zero, measures = result
    assert np.array_equal(edge, _edges(labels)) and np.all(labels > 0)
    assert set(measures) == set(grid)
    for name, data in dict(
        labels=labels,
        boundaries=edge.astype("uint8"),
        frequency=freq,
        uncertainty=flags,
        legacy=legacy,
        spacing_zero=zero,
    ).items():
        tif.imwrite(dest / (name + ".tif"), data)
    ids, areas = np.unique(labels, return_counts=True)
    border = np.isin(
        ids, np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    )
    diam = 2 * np.sqrt(areas / np.pi)
    assert len(ids) == len(points) == measures["combination"][1]
    assert len(raw) == measures["combination"][0]
    pd.DataFrame(
        dict(image=key, label=ids, area_px2=areas, diameter_px=diam, border=border)
    ).to_csv(dest / "regions.csv", index=False)
    marker_rows = []
    for group, xy in [("raw", raw), ("kept", points)]:
        nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
        marker_rows.append(
            pd.DataFrame(
                dict(
                    image=key, stage=group, row=xy[:, 0], column=xy[:, 1], nearest_px=nn
                )
            )
        )
    assert nn.min() >= 6
    pd.concat(marker_rows).to_csv(dest / "markers.csv", index=False)
    sensitivity = [
        dict(
            image=key,
            setting=k,
            sigma=s,
            depth=h,
            distance=d,
            raw=measures[k][0],
            regions=measures[k][1],
            iou=measures[k][2],
            **measures[k][3],
        )
        for k, (s, h, d) in grid.items()
    ]
    pd.DataFrame(sensitivity).to_csv(dest / "sensitivity.csv", index=False)
    local = [measures[k][2] for k in LOCAL_GRID if k != "combination"]
    row = dict(
        image=key,
        material=material,
        position=pos,
        channel=channel,
        source=source.name,
        sha256=sha,
        legacy_regions=measures["legacy"][1],
        raw_markers=len(raw),
        markers=len(points),
        regions=len(ids),
        removed_fraction=1 - len(points) / len(raw),
        border_fraction=border.mean(),
        uncertain_fraction=(flags != 0).mean(),
        small_fraction=(areas < MIN_AREA).mean(),
        interior_area_median=np.median(areas[~border]),
        iou_min=min(local),
        iou_median=np.median(local),
        iou_max=max(local),
        **stats(areas, "area_px2"),
        **stats(diam, "diameter_px"),
        **stats(nn, "nearest_px"),
    )
    for factor in ["distance", "sigma", "depth"]:
        pair = [measures[k] for k in LOCAL_GRID if factor in k]
        row[factor + "_span"] = abs(pair[0][1] - pair[1][1]) / len(ids)
        row[factor + "_iou"] = np.mean([x[2] for x in pair])
    (dest / "metrics.json").write_text(json.dumps(row, indent=2, default=float))
    print(key, flush=True)
    return row


if __name__ == "__main__":
    if (out / "maps").exists() or tables.exists():
        raise FileExistsError("Use a fresh analysis directory")
    tables.mkdir()
    manifest = dict(
        grid=grid,
        packages={
            k: version(k)
            for k in [
                "numpy",
                "scipy",
                "scikit-image",
                "pandas",
                "tifffile",
                "matplotlib",
            ]
        },
        min_area=MIN_AREA,
        modules={
            f.name: digest(f)
            for f in (project / "src/segmentation").glob("*.py")
            if f.stem
            in ["marker_pilot", "marker_refinement", "boundary_core", "boundary_pilot"]
        },
        runner_sha256=digest(Path(__file__)),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows = [
        process(project, m, p, c, s)
        for m in ["HZO", "HfO2", "ZrO2"]
        for p in [1, 2, 3]
        for c, s in CHANNELS.items()
    ]
    frame = pd.DataFrame(rows)
    assert len(frame) == 27
    frame.to_csv(tables / "images.csv", index=False)
    for name in ["markers", "regions", "sensitivity"]:
        pd.concat(
            [pd.read_csv(out / "maps" / k / (name + ".csv")) for k in frame.image]
        ).to_csv(tables / (name + ".csv"), index=False)
