"""Validate saved artifacts and describe lost reference pixels without running segmentation."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.morphology import skeletonize
from skimage.segmentation import find_boundaries

out = Path(sys.argv[1])
df = pd.read_csv(out / "metrics.csv")
assert len(df) == 180 and df.groupby(["dataset", "image"]).size().eq(6).all()


def read(name):
    return np.asarray(Image.open(folder / (name + ".png")))


rows = []
for (ds, key), group in df.groupby(["dataset", "image"]):
    folder = out / "maps" / ds / key
    ref = read("reference") > 0
    for m in "ABC":
        row = group[group.method == m].iloc[0]
        matched, false, missed, markers = [
            read(m + "_" + k) > 0 for k in ["matched", "false", "missed", "markers"]
        ]
        assert (
            matched.sum() + false.sum() == row.pred_pixels
            and markers.sum() == row.markers
        )
        assert not (missed & ~ref).any() and ref.sum() == row.ref_pixels
        assert np.isclose(matched.sum() / row.pred_pixels, row.precision)
        if ref.any():
            assert np.isclose(1 - missed.sum() / ref.sum(), row.recall)
        assert np.isclose((read(m + "_labels") > 0).mean(), row.coverage)
    lost = read("lost_d0_to_6") > 0
    edge = skeletonize(find_boundaries(read("d0_labels")))
    edge[:2] = edge[-2:] = False
    edge[:, :2] = edge[:, -2:] = False
    hit = ref & (ndi.distance_transform_edt(~edge) <= 2)
    assert np.array_equal(lost, hit & (read("C_missed") > 0))
    kept = hit & ~lost
    grad = sobel(ndi.gaussian_filter(read("input").astype(float), 1.5))

    def median(mask):
        return np.median(grad[mask]) if mask.any() else np.nan

    rows.append(
        dict(
            dataset=ds,
            image=key,
            lost_pixels=lost.sum(),
            kept_pixels=kept.sum(),
            lost_gradient=median(lost),
            kept_gradient=median(kept),
        )
    )
    record = folder / "metrics.json"
    obj = json.loads(record.read_text(), parse_constant=lambda _: None)
    if not ref.any():
        for row in obj["rows"]:
            if row["method"] == "C":
                row["lost_fraction"] = row["gained_fraction"] = None
    record.write_text(json.dumps(obj, allow_nan=False))
df.loc[df.ref_pixels == 0, ["lost_fraction", "gained_fraction"]] = np.nan
df.to_csv(out / "metrics.csv", index=False)


def summary(d, name):
    result = (
        d.drop(columns="image")
        .groupby(["dataset", "method"])
        .describe()
        .stack(level=0, future_stack=True)
    )
    result.index.names = ["dataset", "method", "metric"]
    result.to_csv(out / name)


summary(df, "summary.csv")
summary(df[df.ref_pixels > 0], "positive_summary.csv")
loss = pd.DataFrame(rows)
loss.to_csv(out / "loss_diagnostics.csv", index=False)
for ds, g in loss.dropna().groupby("dataset"):
    print(
        ds,
        len(g),
        sum(g.lost_gradient < g.kept_gradient),
        g.lost_gradient.median(),
        g.kept_gradient.median(),
    )
manifest = json.loads((out / "manifest.json").read_bytes())
manifest["audit_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
