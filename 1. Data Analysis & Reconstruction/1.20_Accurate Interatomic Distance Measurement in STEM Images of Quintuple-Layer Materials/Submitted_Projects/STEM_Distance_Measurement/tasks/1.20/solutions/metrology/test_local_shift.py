"""Reconstruct the moved pair from truth differences, without the target IDs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def check(root):
    folder = root / "simulation/local"
    pred = root / "unet/local"
    files = {
        "Atomap": root / "atomap/local.csv",
        "Atomap_local": pred / "atomap/local.csv",
        "Atomap_fit": pred / "atomap/adaptive.csv",
    }
    for stage in ("peak", "centroid", "periodic", "local", "adaptive"):
        files["v0_37_" + stage] = pred / "v0_37" / f"{stage}.csv"
    labels = pd.read_csv(folder / "labels.csv").set_index("atom_id")
    reference = {iid: frame for iid, frame in labels.groupby("image_id")}
    xy = ["x_px", "y_px"]
    positions = {
        method: {
            iid: group[xy].to_numpy()
            for iid, group in pd.read_csv(path).groupby("image_id")
        }
        for method, path in files.items()
    }
    keys = ["condition", "seed", "delta_pm", "method"]
    actual = pd.read_csv(root / "results/local/targeted.csv").set_index(keys)
    assert len(reference) == 72 and len(actual) == 384 and actual.index.is_unique
    errors = []
    for iid, frame in reference.items():
        name, condition, sign = iid.split("_")
        d = int(sign)
        if not d:
            continue
        base = f"{name}_{condition}_0"
        original = reference[base].loc[frame.index]
        diff = (frame[xy] - original[xy]).to_numpy() * 9.9172
        (moved,) = np.where(np.linalg.norm(diff, axis=1) > 1e-8)[0]
        assert original.layer.iloc[moved] == "L5"
        normal = -diff[moved] / d
        np.testing.assert_allclose(np.linalg.norm(normal), 1, atol=1e-10, rtol=0)
        first = original[xy].iloc[moved].to_numpy()
        candidates = original[original.layer == "L1"][xy]
        other = np.linalg.norm(candidates - first, axis=1).argmin()
        ids = [frame.index[moved], candidates.index[other]]
        for method, groups in positions.items():
            lengths = []
            for key, truth in ((base, original), (iid, frame)):
                arr = groups[key]
                dist, idx = cKDTree(arr).query(truth.loc[ids, xy].to_numpy(), k=2)
                assert np.all(dist[:, 0] * 9.9172 <= 50) and np.all(
                    dist[:, 1] * 9.9172 > 50
                )
                left, right = arr[idx[:, 0]]
                lengths.append((right - left) @ normal * 9.9172)
            row = actual.loc[(condition, int(name[5:]), d, method)]
            errors.append(abs(lengths[1] - lengths[0] - row.measured_pm))
    assert len(errors) == len(actual) and max(errors) < 1e-8
    print(
        len(errors),
        "independently reconstructed responses, largest error pm",
        max(errors),
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
