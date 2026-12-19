"""Integrity checks for the fixed 10-geometry abTEM panel before scoring."""

import hashlib
import sys
from pathlib import Path

import numpy as np
from exchange import coords, image, inputs, points
from scipy.ndimage import map_coordinates

FIELDS = ["pitch_pm", "d12_pm", "d23_pm", "d34_pm", "d45_pm", "gap_pm"]
KINDS = np.array(["inplane"] + ["within"] * 4 + ["gap"])


def check(run):
    count = 10
    model = hashlib.sha256((run / "frozen.npz").read_bytes()).hexdigest()
    assert model == "66b98b48caeae575c6bc472a9e7d972c32e4ccd4163c271d4fb5f347bbe7715c"
    seen = set()
    clean = {}
    seeds = set()
    zero = {}
    for tag in ("thin", "counts"):
        folder = run / "simulation" / tag
        frames = inputs(folder)
        labels = points(folder / "labels.csv")
        assert (
            len(frames)
            == len(labels)
            == len(list((folder / "images").glob("*.tif")))
            == 15 * count
        )
        worst = 0.0
        signal = []
        for m in frames:
            seed = int(m["seed"])
            change, d = m["change"], int(m["delta_pm"])
            key = (seed, change, d)
            assert m["geometry_id"] == f"probe{seed}"
            assert float(m["pixel_A"]) == 0.099172 and m["phase"] == "beta"
            assert 0.2 <= float(m["blur_A"]) <= 0.6
            assert 0 <= float(m["translation_error"]) < 0.01
            worst = max(worst, float(m["translation_error"]))
            a = image(folder, m)
            np.testing.assert_allclose(np.percentile(a, [1, 99]), [0, 1], atol=1e-6)
            xy = coords(labels[m["image_id"]])
            assert len(xy) > 60
            ix = ((xy > 5) & (xy < 250)).all(axis=1)
            signal.append(map_coordinates(a, xy[ix, ::-1].T).mean() - a.mean())
            digest = hashlib.sha256(a).digest()
            values = np.array([float(m[k]) for k in FIELDS])
            if tag == "thin":
                assert int(m["noise_seed"]) == 0
                clean[key] = (values, xy)
                if d == 0:
                    assert zero.setdefault(seed, digest) == digest
                    if change != "gap":
                        continue
            else:
                ref, positions = clean[key]
                np.testing.assert_array_equal(xy, positions)
                np.testing.assert_array_equal(values, ref)
                noise = int(m["noise_seed"])
                assert noise and noise not in seeds
                seeds.add(noise)
                assert 1e4 <= float(m["dose_proxy"]) <= 1e5
            assert digest not in seen
            seen.add(digest)
        print(tag, "translation error max", worst, "min column contrast", min(signal))
        assert min(signal) > 0.1
    assert len(seen) == 28 * count and len(seeds) == 15 * count
    for s in range(720000, 720000 + count):
        reference = clean[s, "gap", 0][0]
        for kind in set(KINDS):
            for d in (0, -3, 3, -7, 7):
                diff = clean[s, kind, d][0] - reference
                np.testing.assert_allclose(
                    diff, (KINDS == kind) * d, atol=1e-10, rtol=0
                )
    print(
        f"Validated {13*count} clean fields, {2*count} repeated zero references and {15*count} independent exposures"
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
