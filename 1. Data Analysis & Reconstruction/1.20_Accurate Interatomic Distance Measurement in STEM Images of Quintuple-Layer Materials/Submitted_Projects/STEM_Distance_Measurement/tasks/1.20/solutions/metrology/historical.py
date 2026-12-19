"""Recreate the earlier classical vs symmetric comparison on the supplied beta crystal."""

from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max
from exchange import image, inputs, write
from score import evaluate


def classical(im):
    g = gaussian_filter(im.astype(float), 1.5)
    peaks = peak_local_max(g, min_distance=7, threshold_rel=0.4, exclude_border=False)
    for y, x in peaks:
        a = np.s_[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4]
        w = g[a] - g[a].min()
        yy, xx = np.mgrid[:256, :256][:, a[0], a[1]]
        if w.sum():
            yield (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
        else:
            yield x, y


def replay(root):
    folder = root / "unet/organizer"
    meta = inputs(folder)[200:]
    out = root / "results/historical"
    path = out / "classical.csv"
    write(
        path,
        "image_id x_px y_px",
        ((m["image_id"], x, y) for m in meta for x, y in classical(image(folder, m))),
    )
    candidates = {
        name: folder / "v0_37" / (name + ".csv")
        for name in ("peak", "centroid", "symmetric")
    }
    table = evaluate(folder, meta, {"classical": path, **candidates}, out)
    for name, value in (("classical", 6.702403), ("symmetric", 0.567244)):
        row = next(r for r in table if r[:3] == [name, "common", "all"])
        assert row[8] == 100365 and abs(row[12] - value) < 0.00001
        print(name, row[8], row[12])


if __name__ == "__main__":
    import sys

    replay(Path(sys.argv[1]))
