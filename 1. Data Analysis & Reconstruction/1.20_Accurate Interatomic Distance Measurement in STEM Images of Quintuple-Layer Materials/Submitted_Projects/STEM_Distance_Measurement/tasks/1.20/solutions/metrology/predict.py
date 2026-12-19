"""Image-only inference and separate post-processing of cached centroids."""

import argparse
import time
from pathlib import Path

import numpy as np
from centroid import moment
from exchange import coords, image, inputs, points, write
from lattice import lattice
from scipy.ndimage import maximum_filter


def peaks(h, pixel):
    k = 2 * round(0.75 / pixel) + 1
    y, x = np.nonzero((maximum_filter(h, size=k) == h) & (h > 0.1))

    def interp(a, b, c):
        d = a - 2 * b + c
        return np.clip(0.5 * (a - c) / np.where(d < 0, d, -1), -0.5, 0.5) * (d < 0)

    dx = interp(h[y, x - 1], h[y, x], h[y, (x + 1) % 256])
    dy = interp(h[y - 1, x], h[y, x], h[(y + 1) % 256, x])
    return np.c_[x + dx * ((x > 0) & (x < 255)), y + dy * ((y > 0) & (y < 255))]


def heat(folder, meta, weights):
    import torch
    from model import Net
    from train import norm

    torch.set_num_threads(1)
    with np.load(weights, allow_pickle=False) as arrays:
        net = Net(outputs=len(arrays["head.bias"]))
        net.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()})
    net.eval().to("mps")
    with torch.no_grad():
        for i in range(0, len(meta), 4):
            x = norm(np.stack([image(folder, m) for m in meta[i : i + 4]]))
            t = torch.from_numpy(x[:, None]).to("mps")
            h = (
                sum(net(t.flip(f)).flip(f)[:, :1] for f in [(), (-1,), (-2,), (-1, -2)])
                / 4
            )
            yield from h[:, 0].cpu().numpy()
            if i % 20 == 0:
                torch.mps.empty_cache()


def predict(
    folder, dest, weights=None, cached=None, start=0, end=None, beta_control=False
):
    meta = inputs(folder)[start:end]
    out = {}
    t = time.monotonic()
    if cached:
        from physics import _rows, refine

        pred = points(cached)
        seq = (coords(pred[m["image_id"]]) for m in meta)
    else:
        seq = heat(folder, meta, weights)
    for m, h in zip(meta, seq, strict=True):
        idx = m["image_id"]
        px = float(m["pixel_A"])
        if not np.isclose(px, 0.099172):
            raise ValueError("Network calibrated for 0.099172 Angstrom per pixel")
        if cached:
            p = refine(image(folder, m), h, px, project=False)
            result = dict(
                local=p,
                adaptive=_rows(p * px, np.array([255, 255]) * px) / px
                if len(p) >= 2
                else p,
            )
        else:
            p = peaks(h, px)
            c = moment(p, h)
            result = dict(peak=p, centroid=c, periodic=lattice(c)[0])
            if beta_control:
                assert m["phase"] == "beta"
                result["symmetric"] = lattice(c, "symmetric")[0]
        for name, a in result.items():
            out.setdefault(name, []).extend((idx, x, y) for x, y in a)
    for name, rows in out.items():
        write(dest / f"{name}.csv", "image_id x_px y_px", rows)
    print(dest, len(meta), list(out), round(time.monotonic() - t, 3), "seconds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--weights", type=Path)
    src.add_argument("--cached", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int)
    ap.add_argument("--beta-control", action="store_true")
    predict(**vars(ap.parse_args()))
