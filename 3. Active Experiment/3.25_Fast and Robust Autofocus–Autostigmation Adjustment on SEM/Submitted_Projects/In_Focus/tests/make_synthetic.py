"""Small synthetic SEM-FASTGym-format dataset with an astigmatic Gaussian probe, for smoke tests.

The probe covariance is C = s0^2 I + c^2 (z I + x S3 + y S1)^2, so stigX acts along 0/90
degrees, stigY along +/-45 degrees, and (z, x, y) -> (-z, -x, -y) gives the same blur: only
focus diversity can tell them apart, as on a real microscope.

    python tests/make_synthetic.py OUT_DIR
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def texture(n, seed):
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n), np.float32)
    for _ in range(60):
        r = rng.uniform(1.5, 6)
        cx, cy = rng.uniform(0, n, 2)
        yy, xx = np.ogrid[:n, :n]
        img += rng.uniform(0.4, 1.0) * ((xx - cx) ** 2 + (yy - cy) ** 2 < r * r)
    img += 0.3 * rng.standard_normal((n, n)).astype(np.float32)
    return cv2.GaussianBlur(img, (0, 0), 0.6)


def blur(img, z, x, y, c=0.9, s0=0.6):
    n = img.shape[0]
    W = c * np.array([[z + x, y], [y, z - x]], float)
    C = s0**2 * np.eye(2) + W @ W
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    q = C[0, 0] * fx**2 + 2 * C[0, 1] * fx * fy + C[1, 1] * fy**2
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2 * np.pi**2 * q)))


def main(out, n_vol=8, n=128, hz=4, hx=3, hy=3):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in range(1, n_vol + 1):
        vid = f"vol_{v:02d}"
        d = out / vid
        d.mkdir(exist_ok=True)
        rng = np.random.default_rng(100 + v)
        base = texture(n, v)
        cnt = 0
        for z in range(-hz, hz + 1):
            for x in range(-hx, hx + 1):
                for y in range(-hy, hy + 1):
                    im = blur(base, z, x, y)
                    im = (im - im.min()) / (np.ptp(im) + 1e-6) * 200 + 25
                    im = np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)
                    cv2.imwrite(str(d / f"img_Z{z * 40}_X{x * 60}_Y{y * 60}.png"), im)
                    cnt += 1
        rows.append([vid, "2026-05-01", 2 * hz + 1, cnt, n, n, 40, 60, 60, 25000])
    with (out / "volumes.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["volume_id", "acquired_date", "grid_size", "n_images", "image_width", "image_height",
                    "step_dz_dac", "step_dsx_dac", "step_dsy_dac", "magnification_x"])
        w.writerows(rows)
    vols = [r[0] for r in rows]
    folds = {"folds": [
        {"fold": 0, "val": vols[:2], "train": vols[2:]},
        {"fold": 1, "val": vols[2:4], "train": vols[:2] + vols[4:]},
    ]}
    (out / "folds_synth.json").write_text(json.dumps(folds, indent=2))
    print(f"wrote {n_vol} volumes to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
