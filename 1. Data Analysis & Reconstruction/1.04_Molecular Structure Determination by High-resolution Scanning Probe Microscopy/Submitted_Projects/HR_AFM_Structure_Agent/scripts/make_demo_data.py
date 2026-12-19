"""Create a synthetic test frame so the pipeline runs before the real data arrives.

It draws an aromatic 'island' (hexagon cluster), an 'archipelago' (two cores +
linker) and an aliphatic chain. It is a smoke test, not a physical simulation.
"""
from pathlib import Path
import numpy as np
from skimage.draw import line_aa, polygon_perimeter
from skimage.filters import gaussian


def hexagon(img, cy, cx, r=6):
    ang = np.deg2rad(np.arange(0, 360, 60) + 30)
    rr, cc = polygon_perimeter(cy + r * np.sin(ang), cx + r * np.cos(ang), img.shape)
    img[rr, cc] = 1.0


def core(img, cy, cx, r=6):
    dx, dy = r * np.sqrt(3), r * 1.5
    for oy, ox in [(0, 0), (0, dx), (dy, dx / 2), (-dy, dx / 2), (dy, -dx / 2), (-dy, -dx / 2), (0, -dx)]:
        hexagon(img, int(cy + oy), int(cx + ox), r)


def chain(img, y, x, n=10, step=5):
    for i in range(n):
        y2, x2 = y + (3 if i % 2 else -3), x + step
        rr, cc, v = line_aa(y, x, y2, x2)
        img[rr, cc] = np.maximum(img[rr, cc], v)
        y, x = y2, x2


def main(out="data/raw/demo_frame.npy", seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((256, 256), np.float32)
    core(img, 60, 60); chain(img, 60, 75, 6)                       # island + side chain
    core(img, 170, 60); core(img, 170, 150); chain(img, 170, 75, 10, 6)  # archipelago
    chain(img, 60, 140, 16)                                          # aliphatic chain
    img = gaussian(img, 1.2) + 0.03 * rng.standard_normal(img.shape)
    img += np.linspace(0, 0.2, 256)[None, :]                         # tilt to remove
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.save(out, img.astype(np.float32))
    print("wrote", out)


if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:2]))
