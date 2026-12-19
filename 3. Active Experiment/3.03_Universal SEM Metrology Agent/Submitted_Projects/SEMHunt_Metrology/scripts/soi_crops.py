"""Montage of crops (around given pixel) from saved .npy frames, each stretched independently. Usage: out.png u v half file1.npy ..."""
import sys
import numpy as np
from PIL import Image, ImageDraw
out, u, v, h = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
tiles = []
for p in sys.argv[5:]:
    a = np.load(p).astype(np.float64)
    if ":" in p: pass
    uu, vv = int(round(u)), int(round(v))
    c = a[max(0, vv - h):vv + h, max(0, uu - h):uu + h]
    p0, p1 = np.percentile(c, [1, 99.5])
    b = np.clip((c - p0) / max(p1 - p0, 1) * 255, 0, 255).astype(np.uint8)
    im = Image.fromarray(b).resize((400, 400), Image.NEAREST)
    ImageDraw.Draw(im).text((4, 4), p.split("/")[-1][:40], fill=255)
    tiles.append(im)
W = Image.new("L", (400 * min(3, len(tiles)), 400 * ((len(tiles) + 2) // 3)))
for i, t in enumerate(tiles):
    W.paste(t, (400 * (i % 3), 400 * (i // 3)))
W.save(out)
