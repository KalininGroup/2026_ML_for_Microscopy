"""GIF of a beam_md_viz.py movie for the README (GitHub does not play an mp4 from the repository inline).
Fixed palette (grey ramp plus the marker colours), so the orange, blue and red marks survive the 256-colour limit.
  python make_gif.py beam_md/beam_md_film_s2.mp4 beam_md/beam_md_film_s2.gif [width, default 720]"""
import sys, glob, subprocess, tempfile, numpy as np
from PIL import Image
src, out, width = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 720
tmp = tempfile.mkdtemp(); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", f"fps=3,scale={width}:-1:flags=lanczos", tmp + "/f%03d.png"], check=True)
key = [(0xf2, 0xa6, 0x00), (0xff, 0xd6, 0x6b), (0x2a, 0x9d, 0xf4), (0xe0, 0x31, 0x31), (0xff, 0x87, 0x87)]
cols = [(g, g, g) for g in np.linspace(0, 255, 96).round().astype(int)] + [(0xf4, 0xf5, 0xf7), (0xb9, 0xbe, 0xc6), (0x56, 0x5c, 0x66), (0x8d, 0x94, 0x9f)]
for c in key:
    for m, w in (((255, 255, 255), 0.0), ((255, 255, 255), 0.5), ((60, 60, 60), 0.5), ((244, 245, 247), 0.75)):
        cols.append(tuple(int(round((1 - w) * a + w * b)) for a, b in zip(c, m)))
pal = Image.new("P", (1, 1)); flat = [int(v) for c in cols for v in c]; pal.putpalette(flat + [0] * (768 - len(flat)))
fr = [Image.open(f).convert("RGB").quantize(palette=pal, dither=Image.Dither.NONE) for f in sorted(glob.glob(tmp + "/f*.png"))]
fr[0].save(out, save_all=True, append_images=fr[1:], duration=333, loop=0); print(len(fr), "frames ->", out)
