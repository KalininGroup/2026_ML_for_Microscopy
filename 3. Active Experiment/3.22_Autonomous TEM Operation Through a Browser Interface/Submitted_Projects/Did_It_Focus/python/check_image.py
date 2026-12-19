"""Check one real TEM photograph for astigmatism, using the carbon film in it.

  python check_image.py my_image.jpg --bar-nm 10 --bar-px 619     scale bar: 10 nm long, 619 pixels long in this file
  python check_image.py my_image.tif --nm-per-px 0.01616          or give the pixel size directly

Needs a high-magnification picture (about 300,000x or more) that shows some bare carbon film."""
import argparse, os, numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, gaussian_filter1d
import focus_checker as fc, film_checker as film
Image.MAX_IMAGE_PIXELS = None
def rings(im, dx, r, cs=1e6):
    """Two small pictures: the measured rings, and the rings the fitted numbers predict."""
    P, fr = film.tile_power(im, dx, r["spots"], r["tile"]); h = 56; m = film.HALF_PX; L = np.log(gaussian_filter(P, .8))[m - h:m + h + 1, m - h:m + h + 1]
    y, x = np.mgrid[-h:h + 1, -h:h + 1]; q = np.hypot(x, y) * fr; t = np.arctan2(-y, x); k = (q / fr).astype(int); med = np.array([np.median(L[k == i]) for i in range(k.max() + 1)])
    sign = -1 if r.get("under", True) else 1; a = np.radians(2 * r["axis"])
    def model(s):
        f = s * r["defocus_size"] + r["astig"] * np.cos(2 * t - a); return -np.cos(2 * np.pi * film.LAM * f * q**2 + np.pi * cs * film.LAM**3 * q**4 + .14) * np.exp(-(q / 2.6)**2)
    d = L - gaussian_filter1d(med, 6)[k]; best = max((model(-1), model(1)), key=lambda z: np.corrcoef(z[(q > .5) & (q < 3)], d[(q > .5) & (q < 3)])[0, 1])
    pic = lambda z: Image.fromarray(np.clip((z + 1) / 2 * 255, 0, 255).astype("uint8")).resize((360, 360), 1)
    return pic(d), pic(best)
def main():
    p = argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--nm-per-px", type=float); p.add_argument("--bar-nm", type=float); p.add_argument("--bar-px", type=float); p.add_argument("--cs-mm", type=float, default=1.0); a = p.parse_args()
    dx = a.nm_per_px or (a.bar_nm / a.bar_px if a.bar_nm and a.bar_px else None)
    if not dx: p.error("give --nm-per-px, or both --bar-nm and --bar-px")
    pil = Image.open(a.image).convert("L"); im = np.asarray(pil).astype(np.float32)
    if dx > .07: print("cannot tell: the magnification is too low to show the rings"); return
    if min(im.shape) * dx < 14: print("cannot tell: the picture is too small"); return
    r = fc.check_photo(im, dx, a.cs_mm)
    if r["verdict"] == "cannot tell": print("cannot tell: " + r["why"]) if "why" in r else print(f"cannot tell: no clear rings from carbon film (signal {r['evidence']:.3f}, needs 0.05)"); return
    print(f"{r['verdict']}: {r['astig']:.0f} nm along {r['axis']:.0f} degrees; focus is about {r['defocus_size']:.0f} nm from zero (over or under: one picture cannot say); signal {r['evidence']:.2f}")
    s = 1100 / pil.width; t = pil.resize((1100, int(pil.height * s))); d = ImageDraw.Draw(t)
    for y, x in r["spots"]: d.rectangle([x * s, y * s, (x + r["tile"]) * s, (y + r["tile"]) * s], outline=255, width=3)
    m, f = rings(im, dx, r, a.cs_mm * 1e6); out = Image.new("L", (1480, max(t.height, 760)), 255); out.paste(t, (0, 0)); out.paste(m, (1120, 0)); out.paste(f, (1120, 390)); w = ImageDraw.Draw(out); w.text((1124, 364), "measured rings (above), fitted rings (below)", fill=0)
    name = os.path.splitext(os.path.basename(a.image))[0] + "_check.png"; out.save(name); print("picture saved:", name)
if __name__ == "__main__": main()
