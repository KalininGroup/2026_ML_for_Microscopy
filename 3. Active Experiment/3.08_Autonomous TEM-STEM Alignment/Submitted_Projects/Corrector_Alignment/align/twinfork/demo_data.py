# Precomputed frames for the source-size demo page (demo/index.html): at each source size, a 300 nm Ronchigram
# (Thon rings fade) and two opposite detector pixels' virtual bright-field images from one 4D scan at 30 nm
# defocus (they stay offset by the same parallax, only blurrier), plus the C1 the parallax fit reads back.
# usage: python align/twinfork/demo_data.py   -> demo/frames.json
import sys, json, base64, io
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "align")]
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import exp38_parallax_sim as P, ronchsim_torch as RT

SRCS = [0, 0.5, 1, 1.5, 2, 3]


def png(a, lo=1, hi=99):
    a = np.clip((a - np.percentile(a, lo)) / (np.percentile(a, hi) - np.percentile(a, lo) + 1e-12), 0, 1)
    b = io.BytesIO(); Image.fromarray((a * 255).astype(np.uint8)).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def rgb(a, b):
    n = lambda v: np.clip((v - np.percentile(v, 1)) / (np.percentile(v, 99) - np.percentile(v, 1)), 0, 1)
    im = np.stack([n(a), n(b), n(a)], -1)  # a magenta, b green: grey where they agree
    o = io.BytesIO(); Image.fromarray((im * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST).save(o, "PNG")
    return "data:image/png;base64," + base64.b64encode(o.getvalue()).decode()


rng = np.random.default_rng(5)
ph = P.film(rng)
fine = RT.R.film(RT.R.geometry(45)[1])
import measure as M
ron = dict(M.to_ab(np.zeros(10)), C1=300.0)
d4 = P.scan4d(dict(ron, C1=P.D), ph)
nb = d4.shape[2]; c = nb // 2; off = nb // 4
sign = 1 if P.measure(d4, 1)[0][0] > 0 else -1  # as exp38: a pure defocus must read back positive
out = []
for s in SRCS:
    # Thon rings live in a segment's power spectrum; the twin-like fine film (R.film default) carries them
    R_img = np.asarray(RT.ronch_pc(ron, s, 0, n=32, phase=fine))
    seg = R_img[64:192, 64:192]; seg = (seg - seg.mean()) * np.hanning(128)[:, None] * np.hanning(128)
    spec = np.log(np.fft.fftshift(np.abs(np.fft.fft2(seg)) ** 2) + 1e-9)
    spec[62:67, 62:67] = np.median(spec)
    d = gaussian_filter(d4, (s / P.STEP, s / P.STEP, 0, 0), mode="nearest") if s else d4
    va, vb = (d[:, :, c, c - off] , d[:, :, c, c + off])
    va, vb = va - gaussian_filter(va, 10), vb - gaussian_filter(vb, 10)
    cfit, q = P.measure(d, sign)
    print(f"src {s}: parallax C1 {cfit[0] / 10:.1f} nm (true {P.D}), match {q:.2f}", flush=True)
    out.append(dict(src=s, ronch=png(R_img), spec=png(gaussian_filter(spec, 1), 30, 99.8), pair=rgb(va, vb), c1=round(float(cfit[0]) / 10, 1)))
(ROOT / "demo").mkdir(exist_ok=True)
json.dump(out, open(ROOT / "demo" / "frames.json", "w"))
