# does the shadow move with the probe? smooth frames (shot noise) and compare positions a few steps apart
import sys, zipfile, struct, ast, numpy as np
from scipy.ndimage import gaussian_filter
from skimage.registration import phase_cross_correlation
path = sys.argv[1]
z = zipfile.ZipFile(path); info = z.getinfo("data.npy")
with open(path, "rb") as f:
    f.seek(info.header_offset); h = f.read(30); n, e = struct.unpack("<HH", h[26:30])
    start = info.header_offset + 30 + n + e; f.seek(start); pre = f.read(10)
    hl = struct.unpack("<H", pre[8:10])[0]; hdr = ast.literal_eval(f.read(hl).decode())
d = np.memmap(path, dtype="<f4", mode="r", offset=start + 10 + hl, shape=hdr["shape"])
c = slice(64, 192)
sm = lambda im: gaussian_filter(np.array(im, dtype=float), 3)
a = sm(d[100, 100, c, c])
for s in (0, 1, 2, 3, 5):
    for name, b in (("x", sm(d[100, 100 + s, c, c])), ("y", sm(d[100 + s, 100, c, c]))):
        if s == 0 and name == "y":
            continue
        # same position, two different frames: repeat at 0 uses a second smoothing of the same frame, so compare
        sh, err, _ = phase_cross_correlation(a, b, upsample_factor=10, normalization=None)
        bb = np.roll(b, (int(round(sh[0])), int(round(sh[1]))), (0, 1))
        r = np.corrcoef(a[16:-16, 16:-16].ravel(), bb[16:-16, 16:-16].ravel())[0, 1]
        print(f"+{s} scan steps in {name}: shadow shift {sh[0]:6.2f} {sh[1]:6.2f} px, correlation after shift {r:.2f}")
