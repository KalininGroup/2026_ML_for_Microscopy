# exp19 looked for Thon rings in one 128 px block and found none. on an uncorrected probe the local defocus
# changes across the disc, so rings of different spacing average out over a large block. this sums the power
# spectrum of each 48 px segment separately over 900 frames (30 x 30 probe positions in the clean middle of
# the scan) and saves a mosaic: rings that differ from segment to segment show here if they exist.
# usage: python align/exp25_wz_segments.py <path to ELA_NonFiltered_DoubleLayer.prz>
import sys, zipfile, struct, ast, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

path = sys.argv[1]
z = zipfile.ZipFile(path); info = z.getinfo("data.npy")
with open(path, "rb") as f:
    f.seek(info.header_offset); h = f.read(30); n, e = struct.unpack("<HH", h[26:30])
    start = info.header_offset + 30 + n + e; f.seek(start); pre = f.read(10)
    hl = struct.unpack("<H", pre[8:10])[0]; hdr = ast.literal_eval(f.read(hl).decode())
d = np.memmap(path, dtype="<f4", mode="r", offset=start + 10 + hl, shape=hdr["shape"])

S, step = 48, 32
cs = list(range(32, 256 - 32 - S + 1, step))        # segment corners inside the ~190 px disc
win = np.outer(np.hanning(S), np.hanning(S))
P = {(i, j): 0 for i in cs for j in cs}
for a in range(85, 115):
    for b in range(85, 115):
        fr = np.array(d[a, b], dtype=float)
        for (i, j) in P:
            s = fr[i:i + S, j:j + S]; s = s - s.mean()
            P[(i, j)] = P[(i, j)] + np.abs(np.fft.fft2(s * win))**2
fig, ax = plt.subplots(len(cs), len(cs), figsize=(2 * len(cs), 2 * len(cs)))
for (i, j), p in P.items():
    p = np.fft.fftshift(p); p[S // 2, S // 2] = np.nan
    ax[cs.index(i), cs.index(j)].imshow(np.log(p), cmap="gray"); ax[cs.index(i), cs.index(j)].axis("off")
plt.suptitle("summed 48 px segment spectra, 900 frames", fontsize=10)
plt.tight_layout(); plt.savefig("align/results/exp25_wz_segments.png", dpi=80)
