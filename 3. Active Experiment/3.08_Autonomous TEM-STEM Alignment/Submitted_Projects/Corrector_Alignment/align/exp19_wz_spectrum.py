# real Ronchigram checks on Weizmann 17041454: does the speckle move with the probe (shadow image), and
# do summed segment spectra show Thon rings?
import sys, zipfile, struct, ast, numpy as np
from skimage.registration import phase_cross_correlation
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
path = sys.argv[1]
z = zipfile.ZipFile(path); info = z.getinfo("data.npy")
with open(path, "rb") as f:
    f.seek(info.header_offset); h = f.read(30); n, e = struct.unpack("<HH", h[26:30])
    start = info.header_offset + 30 + n + e; f.seek(start); pre = f.read(10)
    hl = struct.unpack("<H", pre[8:10])[0]; hdr = ast.literal_eval(f.read(hl).decode())
d = np.memmap(path, dtype="<f4", mode="r", offset=start + 10 + hl, shape=hdr["shape"])
c = slice(64, 192)
a = np.array(d[100, 100, c, c], dtype=float)
for dx_ in (0, 1, 2, 4, 8, 20):
    b = np.array(d[100, 100 + dx_, c, c], dtype=float)
    sh, err, _ = phase_cross_correlation(a, b, upsample_factor=10, normalization=None)
    r = np.corrcoef(a.ravel(), np.roll(b, (-int(round(sh[0])), -int(round(sh[1]))), (0, 1)).ravel())[0, 1]
    print(f"scan step +{dx_} in x: shift {sh[0]:6.2f} {sh[1]:6.2f} px, correlation after shift {r:.2f}")
for dy_ in (1, 4, 8):
    b = np.array(d[100 + dy_, 100, c, c], dtype=float)
    sh, err, _ = phase_cross_correlation(a, b, upsample_factor=10, normalization=None)
    print(f"scan step +{dy_} in y: shift {sh[0]:6.2f} {sh[1]:6.2f} px")
# summed power spectrum of the central 128 px over 900 frames in the clean middle of the scan
P = 0
win = np.outer(np.hanning(128), np.hanning(128))
for i in range(85, 115):
    for j in range(85, 115):
        s = np.array(d[i, j, c, c], dtype=float); s = s - s.mean()
        P = P + np.abs(np.fft.fft2(s * win))**2
P = np.fft.fftshift(P)
f = np.fft.fftshift(np.fft.fftfreq(128)); U = np.hypot(*np.meshgrid(f, f))
prof = [P[(U >= r) & (U < r + 1 / 128)].mean() for r in np.arange(0, 0.5, 1 / 128)]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
ax[0].imshow(np.log(P), cmap="gray"); ax[0].set_title("summed spectrum, 900 frames, center 128 px", fontsize=9)
ax[1].semilogy(np.arange(0, 0.5, 1 / 128), prof); ax[1].set_xlabel("frequency (1/px)"); ax[1].set_title("radial average", fontsize=9)
plt.tight_layout(); plt.savefig("align/results/exp19_wz_spectrum.png", dpi=80)
