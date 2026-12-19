# memory-map data.npy inside a stored (uncompressed) .prz and look at a few frames. no pickle involved
import sys, zipfile, struct, ast, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
path = sys.argv[1]
z = zipfile.ZipFile(path)
info = z.getinfo("data.npy")
with open(path, "rb") as f:
    f.seek(info.header_offset)
    h = f.read(30)
    n, e = struct.unpack("<HH", h[26:30])
    start = info.header_offset + 30 + n + e
    f.seek(start)
    pre = f.read(10)
    hl = struct.unpack("<H", pre[8:10])[0]
    hdr = ast.literal_eval(f.read(hl).decode())
print(hdr)
d = np.memmap(path, dtype=np.dtype(hdr["descr"]), mode="r", offset=start + 10 + hl, shape=hdr["shape"])
print("shape", d.shape)
np.save("align/results/exp19_frames.npy", np.array(d.reshape(-1, *d.shape[-2:])[[0, 100, 20100, 39999]]) if d.shape[-1] == 256 else np.array(d[..., 0, 0]))
fr = np.load("align/results/exp19_frames.npy")
mean = np.array(d[::10, ::10].mean((0, 1)))
vbf = np.array(d[::2, ::2, 96:160, 96:160].sum((2, 3)))
print("frame 0 counts: total", fr[0].sum(), "max", fr[0].max(), "mean in center", fr[0][96:160, 96:160].mean())
fig, ax = plt.subplots(2, 3, figsize=(12, 8))
for a, im, t in zip(ax.flat, [fr[0], fr[1], fr[2], fr[3], mean, vbf],
                    ["frame (0,0)", "frame (0,100)", "frame (100,100)", "frame (199,199)", "mean of 400 frames", "virtual image, center 64 px"]):
    a.imshow(im, cmap="gray"); a.set_title(t, fontsize=9)
plt.tight_layout(); plt.savefig("align/results/exp19_wz_frames.png", dpi=75)
np.save("align/results/exp19_mean.npy", mean)
