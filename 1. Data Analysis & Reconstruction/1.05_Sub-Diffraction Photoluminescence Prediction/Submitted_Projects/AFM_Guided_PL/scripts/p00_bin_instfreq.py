import numpy as np

# --- settings ---
# Run once next to the 1.3 GB instfreq.npy from Zenodo; writes a 144 MB binned copy.
SRC = "data/instfreq.npy"
OUT = "data/instfreq_bin5_3000_25000.npy"
I0, I1, BIN = 3000, 25000, 5     # keep 0.3-2.5 ms (light on at sample 4000), average 5 samples

# --- bin row by row so memory stays small ---
a = np.load(SRC, mmap_mode="r")
ny, nx, nt = a.shape
out = np.empty((ny, nx, (I1 - I0) // BIN), np.float32)
for r in range(ny):
    out[r] = np.asarray(a[r, :, I0:I1]).reshape(nx, -1, BIN).mean(-1)
np.save(OUT, out)
print("saved", OUT, out.shape)
