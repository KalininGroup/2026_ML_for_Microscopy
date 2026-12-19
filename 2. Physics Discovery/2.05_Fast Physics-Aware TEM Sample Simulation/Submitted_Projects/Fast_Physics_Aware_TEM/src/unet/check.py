"""Data and lens check: image from the stored reference wave, and from the corrected mesoscale wave without a network."""
import sys, numpy as np, torch
from pathlib import Path
from model import LensLayer, base_wave
import hkphys as P
L = LensLayer(); r = np.random.default_rng(0).standard_normal((864, 864)).astype(np.float32)
print("camera matrix vs reference: %.1e" % np.abs((L.By @ torch.tensor(r) @ L.Bx.T).numpy() - P.camera(r, .04, 256, 89.5404 / 1024)).max())
for f in sorted(Path(sys.argv[1]).glob("*.npz")):
    z = np.load(f); x, y, im = torch.tensor(z["x"].astype(np.float32)), torch.tensor(z["y"].astype(np.float32)), z["img"]; df = torch.full((len(x),), float(z["df"]))
    a, b = L(y, df).numpy(), L(base_wave(x), df).numpy(); c = lambda p: [round(float(np.corrcoef(p[k].ravel(), im[k].ravel())[0, 1]), 4) for k in range(len(p))]
    print("%-27s" % f.stem, "from reference wave", c(a), "rms %.4f of %.4f" % ((a - im).std(), im.std()), "| from mesoscale", c(b), "rms %.4f" % (b - im).std(), "| max |ch|", np.abs(z["x"]).max((0, 2, 3)).round(2), "mask %.2f" % (z["mask"].mean() / 255), "nan", int(np.isnan(z["x"]).sum() + np.isnan(z["y"]).sum()), flush=True)
