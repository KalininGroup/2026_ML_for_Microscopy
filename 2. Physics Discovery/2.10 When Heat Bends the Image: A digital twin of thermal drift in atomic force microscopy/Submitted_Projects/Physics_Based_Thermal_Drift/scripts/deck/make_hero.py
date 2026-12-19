"""Large AFM panels for the presentation deck (same frame and methods as fig12_correction_example_D_heating).

Writes figures/deck/hero_{ideal,scanned,classical,twin}.png (square, no axes) and prints the
image RMSE of each panel against the ideal view. Run from the repo root after scripts 02-03.
"""
import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("s03", ROOT / "scripts" / "03_correct_forecast.py")
s03 = importlib.util.module_from_spec(spec)
sys.argv = ["x"]
spec.loader.exec_module(s03)

from afmtwin.experiment import run_session  # noqa: E402
from afmtwin.scan import correct_fast, line_level, reference_view  # noqa: E402

OUT = ROOT / "figures" / "deck"
OUT.mkdir(parents=True, exist_ok=True)
FITS = pickle.load(open(ROOT / "data" / "twin_fits.pkl", "rb"))

s = run_session(s03.P["D"], seed=s03.SEEDS["D"])
est = s03.estimates(s, FITS["sensor"])
rows = s03.metrics(s, est)
heat = [r["frame"] for r in rows if r["phase"] == "heating"]
i = heat[min(1, len(heat) - 1)]                      # same frame as fig12 (D, heating)
fr = s.frames[i]
dtrue = s.true_pixel_drift[i].astype(float)
anchor = dtrue.reshape(-1, 3).mean(0)[:2]
ideal = reference_view(s.ref, s.origin, s.cfg, anchor)
ideal = ideal - ideal.mean()
panels = {
    "ideal": ideal,
    "scanned": line_level(fr.astype(float)),          # line-levelled so the lateral distortion is visible
    "classical": correct_fast(fr, s.cfg, est["classical"][i], anchor=anchor),
    "twin": correct_fast(fr, s.cfg, est["twin"][i], anchor=anchor),
}
vmin, vmax = np.percentile(ideal, [1, 99.7])
cmap = matplotlib.colormaps["afmhot"]
for name, im in panels.items():
    im = im - np.nanmean(im)
    if name != "scanned":
        err = im - ideal
        print(f"{name:9s} image RMSE vs ideal: {np.sqrt(np.nanmean(err ** 2)):.1f} nm")
    rgb = cmap(np.clip((np.nan_to_num(im, nan=vmin) - vmin) / (vmax - vmin), 0, 1))[..., :3]
    rgb[~np.isfinite(im)] = 0.12                       # out-of-field pixels: dark grey
    Image.fromarray((rgb * 255).astype(np.uint8)).resize((900, 900), Image.LANCZOS).save(OUT / f"hero_{name}.png")
print(f"frame {i} of {s.truth.programme.name}, t = {s.t_start[i] / 60:.1f} min -> {OUT}")
