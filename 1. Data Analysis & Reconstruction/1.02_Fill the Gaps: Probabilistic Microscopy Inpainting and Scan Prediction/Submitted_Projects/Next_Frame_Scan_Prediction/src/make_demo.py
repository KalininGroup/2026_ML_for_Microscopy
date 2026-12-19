"""Build demo.ipynb (executed afterwards with nbconvert)."""
import nbformat as nbf; from pathlib import Path
R=Path(__file__).resolve().parents[1]; nb=nbf.v4.new_notebook(); M=nbf.v4.new_markdown_cell; C=nbf.v4.new_code_cell
nb.cells=[M("""# Fill the Gaps: demo
Load the trained model, hide part of a test image with the official masking tool, reconstruct it, and look at the uncertainty map.

Run from the project root with the `.venv` kernel. The test images come from scenes never used for training."""),
C("""import sys, json, numpy as np
sys.path.insert(0, "src")
from model import *            # loads the official scar.py / evaluate.py from starter_kit/
import matplotlib.pyplot as plt
%matplotlib inline
final  = json.load(open("models/final.json"))
models = {k: [load(n) for n in v] for k, v in final.items()}
calib  = json.load(open("results/calibration.json"))
print({k: len(v) for k, v in models.items()}, "network(s) on", DEV)"""),
M("## 1. Pick a test image and hide part of it\nChange `seq`, `frame`, `pattern` or `missing` and run again."),
C("""seq, frame, pattern, missing = "S4_0616", 20, "random_rows", 0.75
f = frames(); key = f[(f.seq == seq) & f.use].key.iloc[frame]
truth = images()[key].astype(float)
mask  = bench_mask(key, truth.shape, pattern, missing, seed=123)   # True = missing
measured = np.where(mask, 0, truth)                                # the method never sees the hidden pixels
print(key, truth.shape, f"{mask.mean():.0%} missing")"""),
M("## 2. Reconstruct, with an uncertainty per pixel\nMeasured pixels are copied back exactly. The calibration is used for our own SICM scenes and STEM sample only. On a new dataset (`E_2022`) it does not transfer, so the raw network uncertainty is kept."),
C("""mod = "STEM" if seq.startswith("STEM") else "SICM"
mean, aleatoric, epistemic = predict(models[mod], measured, mask, mod == "STEM")
std = apply_cal(np.sqrt(aleatoric**2 + epistemic**2), truth[~mask], mask, None if seq == "E_2022" else calib[mod])
assert np.array_equal(mean[~mask], truth[~mask])
ours = compute_metrics(truth, mean, mask, std)
base = {n: compute_metrics(truth, run_fill(BASELINES[n], truth, mask), mask) for n in ("linear", "biharmonic", "telea")}
pd.DataFrame({"U-Net": ours, **base}).T[["PSNR", "SSIM", "Pearson", "MSE", "gradient_Pearson", "uncertainty_vs_error_Pearson", "coverage_90"]].round(4)"""),
M("## 3. Look at it\nBlue = not measured. The error and uncertainty maps share one colour scale."),
C("""lim = np.percentile(truth, [.5, 99.5]); err = np.abs(truth - mean); top = np.percentile(np.r_[err[mask], std[mask]], 99)
cm = plt.get_cmap("gray").copy(); cm.set_bad("#257de0")
fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
for a, (t, im, c, v) in zip(ax, [("measured", np.where(mask, np.nan, truth), cm, lim), (f"reconstruction\\nPSNR {ours['PSNR']:.1f} dB, SSIM {ours['SSIM']:.3f}", mean, cm, lim),
                                 ("truth", truth, cm, lim), ("true |error|", np.where(mask, err, 0), "magma", (0, top)), ("predicted uncertainty (std)", std, "magma", (0, top))]):
    h = a.imshow(im, cmap=c, vmin=v[0], vmax=v[1], interpolation="nearest"); a.set_title(t); a.axis("off")
fig.colorbar(h, ax=ax[3:], shrink=.8, label="height (raw units)"); plt.show()"""),
M("## 4. Which lines to measure in the next frame?\nThe previous reconstruction is virtually scanned; rows where the model expects large errors get more lines."),
C("""from next_frame import density, pick
w = json.load(open("results/next_frame_choice.json"))["w"]
budget = 0.25; n = round(budget * truth.shape[0])
measure = pick(density(models["SICM"][:1], mean, None, n, w), n) if mod == "SICM" else None
if measure is not None:
    fig, ax = plt.subplots(figsize=(7, 4)); ax.imshow(np.where(measure[:, None], mean, np.nan), cmap=cm, interpolation="nearest")
    ax.set_title(f"next frame: measure {measure.sum()} of {len(measure)} lines, skip the blue ones"); ax.axis("off"); plt.show()""")]
nb.metadata["kernelspec"]={"name":"python3","display_name":"Python 3","language":"python"}; nbf.write(nb,R/"demo.ipynb")
