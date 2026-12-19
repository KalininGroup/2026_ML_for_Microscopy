import sklearn.ensemble  # noqa: F401  must precede torch (libomp clash)
"""P1 diagnostics (2026-12-16). Read-only with respect to the v5 model: no training.

1. Intensity statistics of the 9 masked TEM images (descriptive; TEST included, nothing chosen from it).
2. Frozen v5 U-Net on held-out TRAIN image 38: Dice versus threshold (calibration, no TEST).
3. Robustness on 38 only: synthetic brightness/contrast/gamma changes, each with and without
   histogram matching to the pooled TRAIN-fit histogram. Tests whether a no-training fix exists.
4. Two Dice ceilings per image: the existing one (band of SEPARATION width) and a brush-width one.

  python p1_diagnostics.py      # seed 0, writes results/p1_diag/
"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.exposure import match_histograms
from skimage.morphology import skeletonize

import detector_v5_rf as C
import detector_v5_unet as U
from separation import noise_px

T0 = time.time()
OUT = C.RES / "p1_diag"; OUT.mkdir(exist_ok=True)
IMGS = ["TEM 11", "TEM 17", "TEM 26", "TEM 28", "TEM 38", "TEM 39", "TEM 44", "TEM 46"]
THRS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
np.random.seed(0)


def ring_stats(img, mask, px):
    d = ndi.distance_transform_edt(~mask) * px
    return float(np.median(img[mask])), float(np.median(img[(d > 100) & (d < 300)]))


# ---------------------------------------------------------------- 1. intensity stats + 4. ceilings
C.d3.init_sep()
rows = []
for n in IMGS:
    img, mask, px = C.load_native(n)
    img = img.astype(np.float32); mask = mask.astype(bool)
    sig = noise_px(img)
    p5, p50, p95 = np.percentile(img, [5, 50, 95])
    m_in, m_ring = ring_stats(img, mask, px)
    img5, mask5, px5 = C.to5(img, mask, px)
    sk = skeletonize(mask5)
    half = np.median(ndi.distance_transform_edt(mask5)[sk]) * px5          # brush half-width, nm
    band = ndi.binary_dilation(sk, structure=C.d3.disk(max(1, int(round(half / px5)))))
    rows.append(dict(image=n, split="TEST" if n in C.TEST else "TRAIN", px_nm=px,
                     p5=p5, median=p50, p95=p95, noise_sigma=sig, range_in_sigma=(p95 - p5) / sig,
                     mask_median=m_in, ring_median=m_ring, mask_minus_ring_sigma=(m_in - m_ring) / sig,
                     brush_width_nm=2 * half, ceiling_sep=C.d3.ceiling_for(n, mask5, px5),
                     ceiling_brush=C.dice(band, mask5)))
S = pd.DataFrame(rows); S.to_csv(OUT / "p1_intensity_ceiling.csv", index=False)

# ---------------------------------------------------------------- 2. calibration on 38
net = U.UNet().to(U.DEV)
net.load_state_dict(U.torch.load(C.RES / "v5_unet_best.pt", map_location=U.DEV))
img38, mask38, px38 = C.load_native("TEM 38")
img38 = img38.astype(np.float32)
img5, m5, px5 = C.to5(img38, mask38, px38)


def run(im5):
    z = ((im5 - np.median(im5)) / noise_px(im5)).astype(np.float32)
    return U.infer(net, z)


def dice_curve(p):
    return {t: C.dice(C.clean(p >= t, px5), m5) for t in THRS}


p0 = run(img5)
cal = pd.DataFrame([dict(threshold=t, dice=d) for t, d in dice_curve(p0).items()])
cal["median_prob_in_mask"] = float(np.median(p0[m5]))
cal["median_prob_outside"] = float(np.median(p0[~m5]))
cal.to_csv(OUT / "p1_calibration_38.csv", index=False)

# ---------------------------------------------------------------- 3. robustness on 38
def train_pixels(n):
    im, mk, px = C.load_native(n)
    return C.to5(im.astype(np.float32), mk, px)[0].ravel()[::7]


ref = np.concatenate([train_pixels(n) for n in U.TRAIN_FIT])[None, :]   # TRAIN-fit images only
lo, hi = img5.min(), img5.max()
TF = {
    "original": lambda x: x,
    "darker (x0.7)": lambda x: x * 0.7,
    "low contrast (x0.6 about median)": lambda x: np.median(x) + 0.6 * (x - np.median(x)),
    "gamma 1.5": lambda x: lo + (hi - lo) * ((x - lo) / (hi - lo)) ** 1.5,
    "gamma 0.67": lambda x: lo + (hi - lo) * ((x - lo) / (hi - lo)) ** 0.67,
}
rob = []
for name, f in TF.items():
    x = np.clip(np.round(f(img5)), 0, 255).astype(np.float32)   # keep 8-bit quantisation
    for fix in (False, True):
        xin = match_histograms(x, ref).astype(np.float32) if fix else x
        dc = dice_curve(run(xin))
        rob.append(dict(transform=name, hist_match=fix, dice_at_0_9=dc[0.9],
                        best_dice=max(dc.values()), best_thr=max(dc, key=dc.get)))
R = pd.DataFrame(rob); R.to_csv(OUT / "p1_robustness_38.csv", index=False)

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
col = ["#1f77b4" if s == "TRAIN" else "#d62728" for s in S.split]
ax[0].bar(S.image.str[4:], S["median"], color=col); ax[0].errorbar(S.image.str[4:], S["median"],
          yerr=[S["median"] - S.p5, S.p95 - S["median"]], fmt="none", ecolor="k", lw=1)
ax[0].set_title("A  grey level: median, 5-95% (blue TRAIN, red TEST)"); ax[0].set_ylabel("grey level")
ax[1].bar(S.image.str[4:], S.mask_minus_ring_sigma, color=col)
ax[1].set_title("B  mask minus surroundings, in noise sigma"); ax[1].axhline(0, color="k", lw=.5)
ax[2].plot(cal.threshold, cal.dice, "o-k"); ax[2].set_title("C  v5 U-Net on held-out TRAIN 38")
ax[2].set_xlabel("threshold"); ax[2].set_ylabel("Dice")
w = 0.38; xs = np.arange(len(TF))
for k, fix in enumerate((False, True)):
    r = R[R.hist_match == fix]
    ax[3].bar(xs + (k - .5) * w, r.dice_at_0_9, w, label="histogram matched" if fix else "as is",
              color="#2ca02c" if fix else "#999999")
ax[3].set_xticks(xs); ax[3].set_xticklabels(list(TF), rotation=25, ha="right", fontsize=8)
ax[3].set_title("D  TEM 38 under synthetic intensity changes (thr 0.9)"); ax[3].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "p1_diagnostics.png", dpi=130)

print(S[["image", "split", "median", "range_in_sigma", "mask_minus_ring_sigma", "brush_width_nm",
         "ceiling_sep", "ceiling_brush"]].round(2).to_string(index=False))
print(cal[["threshold", "dice"]].round(3).T.to_string(header=False))
print(R.round(3).to_string(index=False))
print(f"done in {time.time() - T0:.0f} s")
