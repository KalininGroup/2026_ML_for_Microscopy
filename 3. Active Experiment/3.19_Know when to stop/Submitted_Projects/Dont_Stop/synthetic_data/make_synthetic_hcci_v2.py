"""Synthetic HCCI-like SEM data, version 2. Same file format as make_synthetic_hcci.py.

NOT EXPERIMENTAL EVIDENCE. Use for pretraining, debugging and testing acquisition
policies; report final results on the real specimens.

Changed from version 1, after comparing it with the real Q980 regions (the AsCast
regions were left out, so that they stay a fair test):
  - Detail carbides are much thicker (about 50-200 px at side 512, was about 40)
  - SE: carbides are darker than the matrix for Nital, and usually for Vilella
  - BSE and SE: outlines and relief around the carbides, smooth carbide interiors
  - strongly speckled matrix, debris spots, dark contamination squares in SE
  - specimens are split 70/20/10 into train/val/test

    python make_synthetic_hcci_v2.py --output synthetic_hcci_v2 --specimens 260

Writes index.json, images/<roi>__<view>.npy (uint8) and labels/<roi>.npy (bool).
Each index entry has two extra keys:
  split   train/val/test, assigned by whole specimen
  oracle  hidden generation parameters. For analysis only, never a model input.

Needs numpy and scipy only. Deterministic for a given seed.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.signal import lfilter

VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
# What limits the measurement, and so which extra view should help.
REGIMES = {
    "easy": 0.25,         # low BSE should be enough
    "noise": 0.30,        # good contrast, very noisy at low dwell -> more dwell
    "weak_bse": 0.25,     # little BSE contrast, good SE contrast -> SE
    "weak_se": 0.10,      # SE misleading or flat -> BSE
    "ambiguous": 0.10,    # weak in both, many look-alikes -> candidate for abstaining
}
STATES = ("as_cast", "quenched", "destabilized")


def unit(a):
    return (a - a.mean()) / (a.std() + 1e-9)


def oriented_noise(rng, side, along, across, theta):
    """Gaussian random field elongated along angle theta (pixels)."""
    fy, fx = np.meshgrid(np.fft.fftfreq(side), np.fft.rfftfreq(side), indexing="ij")
    u = fx * np.cos(theta) + fy * np.sin(theta)
    v = -fx * np.sin(theta) + fy * np.cos(theta)
    h = np.exp(-2 * np.pi**2 * ((u * along) ** 2 + (v * across) ** 2))
    return unit(np.fft.irfft2(np.fft.rfft2(rng.normal(size=(side, side))) * h, (side, side)))


def microstructure(rng, side, fraction, scale, kind):
    """Eutectic carbides: blades in colonies (Overview) or a few large pieces (Detail)."""
    n = 5
    sel = np.stack([gaussian_filter(rng.normal(size=(side, side)), min(14 * scale, side / 5), mode="wrap")
                    for _ in range(n)]).argmax(0)
    width = rng.uniform(1.6, 2.6) * scale
    length = width * (rng.uniform(1.5, 5) if kind == "Overview" else rng.uniform(1.2, 3.5))
    blades = np.zeros((side, side))
    for k in range(n):
        f = oriented_noise(rng, side, length, width, rng.uniform(0, np.pi))
        blades[sel == k] = f[sel == k]
    dendrite = unit(gaussian_filter(rng.normal(size=(side, side)), min(11 * scale, side / 5), mode="wrap"))
    score = gaussian_filter(blades + rng.uniform(0.4, 1.2) * dendrite, 0.8 if kind == "Overview" else 2.5)
    return score > np.quantile(score, 1 - fraction)


def speckle(rng, side, size, density):
    """Small particles, partly aligned and denser in some areas. Values 0 to 1."""
    f = oriented_noise(rng, side, size * rng.uniform(1, 2.5), size, rng.uniform(0, np.pi))
    f = f + rng.uniform(0, 1.2) * unit(gaussian_filter(rng.normal(size=(side, side)), side / 12, mode="wrap"))
    return gaussian_filter((f > np.quantile(f, 1 - density)).astype(float), 0.5)


def debris(rng, side, kind):
    """Soft-edged blobs of dirt or pores. Values 0 to 1."""
    out = np.zeros((side, side))
    yy, xx = np.mgrid[0:side, 0:side]
    for _ in range(rng.integers(0, 4 if kind == "Detail" else 9)):
        size = side / 512 * (rng.uniform(4, 20) if kind == "Detail" else rng.uniform(1.5, 6))
        cy, cx = rng.uniform(0, side, 2)
        t = rng.uniform(0, np.pi)
        u = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)
        v = -(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)
        d = np.hypot(u / size, v / (size * rng.uniform(0.6, 1)))
        out = np.maximum(out, np.clip((1.1 - d) * size / 2, 0, 1))
    return out


def detect(rng, clean, dwell_us, noise_1us, blur):
    """Probe blur, dwell-dependent noise, fast-scan lag, line noise, brightness/gain."""
    img = gaussian_filter(clean, blur)
    if dwell_us < 1:                             # slow detector smears along the scan line
        a = rng.uniform(0.15, 0.45)
        img = lfilter([1 - a], [1, -a], img, axis=1, zi=img[:, :1] * a)[0]
    shot = np.sqrt(np.clip(img, 0.05, None) / 0.5)
    img = img + rng.normal(size=img.shape) * shot * noise_1us / np.sqrt(dwell_us)
    img = img + rng.normal(size=(img.shape[0], 1)) * (0.012 if dwell_us < 1 else 0.003)
    img = (img - 0.5) * rng.uniform(0.85, 1.15) + 0.5 + rng.uniform(-0.05, 0.05)
    return np.uint8(np.clip(img, 0, 1) * 255)


def make_region(job):
    out, seed, spec, r, side, split, mix = job
    srng = np.random.default_rng([seed, spec])            # shared by the specimen
    state = STATES[int(srng.integers(3))]
    base_fraction = srng.uniform(0.12, 0.45)
    matrix_level = srng.uniform(0.52, 0.68)
    texture = srng.uniform(0.015, 0.05)
    se_sign_vilella = srng.choice([-1, -1, -1, 1])

    rng = np.random.default_rng([seed, spec, r, 1])
    kind, etch = ("Overview", "Detail")[r % 2], ("Nital", "Vilella")[(r // 2) % 2]
    scale = side / 512 * (rng.uniform(1.6, 2.4) if kind == "Overview" else np.exp(rng.uniform(np.log(8), np.log(26))))
    fraction = float(np.clip(base_fraction + rng.normal(0, 0.06 if kind == "Overview" else 0.12), 0.05, 0.7))
    regime = str(rng.choice(list(REGIMES), p=None if mix == "equal" else list(REGIMES.values())))

    c_bse, c_se, noise = rng.uniform(.20, .30), rng.uniform(.15, .28), rng.uniform(.04, .07)
    if regime == "noise":
        noise = rng.uniform(0.16, 0.30)
    elif regime == "weak_bse":
        c_bse, c_se = rng.uniform(0.02, 0.06), rng.uniform(0.22, 0.32)
    elif regime == "weak_se":
        c_se, noise = rng.uniform(0.0, 0.04), rng.uniform(0.10, 0.18)
    elif regime == "ambiguous":
        c_bse, c_se, noise = rng.uniform(.02, .05), rng.uniform(.01, .05), rng.uniform(.10, .2)

    carbide = microstructure(rng, side, fraction, scale, kind)
    c = gaussian_filter(carbide.astype(float), 0.7)
    yy, xx = np.mgrid[0:side, 0:side] / side - 0.5
    shade = rng.uniform(-0.06, 0.06) * xx + rng.uniform(-0.06, 0.06) * yy

    # Outline just outside the carbides, and relief that depends on the edge direction.
    px = side / 512
    outside = distance_transform_edt(~carbide)
    w = px * (rng.uniform(2, 6) if kind == "Detail" else rng.uniform(0.8, 2))
    outline = np.exp(-((outside - w) / w) ** 2) * ~carbide
    inner_rim = np.exp(-(distance_transform_edt(carbide) / w) ** 2) * carbide
    gy, gx = np.gradient(gaussian_filter(carbide.astype(float), w / 2 + 0.5))
    t = rng.uniform(0, 2 * np.pi)
    relief = gx * np.cos(t) + gy * np.sin(t)
    relief = relief / (np.abs(relief).max() + 1e-9)

    # Matrix: martensite / retained-austenite grey variation and particles that are NOT
    # in the label. Heat-treated specimens have more of them.
    matrix = np.clip(outside / (2 * px), 0, 1)
    strength = {"as_cast": 0.5, "quenched": 1.0, "destabilized": 1.0}[state] * rng.uniform(0.2, 1)
    size = px * (rng.uniform(1.2, 4) if kind == "Detail" else rng.uniform(0.7, 1.5))
    dark = speckle(rng, side, size, rng.uniform(0.05, 0.35)) * matrix
    bright = speckle(rng, side, size, rng.uniform(0.02, 0.2)) * matrix
    grain = unit(oriented_noise(rng, side, 4 * size, 1.2 * size, rng.uniform(0, np.pi))) * matrix
    dirt = debris(rng, side, kind)

    # BSE: composition contrast. Cr-rich carbides are darker than the Fe-rich matrix.
    bse = matrix_level - c_bse * c + texture * grain + shade
    bse = bse + strength * c_bse * (rng.uniform(0, 0.8) * bright - rng.uniform(0, 1.1) * dark)
    bse = bse - rng.uniform(0, 1.6) * max(c_bse, 0.1) * outline + rng.uniform(0, 0.5) * c_bse * inner_rim
    bse = bse + rng.uniform(0, 0.15) * relief
    bse = bse * (1 - dirt) + rng.uniform(0.02, 0.15) * dirt
    # SE: topography after etching. Carbides are usually darker; edges and particles glow.
    sign = -1 if etch == "Nital" else se_sign_vilella
    if etch == "Vilella":
        c_se = c_se * rng.uniform(0.2, 1)
    edge = np.abs(gaussian_filter(c, 0.8 * px) - gaussian_filter(c, 2.0 * px))
    se = 0.5 + sign * c_se * c + 1.3 * texture * grain - shade
    se = se + strength * max(c_se, 0.1) * (rng.uniform(0.2, 1.5) * bright - rng.uniform(0, 0.6) * dark)
    se = se + rng.uniform(0.1, 0.8) * edge + rng.uniform(0, 0.15) * relief
    se = se - rng.uniform(0, 0.8) * max(c_se, 0.1) * outline
    se = se * (1 - dirt) + rng.choice([0.05, 0.95]) * dirt
    if rng.random() < 0.3:                       # contamination left by an earlier scan
        h = side * rng.uniform(0.1, 0.4)
        y0, x0 = rng.uniform(-0.1, 0.9, 2) * side
        rows, cols = np.mgrid[0:side, 0:side]
        box = (rows > y0) & (rows < y0 + h) & (cols > x0) & (cols < x0 + h)
        se = se - rng.uniform(0.05, 0.25) * gaussian_filter(box.astype(float), 4 * px)

    low = 0.3 if etch == "Nital" else 0.5                 # as in the real subset
    roi = f"syn{spec:03d}_{kind}_{etch}"
    blur, views = rng.uniform(0.6, 1.2), {}
    for v in VIEWS:
        dwell = 10.0 if v.endswith("high") else low
        img = detect(rng, bse if v.startswith("bse") else se, dwell, noise, blur)
        np.save(out / "images" / f"{roi}__{v}.npy", img)
        views[v] = {"dwell_s": dwell * 1e-6}
    np.save(out / "labels" / f"{roi}.npy", carbide)
    return {
        "roi": roi, "specimen": f"syn{spec:03d}", "views": views,
        "crop_yxhw": [0, 0, side, side], "original_hw": [side, side], "split": split,
        "oracle": {"regime": regime, "state": state, "fraction": float(carbide.mean()),
                   "contrast_bse": float(c_bse), "contrast_se": float(sign * c_se),
                   "noise_at_1us": float(noise)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=Path("synthetic_hcci_v2"))
    p.add_argument("--specimens", type=int, default=260)
    p.add_argument("--mix", choices=("default", "equal"), default="default", help="difficulty mix")
    p.add_argument("--side", type=int, default=512)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    index = a.output / "index.json"
    if index.exists():
        p.error(f"{a.output} already holds a dataset; choose another --output")
    for d in ("images", "labels"):
        (a.output / d).mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(a.seed).permutation(a.specimens)
    split = {int(s): "train" if i < .7 * a.specimens else "val" if i < .9 * a.specimens else "test"
             for i, s in enumerate(order)}
    jobs = [(a.output, a.seed, s, r, a.side, split[s], a.mix) for s in range(a.specimens) for r in range(4)]
    with ProcessPoolExecutor(a.workers) as ex:
        regions = list(ex.map(make_region, jobs))
    index.write_text(json.dumps({"synthetic": True, "regions": regions}, indent=1) + "\n")
    print(f"{len(regions)} regions, {4 * len(regions)} images in {a.output}. Synthetic; not experimental evidence.")


if __name__ == "__main__":
    main()
