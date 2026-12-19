"""Load one sample folder, rebuild height from BSD, find features and rank them.

    python pipeline.py data/brass
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from scipy import ndimage as ndi
from skimage.transform import resize
from sklearn.cluster import KMeans

# words we look for in file names. if yours are different, put a
# channels.json inside the sample folder, e.g. {"q1": "DetA", "q3": "DetC"}
# q1/q3 and q2/q4 must be opposite detectors
NAMES = {"q1": "bsd_NE.tif", "q3": "bsd_SW.tif", "q2": "bsd_NW.tif", "q4": "bsd_SE.tif",
         "afm": "afm_height_retrace_processed_feature_aligned_to_sem.npy"}


def read_image(path):
    if path.suffix == ".npy":
        img = np.load(path)
    elif path.suffix in (".tif", ".tiff"):
        img = tifffile.imread(path)
    else:
        img = np.array(Image.open(path).convert("F"))
    if img.ndim != 2:
        raise ValueError(f"{path.name} is not a single 2D image, shape {img.shape}")
    return img.astype(float)


def load(folder):
    folder = Path(folder)
    names = dict(NAMES)
    if (folder / "channels.json").exists():
        names.update(json.loads((folder / "channels.json").read_text()))

    files = [f for f in folder.rglob("*")
             if f.suffix in (".npy", ".tif", ".tiff", ".png") and "preview" not in f.name.lower()]
    # raw arrays first, pngs only if there is nothing better
    files.sort(key=lambda f: (f.suffix == ".png", f.name))

    data = {}
    for key, word in names.items():
        match = [f for f in files if word.lower() in f.name.lower()]
        if match:
            data[key] = read_image(match[0])
            print(f"{key:4s} <- {match[0].name}")

    missing = [k for k in ("q1", "q2", "q3", "q4", "afm") if k not in data]
    if missing:
        found = "\n  ".join(f.name for f in files) or "(nothing)"
        sys.exit(f"Missing {missing}. Set the names in channels.json. Files here:\n  {found}")

    shape = data["q1"].shape
    eds = {}
    for f in files:
        if f.name.startswith("eds_") and f.name.endswith("_map_on_sem_grid.npy"):
            try:
                eds[f.stem] = resize(np.nan_to_num(read_image(f)), shape, anti_aliasing=True)
            except ValueError:
                pass  # spectrum cube or rgb overlay, skip it
    for key in data:
        if data[key].shape != shape:
            data[key] = resize(data[key], shape, anti_aliasing=True)

    # aligned AFM doesn't cover the whole SEM frame, so cut everything to where it does
    good = np.isfinite(data["afm"])
    if not good.any():
        sys.exit("AFM file has no valid pixels")
    rows, cols = np.where(good)
    box = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    print(f"AFM covers {good.mean():.0%} of the frame")
    near = ndi.distance_transform_edt(~good[box], return_distances=False, return_indices=True)
    valid = good[box]
    afm = data["afm"][box][tuple(near)]
    yy, xx = np.indices(afm.shape)
    A = np.stack([xx[valid], yy[valid], np.ones(valid.sum())], axis=1)
    c = np.linalg.lstsq(A, afm[valid], rcond=None)[0]
    data["afm"] = afm - (c[0] * xx + c[1] * yy + c[2])
    data["valid"] = valid
    for key in ("q1", "q2", "q3", "q4"):
        data[key] = np.nan_to_num(data[key][box])
    data["eds"] = {k: v[box] for k, v in eds.items()}
    print("eds maps:", list(eds) or "none")
    return data


def zscore(a):
    return (a - a.mean()) / (a.std() + 1e-9)


def integrate(gx, gy):
    """Frankot-Chellappa. Mirror padding stops the edges wrapping around."""
    h, w = gx.shape
    gx = np.block([[gx, -gx[:, ::-1]], [gx[::-1], -gx[::-1, ::-1]]])
    gy = np.block([[gy, gy[:, ::-1]], [-gy[::-1], -gy[::-1, ::-1]]])
    u = 2 * np.pi * np.fft.fftfreq(2 * w)[None, :]
    v = 2 * np.pi * np.fft.fftfreq(2 * h)[:, None]
    denom = u**2 + v**2
    denom[0, 0] = 1
    z = (-1j * u * np.fft.fft2(gx) - 1j * v * np.fft.fft2(gy)) / denom
    z[0, 0] = 0
    return np.real(np.fft.ifft2(z))[:h, :w]


def bsd_height(d, afm):
    total = d["q1"] + d["q2"] + d["q3"] + d["q4"] + 1e-9
    a = (d["q1"] - d["q3"]) / total
    b = (d["q2"] - d["q4"]) / total
    a, b = ndi.gaussian_filter(a, 2), ndi.gaussian_filter(b, 2)
    X = np.stack([a.ravel(), b.ravel(), np.ones(a.size)], axis=1)

    # learn detector -> slope on the left half only, so the right half is a fair test.
    # this also means we don't need to know which way the quadrants face
    left = np.zeros(a.shape, bool)
    left[:, : a.shape[1] // 2] = True
    left &= ndi.binary_erosion(d["valid"], iterations=4)
    smooth = ndi.gaussian_filter(afm, 2)
    slopes = []
    for axis in (1, 0):
        target = np.gradient(smooth, axis=axis)
        coef = np.linalg.lstsq(X[left.ravel()], target[left], rcond=None)[0]
        slopes.append((X @ coef).reshape(a.shape))
    height = integrate(*slopes)
    return height - height.mean() + afm.mean()


def find_features(d, afm, height, n_top=5):
    total = d["q1"] + d["q2"] + d["q3"] + d["q4"]
    comp = zscore(ndi.gaussian_filter(total, 2))
    slope = zscore(ndi.gaussian_filter(np.hypot(*np.gradient(afm)), 2))
    layers = [comp, slope] + [zscore(ndi.gaussian_filter(m, 3)) for m in d["eds"].values()]

    X = np.stack([l.ravel() for l in layers], axis=1)
    groups = KMeans(3, n_init=5, random_state=0).fit_predict(X).reshape(afm.shape)
    background = np.bincount(groups.ravel()).argmax()

    error = np.abs((height - height.mean()) - (afm - afm.mean())) / (afm.std() + 1e-9)
    rows = []
    for g in range(3):
        if g == background:
            continue
        labels, _ = ndi.label(ndi.binary_opening(groups == g))
        for i, box in enumerate(ndi.find_objects(labels), 1):
            mask = labels[box] == i
            mask &= d["valid"][box]
            # tiny specks and half-the-image blobs are no use to an operator
            if not 0.001 * afm.size < mask.sum() < 0.2 * afm.size:
                continue
            c = abs(comp[box][mask].mean() - np.median(comp))
            s = max(slope[box][mask].mean(), 0)
            chem = max((abs(l[box][mask].mean()) for l in layers[2:]), default=0)
            err = error[box][mask].mean()

            composition = c > 0.7 or chem > 0.7
            shape = s > 0.7
            if composition and shape:
                kind, todo = "both", "AFM + EDS"
            elif composition:
                kind, todo = "composition", "longer EDS"
            elif shape:
                kind, todo = "shape", "high-res AFM"
            else:
                kind, todo = "unsure", "high-res AFM"

            score = max(c, s, chem) + (0.5 if kind == "unsure" else 0)
            evidence = f"BSD {c:.1f}, slope {s:.1f}" + (f", EDS {chem:.1f}" if d["eds"] else "")
            rows.append(dict(x=box[1].start, y=box[0].start,
                             w=box[1].stop - box[1].start, h=box[0].stop - box[0].start,
                             type=kind, next_step=todo, evidence=evidence,
                             height_error=round(float(err), 2), score=round(float(score), 2)))

    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).sort_values("score", ascending=False).head(n_top)
    table.insert(0, "rank", range(1, len(table) + 1))
    return table


def run(folder):
    d = load(folder)
    afm = d["afm"]
    height = bsd_height(d, afm)

    half = afm.shape[1] // 2
    test = d["valid"][:, half:]
    true, pred = afm[:, half:][test], height[:, half:][test]
    corr = float(np.corrcoef(true, pred)[0, 1])
    rmse = float(np.sqrt(np.mean(((true - true.mean()) - (pred - pred.mean())) ** 2)))
    # error of just guessing a flat surface, to see if we beat doing nothing
    flat = float(true.std())

    total = d["q1"] + d["q2"] + d["q3"] + d["q4"]
    return dict(afm=afm, height=height, bsd=total, table=find_features(d, afm, height),
                corr=corr, rmse=rmse, flat=flat, eds=list(d["eds"]))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    r = run(folder)
    out = Path("results") / folder.name
    out.mkdir(parents=True, exist_ok=True)
    r["table"].to_csv(out / "ranked.csv", index=False)
    np.save(out / "bsd_height.npy", r["height"])
    print(r["table"].to_string(index=False))
    print(f"\ntest half: correlation {r['corr']:.2f}, rmse {r['rmse']:.3g} (flat guess {r['flat']:.3g})")
