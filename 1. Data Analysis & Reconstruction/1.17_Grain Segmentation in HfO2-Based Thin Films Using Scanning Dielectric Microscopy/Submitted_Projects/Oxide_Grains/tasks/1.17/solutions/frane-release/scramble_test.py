"""Surrogate-data falsification for an image grain counter.

A positive verdict means that the counter distinguishes this image from matched
random controls. It does NOT establish that its regions are physical grains.
"""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.morphology import h_maxima
from skimage.segmentation import watershed, find_boundaries

METHODS = {
    "hmax": (.25, .5, 1.0),
    "spacing": (6, 12, 20),
    "threshold": (6, 12, 20),
    "log": (3, 6, 10),
    "intercept": (6, 12, 20),
    "autocorr": (0, 1.2, 2.4),
}


def standardize(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("image must be a finite 2D array")
    sd = float(a.std())
    return (a - np.median(a)) / sd if sd > 0 else np.zeros_like(a)


def phase_surrogate(a, rng):
    """Preserve the complete discrete Fourier magnitude (hence power spectrum)."""
    a = np.asarray(a, float)
    f = np.fft.fft2(a - a.mean())
    phase = np.angle(np.fft.fft2(rng.normal(size=a.shape)))
    return np.fft.ifft2(np.abs(f) * np.exp(1j * phase)).real + a.mean()


def iaaft_surrogate(a, rng, iterations=25):
    """Iterative amplitude-adjusted Fourier surrogate (Schreiber & Schmitz 1996)."""
    a = np.asarray(a, float)
    target = np.abs(np.fft.fft2(a - a.mean()))
    sorted_a = np.sort(a.ravel())
    x = phase_surrogate(a, rng)
    for _ in range(iterations):
        f = np.fft.fft2(x - x.mean())
        x = np.fft.ifft2(target * np.exp(1j * np.angle(f))).real
        order = np.argsort(x.ravel())
        flat = np.empty(x.size, float)
        flat[order] = sorted_a
        x = flat.reshape(a.shape)
    rel = float(np.linalg.norm(np.abs(np.fft.fft2(x-x.mean())) - target) / max(np.linalg.norm(target), 1e-12))
    return x, rel


def _markers(sm, spacing, mask=None):
    coords = peak_local_max(sm, min_distance=int(spacing), exclude_border=False, labels=mask)
    out = np.zeros(sm.shape, np.int32)
    if coords.size:
        out[tuple(coords.T)] = np.arange(1, len(coords)+1)
    return out


def _interior_count(labels):
    if labels.max() < 1:
        return 0
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    ids = np.unique(labels)
    return int(np.sum((ids > 0) & ~np.isin(ids, border)))


def segmentation(a, method="spacing", setting=12):
    z = standardize(a)
    sm = ndi.gaussian_filter(z, 1.2)
    if method == "hmax":
        mask = h_maxima(sm, float(setting))
        markers, _ = ndi.label(mask)
        return watershed(-sm, markers).astype(np.int32) if markers.max() else markers.astype(np.int32)
    if method == "spacing":
        markers = _markers(sm, setting)
        return watershed(-sm, markers).astype(np.int32) if markers.max() else markers
    if method == "threshold":
        binary = sm > threshold_otsu(sm)
        dist = ndi.distance_transform_edt(binary)
        markers = _markers(dist, setting, binary.astype(np.uint8))
        return watershed(-dist, markers, mask=binary).astype(np.int32) if markers.max() else markers
    raise ValueError(f"{method} has no instance segmentation")


def _autocorr_length(z, sigma):
    if sigma:
        z = ndi.gaussian_filter(z, sigma)
    z = z - z.mean()
    f = np.fft.fft2(z)
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(f)**2).real)
    c = ac[ac.shape[0]//2, ac.shape[1]//2]
    if c <= 0:
        return float(min(z.shape))
    ac /= c
    cy, cx = np.array(ac.shape)//2
    yy, xx = np.ogrid[:ac.shape[0], :ac.shape[1]]
    r = np.hypot(yy-cy, xx-cx).astype(np.int16)
    limit = min(z.shape)//4
    sums = np.bincount(r.ravel(), weights=ac.ravel(), minlength=limit+1)
    n = np.bincount(r.ravel(), minlength=limit+1)
    radial = sums[:limit+1] / np.maximum(n[:limit+1], 1)
    hit = np.flatnonzero(radial < np.exp(-1))
    return float(hit[0]) if len(hit) else float(limit)


def count_method(a, method="spacing", setting=12):
    z = standardize(a)
    if method in ("hmax", "spacing", "threshold"):
        return float(_interior_count(segmentation(z, method, setting)))
    sm = ndi.gaussian_filter(z, 1.2)
    if method == "log":
        s = float(setting)
        response = -s*s*ndi.gaussian_laplace(sm, s)
        coords = peak_local_max(response, min_distance=max(2, int(round(s))), threshold_abs=max(0.1, float(np.percentile(response, 95))), exclude_border=int(round(s)))
        return float(len(coords))
    if method == "intercept":
        binary = sm > threshold_otsu(sm)
        step = int(setting)
        runs = []
        for line in list(binary[step//2::step, :]) + list(binary[:, step//2::step].T):
            change = np.flatnonzero(np.diff(np.r_[False, line, False]))
            runs.extend((change[1::2] - change[::2]).tolist())
        chord = float(np.mean(runs)) if runs else float(max(a.shape))
        return float(a.size / (np.pi * (max(chord, 1)/2)**2))
    if method == "autocorr":
        length = _autocorr_length(z, float(setting))
        return float(a.size / (np.pi * max(length, 1)**2))
    raise ValueError(f"unknown method {method}")


def _score_matrix(values):
    """Rows: real, then twins. Columns: prespecified counter/settings."""
    v = np.log1p(np.asarray(values, float))
    scores = np.zeros(v.shape)
    for i in range(len(v)):
        ref = v[1:] if i == 0 else np.delete(v[1:], i-1, axis=0)
        med = np.median(ref, axis=0)
        mad = 1.4826 * np.median(np.abs(ref-med), axis=0)
        scores[i] = np.abs(v[i]-med) / np.maximum(mad, .05)
    return scores


def empirical_test(values):
    scores = _score_matrix(values)
    maxima = scores.max(axis=1)
    p = float((1 + (maxima[1:] >= maxima[0]).sum()) / len(maxima))
    med = np.median(values[1:], axis=0)
    setting_share = []
    for j in range(0, values.shape[1], 3):
        x = np.log1p(values[:, j:j+3])
        grand = x.mean()
        ss_setting = len(x) * ((x.mean(axis=0)-grand)**2).sum()
        ss_total = ((x-grand)**2).sum()
        setting_share.append(float(ss_setting/ss_total) if ss_total > 0 else 0.0)
    return {"p":p, "max_D":float(maxima[0]), "D_by_setting":scores[0].tolist(),
            "null_median":med.tolist(), "setting_share_by_method":setting_share,
            "real":np.asarray(values[0]).tolist()}


def bh_q(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n, float)
    q[order] = np.minimum.accumulate((p[order] * n / np.arange(1,n+1))[::-1])[::-1]
    return np.minimum(q, 1)


def by_q(p):
    return np.minimum(1, bh_q(p) * np.sum(1/np.arange(1,len(p)+1)))


def scramble_test(image, counter, n=40, seed=117, alpha=.025):
    """Run a user counter on real image and two surrogate families; return verdict.

    `counter(image)` must return one nonnegative finite scalar. The verdict checks
    the count against controls; it cannot validate an unlabeled boundary map.
    """
    a = np.asarray(image, float)
    standardize(a)
    rng = np.random.default_rng(seed)
    real = float(counter(a))
    if not np.isfinite(real) or real < 0: raise ValueError("counter must return a finite nonnegative count")
    out = {"real_count":real, "surrogates":{}, "alpha_each":alpha}
    for family in ("phase", "iaaft"):
        vals = np.empty((n+1, 1), float); vals[0,0] = real
        errors = []
        for i in range(n):
            if family == "phase": twin = phase_surrogate(a, rng)
            else:
                twin, error = iaaft_surrogate(a, rng)
                errors.append(error)
            vals[i+1,0] = counter(twin)
        if not np.isfinite(vals).all() or (vals < 0).any(): raise ValueError("counter returned invalid surrogate counts")
        result = empirical_test(vals)
        result["counts"] = vals[1:,0].tolist()
        if errors: result["median_spectrum_relative_error"] = float(np.median(errors))
        out["surrogates"][family] = result
    out["verdict"] = "distinguishable from both controls" if all(out["surrogates"][k]["p"] <= alpha for k in ("phase","iaaft")) else "not supported"
    return out


def _load_image(path):
    path = Path(path)
    if path.suffix.lower() == ".npy": return np.load(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        from park import load_park
        try: return load_park(str(path))[0]
        except (KeyError, ValueError):
            import tifffile
            return tifffile.imread(path)
    raise ValueError("image must be .npy, .tif, or .tiff")


def main():
    parser = argparse.ArgumentParser(description="Check whether a grain count beats scrambled twins")
    parser.add_argument("image", help=".npy or .tiff image")
    parser.add_argument("--counter", default="spacing:12", help="method:setting or module:function")
    parser.add_argument("--out", default="scramble_result", help="output prefix")
    parser.add_argument("--n", type=int, default=40)
    args = parser.parse_args()
    a = _load_image(args.image)
    if ":" in args.counter and args.counter.split(":")[0] in METHODS:
        method, setting = args.counter.split(":")
        counter = lambda x: count_method(x, method, float(setting))
    else:
        module, func = args.counter.split(":")
        counter = getattr(importlib.import_module(module),func)
    result = scramble_test(a, counter, n=args.n)
    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(result, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1,3,figsize=(10,3.4))
    ax[0].imshow(a,cmap="gray"); ax[0].set_title("Input image"); ax[0].axis("off")
    for i,family in enumerate(("phase","iaaft"),1):
        r = result["surrogates"][family]
        ax[i].hist(r["counts"],bins=12,color="#93a9b5")
        ax[i].axvline(r["real"][0],color="#b42318",lw=2)
        ax[i].set_title(f"{family}: p={r['p']:.3f}")
        ax[i].set_xlabel("Counter output")
    fig.suptitle(result["verdict"])
    fig.tight_layout(); fig.savefig(out.with_suffix(".png"),dpi=140); plt.close(fig)
    print(json.dumps({"verdict":result["verdict"],"real_count":result["real_count"],"phase_p":result["surrogates"]["phase"]["p"],"iaaft_p":result["surrogates"]["iaaft"]["p"],"json":str(out.with_suffix('.json')),"picture":str(out.with_suffix('.png'))}))

if __name__ == "__main__": main()
