"""Inversion and band width, tested on pictures with a known answer and then on the kidney image.

Criteria: results/other_organs/criteria_one_band.json. Seeds fixed (0).
  python one_band_test_v1.py          -> results/other_organs/one_band_test.json, .log
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import core  # noqa: E402
import other_membranes as O  # noqa: E402
from profile_check import OUT  # noqa: E402

RES = OUT / "other_organs"
PX = 14500 / 2200
FIELD, LIGHT_NM, MEMBRANE_NM = 2400.0, 40.0, 14.0
WIDTHS = (60.0, 90.0, 120.0, 180.0)


def log(msg):
    """time + message -> stdout and results/other_organs/one_band_test.log; no formula."""
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(RES / "one_band_test.log", "a") as f:
        f.write(line + "\n")


def centre(x):
    """True centre line: y_c(x) = 1200 + 300 sin(2 pi x / 2600), nm."""
    return 1200 + 300 * np.sin(2 * np.pi * x / 2600)


def picture(width, condition, rng):
    """Brightness across the band at signed distance d from the centre line (nm):

    |d| < w/2: 70 (dark band);  w/2 .. w/2+40: 125 (light zone);  next 14 nm: 90 (cell membrane);
    further: 112 on one side, 150 on the other; blurred by 7 nm FWHM; plus grain (white noise
    smoothed over 13 nm, SD 18) and pixel noise SD 4; 3 x 3 supersampled; 8 bit.
    """
    n = int(round(FIELD / PX))
    sub = (np.arange(3 * n) + 0.5) * PX / 3
    X, Y = np.meshgrid(sub, sub)
    slope = 300 * 2 * np.pi / 2600 * np.cos(2 * np.pi * X / 2600)
    d = (Y - centre(X)) / np.sqrt(1 + slope ** 2)
    a, b = width / 2, width / 2 + LIGHT_NM
    far = np.where(d > 0, 112.0, 150.0)
    v = np.where(np.abs(d) < a, 70.0, np.where(np.abs(d) < b, 125.0,
                 np.where(np.abs(d) < b + MEMBRANE_NM, 90.0, far)))
    if condition == "one light zone missing":
        v = np.where((d <= -a) & (d > -b), far, v)
    if condition == "faint":
        v = 110 + (v - 110) * 0.5
    v = ndi.gaussian_filter(v, 7 / 2.355 / (PX / 3))
    img = v.reshape(n, 3, n, 3).mean((1, 3))
    grain = ndi.gaussian_filter(rng.normal(0, 1, (n, n)), 13 / PX)
    img += grain / grain.std() * (26 if condition == "strong grain" else 18)
    img += rng.normal(0, 4, (n, n))
    x = np.arange(300, FIELD - 300, 100.0)
    return np.clip(np.round(img), 0, 255), [np.c_[x, centre(x)] / PX - 0.5]


def synthetic():
    """Per method, width and condition: read share and median |estimate - truth|; truth is w for the
    band method and w + 40 nm for inversion (centre to centre of the light zones)."""
    rows = []
    for condition in ("standard", "faint", "strong grain", "one light zone missing", "line wobbles"):
        for width in WIDTHS:
            img, lines = picture(width, condition, np.random.default_rng([0, int(width)]))
            if condition == "line wobbles":            # a hand-drawn line is never exact
                q = lines[0].copy()
                q[:, 1] += 20 / PX * np.random.default_rng([1, int(width)]).uniform(-1, 1, len(q))
                lines = [q]
            r = O.inverted(img, PX, lines)
            b = O.band_width(img, core.measure_lines(img, PX, lines))
            for method, value, used, truth in (("inversion", r["sep_nm"], r["used"], width + LIGHT_NM),
                                               ("band", b["width"], b["used"], width)):
                err = value[used] - truth
                rows.append(dict(method=method, condition=condition, width_nm=width, truth_nm=truth,
                                 read=float(used.mean()), n=len(used),
                                 median_nm=float(np.median(value[used])) if used.any() else None,
                                 bias_nm=float(np.median(err)) if used.any() else None,
                                 abs_err_nm=float(np.median(np.abs(err))) if used.any() else None))
                log(f"{method:9s} {condition:22s} w={width:.0f}: read {rows[-1]['read']:.2f} median "
                    f"{rows[-1]['median_nm']} truth {truth:.0f} abs err {rows[-1]['abs_err_nm']}")
    return rows


def random_lines(templates, shape, rng):
    """Each real line rotated by a random angle and moved, kept only if it stays inside the image
    and every point is more than 400 nm from every real line."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.vstack(templates))
    out = []
    for line in templates:
        dense = line - line.mean(0)
        for _ in range(5000):
            t = rng.uniform(0, 2 * np.pi)
            q = dense @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
            q = q + rng.uniform(0, [shape[1], shape[0]])
            if (q.min() > 30 and q[:, 0].max() < shape[1] - 30 and q[:, 1].max() < shape[0] - 30
                    and tree.query(q)[0].min() * PX > 400):
                out.append(q)
                break
    return out


def kidney():
    """Both methods on the drawn lines, on the lines shifted +/-20 nm along their normal, and on
    three sets of random lines."""
    path = OUT.parent / "data/other_organs/wellcome_B0008764/B0008764_mouse_glomerulus.jpg"
    img = np.asarray(Image.open(path).convert("L"), float)
    lines = [np.array(l) for l in json.loads((RES / "kidney_lines_by_claude.json").read_text())]

    def shifted(line, nm):
        d = np.gradient(line, axis=0)
        return line + nm / PX * np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]

    sets = [("drawn", lines), ("shifted +20 nm", [shifted(l, 20) for l in lines]),
            ("shifted -20 nm", [shifted(l, -20) for l in lines])]
    sets += [(f"random {k}", random_lines(lines, img.shape, np.random.default_rng([0, k])))
             for k in range(3)]
    # added after the shifted lines moved the answer: each set centred on the band first
    centred = lambda ls: [O.centre_on_band(img, PX, l) for l in ls]
    sets += [(f"centred, {name}", centred(ls)) for name, ls in list(sets)]
    sets += [(f"centred, shifted {d:+d} nm", centred([shifted(l, d) for l in lines])) for d in (40, -40)]
    rows = []
    for name, ls in sets:
        r = O.inverted(img, PX, ls)
        b = O.band_width(img, core.measure_lines(img, PX, ls))
        for method, value, used in (("inversion", r["sep_nm"], r["used"]), ("band", b["width"], b["used"])):
            q = np.percentile(value[used], [25, 50, 75])
            rows.append(dict(method=method, lines=name, n_lines=len(ls), read=float(used.mean()),
                             median_nm=float(q[1]), iqr_nm=float(q[2] - q[0])))
            log(f"kidney {method:9s} {name:15s} ({len(ls)} lines): read {used.mean():.2f} median "
                f"{q[1]:.0f} iqr {q[2] - q[0]:.0f}")
    return rows


def main():
    """Synthetic first, then the kidney; apply the written pass mark."""
    log(f"start px={PX:.3f} widths={WIDTHS}")
    out = dict(synthetic=synthetic(), kidney=kidney())
    out["usable"] = {m: all(r["read"] >= 0.6 and r["abs_err_nm"] is not None and r["abs_err_nm"] <= 13
                            for r in out["synthetic"]
                            if r["method"] == m and r["condition"] == "standard")
                     for m in ("inversion", "band")}
    (RES / "one_band_test.json").write_text(json.dumps(out, indent=1))
    log(f"end usable={out['usable']}")


if __name__ == "__main__":
    main()
