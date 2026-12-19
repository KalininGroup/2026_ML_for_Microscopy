"""Checks on real tissue that need no expert: does the result survive things that should not matter?

    python -m laminascope.validate --images TEM_nxs_files --stack "SBFSEM TIF_Files" --out validation.json

1. Brush: the annotation is made thinner, wider and shifted sideways (20 nm along each axis, about 28 nm in
   all, and twice that). The thickness should not follow. Thinner and wider bands keep the same centre
   line, and the search no longer uses the band width, so those two agree almost by construction; the
   shifted bands are the real test.
2. Magnification: a fine image is binned 2 x 2 and measured again. The thickness should stay the same.
3. Erased stretches: on stretches where the lamina was measured, the band is painted over with surrounding
   texture. The program should report each as a gap or possible gap, at about the right length.
4. Neighbouring slices: in a stack, the same piece of membrane is measured in adjacent slices. The two
   values should agree.

These show whether the measurement is stable and whether missing membrane is noticed. They cannot show that
a thickness is *correct*: that needs an independent measurement.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy import ndimage as ndi

from .analysis import analyse
from .config import Params
from .io import is_annotated_name, list_stack, load_image, load_stack
from .ribbon import runs


def _med(res):
    return res.summary["thickness_median_nm"]


def brush_check(img, mask, px, p, base=None) -> dict:
    base = base or analyse(img, mask, px, p)
    it = lambda nm: max(1, int(round(nm / px)))
    k = it(20.0)
    variants = {"30 nm thinner": ndi.binary_erosion(mask, iterations=it(15.0)),
                "40 nm wider": ndi.binary_dilation(mask, iterations=it(20.0)),
                "80 nm wider": ndi.binary_dilation(mask, iterations=it(40.0)),
                "shifted 20 nm": np.roll(np.roll(mask, k, 0), k, 1),
                "shifted 40 nm": np.roll(np.roll(mask, 2 * k, 0), 2 * k, 1)}
    out = {"baseline_nm": _med(base), "variants": {}}
    for name, m in variants.items():
        if m.sum() < 0.2 * mask.sum():
            continue
        r = analyse(img, m, px, p)
        out["variants"][name] = {"median_nm": _med(r), "measured_pct": r.summary["measured_fraction_pct"]}
    devs = [abs(v["median_nm"] - out["baseline_nm"]) for v in out["variants"].values() if np.isfinite(v["median_nm"])]
    out["max_change_nm"] = float(max(devs)) if devs else float("nan")
    return out


def bin_check(img, mask, px, p, base=None, factor: int = 2) -> dict | None:
    if px * factor > 8.0:
        return None
    base = base or analyse(img, mask, px, p)
    H, W = (img.shape[0] // factor) * factor, (img.shape[1] // factor) * factor
    small = img[:H, :W].astype(np.float32).reshape(H // factor, factor, W // factor, factor).mean((1, 3))
    msmall = mask[:H, :W].reshape(H // factor, factor, W // factor, factor).any((1, 3))
    r = analyse(small, msmall, px * factor, p)
    return {"native_px_nm": px, "binned_px_nm": px * factor, "native_nm": _med(base), "binned_nm": _med(r),
            "change_nm": float(_med(r) - _med(base)), "native_measured_pct": base.summary["measured_fraction_pct"],
            "binned_measured_pct": r.summary["measured_fraction_pct"]}


def erase_check(img, mask, px, p, base=None, n_max: int = 6, length_nm: float = 400.0, seed: int = 0) -> dict:
    base = base or analyse(img, mask, px, p)
    rng = np.random.default_rng(seed)
    cand = []
    for rb in base.ribbons:
        ds = max(rb.path.step_nm, 1e-6)
        for a, b in runs(rb.resolved):
            if (b - a) * ds >= length_nm + 500.0:
                cand.append(((b - a) * ds, rb, a, b))
    cand.sort(key=lambda c: -c[0])
    out_img = img.astype(np.float32).copy()
    H, W = img.shape
    chosen, per_path = [], {}
    for _, rb, a, b in cand:
        if len(chosen) >= n_max or per_path.get(rb.path.id, 0) >= 2:
            continue
        ds = max(rb.path.step_nm, 1e-6)
        n = int(round(length_nm / ds))
        i0 = (a + b - n) // 2
        i1 = i0 + n
        path = rb.path
        feather = 25.0                                  # nm over which the replaced patch fades into the picture
        reach = float(np.nanmax(np.abs(np.concatenate([rb.left_nm[i0:i1], rb.right_nm[i0:i1]])))) + 40.0 + 2 * feather
        # dense sampling of the stretch (target) and of two strips beside it (source of replacement texture)
        ss = np.linspace(i0, i1 - 1, int((i1 - i0) * ds / px * 2) + 2)
        cy, cx = np.interp(ss, np.arange(len(path.yx)), path.yx[:, 0]), np.interp(ss, np.arange(len(path.yx)), path.yx[:, 1])
        ny, nx = np.interp(ss, np.arange(len(path.yx)), path.normal[:, 0]), np.interp(ss, np.arange(len(path.yx)), path.normal[:, 1])

        def pixels(t0, t1):
            t = np.arange(t0, t1, 0.5 * px) / px
            yy = np.round(cy[:, None] + ny[:, None] * t[None, :]).astype(int).ravel()
            xx = np.round(cx[:, None] + nx[:, None] * t[None, :]).astype(int).ravel()
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            return np.unique(np.stack([yy[ok], xx[ok]], 1), axis=0)

        tgt = pixels(-reach, reach)
        src = np.vstack([pixels(reach + 60.0, 3 * reach + 60.0), pixels(-3 * reach - 60.0, -reach - 60.0)])
        if len(tgt) < 20 or len(src) < 20:
            continue
        pick = src[rng.integers(len(src), size=len(tgt))]
        y0, y1 = max(tgt[:, 0].min() - 2, 0), min(tgt[:, 0].max() + 3, H)
        x0, x1 = max(tgt[:, 1].min() - 2, 0), min(tgt[:, 1].max() + 3, W)
        patch = out_img[y0:y1, x0:x1].copy()
        region = np.zeros(patch.shape, np.float32)
        patch[tgt[:, 0] - y0, tgt[:, 1] - x0] = img[pick[:, 0], pick[:, 1]]
        region[tgt[:, 0] - y0, tgt[:, 1] - x0] = 1.0
        patch = ndi.gaussian_filter(patch, 0.8)
        # fade in over a few tens of nm: a hard seam running along the membrane would itself look like an edge
        w = np.clip(ndi.gaussian_filter(ndi.binary_erosion(region > 0, iterations=max(1, int(feather / px))).astype(np.float32),
                                        feather / px / 2), 0, 1)
        out_img[y0:y1, x0:x1] = out_img[y0:y1, x0:x1] * (1 - w) + patch * w
        chosen.append((path.id, float(path.s_nm[i0]), float(path.s_nm[i1 - 1])))
        per_path[path.id] = per_path.get(path.id, 0) + 1
    if not chosen:
        return {"n": 0, "found": 0, "lengths_nm": [], "true_length_nm": length_nm}
    r = analyse(np.clip(out_img, 0, 255), mask, px, p)
    found, lengths = 0, []
    for pid, s0, s1 in chosen:
        best = 0.0
        covered = 0.0
        for f in r.flags:
            if f.path_id == pid and f.kind in ("gap", "uncertain_gap") and f.s1_nm > f.s0_nm:
                ov = min(f.s1_nm, s1) - max(f.s0_nm, s0)
                if ov > 0:
                    covered += ov
                    best = max(best, f.length_nm)
        if covered >= 0.5 * (s1 - s0):
            found += 1
            lengths.append(best)
    return {"n": len(chosen), "found": found, "lengths_nm": lengths, "true_length_nm": length_nm}


def stack_check(folder: str, p: Params) -> dict | None:
    from .volume import analyse_stack
    ims = load_stack(list_stack(folder))
    seeds = [i for i, im in enumerate(ims) if im.mask is not None]
    if len(ims) < 2 or not seeds or not ims[0].px_nm:
        return None
    vol = analyse_stack([im.data for im in ims], ims[0].px_nm, seeds[0], ims[seeds[0]].mask, p)
    a_all, b_all = [], []
    for i in range(len(vol.slices) - 1):
        for rb in vol.slices[i].ribbons:
            other = vol.slices[i + 1].ribbon(rb.path.id)
            if other is None:
                continue
            n = min(len(rb.thickness_nm), len(other.thickness_nm))
            a, b = rb.thickness_nm[:n], other.thickness_nm[:n]
            ok = np.isfinite(a) & np.isfinite(b)
            a_all.append(a[ok])
            b_all.append(b[ok])
    a, b = np.concatenate(a_all), np.concatenate(b_all)
    if len(a) < 20:
        return {"n_points": int(len(a))}
    return {"n_points": int(len(a)), "median_nm": float(np.median(a)), "median_abs_difference_nm": float(np.median(np.abs(a - b))),
            "correlation": float(np.corrcoef(a, b)[0, 1]), "measured_pct": vol.summary["measured_fraction_pct"],
            "n_slices": len(vol.slices)}


def run(images: str | None, stack: str | None, p: Params | None = None, say=print) -> dict:
    p = p or Params()
    report = {"images": {}, "stack": None}
    files = sorted(f for f in glob.glob(os.path.join(images, "*")) if is_annotated_name(f) and f.lower().endswith((".nxs", ".tif", ".tiff"))) if images else []
    for f in files:
        im = load_image(f)
        if im.mask is None or not im.px_nm:
            continue
        say(f"checking {im.name} …")
        base = analyse(im.data, im.mask, im.px_nm, p)
        report["images"][im.name] = {"px_nm": im.px_nm, "brush": brush_check(im.data, im.mask, im.px_nm, p, base),
                                     "binning": bin_check(im.data, im.mask, im.px_nm, p, base),
                                     "erased": erase_check(im.data, im.mask, im.px_nm, p, base)}
    if stack:
        say("checking the stack …")
        report["stack"] = stack_check(stack, p)
    report["summary"] = summarise(report)
    return report


def summarise(report: dict) -> dict:
    im = report["images"]
    brush = [v["brush"]["max_change_nm"] for v in im.values() if np.isfinite(v["brush"]["max_change_nm"])]
    rel = [100 * v["brush"]["max_change_nm"] / v["brush"]["baseline_nm"] for v in im.values()
           if np.isfinite(v["brush"]["max_change_nm"]) and v["brush"]["baseline_nm"] > 0]
    bins = [v["binning"]["change_nm"] for v in im.values() if v["binning"] and np.isfinite(v["binning"]["change_nm"])]
    n = sum(v["erased"]["n"] for v in im.values())
    found = sum(v["erased"]["found"] for v in im.values())
    lengths = [x for v in im.values() for x in v["erased"]["lengths_nm"]]
    s = {"n_images": len(im),
         "brush_max_change_nm_median": float(np.median(brush)) if brush else None,
         "brush_max_change_nm_worst": float(max(brush)) if brush else None,
         "brush_max_change_pct_median": float(np.median(rel)) if rel else None,
         "binning_n_images": len(bins),
         "binning_change_nm_median_abs": float(np.median(np.abs(bins))) if bins else None,
         "binning_change_nm_worst": float(max(bins, key=abs)) if bins else None,
         "erased_n": n, "erased_found": found,
         "erased_reported_length_nm_median": float(np.median(lengths)) if lengths else None}
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", help="folder with annotated images")
    ap.add_argument("--stack", help="folder with the slices of one stack")
    ap.add_argument("--out", default="validation.json")
    a = ap.parse_args()
    rep = run(a.images, a.stack)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(f"\n{'image':<14}{'px':>6}{'baseline':>10}{'brush max change':>18}{'binned 2x':>11}{'erased found':>14}")
    for name, v in rep["images"].items():
        b = v["binning"]
        binned = "%+.0f nm" % b["change_nm"] if b else "n/a"
        print(f"{name[-13:]:<14}{v['px_nm']:>6.2f}{v['brush']['baseline_nm']:>8.0f} nm{v['brush']['max_change_nm']:>15.0f} nm"
              f"{binned:>11}{v['erased']['found']:>9} of {v['erased']['n']}")
    print(json.dumps({"summary": rep["summary"], "stack": rep["stack"]}, indent=1, default=float))
    print("written:", a.out)


if __name__ == "__main__":
    main()
