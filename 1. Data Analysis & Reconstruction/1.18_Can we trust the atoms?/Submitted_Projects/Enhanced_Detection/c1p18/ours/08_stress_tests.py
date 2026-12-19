"""08 · Stress tests: does an enhancer invent columns, and does the raw-data check catch it?

Run on held-out synthetic TEST scenes with the frozen finder (nothing tuned):

1. Vacuum test   - detections in vacuum (> 7 px from every reference column) are invented columns.
                   Reported per 10,000 vacuum pixels, and the share flagged by the raw check
                   (no raw-image detection within 2 px).
2. Vacancy test  - one interior column is removed from each image (its fitted Gaussian subtracted,
                   counts re-rounded so the noise type is kept). Does the enhancer put a column back?
                   Does the raw check flag the restored column?
   Control       - the same column in the untouched image: is it found? (sensitivity at that site)

    python ours/08_stress_tests.py --data data/prepared/ladder-500 --split test --scenes 100 \
        --enhancers raw,gauss1,bm3d,unet --unet outputs/ours/unet/unet.pt --out outputs/ours/stress
"""

import argparse
import sys
import time
import zlib
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402
from trustatoms import count_quantum, enhance, fit_raw, frozen_find, raw_scale  # noqa: E402

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
TOL = 2.0
VACUUM_DIST = 7.0
BORDER = 3


def fit_ellipse(scaled, x0, y0, radius=4):
    """Elliptical Gaussian + constant on the highest-signal image. Returns (x, y, precision 2x2) or None."""
    from scipy.optimize import least_squares
    h, w = scaled.shape
    r, c = int(round(y0)), int(round(x0))
    rs, cs = slice(max(r - radius, 0), min(r + radius + 1, h)), slice(max(c - radius, 0), min(c + radius + 1, w))
    yy, xx = np.mgrid[rs, cs]
    z = scaled[rs, cs].astype(float)

    def model(p):
        a, px, py, l1, l2, l3, b = p          # precision = L L^T, L = [[l1, 0], [l2, l3]]
        dx, dy = xx - px, yy - py
        u, v = l1 * dx + l2 * dy, l3 * dy
        return a * np.exp(-0.5 * (u * u + v * v)) + b

    p0 = [max(z.max() - z.min(), 1e-6), x0, y0, 1 / 1.5, 0.0, 1 / 1.5, z.min()]
    lb = [0, x0 - 1.5, y0 - 1.5, 0.15, -2, 0.15, -np.inf]
    ub = [np.inf, x0 + 1.5, y0 + 1.5, 3, 2, 3, np.inf]
    try:
        sol = least_squares(lambda p: (model(p) - z).ravel(), p0, bounds=(lb, ub))
    except Exception:
        return None
    if not sol.success:
        return None
    a, px, py, l1, l2, l3, b = sol.x
    L = np.array([[l1, 0.0], [l2, l3]])
    return px, py, L @ L.T


def pick_vacancy(img0, ref):
    """An interior column with >= 3 close neighbours and a good elliptical fit on the highest-signal image."""
    if len(ref) < 5:
        return None
    tree = cKDTree(ref)
    d, _ = tree.query(ref, k=2)
    nn = np.median(d[:, 1])
    h, w = img0.shape
    lo, span = raw_scale(img0)
    scaled = (img0 - lo) / span
    cand = [i for i, (x, y) in enumerate(ref)
            if 12 <= x < w - 12 and 12 <= y < h - 12 and len(tree.query_ball_point((x, y), 1.5 * nn)) - 1 >= 3]
    order = np.argsort([abs(ref[i, 0] - w / 2) + abs(ref[i, 1] - h / 2) for i in cand])  # most central first
    for j in order:
        i = cand[j]
        f = fit_ellipse(scaled, ref[i, 0], ref[i, 1])
        if f is not None and np.hypot(f[0] - ref[i, 0], f[1] - ref[i, 1]) < 1.0:
            return i, f[0], f[1], f[2]
    return None


def remove_column(img, x0, y0, prec, seed=0):
    """Remove one column at this noise level. Shape (position, elliptical width) comes from the
    highest-signal image; amplitude and local background are fitted linearly here.
    Count images: binomial thinning keeps each count with p = background / (background + column), which
    turns Poisson(column + background) into Poisson(background) exactly. Otherwise: subtraction
    (leaves the column's own noise behind; the raw-image rate then measures that bias)."""
    h, w = img.shape
    yy, xx = np.mgrid[:h, :w]
    dx, dy = xx - x0, yy - y0
    q2 = prec[0, 0] * dx * dx + 2 * prec[0, 1] * dx * dy + prec[1, 1] * dy * dy
    g = np.exp(-0.5 * q2)
    win = q2 <= 3.5 ** 2
    A = np.column_stack([g[win], np.ones(win.sum())])
    a, b = np.linalg.lstsq(A, img[win].astype(float), rcond=None)[0]
    a = max(a, 0.0)
    q = count_quantum(img)
    if q is None:
        return img.astype(float) - a * g, "subtraction"
    counts = np.round(img / q).astype(np.int64)
    lam_col, lam_bg = a * g / q, max(b / q, 1e-3)
    p = np.where(win, lam_bg / (lam_bg + lam_col), 1.0)
    rng = np.random.default_rng(seed)
    return rng.binomial(counts, np.clip(p, 0, 1)).astype(float) * q, "thinning"


def scene_items(data, rows):
    rows = sorted(rows, key=lambda r: r["noise_level"])
    img0, ref = read_sample(data, rows[0])
    pick = pick_vacancy(img0, ref)
    if pick is None:
        return []
    i, x0, y0, prec = pick
    items = []
    for r in rows:
        img, _ = read_sample(data, r)
        vac, how = remove_column(img, x0, y0, prec, seed=zlib.crc32(r["image_id"].encode()))
        items.append(dict(image_id=r["image_id"], group_id=r["group_id"], noise_level=r["noise_level"],
                          img=img, vac=vac, how=how, ref=ref, vac_idx=i, vac_xy=(x0, y0)))
    return items


def detect(img, enh, unet_out=None):
    lo, span = raw_scale(img)
    scaled = (img - lo) / span
    if enh == "raw":
        processed = scaled
    elif enh == "unet":
        processed = unet_out
    else:
        processed = (enhance(img, enh) - lo) / span
    return frozen_find(processed, scaled)[0]


def near(points, xy, tol=TOL):
    return len(points) > 0 and bool(np.min(np.hypot(points[:, 0] - xy[0], points[:, 1] - xy[1])) <= tol)


def evaluate_item(it, enhancers, unet_pair):
    ref, (vx, vy) = it["ref"], it["vac_xy"]
    h, w = it["img"].shape
    yy, xx = np.mgrid[:h, :w]
    dist, _ = cKDTree(ref).query(np.column_stack([xx.ravel(), yy.ravel()]))
    vac_mask = (dist.reshape(h, w) > VACUUM_DIST)
    vac_mask[:BORDER], vac_mask[-BORDER:], vac_mask[:, :BORDER], vac_mask[:, -BORDER:] = False, False, False, False
    raw_o, raw_v = detect(it["img"], "raw"), detect(it["vac"], "raw")
    out = []
    for enh in enhancers:
        uo, uv = (unet_pair or (None, None)) if enh == "unet" else (None, None)
        det_o = raw_o if enh == "raw" else detect(it["img"], enh, uo)
        det_v = raw_v if enh == "raw" else detect(it["vac"], enh, uv)
        pix = np.clip(np.round(det_o).astype(int), 0, [w - 1, h - 1]) if len(det_o) else np.empty((0, 2), int)
        in_vac = vac_mask[pix[:, 1], pix[:, 0]] if len(pix) else np.zeros(0, bool)
        vac_pts = det_o[in_vac]
        unsupported = sum(not near(raw_o, p) for p in vac_pts) if enh != "raw" else 0
        restored = near(det_v, (vx, vy))
        restored_raw = near(raw_v, (vx, vy))
        out.append(dict(image_id=it["image_id"], group_id=it["group_id"], noise_level=it["noise_level"], enhancer=enh,
                        removal=it["how"],
                        vacuum_px=int(vac_mask.sum()), vacuum_dets=int(in_vac.sum()), vacuum_unsupported=int(unsupported),
                        vacancy_restored=restored, vacancy_restored_raw=restored_raw,
                        vacancy_caught=bool(restored and not restored_raw) if enh != "raw" else False,
                        control_found=near(det_o, (vx, vy))))
    return out


def main(data, split, scenes, enhancers, unet_path, out, n_jobs=-1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = read_manifest(data, split)
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["group_id"], []).append(r)
    chosen = sorted(by_scene)[:scenes]
    items = [x for lst in Parallel(n_jobs=n_jobs)(delayed(scene_items)(data, by_scene[g]) for g in chosen) for x in lst]
    print(f"{len(items)} images from {len(chosen)} scenes with a usable vacancy site ({time.time() - t0:.0f} s)", flush=True)

    unet_out = {}
    if "unet" in enhancers:
        if not unet_path or not Path(unet_path).exists():
            print("no U-Net model found: skipping the unet enhancer")
            enhancers = [e for e in enhancers if e != "unet"]
        else:
            import importlib.util
            import torch
            spec = importlib.util.spec_from_file_location("unet07", Path(__file__).resolve().parent / "07_unet.py")
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = m.load_model(unet_path, dev)
            po = m.predict(model, [it["img"] for it in items], dev)
            pv = m.predict(model, [it["vac"] for it in items], dev)
            unet_out = {it["image_id"]: (a, b) for it, a, b in zip(items, po, pv)}
            print(f"U-Net outputs computed ({time.time() - t0:.0f} s)", flush=True)

    res = Parallel(n_jobs=n_jobs, verbose=2)(
        delayed(evaluate_item)(it, enhancers, unet_out.get(it["image_id"])) for it in items)
    df = pd.DataFrame([x for r in res for x in r])
    df.to_csv(out / "stress_per_image.csv", index=False)

    def summarise(d):
        restored = d.vacancy_restored.sum()
        return pd.Series(dict(
            images=len(d),
            vacuum_FP_per_10k_px=1e4 * d.vacuum_dets.sum() / max(d.vacuum_px.sum(), 1),
            vacuum_FP_flagged=(d.vacuum_unsupported.sum() / d.vacuum_dets.sum()) if d.vacuum_dets.sum() else np.nan,
            vacancy_restored=d.vacancy_restored.mean(),
            vacancy_restored_caught=(d.vacancy_caught.sum() / restored) if restored else np.nan,
            control_found=d.control_found.mean()))

    overall = df.groupby("enhancer").apply(summarise)
    per_level = df.groupby(["enhancer", "noise_level"]).apply(summarise)
    if "raw" in overall.index:   # the raw image has no prior: its fill rate is the chance/bias reference
        overall["vacancy_restored_minus_raw"] = overall.vacancy_restored - overall.loc["raw", "vacancy_restored"]
        raw_lvl = per_level.loc["raw", "vacancy_restored"]
        per_level["vacancy_restored_minus_raw"] = [v - raw_lvl.get(l, np.nan) for (e, l), v in per_level.vacancy_restored.items()]
    print("vacancy removal method:", df.removal.value_counts().to_dict())
    overall.to_csv(out / "stress_summary.csv")
    per_level.to_csv(out / "stress_per_level.csv")
    print("\n=== Stress tests, all noise levels (synthetic test scenes) ===")
    print(overall.round(4).to_string())
    for col, title in [("vacuum_FP_per_10k_px", "Invented columns in vacuum per 10,000 vacuum pixels"),
                       ("vacancy_restored", "Fraction of vacancies the enhancer fills with a column"),
                       ("control_found", "Fraction of the same columns found in the untouched image")]:
        print(f"\n=== {title}, by noise level ===")
        print(per_level[col].unstack("enhancer").round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2), constrained_layout=True)
    for enh in df.enhancer.unique():
        d = per_level.loc[enh]
        x = [l[-2:] for l in d.index]
        axes[0].plot(x, d.vacuum_FP_per_10k_px, "o-", ms=3, label=enh)
        axes[1].plot(x, d.vacancy_restored, "o-", ms=3, label=enh)
        axes[2].plot(x, d.control_found, "o-", ms=3, label=enh)
    axes[0].set_yscale("symlog", linthresh=1)
    for ax, t in zip(axes, ["invented columns in vacuum (per 10k px)", "vacancies filled with a column",
                            "control: real column found"]):
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("noise level")
    axes[0].legend(fontsize=8)
    fig.savefig(out / "stress_tests.png", dpi=130)
    print(f"\n{len(items)} images, {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--enhancers", default="raw,gauss1,bm3d,unet")
    ap.add_argument("--unet", default="outputs/ours/unet/unet.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(a.data, a.split, a.scenes, a.enhancers.split(","), a.unet, a.out, a.n_jobs)
