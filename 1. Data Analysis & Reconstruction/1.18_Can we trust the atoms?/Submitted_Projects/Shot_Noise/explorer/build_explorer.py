"""Build the interactive explorer: docs/index.html (one self-contained file).

Everything shown is computed here with the same code as the paper figures:
  * six held-out synthetic test scenes at all 12 dose levels: starter detections,
    5-sigma support test, joint fit, calibrated 95% error circles, certified verdict;
  * the digital-twin acquisition run: running-mean image, per-column 95% ellipses
    (single-image vs repeat-frame), and the agent's stopping decision.

    python explorer/build_explorer.py
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import twin_agent as AG  # noqa: E402
import twin_study as T  # noqa: E402
from atoms_challenge.metrics import match_coordinates  # noqa: E402
from make_hero import DATA, read_manifest, read_sample, trust  # noqa: E402

# Held-out test scenes. 00285 is the paper's hero image; 00301 is the starter's worst case
# (confidence 0.97 at dose level 9 while F1 is 0.70); the rest span small to large particles.
SCENES = ["particlelocseg-ladder-00285", "particlelocseg-ladder-00301", "particlelocseg-ladder-00233",
          "particlelocseg-ladder-00089", "particlelocseg-ladder-00370", "particlelocseg-ladder-00118"]


def png64(img, lo=1, hi=99.5):
    v0, v1 = np.percentile(img, lo), np.percentile(img, hi)
    u8 = (np.clip((img - v0) / (v1 - v0 + 1e-12), 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def tp_flags(xy, truth):
    flags = np.zeros(len(xy), bool)
    if len(xy) and len(truth):
        pairs, _ = match_coordinates(xy, truth)
        flags[pairs[:, 0]] = True
        return flags, pairs
    return flags, np.zeros((0, 2), int)


def f1(n_tp, n_det, n_true):
    p = n_tp / n_det if n_det else 0.0
    r = n_tp / n_true if n_true else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def r2(a):
    return np.round(np.asarray(a, float), 2).tolist()


def scene_block(scene, rows, tau):
    levels = []
    for row in sorted((r for r in rows if r["image_id"].startswith(scene + "-noise")), key=lambda r: r["image_id"]):
        image, truth = read_sample(DATA, row)
        raw, z, keep, xy, r95, conf = trust(image)
        tp_raw, _ = tp_flags(raw["xy"], truth)
        tp_fit, pairs = tp_flags(xy, truth)
        inside = int(sum(np.hypot(*(xy[i] - truth[j])) <= r95[i] for i, j in pairs))
        levels.append({
            "noise": row["image_id"][-2:],
            "png": png64(image),
            "truth": r2(truth),
            "starter": {"xy": r2(raw["xy"]), "tp": tp_raw.astype(int).tolist(),
                        "conf": round(float(raw["image_confidence"]), 3),
                        "f1": round(f1(tp_raw.sum(), len(tp_raw), len(truth)), 3)},
            "z": np.round(z, 1).tolist(),
            "keep": keep.astype(int).tolist(),
            "fit": {"xy": r2(xy), "r95": np.round(r95, 3).tolist(), "tp": tp_fit.astype(int).tolist(),
                    "f1": round(f1(tp_fit.sum(), len(tp_fit), len(truth)), 3), "inside": inside,
                    "matched": int(len(pairs))},
            "conf": round(conf, 3),
            "accept": bool(conf >= tau),
        })
        print(row["image_id"], len(raw["xy"]), int(keep.sum()), round(conf, 3))
    return {"id": scene.split("-")[-1], "levels": levels}


def ellipse_params(cov):
    lam, vec = np.linalg.eigh(cov)
    lam = np.maximum(lam, 0)
    a = np.sqrt(T.CHI2_95 * lam[:, 1])
    b = np.sqrt(T.CHI2_95 * lam[:, 0])
    ang = np.degrees(np.arctan2(vec[:, 1, 1], vec[:, 0, 1]))
    return a, b, ang


def twin_block(seed=3, crop=(112, 112, 40)):
    I0n = T.load_truth_image()
    truth = T.truth_positions(I0n, True)
    F = T.frames(I0n, 1.0, max(AG.CHECKINS), True, np.random.default_rng(seed))
    cx, cy, h = crop
    x0, y0 = cx - h, cy - h
    tin = (np.abs(truth[:, 0] - cx) < h) & (np.abs(truth[:, 1] - cy) < h)
    steps = []
    for k in AG.CHECKINS:
        r = T.analyse(F[:k])
        pairs, _ = match_coordinates(r["xy"], truth, 1.5)
        e = np.hypot(*(r["xy"][pairs[:, 0]] - truth[pairs[:, 1]]).T)
        claim_t = float(np.quantile(AG.r95_major(r["cov_rep"]), 0.9) * AG.PIXEL_A)
        claim_n = float(np.quantile(AG.r95_major(r["cov_naive"]), 0.9) * AG.PIXEL_A)
        sel = (np.abs(r["xy"][:, 0] - cx) < h) & (np.abs(r["xy"][:, 1] - cy) < h)
        at, bt, gt = ellipse_params(r["cov_rep"][sel])
        an, bn, gn = ellipse_params(r["cov_naive"][sel])
        img = F[:k].mean(0)[y0:y0 + 2 * h, x0:x0 + 2 * h]
        steps.append({
            "frames": k,
            "png": png64(img, 0.5, 99.8),
            "xy": r2(r["xy"][sel] - [x0, y0]),
            "trust": [r2(at * AG.PIXEL_A * 100), r2(bt * AG.PIXEL_A * 100), r2(gt)],   # pm
            "naive": [r2(an * AG.PIXEL_A * 100), r2(bn * AG.PIXEL_A * 100), r2(gn)],
            "claim_trust_pm": round(claim_t * 100, 2), "claim_naive_pm": round(claim_n * 100, 2),
            "actual_pm": round(float(np.quantile(e, 0.95) * AG.PIXEL_A * 100), 2),
            "within": round(float((e * AG.PIXEL_A <= 0.04).mean()), 3),
            "zmin": round(float(r["z"].min()), 1),
        })
        print("twin", k, round(claim_t * 100, 2), round(claim_n * 100, 2), steps[-1]["actual_pm"])
    return {"pm_per_px": round(AG.PIXEL_A * 100, 3), "size": 2 * h, "target_pm": 4.0,
            "truth": r2(truth[tin] - [x0, y0]), "steps": steps}


def main():
    import pandas as pd
    ar = pd.read_csv(ROOT / "out" / "accept_rule.csv")
    tau = float(ar[(ar.method == "raw") & (ar.score == "trust_conf") & (ar.alpha == 0.05)].tau.iloc[0])
    rows = read_manifest(DATA, "test")
    data = {"tau": tau, "scenes": [scene_block(s, rows, tau) for s in SCENES], "twin": twin_block()}
    blob = json.dumps(data, separators=(",", ":"))
    html = (HERE / "template.html").read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
    out = ROOT / "docs" / "index.html"
    out.write_text(html, encoding="utf-8")
    print(out, f"{len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
