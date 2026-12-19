"""Score a trained model on images recorded tilted/rotated in the sandbox (not on generated frames). soimems only.

    PYTHONPATH=src <microsam python> scripts/test_real_views.py <model.pt> <geometry.json> <image folder>

The correct mask is placed with the measured tilt/rotation rule, then nudged by matching it to the image (only a
shift; the size of the nudge is printed). Writes <image folder>/test/: scores.json and <name>.png (correct | model | finger types fixed).
Masks cover top surfaces; side walls seen under tilt count as background.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from microscopy.instrument.fixtures import load_u16
from microscopy.segment.evaluate import iou
from microscopy.segment.fingers import fix_finger_types
from microscopy.segment.geometry import frame_world_um, overlay, paint
from microscopy.segment.predict import load, predict

MAX_NUDGE = 1.2  # um


def align(geo, img, ro, srot):
    """Shift (um) that best matches the bright structures to the mask, and the match score."""
    shift = np.zeros(2)
    for sigma_um, step in ((1.0, 0.4), (0.3, 0.15)):
        sg = sigma_um / (ro["pixel"] * 1e6)
        a = gaussian_filter(np.minimum(img, np.percentile(img, 97)).astype(float), sg)[::2, ::2]
        a = (a - a.mean()) / a.std()

        def cost(q, sg=sg, a=a):
            if max(abs(q[0]), abs(q[1])) > MAX_NUDGE:  # the rule is good to about 1 um: further = a false match
                return 1.0
            wx, wy = frame_world_um(ro, img.shape, srot, shift=tuple(q))
            m = gaussian_filter((paint(geo, wx[::2, ::2], wy[::2, ::2]) > 0).astype(float), sg / 2)
            return -float(((m - m.mean()) * a).mean() / (m.std() + 1e-9))

        grid = [shift + (i * step, j * step) for i in range(-3, 4) for j in range(-3, 4)]
        best = min(grid, key=cost)
        r = minimize(cost, best, method="Nelder-Mead", options={"initial_simplex": [best, best + (step / 2, 0), best + (0, step / 2)], "xatol": 0.01})
        shift = r.x
    return tuple(shift), -r.fun


def main() -> int:
    model, classes = load(sys.argv[1])
    geo, folder = json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    out = folder / "test"
    out.mkdir(exist_ok=True)
    names, n = list(classes), len(classes)
    lut = np.zeros(256, int)  # number in the geometry file -> number in the model
    for name, c in geo["classes"].items():
        lut[c] = classes[name]
    result = {}
    for row in map(json.loads, (folder / "shots.jsonl").read_text().splitlines()):
        if row["name"].startswith("cal_"):
            continue
        img, ro, srot = load_u16(folder / f"{row['name']}.png"), row["readouts"], row["controls"]["srot"]
        shift, match = align(geo, img, ro, srot)
        t = lut[paint(geo, *frame_world_um(ro, img.shape, srot, shift=shift))]
        big = img if img.shape[1] >= 1024 else np.asarray(Image.fromarray(img.astype(np.float32)).resize((1024, 768), Image.Resampling.BILINEAR))
        q = np.asarray(Image.fromarray(predict(model, big, geo["specimen"])).resize(img.shape[::-1], Image.Resampling.NEAREST))
        c = np.bincount((t.astype(int) * n + q).ravel(), minlength=n * n).reshape(n, n)
        qv = fix_finger_types(q, classes, ro["pixel"] * 1e6)
        cv = np.bincount((t.astype(int) * n + qv).ravel(), minlength=n * n).reshape(n, n)
        result[row["name"]] = {"confusion": c.tolist(), "confusion_rule": cv.tolist(), "iou": dict(zip(names, np.nan_to_num(iou(c), nan=-1).round(3).tolist(), strict=True))}
        s = [f"{v:.2f}" if c[k].sum() else " -- " for k, v in enumerate(iou(c))]
        print(f"{row['name']:34s} " + " ".join(s) + f"  rule {iou(cv)[1]:.2f} {iou(cv)[2]:.2f}  nudge {shift[0]:+.2f} {shift[1]:+.2f} um, match {match:.2f}", flush=True)
        pair = Image.new("RGB", (3072, 768))
        for j, m in enumerate((t, q, qv)):
            pair.paste(overlay(img, m, classes).resize((1024, 768)), (1024 * j, 0))
        pair.save(out / f"{row['name']}.png")
    print("classes:", names)
    for tag in ("_tilted", "_untilted"):
        cv = sum(np.array(r["confusion_rule"]) for k, r in result.items() if k.endswith(tag))
        print(tag, "with touch rule:", dict(zip(names, iou(cv).round(3).tolist(), strict=True)))
        both = cv[1:3, 1:3].sum()
        print("   fingers found, type ignored (IOU):", round(float(both / (cv[1:3].sum() + cv[:, 1:3].sum() - both)), 3))
        c = sum(np.array(r["confusion"]) for k, r in result.items() if k.endswith(tag))
        v = iou(c)
        print(tag, dict(zip(names, v.round(3).tolist(), strict=True)), "mean of named", round(float(np.nanmean(v[1:])), 3))
        print("   % of true moving/fixed pixels called each class:", (100 * c[1:3] / c[1:3].sum(1, keepdims=True)).round(1).tolist())
    (out / "scores.json").write_text(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
