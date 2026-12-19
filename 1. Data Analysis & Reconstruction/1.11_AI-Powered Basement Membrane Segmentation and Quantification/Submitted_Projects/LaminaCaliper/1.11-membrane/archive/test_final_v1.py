"""One frozen run on the three held-out images. Criteria: results/test_final/criteria_test_final.json.

  python test_final_v1.py     -> results/test_final/test_final.json, .csv, .log, lines_TEM*.png
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import find_membrane  # noqa: E402  (imports sklearn before torch)
import app_logic as logic  # noqa: E402
import core  # noqa: E402
import nm_check_v1 as S  # noqa: E402
from metric_v2 import centreline_f1  # noqa: E402
from profile_check import OUT  # noqa: E402

RES = OUT / "test_final"
N_RANDOM = 20


def log(msg):
    """time + message -> stdout and results/test_final/test_final.log; no formula."""
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(RES / "test_final.log", "a") as f:
        f.write(line + "\n")


def measure(img, px, polys):
    """The fields of a ruler result that nm_check_v1.compare needs."""
    r = core.measure_lines(img, px, polys, step_nm=S.STEP_NM)
    return dict(xy=r["xy"], normal=r["normal_xy"], line=r["line"], pos_um=r["pos_um"],
                used=r["used"], sep=r["sep_nm"])


def random_lines(img, mask, px, templates, rng):
    """Each template rotated and moved at random; kept if inside the image, more than 500 nm from
    the doctor's marking and mostly on tissue (air mask of nm_check_v1 under 5% of its points)."""
    far = ndi.distance_transform_edt(~mask) * px > 500
    air = S.air_mask(img, px)
    h, w = img.shape
    out = []
    for line in templates:
        dense = np.asarray(line, float) - np.mean(line, axis=0)
        for _ in range(3000):
            t = rng.uniform(0, 2 * np.pi)
            q = dense @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + rng.uniform(0, [w, h])
            if q.min() < 25 or q[:, 0].max() > w - 25 or q[:, 1].max() > h - 25:
                continue
            c, r = np.rint(q).astype(int).T
            if far[r, c].all() and air[r, c].mean() < 0.05:
                out.append(q)
                break
    return out


def rasterise(polys, shape):
    """Polylines -> boolean image, one pixel wide."""
    pic = Image.new("1", shape[::-1], 0)
    d = ImageDraw.Draw(pic)
    for p in polys:
        d.line([tuple(q) for q in np.asarray(p, float)], fill=1, width=1)
    return np.array(pic.convert("L")) > 0          # a mode-"1" array crashes skeletonize


def main():
    """All three images, the written pass mark, a picture of both lines per image."""
    log(f"start {logic.APP_VERSION} {core.VERSION} model=without TEM 11 seed=0")
    rows = []
    for n in ("39", "44", "46"):
        path = next(p for p in logic.list_marked() if f"_{n}_" in p.name)
        img, px, _, mask, origin = logic.load_marked(path.name, path.read_bytes(), str(path.parent))
        doctor = logic.skeleton_lines(mask)
        choice = logic.model_choice(img, path.name)
        auto, _ = find_membrane.propose(img, px, choice["fold"])
        D = measure(img, px, doctor)
        A = measure(img, px, auto)
        c = S.compare(A, D, px)
        f1 = centreline_f1(rasterise(auto, img.shape), rasterise(doctor, img.shape), px)
        rand_diff, rand_med = [], []
        templates = S.hand_like(doctor, px)
        for k in range(N_RANDOM):
            lines = random_lines(img, mask, px, templates, np.random.default_rng([0, int(n), k]))
            R = measure(img, px, lines)
            rand_med.append(S.own_median(R))
            rand_diff.append(abs(S.own_median(R) - S.own_median(D)))
        rows.append(dict(image=f"TEM {n}", px_nm=round(px, 2), model_without=choice["fold"],
                         clean_image=origin is not None,
                         doctor_median=S.own_median(D), auto_median=S.own_median(A),
                         matched_doctor=c["median_A"], matched_auto=c["median_L"],
                         matched_diff=c["diff_signed"], whole_diff=S.own_median(A) - S.own_median(D),
                         doctor_read=float(D["used"].mean()), auto_read=float(A["used"].mean()),
                         matched_um=c["matched_um"], f1=f1["f1"], precision=f1["precision"],
                         recall=f1["recall"], random_median=float(np.median(rand_med)),
                         random_abs_diff_p10=float(np.percentile(rand_diff, 10)),
                         random_further_share=float(np.mean(np.array(rand_diff) > abs(c["diff_signed"])))))
        log(json.dumps(rows[-1]))
        pic = Image.fromarray(logic.to_8bit(img)).convert("RGB")
        d = ImageDraw.Draw(pic)
        for polys, colour in ((doctor, (47, 209, 88)), (auto, (178, 102, 255))):
            for p in polys:
                d.line([tuple(q) for q in p], fill=colour, width=6)
        pic.resize((900, 900)).save(RES / f"lines_TEM{n}.png")
    with open(RES / "test_final.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    r39 = rows[0]
    passed = bool(abs(r39["matched_diff"]) <= 7 and r39["random_further_share"] >= 0.9)
    (RES / "test_final.json").write_text(json.dumps(dict(rows=rows, pass_TEM39=passed), indent=1))
    log(f"end pass_TEM39={passed}")


if __name__ == "__main__":
    main()
