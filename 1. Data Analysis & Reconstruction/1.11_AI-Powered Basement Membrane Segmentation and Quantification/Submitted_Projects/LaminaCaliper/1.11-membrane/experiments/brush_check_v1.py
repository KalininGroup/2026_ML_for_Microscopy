"""Is the width of the expert's mask a brush size in pixels? (G12; criteria written first.)
Mask geometry only, no tissue pixels are used.

Usage: python brush_check_v1.py     (no random numbers)
"""
import csv
import json
from datetime import datetime

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from profile_all import CASES, load
from profile_check import OUT, local_normal, trace_segments

RES = OUT / "brush"
STEP, HALF, EVERY = 0.1, 60.0, 5


def chord_widths(mask):
    """Length (px) of the painted run across the band, at every 5th centre-line pixel."""
    segments, _ = trace_segments(skeletonize(mask))
    t = np.arange(-HALF, HALF + STEP / 2, STEP)
    mid = len(t) // 2
    m, out = mask.astype(float), []
    for path in segments:
        for j in range(0, len(path), EVERY):
            n = local_normal(path, j)
            r, c = path[j]
            inside = ndi.map_coordinates(m, [r + t * n[0], c + t * n[1]], order=1) >= 0.5
            if not inside[mid]:
                continue
            a = b = mid
            while a > 0 and inside[a - 1]:
                a -= 1
            while b < len(t) - 1 and inside[b + 1]:
                b += 1
            if a > 0 and b < len(t) - 1:
                out.append((b - a + 1) * STEP)
    return np.array(out)


def band_dice(mask, diameter):
    """Dice of a perfectly placed band of the given width against the mask."""
    band = ndi.distance_transform_edt(~skeletonize(mask)) <= diameter / 2
    return float(2 * (band & mask).sum() / (band.sum() + mask.sum()))


def synthetic():
    out = {}
    x = np.arange(200, 1800)
    y = np.rint(1000 + 300 * np.sin(x / 250)).astype(int)
    for d in (9, 13, 26):
        line = np.ones((2048, 2048), bool)
        for xi, yi in zip(x, y):
            line[yi, xi] = False
        mask = ndi.distance_transform_edt(line) <= d / 2
        out[d] = round(float(np.median(chord_widths(mask))), 2)
    return out


def main():
    crit = json.loads((RES / "criteria_brush.json").read_text())
    assert crit["written_before_running"]
    start = datetime.now()
    with open(OUT / "figures_final" / "profile_all.csv") as f:
        used_nm = {r["image"].split()[1]: float(r["mask_width_median_nm"])
                   for r in csv.DictReader(f)}
    rows = []
    for name, annot, clean in CASES:
        n = name.split()[1]
        mask, _, _, px = load(annot, clean)
        mask = mask.astype(bool)
        w = chord_widths(mask)
        q25, med, q75 = np.percentile(w, [25, 50, 75])
        sk = skeletonize(mask)
        dt = float(np.median(2 * ndi.distance_transform_edt(mask)[sk] - 1))
        pred = crit["predicted_px"][n]
        rows.append(dict(
            image=name, px_nm=round(px, 4), n_chords=len(w), chord_px=round(float(med), 2),
            chord_q25_px=round(float(q25), 2), chord_q75_px=round(float(q75), 2),
            nearest_integer=int(np.rint(med)), deviation_px=round(float(med - np.rint(med)), 2),
            predicted_px=pred, minus_predicted_px=round(float(med - pred), 2),
            chord_nm=round(float(med * px), 1), predicted_nm=round(pred * px, 1),
            record_local_median_skeleton_nm=round(dt * px, 1),
            record_local_median_used_profiles_nm=used_nm[n],
            record_area_over_skeleton_nm=round(float(mask.sum() / sk.sum() * px), 1),
            dice_of_13px_band=round(band_dice(mask, 13), 3),
            dice_of_26px_band=round(band_dice(mask, 26), 3)))
        print(f"{name} {px:5.2f} chord {med:6.2f} px (IQR {q25:.1f}-{q75:.1f}) int {int(np.rint(med))} "
              f"pred {pred} | {med * px:6.1f} nm, records {dt * px:.0f} / {used_nm[n]:.0f} / "
              f"{mask.sum() / sk.sum() * px:.0f} | Dice 13px {rows[-1]['dice_of_13px_band']} "
              f"26px {rows[-1]['dice_of_26px_band']}")
    with open(RES / "brush_widths.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    integers = sorted({r["nearest_integer"] for r in rows})
    out = dict(
        G12_pass=bool(all(abs(r["deviation_px"]) <= 1.5 for r in rows) and len(integers) <= 3),
        distinct_integers=integers,
        G12s_pass=bool(all(abs(r["minus_predicted_px"]) <= 1.5 for r in rows)),
        synthetic_chord_px=synthetic())
    (RES / "results_brush.json").write_text(json.dumps(out, indent=1))
    print(out)
    print(f"start {start:%H:%M:%S} end {datetime.now():%H:%M:%S}")


if __name__ == "__main__":
    main()
