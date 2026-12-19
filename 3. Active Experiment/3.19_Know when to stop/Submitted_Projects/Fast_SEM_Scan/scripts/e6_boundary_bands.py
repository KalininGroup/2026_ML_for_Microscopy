"""E6 addendum: where the signed fraction error sits relative to label edges, in wider bands.

E6 splits the error at 2 and 5 px from a label edge. A pixel is 19.2 nm on Detail fields and
104 nm on Overview fields (image metadata, see 04_Reference SEM physics notes), so 2 px is
0.04 um on a Detail field but 0.21 um on an Overview. This script repeats the split for bands
of 2, 5, 10 and 20 px and prints the band width in um for each field type.

Outer models, bse_low, mask = p > 0.5, standard crop. Test labels are used for diagnosis only,
after all decisions were final. Run: .venv/Scripts/python.exe scripts/e6_boundary_bands.py
"""
import csv
import datetime
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt as edt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
CACHE = ROOT / "cache" / "probs"
OUT = ROOT / "results" / "e6_bands"
SEEDS = (0, 1, 2)
BANDS = (2, 5, 10, 20)
PIXEL_NM = {"Detail": 19.2, "Overview": 104.0}
VIEW = "bse_low"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    rows = []
    for region in regions:
        roi, specimen = region["roi"], region["specimen"]
        field = roi[len(specimen) + 1:].split("_")[0]
        label = np.load(DATA / "labels" / f"{roi}.npy").astype(bool)
        # distance of each pixel to the nearest pixel of the other label class
        dist = np.where(label, edt(label), edt(~label))
        n = label.size
        for seed in SEEDS:
            pred = np.load(CACHE / f"outer_{specimen}" / f"seed{seed}" / f"{roi}__{VIEW}.npy").astype(np.float32) > 0.5
            fp, fn = pred & ~label, ~pred & label
            row = {"seed": seed, "specimen": specimen, "roi": roi, "field": field,
                   "signed_error_pp": 100 * (int(fp.sum()) - int(fn.sum())) / n}
            for k in BANDS:
                zone = dist <= k
                row[f"band_k{k}_um"] = k * PIXEL_NM[field] / 1000
                row[f"area_share_k{k}"] = float(zone.mean())
                row[f"signed_within_k{k}_pp"] = 100 * (int(fp[zone].sum()) - int(fn[zone].sum())) / n
            rows.append(row)
    with open(OUT / "bands.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    now = datetime.datetime.now().astimezone()
    lines = ["# E6 addendum: signed error within bands around label edges", "",
             f"Outer models, view {VIEW}, mask = p > 0.5. For each band: its width in um, the share of the crop inside it, "
             "and the part of the signed fraction error (pp) that comes from pixels inside it. "
             "Pixel size: 19.2 nm on Detail fields, 104 nm on Overview fields.", "",
             "| Region | Seed | Signed error (pp) | " + " | ".join(f"<= {k} px: um / area % / pp" for k in BANDS) + " |",
             "|---|---|---|" + "---|" * len(BANDS)]
    for r in rows:
        cells = [f"{r[f'band_k{k}_um']:.2f} / {100 * r[f'area_share_k{k}']:.0f} / {r[f'signed_within_k{k}_pp']:+.2f}" for k in BANDS]
        lines.append(f"| {r['roi']} | {r['seed']} | {r['signed_error_pp']:+.2f} | " + " | ".join(cells) + " |")
    lines += ["", "Test labels are used here for diagnosis only, after all decisions were final.",
              f"Written {now.isoformat(timespec='seconds')}."]
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))
    print(f"wrote {OUT / 'bands.csv'}, {OUT / 'table.md'}")


if __name__ == "__main__":
    main()
