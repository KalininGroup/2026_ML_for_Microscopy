"""Pre-detection reference overlay check (protocol: references only, no predictions).
Contact sheets of all imported /raw images with reference coordinates, plus a quantitative proxy:
median percentile rank (among all pixels) of the min-max normalized intensity at reference positions."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
W = Path(__file__).resolve().parents[1]
D = W / "data/prepared/wei-experimental"; OUT = W / "outputs/overlay_check"; OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader((D / "manifest.csv").open(encoding="utf-8")))
mat = {r["key"]: r for r in csv.DictReader((W / "data/wei_metadata.csv").open(encoding="utf-8"))}
recs = []
for r in rows:
    z = np.load(D / r["file"], allow_pickle=False); img, xy = z["image"].astype(float), z["xy"]
    ix = np.clip(np.rint(xy[:, 0]).astype(int), 0, img.shape[1] - 1); iy = np.clip(np.rint(xy[:, 1]).astype(int), 0, img.shape[0] - 1)
    flat = np.sort(img.ravel())
    pr = np.searchsorted(flat, img[iy, ix], side="right") / flat.size
    recs.append({"image_id": r["image_id"], "shape": "x".join(map(str, img.shape)), "n_ref": len(xy),
                 "pixel_size_nm": r["pixel_size_nm"], "material": mat[r["image_id"][4:]]["Material_orientation"],
                 "ref_intensity_percentile_median": float(np.median(pr)), "ref_intensity_percentile_p10": float(np.percentile(pr, 10)),
                 "group_id": r["group_id"][-8:]})
    r["_img"], r["_xy"] = img, xy
with (OUT / "overlay_proxy.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
per = 24
for s in range(0, len(rows), per):
    chunk = rows[s:s + per]
    fig, axes = plt.subplots(4, 6, figsize=(18, 12.5))
    for ax in axes.ravel(): ax.axis("off")
    for ax, r, rec in zip(axes.ravel(), chunk, recs[s:s + per]):
        ax.imshow(r["_img"], cmap="gray"); ax.scatter(r["_xy"][:, 0], r["_xy"][:, 1], s=6, facecolors="none", edgecolors="#00e5b0", linewidths=0.6)
        ax.set_title(f"{r['image_id']} {rec['shape']} n={rec['n_ref']}\n{rec['material'][:22]} p50={rec['ref_intensity_percentile_median']:.2f}", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / f"contact_sheet_{s // per + 1}.png", dpi=110); plt.close(fig)
pm = np.array([x["ref_intensity_percentile_median"] for x in recs])
print(json.dumps({"n": len(recs), "shapes": sorted({x["shape"] for x in recs}), "n_ref_range": [min(x["n_ref"] for x in recs), max(x["n_ref"] for x in recs)],
                  "materials": sorted({x["material"] for x in recs}), "n_groups": len({x["group_id"] for x in recs}),
                  "uncalibrated": sum(x["pixel_size_nm"] == "" for x in recs),
                  "proxy_median_quantiles": {q: round(float(np.percentile(pm, q)), 3) for q in (0, 5, 25, 50)},
                  "lowest_proxy": sorted(((round(x["ref_intensity_percentile_median"], 3), x["image_id"]) for x in recs))[:8]}, indent=1))
