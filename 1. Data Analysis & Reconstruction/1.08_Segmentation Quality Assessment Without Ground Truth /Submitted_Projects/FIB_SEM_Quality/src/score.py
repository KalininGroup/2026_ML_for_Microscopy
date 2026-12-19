"""Production entry point: index CSV in, per-candidate quality CSV out.

    python -I src/score.py --labels <labels.csv> --root <dir> --out <scores.csv>

The index CSV must have columns image_id, slot, image, label; paths are read
relative to --root. The same entry point is used for the planted-truth data
and for the real FIB-SEM data, so the controls certify the code path that the
real run uses.

Reads no key, no ground truth, no reference mask.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import tifffile
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import segqa  # noqa: E402


def _read(path: str) -> np.ndarray:
    a = tifffile.imread(path)
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[-1] in (3, 4):      # RGB stored mask or image
        a = a[..., 0]
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N images only")
    ap.add_argument("--maps", default="", help="dir for suspicion maps (npy)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="", help="k/n: score shard k of n")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.labels)))
    by_image: dict[str, list[dict]] = {}
    for r in rows:
        by_image.setdefault(r["image_id"], []).append(r)
    ids = sorted(by_image)
    if a.limit:
        ids = ids[: a.limit]
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        ids = [x for i, x in enumerate(ids) if i % n == k]
        print(f"shard {k}/{n}: {len(ids)} images", flush=True)

    fields = ["image_id", "slot", "image", "label", *segqa.COMPONENTS,
              "Q", "cons", "rank", "flags", "error"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.maps:
        os.makedirs(a.maps, exist_ok=True)

    n_scored = n_flagged = n_error = 0
    t0 = time.time()
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for k, iid in enumerate(ids):
            recs = sorted(by_image[iid], key=lambda r: r["slot"])
            out_rows, masks = [], []
            for r in recs:
                row = {"image_id": iid, "slot": r["slot"],
                       "image": r["image"], "label": r["label"],
                       "error": "", "flags": ""}
                try:
                    img = _read(os.path.join(a.root, r["image"]))
                    msk = _read(os.path.join(a.root, r["label"])).astype(np.int32)
                    res = segqa.score_candidate(img, msk, seed=a.seed,
                                                want_map=bool(a.maps))
                    if a.maps and "suspicion" in res:
                        np.save(os.path.join(a.maps, f"{iid}_{r['slot']}.npy"),
                                res.pop("suspicion"))
                    row.update({c: res[c] for c in segqa.COMPONENTS})
                    row["Q"] = res["Q"]
                    row["flags"] = res["flags"]
                    masks.append(msk)
                    if res["flags"]:
                        n_flagged += 1
                        print(f"FLAG {iid} {r['slot']}: {res['flags']}", flush=True)
                    else:
                        n_scored += 1
                except Exception as exc:                    # loud, never silent
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    row["Q"] = float("nan")
                    masks.append(None)
                    n_error += 1
                    print(f"ERROR {iid} {r['slot']}: {row['error']}", flush=True)
                out_rows.append(row)

            ok = [m for m in masks if m is not None]
            if len(ok) == len(masks) and len(set(m.shape for m in ok)) == 1:
                cons = segqa.consensus(masks)
                for row, c in zip(out_rows, cons):
                    row["cons"] = c
            # ties share an average rank; a flagged or failed candidate gets
            # NaN Q and is ranked last, never dropped from the image.
            qs = np.array([row.get("Q", float("nan")) for row in out_rows],
                          dtype=float)
            qs = np.where(np.isnan(qs), -np.inf, qs)
            for i, rk in enumerate(rankdata(-qs, method="average")):
                out_rows[i]["rank"] = float(rk)
            wr.writerows(out_rows)
            fh.flush()
            if (k + 1) % 10 == 0:
                el = time.time() - t0
                print(f"[{k+1}/{len(ids)}] {el:.1f}s "
                      f"({el/(k+1):.2f}s per image)", flush=True)

    print(f"DONE images={len(ids)} candidates_scored={n_scored} "
          f"flagged={n_flagged} errors={n_error} "
          f"elapsed={time.time()-t0:.1f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
