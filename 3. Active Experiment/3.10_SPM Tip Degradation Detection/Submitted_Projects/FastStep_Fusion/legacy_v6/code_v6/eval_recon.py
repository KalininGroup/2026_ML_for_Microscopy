# -*- coding: utf-8 -*-
"""Reconstruct ground truth for val (true surface via simulator seeds; effective tip
radius from manifest tip_params) and score baseline / candidate reconstructions."""
import json, sys, hashlib
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"
sys.path.insert(0, str(EX / "code"))
sys.path.insert(0, str(HERE))
from simulator import surfaces  # noqa: E402
from evaluation import metrics  # noqa: E402

TRUTH = WS / "cache" / "truth"; TRUTH.mkdir(parents=True, exist_ok=True)
R0 = 2.0


def true_radius_per_line(e):
    """Effective tip radius per line from manifest tip_params (classes 1-2)."""
    n = 1024; y0 = int(e["onset_line"]); c = int(e["degradation_class"]); tp = e["tip_params"]
    R = np.full(n, R0, np.float64)
    if c == 1:
        rate = float(tp["rate_nm_per_line"]); mx = float(tp["max_radius_nm"])
        y = np.arange(n)
        R = np.where(y >= y0, np.minimum(R0 + rate * (y - y0), mx), R0)
    elif c == 2:
        rc = float(tp.get("radius_nm") or R0); pl = float(tp.get("plateau_radius_nm", 0.0) or 0.0)
        reff = max(rc, pl)
        R[y0:] = reff
    return R


def main():
    rel = json.load(open(EX / "data/release/val/manifest_val.json", encoding="utf-8"))
    ok_surf = 0; analytic = []
    for e in rel:
        sid = e["scan_id"]
        out = TRUTH / f"val_{sid}.npz"
        if e["sample_source"] == "analytic":
            S = surfaces.generate_surface(e["sample_category"], seed=int(e["surface_seed"]),
                                          pixel_size_nm=float(e["pixel_size_nm"]))
            h = hashlib.sha256(S.astype("<f4").tobytes()).hexdigest()
            assert h == e["surface_sha256"], f"surface sha mismatch {sid}"
            ok_surf += 1; analytic.append(sid)
            if not out.exists():
                np.savez(out, surface=S.astype(np.float32), R_true=true_radius_per_line(e).astype(np.float32))
        else:
            if not out.exists():
                np.savez(out, R_true=true_radius_per_line(e).astype(np.float32))
    print(f"analytic val surfaces regenerated & sha-verified: {ok_surf}/{len(rel)}")

    # ---- score baseline preds
    rad = {"c1": [], "c2": []}; surf = []
    for e in rel:
        sid = e["scan_id"]; c = int(e["degradation_class"]); y0 = int(e["onset_line"])
        if c == 0:
            continue
        z = np.load(EX / f"runs/pred_val/{sid}.npz", allow_pickle=True)
        if c in (1, 2):
            R_true = true_radius_per_line(e)
            rr = metrics.radius_rmse(z["tip_radius_per_line"], R_true, y0)
            rad[f"c{c}"].append((sid, rr))
        if e["sample_source"] == "analytic":
            t = np.load(TRUTH / f"val_{sid}.npz")
            sr = metrics.surface_rmse(z["surface"], t["surface"], y0)
            surf.append((sid, c, e["pixel_size_nm"], sr))
    print("\nBASELINE radius RMSE (nm) by class (val):")
    for k in ("c1", "c2"):
        v = np.array([x[1] for x in rad[k]])
        print(f"  {k}: n={len(v)} mean {v.mean():.2f} median {np.median(v):.2f} min {v.min():.2f} max {v.max():.2f} | " +
              " ".join(f"{s[-3:]}:{r:.1f}" for s, r in rad[k]))
    allv = np.array([x[1] for k in rad for x in rad[k]])
    print(f"  pooled c1+c2 n={len(allv)} mean {allv.mean():.2f} median {np.median(allv):.2f}")
    v = np.array([x[3] for x in surf])
    print(f"\nBASELINE surface RMSE (nm) on analytic degraded val: n={len(v)} mean {v.mean():.3f} median {np.median(v):.3f} min {v.min():.3f} max {v.max():.3f}")
    for sid, c, p, r in sorted(surf, key=lambda x: -x[3])[:10]:
        print(f"   worst: {sid} cls{c} p={p} surfRMSE={r:.2f}")
    json.dump({"radius": {k: [[s, r] for s, r in v] for k, v in rad.items()},
               "surface": surf}, open(WS / "cache" / "truth" / "baseline_recon_scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
