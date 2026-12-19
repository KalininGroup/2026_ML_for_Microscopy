"""Synthetic benchmark segmentation runner.
  development : any parameter grid (--grid JSON list of param dicts); used for selection.
  other blocks: ONLY with --frozen configs/label_free/phase5_frozen.json; held_out is ONE-SHOT per method (refuses if output exists).
Per-sample scores against generated masks (bf_tol1/2/3, boundary IoU, ARI, count ratio, median diameter error), runtime per image.
Usage: python scripts/run_synthetic_segmentation.py BLOCK METHODS OUT_CSV [--grid JSON | --frozen PATH] [--masks DIR] [--limit N]"""
import argparse, json, pickle, resource, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.label_free import experiments as E, features as FT, metrics as M, recon_basic as R  # noqa: E402

SYN = ROOT / "results" / "phase4_synthetic"
MODELS = ROOT / "results" / "phase5" / "models"
RECON = ROOT / "results" / "phase5" / "recon_syn"


def feature_model():
    MODELS.mkdir(parents=True, exist_ok=True)
    f = MODELS / "fm_synthetic_development.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    man = json.loads((SYN / "development" / "manifest.json").read_text())
    maps = [FT.load("syn_development", Path(e["file"]).stem + "_F") for e in man["entries"]]
    fm = FT.FeatureModel().fit(maps)                         # development seeds only
    f.write_bytes(pickle.dumps(fm))
    return fm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("block"); ap.add_argument("methods"); ap.add_argument("out")
    ap.add_argument("--grid"); ap.add_argument("--frozen"); ap.add_argument("--masks"); ap.add_argument("--limit", type=int); ap.add_argument("--level")
    a = ap.parse_args()
    out = Path(a.out)
    if a.block != "development":
        if not a.frozen:
            sys.exit("non-development blocks require --frozen")
        if out.exists():
            sys.exit(f"{out} exists: evaluation blocks are run once")
        frozen = json.loads(Path(a.frozen).read_text())
        grid = [frozen["params"]]
    else:
        grid = json.loads(a.grid) if a.grid else [{}]
    methods = a.methods.split(",")
    man = [e for e in json.loads((SYN / a.block / "manifest.json").read_text())["entries"] if a.level is None or e["level"] == a.level][: a.limit]
    need_feat = any(m in ("S3", "S4", "v5") or m.startswith("S6") for m in methods)
    fm = feature_model() if need_feat else None
    sam = None
    if any(m in ("S5", "v4", "v5") for m in methods):
        from src.label_free.sam import Sam
        sam = Sam(threads=3)
    unet = None
    if "S7" in methods:
        import torch
        unet = torch.load(MODELS / "s7_unet.pt", weights_only=False); unet.eval()
    rows = []; masks = {}
    for e in man:
        z = np.load(SYN / a.block / e["file"]); stem = Path(e["file"]).stem
        f, b, gt = z["forward"].astype(float), z["backward"].astype(float), z["labels"]
        ctx = dict(img=f, fused=R.r2_average(f, b)[0], fm=fm, sam=sam, unet=unet)
        if need_feat:
            ctx["feat"] = FT.load(f"syn_{a.block}", stem + "_F")
            if (FT.CACHE / f"syn_{a.block}" / f"{stem}_R2.npy").exists():
                ctx["feat_fused"] = FT.load(f"syn_{a.block}", stem + "_R2")
        rc = RECON / a.block / f"{stem}.npz"
        ctx["recon"] = {"R0": f, "R2": ctx["fused"], **({k: np.load(rc)[k] for k in np.load(rc).files} if rc.exists() else {})}
        for gi, params in enumerate(grid):
            ctx["params"] = params
            for m in methods:
                t0 = time.time()
                lab = E.run_method(m, ctx)
                dt = time.time() - t0
                s = M.segmentation_scores(lab, gt)
                rows.append(dict(block=a.block, file=e["file"], seed=e["seed"], level=e["level"], diameter_nm=e["diameter_nm"],
                                 method=m, grid_index=gi, params=json.dumps(params, sort_keys=True), runtime_s=dt,
                                 n_regions=len(M.region_areas(lab)), **s))
                if a.masks:
                    masks[f"{stem}__{m}__{gi}"] = lab.astype(np.int16)
        print(e["file"], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    df.to_csv(out, index=False)
    if a.masks:
        Path(a.masks).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(a.masks) / f"{out.stem}.npz", **masks)
    print(df.groupby(["method", "grid_index"])[["bf_tol2", "boundary_iou", "ari", "count_ratio", "runtime_s"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
