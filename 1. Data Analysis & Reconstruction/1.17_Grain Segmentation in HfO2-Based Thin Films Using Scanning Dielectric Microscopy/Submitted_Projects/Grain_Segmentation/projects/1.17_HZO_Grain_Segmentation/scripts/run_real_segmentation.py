"""Real-data segmentation under 3-fold position cross-fitting. For fold k only its held-out fields are segmented; anything fitted
(DINOv2 PCA/k-means; reconstruction models used by hybrids) comes from the fold's development fields, checked by assert_no_leakage.
Fixed parameters come from configs/label_free/phase5_frozen.json (chosen on synthetic development seeds only).
Masks (candidate regions, dataset-derived: keep out of public commits) -> results/phase5/real_seg/<variant>/<field>_<mod>_<dir>.npy
Usage: python scripts/run_real_segmentation.py METHODS [--variant NAME] [--channels topo|amp|amp_phase|error|amp_phase_error|rgb]"""
import argparse, json, pickle, resource, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import crossfit as CF  # noqa: E402
from src.label_free import experiments as E, features as FT, realdata as D, recon_basic as R, segmenters as S  # noqa: E402

OUT = ROOT / "results" / "phase5" / "real_seg"
FROZEN = ROOT / "configs" / "label_free" / "phase5_frozen.json"
FUSED = {"v2", "v3", "v4", "v5"}


def tag(m, p, mod):
    return f"{m}_{p.replace(' ', '')}_{mod}"


def fold_feature_model(fold, kind):
    f = ROOT / "results" / "phase5" / "models" / f"fm_real_fold{fold.index}_{kind}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    used, maps = [], []
    for m, p in fold.development:
        for mod in ("SDM", "PFM"):
            for d in ("Forward", "Backward"):
                used.append(D.path(m, p, mod, "Z", d))
                maps.append(FT.load("real", f"{tag(m, p, mod)}_{kind}_{d}"))
    CF.assert_no_leakage(fold, used)
    fm = FT.FeatureModel().fit(maps); f.write_bytes(pickle.dumps(fm))
    return fm


def extra_channels(m, p, mod, d, spec):
    ch = {"amp": [D.AMP[mod]], "amp_phase": [D.AMP[mod], D.PHASE[mod]], "error": ["Error"],
          "amp_phase_error": [D.AMP[mod], D.PHASE[mod], "Error"]}.get(spec)
    return None if ch is None else [D.load(m, p, mod, c, d) for c in ch]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("methods"); ap.add_argument("--variant"); ap.add_argument("--channels", default="topo")
    ap.add_argument("--override", default="{}"); ap.add_argument("--forward-only", action="store_true")
    a = ap.parse_args()
    params = {**json.loads(FROZEN.read_text())["params"], **json.loads(a.override)}
    methods = a.methods.split(",")
    sam = None
    if any(m in ("S5", "v4", "v5") for m in methods):
        from src.label_free.sam import Sam
        sam = Sam(threads=4)
    unet = None
    if "S7" in methods:
        import torch
        unet = torch.load(ROOT / "results" / "phase5" / "models" / "s7_unet.pt", weights_only=False); unet.eval()
    rows = []
    for fold in CF.folds():
        need_feat = any(m in ("S3", "S4", "v5") or m.startswith("S6") for m in methods)
        kind = "ZAmpPh" if a.channels == "rgb" else "Z"
        fm = fold_feature_model(fold, kind) if need_feat else None
        for m, p in fold.held_out:
            for mod in ("SDM", "PFM"):
                F = D.load(m, p, mod, "Z", "Forward"); B = D.load(m, p, mod, "Z", "Backward")
                fused = R.r2_average(F, B)[0]
                rc = ROOT / "results" / "phase5" / "recon_real" / f"fold{fold.index}" / tag(m, p, mod) / "reconstructions_nm.npz"
                recon = {"R0": F, "R2": fused}
                if rc.exists():
                    z = np.load(rc); recon.update({k: z[k].astype(float) for k in z.files})
                for meth in methods:
                    dirs = ["fused"] if (meth in FUSED or (meth.startswith("S6") and params.get("S6_recon", "R0") != "R0")) else ["Forward", "Backward"]
                    if a.forward_only:
                        dirs = [d for d in dirs if d != "Backward"]
                    for d in dirs:
                        ctx = dict(img=F if d != "Backward" else B, fused=fused, fm=fm, sam=sam, unet=unet, params=params, recon=recon)
                        if d == "Backward":
                            ctx["recon"] = {**recon, "R0": B}
                        if need_feat:
                            ctx["feat"] = FT.load("real", f"{tag(m, p, mod)}_{kind}_{'Forward' if d == 'fused' else d}")
                            ctx["feat_fused"] = FT.load("real", f"{tag(m, p, mod)}_Z_R2")
                        if a.channels not in ("topo", "rgb"):
                            ctx["extra"] = extra_channels(m, p, mod, "Forward" if d == "fused" else d, a.channels)
                        t0 = time.time(); lab = E.run_method(meth, ctx); dt = time.time() - t0
                        name = a.variant or meth
                        o = OUT / name; o.mkdir(parents=True, exist_ok=True)
                        np.save(o / f"{tag(m, p, mod)}_{d}.npy", lab.astype(np.int16))
                        rows.append(dict(variant=name, method=meth, channels=a.channels, fold=fold.index, material=m, position=p,
                                         modality=mod, direction=d, runtime_s=dt, n_regions=int(len(np.unique(lab[lab > 0])))))
        print("fold", fold.index, "done", flush=True)
    df = pd.DataFrame(rows); df["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    log = OUT / "run_log.csv"
    df.to_csv(log, mode="a", header=not log.exists(), index=False)
    print(df.groupby("variant")[["runtime_s", "n_regions"]].mean())


if __name__ == "__main__":
    main()
