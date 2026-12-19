"""Accuracy benchmark on the held-out synthetic test set (ground truth known).

All methods are evaluated at the DIC grid points (step 8 px) with the same strain operator
(5x5 grid-point plane fit = 63 px virtual strain gauge).  Dense outputs needed for the
uncertainty study are cached in results/cache/.
"""
import argparse, glob, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic import flow as oflow  # noqa: E402
from aidic.dic import SubsetDIC  # noqa: E402
from aidic.net import Predictor  # noqa: E402
from aidic.strain import strain_on_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=sorted(glob.glob(str(ROOT / "models" / "refine_s*.pt"))))
ap.add_argument("--tag", default="")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--data", default="data/synth/test/shard_000.npz")
ap.add_argument("--no_cache", action="store_true")
a = ap.parse_args()

z = np.load(ROOT / a.data)
n = len(z["ref"]) if not a.limit else a.limit
STEP, SUB, WIN = 8, 31, 5
dic = SubsetDIC(subset=SUB, step=STEP, search=6, device="cuda")
raft = oflow.RAFT(large=True)
ens = Predictor(a.models, n_iter=3)
single = Predictor(a.models[:1], n_iter=3)
cache = ROOT / "results" / "cache"
cache.mkdir(parents=True, exist_ok=True)

rows = []
for i in range(n):
    ref = z["ref"][i].astype(np.float32) / 255
    de = z["def"][i].astype(np.float32) / 255
    gt = z["flow"][i].astype(np.float32)
    valid, disc = z["valid"][i], z["disc"][i]
    kind, tex = str(z["kind"][i]), str(z["tex"][i])
    res = {}
    r = dic.run(ref, de)
    XS, YS = r.xs, r.ys
    res["DIC (IC-GN)"] = (np.stack([r.u, r.v]), r.time_s, None)
    f, t = oflow.farneback(ref, de); res["Farneback"] = (f, t, None)
    f, t = oflow.dis(ref, de); res["DIS"] = (f, t, None)
    f, t = raft(ref, de); res["RAFT (pretrained)"] = (f, t, None)
    f_raft = f
    f1, sa1, _, t = single(ref, de); res["RefineNet"] = (f1, t, sa1)
    fe, sae, see, t = ens(ref, de); res[f"RefineNet x{len(a.models)}"] = (fe, t, sae)
    fh, sah, seh, t2 = ens(ref, de, init=f_raft); res["RAFT + RefineNet"] = (fh, t2 + res["RAFT (pretrained)"][1], sah)
    # backward flows for forward-backward consistency (uncertainty study)
    fb_e, _, _, _ = ens(de, ref)
    fb_r, _ = raft(de, ref)
    if not a.no_cache: np.savez_compressed(cache / f"synth{a.tag}_{i:03d}.npz", gt=gt, valid=valid, disc=disc, ref=z["ref"][i], deff=z["def"][i],
                        ens=fe, ens_sa=sae, ens_se=see, ens_bwd=fb_e, raft=f_raft, raft_bwd=fb_r,
                        dic_u=r.u, dic_v=r.v, dic_z=r.zncc, xs=XS, ys=YS, kind=kind, tex=tex)

    gtg = gt[:, YS, XS]
    ok = valid[YS, XS] & ~disc[YS, XS]
    s_gt = strain_on_grid(gtg[0], gtg[1], STEP, WIN)
    for name, (f, t, _) in res.items():
        fg = f if f.shape[-2:] == XS.shape else f[:, YS, XS]
        e = fg - gtg
        m = ok & np.isfinite(e).all(0)
        en = np.sqrt((e ** 2).sum(0))
        s = strain_on_grid(fg[0], fg[1], STEP, WIN)
        se = np.sqrt(np.nanmean([(s[k] - s_gt[k])[m] ** 2 for k in ["exx", "eyy", "exy"]]))
        # error near the crack (within discontinuity zone) -- how badly is the jump smeared?
        md = disc[YS, XS] & np.isfinite(e).all(0)
        rows.append(dict(i=i, kind=kind, tex=tex, method=name, rmse_px=float(np.sqrt(np.mean(en[m] ** 2))),
                         mae_px=float(np.mean(en[m])), p95_px=float(np.percentile(en[m], 95)),
                         strain_rmse=float(se), coverage=float(m.sum() / max(ok.sum(), 1)),
                         crack_rmse_px=float(np.sqrt(np.mean(en[md] ** 2))) if md.any() else np.nan,
                         time_s=float(t)))
    if i % 20 == 0:
        print(i, kind, tex, {k: round(v["rmse_px"], 4) for k, v in zip(res, rows[-len(res):])}, flush=True)

df = pd.DataFrame(rows)
out = ROOT / "results" / "tables"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / f"synth_benchmark{a.tag}.csv", index=False)
summ = df.groupby("method").agg(rmse_px=("rmse_px", "median"), mae_px=("mae_px", "median"), p95_px=("p95_px", "median"),
                                strain_rmse_pct=("strain_rmse", lambda x: 100 * np.median(x)),
                                crack_rmse_px=("crack_rmse_px", "median"), coverage=("coverage", "mean"))
print(summ.round(4).to_string())
by_kind = df.pivot_table(index="kind", columns="method", values="rmse_px", aggfunc="median")
print(by_kind.round(4).to_string())
by_kind_s = df.pivot_table(index="kind", columns="method", values="strain_rmse", aggfunc="median") * 100
print(by_kind_s.round(4).to_string())
by_tex = df.pivot_table(index="tex", columns="method", values="rmse_px", aggfunc="median")
print(by_tex.round(4).to_string())
summ.to_csv(out / f"synth_summary{a.tag}.csv")
by_kind.to_csv(out / f"synth_by_kind_disp{a.tag}.csv")
by_kind_s.to_csv(out / f"synth_by_kind_strain{a.tag}.csv")
by_tex.to_csv(out / f"synth_by_tex{a.tag}.csv")
