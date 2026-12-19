"""Apply every method to the two real SEM pairs: fields, strains, confidence, runtimes.

No ground truth exists, so we report (i) agreement with classical DIC, (ii) a GT-free check:
how well each displacement field explains the images (local ZNCC between the reference and the
back-warped deformed image), (iii) runtimes per image.
"""
import argparse, glob, json, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic import flow as oflow  # noqa: E402
from aidic.data import PAIRS, feature_mask, load_pair, preprocess  # noqa: E402
from aidic.dic import SubsetDIC  # noqa: E402
from aidic.net import Predictor  # noqa: E402
from aidic.strain import strain_on_grid  # noqa: E402
from aidic.uncertainty import features, local_zncc, warp_np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=sorted(glob.glob(str(ROOT / "models" / "refine_s[0-9].pt"))))
ap.add_argument("--cpu_dic", type=int, default=0)  # CPU timing is measured separately (timing.py)
a = ap.parse_args()

out = ROOT / "results" / "real"
out.mkdir(parents=True, exist_ok=True)
cal = pickle.load(open(ROOT / "models/calibrator.pkl", "rb"))
ens = Predictor(a.models, n_iter=3)
raft = oflow.RAFT(large=True)
SUB, STEP, WIN = 41, 10, 5
rows, agree = [], []
SHORT = {"DIC (IC-GN)": "dic", "RAFT + RefineNet": "ai", "RAFT (pretrained)": "raft", "DIS": "dis"}


def timed(fn, n=2):
    """Run twice, report the second (warm) time."""
    for _ in range(n):
        r = fn()
    return r


for name in PAIRS:
    ref8, de8 = load_pair(name)
    ref, de, pinfo = preprocess(ref8, de8)
    print(name, pinfo, flush=True)
    H, W = ref.shape
    roi = feature_mask(ref8)
    res = {}
    print(name, ref.shape, flush=True)
    # ---- classical DIC ----
    dg = SubsetDIC(subset=SUB, step=STEP, search=8, device="cuda")
    r_gpu = timed(lambda: dg.run(ref, de, roi=roi))
    rows.append(dict(pair=name, method="DIC (IC-GN) GPU", time_ms=1000 * r_gpu.time_s, points=int(np.isfinite(r_gpu.u).sum()), **pinfo))
    if a.cpu_dic:
        torch.set_num_threads(max(1, torch.get_num_threads()))
        dc = SubsetDIC(subset=SUB, step=STEP, search=8, device="cpu")
        r_cpu = dc.run(ref, de, roi=roi)
        rows.append(dict(pair=name, method="DIC (IC-GN) CPU", time_ms=1000 * r_cpu.time_s, points=int(np.isfinite(r_cpu.u).sum())))
    XS, YS = r_gpu.xs, r_gpu.ys
    dic_f = np.stack([r_gpu.u, r_gpu.v])
    # ---- optical flow / AI ----
    f, t = timed(lambda: oflow.farneback(ref, de)); res["Farneback"] = f; rows.append(dict(pair=name, method="Farneback (CPU)", time_ms=1000 * t, points=H * W))
    f, t = timed(lambda: oflow.dis(ref, de)); res["DIS"] = f; rows.append(dict(pair=name, method="DIS (CPU)", time_ms=1000 * t, points=H * W))
    f, t = timed(lambda: raft(ref, de)); res["RAFT (pretrained)"] = f; rows.append(dict(pair=name, method="RAFT (pretrained)", time_ms=1000 * t, points=H * W))
    single = Predictor(a.models[:1], n_iter=3)
    f1, sa1, _, t = timed(lambda: single(ref, de)); res["RefineNet"] = f1; rows.append(dict(pair=name, method="RefineNet", time_ms=1000 * t, points=H * W))
    fe, sae, see, t = timed(lambda: ens(ref, de)); res[f"RefineNet x{len(a.models)}"] = fe
    rows.append(dict(pair=name, method=f"RefineNet x{len(a.models)}", time_ms=1000 * t, points=H * W))
    t_raft = rows[-3]["time_ms"]
    fh, sah, seh, t = timed(lambda: ens(ref, de, init=res["RAFT (pretrained)"]))
    res["RAFT + RefineNet"] = fh
    rows.append(dict(pair=name, method="RAFT + RefineNet", time_ms=1000 * t + t_raft, points=H * W))
    # ---- confidence for the AI field (ensemble) ----
    best = "RAFT + RefineNet"
    fbest, sab, seb = fh, sah, seh
    bwd, _, _, _ = ens(de, ref, init=raft(de, ref)[0])
    ft = features(ref, de, fbest, sab, seb, bwd)
    conf = cal.predict(ft)
    # ---- GT-free quality + agreement with DIC ----
    zmask = roi.copy()
    zmask[:30], zmask[-30:], zmask[:, :30], zmask[:, -30:] = False, False, False, False
    q = {}
    for k, f in list(res.items()) + [("DIC (IC-GN)", None)]:
        if f is None:
            from aidic.dic import grid_to_dense
            f = grid_to_dense(r_gpu, H, W)
        z = local_zncc(ref, warp_np(de, np.nan_to_num(f)))
        q[k] = float(np.nanmedian(z[zmask & np.isfinite(f).all(0)]))
        if k != "DIC (IC-GN)":
            fg = f[:, YS, XS]
            ok = np.isfinite(dic_f).all(0) & (r_gpu.zncc > 0.9)
            d = np.sqrt(((fg - dic_f) ** 2).sum(0))[ok]
            if d.size == 0:
                d = np.array([np.nan])
            agree.append(dict(pair=name, method=k, median_diff_to_dic_px=float(np.median(d)), p90_diff_px=float(np.percentile(d, 90)),
                              median_local_zncc=q[k]))
    agree.append(dict(pair=name, method="DIC (IC-GN)", median_diff_to_dic_px=0.0, p90_diff_px=0.0, median_local_zncc=q["DIC (IC-GN)"]))
    # strains on the DIC grid
    strains = {"DIC (IC-GN)": strain_on_grid(dic_f[0], dic_f[1], STEP, WIN)}
    for k in [best, "RAFT (pretrained)", "DIS"]:
        strains[k] = strain_on_grid(res[k][0][YS, XS], res[k][1][YS, XS], STEP, WIN)
    np.savez_compressed(out / f"{name}.npz", ref=ref8, deff=de8, roi=roi, xs=XS, ys=YS, dic=dic_f, dic_z=r_gpu.zncc,
                        ai=fbest.astype(np.float32), conf=conf, sig_a=sab, sig_e=seb, raft=res["RAFT (pretrained)"],
                        dis=res["DIS"], **{f"strain_{SHORT[k]}_{c}": v for k, s in strains.items() for c, v in s.items()},
                        **{f"feat_{k}": v.astype(np.float32) for k, v in ft.items()})
    print(pd.DataFrame([r for r in rows if r["pair"] == name]).to_string(), flush=True)
    print(pd.DataFrame([r for r in agree if r["pair"] == name]).round(4).to_string(), flush=True)

pd.DataFrame(rows).to_csv(ROOT / "results/tables/real_runtime.csv", index=False)
pd.DataFrame(agree).to_csv(ROOT / "results/tables/real_agreement.csv", index=False)
