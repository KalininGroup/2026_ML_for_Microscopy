"""Quasi-online evaluation pipeline (demo).

Watches a folder of frames (frame_000.png is the reference).  For every new frame it computes
displacement, strain, confidence and a few key values, writes a dashboard PNG and appends a row
to a CSV -- before the next frame arrives.  Two modes:
  * 'reference'   : frame n vs reference (default)
  * 'incremental' : frame n vs n-1, the previous field is used as initial guess and the
                    increments are composed (u_total(X) = u_prev(X) + du(X + u_prev(X))).
Run with --make_demo to first synthesise a loading sequence (tension + growing crack) from the
real SEM reference image, so that the pipeline can be checked against ground truth.
"""
import argparse, glob, pickle, sys, time
from pathlib import Path

import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic import synth  # noqa: E402
from aidic.data import feature_mask, load_pair  # noqa: E402
from aidic.net import Predictor  # noqa: E402
from aidic.plotstyle import CONF, DIV, setup  # noqa: E402
from aidic.strain import strain_on_grid  # noqa: E402
from aidic.uncertainty import features, warp_np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--folder", default=str(ROOT / "data" / "live_demo"))
ap.add_argument("--mode", default="reference", choices=["reference", "incremental"])
ap.add_argument("--make_demo", action="store_true")
ap.add_argument("--n_frames", type=int, default=8)
ap.add_argument("--size", type=int, default=768)
ap.add_argument("--um_per_px", type=float, default=0.0)
a = ap.parse_args()
setup()
folder = Path(a.folder)
dash = ROOT / "results" / "figures" / "live"
dash.mkdir(parents=True, exist_ok=True)

if a.make_demo:
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*"):
        f.unlink()
    ref8, _ = load_pair("bmp_x2500")
    m = feature_mask(ref8)
    S = a.size
    # crop a clean region (no fiducial) at native scale, treat it as a 2x oversampled source
    y0, x0 = 700, 1100
    src = torch.as_tensor(ref8[y0:y0 + 2 * S, x0:x0 + 2 * S].astype(np.float32) / 255, device="cuda")
    g = torch.Generator("cuda").manual_seed(5)
    gts = []
    for n in range(a.n_frames):
        lam = n / (a.n_frames - 1)
        comps = [synth._affine([0.3 * lam, -0.5 * lam], [[-0.004 * lam, 0], [0, 0.012 * lam]], (S / 2, S / 2))]
        fld = synth.Field("series", comps, None)
        if lam > 0.45:  # crack nucleates at the right edge and grows to the left
            L = (lam - 0.45) / 0.55
            fld.crack = dict(tip=(S * (1 - 0.6 * L), S * 0.62), angle=0.0 + np.pi * 0, opening=4.0 * L, length=0.6 * S * max(L, 0.05))
            fld.crack["angle"] = 0.0  # crack line runs along +x towards the tip from the left? -> flip below
            fld.crack["angle"] = np.pi  # direction mouth->tip points to -x (mouth at the right edge)
        p = synth.render_pair(src, fld, S, S, dict(noise=0.01, quantize=True), g)
        img = p.ref if n == 0 else p.deff
        iio.imwrite(folder / f"frame_{n:03d}.png", (img.cpu().numpy() * 255).round().astype(np.uint8))
        gts.append(p.flow.cpu().numpy())
    np.save(folder.parent / "live_demo_gt.npy", np.stack(gts))
    print("demo sequence written to", folder)

models = sorted(glob.glob(str(ROOT / "models" / "refine_s[0-9].pt")))
pred = Predictor(models, n_iter=3)
cal = pickle.load(open(ROOT / "models/calibrator_fast.pkl", "rb"))  # no backward pass
gt_path = folder.parent / "live_demo_gt.npy"
GT = np.load(gt_path) if gt_path.exists() else None

frames = sorted(folder.glob("frame_*.png"))
ref = iio.imread(frames[0]).astype(np.float32) / 255
H, W = ref.shape
log = []
prev_img, u_total = ref, np.zeros((2, H, W), np.float32)
STEP = 8
ys, xs = np.mgrid[STEP:H - STEP:STEP, STEP:W - STEP:STEP]
for n, fp in enumerate(frames[1:], start=1):
    cur = iio.imread(fp).astype(np.float32) / 255
    t0 = time.perf_counter()
    if a.mode == "reference":
        flow, sa, se, _ = pred(ref, cur, init=u_total)  # previous result as initial guess
    else:
        du, sa, se, _ = pred(prev_img, cur)
        # compose: u_total(X) = u_prev(X) + du(X + u_prev(X))
        du_at = np.stack([warp_np(du[k], u_total) for k in range(2)])
        flow = u_total + du_at
    t_flow = time.perf_counter() - t0
    st = strain_on_grid(flow[0][ys, xs], flow[1][ys, xs], STEP, 5)
    ft = features(ref, cur, flow, sa, se)
    conf = cal.predict(ft)
    t_all = time.perf_counter() - t0
    # virtual extensometer: two points 60% of the height apart on the vertical centre line
    pA, pB = (W // 2, int(0.2 * H)), (W // 2, int(0.8 * H))
    lA = np.array(pA) + flow[:, pA[1], pA[0]]
    lB = np.array(pB) + flow[:, pB[1], pB[0]]
    ext = (np.linalg.norm(lB - lA) - np.linalg.norm(np.subtract(pB, pA))) / np.linalg.norm(np.subtract(pB, pA))
    row = dict(frame=n, runtime_ms_flow=1000 * t_flow, runtime_ms_total=1000 * t_all,
               eyy_mean=float(np.nanmean(st["eyy"])), exx_mean=float(np.nanmean(st["exx"])),
               evm_p99=float(np.nanpercentile(st["evm"], 99)), extensometer=float(ext),
               frac_low_conf=float((conf < 0.5).mean()))
    if GT is not None:
        e = np.sqrt(((flow - GT[n]) ** 2).sum(0))[16:-16, 16:-16]
        row["rmse_px_vs_truth"] = float(np.sqrt(np.mean(e ** 2)))
        row["median_err_px"] = float(np.median(e))
    log.append(row)
    prev_img, u_total = cur, flow
    # dashboard
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.4))
    ext_ = [0, W, H, 0]
    ax[0].imshow(cur, cmap="gray"); ax[0].set_title(f"frame {n}")
    for k, (lab, f) in enumerate([("u (px)", flow[0]), ("v (px)", flow[1])]):
        lim = np.nanpercentile(np.abs(f), 99) + 1e-6
        im = ax[1 + k].imshow(f, cmap=DIV, vmin=-lim, vmax=lim); ax[1 + k].set_title(lab); plt.colorbar(im, ax=ax[1 + k], fraction=0.046)
    lim = np.nanpercentile(np.abs(st["eyy"]), 99) * 100 + 1e-6
    ax[3].imshow(cur, cmap="gray", extent=ext_)
    im = ax[3].imshow(st["eyy"] * 100, cmap=DIV, vmin=-lim, vmax=lim, alpha=0.75, extent=ext_)
    ax[3].set_title("eps_yy (%) on image"); plt.colorbar(im, ax=ax[3], fraction=0.046)
    im = ax[4].imshow(conf, cmap=CONF, vmin=0, vmax=1); ax[4].set_title("confidence P(err<0.1 px)"); plt.colorbar(im, ax=ax[4], fraction=0.046)
    for x in ax: x.set_xticks([]); x.set_yticks([]); x.grid(False)
    fig.suptitle(f"{a.mode} mode | frame {n} | {1000*t_all:.0f} ms total ({1000*t_flow:.0f} ms flow) | "
                 f"extensometer {100*ext:.3f}% | low-confidence pixels {100*row['frac_low_conf']:.1f}%", fontsize=10)
    fig.savefig(dash / f"{a.mode}_frame_{n:03d}.png", dpi=110)
    plt.close(fig)
    print(row, flush=True)

df = pd.DataFrame(log)
df.to_csv(ROOT / f"results/tables/live_{a.mode}.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
ax[0].plot(df.frame, 100 * df.eyy_mean, "o-", color="#257de0", label="mean eps_yy (AI)")
ax[0].plot(df.frame, 100 * df.extensometer, "s--", color="#f47230", label="virtual extensometer (AI)")
if GT is not None:
    ax[0].plot(df.frame, [1.2 * (n / (len(frames) - 1)) for n in df.frame], "k:", label="applied far-field eps_yy\n(crack opening adds on top)")
ax[0].set_xlabel("frame"); ax[0].set_ylabel("strain (%)"); ax[0].legend(frameon=False)
ax[1].plot(df.frame, 100 * df.frac_low_conf, "o-", color="#b8431b"); ax[1].set_xlabel("frame"); ax[1].set_ylabel("low-confidence pixels (%)")
ax[1].set_title("confidence evolution (crack appears ~frame 4)")
ax[2].bar(df.frame, df.runtime_ms_total, color="#257de0"); ax[2].set_xlabel("frame"); ax[2].set_ylabel("ms per 768x768 frame (frame 1 incl. warm-up)")
fig.tight_layout(); fig.savefig(ROOT / f"results/figures/live_{a.mode}_summary.png", dpi=150)
print(df.round(5).to_string())
