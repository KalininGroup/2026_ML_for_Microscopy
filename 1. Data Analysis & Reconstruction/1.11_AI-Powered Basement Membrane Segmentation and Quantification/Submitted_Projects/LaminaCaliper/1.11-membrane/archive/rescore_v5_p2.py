import sklearn.ensemble  # must precede torch: fixes the libomp clash
"""P2: re-score the FROZEN v5 U-Net with the tolerance metric (metric_v2.py). No training, no tuning.

  python rescore_v5_p2.py --smoke   # <=5 inference tiles on a crop of TRAIN 38, writes only to results/v5_smoke/, never opens TEST
  python rescore_v5_p2.py           # TRAIN 38 first (inference from v5_unet_best.pt, threshold from frozen json = 0.9),
                                    # then the three stored TEST .npy predictions exactly as they are

Metric is computed on the 5.51 nm detection grid (where the stored predictions live); the tolerance is in nm, so it is
the same physical distance on every image. SEPARATION numbers are not recomputed here.
TEST images 39/44/46 choose nothing: no threshold, tolerance or model is selected with them.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import detector_v5_rf as C            # reuse: load_native, to5, clean, dice, log, RES/OUT, TRAIN/TEST
import detector_v5_unet as U          # reuse: UNet, prep, infer
import metric_v2 as M
import torch

SEED = 0
HELD = "TEM 38"
TOLS = [10, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150]
P2 = C.RES / "p2_metric" if not C.SMOKE else C.OUT
FIG = C.RES / "figures_final"
log = C.log
WRITTEN = []


def score(name, pred, mask, px5, px_native, stage):
    pred, mask = np.asarray(pred).astype(bool), np.asarray(mask).astype(bool)
    assert pred.shape == mask.shape, (pred.shape, mask.shape)
    row = dict(image=name, px_nm_native=px_native, dice=C.dice(pred, mask))
    for t in (25, 50, 100):
        m = M.centreline_f1(pred, mask, px5, t)
        row[f"f1_{t}"] = m["f1"]
        if t == 50:
            row["precision_50"], row["recall_50"] = m["precision"], m["recall"]
    row["cldice"] = M.cl_dice(pred, mask, px5)
    row["area_ratio"] = M.area_ratio(pred, mask)
    row["stage"] = stage
    curve = []
    for t in TOLS:
        m = M.centreline_f1(pred, mask, px5, t)
        curve.append(dict(image=name, px_nm_native=px_native, tol_nm=t, precision=m["precision"],
                          recall=m["recall"], f1=m["f1"], stage=stage))
    log(f"{name} [{stage}] native {px_native} nm, scored at {px5} nm: Dice {row['dice']:.3f}, F1@25/50/100 "
        f"{row['f1_25']:.3f}/{row['f1_50']:.3f}/{row['f1_100']:.3f} (P {row['precision_50']:.3f}, R {row['recall_50']:.3f}), "
        f"clDice {row['cldice']:.3f}, area_ratio {row['area_ratio']:.2f}")
    return row, curve


def held_out_prediction(smoke):
    thr = json.load(open(C.RES / "detector_v5_frozen.json"))["unet"]["threshold"]
    img, mask, px = C.load_native(HELD)
    z, mask5, px5 = U.prep(HELD)
    if smoke:                              # 512 x 1024 crop -> 3 tiles (stride 256)
        z, mask5 = z[:512, :1024], mask5[:512, :1024]
    net = U.UNet().to(U.DEV)
    net.load_state_dict(torch.load(C.RES / "v5_unet_best.pt", map_location=U.DEV))
    t = time.time()
    p = U.infer(net, z)
    log(f"inference {HELD}: shape {z.shape}, {time.time()-t:.0f} s, threshold {thr} (from detector_v5_frozen.json)")
    return C.clean(p >= thr, px5), mask5, px5, px, thr


def make_figure(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S0 = pd.read_csv(C.RES / "p2_metric" / "p2_synthetic_checks.csv")
    S = S0[S0.case == "S1_shift"]
    J = S0[S0.case == "S6_jitter"].assign(sigma=lambda d: d.variant.astype(float))
    BLUE, ORANGE = "#257de0", "#f47230"
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax[0].plot(S.shift_nm, S.dice, "o-", color=BLUE, label="Dice, rigid shift")
    ax[0].plot(S.shift_nm, S.f1_50, "s-", color=ORANGE, label="centreline F1 within 50 nm, rigid shift")
    if len(J):
        ax[0].plot(J.sigma, J.dice, "o--", color=BLUE, mfc="white", label="Dice, jitter (sigma)")
        ax[0].plot(J.sigma, J.f1_50, "s--", color=ORANGE, mfc="white", label="centreline F1 within 50 nm, jitter (sigma)")
    ax[0].axvline(50, color="#666666", ls=":", lw=1); ax[0].text(52, 0.25, "50 nm tolerance", fontsize=8, color="#666666")
    ax[0].axvspan(0, 42, color="#00b894", alpha=0.08); ax[0].text(2, 0.04, "still inside the 84 nm brush stroke", fontsize=8)
    ax[0].set_xlabel("rigid shift of a perfect line (solid) or random wobble sigma along it (dashed), nm")
    ax[0].set_ylabel("score (1 = perfect)")
    ax[0].set_ylim(-0.02, 1.05); ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title("A  Synthetic test: a correct line sitting off-centre", loc="left", fontsize=10)
    groups = [(3.38, "native pixel 3.38 nm"), (5.51, "native pixel 5.51 nm")]
    x, xt, xl, gl, i = [], [], [], [], 0
    for px, lab in groups:
        sub = R[np.isclose(R.px_nm_native, px, atol=0.05)].sort_values("image")
        start = i
        for _, r in sub.iterrows():
            ax[1].bar(i - 0.2, r.dice, 0.38, color=BLUE, label="Dice" if i == 0 else None)
            ax[1].bar(i + 0.2, r.f1_50, 0.38, color=ORANGE, label="centreline F1 within 50 nm" if i == 0 else None)
            ax[1].text(i - 0.2, r.dice + 0.01, f"{r.dice:.2f}", ha="center", fontsize=8)
            ax[1].text(i + 0.2, r.f1_50 + 0.01, f"{r.f1_50:.2f}", ha="center", fontsize=8)
            tag = "held-out TRAIN" if r.stage == "train_heldout" else "TEST"
            xt.append(i); xl.append(f"{r.image.replace('TEM ', '')}\n{tag}"); i += 1
        gl.append(((start + i - 1) / 2, lab)); i += 1
    ax[1].set_xticks(xt); ax[1].set_xticklabels(xl, fontsize=9)
    for gx, lab in gl:
        ax[1].text(gx, -0.2, lab, ha="center", fontsize=9, fontweight="bold", transform=ax[1].get_xaxis_transform())
    ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("score vs doctor's mask"); ax[1].legend(fontsize=9, loc="upper right")
    ax[1].set_title("B  Frozen v5 U-Net, per image (groups not pooled)", loc="left", fontsize=10)
    fig.suptitle("Metric v2: position within 50 nm, not overlap with an 84 nm brush stroke", x=0.01, ha="left")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.22, wspace=0.22)
    fn = FIG / "10_metric_v2.png"
    fig.savefig(fn, dpi=130); plt.close(fig)
    return fn


def fig_only():
    """Redraw 10_metric_v2.png from the saved p2_v5_rescore.csv and the synthetic CSV (no inference)."""
    R = pd.read_csv(C.RES / "p2_metric" / "p2_v5_rescore.csv")
    log("redraw figure only, from saved CSVs:", make_figure(R))


def main():
    if "--fig-only" in sys.argv:
        return fig_only()
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    log("start", t0, "args", sys.argv[1:], "seed", SEED, "smoke", C.SMOKE, "output dir", P2)
    np.random.seed(SEED); torch.manual_seed(SEED)
    P2.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    pred, mask5, px5, px, thr = held_out_prediction(C.SMOKE)
    r, c = score(HELD, pred, mask5, px5, px, "train_heldout")
    rows.append(r); curves += c
    if C.SMOKE:
        pd.DataFrame(rows).to_csv(P2 / "p2_v5_rescore_smoke.csv", index=False)
        WRITTEN.append(str(P2 / "p2_v5_rescore_smoke.csv"))
        log("smoke finished OK (TEST not opened); files written:", WRITTEN)
        return
    for name in C.TEST:
        img, mask, pxn = C.load_native(name)
        _, m5, p5 = C.to5(img, mask, pxn)
        pr = np.load(C.RES / f"v5_pred_unet_{name.replace(' ', '_')}.npy")
        r, c = score(name, pr, m5, p5, pxn, "test")
        rows.append(r); curves += c
    R = pd.DataFrame(rows)
    R.to_csv(P2 / "p2_v5_rescore.csv", index=False)
    pd.DataFrame(curves).to_csv(P2 / "p2_tolerance_curve.csv", index=False)
    WRITTEN.extend([str(P2 / "p2_v5_rescore.csv"), str(P2 / "p2_tolerance_curve.csv")])
    WRITTEN.append(str(make_figure(R)))
    T = R[R.stage == "test"]
    for px, g in T.groupby("px_nm_native"):
        log(f"TEST group native {px} nm (n={len(g)}): mean Dice {g.dice.mean():.3f}, mean F1@50 {g.f1_50.mean():.3f}, "
            f"max area_ratio {g.area_ratio.max():.2f}")
    log(f"SECONDARY_v2 (descriptive, 3 TEST images, groups not pooled in any plot): mean F1@50 {T.f1_50.mean():.3f}, "
        f"max area_ratio {T.area_ratio.max():.2f}")
    log("end", time.strftime("%Y-%m-%d %H:%M:%S"), "files written:", WRITTEN)


if __name__ == "__main__":
    main()
