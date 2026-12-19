"""P3c: convergence curve of one leave-one-image-out fold (hold out TEM 38), v6 stage A recipe.

  python p3c_conv.py [--smoke]

Criteria: results/p3c_conv/p3c_criteria.json (written before any run). TEST is never loaded.
--smoke: 5 iterations, writes to results/p3c_conv/smoke/, and checks that this loop
reproduces detector_v6.train_fold.
"""
import sklearn.ensemble  # noqa: F401  (must precede torch: libomp clash)
import sys
import time

SMOKE = "--smoke" in sys.argv
ARGV = sys.argv[1:]
sys.argv = [sys.argv[0], "--stage", "init"]   # detector_v6 parses argv at import; nothing is run
import detector_v6 as V
import detector_v5_unet as U

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HELD = "TEM 38"
FIT = [n for n in V.TRAIN if n != HELD]
ITERS = 5 if SMOKE else 15000
EVERY = 5 if SMOKE else 1000
CKPT = 500
OUT = V.C.RES / "p3c_conv" / ("smoke" if SMOKE else "")
FIG = OUT / "14_convergence.png" if SMOKE else V.C.RES / "figures_final" / "14_convergence.png"
V6_CSV = V.C.RES / "p3_v6" / "v6_train_loo.csv"


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "[P3C]", *a, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cr = V.crit()
    grid, c = float(cr["T0_grid_study"]["winner_grid_nm"]), cr["coverage_rule"]["c"]
    log("start; args", ARGV, "seed", V.SEED, "device", U.DEV, "fit", FIT, "held", HELD, "grid", grid, "iters", ITERS)
    data = []
    for n in FIT:
        i, m, _ = V.grid_data(n, grid)
        data.append((V.prep_z(i), m, np.argwhere(m)))
    z_held = V.prep_z(V.grid_data(HELD, grid)[0])
    # ---- identical to detector_v6.train_fold
    fr = np.mean([V.make_batch(data, np.random.default_rng(99))[1].mean().item() for _ in range(25)])
    pos_w = (1 - fr) / max(fr, 1e-6)
    torch.manual_seed(V.SEED)
    rng = np.random.default_rng(V.SEED)
    net = U.UNet().to(U.DEV)
    opt = torch.optim.Adam(net.parameters(), lr=U.LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ITERS)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_w), dtype=torch.float32, device=U.DEV))
    ck, curve, rows, it0 = OUT / "p3c_ckpt.pt", OUT / "curve.csv", [], 0
    if ck.exists():
        s = torch.load(ck, map_location=U.DEV, weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"])
        rng.bit_generator.state = s["rng"]; it0, rows = s["it"], s["rows"]
        log("resumed at iteration", it0)
    log(f"pos_weight {pos_w:.1f}")
    t = time.time()
    for it in range(it0 + 1, ITERS + 1):
        x, y = V.make_batch(data, rng)
        lo = net(x); p = torch.sigmoid(lo)
        loss = bce(lo, y) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 100 == 0 or SMOKE:
            log(f"iter {it} loss {loss.item():.4f} lr {sch.get_last_lr()[0]:.2e} ({(time.time() - t) / (it - it0):.2f} s/iter)")
        if it % EVERY == 0:
            prob = U.infer(net, z_held)
            f = V.score(HELD, prob, "fixed", c, grid, "p3c")
            q = V.score(HELD, prob, "coverage", c, grid, "p3c")
            rows.append(dict(iteration=it, f1_50=f["f1_50"], cldice=f["cldice"], dice=f["dice"], area_ratio=f["area_ratio"],
                             f1_50_cov=q["f1_50"], thr_cov=q["threshold_used"]))
            pd.DataFrame(rows).to_csv(curve, index=False)
            torch.save(net.state_dict(), OUT / f"p3c_unet_it{it}.pt")
            log(f"EVAL {it}: F1@50 {f['f1_50']:.3f} clDice {f['cldice']:.3f} Dice {f['dice']:.3f} "
                f"area_ratio {f['area_ratio']:.2f} | coverage-rule F1@50 {q['f1_50']:.3f}")
        if it % CKPT == 0 and it < ITERS:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), it=it,
                            rng=rng.bit_generator.state, rows=rows), ck)
    if ck.exists():
        ck.unlink()
    if SMOKE:
        ref = OUT / "ref_train_fold.pt"
        V.train_fold(FIT, grid, ITERS, ref)
        a, b = torch.load(ref, map_location="cpu"), {k: v.cpu() for k, v in net.state_dict().items()}
        d = max(float(np.abs(a[k].numpy().astype(np.float64) - b[k].numpy()).max()) for k in a)   # numpy: CPU torch ops crash here (OpenMP)
        log(f"equivalence with detector_v6.train_fold after {ITERS} iterations: max weight difference {d:.2e}")
        ref.unlink()
    plot(pd.DataFrame(rows))
    log("end; files:", curve, FIG, OUT)


def plot(D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v6 = pd.read_csv(V6_CSV)
    v6 = float(v6[(v6.image == HELD) & (v6.variant == "baseline") & (v6.rule == "fixed")].f1_50.iloc[0])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(D.iteration, D.f1_50, "-o", color="#257de0", label="this run, threshold 0.9 (the v6 rule)")
    ax.plot(D.iteration, D.f1_50_cov, "--", color="#f47230", lw=1.2, label="same maps, coverage-matched threshold (diagnostic)")
    if (D.iteration == 3000).any():
        y = float(D.f1_50[D.iteration == 3000].iloc[0])
        ax.scatter([3000], [y], s=220, facecolors="none", edgecolors="#191919", zorder=4, label=f"this run at 3000: {y:.3f}")
    ax.scatter([3000], [v6], marker="*", s=220, color="#00b894", zorder=5, label=f"v6 model, trained for exactly 3000: {v6:.3f}")
    ax.axvline(3000, color="#7f8c8d", lw=0.8, ls=":")
    ax.axvspan(11900, 15000, color="#7f8c8d", alpha=0.12, label="learning rate below 10% of its start")
    ax.set_xlim(0, 15500); ax.set_ylim(0, 1)
    ax.set_xlabel("training iteration (cosine schedule over 15000)")
    ax.set_ylabel("centreline F1 within 50 nm")
    ax.set_title("Convergence, one fold: held-out TEM 38 (5.51 nm/px), trained on 11, 17, 26, 28", loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(FIG, dpi=130, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
