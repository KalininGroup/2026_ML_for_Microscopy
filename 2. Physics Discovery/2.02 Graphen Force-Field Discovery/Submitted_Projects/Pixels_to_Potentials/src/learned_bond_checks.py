"""Robustness checks for the learned image-to-bond network (src/learned_bond.py).

1. Prior-shift test: retrain with the training range of Si-C lengths shifted down
   (1.35-1.75 A) and up (1.45-1.85 A). If the real-data answer comes from the images, it
   should not follow the centre of the training range.
2. Ensemble: 5 networks (different seeds) on the standard range 1.40-1.80 A; the spread of
   their predictions gives a per-Si model uncertainty.
3. Saliency: mean |d prediction / d pixel| over real patches, showing which pixels the
   network uses.

Usage: python learned_bond_checks.py <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from learned_bond import local_lattice, real_patches, train, normalise, HALF  # noqa: E402
from synthetic import mace_field, SCALE  # noqa: E402

EPOCHS = 15


def summary(pred, yte, pte, fr):
    mid = (yte > yte.min() + 0.05) & (yte < yte.max() - 0.05)
    slope, icpt = np.polyfit(yte[mid], pte[mid], 1)
    frames = np.unique(fr); rng = np.random.default_rng(0)
    boot = [np.concatenate([pred[fr == f] for f in rng.choice(frames, len(frames))]).mean() for _ in range(300)]
    return dict(real_mean_A=float(pred.mean()), real_err_A=float(np.std(boot)),
                real_mean_calibrated_A=float((pred.mean() - icpt) / slope),
                test_rmse_A=float(np.sqrt(np.mean((pte[mid] - yte[mid]) ** 2))),
                test_slope=float(slope), test_intercept=float(icpt))


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    lat = local_lattice(*mace_field(out_dir))
    Xr, fr, ne = real_patches(data_dir)
    res = {"prior_shift": {}, "ensemble": {}}
    for lo, hi in ((1.35, 1.75), (1.45, 1.85)):
        _, _, predict, (Xte, yte, pte), _ = train(lat, lo, hi, seed=100, n_epochs=EPOCHS)
        res["prior_shift"][f"{lo:.2f}-{hi:.2f}"] = summary(predict(Xr), yte, pte, fr)
        print(res["prior_shift"], flush=True)
    preds, nets = [], []
    for seed in range(5):
        net, _, predict, (Xte, yte, pte), _ = train(lat, 1.40, 1.80, seed=200 + seed, n_epochs=EPOCHS)
        p = predict(Xr); preds.append(p); nets.append(net)
        res["ensemble"][f"seed{seed}"] = summary(p, yte, pte, fr)
    P = np.array(preds)
    res["ensemble_mean_A"] = float(P.mean())
    res["ensemble_spread_of_means_A"] = float(P.mean(1).std())
    res["per_si_model_sd_A_median"] = float(np.median(P.std(0)))
    (out_dir / "results" / "learned_bond_checks.json").write_text(json.dumps(res, indent=2))

    # saliency of the first ensemble member
    net = nets[0]
    x = torch.tensor(normalise(Xr), requires_grad=True)
    net(x).sum().backward()
    sal = x.grad.abs().mean(0)[0].numpy()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    ax[0].imshow(Xr.mean(0), cmap="gray"); ax[0].set_title("average real Si patch (219 Si)", fontsize=9)
    ax[1].imshow(sal, cmap="magma"); ax[1].set_title("where the network looks\n(mean |gradient|)", fontsize=9)
    for a in ax[:2]:
        a.add_patch(plt.Circle((HALF, HALF), 1.59 / SCALE, fill=False, color="#4CAF7A", lw=1, ls="--"))
        a.axis("off")
    names = list(res["prior_shift"]) + ["1.40-1.80 (5 seeds)"]
    vals = [res["prior_shift"][k]["real_mean_calibrated_A"] for k in res["prior_shift"]] + \
           [np.mean([v["real_mean_calibrated_A"] for v in res["ensemble"].values()])]
    errs = [res["prior_shift"][k]["real_err_A"] for k in res["prior_shift"]] + [res["ensemble_spread_of_means_A"]]
    centres = [1.55, 1.65, 1.60]
    ax[2].errorbar(range(3), vals, yerr=errs, fmt="o", color="#E8743B", capsize=3, label="network answer on real data")
    ax[2].plot(range(3), centres, "x", color="0.4", ms=8, label="centre of training range")
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(names, fontsize=8)
    ax[2].set_ylabel("Si–C seen from above (Å)"); ax[2].legend(fontsize=7)
    ax[2].set_title("prior-shift test: answer must not follow the training range", fontsize=9)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig9_network_checks.png", dpi=150)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
