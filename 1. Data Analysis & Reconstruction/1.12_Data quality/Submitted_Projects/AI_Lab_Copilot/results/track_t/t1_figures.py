"""Track T figures: how good is the tip network, and how good is its own error estimate?

    conda run -n microhack python results/track_t/t1_figures.py <checkpoint.pt>     (from the repo root)

Uses the same tune windows as the training evaluation (every 3rd window of tune + tune_sparse, never trained on).
Writes three PNGs next to this script:
  t1_error_estimate.png  the network's estimate of its own kernel error against the actual error
  t1_accuracy.png        share of windows below each kernel error (network vs nominal tip); radius pred vs true
  t1_tip_gallery.png     one window per damage class (the one with the median error of its class, not picked
                         by hand): image, true / predicted tip, cross-sections through the apex
Kernel error = mean |predicted - true| tip height (nm) over the part of the tip that can touch the surface
(both clipped at the window's relief), the training metric (`tipnet.kernel_l1`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot.contracts import CLASSES, NOMINAL_TIP                      # noqa: E402
from copilot.learned import data                                         # noqa: E402
from copilot.learned.tipnet import (KERNEL_HALF, TipNet, effective_radius, kernel_l1, pack_tip,  # noqa: E402
                                    packed_to_render, render)
from copilot.learned.train import EVAL_EVERY, EVAL_LISTS, Windows        # noqa: E402

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


@torch.no_grad()
def predict(checkpoint: str):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint, map_location=dev, weights_only=False)
    net = TipNet().to(dev).eval()
    net.load_state_dict(ck["model"])
    paths = data.shards(EVAL_LISTS)
    full = Windows(paths)
    ds = Windows(paths, take=np.arange(0, len(full), EVAL_EVERY))
    res = {k: [] for k in ("err", "err_nom", "est", "r_pred", "r_true", "cls", "pixel", "relief", "idx")}
    nominal = torch.tensor(pack_tip(NOMINAL_TIP), dtype=torch.float32, device=dev)
    i0 = 0
    for x, tip, relief, pixel, cls, radius in DataLoader(ds, batch_size=64, num_workers=2):
        x, tip, relief, pixel = x.to(dev), tip.to(dev), relief.to(dev), pixel.to(dev)
        out = net(x, pixel)
        true = render(*packed_to_render(tip), pixel)
        res["err"].append(kernel_l1(render(out["main"], out["lobes"], pixel), true, relief).cpu())
        res["err_nom"].append(kernel_l1(render(*packed_to_render(nominal.repeat(len(x), 1)), pixel), true, relief).cpu())
        res["est"].append((torch.exp(out["log_err"]) - 0.05).clamp(min=0).cpu())
        res["r_pred"].append(effective_radius(out["main"]).cpu())
        res["r_true"].append(radius)
        res["cls"].append(cls)
        res["pixel"].append(pixel.cpu())
        res["relief"].append(relief.cpu())
        res["idx"].append(torch.arange(i0, i0 + len(x)))
        i0 += len(x)
    res = {k: torch.cat(v).numpy() for k, v in res.items()}
    return res, ds, net, dev, ck.get("step")


def fig_error_estimate(r, step):
    est, err = np.maximum(r["est"], 0.01), np.maximum(r["err"], 0.01)
    rho = np.corrcoef(np.argsort(np.argsort(est)), np.argsort(np.argsort(err)))[0, 1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    a.hexbin(est, err, xscale="log", yscale="log", gridsize=45, cmap="Blues", mincnt=1, bins="log",
             extent=(-2, 2, -2, 2))
    a.plot([0.01, 100], [0.01, 100], color=INK, lw=1, ls="--")
    a.text(0.013, 50, "dashed line: estimate = actual", color=INK, va="top", fontsize=8)
    a.set_xlim(0.01, 100), a.set_ylim(0.01, 100)
    a.set_xlabel("network's estimate of its own kernel error (nm)")
    a.set_ylabel("actual kernel error (nm)")
    a.set_title(f"Hexagon colour: number of windows (darker = more). Rank correlation {rho:.2f}",
                loc="left", fontsize=9, color=MUTED)
    # binned view: split windows into five groups by the estimate, show the actual error spread per group
    edges = np.quantile(r["est"], np.linspace(0, 1, 6))
    groups = [r["err"][(r["est"] >= lo) & (r["est"] <= hi)] for lo, hi in zip(edges[:-1], edges[1:])]
    b.boxplot(groups, whis=(10, 90), showfliers=False, widths=0.55,
              medianprops={"color": BLUE, "lw": 2}, boxprops={"color": MUTED}, whiskerprops={"color": MUTED},
              capprops={"color": MUTED})
    b.set_xticks(range(1, 6), ["lowest\n20 %", "", "middle", "", "highest\n20 %"])
    b.set_xlabel("windows grouped by the network's own error estimate")
    b.set_ylabel("actual kernel error (nm)")
    b.set_yscale("symlog", linthresh=1)
    b.set_ylim(0, 40)
    b.set_title("Box: middle half, line: median, whiskers: 10-90 %", loc="left", fontsize=9,
                color=MUTED)
    fig.suptitle(f"Does the network know when it is wrong?  (t1_run1 step {step}, {len(err)} tune windows)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "t1_error_estimate.png", dpi=150)
    plt.close(fig)
    return rho


def fig_accuracy(r, step):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    post = r["cls"] > 0
    xs = np.linspace(0, 20, 401)
    for sel, style, tag in ((post, "-", "after a tip change"), (~post, ":", "tip unchanged")):
        for key, color, name in (("err", BLUE, "network"), ("err_nom", ORANGE, "nominal tip")):
            a.plot(xs, [(r[key][sel] <= x).mean() * 100 for x in xs], style, color=color, lw=2,
                   label=f"{name}, {tag}")
    a.set_xlabel("kernel error (nm): mean height difference over the touching part of the tip")
    a.set_ylabel("share of windows with at most this error (%)")
    a.set_ylim(0, 100), a.set_xlim(0, 20)
    a.legend(loc="lower right", fontsize=8)
    a.set_title("Higher and further left is better", loc="left", fontsize=9, color=MUTED)
    for x in (1, 5):
        n, m = (r["err"][post] <= x).mean() * 100, (r["err_nom"][post] <= x).mean() * 100
        a.annotate(f"≤ {x} nm after a change:\nnetwork {n:.0f} %, nominal {m:.0f} %", (x, n), (x + 3, n - 25 + 2 * x),
                   fontsize=8, color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    for px, marker in ((1.0, "o"), (5.0, "s")):
        sel = post & (r["pixel"] == px)
        b.scatter(r["r_true"][sel], r["r_pred"][sel], s=10, marker=marker, alpha=0.35, color=BLUE,
                  edgecolors="none", label=f"{px:g} nm/px ({sel.sum()} windows)")
    b.plot([0, 45], [0, 45], color=INK, lw=1, ls="--")
    b.text(43, 44, "perfect", color=INK, ha="right", va="bottom")
    b.axhline(2.0, color=ORANGE, lw=1.5)
    b.text(44, 2.6, "nominal tip (2 nm)", color=INK, ha="right", fontsize=8)
    mae, mae0 = np.abs(r["r_pred"] - r["r_true"])[post].mean(), np.abs(2.0 - r["r_true"])[post].mean()
    b.set_xlabel("true effective radius (nm)")
    b.set_ylabel("predicted effective radius (nm)")
    b.set_xlim(0, 45), b.set_ylim(0, 45)
    b.legend(loc="upper left", fontsize=8, markerscale=1.5)
    b.set_title(f"After a tip change: mean radius error {mae:.1f} nm (nominal tip {mae0:.1f} nm)", loc="left",
                fontsize=9, color=MUTED)
    fig.suptitle(f"How accurate is the predicted tip?  (t1_run1 step {step}, {len(r['err'])} tune windows, "
                 f"{post.sum()} after a tip change)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "t1_accuracy.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def fig_gallery(r, ds, net, dev, step):
    rows = []
    for c in range(5):
        sel = np.flatnonzero((r["cls"] == c) & (r["pixel"] == 1.0) & (r["relief"] >= 10))
        if not len(sel):
            continue
        j = sel[np.argsort(r["err"][sel])[len(sel) // 2]]          # median error of the class: typical, not best
        rows.append((c, int(j)))
    hy, hx = KERNEL_HALF
    fig, axes = plt.subplots(len(rows), 5, figsize=(14, 2.8 * len(rows)),
                             gridspec_kw={"width_ratios": [1.6, 1, 1, 1.25, 1.25]})
    for row, (c, j) in zip(axes, rows):
        x, tip, relief, pixel, cls, radius = (t.unsqueeze(0).to(dev) for t in ds[j])
        out = net(x, pixel)
        k_true = render(*packed_to_render(tip), pixel)[0].cpu().numpy()
        k_pred = render(out["main"], out["lobes"], pixel)[0].cpu().numpy()
        k_nom = render(*packed_to_render(torch.tensor(pack_tip(NOMINAL_TIP), device=dev)[None].float()), pixel)[0].cpu().numpy()
        rel = float(relief)
        img = x[0, 0].cpu().numpy()
        row[0].imshow(img, cmap="gray", aspect="auto", origin="upper")
        row[0].set_title(f"{CLASSES[c].replace('_', ' ')}: input (trace), newest line at the bottom", loc="left",
                         fontsize=8, color=INK)
        row[0].set_xticks([]), row[0].set_yticks([])
        row[0].grid(False)
        crop = (slice(hy - 30, hy + 31), slice(hx - 40, hx + 41))
        info = (f"predicted: error {r['err'][j]:.1f} nm\n(nominal {r['err_nom'][j]:.1f}, own est. {r['est'][j]:.1f})\n"
                f"R true {r['r_true'][j]:.1f}, predicted {r['r_pred'][j]:.1f} nm")
        for ax, k, name in ((row[1], k_true, "true tip"), (row[2], k_pred, info)):
            ax.imshow(np.maximum(k, -rel)[crop], cmap="Blues", vmin=-rel, vmax=0,
                      extent=(-40.5, 40.5, 30.5, -30.5))
            ax.set_title(name, loc="left", fontsize=8, color=INK)
            ax.grid(False)
            ax.set_xlabel("fast axis (nm)", fontsize=7)
        row[1].set_ylabel("slow axis (nm)", fontsize=7)
        for ax, cut, name in ((row[3], (hy, slice(None)), "cut along fast axis"),
                              (row[4], (slice(None), hx), "cut along slow axis")):
            pos = np.arange(-(hx if name.endswith("fast axis") else hy), (hx if name.endswith("fast axis") else hy) + 1)
            ax.plot(pos, np.maximum(k_true[cut], -rel), color=INK, lw=2, label="true")
            ax.plot(pos, np.maximum(k_pred[cut], -rel), color=BLUE, lw=2, label="network")
            ax.plot(pos, np.maximum(k_nom[cut], -rel), color=ORANGE, lw=1.5, ls="--", label="nominal")
            ax.axhline(-rel, color=MUTED, lw=0.8, ls=":")
            ax.set_xlim(-40, 40) if name.endswith("fast axis") else ax.set_xlim(-30, 30)
            ax.set_title(name, loc="left", fontsize=8, color=INK)
            ax.set_xlabel("nm", fontsize=7)
        row[3].set_ylabel("tip height (nm)", fontsize=7)
    axes[0][4].legend(loc="lower right", fontsize=7)
    fig.suptitle(f"Typical predictions per class (median error of its class, 1 nm/px, relief ≥ 10 nm; tip shown "
                 f"down to the depth the scene can reach, dotted line)  t1_run1 step {step}", x=0.01, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "t1_tip_gallery.png", dpi=130)
    plt.close(fig)


def main(checkpoint: str):
    r, ds, net, dev, step = predict(checkpoint)
    rho = fig_error_estimate(r, step)
    fig_accuracy(r, step)
    fig_gallery(r, ds, net, dev, step)
    post = r["cls"] > 0
    print(f"step {step}: {len(r['err'])} windows; kernel error mean {r['err'].mean():.2f} nm (nominal "
          f"{r['err_nom'].mean():.2f}), median {np.median(r['err']):.2f} (nominal {np.median(r['err_nom']):.2f}); "
          f"after a change mean {r['err'][post].mean():.2f} (nominal {r['err_nom'][post].mean():.2f}); "
          f"error estimate rank correlation {rho:.2f}")
    print("written:", ", ".join(p.name for p in sorted(OUT.glob("t1_*.png"))))


if __name__ == "__main__":
    main(sys.argv[1])
