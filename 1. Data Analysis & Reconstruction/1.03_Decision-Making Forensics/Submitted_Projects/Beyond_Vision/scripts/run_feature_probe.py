"""What `ridge_dark` and `stripe_peak` respond to (review round 2, R2-03). LABEL-FREE.

Synthetic 20x20 images with known structure, plus the real set-A DEV candidates that score
highest and lowest on each feature. No choice enters. Writes
reports/feature_probe_synthetic.json and reports/figures/feature_probe.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dmf import dataset, experiment, features, io

AMPLITUDE = 0.35
PROBED = ("ridge_dark", "stripe_peak")
SHOWN = ("ridge_dark", "stripe_peak", "dark_tail", "bright_tail", "grad_mean", "coherence")
INK, MUTED = "#1f2328", "#57606a"


def probes() -> dict[str, np.ndarray]:
    """Synthetic patches: flat, one dark line, one bright line, sinusoidal stripes, one step edge."""
    x = np.arange(io.PATCH)
    line = np.exp(-0.5 * (x - 9.5) ** 2)[None, :] * np.ones((io.PATCH, 1))     # Gaussian profile, sigma = 1 px
    flat = np.full((io.PATCH, io.PATCH), 0.5)
    return {
        "flat": flat,
        "dark line": flat - AMPLITUDE * line,
        "bright line": flat + AMPLITUDE * line,
        "sinusoidal stripes": flat + AMPLITUDE * np.sin(2 * np.pi * x / 5.0)[None, :],
        "step edge": flat + AMPLITUDE * np.where(x < 10, -1.0, 1.0)[None, :],
    }


def main() -> None:
    cfg = experiment.load_config(io.project_root() / "configs/dev_experiments.json")
    synthetic = {name: {k: float(v) for k, v in features.content_features(p).items()} for name, p in probes().items()}
    for name, row in synthetic.items():
        print(f"{name:>20}: " + "  ".join(f"{k} {row[k]:.4f}" for k in SHOWN))

    sets = dataset.load_candidate_sets()
    real = {}
    for set_name, cs in sets.items():
        patches = cs.patches[dataset.DEV_STEPS].reshape(-1, io.PATCH, io.PATCH)
        f = features.content_features(patches)
        span = patches.max((1, 2)) - patches.min((1, 2))
        real[set_name] = {
            "n_candidates": len(patches),
            "intensity_range_quantiles": dict(zip(("min", "p01", "p05", "median", "max"),
                                                  np.quantile(span, [0, 0.01, 0.05, 0.5, 1]).tolist())),
            "stripe_peak_at_clip_1.0": int((f["stripe_peak"] >= 1.0).sum()),
            "quantiles": {k: dict(zip(("p05", "median", "p95"), np.quantile(f[k], [0.05, 0.5, 0.95]).tolist()))
                          for k in PROBED},
            "spearman_with": {k: {o: float(np.corrcoef(np.argsort(np.argsort(f[k])), np.argsort(np.argsort(f[o])))[0, 1])
                                  for o in ("dark_tail", "bright_tail", "grad_mean", "std")} for k in PROBED},
        }
        print(f"set {set_name}: smallest patch range {span.min():.3f}; stripe_peak clipped at 1.0 for "
              f"{real[set_name]['stripe_peak_at_clip_1.0']} of {len(patches)} candidates")

    patches = sets["A"].patches[dataset.DEV_STEPS].reshape(-1, io.PATCH, io.PATCH)
    f = features.content_features(patches)
    fig, axes = plt.subplots(5, 5, figsize=(9.2, 10.4))
    for ax, (name, p) in zip(axes[0], probes().items()):
        ax.imshow(p, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{name}\nridge_dark {synthetic[name]['ridge_dark']:.3f}\nstripe_peak {synthetic[name]['stripe_peak']:.2f}",
                     fontsize=8.5, color=INK)
    rows = [("ridge_dark", "highest", -1), ("ridge_dark", "lowest", 1), ("stripe_peak", "highest", -1), ("stripe_peak", "lowest", 1)]
    for r, (feat, which, direction) in enumerate(rows, start=1):
        order = np.argsort(direction * f[feat])[:5]
        for ax, i in zip(axes[r], order):
            ax.imshow(patches[i], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{feat} {f[feat][i]:.3f}", fontsize=8.5, color=INK)
        axes[r, 0].set_ylabel(f"{which}\n{feat}", fontsize=9, color=INK)
    axes[0, 0].set_ylabel("synthetic", fontsize=9, color=INK)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#d0d7de")
    fig.suptitle("What ridge_dark and stripe_peak respond to (label-free)", fontsize=12, color=INK, y=0.985)
    fig.text(0.5, 0.012, "Top row: synthetic patches, same amplitude. Other rows: real set-A DEV candidates ranked by the feature; "
             "raw intensity scale 0-1. No choice data.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.965))
    out = io.project_root() / "reports/figures/feature_probe.png"
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")
    experiment.save_result(io.project_root() / "reports/feature_probe_synthetic.json", {
        "label_free": True, "amplitude": AMPLITUDE,
        "synthetic": synthetic, "real_dev_candidates": real}, cfg,
        partition="synthetic images and DEV candidate patches; no choice data")


if __name__ == "__main__":
    main()
