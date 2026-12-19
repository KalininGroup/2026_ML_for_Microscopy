"""Shared figure style (validated default categorical palette, light mode, static PNG)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"

# fixed colour per method (colour follows the entity, never its rank)
METHOD_COLOR = {
    "starter-gaussian": NEUTRAL,
    "starter-raw": "#c8c8c8",
    "fstar": SERIES[0],
    "heatmap": SERIES[1],
    "fused": SERIES[2],
    "enh-unet_denoise": SERIES[4],
}
METHOD_LABEL = {
    "starter-raw": "Starter, raw",
    "starter-gaussian": "Starter, Gaussian",
    "fstar": "F* (raw)",
    "heatmap": "U-Net heatmap",
    "heatmap-simple": "U-Net heatmap, simple confidence (ablation)",
    "fused": "Trust-fused (ours)",
    "fused-tb": "Trust-fused, post-hoc tie-break",
    "fstar-nn": "F* (raw), post-hoc NN scale",
    "heatmap-nn": "U-Net heatmap, post-hoc NN scale",
    "fused-nn": "Trust-fused, post-hoc NN scale",
    "enh-gaussian": "F* + Gaussian",
    "enh-median": "F* + median",
    "enh-nlm": "F* + NLM",
    "enh-tv": "F* + TV",
    "enh-wavelet": "F* + wavelet",
    "enh-bm3d": "F* + BM3D",
    "enh-unet_denoise": "F* + U-Net denoiser",
    "enh-nlm_sigma1": "F* + NLM (σ=1, misspecified)",
    "enh-wavelet_sigma1": "F* + wavelet (σ=1, misspecified)",
}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": NEUTRAL,
        "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False, "figure.dpi": 150,
        "savefig.bbox": "tight", "text.color": TEXT,
    })
