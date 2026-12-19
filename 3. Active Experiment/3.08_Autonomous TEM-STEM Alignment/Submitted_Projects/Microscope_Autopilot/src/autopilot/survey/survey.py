"""Run a survey: acquire a tile grid, triage it with routed models, draw the mosaic + overlay."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..router import Router  # noqa: E402
from .mosaic import acquire_grid, stitch  # noqa: E402
from .triage import triage_tiles  # noqa: E402

# one colour per served model; text labels are always drawn too (colour is never the only signal)
PALETTE = ["#3b82f6", "#a855f7", "#22c55e", "#f59e0b", "#ef4444", "#14b8a6"]


def _family(model: str) -> str:
    return model.rsplit("/", 1)[-1].split("-ultrafast")[0]


def overlay_figure(mosaic: np.ndarray, results: list[dict], rows: int, cols: int,
                   step_px: int, tile_h: int, tile_w: int) -> plt.Figure:
    models = sorted({r["served_model"] for r in results})
    color = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}
    fig, ax = plt.subplots(figsize=(9, 9), dpi=110)
    ax.imshow(mosaic, cmap="gray")
    ax.set_axis_off()
    for r in results:
        i = r["tile"]
        row, col = divmod(i, cols)
        y0, x0 = row * step_px, col * step_px
        c = color[r["served_model"]]
        ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), tile_w, tile_h, fill=False,
                                   edgecolor=c, linewidth=2.5))
        ax.text(x0 + 4, y0 + 12, _family(r["served_model"]), color="white", fontsize=7,
                bbox=dict(facecolor=c, alpha=0.75, pad=1.2, edgecolor="none"))
        ax.text(x0 + tile_w - 4, y0 + tile_h - 6, f"{r['label']}", color="white", fontsize=7,
                ha="right", bbox=dict(facecolor="black", alpha=0.55, pad=1.2, edgecolor="none"))
    handles = [plt.Line2D([0], [0], color=color[m], lw=4, label=_family(m)) for m in models]
    ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.85)
    return fig


def run_survey(router: Router, scope, *, rows: int = 3, cols: int = 3,
               step_x_nm: float = 5.0, step_y_nm: float = 5.0, pixel_nm: float = 8.0 / 224.0,
               focus_offsets_nm: list[float] | None = None, base_defocus_nm: float | None = None,
               out_dir: str | Path = "docs/figures", board: str = "survey") -> dict:
    tiles = acquire_grid(scope, rows, cols, step_x_nm, step_y_nm, focus_offsets_nm, base_defocus_nm)
    mosaic = stitch(tiles, rows, cols, step_px=int(round(step_x_nm / pixel_nm)))
    results = triage_tiles(router, tiles, board=board)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
    ax.imshow(mosaic, cmap="gray")
    ax.set_axis_off()
    fig.tight_layout()
    mosaic_path = out / "survey_mosaic.png"
    fig.savefig(mosaic_path, bbox_inches="tight")
    plt.close(fig)

    h, w = tiles[0].shape
    fig2 = overlay_figure(mosaic, results, rows, cols, int(round(step_x_nm / pixel_nm)), h, w)
    overlay_path = out / "survey_overlay.png"
    fig2.savefig(overlay_path, bbox_inches="tight")
    plt.close(fig2)
    return {"tiles": len(tiles), "mosaic": str(mosaic_path), "overlay": str(overlay_path),
            "results": results}
