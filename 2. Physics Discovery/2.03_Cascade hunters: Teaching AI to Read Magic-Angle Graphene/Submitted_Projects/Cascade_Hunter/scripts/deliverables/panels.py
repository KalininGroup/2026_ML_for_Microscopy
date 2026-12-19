"""Data panels for the deck and the write-up, drawn from the challenge dataset and from our task-3 fits."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NAVY = "#0B1F3A"
MUTED = "#5B6B7F"

for f in ("/usr/share/fonts/opentype/inter/Inter-Regular.otf", "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": "#C9D3DF",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titleweight": "semibold", "axes.titlesize": 13, "axes.titlecolor": NAVY})


def _style(ax):
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    ax.tick_params(length=3, width=0.6)


def story(out: Path) -> Path:
    """Theory cascade -> pseudo-experiment -> real measurement, side by side."""
    import cascade_hunters as ch

    th = ch.load_theory("th1.06_xi10_eps6")
    pe_id = next(i for i in ch.pseudo_ids("dev") if ch.load_pseudo(i, "dev")["meta"]["level"] == "hard")
    pe = ch.load_pseudo(pe_id, "dev")
    ex = ch.load_experiment("wong2020", "fig1c_low_res")

    fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.1), dpi=200)
    A = th.Af + th.Ac
    keep = np.abs(th.w) <= 75
    axs[0].pcolormesh(th.w[keep], th.nu, A[:, keep], cmap="magma", shading="auto",
                      vmax=np.percentile(A[:, keep], 99.5), rasterized=True)
    axs[0].set(title="Theory: A(ω, ν)", xlabel="energy ω (meV)", ylabel="filling ν")

    def show(ax, d, title, ylab):
        D = d["didv"]
        ax.pcolormesh(d["bias"], d["gate"], D.T, cmap="magma", shading="auto",
                      vmin=np.percentile(D, 1), vmax=np.percentile(D, 99.5), rasterized=True)
        ax.set(title=title, xlabel="bias V (mV)", ylabel=ylab)

    show(axs[1], pe, "Pseudo-experiment (hard)", "gate (V)")
    show(axs[2], ex, "Real STM map: Wong 2020", "gate (V)")
    for ax in axs:
        _style(ax)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(out, transparent=False, facecolor="white")
    plt.close(fig)
    return out


def hero(out: Path) -> Path:
    """The real Wong 2020 map alone, no axes: the title-slide visual."""
    import cascade_hunters as ch

    ex = ch.load_experiment("wong2020", "fig1c_low_res")
    D = ex["didv"]
    fig = plt.figure(figsize=(6, 6), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.pcolormesh(ex["bias"], ex["gate"], D.T, cmap="magma", shading="gouraud",
                  vmin=np.percentile(D, 1), vmax=np.percentile(D, 99.3), rasterized=True)
    ax.set_axis_off()
    fig.savefig(out)
    plt.close(fig)
    return out


def wong_fit(out: Path) -> Path:
    """Data and best fit of Wong 2020 fig. 1c, cropped from the task-3 output (explore/)."""
    src = ROOT / "explore" / "wong2020_fig1c_low_res" / "best_fit.png"
    im = Image.open(src).convert("RGB")
    w, h = im.size
    im = im.crop((0, int(h * 0.07), w, h))  # drop the bare 'didv' suptitle
    im.save(out)
    return out


def pipeline_body(out: Path) -> Path:
    """The pipeline figure without its own title, for a slide that already has one."""
    im = Image.open(ROOT / "docs" / "cascade_hunter_pipeline.png").convert("RGB")
    w, h = im.size
    im.crop((0, int(h * 140 / 880), w, h)).save(out)
    return out


def build(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return {"story": story(out_dir / "cascade_story.png"), "hero": hero(out_dir / "wong2020_hero.png"), "wong": wong_fit(out_dir / "wong2020_fit.png"),
            "pipeline_body": pipeline_body(out_dir / "pipeline_body.png")}


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    print(build(ROOT / "docs" / "figures"))
