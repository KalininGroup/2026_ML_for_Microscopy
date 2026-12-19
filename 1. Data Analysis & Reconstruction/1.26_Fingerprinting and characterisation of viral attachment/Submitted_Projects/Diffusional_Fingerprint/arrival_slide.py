"""The arrival transient: figure + one standalone slide.

Reads out/winpos_track.parquet (written by window_position.py) and draws, for
every imaging experiment separately and every virus condition separately:

  row 1  absolute log10 MSD(1 frame) in windows 1, 2, 3
  row 2  the PAIRED shift, median over tracks of (window k - window 1)

split into particles that land during the movie (`in_land_analysis`, solid) and
particles already on the surface when recording started (dashed).

Nothing is pooled across imaging days or across cell lines: each column is one
experiment. Error bars are the spread of the per-well medians inside that
condition (2-3 wells), i.e. the same replicate unit the rest of the deck uses.

    python arrival_slide.py

Writes out/fig11_arrival_transient.png, out/arrival_transient.pptx and .pdf.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures  # noqa: E402  (also sets the shared rcParams)
import sarsfp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = HERE / "out"
ROOT = HERE.parent
F = "log_msd1"

EXPS = [("240305_Calu3_D1", "Calu-3 · day 1 (5 Mar)"),
        ("240313_Calu3_D2", "Calu-3 · day 2 (13 Mar)"),
        ("240228_LLC_D1", "LLC · one day (28 Feb)")]
CONDS = [("Wuhan (ancestral)", "na", "Wuhan", figures.SLOT[0]),
         ("Omicron BA.1", "na", "Omicron BA.1", figures.SLOT[1]),
         ("NL63", "active", "NL63 active", "#008a17"),
         ("NL63", "inactive", "NL63 inactive", "#6a4ce2")]


def load() -> pd.DataFrame:
    t = pd.read_parquet(OUT / "winpos_track.parquet")
    t = t[t.groupby("track_id")["win"].transform("nunique") == 3]
    d = sarsfp.load(ROOT)
    t = t.join(d.tracks.set_index("track_id")[["in_land_analysis"]], on="track_id")
    base = t[t.win == 1].set_index("track_id")[F]
    t["shift"] = t[F] - t["track_id"].map(base)
    return t


def _series(g: pd.DataFrame, col: str):
    """Mean over wells of the per-well median, and the min/max across wells."""
    per_well = g.groupby(["well_id", "win"])[col].median().unstack("win")
    per_well = per_well.reindex(columns=[1, 2, 3])
    return (per_well.mean(axis=0).to_numpy(),
            per_well.min(axis=0).to_numpy(),
            per_well.max(axis=0).to_numpy(),
            len(per_well))


def figure(t: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.2), sharex=True)
    x = np.array([1, 2, 3])
    for j, (exp, title) in enumerate(EXPS):
        te = t[t.experiment == exp]
        for row, col in enumerate([F, "shift"]):
            ax = axes[row, j]
            for variant, state, label, c in CONDS:
                g = te[(te.variant == variant) & (te.virus_state == state)]
                if g.empty:
                    continue
                for landing, ls, mk, alpha in [(True, "-", "o", 1.0),
                                               (False, "--", "s", 0.55)]:
                    gg = g[g.in_land_analysis == landing]
                    if gg.empty or gg.well_id.nunique() == 0:
                        continue
                    y, lo, hi, nw = _series(gg, col)
                    if np.all(np.isnan(y)):
                        continue
                    ax.plot(x, y, ls, color=c, marker=mk, ms=5, lw=1.9,
                            alpha=alpha, zorder=3,
                            label=label if (landing and row == 0 and j == 0) else None)
                    ax.vlines(x, lo, hi, color=c, lw=1.0, alpha=alpha * 0.8,
                              zorder=2)
            if row == 1:
                ax.axhline(0, color=figures.INK2, lw=0.9, zorder=1)
            figures._grid(ax, "y")
            ax.set_xticks(x)
            ax.set_xlim(0.75, 3.25)
            if row == 0:
                ax.set_title(title, fontsize=10)
            if row == 1:
                ax.set_xlabel("window position  (40 localisations each)")
            if j == 0:
                ax.set_ylabel("log$_{10}$ MSD(1 frame) / µm²" if row == 0
                              else "paired shift vs window 1")
    # shared y-limits per row so the three experiments are comparable
    for row in range(2):
        lo = min(a.get_ylim()[0] for a in axes[row])
        hi = max(a.get_ylim()[1] for a in axes[row])
        for a in axes[row]:
            a.set_ylim(lo, hi)

    h, _ = axes[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], ls="none"),
          plt.Line2D([], [], color=figures.INK2, ls="-", marker="o", ms=5,
                     label="lands during the movie"),
          plt.Line2D([], [], color=figures.INK2, ls="--", marker="s", ms=5,
                     alpha=0.6, label="already on the surface")]
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.legend(handles=h, frameon=False, fontsize=9.5, ncol=7,
               loc="lower center", bbox_to_anchor=(0.5, 0.035))
    fig.text(0.5, 0.005,
             "Error bars: spread of the per-well medians (2–3 wells per condition). "
             "No curve pools imaging days or cell lines.",
             ha="center", fontsize=9, color=figures.INK2, style="italic")
    fig.savefig(out)
    plt.close(fig)
    print("->", out)


# --------------------------------------------------------------------- the slide
def build_slide():
    from pptx import Presentation
    from pptx.util import Inches
    from pptx.enum.text import MSO_ANCHOR
    import make_deck as D

    prs = Presentation()
    prs.slide_width, prs.slide_height = D.W, D.H
    s = D.slide(prs, "Landing particles settle within one window",
                kicker="Post-hoc · the arrival transient")
    D.bullets(s, [[("Found with the discarded data. ", {"bold": True, "color": D.RED}),
                   ("Every track with ≥ 120 localisations measured three times — its "
                    "1st, 2nd and 3rd block of 40 — so the comparison is paired "
                    "within track and carries no track-length confound.", {})]],
              Inches(1.68), size=14)
    D.picture(s, "fig11_arrival_transient.png", Inches(2.32), width=D.W - 2 * D.M)
    b = D._box(s, D.M, Inches(5.96), D.W - 2 * D.M, Inches(0.66), fill=D.LIGHT)
    b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    D._txt(b.text_frame,
           [("66 % of landing particles slow down between window 1 and 2, against "
             "51 % — chance — for particles already on the surface. ",
             {"bold": True, "color": D.GREEN}),
            ("The median landing track loses 0.073 log units of MSD (×0.85) and then "
             "stays flat; residents move by 0.006 (×0.99). Same transient in all four "
             "virus preparations, on both Calu-3 days and on LLC.", {})],
           size=13.5, color=D.INK, line=1.2)
    D.source(s, "out/fig11_arrival_transient.png · out/winpos_track.parquet · "
                "window_position.py · arrival_slide.py")

    p = OUT / "arrival_transient.pptx"
    prs.save(str(p))
    print("->", p)
    try:
        print("->", D.to_pdf(p))
    except Exception as e:                      # LibreOffice not available
        print(f"   (PDF conversion skipped: {e})")


if __name__ == "__main__":
    t = load()
    figure(t, OUT / "fig11_arrival_transient.png")
    build_slide()
