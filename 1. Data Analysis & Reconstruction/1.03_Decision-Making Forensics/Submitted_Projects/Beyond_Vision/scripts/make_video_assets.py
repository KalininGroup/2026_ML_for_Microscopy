"""Slides for the two-minute video: 1920 x 1080 PNGs, one message per slide (D-046).

    python scripts/make_video_assets.py --aggregate   # the slides that need only the summary files
    python scripts/make_video_assets.py               # all slides; 01 and 05 also need data/

Presentation only. Every number is read from the committed files of the single LOCKED evaluation
(reports/locked_eval.json), the freeze record and the DEV summaries, through
scripts/make_final_report.py in aggregate mode; nothing is fitted, selected or scored, and the
step-by-step file of held-out choices is never opened. No label is read through the loader except
DEV step 0 of gpt0 and gpt1 for the title slide (unprotected development labels).

Slides and what they are built from:
  01_title            data/ (image, one DEV candidate set, the DEV choices of gpt0 and gpt1 at step 0)
  02_model            nothing (schematic)
  03_protocol         nothing (schematic)
  04_accuracy         summary result
  05_rewards          summary result; data/ for the example windows (label-free model output)
  06_maps             reports/video/assets/06_map_panels.png: the panels rendered for the previous
                      version of the slide (AFM image, three utility maps with the held-out picks),
                      recomposed without redrawing
  07_contrasts        summary result
  08_transfer         summary result
  09_limits           summary result (closing slide)
Alternates without organiser imagery and without step-level choices, for a public video:
  01_title_public     nothing (schematic illustration)
  05_rewards_public   summary result (the cards of 05 without example windows)
  06_maps_public      summary result (top-1 and top-3 counts)
"""
import argparse
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import make_final_report as report
from dmf import dataset, features, io, transfer
from make_figures import COLOUR, GPT, GRID, INK, MUTED, RAMP, ROOT, SURFACE

OUT = ROOT / "reports/video"
NEEDS_PRIVATE = {"01_title": "the raw data", "05_rewards": "the raw data"}
STYLE = {"font.family": ["Arial", "DejaVu Sans"], "font.size": 20, "axes.titlesize": 24, "axes.labelsize": 19, "xtick.labelsize": 18,
         "ytick.labelsize": 19, "savefig.dpi": 120, "savefig.bbox": "standard", "figure.dpi": 120, "grid.linewidth": 1.2}
LIGHT, DARK, PALE = "#f3f3f3", "#0f1b2d", "#c9d1dc"
ABOVE, BELOW = "#54278f", "#a6611a"                              # diverging pair for "above / below chance"; grey midpoint
DIVERGING = LinearSegmentedColormap.from_list("rank", [BELOW, "#f1f1f1", ABOVE])
NAME = {"gpt0": "GPT0", "gpt1": "GPT1", "gpt2": "GPT2"}
BRAND = "Beyond Vision · Challenge 1.3"
X0, X1 = 0.045, 0.955


def minus(text: str) -> str:
    return text.replace("-", "−")


def tint(colour: str, share: float) -> tuple:
    """The colour mixed with white: share = 1 is the colour itself."""
    return tuple(1 - share * (1 - c) for c in to_rgb(colour))


def canvas(face: str = SURFACE):
    return plt.figure(figsize=(16, 9), facecolor=face)


def fitted(fig, x, y, text, size, width, **kw):
    """Text that is shrunk until it fits the given share of the slide width."""
    t = fig.text(x, y, text, fontsize=size, **kw)
    renderer = fig.canvas.get_renderer()
    while t.get_window_extent(renderer).width > width * fig.bbox.width and size > 12:
        size -= 1
        t.set_fontsize(size)
    return t


def head(fig, kicker: str, title: str, sub: str = "", ink: str = INK, soft: str = MUTED) -> None:
    fig.text(X0, 0.945, kicker.upper(), fontsize=17, fontweight="bold", color=soft, va="center")
    fig.text(X1, 0.945, BRAND, fontsize=15, color=soft, ha="right", va="center")
    fitted(fig, X0, 0.878, title, 40, X1 - X0, fontweight="bold", color=ink, va="center")
    if sub:
        fitted(fig, X0, 0.812, sub, 22, X1 - X0, color=soft, va="center")


def foot(fig, text: str, colour: str = MUTED) -> None:
    fig.text(X0, 0.052, textwrap.fill(text, 136), fontsize=16, color=colour, ha="left", va="center", linespacing=1.3)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote reports/video/{name}.png")


def blank_axes(fig):
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.patch.set_alpha(0)
    return ax


def panel(ax, x, y, w, h, face=LIGHT, edge="none", lw=1.5, radius=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=face, edgecolor=edge,
                                linewidth=lw, mutation_aspect=16 / 9))


def arrow(ax, x0, x1, y, colour=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=30, linewidth=3, color=colour))


def chip(ax, x, y, trace, size=22):
    """Run name with its colour mark; the text stays in the text colour."""
    ax.add_patch(Rectangle((x, y - 0.014), 0.008, 0.028, facecolor=COLOUR[trace], edgecolor="none"))
    ax.text(x + 0.016, y, NAME[trace], fontsize=size, fontweight="bold", color=INK, va="center")


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


def window_utilities(src) -> dict:
    """Label-free: utility of every 20 x 20 window of the image under each run's explanation model."""
    if not hasattr(window_utilities, "cache"):
        record = src["record"]
        names = record["feature_names"]
        windows = dataset.all_windows()
        flat = windows.reshape(-1, io.PATCH, io.PATCH)
        design = transfer.stack_representations(features.feature_matrix(features.content_features(flat), names),
                                                features.feature_matrix(features.content_features(features.display_patches(flat)), names))
        out = {"windows": windows}
        for trace in GPT:
            m = record["models"][record["roles"]["explanation"][trace]]
            z = (design[m["representation"]] - np.array(m["mean"])) / np.array(m["scale"])
            out[trace] = (z @ np.array(m["coef"])).reshape(windows.shape[:2])
        window_utilities.cache = out
    return window_utilities.cache


def top_windows(utility: np.ndarray, count: int = 3) -> list[tuple[int, int]]:
    """The highest-utility windows that do not overlap one another (greedy, by utility)."""
    picked = []
    for flat_index in np.argsort(-utility, axis=None):
        y, x = np.unravel_index(flat_index, utility.shape)
        if all(max(abs(y - a), abs(x - b)) >= io.PATCH for a, b in picked):
            picked.append((int(y), int(x)))
        if len(picked) == count:
            break
    return picked


# ------------------------------------------------------------------------------------------ slides
def _title_frame(fig, public: bool):
    ax = blank_axes(fig)
    fig.text(X0, 0.945, "BEYOND VISION", fontsize=19, fontweight="bold", color=INK, va="center")
    fig.text(X1, 0.945, "ML for Microscopy Hackathon 3 · Challenge 1.3", fontsize=15, color=MUTED, ha="right", va="center")
    fitted(fig, X0, 0.872, "Same Image, Different Revealed Preferences", 44, X1 - X0, fontweight="bold", color=INK, va="center")
    fig.text(X0, 0.803, "Reverse-engineering AI decision-making in autonomous microscopy", fontsize=24, color=MUTED, va="center")
    # right column: the facts of the task
    facts = [("1", "AFM image"), ("20", "candidate patches\nper decision"), ("3", "GPT runs,\n100 decisions each"), ("?", "decision preferences\nunknown")]
    for k, (big, label) in enumerate(facts):
        y = 0.675 - k * 0.118
        ax.text(0.795, y, big, fontsize=46, fontweight="bold", color=INK, ha="right", va="center")
        ax.text(0.812, y, label, fontsize=19, color=INK, va="center", linespacing=1.2)
    panel(ax, 0.725, 0.185, 0.23, 0.085, face=LIGHT)
    ax.add_patch(Rectangle((0.737, 0.213), 0.007, 0.03, facecolor=COLOUR["gpt0"], edgecolor="none"))
    ax.add_patch(Rectangle((0.747, 0.213), 0.007, 0.03, facecolor=COLOUR["gpt1"], edgecolor="none"))
    ax.text(0.763, 0.228, "GPT0 and GPT1 were offered\nidentical candidates", fontsize=16, color=INK, va="center", linespacing=1.25)
    fitted(fig, X0, 0.098, "What makes a microscopy patch valuable to an AI agent?", 32, 0.9, fontweight="bold", color=INK, va="center")
    return ax


def _pick_frames(a, mine: dict, i: int) -> None:
    """Frame a patch tile in the colour of the run that picked it (both colours if both did)."""
    for spine in a.spines.values():
        spine.set_visible(True); spine.set_color(GRID); spine.set_linewidth(1)
    who = [t for t, c in mine.items() if c == i]
    for depth, trace in enumerate(who):
        inset = 0.03 + 0.09 * depth
        a.add_patch(Rectangle((inset, inset), 1 - 2 * inset, 1 - 2 * inset, transform=a.transAxes, fill=False, edgecolor=COLOUR[trace],
                              linewidth=7, clip_on=False))


def slide_title(src) -> None:
    sets = dataset.load_candidate_sets()["A"]
    image = io.load_patch_image(ROOT / "data")
    step = dataset.DEV_STEPS[:1]                                                   # DEV step 0: not a protected label
    mine = {t: int(dataset.load_choices(t, step)[0]) for t in ("gpt0", "gpt1")}
    fig = canvas()
    _title_frame(fig, public=False)
    ax = fig.add_axes((X0, 0.185, 0.315, 0.56))
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    for i, (x, y) in enumerate(sets.positions[0]):
        who = [t for t, c in mine.items() if c == i]
        ax.add_patch(Rectangle((x - io.HALF - 0.5, y - io.HALF - 0.5), io.PATCH, io.PATCH, fill=False,
                               edgecolor=COLOUR[who[0]] if who else SURFACE, linewidth=4 if who else 1.5))
    bare(ax)
    grid = fig.add_gridspec(4, 5, left=0.385, right=0.70, bottom=0.238, top=0.692, wspace=0.07, hspace=0.07)
    for i in range(io.N_CAND):
        a = fig.add_subplot(grid[i // 5, i % 5])
        a.imshow(sets.patches[0, i], cmap="gray", interpolation="nearest")
        bare(a)
        _pick_frames(a, mine, i)
    same = mine["gpt0"] == mine["gpt1"]
    fig.text(X0, 0.158, "One decision: the same 20 candidates, " + ("the same pick by GPT0 and GPT1" if same else "GPT0's pick (blue) and GPT1's pick (orange)"),
             fontsize=16, color=MUTED, va="center")
    save(fig, "01_title")


def slide_title_public(src) -> None:
    fig = canvas()
    _title_frame(fig, public=True)
    rng = np.random.default_rng(13)
    ax = fig.add_axes((X0, 0.185, 0.315, 0.56))
    ax.set_xlim(0, 256); ax.set_ylim(256, 0); ax.set_facecolor(LIGHT)
    centres = rng.integers(20, 236, size=(20, 2))                                   # invented positions, not the real ones
    for i, (x, y) in enumerate(centres):
        ax.add_patch(Rectangle((x - 10, y - 10), 20, 20, fill=False, edgecolor={3: COLOUR["gpt0"], 11: COLOUR["gpt1"]}.get(i, MUTED),
                               linewidth=4 if i in (3, 11) else 1.5))
    ax.text(128, 128, "AFM image\n(not shown)", fontsize=22, color=MUTED, ha="center", va="center", linespacing=1.3, zorder=5,
            bbox={"facecolor": LIGHT, "edgecolor": "none", "pad": 8})
    bare(ax)
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_color(GRID)
    grid = fig.add_gridspec(4, 5, left=0.385, right=0.70, bottom=0.238, top=0.692, wspace=0.07, hspace=0.07)
    for i in range(20):
        a = fig.add_subplot(grid[i // 5, i % 5])
        a.set_facecolor(tint(MUTED, 0.10 + 0.25 * rng.random()))
        a.set_box_aspect(1)
        bare(a)
        _pick_frames(a, {"gpt0": 3, "gpt1": 11}, i)
    fig.text(X0, 0.158, "Schematic illustration: no microscope data and no recorded choice is shown", fontsize=16, color=MUTED, va="center")
    save(fig, "01_title_public")


def slide_model(src) -> None:
    fig = canvas()
    head(fig, "Explain", "A reward function you can read",
         "Conditional logit: the utility of a patch is a weighted sum of image features")
    ax = blank_axes(fig)
    y, h = 0.40, 0.31
    mid = y + h / 2
    # patch icon: a stylised grid, not data
    ax.add_patch(Rectangle((0.045, mid - 0.0935), 0.105, 0.187, facecolor=LIGHT, edgecolor=MUTED, linewidth=2))
    for k in range(1, 5):
        ax.plot([0.045 + 0.105 * k / 5] * 2, [mid - 0.0935, mid + 0.0935], color=GRID, linewidth=1.4)
        ax.plot([0.045, 0.15], [mid - 0.0935 + 0.187 * k / 5] * 2, color=GRID, linewidth=1.4)
    ax.text(0.0975, y - 0.03, "Patch", ha="center", va="top", fontsize=24, fontweight="bold", color=INK)
    ax.text(0.0975, y - 0.082, "20 × 20 px (schematic)", ha="center", va="top", fontsize=16, color=MUTED)

    panel(ax, 0.195, y, 0.185, h)
    ax.text(0.2875, y + h - 0.052, "11 features", ha="center", va="center", fontsize=25, fontweight="bold", color=INK)
    for k, line in enumerate(("intensity", "contrast", "edges", "texture")):
        ax.text(0.2875, y + h - 0.118 - k * 0.048, line, ha="center", va="center", fontsize=21, color=INK)
    ax.text(0.2875, y - 0.03, "Features", ha="center", va="top", fontsize=24, fontweight="bold", color=INK)
    ax.text(0.2875, y - 0.082, "per representation;\nup to 22 with both", ha="center", va="top", fontsize=16, color=MUTED, linespacing=1.3)

    panel(ax, 0.425, y, 0.215, h, face=SURFACE, edge=INK, lw=3)
    ax.text(0.5325, y + h - 0.052, "reward function", ha="center", va="center", fontsize=22, color=MUTED)
    ax.text(0.5325, mid - 0.03, r"$U_i=\sum_k\, w_k\, z_{ik}$", ha="center", va="center", fontsize=36, color=INK)
    ax.text(0.5325, y - 0.03, "Weighted utility", ha="center", va="top", fontsize=24, fontweight="bold", color=INK)
    ax.text(0.5325, y - 0.082, "one weight per feature", ha="center", va="top", fontsize=16, color=MUTED)

    panel(ax, 0.685, y, 0.175, h)
    ax.text(0.7725, y + h - 0.052, "20 candidates", ha="center", va="center", fontsize=22, color=MUTED)
    ax.text(0.7725, mid - 0.03, r"$P_i=\dfrac{e^{U_i}}{\sum_j e^{U_j}}$", ha="center", va="center", fontsize=34, color=INK)
    ax.text(0.7725, y - 0.03, "Softmax", ha="center", va="top", fontsize=24, fontweight="bold", color=INK)
    ax.text(0.7725, y - 0.082, "relative choice probability", ha="center", va="top", fontsize=16, color=MUTED)

    for x0, x1 in ((0.155, 0.191), (0.384, 0.421), (0.644, 0.681), (0.864, 0.893)):
        arrow(ax, x0, x1, mid)
    ax.text(0.90, mid, "Choice", ha="left", va="center", fontsize=24, fontweight="bold", color=INK)
    ax.text(X0, 0.165, "The weights are the reward function: fitted on 70 development decisions, read as preferences.", fontsize=22,
            color=INK, va="center")
    foot(fig, "Raw patch, or patch rescaled to its own intensity range. The model describes choices (\"behaves as if\"), "
              "not the agent's reasoning or prompt.")
    save(fig, "02_model")


def slide_protocol(src) -> None:
    fig = canvas()
    head(fig, "Validate", "Frozen first, then tested once",
         "Each run: 100 decisions in time order · the last 30 were held out from model development")
    ax = blank_axes(fig)
    x0, w, y, h = X0, X1 - X0, 0.50, 0.12
    for i in range(100):
        ax.add_patch(Rectangle((x0 + w * i / 100 + 0.0008, y), w / 100 - 0.0016, h, facecolor=tint(MUTED, 0.45) if i < 70 else INK,
                               edgecolor="none"))
    ax.text(x0, y + h + 0.045, "70 development decisions", fontsize=30, fontweight="bold", color=INK, va="center")
    ax.text(x0, y - 0.05, "feature study · model selection · fitting · cross-validation", fontsize=22, color=MUTED, va="center")
    ax.text(X1, y + h + 0.045, "30 held-out decisions", fontsize=30, fontweight="bold", color=INK, va="center", ha="right")
    ax.text(X1, y - 0.05, "not used to build or select models", fontsize=22, color=MUTED, va="center", ha="right")
    steps = [("1", "Freeze", "models, baselines, endpoints\nand four comparisons"),
             ("2", "Evaluate once", "the frozen models score\nthe held-out decisions"),
             ("3", "Report everything", "no refit, no re-selection;\nweak results included")]
    bw, gap = 0.27, 0.05
    for k, (number, title, body) in enumerate(steps):
        bx = x0 + k * (bw + gap)
        panel(ax, bx, 0.13, bw, 0.2)
        ax.add_patch(FancyBboxPatch((bx + 0.016, 0.253), 0.026, 0.046, boxstyle="round,pad=0,rounding_size=0.013", facecolor=INK,
                                    edgecolor="none", mutation_aspect=16 / 9))
        ax.text(bx + 0.029, 0.276, number, fontsize=20, fontweight="bold", color=SURFACE, ha="center", va="center")
        ax.text(bx + 0.054, 0.276, title, fontsize=25, fontweight="bold", color=INK, va="center")
        ax.text(bx + 0.018, 0.19, body, fontsize=19, color=INK, va="center", linespacing=1.3)
        if k < 2:
            arrow(ax, bx + bw + 0.006, bx + bw + gap - 0.006, 0.23)
    foot(fig, "The evaluation plan was fixed before the frozen models were scored. Same image throughout: held-out decisions are "
              "unseen candidate sets, not new image content.")
    save(fig, "03_protocol")


def slide_accuracy(src) -> None:
    res = src["result"]["rows"]
    with plt.rc_context(STYLE):
        fig = canvas()
        head(fig, "Validate", "All three runs predicted above chance",
             "Top-1 accuracy on 30 held-out decisions per run · chance = 5 % (1 in 20)")
        ax = blank_axes(fig)
        w, gap = 0.29, 0.02
        for k, trace in enumerate(GPT):
            model, base = res[trace][f"{trace}/selected"], res[trace][report.BASELINE]
            x = X0 + k * (w + gap)
            panel(ax, x, 0.13, w, 0.63)
            ax.add_patch(Rectangle((x, 0.745), w, 0.015, facecolor=COLOUR[trace], edgecolor="none"))
            chip(ax, x + 0.02, 0.70, trace, size=26)
            ax.text(x + w / 2, 0.575, f"{model['top1_hits'] / 30:.1%}".replace("%", " %"), fontsize=92, fontweight="bold", color=INK,
                    ha="center", va="center")
            lo, hi = model["top1_wilson95"]
            ax.text(x + w / 2, 0.462, f"{model['top1_hits']} of 30  ·  95 % interval {lo * 100:.0f}–{hi * 100:.0f} %",
                    fontsize=19, color=INK, ha="center", va="center")
            mini = fig.add_axes((x + 0.022, 0.205, w - 0.044, 0.19))
            mini.barh(0, model["top1"], height=0.62, color=COLOUR[trace])
            mini.plot([lo, hi], [0, 0], color=INK, linewidth=3, solid_capstyle="round")
            mini.barh(1, base["top1_hits"] / 30, height=0.62, color=tint(MUTED, 0.55))
            mini.axvline(report.CHANCE, color=INK, linewidth=2.2, linestyle=(0, (4, 3)))
            mini.text(max(hi, 0.05) + 0.02, 0, "frozen model", fontsize=17, color=INK, va="center")
            mini.text(max(base["top1_hits"] / 30, report.CHANCE) + 0.03, 1, f"brightness baseline  {base['top1_hits']} / 30", fontsize=17,
                      color=INK, va="center")
            mini.set_xlim(0, 0.92); mini.set_ylim(1.6, -0.6)
            mini.set_yticks([])
            mini.set_xticks([0, report.CHANCE, 0.25, 0.5], ["0", "", "25 %", "50 %"])
            mini.tick_params(labelsize=15)
            mini.grid(False)
            mini.patch.set_alpha(0)
            for side in ("left", "top", "right"):
                mini.spines[side].set_visible(False)
            ax.text(x + 0.022 + (w - 0.044) * report.CHANCE / 0.92, 0.158, "chance 5 %", fontsize=15, color=INK, ha="left", va="center")
        foot(fig, "Above chance: pre-specified exact binomial test against 5 %, each p below 0.05 / 3. Brightness baseline = the organisers' "
                  "example reward; the gap to it was not tested. Development estimates (cross-validated): 32 %, 36 %, 55 %.")
        save(fig, "04_accuracy")


CARDS = {
    "gpt0": ("raw patch", "Strong positive\ncurvature",
             ["dark valleys between brighter", "bands, and band edges", "a curvature proxy, not a", "domain-wall detector"],
             "Held-out ablation of the curvature feature", "gpt0_ridge_dark_ablation"),
    "gpt1": ("self-rescaled patch", "Smoother, bright for\nits own range",
             ["several correlated features", "act together", "read as feature families:", "no single leading feature"],
             "Family-level association", None),
    "gpt2": ("self-rescaled patch", "Fine-scale edges,\nlower spread",
             ["fine edge structure", "", "lower intensity spread after", "rescaling to its own range"],
             "Held-out ablation of the edges family", "gpt2_edges_family_ablation"),
}


def _preference_cards(src, name: str, examples: bool) -> None:
    contrasts = src["result"]["contrasts"]
    with plt.rc_context(STYLE):
        fig = canvas()
        head(fig, "Discover", "Three runs, three revealed preference patterns",
             "What each run behaves as if it values · explanation models fitted on the 70 development decisions")
        ax = blank_axes(fig)
        w, gap, top, bottom = 0.29, 0.02, 0.765, 0.125
        maps = window_utilities(src) if examples else None
        for k, trace in enumerate(GPT):
            rep, headline, lines, evidence, cid = CARDS[trace]
            x = X0 + k * (w + gap)
            panel(ax, x, bottom, w, top - bottom, face=SURFACE, edge=GRID, lw=2)
            ax.add_patch(Rectangle((x, top - 0.07), w, 0.07, facecolor=COLOUR[trace], edgecolor="none"))
            ax.text(x + 0.018, top - 0.035, NAME[trace], fontsize=27, fontweight="bold", color=SURFACE, va="center")
            ax.text(x + w - 0.018, top - 0.035, rep, fontsize=17, color=SURFACE, va="center", ha="right")
            ax.text(x + 0.018, top - (0.142 if examples else 0.16), headline, fontsize=29 if examples else 30, fontweight="bold", color=INK,
                    va="center", linespacing=1.15)
            y = top - (0.235 if examples else 0.285)
            step = 0.036 if examples else 0.046
            for pair in (lines[:2], lines[2:]):
                extra = step if pair[1] else 0
                ax.add_patch(Rectangle((x + 0.018, y - extra - 0.017), 0.004, extra + 0.034, facecolor=COLOUR[trace], edgecolor="none"))
                for line in pair:
                    if line:
                        ax.text(x + 0.032, y, line, fontsize=18.5 if examples else 20, color=INK, va="center")
                        y -= step
                y -= step * 0.45
            if examples:
                side = 0.079
                for j, (wy, wx) in enumerate(top_windows(maps[trace])):
                    a = fig.add_axes((x + 0.018 + j * (side + 0.0085), bottom + 0.118, side, side * 16 / 9))
                    patch = maps["windows"][wy, wx]
                    a.imshow(patch, cmap="gray", interpolation="nearest", **({"vmin": 0, "vmax": 1} if rep == "raw patch" else {}))
                    bare(a)
                    for spine in a.spines.values():
                        spine.set_visible(True); spine.set_color(GRID); spine.set_linewidth(1.2)
            panel(ax, x + 0.012, bottom + 0.014, w - 0.024, 0.088, face=tint(COLOUR[trace], 0.14), radius=0.008)
            if cid:
                c = contrasts[cid]["family"]
                ax.text(x + 0.026, bottom + 0.078, evidence, fontsize=15.5, color=INK, va="center")
                ax.text(x + 0.026, bottom + 0.039, minus(f"{c['mean']:+.3f} nats per decision"), fontsize=23, fontweight="bold", color=INK, va="center")
            else:
                ax.text(x + 0.026, bottom + 0.078, evidence, fontsize=15.5, color=INK, va="center")
                ax.text(x + 0.026, bottom + 0.039, "direction and families only", fontsize=21, fontweight="bold", color=INK, va="center")
        foot(fig, ("Images: the three windows of the organisers' AFM image that each run's model scores highest (model output, not the "
                   "run's picks). " if examples else "") +
                  "Ablation: log-score gain on the 30 held-out decisions; predictive contribution, not mechanism.")
        save(fig, name)


def slide_rewards(src) -> None:
    _preference_cards(src, "05_rewards", examples=True)


def slide_rewards_public(src) -> None:
    _preference_cards(src, "05_rewards_public", examples=False)


MAP_PANELS = OUT / "assets/06_map_panels.png"
# Medians of the utility percentile at the 30 held-out picks, as computed and printed when the panels were rendered (commit d34c682).
MAP_MEDIANS = {"gpt0": 0.79, "gpt1": 0.80, "gpt2": 0.90}


def slide_maps(src) -> None:
    """Recomposed from the four panels rendered for the previous version of this slide (AFM image and three maps with the
    held-out picks, cropped unchanged from reports/video/06_maps.png of commit d34c682). Redrawing the panels would need the
    step-by-step file of held-out choices, which is not opened for presentation work (D-046)."""
    strip = plt.imread(MAP_PANELS)
    size = strip.shape[0]
    panels = [strip[:, k * (strip.shape[1] // 4):(k + 1) * (strip.shape[1] // 4)] for k in range(4)]
    with plt.rc_context(STYLE):
        fig = canvas()
        head(fig, "Discover", "Each run's preferences on the AFM image",
             "Model-estimated relative utility of every 20 × 20 window · circles: the run's 30 held-out picks")
        ax0 = blank_axes(fig)
        gap, bottom = 28, 262
        left = (1920 - 4 * panels[0].shape[1] - 3 * gap) // 2
        for k, tile in enumerate(panels):
            x = left + k * (tile.shape[1] + gap)
            fig.figimage(tile, xo=x, yo=bottom, zorder=3)                           # pixel-exact: the panels are not resampled
            fx, fy = x / 1920, (bottom + size) / 1080 + 0.036
            if k == 0:
                ax0.text(fx, fy, "AFM image", fontsize=24, fontweight="bold", color=INK, va="center")
            else:
                trace = GPT[k - 1]
                chip(ax0, fx, fy, trace, size=24)
                ax0.text(fx, bottom / 1080 - 0.03, f"median percentile at its picks: {MAP_MEDIANS[trace] * 100:.0f} %",
                         fontsize=17, color=INK, va="center")
        y = bottom / 1080 - 0.092
        ramp = fig.add_axes((left / 1920, y - 0.012, 0.11, 0.024))
        ramp.imshow(np.linspace(0, 1, 200)[None, :], aspect="auto", cmap=LinearSegmentedColormap.from_list("ink", ["#f4f4f4", "#1a1a1a"]))
        bare(ramp)
        ax0.text(left / 1920 + 0.12, y, "lighter = lower, darker = higher utility (each map in its run's colour)", fontsize=17, color=INK, va="center")
        ax0.plot(0.60, y, "o", markersize=12, color=SURFACE, markeredgecolor=INK, markeredgewidth=2.2)
        ax0.text(0.612, y, "held-out pick, 30 per run", fontsize=17, color=INK, va="center")
        foot(fig, "Utility under the run's own model (fitted on the 70 development decisions), as a percentile over all windows. "
                  "Model output, not a measured physical property; a pick also depends on the 19 rivals offered with it.")
        save(fig, "06_maps")


def slide_maps_public(src) -> None:
    res = src["result"]["rows"]
    with plt.rc_context(STYLE):
        fig = canvas()
        head(fig, "Discover", "Held-out picks sit near the top of each run's ranking",
             "Where the picked patch stood among the 20 candidates, as ranked by the run's own frozen model")
        ax = blank_axes(fig)
        for k, trace in enumerate(GPT):
            r = res[trace][f"{trace}/selected"]
            first, three = r["top1_hits"], r["top3_hits"]
            y = 0.665 - k * 0.185
            chip(ax, X0, y, trace, size=28)
            for i in range(30):
                face = COLOUR[trace] if i < first else tint(COLOUR[trace], 0.38) if i < three else tint(MUTED, 0.22)
                ax.add_patch(FancyBboxPatch((0.16 + i * 0.0182, y - 0.038), 0.0142, 0.076, boxstyle="round,pad=0,rounding_size=0.004",
                                            facecolor=face, edgecolor="none", mutation_aspect=16 / 9))
            ax.text(0.725, y + 0.02, f"{three} of 30 in the top 3", fontsize=25, fontweight="bold", color=INK, va="center")
            ax.text(0.725, y - 0.027, f"{first} ranked first", fontsize=20, color=INK, va="center")
        ax.text(0.16, 0.155, "One block per held-out decision, sorted by outcome:  dark = ranked first  ·  light = second or third  ·  grey = lower",
                fontsize=17, color=INK, va="center")
        foot(fig, "30 held-out decisions per run, 20 candidates each. By chance, 1.5 of 30 would be ranked first and 4.5 would be in the top 3. "
                  "Counts only: no image and no individual decision is shown.")
        save(fig, "06_maps_public")


def slide_contrasts(src) -> None:
    res = src["result"]["contrasts"]
    rows = [("heterogeneity_raw", "Separate vs shared weights", "GPT0 and GPT1: same candidates, different preferences"),
            ("gpt0_ridge_dark_ablation", "GPT0: positive-curvature feature", "removing it makes prediction worse"),
            ("gpt2_edges_family_ablation", "GPT2: edges family", "removing it makes prediction worse"),
            ("gpt2_ranked_by_gpt0_model", "GPT0 model on GPT2's picks", "ranks them below chance")]
    with plt.rc_context(STYLE):
        fig = canvas()
        head(fig, "Validate", "4 of 4 pre-specified comparisons met their criterion",
             "Estimates on the 30 held-out decisions with Bonferroni-adjusted 98.75 % intervals")
        bg = blank_axes(fig)
        panel(bg, X0, 0.335, X1 - X0, 0.43)
        panel(bg, X0, 0.125, X1 - X0, 0.185)
        bg.text(0.50, 0.742, "LOG-SCORE GAIN · nats per decision", fontsize=15.5, fontweight="bold", color=MUTED, va="center")
        bg.text(0.50, 0.287, "MEAN NORMALISED RANK − 0.5 · different scale, 0 = chance", fontsize=15.5, fontweight="bold", color=MUTED, va="center")
        top = fig.add_axes((0.50, 0.405, 0.235, 0.31))
        low = fig.add_axes((0.50, 0.185, 0.235, 0.075))
        for ax, ids in ((top, rows[:3]), (low, rows[3:])):
            for i, (cid, _, _) in enumerate(ids):
                c = res[cid]["family"]
                ax.plot(c["ci"], [i, i], color=INK, linewidth=5, solid_capstyle="round")
                ax.plot(c["mean"], i, "o", markersize=17, color=INK, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.axvline(0, color=INK, linewidth=2)
            ax.set_yticks([])
            ax.set_ylim(len(ids) - 0.5, -0.5)
            ax.grid(axis="y", visible=False)
            ax.patch.set_alpha(0)
            ax.tick_params(labelsize=16)
            for side in ("left", "top", "right"):
                ax.spines[side].set_visible(False)
        top.set_xlim(-0.08, 1.2); top.set_xticks([0, 0.5, 1.0], ["0", "+0.5", "+1.0"])
        low.set_xlim(-0.5, 0.06); low.set_xticks([-0.4, -0.2, 0], ["−0.4", "−0.2", "0"])
        ys = [0.405 + 0.31 * (1 - (i + 0.5) / 3) for i in range(3)] + [0.2225]
        for n, ((cid, label, meaning), y) in enumerate(zip(rows, ys), start=1):
            c = res[cid]["family"]
            bg.add_patch(FancyBboxPatch((X0 + 0.014, y - 0.027), 0.03, 0.054, boxstyle="round,pad=0,rounding_size=0.015", facecolor=INK,
                                        edgecolor="none", mutation_aspect=16 / 9))
            bg.text(X0 + 0.029, y, str(n), fontsize=21, fontweight="bold", color=SURFACE, ha="center", va="center")
            bg.text(X0 + 0.058, y + 0.021, label, fontsize=23, fontweight="bold", color=INK, va="center")
            bg.text(X0 + 0.058, y - 0.024, meaning, fontsize=16.5, color=MUTED, va="center")
            bg.text(0.75, y + 0.004, minus(f"{c['mean']:+.3f}"), fontsize=34, fontweight="bold", color=INK, va="center")
            bg.text(0.848, y + 0.002, minus(f"[{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]"), fontsize=18, color=INK, va="center")
        foot(fig, "Criterion: the whole interval lies on the predicted side of zero (bootstrap over decisions, approximate). "
                  "Predictive contribution and behavioural evidence, not a causal or physical mechanism.")
        save(fig, "07_contrasts")


def slide_transfer(src) -> None:
    res = src["result"]["rows"]
    value = np.array([[res[target][f"{source}/selected"]["rank_minus_half"]["mean"] for target in GPT] for source in GPT])
    with plt.rc_context(STYLE):
        fig = canvas()
        head(fig, "Validate", "Revealed preferences transfer poorly across runs",
             "How each run's frozen model ranks the patches a run picked on its 30 held-out decisions")
        bg = blank_axes(fig)
        side, base = 0.295, 0.125
        ax = fig.add_axes((0.20, base, side, side * 16 / 9))
        ax.imshow(value, cmap=DIVERGING, vmin=-0.5, vmax=0.5)
        for i, source in enumerate(GPT):
            for j, target in enumerate(GPT):
                v = value[i, j]
                ax.text(j, i - 0.04, minus(f"{v:+.2f}"), fontsize=40 if i == j else 34, fontweight="bold" if i == j else "normal",
                        color=SURFACE if abs(v) > 0.2 else INK, ha="center", va="center")
                if i == j:
                    ax.text(j, i + 0.29, "own model", fontsize=15.5, color=SURFACE, ha="center", va="center")
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=4))
        ax.text(2, 0.29, "pre-specified", fontsize=15.5, fontweight="bold", color=SURFACE, ha="center", va="center")
        ax.add_patch(Rectangle((1.53, -0.47), 0.94, 0.94, fill=False, edgecolor=SURFACE, linewidth=3, linestyle=(0, (3, 2))))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_xticks(np.arange(-0.5, 3), minor=True); ax.set_yticks(np.arange(-0.5, 3), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=5)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cell = side / 3
        for k, trace in enumerate(GPT):
            chip(bg, 0.125, base + side * 16 / 9 * (1 - (k + 0.5) / 3), trace, size=24)
            chip(bg, 0.20 + cell * (k + 0.5) - 0.03, base + side * 16 / 9 + 0.028, trace, size=24)
        bg.text(X0, base + side * 16 / 9 / 2, "prediction\nmodel of", fontsize=18, color=MUTED, va="center", linespacing=1.25)
        bg.text(0.20 + side / 2, base + side * 16 / 9 + 0.074, "held-out picks of", fontsize=18, color=MUTED, ha="center", va="center")
        # reading guide
        x = 0.565
        own = [value[i, i] for i in range(3)]
        cross = [value[i, j] for i in range(3) for j in range(3) if i != j]
        fitted(fig, x, 0.645, "Own model: above chance", 27, X1 - x, fontweight="bold", color=INK, va="center")
        bg.text(x, 0.595, minus("   ".join(f"{v:+.2f}" for v in own)), fontsize=24, color=INK, va="center")
        fitted(fig, x, 0.505, "Another run's model: not above chance", 27, X1 - x, fontweight="bold", color=INK, va="center")
        bg.text(x, 0.455, minus(f"six estimates from {min(cross):+.2f} to {max(cross):+.2f}"), fontsize=24, color=INK, va="center")
        bar = fig.add_axes((x + 0.03, 0.305, 0.31, 0.03))
        bar.imshow(np.linspace(-0.5, 0.5, 256)[None, :], aspect="auto", cmap=DIVERGING, vmin=-0.5, vmax=0.5, extent=(-0.5, 0.5, 0, 1))
        bar.set_yticks([]); bar.grid(False)
        bar.set_xticks([-0.5, 0, 0.5], ["−0.5\nalways last", "0\nchance", "+0.5\nalways first"])
        bar.tick_params(labelsize=15.5, length=0)
        for spine in bar.spines.values():
            spine.set_visible(False)
        bg.text(x, 0.365, "Mean normalised rank of the picked patch, minus 0.5", fontsize=16.5, color=MUTED, va="center")
        bg.text(x, 0.165, "Descriptive, except the marked cell.\nShared preference components are not excluded.", fontsize=18.5,
                color=INK, va="center", linespacing=1.35)
        foot(fig, "Point estimates on 30 held-out decisions per run; two of the six cross-run intervals include zero. GPT2 answered different "
                  "candidate sets. Not evidence about prompts or internal objectives.")
        save(fig, "08_transfer")


def slide_takeaway(src) -> None:
    res = src["result"]
    runs = sum(res["rows"][t][f"{t}/selected"]["top1_p_vs_chance"] < 0.05 / 3 for t in GPT)
    met = sum(c["status"] == "confirmatory" and c["reading"].startswith("confirmed") for c in res["contrasts"].values())
    total = sum(c["status"] == "confirmatory" for c in res["contrasts"].values())
    fig = canvas(DARK)
    ax = blank_axes(fig)
    for k, trace in enumerate(GPT):
        ax.add_patch(Rectangle((X0 + k * 0.05, 0.925), 0.044, 0.012, facecolor=COLOUR[trace], edgecolor="none"))
    fitted(fig, X0, 0.80, "Same image.", 60, 0.9, fontweight="bold", color=SURFACE, va="center")
    fitted(fig, X0, 0.685, "Different revealed preferences.", 60, 0.9, fontweight="bold", color=SURFACE, va="center")
    for x, big, label in ((X0, f"{runs} / {len(GPT)}", "runs predicted above chance\non held-out decisions"),
                          (0.50, f"{met} / {total}", "pre-specified comparisons\nmet their held-out criteria")):
        ax.text(x, 0.50, big, fontsize=76, fontweight="bold", color=SURFACE, va="center")
        ax.text(x + 0.15, 0.50, label, fontsize=22, color=PALE, va="center", linespacing=1.3)
    ax.plot([X0, X1], [0.385, 0.385], color="#33445c", linewidth=1.5)
    ax.text(X0, 0.315, "Interpretable reward functions reveal and predict\ntrace-specific AI decision preferences.", fontsize=30,
            fontstyle="italic", color=SURFACE, va="center", linespacing=1.3)
    ax.text(X0, 0.185, "Scope:  one AFM image   ·   30 held-out decisions per run   ·   predictive descriptions, not internal mechanisms",
            fontsize=19, color=PALE, va="center")
    ax.text(X0, 0.075, "Beyond Vision", fontsize=24, fontweight="bold", color=SURFACE, va="center")
    ax.text(X0 + 0.16, 0.075, "Challenge 1.3 · Decision-Making Forensics", fontsize=18, color=PALE, va="center")
    ax.text(X1, 0.075, "Code and results: link in the submission", fontsize=18, color=PALE, va="center", ha="right")
    save(fig, "09_limits")


SLIDES = {"01_title": slide_title, "02_model": slide_model, "03_protocol": slide_protocol, "04_accuracy": slide_accuracy,
          "05_rewards": slide_rewards, "06_maps": slide_maps, "07_contrasts": slide_contrasts, "08_transfer": slide_transfer,
          "09_limits": slide_takeaway}
PUBLIC_ALTERNATES = {"01_title_public": slide_title_public, "05_rewards_public": slide_rewards_public, "06_maps_public": slide_maps_public}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aggregate", action="store_true", help="only the slides that need no raw data and no per-step file")
    parser.add_argument("--only", nargs="*", default=None, help="draw only the named slides")
    args = parser.parse_args()
    src = report.sources(aggregate=True)                    # summary files only: the per-step file is not opened
    with plt.rc_context(STYLE):
        for name, draw in {**SLIDES, **PUBLIC_ALTERNATES}.items():
            if args.only is not None and name not in args.only:
                continue
            if args.aggregate and name in NEEDS_PRIVATE:
                print(f"kept  reports/video/{name}.png: needs {NEEDS_PRIVATE[name]}")
            elif name == "06_maps" and not MAP_PANELS.exists():
                print(f"kept  reports/video/{name}.png: its panels are not in this copy")
            else:
                draw(src)


if __name__ == "__main__":
    main()
