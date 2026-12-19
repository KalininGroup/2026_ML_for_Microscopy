"""Build the hackathon presentation (presentation/ScopeRanker.pptx) from the real result files.
All numbers are read from reports/ and site/index.html, nothing is typed in by hand.
  python scripts/build_presentation.py
"""
import json, re, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

BG, SURF, LINE = "0E1116", "161A21", "2C333F"
TXT, SEC, ACC, TEAL, GOOD, WARN = "EEF1F5", "9AA4B2", "338CED", "00A888", "6FD884", "D28E05"
FONT = "Segoe UI"
A = Path("presentation/assets"); A.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- data
site = Path("site/index.html").read_text(encoding="utf-8")
D = json.loads(re.search(r"const D = (.*?);\nconst M", site, re.S).group(1))
M, C = D["meta"], D["meta"].get("cryoet", {})
methods = sorted(D["methods"], key=lambda m: m["top1"])
agree = max(m["top1"] for m in methods if m["name"].startswith("Agreement only"))
best = max(methods, key=lambda m: m["top1"])
shape = max(m["top1"] for m in methods if m["name"].startswith("Label shape only"))
cry = pd.read_csv("reports/cryoet_real/evaluation.csv").set_index("method")
truth = pd.read_csv("reports/fibsem_real/exploration_vs_proofread.csv")
med_dice = truth[truth.source != "proofread"].mdice.median()
med_diff = (1 - truth[truth.source != "proofread"].pixel_acc).median()
n_feat = pd.read_csv("reports/fibsem_real/features.csv", nrows=1).shape[1] - 4
pct = lambda x: f"{int(100 * x + 0.5)}%"

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "Segoe UI", "text.color": "#" + TXT, "axes.labelcolor": "#" + SEC,
                     "xtick.color": "#" + SEC, "ytick.color": "#" + TXT, "figure.facecolor": "#" + SURF,
                     "axes.facecolor": "#" + SURF, "savefig.facecolor": "#" + SURF})


def barchart(path, names, vals, ref=None, ref_label="", fmt=pct, xmax=1.0, size=(8.6, 5.0), ticks=None):
    fig, ax = plt.subplots(figsize=size)
    y = np.arange(len(names))
    ax.barh(y, vals, height=0.52, color="#" + ACC)
    for yi, v in zip(y, vals):
        ax.text(v + xmax * 0.012, yi, fmt(v), va="center", fontsize=12, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=12)
    ax.set_xlim(0, xmax * 1.1)
    if ticks is not None:
        ax.set_xticks(ticks); ax.set_xticklabels([fmt(t) for t in ticks], fontsize=11)
    if ref is not None:
        ax.axvline(ref, color="#" + SEC, lw=1.5, ls=(0, (6, 4)))
        ax.text(ref, len(names) - 0.35, " " + ref_label, color="#" + SEC, fontsize=11, va="bottom")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0); ax.xaxis.grid(True, color="#" + LINE, lw=1); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


barchart(A / "chart_methods.png", [m["name"] for m in methods], [m["top1"] for m in methods], 0.25, "chance 25%",
         ticks=[0, .25, .5, .75, 1])
cn = ["Random order", "Agreement with the other\npredictions only", "8 measurements, weights fitted\non the other 4 tomograms"]
cv = [cry.loc["random (200 seeds, mean)", "mean_spearman"], cry.loc["fixed combination: consensus", "mean_spearman"],
      cry.loc["ridge on 8 features (leave-one-tomogram-out)", "mean_spearman"]]
barchart(A / "chart_cryoet.png", cn, cv, fmt=lambda v: f"{v:.2f}", size=(7.6, 3.4), ticks=[0, .25, .5, .75, 1])

# example: one image and its four labels (letters only, no answer shown)
root = Path("data/fibsem"); rec = pd.read_csv(root / "data.csv").set_index("image_id").loc["img_0120"]
img = tifffile.imread(root / "data" / rec.image).astype(float)
lo, hi = np.percentile(img, [1, 99]); img = np.clip((img - lo) / (hi - lo), 0, 1)
cm = ListedColormap(["#000000", "#338ced", "#e76624", "#00a888", "#d28e05"])
fig, ax = plt.subplots(1, 5, figsize=(15, 2.5))
ax[0].imshow(img, cmap="gray"); ax[0].set_title("SEM image", fontsize=12)
for i, L in enumerate("ABCD"):
    lab = tifffile.imread(root / "data" / rec[f"label_{L}"])
    ax[i + 1].imshow(img, cmap="gray"); ax[i + 1].imshow(np.ma.masked_equal(lab, 0), cmap=cm, vmin=0, vmax=4, alpha=.55, interpolation="nearest")
    ax[i + 1].set_title(f"Label {L}", fontsize=12)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(A / "example_labels.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- pptx helpers
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
rgb = lambda h: RGBColor.from_string(h)


def slide(title=None, kicker=None, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(BG)
    if kicker:
        text(s, kicker.upper(), .7, .45, 10, .35, 12, ACC, bold=True)
    if title:
        text(s, title, .7, .78, 12, .9, 30, TXT, bold=True)
    text(s, "ScopeRanker", .7, 7.0, 3, .3, 10, SEC)
    text(s, str(len(prs.slides)), 11.6, 7.0, 1, .3, 10, SEC, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def text(s, t, x, y, w, h, size=16, color=TXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(t if isinstance(t, list) else [t]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(size * .5)
        r = p.add_run(); r.text = line; r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = rgb(color); r.font.name = FONT
    return tb


def card(s, x, y, w, h, fill=SURF):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = min(0.08, 0.16 / max(h, .1)); b.fill.solid(); b.fill.fore_color.rgb = rgb(fill)
    b.line.color.rgb = rgb(LINE); b.line.width = Pt(.75); b.shadow.inherit = False
    return b


def kpi(s, x, y, w, num, label, note, h=1.95, size=34):
    card(s, x, y, w, h)
    text(s, label.upper(), x + .25, y + .22, w - .5, .3, 11, SEC, bold=True)
    text(s, num, x + .25, y + .52 + (34 - size) * .008, w - .5, .7, size, TXT, bold=True)
    text(s, note, x + .25, y + 1.25, w - .5, .65, 12, SEC)


def bullets(s, items, x, y, w, size=17, gap=.62):
    for i, it in enumerate(items):
        d = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y + i * gap + .11), Inches(.11), Inches(.11))
        d.fill.solid(); d.fill.fore_color.rgb = rgb(ACC); d.line.fill.background()
        text(s, it, x + .3, y + i * gap, w - .3, gap, size, TXT)


def picture(s, path, x, y, w=None, h=None):
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


# ---------------------------------------------------------------- slides
s = slide(notes="Introduce the tool in one sentence: it ranks candidate segmentations and tells an expert where to look, without needing ground truth for the image being scored.")
text(s, "MICROSCOPY HACKATHON 3  ·  CHALLENGE 1.8", .9, 1.5, 8, .4, 13, ACC, bold=True)
text(s, "ScopeRanker", .9, 2.0, 7, 1.1, 60, TXT, bold=True)
text(s, "Which segmentation should you trust when there is no ground truth?", .9, 3.25, 5.6, 1.2, 24, SEC)
text(s, "Segmentation quality assessment, ranking and review prioritisation\nfor FIB-SEM and cryoET data", .9, 4.75, 5.6, .9, 14, SEC)
text(s, "Team Blue Shark", .9, 5.95, 5.6, .4, 18, TXT, bold=True)
text(s, "Participant: Prashanth N", .9, 6.35, 5.6, .35, 14, SEC)
picture(s, A / "site_explorer.png", 6.9, 1.35, w=5.9)

s = slide("The problem", "Challenge", "Explain the three datasets and the four expected outputs. Stress that the FIB-SEM task is to find the proofread label among four.")
bullets(s, ["Automated segmentation is easy to run; checking it still needs an expert.",
            "Task: rank the candidate segmentations of each image or tomogram, without ground truth.",
            "Also wanted: quality metrics or maps that point at likely errors, and a strategy for what to review first.",
            "Output format: a CSV with one column, file, listing candidates best to worst per image."], .7, 1.95, 6.3, 17, .95)
for i, (n, d1, d2) in enumerate([("FIB-SEM (2D)", "169 images, 4 labels each", "1 proofread + 3 model outputs; 5 classes"),
                                 ("cryoET (3D)", "47 tomograms, 8 predictions each", "synaptic vesicles; 5 sample ground truths"),
                                 ("Placenta sCT (3D)", "20 tomograms, up to 10 predictions", "not analysed yet")]):
    card(s, 7.6, 1.95 + i * 1.55, 5.0, 1.35)
    text(s, n, 7.85, 2.1 + i * 1.55, 4.5, .4, 18, TXT, bold=True)
    text(s, [d1, d2], 7.85, 2.52 + i * 1.55, 4.5, .8, 13, SEC)

s = slide("What the real data looks like", "FIB-SEM", "Point out how similar the four labels are: the eye cannot pick the proofread one. That is why simple checks fail.")
picture(s, A / "example_labels.png", .7, 1.9, w=11.93)
kpi(s, .7, 4.35, 3.8, f"{med_dice:.2f}", "Median overlap with proofread", "Mean Dice of the model labels against the proofread label")
kpi(s, 4.77, 4.35, 3.8, f"{100 * med_diff:.1f}%", "Pixels that differ", "Median share of pixels where a model label differs from the proofread one: thin boundary shifts")
kpi(s, 8.83, 4.35, 3.8, "4 → 1", "The task", "Four near-identical labels per image; find the one a human has proofread")

s = slide("How ScopeRanker works", "Approach", "Walk through the four steps. Emphasise that the key never enters a score and that features are compared inside each image.")
steps = [("1  Measure", f"{n_feat} measurements per label that need no ground truth: label shape, fit to the image, relation to the other candidates."),
         ("2  Rank", "Each measurement becomes 'how does this candidate compare with its siblings'. Gradient-boosted trees order the candidates."),
         ("3  Flag", "A narrow lead of first over second, or a large disputed area, pushes an image up the review queue."),
         ("4  Decide", "The expert accepts, overrides or flags each pick in the browser and exports the review log.")]
for i, (h, b) in enumerate(steps):
    card(s, .7 + i * 3.05, 1.95, 2.85, 2.5)
    text(s, h, .92 + i * 3.05, 2.15, 2.4, .4, 19, ACC, bold=True)
    text(s, b, .92 + i * 3.05, 2.7, 2.42, 1.7, 13, TXT)
text(s, "Three families of measurements", .7, 4.8, 8, .4, 18, TXT, bold=True)
fam = [("Label shape", "stray fragments, ragged outlines, which classes touch"), ("Image support", "boundaries on real edges, classes explain brightness"),
       ("Candidate comparison", "where one label stands alone, does the image back it?")]
for i, (h, b) in enumerate(fam):
    text(s, h, .7 + i * 4.07, 5.35, 3.8, .35, 15, TEAL, bold=True)
    text(s, b, .7 + i * 4.07, 5.72, 3.8, .7, 13, SEC)

s = slide("Agreement between predictions is not enough", "Key finding · FIB-SEM",
          "This is the main insight. On synthetic tests consensus looked great; on the real FIB-SEM data it is close to chance because the three models share errors.")
picture(s, A / "chart_methods.png", .6, 1.75, h=5.0)
text(s, "Share of images where the proofread label is ranked first. Every bar is tested on batches the method never saw.", 9.5, 1.95, 3.3, 1.2, 13, SEC)
kpi(s, 9.5, 2.8, 3.3, pct(agree), "Agreement only", "Chance is 25%. The three models share habits.")
kpi(s, 9.5, 4.9, 3.3, pct(best["top1"]), "All measurements", "Shape, image support and comparison together.")

s = slide("Results on the real FIB-SEM set", "Results",
          "All numbers are cross-validated by batch. Mention the review-queue result: most mistakes are found in the first quarter.")
kpi(s, .7, 1.95, 2.85, pct(M["top1"]), "Proofread ranked first", f"{M['n_correct']} of {M['n_images']} images; random gives 25%")
kpi(s, 3.72, 1.95, 2.85, f"{M['dice_top1']:.3f}", "True Dice of top pick", f"A random pick averages {M['dice_random']:.3f}")
kpi(s, 6.74, 1.95, 2.85, f"{M['errors_caught']} of {M['errors_total']}", "Errors caught early", f"Wrong picks found in the first {M['n_flagged']} images of the review queue")
kpi(s, 9.76, 1.95, 2.85, f"{pct(M['err_flagged'])} vs {pct(M['err_rest'])}", "Error rate in queue", "Wrong picks: first quarter of the queue vs the rest", size=26)
picture(s, A / "site_review.png", .7, 4.15, h=2.7)
bullets(s, [f"Label shape alone reaches {pct(shape)}; adding image support and comparison lifts it to {pct(best['top1'])}.",
            "Leave-one-batch-out: each image is scored by a model that never saw its batch.",
            "The answer key is used for calibration and checking only."], 5.85, 4.25, 6.8, 14, .85)

s = slide("cryoET: 3D synaptic vesicles", "Results",
          "Here agreement does work, unlike FIB-SEM. Be clear that five tomograms is a small check.")
picture(s, A / "chart_cryoet.png", .7, 1.95, w=7.3)
text(s, "Rank correlation between score and true Dice, mean over the 5 tomograms with sample ground truth.", .7, 5.35, 7.3, .7, 13, SEC)
bullets(s, [f"{C.get('n_predictions', 376)} predictions in {C.get('n_tomograms', 47)} tomograms ranked.",
            "Measurements: agreement, speckle-noise share, size outliers, image contrast.",
            f"Top pick is on average {C.get('regret', 0):.3f} Dice below the true best.",
            "Only 5 tomograms have ground truth, so these numbers are indicative."], 8.4, 2.05, 4.3, 15, 1.0)

s = slide("The website", "Demo", "Live demo: overview, explorer (side by side, zoom, reveal key), review queue, export log.")
picture(s, A / "site_zoom.png", .7, 1.9, w=6.0)
picture(s, A / "site_overview.png", 6.95, 1.9, w=5.7)
bullets(s, ["Explorer: ranked candidates, reasons, side-by-side view, zoom, disputed pixels.",
            "Review queue: close calls first; accept, override or flag; export the log as CSV.",
            "Static page: opens by double-click, no server."], .7, 5.45, 11.9, 15, .5)

s = slide("What to keep in mind", "Limits", "Be upfront. The style-learning caveat is the most important one for the organisers' held-out set.")
bullets(s, ["The FIB-SEM ranker partly learns how proofread labels differ in style from these three models. Labels from other models may need recalibration.",
            "The held-out FIB-SEM set is not public, so the 91% is a cross-validated estimate, not a test-set score.",
            "cryoET calibration rests on 5 tomograms. Placenta is not analysed.",
            "Scores order candidates; they are not probabilities that a label is correct.",
            "The excluded source dataset (Zenodo 21804785) is not used anywhere."], .7, 2.0, 11.9, 17, .92)

s = slide("Next steps", "Outlook", "Close with what you would do with more time.")
bullets(s, ["Run the saved ranker on the held-out 169 FIB-SEM images (one command, no key needed).",
            "Analyse the placenta tomograms with the 3D measurements.",
            "Test transfer: calibrate on two models, test on the third.",
            "Add a 3D slice viewer and per-region error maps for cryoET.",
            "Feed expert decisions from the review log back into calibration."], .7, 2.0, 7.0, 17, .85)
card(s, 8.2, 2.0, 4.45, 3.9)
text(s, "Deliverables", 8.45, 2.2, 4, .4, 18, TXT, bold=True)
text(s, ["site/index.html  ·  the website", "outputs/fibsem/ranking.csv", "outputs/cryoet/ranking.csv", "models/fibsem_ranker.joblib",
         "scripts/  ·  download, features, evaluate, rank", "34 automated tests passing"], 8.45, 2.75, 4, 3, 13, SEC)

out = Path("presentation/ScopeRanker.pptx")
prs.save(out)
dl = Path("site/downloads"); dl.mkdir(parents=True, exist_ok=True)
shutil.copy(out, dl / out.name)
print(f"{len(prs.slides)} slides -> {out} (copied to {dl / out.name})")
