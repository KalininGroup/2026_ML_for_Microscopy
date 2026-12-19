"""The two method figures. Conceptual: they carry no measured number, so they never go stale."""
from __future__ import annotations

from .figure import GREEN, GREY, H, MUTED, VIOLET, W, YELLOW, Arrow, BLUE, Box, Label

DASH = ("#868e96", "#f8f9fa")


def _row(top, keys_titles_lines, colors, bw=300, bh=210, gap=60, x0=40, line_size=18):
    xs = [x0 + i * (bw + gap) for i in range(len(keys_titles_lines))]
    return [Box(k, x, top, bw, bh, t, ln, c, title_size=25, line_size=line_size)
            for x, (k, t, ln), c in zip(xs, keys_titles_lines, colors)]


def _chain(row, mid):
    return [Arrow(f"a{i}", [(row[i].x + row[i].w + 6, mid), (row[i + 1].x - 6, mid)], row[i].key, row[i + 1].key)
            for i in range(len(row) - 1)]


def pipeline_layout():
    top, bh = 250, 210
    row = _row(top, [
        ("data", "Data, split by scene", ["ladder: 500 scenes × 12 noise", "dev-train 30 · dev-calib 66",
                                          "evaluation 404 scenes", "experimental 10 · Wei 94"]),
        ("enh", "1 · Enhance", ["raw, Gaussian, median,", "TV, wavelet, NLM, BM3D,", "Noise2Void U-Net,",
                                "supervised U-Net"]),
        ("det", "2 · Same detector", ["starter detector v1, unchanged", "spacing-adaptive v2,",
                                      "tuned on raw images only", "threshold-free PR and AP"]),
        ("att", "3 · Attribute errors", ["rescued, destroyed, invented,", "shifted, lost to noise",
                                         "bias and spread by re-noising", "against the Cramér-Rao bound"]),
        ("trust", "4 · Calibrated trust", ["image: P(F1 ≥ 0.8)", "column: P(true) + 90 % bound",
                                           "one-sided domain guard", "Learn-then-Test threshold"]),
    ], [GREY, BLUE, VIOLET, YELLOW, GREEN], bh=bh)
    low, lh = 600, 210
    learned = Box("learned", 40, low, 500, lh, "Separate learned track",
                  ["heatmap U-Net ensemble (dev-train)", "ParticleLocSeg network (external)",
                   "“enhance for the eye, measure on raw”"], (VIOLET[0], "#f3f0ff"), title_size=23, line_size=18)
    freeze = Box("freeze", 600, low, 640, lh, "Freeze, before any evaluation image",
                 ["dev-calib only: tuning, main track, confidence",
                  "freeze.json: config, thresholds, model SHA-256",
                  "every evaluation stage re-checks the fingerprint",
                  "intervals by bootstrap over scenes, not images"],
                 DASH, dashed=True, title_size=23, line_size=18, align="left")
    outs = Box("out", 1300, low, 460, lh, "Frozen outputs",
               ["official CSV contract and evaluator", "reliable yield at 25 / 50 / 75 / 100 %",
                "transfer: experimental, then Wei"], (GREEN[0], "#ebfbee"), title_size=23, line_size=18)
    boxes = row + [learned, freeze, outs]
    mid = top + bh / 2
    arrows = _chain(row, mid)
    d, t = row[0], row[4]
    arrows += [
        Arrow("lt", [(d.cx, top + bh + 6), (d.cx, low - 6)], "data", "learned", dashed=True, color=VIOLET[0]),
        Arrow("tf", [(t.x + 40, top + bh + 6), (freeze.x + freeze.w - 60, low - 6)], "trust", "freeze",
              color="#868e96"),
        Arrow("fo", [(freeze.x + freeze.w + 6, low + lh / 2), (outs.x - 6, low + lh / 2)], "freeze", "out",
              color=GREEN[0]),
    ]
    labels = [
        Label("title", W / 2, 30, "Can we trust the atoms? · one frozen pipeline", 44, bold=True),
        Label("sub", W / 2, 96, "The same detector before and after every enhancer; every error explained; "
              "every image and column given a calibrated trust.", 22, color=MUTED),
        Label("note", W / 2, 186, "everything is tuned and chosen on dev-calib scenes; evaluation scenes are "
              "opened once, after the freeze", 19, color=BLUE[0]),
        Label("foot", W / 2, 838, "No evaluation, experimental or Wei image is used for training or tuning.", 20,
              color=MUTED),
    ]
    return boxes, arrows, labels


def trust_layout():
    top, bh = 210, 250
    row = _row(top, [
        ("img", "Image", ["raw and enhanced", "detections of the", "fixed detector", "no reference needed"]),
        ("feat", "Reference-free cues", ["raw vs enhanced agreement", "flip and re-noise stability",
                                         "enhancer consensus", "count vs lattice spacing",
                                         "neighbour regularity, SNR"]),
        ("prob", "Calibrated probability", ["P(F1 ≥ 0.8), official criterion", "logistic + isotonic,",
                                            "out-of-fold by scene;", "logit(F1) ridge if < 20 fails"]),
        ("guard", "One-sided guard", ["harder than development", "(noise > p99, spacing or", "contrast < p1):",
                                      "cap at 0.5 and flag"]),
        ("acc", "Accept or flag", ["accept when ≥ λ", "λ certified by Learn-then-Test", "accepted failures ≤ 5 %",
                                   "with probability ≥ 95 %"]),
    ], [GREY, BLUE, VIOLET, YELLOW, GREEN], bh=bh, line_size=18)
    low, lh = 590, 220
    col = Box("col", 40, low, 560, lh, "Column level",
              ["P(true column): boosted trees + isotonic", "90 % position-error bound (split conformal)",
               "missed-column candidates at empty sites"], (BLUE[0], "#e7f5ff"), title_size=23, line_size=18)
    score = Box("score", 660, low, 560, lh, "How trust is scored",
                ["official reliable yield at 25 / 50 / 75 / 100 %", "risk-coverage: AURC, E-AURC, AUGRC",
                 "failure AUROC, reliability diagram, Brier", "scene-bootstrap intervals"],
                (GREEN[0], "#ebfbee"), title_size=23, line_size=18)
    valid = Box("valid", 1280, low, 480, lh, "Where the guarantee holds",
                ["scenes exchangeable with dev-calib", "not claimed on experimental or Wei:",
                 "there it is measured, not promised"], DASH, dashed=True, title_size=23, line_size=18,
                align="left")
    boxes = row + [col, score, valid]
    arrows = _chain(row, top + bh / 2)
    f, a = row[1], row[4]
    arrows += [
        Arrow("fc", [(f.cx - 60, top + bh + 6), (col.cx + 60, low - 6)], "feat", "col", color=BLUE[0]),
        Arrow("as", [(a.cx - 40, top + bh + 6), (score.x + score.w - 80, low - 6)], "acc", "score",
              color=GREEN[0]),
        Arrow("av", [(a.cx + 40, top + bh + 6), (valid.cx + 60, low - 6)], "acc", "valid", dashed=True,
              color="#868e96"),
    ]
    labels = [
        Label("title", W / 2, 30, "Knowing when the atoms cannot be trusted", 44, bold=True),
        Label("sub", W / 2, 96, "Every image gets a calibrated probability of meeting F1 ≥ 0.8; every column "
              "gets a probability and an error bound.", 22, color=MUTED),
        Label("foot", W / 2, 840, "A confidence alone does not say which images to accept: the threshold is "
              "certified, or reported as not achieved.", 20, color=MUTED),
    ]
    return boxes, arrows, labels


__all__ = ["pipeline_layout", "trust_layout", "H"]
