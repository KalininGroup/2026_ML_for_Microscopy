"""Everything the LaminaCaliper interface does apart from drawing widgets.

No measurement happens here: images are loaded, results of core.py are turned
into pictures and files.
"""
import base64
import csv
import io
import re
from functools import lru_cache
from datetime import date
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import core
from profile_all import UNIT
from profile_check import EV1, EV2, ROOT, trace_segments

APP_VERSION = "app-2.0"
from profile_check import DATA_ROOT
TEM_DIR = DATA_ROOT / "NOMAD/TEM_nxs_files"
SEM_DIR = DATA_ROOT / "NOMAD/SEM_nxs_files"
TEST_IMAGES = ("39", "44", "46")     # fixed split: nothing is ever tuned on these
# Widest and narrowest expert marking among the five TRAIN images, nm:
# (median of local widths, crude estimate mask area / skeleton pixel count)
MARK_RANGE = {"17": (44, 58), "28": (144, 196)}
MIN_SEG_PX = 40                      # same as verify_core.py
STEP_NM, HALF_WIDTH_NM = 25, 200
GAP_MIN_NM = 100                     # shorter rejected runs get no warning
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#0b0b0b"


def load_image(name, data):
    """File name + bytes -> (grey float image, px_nm or None, note about the scale)."""
    if name.lower().endswith((".nxs", ".h5")):
        with h5py.File(io.BytesIO(data), "r") as f:
            img = f[EV1 + "/real"][:].astype(float)
            axis = f[EV1 + "/axis_i"]
            px = float(np.median(np.diff(axis[:]))) * UNIT[axis.attrs["units"]]
        return img, px, "NeXus file metadata (axis_i)"
    pic = Image.open(io.BytesIO(data))
    if pic.mode not in ("L", "I", "I;16", "F"):
        pic = pic.convert("L")
    return np.asarray(pic, float), None, "not in this file format"


def image_number(name):
    m = re.search(r"IIb_(\d\d)", name)
    return m.group(1) if m else None


def list_marked():
    """The doctor-marked TEM files of the project."""
    return sorted(TEM_DIR.glob("*_Basal*.nxs"))


def label(path):
    n = image_number(path.name)
    kind = "TEST" if n in TEST_IMAGES else "too coarse" if n == "05" else "TRAIN"
    return f"Image {n} ({kind})"


def clean_partner(name, folder=None):
    """The unmarked file that belongs to a marked one, or None."""
    clean = re.sub(r"_Basal[a-z]*(?=\.(nxs|h5)$)", "", name, flags=re.I)
    if clean == name:
        return None
    for d in (folder, TEM_DIR, SEM_DIR):
        if d and (Path(d) / clean).is_file():
            return Path(d) / clean
    return None


def load_marked(name, data, folder=None):
    """load_image plus the doctor's mask, if the file has one.

    Returns (img, px, scale note, mask or None, origin). The marked copy carries a trace
    of the annotation ink, so the image is taken from the clean file; origin says which
    file that was, and is None if no matching clean file was found.
    """
    img, px, note = load_image(name, data)
    if not name.lower().endswith((".nxs", ".h5")):
        return img, px, note, None, None
    with h5py.File(io.BytesIO(data), "r") as f:
        mask = f[EV2 + "/real"][:] > 0 if EV2 + "/real" in f else None
    if mask is None:
        return img, px, note, None, None
    partner = clean_partner(name, folder)
    if partner:
        clean, px2, _ = load_image(partner.name, partner.read_bytes())
        # same picture outside the marking (the marked copy differs by about 1 grey level
        # from re-saving), same pixel size; another image would differ by tens of levels
        if (clean.shape == mask.shape and np.isclose(px2, px)
                and np.median(np.abs(clean - img)[~mask]) <= 2):
            return clean, px, note, mask, f"image: {partner.name} (clean); marking: {name}"
    return img, px, note, mask, None


def skeleton_lines(mask):
    """Middle lines of the doctor's brush strokes, as (x, y) polylines."""
    segments, _ = trace_segments(skeletonize(mask))
    lines = [p[:, ::-1].astype(float) for p in segments]
    return [p for p in lines if core.arc_length(p)[-1] >= MIN_SEG_PX]


def brush_width_nm(mask, px_nm):
    """Median width of the doctor's marking: the brush, NOT the membrane."""
    dist = ndi.distance_transform_edt(mask)
    return float(np.median(2 * dist[skeletonize(mask)] - 1)) * px_nm


def crude_width_nm(mask, px_nm):
    """Mask area / number of skeleton pixels. Crude: end caps and thick spots inflate it, and
    a slanted skeleton has fewer pixels than its length. Kept for comparison with P3d."""
    return float(mask.sum() / skeletonize(mask).sum()) * px_nm


def read_upload(uploaded):
    """What the upload button hands to the app: the file's name and its bytes."""
    return uploaded.name, uploaded.getvalue()


def length_um(lines, px_nm):
    return sum(core.arc_length(np.asarray(line, float))[-1] for line in lines) * px_nm / 1000


def oblique_text(median_nm):
    """The pi/4 value, never without its caveat: both are in the same string."""
    value = float(core.oblique_correction(median_nm))
    return ("Shown for completeness, **this is not our result**: multiplied by π/4 (the "
            f"oblique-sectioning correction of Viana 2022) the median would be {value:.0f} nm, "
            "but that correction assumes the section cuts the membrane at random angles, and "
            "the measurement code (core.py) records this assumption as unjustified for a "
            "hand-traced line. Our result is the uncorrected median above.")


def compare_figure(expert, own):
    """The two distributions on one axis, as percent of measured places."""
    fig = Figure(figsize=(11, 3.8), layout="constrained")
    ax = fig.add_subplot()
    sets = [("expert's line", expert, EXPERT_HIST), ("your line", own, OWN_HIST)]
    top = max(r["sep_nm"][r["used"]].max() for _, r, _ in sets)
    edges = np.arange(0, top + 2 * BIN_NM, BIN_NM)
    for name, r, colour in sets:
        values = r["sep_nm"][r["used"]]
        weights = np.full(len(values), 100 / len(values))
        ax.hist(values, bins=edges, weights=weights, color=colour, alpha=0.25,
                histtype="stepfilled")
        ax.hist(values, bins=edges, weights=weights, color=colour, lw=2, histtype="step",
                label=f"{name}: {len(values)} places")
        ax.axvline(r["median_sep_nm"], color=colour, lw=2, ls="--",
                   label=f"{name}, median {r['median_sep_nm']:.0f} nm")
    ax.set_xlim(0, max(edges[-1], 200))
    ax.set_xlabel("distance between the two dark lines (nm)")
    ax.set_ylabel(f"% of measured places (bar = {BIN_NM} nm)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _plain(ax)
    return fig


def marked_url(img, mask):
    """The image with the doctor's marking tinted on it."""
    rgb = np.repeat(to_8bit(img)[:, :, None], 3, axis=2).astype(float)
    rgb[mask] = 0.6 * rgb[mask] + 0.4 * np.array([0, 200, 90])
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, "PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def to_8bit(img):
    if img.min() >= 0 and img.max() <= 255:
        return img.astype(np.uint8)
    return ((img - img.min()) / max(np.ptp(img), 1e-9) * 255).astype(np.uint8)


def data_url(img):
    buf = io.BytesIO()
    Image.fromarray(to_8bit(img)).save(buf, "PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def pixel_size_from_bar(segment, length, unit):
    """Two clicked points on a scale bar + its printed length -> nm per pixel."""
    (x0, y0), (x1, y1) = segment
    pixels = float(np.hypot(x1 - x0, y1 - y0))
    if pixels < 5 or length <= 0:
        raise ValueError("click the two ends of the bar and type its printed length")
    return length * UNIT[unit] / pixels


# ------------------------------------------------------------ automatic proposal
TRAIN_IMAGES = ("11", "17", "26", "28", "38")   # leave-one-image-out models, one per image
DEFAULT_FOLD = "11"


def _thumbnail(img):
    """64 x 64 block means, zero mean, unit length; None for tiny or flat pictures."""
    h, w = img.shape[0] // 64 * 64, img.shape[1] // 64 * 64
    if not h or not w:
        return None
    t = np.asarray(img[:h, :w], float).reshape(64, h // 64, 64, w // 64).mean((1, 3))
    t -= t.mean()
    norm = np.linalg.norm(t)
    return t / norm if norm else None


@lru_cache(maxsize=1)
def _training_thumbnails():
    out = {}
    for n in TRAIN_IMAGES:
        path = TEM_DIR / f"Os80_IIb_{n}.nxs"
        if path.is_file():
            out[n] = _thumbnail(load_image(path.name, path.read_bytes())[0])
    return out


def identify_training_image(img, name):
    """(number, how) if the picture is one of the five training images, else (None, None).
    By pixels first (also turned or mirrored copies), then by file name."""
    side = min(img.shape[:2])
    # both ends of the long side: TIF files carry a data bar that must not be compared
    thumbs = [x for x in (_thumbnail(img[:side, :side]), _thumbnail(img[-side:, -side:]))
              if x is not None]
    turned = [np.rot90(a, k) for t in thumbs for a in (t, t.T) for k in range(4)]
    for n, ref in _training_thumbnails().items():
        if any(float((v * ref).sum()) > 0.99 for v in turned):
            return n, "pixels"
    n = image_number(name)
    return (n, "name") if n in TRAIN_IMAGES else (None, None)


def model_choice(img, name):
    """Which leave-one-image-out model proposes the line, and the sentence that says so.
    For a training image it is always the model that never saw it."""
    n, how = identify_training_image(img, name)
    if how == "pixels":
        return dict(fold=n, text=f"This picture was recognised by its pixels as TEM {n}. The model "
                                 f"used was trained without TEM {n}: it has never seen this image.")
    if how == "name":
        return dict(fold=n, text=f"The file name says TEM {n}, so the model trained without TEM {n} "
                                 "was used. The pixels do not match our copy of that image.")
    others = ", ".join(x for x in TRAIN_IMAGES if x != DEFAULT_FOLD)
    return dict(fold=DEFAULT_FOLD,
                text="This was not recognised as one of the five training images, so any of the five "
                     f"models would do: the one trained without TEM {DEFAULT_FOLD} was used (it "
                     f"learned from TEM {others}).")


def auto_notice(px):
    """What is known about the automatic line at this pixel size (results/nm_check/)."""
    if abs(px - 5.51) < 0.06:
        return ("**Automatic line, checked only in part (5.51 nm per pixel).** It was compared with a "
                "doctor's line on three images (TEM 11, 28, 38), each time by a model that had never "
                "seen that image. Where the two lines ran along the same stretches, the typical "
                "SEPARATION was the same within 0.1 to 6.8 nm. Lines placed at random did not do "
                "this: nine out of ten were at least 21 to 33 nm off.\n\n"
                "**Over the whole automatic line the number can differ more:** on TEM 28 it was "
                "141 nm, against 167 nm along the doctor's whole line. The automatic line misses "
                "some membrane and adds stretches the doctor did not mark. Three images are a small "
                "check, not proof. Look at every stretch before you measure.")
    if abs(px - 3.38) < 0.06:
        return ("**The automatic line could NOT be validated at this resolution (3.38 nm per pixel).** "
                "In our control, a randomly placed line produced the same number (106 to 110 nm) as "
                "the doctor's line (108 to 112 nm). The measurement here does not show that a "
                "membrane is present. Look at every stretch yourself.")
    return (f"**The automatic line was never checked at this resolution** ({px:.2f} nm per pixel). "
            "Treat it as a guess and look at every stretch.")


# ------------------------------------------------------------ comparison screen
# The only place where the scores of the three line finders are written. Scores are from the five
# training images, always on an image the model or the filter settings had not seen.
METHODS = {
    "detector": dict(
        label="Detector (neural network)", colour="#b266ff",
        # results/p3d_target/report_p3d.md: F1@50, mean of 5 held-out images, V1 0.721, V2 0.738
        score="**Score 0.72 out of 1** for finding the doctor's membrane on images it had never "
              "seen (F1 0.721: how much of its line is within 50 nm of the doctor's, and how much "
              "of the doctor's line it finds). A second variant, not used here, scored 0.74 (0.738)."),
    "filter": dict(
        label="Method (ridge filter, no training)", colour="#ff8c00",
        # results/p3g/report_p3g.md: F1@50 0.215 [0.151-0.268], bar 0.530; post-hoc 52-65% of
        # drawn length more than 150 nm from any expert line, and it draws the two sides
        score="**Score 0.22 out of 1** (F1 0.215). It had to reach 0.530 and did not: even the top "
              "of its 95% range, 0.151 to 0.268, is far below. It draws every thin dark line it "
              "finds (52 to 65% of its length is over 150 nm from the doctor's line), and at the "
              "membrane it draws the two dark sides, not the middle that the doctor marked."),
    "hybrid": dict(
        label="Hybrid (network chooses, filter refines)", colour="#00e5ff",
        # results/nm_check/report_nm_check.md: G14 failed, 0 of 5; a bracketing pair at 12-26%
        score="**Not better than the detector on any of the five images** (0 of 5). The filter had "
              "a line on both sides of the detector's line at only 12 to 26% of places, so most "
              "of the hybrid line is missing."),
}


# The doctor's annotation is the reference on the comparison screen, not a fourth method.
DOCTOR_COLOUR = "#2fd158"            # as elsewhere in the app; drawn dashed and thicker
DOCTOR_TEXT = ("**The reference.** The middle line of the doctor's painted marking (dashed). The "
               "three below are judged against it.")
# results/brush/report_brush_and_third_line.md: perpendicular width 14 px (11, 17, 38), 27 px (26, 28)
BRUSH_TEXT = ("This band's width is the drawing brush size, measured at 14 or 27 pixels depending "
              "on the preset the expert used, so it does not show how the thickness changes along "
              "the membrane.")
BRUSH_05 = " (This image, TEM 05, was drawn with a third brush of 9 pixels.)"
NO_MEDIAN_TEXT = ("No median for the filter or the hybrid: the filter draws many lines rather than "
                  "one, and the hybrid exists at only 12 to 26% of points, so a median over either "
                  "would not mean anything.")


def nm_numbers(number):
    """Stored medians of doctor and detector for one training image, or None.
    Source: results/nm_check/nm_summary.csv (B = detector, A = doctor's line)."""
    path = ROOT / "results" / "nm_check" / "nm_summary.csv"
    if not path.is_file():
        return None
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["image"] == f"TEM {number}":
                return dict(matched_doctor=float(r["median_A_on_B_stretches"]),
                            matched_detector=float(r["median_B"]),
                            whole_doctor=float(r["own_median_A"]),
                            whole_detector=float(r["own_median_B"]),
                            px=float(r["px_nm"]))
    return None


def numbers_block(n):
    """Markdown: both medians, on the same stretches AND along the whole lines, never one alone."""
    same = n["matched_detector"] - n["matched_doctor"]
    whole = n["whole_detector"] - n["whole_doctor"]
    text = ("**Typical SEPARATION (median): doctor's line and detector.** Stored results of an "
            "earlier check, not measured now.\n\n"
            "| Compared on | Doctor's line | Detector | Difference |\n|---|---|---|---|\n"
            f"| the same stretches (where the two lines run close together) | "
            f"{n['matched_doctor']:.1f} nm | {n['matched_detector']:.1f} nm | {same:+.1f} nm |\n"
            f"| each line's whole length | {n['whole_doctor']:.1f} nm | "
            f"{n['whole_detector']:.1f} nm | {whole:+.1f} nm |\n")
    if abs(whole) > 7:
        text += (f"\n**On this image the whole lines differ by {abs(whole):.0f} nm:** the two lines "
                 "do not cover the same membrane.\n")
    if abs(n["px"] - 3.38) < 0.06:
        text += ("\n**At 3.38 nm per pixel this agreement shows nothing:** randomly placed lines "
                 "give the same numbers (106 to 110 nm, against the doctor's 108 to 112 nm).\n")
    return text


def band_layer(mask):
    """The doctor's marking as painted, as a faint see-through PNG."""
    rgba = np.zeros(mask.shape + (4,), np.uint8)
    rgba[mask] = (47, 209, 88, 125)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def filter_layer(pred):
    """Transparent PNG of the filter's centreline pixels, drawn 5 pixels wide to stay visible."""
    wide = ndi.binary_dilation(pred, structure=np.ones((3, 3)), iterations=2)
    rgba = np.zeros(pred.shape + (4,), np.uint8)
    rgba[wide] = (255, 140, 0, 255)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def rejected_runs(rejected, line, arc_nm, step_nm):
    """Indices of consecutive rejected positions, one list per run. A run ends at an accepted
    position, at the end of a drawn line, or where positions were skipped at the image border."""
    runs = []
    for i in np.flatnonzero(rejected):
        if (runs and runs[-1][-1] == i - 1 and line[i] == line[i - 1]
                and arc_nm[i] - arc_nm[i - 1] <= 1.5 * step_nm):
            runs[-1].append(int(i))
        else:
            runs.append([int(i)])
    return runs


def gap_runs(r):
    """Runs of rejected positions spanning GAP_MIN_NM or more. Display only."""
    runs = rejected_runs(r["rejected"], r["line"], r["pos_um"] * 1000, r["step_nm"])
    return [run for run in runs if len(run) * r["step_nm"] >= GAP_MIN_NM]


CAVEAT = ("**What a measured place means:** a dark-light-dark pattern was found along the operator's "
          "line, not that a basement membrane is present there. Validity comes from the line, not "
          "from the rule. No gap warning does not mean there are no gaps.")
CAVEAT_HELP = ("Test on two training images (results/app_recover/figure21b_synthetic.png): short "
               "pieces of membrane (1 to 3 places) were painted over with other texture from the "
               "same image. The rule still returned a value at 67% of those places on TEM 17 "
               "(3.38 nm/px) and 60% on TEM 38 (5.51 nm/px).")


def gap_warning(r):
    """Plain-language warning about long unmeasured stretches, or None."""
    runs = gap_runs(r)
    if not runs:
        return None
    total = sum(len(run) for run in runs) * r["step_nm"]
    what = "1 stretch" if len(runs) == 1 else f"{len(runs)} stretches"
    return (f"**The measurement rule refused to measure along {what} of the line, about "
            f"{total:.0f} nm in total** (each {GAP_MIN_NM} nm or longer). The result there is "
            "unknown: nothing was filled in. These are not all the possible gaps: the rest of the "
            "line may also contain places without a membrane.")


def overlay(r, highlight):
    """Tick per position, the two found line centres, and the selected tick (image px).
    Tick flag: 1 used, 0 rejected, 2 rejected and part of a long unmeasured stretch."""
    half = r["half_width_nm"] / r["px_nm"]
    p, n = r["xy"], r["normal_xy"]
    ends = np.c_[p - half * n, p + half * n]
    flag = r["used"].astype(int)
    for run in gap_runs(r):
        flag[run] = 2
    ticks = [[*np.round(e, 1).tolist(), int(f)] for e, f in zip(ends, flag)]
    u = r["used"]
    d = (r["sep_nm"][u] / 2 / r["px_nm"])[:, None] * n[u]
    dots = np.round(np.r_[r["mid_xy"][u] - d, r["mid_xy"][u] + d], 1).tolist()
    return dict(ticks=ticks, dots=dots, highlight=np.round(ends[highlight], 1).tolist())


def off_centre_nm(r):
    """Median distance between the drawn line and the midpoint of the two found lines."""
    u = r["used"]
    d = np.einsum("ij,ij->i", r["mid_xy"][u] - r["xy"][u], r["normal_xy"][u])
    return float(np.median(np.abs(d))) * r["px_nm"] if u.any() else float("nan")


def _plain(ax):
    ax.spines[["top", "right"]].set_visible(False)


def results_figure(r):
    """The four panels of the results screen."""
    fig = Figure(figsize=(11, 9.5), layout="constrained")
    gs = fig.add_gridspec(3, 2)
    pos, used = r["pos_um"], r["used"]
    med = r["median_sep_nm"]

    a = fig.add_subplot(gs[0, :])
    a.pcolormesh(pos if len(pos) > 1 else [pos[0], pos[0] + 0.025], r["x_nm"],
                 r["strip"] if len(pos) > 1 else np.repeat(r["strip"], 2, axis=1),
                 cmap="gray", shading="nearest", rasterized=True)
    for t in (r["t_left_nm"], r["t_right_nm"]):
        a.plot(pos[used], t[used], ".", ms=2, color=BLUE)
    a.set_ylim(r["x_nm"][0], r["x_nm"][-1])
    a.set_title("Straightened strip (blue: the two dark lines)", loc="left")
    a.set_ylabel("across membrane (nm)")

    b = fig.add_subplot(gs[1, :], sharex=a)
    top = max(310, np.nanmax(r["sep_nm"]) + 60) if used.any() else 310
    b.plot(pos[used], r["sep_nm"][used], ".", ms=4, color=BLUE, label=f"used ({used.sum()})")
    b.plot(pos[~used], np.full((~used).sum(), 12.0), "x", ms=4, color=ORANGE,
           label=f"rejected ({(~used).sum()})")
    b.axhline(med, color=INK, lw=1)
    b.set_ylim(0, top)
    b.set_title("SEPARATION along the line (black: median)", loc="left")
    b.set_xlabel("position along the measured line (µm)")
    b.set_ylabel("SEPARATION (nm)")
    b.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")

    c = fig.add_subplot(gs[2, 0])
    mp = r["mean_profile"]
    c.plot(mp["x_nm"], mp["intensity"], color=BLUE, lw=2)
    if used.any():
        lo, hi = mp["minima_nm"]
        for v in (lo, hi):
            c.axvline(v, color=INK, lw=1, ls="--")
        c.set_title(f"Mean profile; lines {hi - lo:.0f} nm apart", loc="left")
    c.set_xlabel("offset across membrane (nm)")
    c.set_ylabel("mean grey level (0 = black)")

    d = fig.add_subplot(gs[2, 1])
    spread_panel(d, r)
    for ax in (a, b, c, d):
        _plain(ax)
    return fig


BIN_NM = 10
EXPERT_HIST, OWN_HIST = "#008300", "#eda100"   # green = expert, yellow = you, as on the image


def spread_panel(ax, r):
    """How the values are spread: histogram with median and middle half named."""
    used = r["used"]
    values, n, rej = r["sep_nm"][used], r["n_used"], r["n_rejected"]
    q25, q75 = np.percentile(values, [25, 75])
    med = r["median_sep_nm"]
    edges = np.arange(0, values.max() + 2 * BIN_NM, BIN_NM)
    ax.axvspan(q25, q75, color="#0b0b0b", alpha=0.09, lw=0,
               label=f"middle half: {q25:.0f} to {q75:.0f} nm")
    ax.hist(values, bins=edges, color=BLUE, edgecolor="white", lw=0.8)
    ax.axvline(med, color=INK, lw=2, label=f"median: {med:.0f} nm")
    ax.set_xlim(0, max(edges[-1], 200))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)          # room for the legend
    ax.set_title(f"How the values are spread\n{n} places measured, {rej} not measured "
                 f"({100 * rej / len(used):.0f}%)", loc="left", fontsize=11)
    ax.set_xlabel("distance between the two dark lines (nm)")
    ax.set_ylabel(f"number of places (bar = {BIN_NM} nm)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")


def example_position(r):
    """A clear example of a typical value: among places within 10% of the median, the one
    whose fainter dark line is deepest. Chosen for readability, so it looks better than
    the average place; the screen says so."""
    if not r["used"].any():
        return 0
    near = r["used"] & (np.abs(r["sep_nm"] - r["median_sep_nm"]) <= 0.1 * r["median_sep_nm"])
    if not near.any():
        return int(np.nanargmin(np.abs(r["sep_nm"] - r["median_sep_nm"])))
    depth = np.minimum(r["fit"]["depth_left"], r["fit"]["depth_right"])
    return int(np.flatnonzero(near)[np.argmax(depth[near])])


def mean_sd(r):
    """Mean and standard deviation of the used places, for comparison with papers.
    SD is the spread between places. No standard error: places are not independent."""
    v = r["sep_nm"][r["used"]]
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def place_data(r):
    """For the slider picture: per place, the box of the piece shown in the graphs (image px)."""
    px = r["px_nm"]
    half_x, half_y = r["half_width_nm"] / px, PATCH_NM / px
    corners = ((-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y),
               (-half_x, -half_y))
    ends = ((-half_x - 18, 0), (half_x + 18, 0))             # where "L" and "R" are written
    places = []
    for i, (c, (ax_x, ax_y)) in enumerate(zip(r["xy"], r["axis_xy"])):
        at = lambda x, y: [round(float(c[0] + x * ax_x - y * ax_y), 1),
                           round(float(c[1] + x * ax_y + y * ax_x), 1)]
        places.append(dict(
            box=[at(x, y) for x, y in corners], ends=[at(x, y) for x, y in ends],
            centre=at(0, 0), um=float(r["pos_um"][i]),
            value=f"{r['sep_nm'][i]:.0f} nm" if r["used"][i] else "not measured"))
    lines = [np.round(r["xy"][r["line"] == n], 1).tolist() for n in np.unique(r["line"])]
    return dict(places=places, lines=lines, radius=float(2.2 * max(half_x, half_y)))


def why_rejected(reason):
    words = {"no_min_left": "no clear dark line on the left side",
             "no_min_right": "no clear dark line on the right side",
             "fit_fail_left": "the left dark line could not be fitted",
             "fit_fail_right": "the right dark line could not be fitted",
             "shallow_left": "the left dark line is too faint compared with the noise",
             "shallow_right": "the right dark line is too faint compared with the noise",
             "lines_crossed": "the two fitted lines overlap"}
    return "; ".join(words.get(x, x) for x in reason.split("+"))


PATCH_NM = 150                      # half height of the image piece
VIOLET = "#4a3aa7"


def profile_figure(r, i, img):
    """One measurement explained: the piece of image, then its brightness curve."""
    px, x = r["px_nm"], r["x_nm"]
    used = bool(r["used"][i])
    along = np.arange(-PATCH_NM, PATCH_NM + px, px)
    ax_x, ax_y = r["axis_xy"][i]
    X, Y = np.meshgrid(x / px, along / px)
    cols = r["xy"][i, 0] + X * ax_x - Y * ax_y
    rows = r["xy"][i, 1] + X * ax_y + Y * ax_x
    patch = ndi.map_coordinates(to_8bit(img).astype(float), [rows, cols], order=1, mode="nearest")

    fig = Figure(figsize=(8, 9), layout="constrained")
    top, bot = fig.subplots(2, 1, sharex=True, height_ratios=[1.55, 1])
    top.imshow(patch, cmap="gray", aspect="auto", origin="lower", interpolation="bilinear",
               extent=[x[0] - px / 2, x[-1] + px / 2, along[0], along[-1]])
    top.axhline(0, color="#ffd400", lw=1.2, ls=":")
    top.set_title("1. The membrane at this place, turned so that it runs top to bottom",
                  loc="left", fontsize=11)
    top.set_ylabel("along membrane (nm)")

    y = r["strip"][:, i]
    bot.plot(x, y, color=BLUE, lw=1.8, label="brightness along the yellow dotted line")
    bot.axvline(0, color="#8a8984", lw=1, ls=":")
    bot.set_title("2. Its brightness from left to right (a dip = a dark line)",
                  loc="left", fontsize=11)
    bot.set_xlabel("distance across the membrane (nm); 0 = the measured line")
    bot.set_ylabel("brightness (low = dark)")
    lo, hi = float(y.min()), float(y.max())
    bot.set_ylim(lo - 0.05 * (hi - lo), hi + 0.45 * (hi - lo))      # room for arrow and legend
    if used:
        f = r["fit"]
        ends = (r["t_left_nm"][i], r["t_right_nm"][i])
        for k, (mu, side) in enumerate(zip(ends, ("left", "right"))):
            sd = f[f"fwhm_{side}"][i] / (2 * np.sqrt(2 * np.log(2)))
            near = np.linspace(mu - 2 * sd, mu + 2 * sd, 80)
            curve = f["baseline"][i] - f[f"depth_{side}"][i] * np.exp(-(near - mu) ** 2 / (2 * sd ** 2))
            bot.plot(near, curve, color=VIOLET, lw=1.6,
                     label="fitted dip (its centre = the dark line)" if k == 0 else None)
            for ax, colour in ((top, "#b9a9ff"), (bot, INK)):
                ax.axvline(mu, color=colour, lw=1.3, ls="--")
        arrow_y = hi + 0.12 * (hi - lo)
        bot.annotate("", xy=(ends[1], arrow_y), xytext=(ends[0], arrow_y),
                     arrowprops=dict(arrowstyle="<->", color=INK, lw=1.5, shrinkA=0, shrinkB=0))
        bot.text(np.mean(ends), arrow_y, f"SEPARATION = {r['sep_nm'][i]:.0f} nm", ha="center",
                 va="bottom", fontsize=12, fontweight="bold", color=INK)
    else:
        bot.text(0.5, 0.86, "NOT MEASURED HERE: " + why_rejected(r["reason"][i]),
                 transform=bot.transAxes, ha="center", fontsize=10, color="#a63b0c", wrap=True)
    bot.legend(frameon=False, fontsize=8, loc="upper left")
    _plain(bot)
    return fig


def csv_text(r, file_name, source, line_from):
    u = r["used"]
    q25, q75 = np.percentile(r["sep_nm"][u], [25, 75]) if u.any() else (np.nan, np.nan)
    head = [
        "LaminaCaliper export. Research use only; not a diagnostic device.",
        f"file: {file_name}",
        f"line measured along: {line_from}",
        f"pixel size: {r['px_nm']:.4f} nm; source: {source}",
        f"date: {date.today().isoformat()}; app: {APP_VERSION}; core: {r['version']}",
        f"parameters: rule=separation.py (b); step_nm={r['step_nm']:.0f}; "
        f"half_width_nm={r['half_width_nm']:.0f}; line taken as drawn",
        r["convention_text"],
        f"median_nm: {r['median_sep_nm']:.2f}; IQR_nm: {q25:.2f}-{q75:.2f}; "
        f"n_used: {r['n_used']}; n_rejected: {r['n_rejected']}",
        f"for comparison with papers only: mean_nm: {mean_sd(r)[0]:.2f}; SD_nm: {mean_sd(r)[1]:.2f} "
        "(spread between places in this image, not between patients; not a standard error)",
        "positions 25 nm apart are NOT independent samples; no standard error is given",
    ]
    rows = ["line,pos_um,x_px,y_px,used,reason,sep_nm"]
    for i in range(len(u)):
        value = f"{r['sep_nm'][i]:.2f}" if u[i] else ""
        rows.append(f"{r['line'][i] + 1},{r['pos_um'][i]:.4f},{r['xy'][i, 0]},{r['xy'][i, 1]},"
                    f"{int(u[i])},{r['reason'][i]},{value}")
    return "".join(f"# {h}\n" for h in head) + "\n".join(rows) + "\n"


def scale_bar_png(img, px_nm):
    """The image with a burned-in scale bar drawn from the known pixel size."""
    pic = Image.fromarray(to_8bit(img)).convert("L")
    w, h = pic.size
    nm = max([v for v in (100, 200, 500, 1000, 2000, 5000) if v / px_nm <= w / 4] or [100])
    label = f"{nm / 1000:g} um" if nm >= 1000 else f"{nm} nm"
    bar, size = nm / px_nm, max(14, w // 40)
    draw = ImageDraw.Draw(pic)
    x0, y0 = w - bar - size * 2, h - size * 3
    draw.rectangle([x0 - size / 2, y0 - size * 1.6, x0 + bar + size / 2, y0 + size], fill=255)
    draw.rectangle([x0, y0, x0 + bar - 1, y0 + size / 3], fill=0)
    draw.text((x0 + bar / 2, y0 - size / 4), label, fill=0, anchor="ms",
              font=ImageFont.load_default(size=size))
    buf = io.BytesIO()
    pic.save(buf, "PNG")
    return buf.getvalue()
