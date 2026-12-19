"""Four prototypes built on the unchanged ruler (core.py): a measured-width mask, a continuity
profile, two irregularity maps and a one-page fingerprint.

Nothing here searches for dark lines: every value comes from core.measure_lines. No training,
no labels (the doctor's mask is used only to be compared with, never to compute a result).

Notation used in the docstrings, per position i along a traced line:
  x_i      the point on the line (image pixels)          a_i   unit normal (+offset direction)
  tL_i, tR_i  offsets of the two fitted dark lines, nm   s_i = tR_i - tL_i   SEPARATION, nm
  u_i      1 if the ruler returned a value, else 0       U = {i : u_i = 1}
  p        pixel size, nm                                Δ     spacing of positions, nm
"""
import csv
import io
import json
import textwrap

import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage.draw import line as draw_line
from skimage.draw import polygon
from skimage.morphology import skeletonize

import app_logic as logic
import core
import separation as sep
from profile_check import ROOT

OUT = ROOT / "results" / "prototypes"
RUN_NM = logic.GAP_MIN_NM            # 100 nm, the app's existing warning length
SHARED_REACH_NM = 200.0
CROP_NM = 1200.0
MAGENTA, AMBER, GREY = "#ff2bd6", "#ffb000", "#e8e8e8"
BAND_RGB, MASK_RGB, FILL_RGB = (47, 209, 88), (255, 176, 0), (40, 140, 255)


# ------------------------------------------------------------ 1. measured-width mask
def line_ends(r):
    """Image positions (x, y) of the two fitted dark-line centres at every position.

    L_i = x_i + (tL_i / p) a_i ,   R_i = x_i + (tR_i / p) a_i .   NaN where u_i = 0.
    """
    px = r["px_nm"]
    return (r["xy"] + (r["t_left_nm"] / px)[:, None] * r["axis_xy"],
            r["xy"] + (r["t_right_nm"] / px)[:, None] * r["axis_xy"])


def measured_mask(r, shape):
    """Pixel mask of the region between the two dark lines, with the width the ruler read.

    M = union over adjacent readable pairs (i, i+1) of the quadrilateral
        (L_i, L_{i+1}, R_{i+1}, R_i),   plus the segment [L_i, R_i] for every i in U.
    "Adjacent": same line, u_i = u_{i+1} = 1 and the two positions are at most 1.5 Δ apart.
    Nothing is drawn across an unreadable position: the mask stays open there.
    """
    L, R = line_ends(r)
    used, line, pos = r["used"], r["line"], r["pos_um"] * 1000
    mask = np.zeros(shape, bool)
    for i in np.flatnonzero(used):
        rr, cc = draw_line(*np.rint([L[i, 1], L[i, 0], R[i, 1], R[i, 0]]).astype(int))
        keep = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        mask[rr[keep], cc[keep]] = True
        j = i + 1
        if (j < len(used) and used[j] and line[j] == line[i]
                and pos[j] - pos[i] <= 1.5 * r["step_nm"]):
            quad = np.array([L[i], L[j], R[j], R[i]])
            rr, cc = polygon(quad[:, 1], quad[:, 0], shape)
            mask[rr, cc] = True
    return mask


# ------------------------------------------------------------ 1b. optional display changes
def _with_offsets(r, t_left, t_right, used):
    """A copy of a ruler result with other offsets: s = tR - tL, m = x + ((tL + tR) / 2p) a."""
    out = dict(r, t_left_nm=t_left, t_right_nm=t_right, sep_nm=t_right - t_left, used=used,
               rejected=~used, n_used=int(used.sum()), n_rejected=int((~used).sum()))
    out["mid_xy"] = r["xy"] + ((t_left + t_right) / 2 / r["px_nm"])[:, None] * r["axis_xy"]
    return out


def smooth_edges(r, window_nm):
    """Running median of each dark-line offset along the line (display choice, not a measurement):

    tL'_i = median{ tL_j : u_j = 1, line_j = line_i, |pos_j - pos_i| <= W/2 },  tR'_i likewise;
    kept unchanged if fewer than 3 such j.  u is unchanged: refused positions stay refused.
    """
    pos, line, used = r["pos_um"] * 1000, r["line"], r["used"]
    t_left, t_right = r["t_left_nm"].copy(), r["t_right_nm"].copy()
    for li in np.unique(line):
        at = np.flatnonzero((line == li) & used)
        for i in at:
            near = at[np.abs(pos[at] - pos[i]) <= window_nm / 2]
            if len(near) >= 3:
                t_left[i] = np.median(r["t_left_nm"][near])
                t_right[i] = np.median(r["t_right_nm"][near])
    return _with_offsets(r, t_left, t_right, used)


def fill_short(r, max_nm=RUN_NM):
    """Interpolate across short refused runs. These values are NOT read from the image.

    For a run B = {a..b} of refused positions with |B| Δ <= max_nm and u_{a-1} = u_{b+1} = 1 on the
    same line:  t_i = t_{a-1} + (t_{b+1} - t_{a-1}) (pos_i - pos_{a-1}) / (pos_{b+1} - pos_{a-1}).
    Returns (result with those positions marked readable, boolean array of the filled positions).
    """
    pos, line, used = r["pos_um"] * 1000, r["line"], r["used"].copy()
    t_left, t_right = r["t_left_nm"].copy(), r["t_right_nm"].copy()
    filled = np.zeros(len(used), bool)
    for b in logic.rejected_runs(r["rejected"], line, pos, r["step_nm"]):
        a, z = b[0] - 1, b[-1] + 1
        if (len(b) * r["step_nm"] > max_nm or a < 0 or z >= len(used) or line[a] != line[b[0]]
                or line[z] != line[b[-1]] or not (r["used"][a] and r["used"][z])):
            continue
        for t in (t_left, t_right):
            t[b] = np.interp(pos[b], pos[[a, z]], t[[a, z]])
        used[b] = filled[b] = True
    return _with_offsets(r, t_left, t_right, used), filled


def dice(a, b):
    """Dice(A, B) = 2 |A ∩ B| / (|A| + |B|)   (1 = identical, 0 = no overlap)."""
    total = a.sum() + b.sum()
    return float(2 * (a & b).sum() / total) if total else float("nan")


def shared_region(expert_mask, r):
    """Pixels where both the doctor and the automatic line were at work.

    S = {q : dist(q, skeleton(doctor's mask)) <= 200 nm}
      ∩ {q : dist(q, {m_i : i in U}) <= 200 nm},   m_i = midpoint of L_i and R_i.
    Used to separate "different width" from "different stretches of membrane".
    """
    px = r["px_nm"]
    near_expert = ndi.distance_transform_edt(~skeletonize(expert_mask)) * px <= SHARED_REACH_NM
    mid = np.rint(r["mid_xy"][r["used"]][:, ::-1]).astype(int)
    seeds = np.zeros(expert_mask.shape, bool)
    seeds[np.clip(mid[:, 0], 0, seeds.shape[0] - 1), np.clip(mid[:, 1], 0, seeds.shape[1] - 1)] = True
    return near_expert & (ndi.distance_transform_edt(~seeds) * px <= SHARED_REACH_NM)


def width_only_dice(brush_nm, separation_nm):
    """Best Dice two bands of different width can reach when perfectly centred on each other:

    Dice_max = 2 min(w, s) / (w + s),   w = brush width, s = median SEPARATION.
    """
    return float(2 * min(brush_nm, separation_nm) / (brush_nm + separation_nm))


def mask_report(img, px, lines, expert_mask=None, measure=core.measure_lines):
    """Measure at every pixel along `lines` (Δ = p) and build the mask and its numbers.

    Returns mask, the ruler result, the quartiles of s_i over U, and, with a doctor's mask,
    Dice on the whole image, Dice restricted to shared_region, and width_only_dice.
    """
    r = measure(img, px, lines, logic.HALF_WIDTH_NM, px)
    mask = measured_mask(r, img.shape)
    s = r["sep_nm"][r["used"]]
    out = dict(mask=mask, result=r, n_used=r["n_used"], n=len(r["used"]),
               q=[float(v) for v in np.percentile(s, [5, 50, 95])], jump=neighbour_jumps(r))
    if expert_mask is not None:
        region = shared_region(expert_mask, r)
        brush = logic.brush_width_nm(expert_mask, px)
        out.update(dice=dice(mask, expert_mask), brush_nm=brush,
                   dice_shared=dice(mask & region, expert_mask & region),
                   dice_max=width_only_dice(brush, out["q"][1]))
    return out


def neighbour_jumps(r):
    """How much the width changes between neighbouring places:

    (median, 90th percentile) of |s_{i+1} - s_i| over pairs on one line with u_i = u_{i+1} = 1.
    """
    u, line = r["used"], r["line"]
    pair = u[1:] & u[:-1] & (line[1:] == line[:-1])
    d = np.abs(np.diff(r["sep_nm"]))[pair]
    return [float(np.median(d)), float(np.percentile(d, 90))] if len(d) else [np.nan, np.nan]


def centred_crop(shape, px, centre_xy):
    """(row0, col0, side) of the 1200 nm square centred on (x, y), shifted to stay inside:

    row0 = clip(y - side/2, 0, H - side),  col0 = clip(x - side/2, 0, W - side).
    """
    side = int(min(round(CROP_NM / px), *shape))
    x, y = centre_xy
    return (int(np.clip(y - side / 2, 0, shape[0] - side)),
            int(np.clip(x - side / 2, 0, shape[1] - side)), side)


def best_crop(mask, expert_mask, px):
    """Square of side 1200 nm with the most of both markings.

    centre = argmax_q min(n_M(q), n_E(q)),  n_X(q) = number of X pixels in the square at q.
    Without a doctor's mask: argmax_q n_M(q).  Returns (row0, col0, side) in pixels.
    """
    side = int(min(round(CROP_NM / px), *mask.shape))
    score = ndi.uniform_filter(mask.astype(np.float32), side, mode="constant")
    if expert_mask is not None:
        score = np.minimum(score, ndi.uniform_filter(expert_mask.astype(np.float32), side,
                                                     mode="constant"))
    half = side // 2
    inner = score[half:mask.shape[0] - side + half + 1, half:mask.shape[1] - side + half + 1]
    row, col = np.unravel_index(int(np.argmax(inner)), inner.shape)
    return int(row), int(col), side


def crop_picture(img, mask, px, box, rgb, size=600, filled=None):
    """Crop with the mask tinted: pixel = 0.55 grey + 0.45 colour inside, grey outside. Pixels of
    `filled` (interpolated, not read) get FILL_RGB instead.
    Scale bar of 200 nm: length in shown pixels = (200 / p) * size / side."""
    row, col, side = box
    grey = logic.to_8bit(img)[row:row + side, col:col + side]
    out = np.repeat(grey[:, :, None], 3, axis=2).astype(float)
    m = mask[row:row + side, col:col + side]
    out[m] = 0.55 * out[m] + 0.45 * np.array(rgb)
    if filled is not None:
        f = filled[row:row + side, col:col + side]
        out[f] = 0.45 * out[f] + 0.55 * np.array(FILL_RGB)
    pic = Image.fromarray(out.astype(np.uint8)).resize((size, size), Image.BILINEAR)
    draw = ImageDraw.Draw(pic)
    bar = 200 / px * size / side
    draw.rectangle([size - bar - 30, size - 58, size - 10, size - 10], fill=(255, 255, 255))
    draw.rectangle([size - bar - 20, size - 24, size - 20, size - 16], fill=(0, 0, 0))
    draw.text((size - 20 - bar / 2, size - 30), "200 nm", fill=(0, 0, 0), anchor="ms",
              font=ImageFont.load_default(size=18))
    return pic


def side_by_side(img, mask, expert_mask, px, box=None, filled=None):
    """The same crop twice: (doctor's painted band, measured mask); the first is None without a
    doctor's mask. Crop = box, else best_crop(mask, doctor's mask)."""
    box = box or best_crop(mask, expert_mask, px)
    expert = None if expert_mask is None else crop_picture(img, expert_mask, px, box, BAND_RGB)
    return expert, crop_picture(img, mask, px, box, MASK_RGB, filled=filled)


def bar_length_nm(shape, px):
    """Length of a scale bar: the largest of 100, 200, 500, 1000, 2000, 5000, 10000 nm that is at
    most one fifth of the picture width:  max{L : L / p <= W / 5}."""
    fits = [n for n in (100, 200, 500, 1000, 2000, 5000, 10000) if n / px <= shape[1] / 5]
    return max(fits) if fits else 100


def _bar_on_axes(ax, shape, px):
    """Scale bar in image coordinates, bottom right: length L / p pixels, L = bar_length_nm."""
    nm = bar_length_nm(shape, px)
    h, w = shape
    length, x1, y = nm / px, w - 0.03 * w, h - 0.04 * h
    ax.add_patch(Rectangle((x1 - length - 0.02 * w, y - 0.095 * h), length + 0.04 * w, 0.12 * h,
                           color="white", zorder=3))
    ax.plot([x1 - length, x1], [y, y], color="black", lw=3, solid_capstyle="butt", zorder=4)
    ax.text(x1 - length / 2, y - 0.02 * h, f"{nm / 1000:g} µm" if nm >= 1000 else f"{nm} nm",
            ha="center", va="bottom", fontsize=7, zorder=4)


def overview(img, lines, box, size=700, px=None):
    """The whole image scaled by k = size / max(H, W), the traced lines in yellow and the crop as a
    red square with corners k (col0, row0) and k (col0 + side, row0 + side)."""
    pic = Image.fromarray(logic.to_8bit(img)).convert("RGB")
    k = size / max(pic.size)
    pic = pic.resize((int(pic.width * k), int(pic.height * k)), Image.BILINEAR)
    draw = ImageDraw.Draw(pic)
    for line in lines:
        draw.line([(x * k, y * k) for x, y in line], fill=(255, 212, 0), width=2)
    row, col, side = box
    draw.rectangle([col * k, row * k, (col + side) * k, (row + side) * k], outline=(230, 30, 30),
                   width=4)
    if px:
        nm = bar_length_nm(img.shape, px)
        length, x1, y = nm / px * k, pic.width - 20, pic.height - 20
        draw.rectangle([x1 - length - 10, y - 34, x1 + 10, y + 10], fill=(255, 255, 255))
        draw.rectangle([x1 - length, y - 3, x1, y + 3], fill=(0, 0, 0))
        draw.text((x1 - length / 2, y - 8), f"{nm / 1000:g} µm" if nm >= 1000 else f"{nm} nm",
                  fill=(0, 0, 0), anchor="ms",      # PIL's own font has no "µ"
                  font=ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 18))
    return pic


def smoothing_evidence(px):
    """Rows of smooth_test.csv for the nearer tested pixel size, keyed (condition, variant), or {}.

    Each row holds median and P90 of |width - truth| on the synthetic image; see smooth_test_v1.py.
    """
    path = OUT / "smooth_test.csv"
    if not path.is_file():
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    near = min((3.38, 5.51), key=lambda v: abs(v - px))
    return {(r["condition"], r["variant"]): r for r in rows if float(r["px_nm"]) == near}


# ------------------------------------------------------------ 2. continuity profile
def continuity(r):
    """Runs of consecutive unreadable positions, and summary numbers.

    A run B = maximal set of consecutive i on one line with u_i = 0.
    length(B) = |B| Δ ;   start(B) = (pos of first i) - Δ/2 ;
    readable fraction = |U| / N.
    """
    step = r["step_nm"]
    runs = logic.rejected_runs(r["rejected"], r["line"], r["pos_um"] * 1000, step)
    table = [dict(line=int(r["line"][b[0]]) + 1, first=int(b[0]), count=len(b),
                  start_um=float(r["pos_um"][b[0]] - step / 2000),
                  length_nm=float(len(b) * step)) for b in runs]
    long = [t for t in table if t["length_nm"] >= RUN_NM]
    return dict(runs=table, n_runs=len(table), n_long=len(long),
                long_nm=float(sum(t["length_nm"] for t in long)),
                longest_nm=max((t["length_nm"] for t in table), default=0.0),
                readable=r["n_used"] / len(r["used"]), traced_um=len(r["used"]) * step / 1000)


def resolution_limit(px):
    """Measured detection floor for this pixel size, from gap_floor.json, or None.

    limit = smallest tested erased length L with f(L') >= 0.80 for all tested L' >= L,
    f(L) = fraction of erased windows flagged; None if never reached. See gap_floor_v1.py.
    """
    path = OUT / "gap_floor.json"
    if not path.is_file():
        return None
    for name, d in json.loads(path.read_text()).items():
        if abs(d["px_nm"] - px) < 0.06:
            return dict(d, image=name)
    return None


def limit_text(px):
    """One sentence block stating the floor f(L) >= 0.80, with the intact-membrane flag rate."""
    d = resolution_limit(px)
    if d is None:
        return (f"**Resolution limit: not measured at this pixel size** ({px:.2f} nm). It was "
                "measured only at 3.38 and 5.51 nm per pixel.")
    longest = d["table"][-1]
    if d["limit_run_nm"] is None:
        head = (f"**Resolution limit: not reached.** Even an erased gap of {longest['gap_nm']:.0f} "
                f"nm shows up as a stretch of {RUN_NM} nm or longer only "
                f"{100 * longest['run_after']:.0f}% of the time.")
    else:
        at = next(t for t in d["table"] if t["gap_nm"] == d["limit_run_nm"])
        head = (f"**Resolution limit: about {d['limit_run_nm']:.0f} nm.** An erased gap must be "
                f"this long to show up as a stretch of {RUN_NM} nm or longer at least 80% of the "
                f"time ({100 * at['run_after']:.0f}% measured; intact membrane of the same length: "
                f"{100 * at['run_before']:.0f}%).")
    any_nm = d["limit_any_nm"]
    tail = ""
    if any_nm:
        at = next(t for t in d["table"] if t["gap_nm"] == any_nm)
        tail = (f" Counting *any* refused place instead, {any_nm:.0f} nm gaps are flagged "
                f"{100 * at['any_after']:.0f}% of the time, but so is {100 * at['any_before']:.0f}% "
                "of intact membrane of that length, so that is not detection.")
    return head + tail + f" *(Gaps erased on {d['image']}; results/prototypes/)*"


def continuity_figure(r, c=None, ax=None):
    """One bar per traced line: grey where u_i = 1, magenta where u_i = 0 (dark magenta for runs
    with |B| Δ >= 100 nm). x = position along the line in µm = pos_i - pos of the line's start."""
    c = c or continuity(r)
    lines = np.unique(r["line"])
    fig = None
    if ax is None:
        fig = Figure(figsize=(11, 0.9 + 0.4 * len(lines)), layout="constrained")
        ax = fig.add_subplot()
    step = r["step_nm"] / 1000
    for row, li in enumerate(lines):
        at = np.flatnonzero(r["line"] == li)
        x0 = r["pos_um"][at[0]] - step / 2
        for i in at[r["used"][at]]:
            ax.broken_barh([(r["pos_um"][i] - step / 2 - x0, step)], (row - 0.35, 0.7),
                           color="#b9b8b2", lw=0)
        for t in c["runs"]:
            if t["line"] - 1 == li:
                ax.broken_barh([(t["start_um"] - x0, t["length_nm"] / 1000)], (row - 0.35, 0.7),
                               color="#8b006f" if t["length_nm"] >= RUN_NM else MAGENTA, lw=0)
    ax.set_yticks(range(len(lines)), [f"line {li + 1}" for li in lines])
    ax.set_ylim(len(lines) - 0.4, -0.6)
    ax.set_xlabel("position along the line (µm)")
    ax.set_title("grey: readable · magenta: unreadable · dark magenta: unreadable for 100 nm or more",
                 loc="left", fontsize=9)
    logic._plain(ax)
    return fig


# ------------------------------------------------------------ 3. two irregularity maps
def unusual(r):
    """Positions whose SEPARATION is far from this traced line's own distribution.

    low_i  = [u_i = 1 and s_i < P5]     high_i = [u_i = 1 and s_i > P95]
    P5, P95 = 5th and 95th percentile of {s_j : j in U} on this image.
    By construction about 10% of readable positions are flagged on ANY image.
    """
    s = r["sep_nm"]
    p5, p95 = np.percentile(s[r["used"]], [5, 95])
    return dict(p5=float(p5), p95=float(p95), low=r["used"] & (s < p5), high=r["used"] & (s > p95))


def segments(r, flags):
    """One short segment per flagged position, along the line, of length Δ:
    [x_i - (Δ / 2p) t_i ,  x_i + (Δ / 2p) t_i],  t_i = the normal turned by 90 degrees."""
    half = r["step_nm"] / 2 / r["px_nm"]
    t = np.c_[-r["normal_xy"][:, 1], r["normal_xy"][:, 0]]
    return [np.round([r["xy"][i] - half * t[i], r["xy"][i] + half * t[i]], 1).tolist()
            for i in np.flatnonzero(flags)]


def map_groups(r, lines, show_unreadable, show_unusual):
    """Layers for the picture: the traced line (thin), then (a) {i : u_i = 0} in magenta and
    (b) {i : low_i or high_i} in amber. The two sets are disjoint and are never summed."""
    groups = [dict(colour=GREY, width=1.5, lines=[np.round(l, 1).tolist() for l in lines])]
    if show_unreadable:
        groups.append(dict(colour=MAGENTA, width=8, lines=segments(r, r["rejected"])))
    if show_unusual:
        u = unusual(r)
        groups.append(dict(colour=AMBER, width=8, lines=segments(r, u["low"] | u["high"])))
    return groups


def map_picture(img, r, lines, size=1400):
    """The same two maps burned into the image (static copy of map_groups)."""
    pic = Image.fromarray(logic.to_8bit(img)).convert("RGB")
    k = size / max(pic.size)
    pic = pic.resize((int(pic.width * k), int(pic.height * k)), Image.BILINEAR)
    draw = ImageDraw.Draw(pic)
    for g in map_groups(r, lines, True, True):
        for seg in g["lines"]:
            draw.line([(x * k, y * k) for x, y in seg], fill=g["colour"],
                      width=max(1, int(g["width"] * 0.9)))
    return pic


def values_figure(r):
    """s_i against position, with P5 and P95 as lines; amber = outside them, magenta crosses at
    the bottom = unreadable (no value)."""
    u = unusual(r)
    fig = Figure(figsize=(11, 3), layout="constrained")
    ax = fig.add_subplot()
    pos, inside = r["pos_um"], r["used"] & ~u["low"] & ~u["high"]
    ax.plot(pos[inside], r["sep_nm"][inside], ".", ms=4, color="#77766f", label="inside 5th-95th")
    out = u["low"] | u["high"]
    ax.plot(pos[out], r["sep_nm"][out], "o", ms=4, color=AMBER, label="unusual value")
    ax.plot(pos[~r["used"]], np.full((~r["used"]).sum(), 10.0), "x", ms=4, color=MAGENTA,
            label="unreadable")
    for v in (u["p5"], u["p95"]):
        ax.axhline(v, color=logic.INK, lw=0.8, ls="--")
    ax.set_xlabel("position along the traced lines (µm)")
    ax.set_ylabel("SEPARATION (nm)")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    logic._plain(ax)
    return fig


# ------------------------------------------------------------ 5. thicker and thinner stretches
WIDTH_WINDOW_NM, WIDTH_BAND = 300.0, 0.25
THINNER, THICKER, UNSURE = "#2a8cff", "#ff3b30", "#6b6b6b"


def local_width(r, window_nm=WIDTH_WINDOW_NM):
    """Width around each position, robust to single wrong readings:

    w_i = median{ s_j : u_j = 1, line_j = line_i, |pos_j - pos_i| <= W/2 },
    defined only if the set has at least half of the W/Δ positions of a full window (else NaN).
    """
    pos, line, used = r["pos_um"] * 1000, r["line"], r["used"]
    need = max(int(window_nm / r["step_nm"] / 2), 1)
    w = np.full(len(used), np.nan)
    for li in np.unique(line):
        at = np.flatnonzero(line == li)
        for i in at:
            near = at[(np.abs(pos[at] - pos[i]) <= window_nm / 2) & used[at]]
            if len(near) >= need:
                w[i] = np.median(r["sep_nm"][near])
    return w


def width_flags(r, w=None):
    """thick_i = [w_i > (1 + b) M],  thin_i = [w_i < (1 - b) M],  b = 0.25,
    M = median of s over all readable positions of the traced lines.  NaN w is neither."""
    w = local_width(r) if w is None else w
    ref = r["median_sep_nm"]
    with np.errstate(invalid="ignore"):
        return dict(w=w, ref=ref, thick=w > (1 + WIDTH_BAND) * ref,
                    thin=w < (1 - WIDTH_BAND) * ref, unsure=np.isnan(w))


def width_groups(r, lines):
    """Layers for the picture: the traced line, then grey where w is undefined, blue where thin,
    red where thick (segments() of the flagged positions)."""
    f = width_flags(r)
    groups = [dict(colour=GREY, width=2.5, lines=[np.round(l, 1).tolist() for l in lines])]
    for key, colour in (("unsure", UNSURE), ("thin", THINNER), ("thick", THICKER)):
        groups.append(dict(colour=colour, width=9 if key != "unsure" else 5,
                           lines=segments(r, f[key])))
    return groups


def width_figure(r):
    """w_i against position, one dot per position; dashed: M; shaded: M (1 +/- 0.25)."""
    f = width_flags(r)
    fig = Figure(figsize=(11, 3), layout="constrained")
    ax = fig.add_subplot()
    pos, ref = r["pos_um"], f["ref"]
    ax.axhspan((1 - WIDTH_BAND) * ref, (1 + WIDTH_BAND) * ref, color="#0b0b0b", alpha=0.07, lw=0)
    ax.axhline(ref, color=logic.INK, lw=0.8, ls="--")
    plain = ~(f["thick"] | f["thin"] | f["unsure"])
    for mask, colour, label in ((plain, "#77766f", "typical"), (f["thick"], THICKER, "thicker"),
                                (f["thin"], THINNER, "thinner")):
        ax.plot(pos[mask], f["w"][mask], ".", ms=4, color=colour, label=label)
    ax.set_ylim(0, None)
    ax.set_xlabel("position along the traced lines (µm)")
    ax.set_ylabel(f"width over {WIDTH_WINDOW_NM:.0f} nm (nm)")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    logic._plain(ax)
    return fig


# ------------------------------------------------------------ 4. fingerprint
def three_means(s):
    """median = middle value of sorted {s_i};
    arithmetic A = (1/n) Σ s_i ;   harmonic H = n / Σ (1/s_i),   over i in U (n = |U|)."""
    s = np.asarray(s, float)
    return dict(median=float(np.median(s)), arithmetic=float(s.mean()),
                harmonic=float(len(s) / (1 / s).sum()))


def correlation_length(r):
    """Distance along the line beyond which values are no longer related.

    r(k) = mean over pairs (i, i+k), both in U and on one line, of (s_i - m)(s_{i+k} - m) / v,
           m = mean and v = variance of {s_j : j in U};
    ℓ = Δ · min{k >= 1 : r(k) < 1/e}.     Returns (ℓ in nm or NaN, [r(0), r(1), ...]).
    Same definition as means_and_modes_v1.corr_length.
    """
    s = r["sep_nm"]
    good = s[r["used"]]
    m, v = good.mean(), good.var()
    grids = [np.where(r["used"][r["line"] == li], s[r["line"] == li] - m, np.nan)
             for li in np.unique(r["line"])]
    curve = [1.0]
    for k in range(1, 400):
        prod = [g[k:] * g[:-k] for g in grids if len(g) > k]
        prod = np.concatenate(prod) if prod else np.array([])
        prod = prod[np.isfinite(prod)]
        if not len(prod):
            break
        curve.append(float(prod.mean() / v))
        if curve[-1] < 1 / np.e:
            return k * r["step_nm"], curve
    return float("nan"), curve


def asymmetry(img, r):
    """Difference between the two dark lines; L = the side of the line that is brighter at most
    positions, R = the other side.

    depth: median over i in U of (D_L,i - D_R,i) / σ_i ,  D = depth of the fitted dip,
           σ_i = local noise (separation.point_noise), so the unit is "noise levels";
    width: median over i in U of (F_L,i - F_R,i) , F = full width at half depth, nm.
    Positive = the bright-side line is deeper / wider.
    """
    u = r["used"]
    sigma = np.array([sep.point_noise(img, int(y), int(x), r["px_nm"]) for x, y in r["xy"][u]])
    f = r["fit"]
    return dict(depth=float(np.median((f["depth_left"][u] - f["depth_right"][u]) / sigma)),
                width_nm=float(np.median(f["fwhm_left"][u] - f["fwhm_right"][u])))


def width_evidence():
    """The stored results of width_map_test_v1.py (T1 known truth, T2 two tracings, T3 random
    lines), or None; no formula of its own."""
    path = OUT / "width_map_test.json"
    return json.loads(path.read_text()) if path.is_file() else None


def width_verdict(px):
    """Plain sentences from width_evidence(): share of true patches found and of flat places wrongly
    flagged (nearer tested pixel size), the range of r between two tracings, and the share flagged
    on random lines = mean over images of (thick + thin)."""
    ev = width_evidence()
    if ev is None:
        return "**This map has not been tested yet.** Do not rely on it."
    near = min((3.38, 5.51), key=lambda v: abs(v - px))
    t1 = {r["condition"]: r for r in ev["T1"] if r["px_nm"] == near}
    text = []
    std = t1["standard"]
    text.append(f"**On a drawn test picture with known thick and thin patches** the map flagged "
                f"{100 * std['hit']:.0f}% of the patch places correctly and {100 * std['false']:.0f}% "
                "of the flat places by mistake")
    if "faint lines" in t1:
        text.append(f" (faint lines: {100 * t1['faint lines']['hit']:.0f}% and "
                    f"{100 * t1['faint lines']['false']:.0f}%)")
    rs = [r["r"] for r in ev["T2"]]
    rand = np.mean([r["random"][0] + r["random"][1] for r in ev["T3"]])
    real = np.mean([r["doctor"][0] + r["doctor"][1] for r in ev["T3"]])
    text.append(f". **The doctor's line and the automatic line give nearly the same width profile** "
                f"(agreement {min(rs):.2f} to {max(rs):.2f}, where 1 is identical; three lung images "
                f"at 5.51 nm). **But red and blue also appear on random lines with no membrane** "
                f"({100 * rand:.0f}% of places, against {100 * real:.0f}% on the doctor's lines), so "
                "a colour alone is not evidence of a membrane or of disease.")
    return "".join(text)


def fingerprint(img, r):
    """All numbers of the one-page fingerprint, from the ruler alone:
    three_means, |U| / N, continuity, correlation_length, asymmetry, traced length = N Δ."""
    s = r["sep_nm"][r["used"]]
    ell, curve = correlation_length(r)
    q5, q25, q75, q95 = np.percentile(s, [5, 25, 75, 95])
    return dict(three_means(s), n=len(r["used"]), n_used=r["n_used"], q5=float(q5), q25=float(q25),
                q75=float(q75), q95=float(q95), corr_nm=ell, curve=curve,
                asym=asymmetry(img, r), cont=continuity(r))


def pick_line(r, li):
    """The part of a result that belongs to traced line li (all per-position arrays restricted
    to {i : line_i = li}); counts and the median are recomputed over that set."""
    at = r["line"] == li
    out = dict(r, **{k: r[k][at] for k in ("sep_nm", "pos_um", "line", "used", "rejected", "xy",
                                            "t_left_nm", "t_right_nm", "mid_xy", "normal_xy",
                                            "axis_xy")})
    out["fit"] = {k: v[at] for k, v in r["fit"].items()}
    out["reason"] = [x for x, keep in zip(r["reason"], at) if keep]
    out["n_used"], out["n_rejected"] = int(out["used"].sum()), int((~out["used"]).sum())
    out["median_sep_nm"] = float(np.median(out["sep_nm"][out["used"]])) if out["n_used"] else np.nan
    return out


def fingerprint_figure(img, r, title, line_from, source):
    """One A4 page showing fingerprint(img, r): the line on the image, the three means with
    their formulas, the histogram of s_i, the autocorrelation r(k), and the continuity bars."""
    f = fingerprint(img, r)
    c, px = f["cont"], r["px_nm"]
    fig = Figure(figsize=(8.27, 11.69))
    fig.text(0.06, 0.975, "Membrane fingerprint", fontsize=17, fontweight="bold", va="top")
    fig.text(0.06, 0.948, f"{title}\nLine: {line_from}\nPixel size {px:.4f} nm ({source}). "
             f"{logic.APP_VERSION}, {r['version']}. Research use only, not a diagnosis.",
             fontsize=8, va="top", linespacing=1.5)

    a = fig.add_axes([0.06, 0.63, 0.40, 0.245])
    a.imshow(logic.to_8bit(img), cmap="gray")
    for li in np.unique(r["line"]):
        xy = r["xy"][r["line"] == li]
        a.plot(xy[:, 0], xy[:, 1], color="#ffd400", lw=1.4)
        a.text(*xy[0], str(li + 1), color="#ffd400", fontsize=8, fontweight="bold")
    _bar_on_axes(a, img.shape, px)
    a.set_axis_off()
    a.set_title("Where it was measured", fontsize=10, loc="left")

    def row(y, text, size=9.5, **kw):
        fig.text(0.50, y, text, fontsize=size, va="top", **kw)

    row(0.900, "SEPARATION, three kinds of average", 10, fontweight="bold")
    row(0.876, f"median  {f['median']:.1f} nm")
    row(0.860, r"middle value of the sorted $s_i$", 8, color="#55544e")
    row(0.840, f"arithmetic mean  {f['arithmetic']:.1f} nm")
    row(0.824, r"$A = \frac{1}{n}\,\sum s_i$", 10, color="#55544e")
    row(0.801, f"harmonic mean  {f['harmonic']:.1f} nm")
    row(0.785, r"$H = n\,/\,\sum (1/s_i)$  (pulled down by a few small values)", 8.5,
        color="#55544e")
    row(0.757, "How much was read", 10, fontweight="bold")
    row(0.737, f"traced length  {c['traced_um']:.2f} µm  ({f['n']} places, every "
               f"{r['step_nm']:.0f} nm)")
    row(0.720, f"readable fraction  {100 * c['readable']:.0f}%  ({f['n_used']} of {f['n']})")
    row(0.703, f"unreadable stretches  {c['n_runs']}; of {RUN_NM} nm or longer  {c['n_long']} "
               f"({c['long_nm']:.0f} nm)")
    row(0.686, f"longest unreadable stretch  {c['longest_nm']:.0f} nm")
    lim = resolution_limit(px)
    floor = ("detection floor: not measured at this pixel size" if lim is None else
             "detection floor: a real gap is not reliably seen at any tested length"
             if lim["limit_run_nm"] is None else
             f"detection floor: gaps under about {lim['limit_run_nm']:.0f} nm are not reliably seen")
    row(0.669, floor, 8.5, color="#8b006f")
    if line_from.startswith(("automatic", "proposed")) and abs(px - 5.51) >= 0.06:
        row(0.650, "automatic line NOT validated at this pixel size", 8.5, color="#a63b0c")

    h = fig.add_axes([0.10, 0.43, 0.50, 0.17])
    s = r["sep_nm"][r["used"]]
    h.hist(s, bins=np.arange(0, s.max() + 2 * logic.BIN_NM, logic.BIN_NM), color=logic.BLUE,
           edgecolor="white", lw=0.6)
    for v, ls, label in ((f["median"], "-", "median"), (f["arithmetic"], "--", "arithmetic"),
                         (f["harmonic"], ":", "harmonic")):
        h.axvline(v, color=logic.INK, lw=1.5, ls=ls, label=label)
    h.set_xlim(0, max(310, s.max() + 20))
    h.set_title(f"Distribution: 5th-95th percentile {f['q5']:.0f} to {f['q95']:.0f} nm, middle "
                f"half {f['q25']:.0f} to {f['q75']:.0f} nm", fontsize=9, loc="left")
    h.set_xlabel("SEPARATION (nm)", fontsize=8)
    h.set_ylabel("places", fontsize=8)
    h.legend(frameon=False, fontsize=7)

    k = fig.add_axes([0.70, 0.43, 0.25, 0.17])
    lags = np.arange(len(f["curve"])) * r["step_nm"]
    k.plot(lags, f["curve"], "o-", color=logic.BLUE, ms=3)
    k.axhline(1 / np.e, color="#8a8984", lw=1, ls="--")
    k.set_title("Autocorrelation r(k)", fontsize=9, loc="left")
    k.set_xlabel("distance along the line (nm)", fontsize=8)
    for ax in (h, k):
        ax.tick_params(labelsize=7)
        logic._plain(ax)

    ell = f["corr_nm"]
    ell_text = ("not reached" if not np.isfinite(ell) else f"{ell:.0f} nm" +
                (" = one step: neighbouring places are already unrelated at this spacing "
                 "(random lines do the same)" if ell <= r["step_nm"] else ""))
    fig.text(0.06, 0.388, textwrap.fill(f"Correlation length (first distance with r < 1/e): "
             f"{ell_text}.", 112), fontsize=8.5, va="top", linespacing=1.4)
    asym = f["asym"]
    fig.text(0.06, 0.357, f"Asymmetry of the two dark lines (bright side minus other side, "
             f"medians): depth {asym['depth']:+.2f} noise levels, width {asym['width_nm']:+.1f} nm.",
             fontsize=8.5)

    n_lines = len(np.unique(r["line"]))
    height = min(0.025 * n_lines, 0.17)
    bars = fig.add_axes([0.10, 0.31 - height, 0.85, height])
    continuity_figure(r, c, bars)
    bars.tick_params(labelsize=7)
    bars.xaxis.label.set_size(8)
    bars.title.set_size(8)

    fig.text(0.06, 0.085,
             "Computed by the ruler alone: no training, no labels, so the same page can be made for "
             "any traced membrane.\nSEPARATION = distance between the two dark lines; not proven to "
             "be membrane thickness, not corrected for oblique cutting.\nA readable place is not "
             "proof of a membrane (the rule reads 60-67% of erased places); an unreadable place is "
             "not proof of a gap.\nThe number depends on which stretch was traced: no length up to "
             "8 µm gave a median stable to 5 nm (lung, five images).\nThe detection floor was "
             "measured on lung only; on another organ or microscope it must be measured again.",
             fontsize=7.5, va="top", linespacing=1.6)
    return fig


def mask_png(mask):
    """Binary mask -> PNG, pixel = 255 where the mask is true, 0 elsewhere; native resolution."""
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buf, "PNG")
    return buf.getvalue()


# ------------------------------------------------------------ 6. one-dark-band membranes
EDGE_COLOUR = "#00e5ff"


def band_edges(r, b):
    """Image positions of the two band edges at every accepted position:

    E_L,i = x_i + (e_L,i / p) a_i ,   E_R,i = x_i + (e_R,i / p) a_i .
    """
    u = b["used"]
    return [r["xy"][u] + (b[k][u] / r["px_nm"])[:, None] * r["axis_xy"][u] for k in ("left", "right")]


def band_groups(r, b, lines):
    """Layers for the picture: the measured line, then one short segment along the membrane at
    every accepted edge point E_L, E_R (length = the step between positions)."""
    half = r["step_nm"] / 2 / r["px_nm"]
    t = np.c_[-r["normal_xy"][:, 1], r["normal_xy"][:, 0]][b["used"]]
    marks = [np.round([p - half * v, p + half * v], 1).tolist()
             for edge in band_edges(r, b) for p, v in zip(edge, t)]
    return [dict(colour=AMBER, width=1.5, lines=[np.round(l, 1).tolist() for l in lines]),
            dict(colour=EDGE_COLOUR, width=3, lines=marks)]


def band_profile_axes(ax, r, b):
    """Mean over all positions of the profile across the line, Y(x) = (1/N) Σ_i y_i(x), with the
    median left and right edge."""
    ax.plot(r["x_nm"], r["strip"].mean(axis=1), color=logic.BLUE, lw=2)
    for k, label in (("left", "typical edges of the band"), ("right", None)):
        ax.axvline(float(np.median(b[k][b["used"]])), color="#0097a7", lw=2, ls="--", label=label)
    ax.set_xlabel("distance across the membrane (nm); 0 = the measured line")
    ax.set_ylabel("brightness (low = dark)")
    ax.legend(frameon=False, fontsize=8)
    logic._plain(ax)


def band_figure(r, b):
    """band_profile_axes on its own figure; see there for the formula."""
    fig = Figure(figsize=(11, 3), layout="constrained")
    band_profile_axes(fig.add_subplot(), r, b)
    return fig


def band_page(img, r, b, title, line_from, source):
    """One A4 page for a one-band membrane: three_means of w_i (median, A = Σw/n,
    H = n / Σ(1/w)), histogram of w_i, mean profile, readable share = |U| / N, traced length N Δ.
    No correlation length, asymmetry or continuity: each w_i already covers 300 nm."""
    w = b["width"][b["used"]]
    m, px = three_means(w), r["px_nm"]
    fig = Figure(figsize=(8.27, 11.69))
    fig.text(0.06, 0.975, "Membrane fingerprint: one-dark-band membrane", fontsize=15,
             fontweight="bold", va="top")
    fig.text(0.06, 0.948, f"{title}\nLine: {line_from}\nPixel size {px:.4f} nm ({source}). "
             f"{logic.APP_VERSION}. EXPERIMENTAL: not checked by any expert; research use only.",
             fontsize=8, va="top", linespacing=1.5)
    a = fig.add_axes([0.06, 0.60, 0.50, 0.29])
    a.imshow(logic.to_8bit(img), cmap="gray")
    for li in np.unique(r["line"]):
        xy = r["xy"][r["line"] == li]
        a.plot(xy[:, 0], xy[:, 1], color="#ffd400", lw=1.4)
    _bar_on_axes(a, img.shape, px)
    a.set_axis_off()
    a.set_title("Where it was measured", fontsize=10, loc="left")
    text = [("Width of the dark band", 10, "bold"), (f"median  {m['median']:.0f} nm", 9.5, "normal"),
            (f"arithmetic mean  {m['arithmetic']:.0f} nm", 9.5, "normal"),
            (r"$A = \frac{1}{n}\,\sum w_i$", 10, "normal"),
            (f"harmonic mean  {m['harmonic']:.0f} nm", 9.5, "normal"),
            (r"$H = n\,/\,\sum (1/w_i)$", 10, "normal"),
            (f"middle half  {np.percentile(w, 25):.0f} to {np.percentile(w, 75):.0f} nm", 9.5, "normal"),
            (f"traced length  {len(b['used']) * r['step_nm'] / 1000:.1f} µm", 9.5, "normal"),
            (f"readable  {100 * b['used'].mean():.0f}% of places", 9.5, "normal")]
    for i, (s, size, weight) in enumerate(text):
        fig.text(0.62, 0.885 - 0.027 * i, s, fontsize=size, fontweight=weight, va="top")
    h = fig.add_axes([0.10, 0.39, 0.82, 0.16])
    h.hist(w, bins=np.arange(0, w.max() + 2 * logic.BIN_NM, logic.BIN_NM), color=logic.BLUE,
           edgecolor="white", lw=0.6)
    h.axvline(m["median"], color=logic.INK, lw=1.5)
    h.set_title("How the width is spread (black: median)", fontsize=9, loc="left")
    h.set_xlabel("width of the dark band (nm)", fontsize=8)
    h.set_ylabel("places", fontsize=8)
    logic._plain(h)
    k = fig.add_axes([0.10, 0.17, 0.82, 0.16])
    k.set_title("Average brightness across the membrane", fontsize=9, loc="left")
    band_profile_axes(k, r, b)
    for ax in (h, k):
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    fig.text(0.06, 0.11,
             "This is the dark band only, not the whole membrane as pathologists measure it "
             "(from one cell to the other).\nEach value is read from 300 nm of membrane, so sharp "
             "local changes are averaged away.\nTested on drawn pictures with known width (median "
             "error 1-4 nm) and on one mouse kidney image; no expert truth.\nA place without a value "
             "is not proof of a gap, and a value is not proof of a membrane.",
             fontsize=8, va="top", linespacing=1.6)
    return fig


def figure_bytes(fig, kind="png"):
    """A matplotlib figure -> file bytes (png at 200 dots per inch, or pdf); no formula."""
    buf = io.BytesIO()
    fig.savefig(buf, format=kind, dpi=200)
    return buf.getvalue()
