"""E21 (post hoc, descriptive): the carbide fraction counted two ways. CPU only, labels and slow BSE images.

    .venv/Scripts/python.exe -I scripts/e21_count_both_ways.py

Choices fixed before any number: logs/e21_choices_before_run.md (notes after the run are appended there).
(a) Dark band at the carbide edge, the six Detail fields: the fraction with every band pixel counted as
    carbide and with none of them; the range is the band area. Overviews: not resolved (pixel too coarse).
(b) Light shell, the two Q980_9h_AC Overviews: the fraction with the light-tone carbide (official label) and
    without it; the range is the light-tone area inside the label. Other fields: not applicable.
Next to them: the starter-only models' fast and slow BSE errors, read from results/e1_seeds012/roi_results.csv
(not recomputed). No model is run, nothing is tuned on model errors, data/e19 is never opened, src/ours is
not imported.
Writes results/e21_count_both_ways/{rows.csv, summary.md, figure_e21.png} and overlays/<field>.png
(full-resolution check images: plain slow BSE | band or light tone coloured).
"""

from __future__ import annotations

import datetime as dt
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "e21_count_both_ways"
ALIGN_CSV = ROOT / "results" / "data_checks" / "label_alignment.csv"
ERRORS_CSV = ROOT / "results" / "e1_seeds012" / "roi_results.csv"
E16_TABLES = ROOT / "results" / "e16_shells" / "tables.md"

PIXEL_NM = {"Detail": 19.2, "Overview": 104.2}
SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
KINDS = (("Detail", "Nital"), ("Detail", "Vilella"), ("Overview", "Nital"), ("Overview", "Vilella"))
FIELDS = tuple(f"{s}_{k}_{e}" for s in SPECIMENS for k, e in KINDS)
SHELL_FIELDS = ("Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella")
FIGURE_FIELDS = ("AsCast_Detail_Nital", "Q980_9h_AC_Detail_Vilella", "Q980_9h_AC_Overview_Nital")
FIGURE_WHAT = {  # what is what in each figure crop, in plain words (from looking at the images)
    "AsCast_Detail_Nital": ("As-cast iron, Detail field, Nital etch",
                            "smooth grey = carbide; bright etched = metal matrix"),
    "Q980_9h_AC_Detail_Vilella": ("Heat-treated 9 h, Detail field, Vilella etch",
                                  "dark grey (top right) = carbide; speckled = metal matrix"),
    "Q980_9h_AC_Overview_Nital": ("Heat-treated 9 h, Overview field, Nital etch",
                                  "grey patches = carbide; light background = metal matrix"),
}
SEEDS = (0, 1, 2)

# (a) dark band, fixed in logs/e21_choices_before_run.md
BAND = {
    "sigma_px": 1.0,        # Gaussian smoothing of the slow BSE
    "far_px": 52,           # reference regions: farther than 1.0 um from the label edge
    "min_far_px": 2000,     # fewer reference pixels: band not measurable
    "k": 3.0,               # T = min(C - k sC, M - k sM)
    "width_px": 26,         # window: within W + o of the label edge (W = 0.50 um)
    "pore_diam_px": 52,     # dark regions thicker than 1.0 um are pores or pits, not a band
    "min_comp_px": 10,      # smallest kept component
    "edge_extra_px": 2,     # component must touch the edge zone (within o + 2 px of the label edge)
    "resolve_factor": 3.0,  # resolved: band >= 3 x expected false band ...
    "resolve_width_px": 3.0,  # ... and mean width >= 3 px
}
SENS_K = (2.0, 5.0)
# (b) light shell
SHELL = {
    "sigma_px": 2.0,        # as the pilot (cv2.GaussianBlur, sigma 2)
    "erode_px": 9,          # interior = moved label eroded by a 9 x 9 ellipse (as the pilot)
    "n_fit": 20000,         # pixels drawn for the mixture, default_rng(0)
    "min_sep": 2.5,         # resolved if the two tones are at least this far apart
}
PILOT_LIGHT_INTERIOR = {"Q980_9h_AC_Overview_Nital": 3.32, "Q980_9h_AC_Overview_Vilella": 6.15}
ALIGN_W = 768  # central window of the edge correlation (scripts/label_alignment.py)

# The check of the detection by eye, written after looking at overlays/<field>.png at 1:1, 2:1 and 3:1 zoom on
# 16 Dec, 16:38-16:50 EST (also appended to logs/e21_choices_before_run.md). A field listed in DETECTION_FAILS
# gets "detection fails, see note" in the summary instead of a number; its computed numbers stay in rows.csv.
VISUAL_CHECK: dict[str, str] = {
    "AsCast_Detail_Nital": (
        "The magenta follows the black band along every carbide edge. The official label edge runs mostly along the "
        "band's matrix side, on edges of every direction, so the label already counts most of the band (10.0 of 13.4 "
        "points); around some small matrix islands it runs through the middle of the band. "
        "That also suggests the measured 21 px offset is largely the band's second edge, not a real shift. Too "
        "generous in places: the soft dark-grey flank on the carbide side of the black band (about 5 to 10 px), a few "
        "broad dark-grey patches beside small matrix islands (up to about 40 px wide), and small dark etch marks in "
        "the matrix that touch the band. The black core alone is 10.1 points (post-run diagnostic), so the band "
        "is about 10 to 13 points depending on how its soft edge is drawn."),
    "AsCast_Detail_Vilella": (
        "The magenta follows the black band along every carbide edge; the official label edge runs through the "
        "middle of it (5.3 points inside, 3.6 outside). Too generous: black etch pits in the matrix that touch the "
        "band are counted with it (blobs on the matrix side). Far from edges the same pits give the 1.35-point noise "
        "floor, which bounds their share, so the band alone is about 7.5 to 8.9 points."),
    "Q980_0h_WC_Detail_Nital": (
        "Not resolved, and the overlays agree in substance: a thin dark line (2 to 4 px, under 0.1 µm) runs along "
        "parts of the edge, and the detector keeps only scattered specks of it (0.42 points). Even a 4 px line along "
        "the whole edge (about 4200 px long) would be 1.6 points. Two round dark spots of about 2 µm (contamination "
        "or pits) are correctly removed as pores."),
    "Q980_9h_AC_Detail_Nital": (
        "Not resolved, and the overlays agree: no continuous band; the detector keeps a few dark pits at the carbide "
        "edge and short pieces of a faint line (0.37 points). The round dark spot inside the carbide (about 2.5 µm) "
        "is correctly removed as a pore. The label edge sits up to about 10 px into the matrix in places (the "
        "measured offset)."),
    "Q980_9h_AC_Detail_Vilella": (
        "A real thin black band runs along the large carbide's edge on the matrix side, outside the official label "
        "(0.54 of 0.64 points outside), so here the label does not count it. The detector takes its darkest part "
        "and a little dark matrix next to it; where the band widens into a dark wedge, only part of the wedge is "
        "taken. The threshold here is set by the mottled matrix (spread 43 grey), and the number moves from 0 to 1.4 "
        "points for k = 5 to 2: read it as under about 1.5 points."),
    "Q980_9h_AC_Overview_Nital": (
        "The orange follows the visible light shells (lighter grey between a dark core and a thin dark outline), "
        "including ring-shaped shells around round dark cores; carbides without a shell stay grey. Moving the label "
        "by the measured offset (5 px) lines the orange up with the visible rings. Errors: in places the label edge "
        "stops inside the visible shell, so part of the shell lies outside the label and is not counted (the range "
        "is then a lower limit for the whole shell); a few 1 to 3 px orange specks on edges of carbides without a "
        "shell; black pores inside carbides count as dark carbide."),
    "Q980_9h_AC_Overview_Vilella": (
        "As in the Nital field, the orange follows the thick light shells well. Errors: thin orange strips (1 to 3 "
        "px) along some edges of carbides without a visible shell, where a narrow lighter rim or edge mixing passes "
        "the cut; small in area. The cut at two thirds lowers the range to 6.8 points, so the boundary between "
        "shell and core is the least certain part here."),
}
DETECTION_FAILS: dict[str, str] = {
    "Q980_0h_WC_Detail_Vilella": (
        "The fixed threshold cannot work here: the etched matrix is so mottled (robust spread 59 grey) that 3 "
        "spreads below its median is below black (T = -24), so no pixel can qualify, and 'no band above noise' "
        "would be wrong. The overlays show a real thin dark band (about 4 px, 0.08 µm) along much of the edge. At "
        "k = 2 (threshold 35) the detector finds it along 91 % of the edge, 1.7 points, but that equals the pit "
        "noise floor at k = 2 (1.4 points), so there is no trustworthy number. A 4 px band along the whole edge "
        "(about 4200 px) would be 1.6 points."),
}


# ------------------------------------------------------------------ helpers


def kind_of(field: str) -> str:
    return "Detail" if "_Detail_" in field else "Overview"


def robust(v: np.ndarray) -> tuple[float, float]:
    """Median and 1.4826 x median absolute deviation."""
    med = float(np.median(v))
    return med, float(1.4826 * np.median(np.abs(v - med)))


def edge_length_px(label: np.ndarray) -> float:
    """Length of the label edge in pixels: 4-neighbour label / non-label pairs x pi / 4 (unbiased for edges
    of all directions). The crop border is not an edge."""
    lab = np.asarray(label, bool)
    cracks = int((lab[:, 1:] != lab[:, :-1]).sum() + (lab[1:, :] != lab[:-1, :]).sum())
    return cracks * math.pi / 4


def edge_pixels(label: np.ndarray) -> np.ndarray:
    """Label pixels with a 4-neighbour outside the label (the crop border does not count)."""
    lab = np.asarray(label, bool)
    return lab & ~ndi.binary_erosion(lab, structure=ndi.generate_binary_structure(2, 1), border_value=1)


def move(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """out(y, x) = mask(y + dy, x + dx); pixels moved in from outside the crop are False."""
    h, w = mask.shape
    out = np.zeros_like(mask)
    out[max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)] = \
        mask[max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)]
    return out


# ------------------------------------------------------------------ label-to-image offset


def _centre(x: np.ndarray, w: int = ALIGN_W) -> np.ndarray:
    h, ww = x.shape
    t, l = (h - w) // 2, (ww - w) // 2
    return x[t:t + w, l:l + w]


def _edges(x: np.ndarray, w: int = ALIGN_W) -> np.ndarray:
    x = ndi.gaussian_filter(np.asarray(x, float), 2)
    g = _centre(np.hypot(ndi.sobel(x, 0), ndi.sobel(x, 1)), w)
    return (g - g.mean()) / (g.std() + 1e-9)


def edge_offset(label: np.ndarray, img: np.ndarray, w: int = ALIGN_W) -> tuple[int, int, float, float]:
    """The method of scripts/label_alignment.py: peak of the circular correlation of label edges with image
    edges over the central w x w window. Returns (dy, dx, peak, value at zero shift). The peak d means the
    label edge at x + d matches the image edge at x, so move(label, dy, dx) lines the label up with the image."""
    ref, mov = _edges(np.asarray(label, float), w), _edges(img, w)
    cc = np.fft.irfft2(np.fft.rfft2(ref) * np.conj(np.fft.rfft2(mov)), s=ref.shape) / ref.size
    dy, dx = np.unravel_index(np.argmax(cc), cc.shape)
    dy = dy - w if dy > w // 2 else dy
    dx = dx - w if dx > w // 2 else dx
    return int(dy), int(dx), float(cc.max()), float(cc[0, 0])


def zero_shift_corr(label: np.ndarray, img: np.ndarray, w: int = ALIGN_W) -> float:
    return float(np.mean(_edges(np.asarray(label, float), w) * _edges(img, w)))


def offset_size(dy: int, dx: int) -> int:
    return int(math.ceil(math.hypot(dy, dx)))


# ------------------------------------------------------------------ (a) dark band


def detect_band(img: np.ndarray, label: np.ndarray, o: int, k: float | None = None, p: dict = BAND) -> dict:
    """Band pixels of one field (logs/e21_choices_before_run.md, steps 1-12). o = offset size in px."""
    k = p["k"] if k is None else float(k)
    lab = np.asarray(label, bool)
    n = lab.size
    s = ndi.gaussian_filter(np.asarray(img, np.float64), p["sigma_px"])
    d_in = ndi.distance_transform_edt(lab)
    d_out = ndi.distance_transform_edt(~lab)
    far_c = lab & (d_in > p["far_px"])
    far_m = ~lab & (d_out > p["far_px"])
    res = {"k": k, "o": int(o), "measurable": bool(far_c.sum() >= p["min_far_px"] and far_m.sum() >= p["min_far_px"])}
    if not res["measurable"]:
        return res
    c, sc = robust(s[far_c])
    m, sm = robust(s[far_m])
    t = min(c - k * sc, m - k * sm)
    dark = s < t
    d = int(p["pore_diam_px"])
    pore = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))) > 0
    reach = p["width_px"] + o
    window = (lab & (d_in <= reach)) | (~lab & (d_out <= reach))
    cand = dark & ~pore & window
    cc, ncc = ndi.label(cand, structure=np.ones((3, 3), int))
    sizes = np.bincount(cc.ravel(), minlength=ncc + 1)
    zone = (lab & (d_in <= o + p["edge_extra_px"])) | (~lab & (d_out <= o + p["edge_extra_px"]))
    touch = np.zeros(ncc + 1, bool)
    touch[np.unique(cc[zone & cand])] = True
    keep = touch & (sizes >= p["min_comp_px"])
    keep[0] = False
    band = keep[cc]
    far = (far_c | far_m) & ~pore
    false_rate = float(np.mean(s[far] < t)) if far.any() else float("nan")
    false_px = false_rate * float(window.sum())
    length = edge_length_px(lab)
    bpx = int(band.sum())
    width = bpx / length if length > 0 else float("nan")
    edges = edge_pixels(lab)
    if bpx:
        near = ndi.distance_transform_edt(~band) <= o + p["edge_extra_px"]
        coverage = float(near[edges].mean()) if edges.any() else float("nan")
    else:
        coverage = 0.0
    resolved = bool(bpx >= p["resolve_factor"] * false_px and width >= p["resolve_width_px"])
    # Post-run diagnostic (added after the overlays were seen; not a fixed choice): the black core of the band,
    # band pixels darker than half-way between the band's median grey level and the lower reference level.
    if bpx:
        b_med = float(np.median(s[band]))
        t_half = (min(c, m) + b_med) / 2
        core = band & (s < t_half)
    else:
        b_med = t_half = float("nan")
        core = np.zeros_like(band)
    res.update(B=b_med, T_half=t_half, core_pts=100 * int(core.sum()) / n,
               core_in_pts=100 * int((core & lab).sum()) / n)
    res.update(C=c, sC=sc, M=m, sM=sm, T=t, band=band, band_px=bpx, band_pts=100 * bpx / n,
               band_in_pts=100 * int((band & lab).sum()) / n, band_out_pts=100 * int((band & ~lab).sum()) / n,
               pore_pts=100 * int(pore.sum()) / n, window_pts=100 * int(window.sum()) / n,
               false_rate=false_rate, false_pts=100 * false_px / n, edge_len_px=length,
               width_px=width, coverage=coverage, resolved=resolved)
    return res


def band_fractions(official_pct: float, r: dict) -> tuple[float, float, float]:
    """(with band, without band, range) in percent / points."""
    w = official_pct + r["band_out_pts"]
    wo = official_pct - r["band_in_pts"]
    return w, wo, w - wo


# ------------------------------------------------------------------ (b) light shell


def smooth_shell(img: np.ndarray, sigma: float = SHELL["sigma_px"]) -> np.ndarray:
    return cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), sigma)


def fit_two_tones(values: np.ndarray, n_fit: int = SHELL["n_fit"]) -> dict:
    """2-component Gaussian mixture as the pilot: means m0 < m1, sds s0, s1, cut t, separation."""
    from sklearn.mixture import GaussianMixture

    v = np.asarray(values, np.float64).ravel()
    smp = np.random.default_rng(0).choice(v, min(n_fit, v.size), replace=False)[:, None]
    g = GaussianMixture(2, random_state=0).fit(smp)
    order = np.argsort(g.means_[:, 0])
    m = g.means_[order, 0]
    sd = np.sqrt(g.covariances_[order, 0, 0])
    t = float((m[0] * sd[1] + m[1] * sd[0]) / sd.sum())
    sep = float((m[1] - m[0]) / np.sqrt((sd ** 2).mean()))
    return {"m0": float(m[0]), "m1": float(m[1]), "s0": float(sd[0]), "s1": float(sd[1]),
            "w1": float(g.weights_[order][1]), "t": t, "sep": sep}


class ToneMap:
    """Tone of every carbide pixel of a (moved) label A: interior pixels by their own grey level; rim pixels
    by the nearest interior pixel of the same 8-connected component; components with no interior pixel by
    their median grey level. The nearest-interior lookup does not depend on the cut, so it is built once."""

    def __init__(self, s2: np.ndarray, a: np.ndarray, erode_px: int = SHELL["erode_px"]):
        self.s2 = np.asarray(s2, np.float32)
        self.a = np.asarray(a, bool)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px))
        self.interior = (cv2.erode(self.a.astype(np.uint8), se) > 0) & self.a
        self.comp, self.ncomp = ndi.label(self.a, structure=np.ones((3, 3), int))
        h, w = self.a.shape
        src = np.full(self.a.shape, -1, np.int64)  # flat index of the pixel whose grey level sets the tone
        self.no_interior: list[tuple[np.ndarray, float]] = []  # (pixel mask in full frame, median grey)
        for j, bb in enumerate(ndi.find_objects(self.comp), start=1):
            if bb is None:
                continue
            sub = self.comp[bb] == j
            inn = sub & self.interior[bb]
            if inn.any():
                _, (iy, ix) = ndi.distance_transform_edt(~inn, return_indices=True)
                gy, gx = iy + bb[0].start, ix + bb[1].start
                flat = gy * w + gx
                src[bb][sub] = flat[sub]
            else:
                full = np.zeros(self.a.shape, bool)
                full[bb][sub] = True
                self.no_interior.append((full, float(np.median(self.s2[bb][sub]))))
        self.src = src

    def light(self, t: float) -> np.ndarray:
        lt = np.zeros(self.a.shape, bool)
        has = self.src >= 0
        lt[has] = self.s2.ravel()[self.src[has]] > t
        for full, med in self.no_interior:
            if med > t:
                lt |= full
        return lt

    def split(self, lt: np.ndarray) -> tuple[int, int]:
        """(light pixels in components that also have dark pixels, light pixels in all-light components)."""
        n_light = np.bincount(self.comp[lt], minlength=self.ncomp + 1)
        n_all = np.bincount(self.comp[self.a], minlength=self.ncomp + 1)
        on_core = (n_light > 0) & (n_light < n_all)
        alone = (n_light > 0) & (n_light == n_all)
        return int(n_light[on_core].sum()), int(n_light[alone].sum())


def shell_tones(img: np.ndarray, label: np.ndarray, dy: int, dx: int, p: dict = SHELL) -> dict:
    """Light-tone area inside the moved label at the main cut and the two sensitivity cuts."""
    lab = np.asarray(label, bool)
    n = lab.size
    s2 = smooth_shell(img, p["sigma_px"])
    a = move(lab, dy, dx)
    tm = ToneMap(s2, a, p["erode_px"])
    fit = fit_two_tones(s2[tm.interior], p["n_fit"])
    cuts = {"main": fit["t"], "third": fit["m0"] + (fit["m1"] - fit["m0"]) / 3,
            "two_thirds": fit["m0"] + 2 * (fit["m1"] - fit["m0"]) / 3}
    res = {"fit": fit, "resolved": bool(fit["sep"] >= p["min_sep"]), "dy": dy, "dx": dx}
    for name, t in cuts.items():
        lt = tm.light(t)
        on_core, alone = tm.split(lt)
        res[name] = {"t": t, "light_pts": 100 * int(lt.sum()) / n, "on_core_pts": 100 * on_core / n,
                     "alone_pts": 100 * alone / n}
        if name == "main":
            res["light"] = lt
            res["moved_label"] = a
    return res


def pilot_recipe(img: np.ndarray, label: np.ndarray) -> dict:
    """The pilot's shell.py as written (unmoved label): light share of the eroded interior and of the label."""
    a = smooth_shell(img, 2.0)
    lab = np.asarray(label, bool)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inn = cv2.erode(lab.astype(np.uint8), se) > 0
    fit = fit_two_tones(a[inn])
    light = lab & (a > fit["t"])
    return {"light_interior_pts": 100 * float((light & inn).mean()), "light_label_pts": 100 * float(light.mean()),
            "sep": fit["sep"]}


# ------------------------------------------------------------------ model errors (read, not recomputed)


def starter_errors(path: Path = ERRORS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df.view.isin(["bse_low", "bse_high"]) & df.seed.isin(SEEDS)]
    g = df.groupby(["roi", "view"]).signed_error_pp
    if not (g.count() == len(SEEDS)).all():
        raise SystemExit("expected three seeds per field and view in " + str(path))
    out = g.mean().unstack("view").rename(columns={"bse_low": "fast_err_pp", "bse_high": "slow_err_pp"})
    return out


def check_errors_against_e16(err: pd.DataFrame, path: Path = E16_TABLES) -> int:
    """Compare with the starter-only numbers printed in results/e16_shells/tables.md (sections 1, 4, 5)."""
    text = path.read_text(encoding="utf-8")
    sec = {m.group(1): m.start() for m in re.finditer(r"^## (\d)\.", text, re.M)}

    def section(i):
        a = sec[str(i)]
        b = min([v for v in sec.values() if v > a] + [len(text)])
        return text[a:b]

    checked = 0
    for line in section(1).splitlines():  # fast BSE per field
        m = re.match(r"\| (\S+) \| ([+-]\d+\.\d+) / ", line)
        if m and m.group(1) in err.index:
            assert abs(err.loc[m.group(1), "fast_err_pp"] - float(m.group(2))) < 0.006, line
            checked += 1
    for line in section(5).splitlines():  # fast and slow, AsCast and Q980_0h_WC
        m = re.match(r"\| (\S+) \| ([+-]\d+\.\d+) / \S+ / \S+ \| ([+-]\d+\.\d+) / ", line)
        if m and m.group(1) in err.index:
            assert abs(err.loc[m.group(1), "slow_err_pp"] - float(m.group(3))) < 0.006, line
            checked += 1
    for line in section(4).splitlines():  # slow, the two Q980_9h_AC Overviews
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 6 and cells[0] in err.index:
            assert abs(err.loc[cells[0], "slow_err_pp"] - float(cells[5].split(" / ")[0])) < 0.006, line
            checked += 1
    return checked


# ------------------------------------------------------------------ pictures


BAND_RGB = (230, 40, 160)    # magenta
SHELL_RGB = (255, 140, 0)    # orange
OUTLINE_RGB = (255, 230, 0)  # yellow


def colour(img: np.ndarray, label: np.ndarray, band: np.ndarray | None = None, light: np.ndarray | None = None,
           alpha: float = 0.55) -> np.ndarray:
    """RGB uint8: grey slow BSE, band or light tone tinted, label outline (official, unmoved) in yellow."""
    rgb = np.repeat(np.asarray(img, np.float32)[..., None], 3, axis=2)
    for mask, c in ((band, BAND_RGB), (light, SHELL_RGB)):
        if mask is not None and mask.any():
            rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(c, np.float32)
    rgb[edge_pixels(label)] = OUTLINE_RGB
    return np.clip(rgb, 0, 255).astype(np.uint8)


def write_overlay(path: Path, img: np.ndarray, label: np.ndarray, **masks) -> None:
    plain = np.repeat(np.asarray(img, np.uint8)[..., None], 3, axis=2)
    sheet = np.hstack([plain, np.full((img.shape[0], 8, 3), 255, np.uint8), colour(img, label, **masks)])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def make_figure(path: Path, panels: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    side = 384
    fig, axes = plt.subplots(len(panels), 2, figsize=(10.5, 5.6 * len(panels)))
    for row, pnl in zip(np.atleast_2d(axes), panels):
        img, lab = pnl["img"], pnl["label"]
        t0 = (img.shape[0] - side) // 2
        l0 = (img.shape[1] - side) // 2
        sl = (slice(t0, t0 + side), slice(l0, l0 + side))
        crop = {k: (v[sl] if isinstance(v, np.ndarray) else v) for k, v in pnl.get("masks", {}).items()}
        row[0].imshow(img[sl], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        row[1].imshow(colour(img[sl], lab[sl], **crop), interpolation="nearest")
        um = pnl["pixel_um"]
        bar_um = 1.0 if um < 0.05 else 5.0
        bar_px = bar_um / um
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.add_patch(plt.Rectangle((4, side - 46), bar_px + 16, 40, color="black", alpha=0.6, lw=0))
            ax.plot([12, 12 + bar_px], [side - 14, side - 14], color="white", lw=4, solid_capstyle="butt")
            ax.text(12 + bar_px / 2, side - 22, f"{bar_um:g} µm", color="white", ha="center", va="bottom", fontsize=9)
        row[0].set_title(pnl["title"], fontsize=10, loc="left")
        row[0].set_xlabel(pnl["what"], fontsize=9, loc="left")
        row[1].set_title(pnl["key"], fontsize=10, loc="left")
        row[1].set_xlabel(pnl["caption"], fontsize=9, loc="left")
    fig.suptitle("How much carbide is there? It depends on whether the dark edge band or the light shell counts\n"
                 "(slow BSE, the centre of each field; thin yellow line = official label edge)",
                 x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ main


def fmt(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    align = pd.read_csv(ALIGN_CSV)
    align = align[align.view == "bse_high"].set_index("roi")
    err = starter_errors()
    n_checked = check_errors_against_e16(err)

    rows, panels, masks_for = [], {}, {}
    for field in FIELDS:
        kind = kind_of(field)
        px_um = PIXEL_NM[kind] / 1000
        img = np.load(DATA / "images" / f"{field}__bse_high.npy")
        lab = np.load(DATA / "labels" / f"{field}.npy").astype(bool)
        official = 100 * float(lab.mean())
        dy, dx, peak, zero = edge_offset(lab, img)
        a_dy, a_dx = int(align.loc[field, "dy"]), int(align.loc[field, "dx"])
        if (dy, dx) != (a_dy, a_dx):
            raise SystemExit(f"{field}: offset ({dy}, {dx}) differs from label_alignment.csv ({a_dy}, {a_dx})")
        o = offset_size(dy, dx)
        r = {"field": field, "specimen": field.split("_Detail_")[0].split("_Overview_")[0], "kind": kind,
             "etchant": field.rsplit("_", 1)[1], "pixel_um": px_um, "official_pct": official,
             "offset_dy": dy, "offset_dx": dx, "offset_o_px": o, "align_peak": peak, "align_zero": zero,
             "align_moved": zero_shift_corr(move(lab, dy, dx), img),
             "fast_err_pp": float(err.loc[field, "fast_err_pp"]), "slow_err_pp": float(err.loc[field, "slow_err_pp"])}

        # (a) band
        r["band_applies"] = kind == "Detail"
        band_mask = None
        if r["band_applies"]:
            b = detect_band(img, lab, o)
            r["band_measurable"] = b["measurable"]
            if b["measurable"]:
                w, wo, rng = band_fractions(official, b)
                r.update(band_resolved=b["resolved"], band_C=b["C"], band_sC=b["sC"], band_M=b["M"], band_sM=b["sM"],
                         band_T=b["T"], band_pts=b["band_pts"], band_in_pts=b["band_in_pts"],
                         band_out_pts=b["band_out_pts"], with_band_pct=w, without_band_pct=wo, band_range_pts=rng,
                         band_width_px=b["width_px"], band_width_um=b["width_px"] * px_um,
                         band_coverage=b["coverage"], band_false_pts=b["false_pts"], band_pore_pts=b["pore_pts"],
                         band_window_pts=b["window_pts"], band_B=b["B"], band_T_half=b["T_half"],
                         band_core_pts=b["core_pts"], band_core_in_pts=b["core_in_pts"])
                band_mask = b["band"]
                for k in SENS_K:
                    bk = detect_band(img, lab, o, k=k)
                    r[f"band_range_k{k:g}"] = bk["band_pts"]
                    r[f"band_resolved_k{k:g}"] = bk["resolved"]
                b0 = detect_band(img, lab, 0)
                r["band_range_o0"] = b0["band_pts"]
                r["band_resolved_o0"] = b0["resolved"]

        # (b) shell
        r["shell_applies"] = field in SHELL_FIELDS
        light_mask = None
        if r["shell_applies"]:
            sh = shell_tones(img, lab, dy, dx)
            sh0 = shell_tones(img, lab, 0, 0)
            pil = pilot_recipe(img, lab)
            if abs(pil["light_interior_pts"] - PILOT_LIGHT_INTERIOR[field]) > 0.01:
                raise SystemExit(f"{field}: pilot recipe gives {pil['light_interior_pts']:.3f}, "
                                 f"expected {PILOT_LIGHT_INTERIOR[field]}")
            f = sh["fit"]
            main_ = sh["main"]
            r.update(shell_resolved=sh["resolved"], shell_m0=f["m0"], shell_m1=f["m1"], shell_s0=f["s0"],
                     shell_s1=f["s1"], shell_t=f["t"], shell_sep=f["sep"], shell_pts=main_["light_pts"],
                     shell_on_core_pts=main_["on_core_pts"], shell_alone_pts=main_["alone_pts"],
                     with_shell_pct=official, without_shell_pct=official - main_["light_pts"],
                     shell_range_pts=main_["light_pts"],
                     without_shell_on_core_only_pct=official - main_["on_core_pts"],
                     shell_range_cut_third=sh["third"]["light_pts"],
                     shell_range_cut_two_thirds=sh["two_thirds"]["light_pts"],
                     shell_range_not_moved=sh0["main"]["light_pts"], shell_sep_not_moved=sh0["fit"]["sep"],
                     pilot_light_interior_pts=pil["light_interior_pts"], pilot_light_label_pts=pil["light_label_pts"])
            light_mask = sh["light"]

        r["detection_verdict"] = DETECTION_FAILS.get(field, VISUAL_CHECK.get(field, ""))
        rows.append(r)
        if band_mask is not None or light_mask is not None:
            write_overlay(OUT / "overlays" / f"{field}.png", img, lab, band=band_mask, light=light_mask)
        if field in FIGURE_FIELDS:
            panels[field] = {"img": img, "label": lab, "pixel_um": px_um,
                             "masks": {"band": band_mask, "light": light_mask}, "row": r}
        print(f"{field:30s} official {official:6.2f}  offset ({dy:+d},{dx:+d}) o={o:2d}  "
              + (f"band {r.get('band_range_pts', float('nan')):5.2f} pts resolved={r.get('band_resolved')}  "
                 if r["band_applies"] else "")
              + (f"shell {r.get('shell_range_pts', float('nan')):5.2f} pts sep={r.get('shell_sep', 0):.2f}"
                 if r["shell_applies"] else ""), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rows.csv", index=False, float_format="%.4f")
    figure_panels = []
    for field in FIGURE_FIELDS:
        pnl = panels[field]
        r = pnl["row"]
        name, what = FIGURE_WHAT[field]
        pnl["title"] = f"{name} (slow BSE)"
        pnl["what"] = what
        if r["band_applies"]:
            pnl["key"] = "magenta = dark band at the carbide edge"
            inside = r["band_in_pts"] / r["band_pts"] if r.get("band_pts") else float("nan")
            where = ("the label already counts most of the band" if inside > 0.6 else
                     "the band lies mostly outside the label" if inside < 0.4 else
                     "the label edge runs through the band")
            if field in DETECTION_FAILS:
                pnl["caption"] = "band detection fails here (see summary)"
            elif r.get("band_resolved"):
                pnl["caption"] = (f"Official label: {r['official_pct']:.1f} % carbide ({where}).\n"
                                  f"Band not counted: {r['without_band_pct']:.1f} %.  Whole band counted: "
                                  f"{r['with_band_pct']:.1f} %.\nDifference: {r['band_range_pts']:.1f} points.")
            else:
                pnl["caption"] = (f"Official label: {r['official_pct']:.1f} % carbide.\nNo band above noise "
                                  f"(detected {r['band_pts']:.2f} points).")
        else:
            pnl["key"] = "orange = lighter carbide (shell); darker grey inside = core"
            if field in DETECTION_FAILS:
                pnl["caption"] = "shell detection fails here (see summary)"
            else:
                pnl["caption"] = (f"Official label: {r['official_pct']:.1f} % carbide (shell counted).\n"
                                  f"Shell not counted: {r['without_shell_pct']:.1f} %.\n"
                                  f"Difference: {r['shell_range_pts']:.1f} points.")
        figure_panels.append(pnl)
    make_figure(OUT / "figure_e21.png", figure_panels)
    write_summary(df, n_checked)
    print(f"wrote {OUT}")
    return 0


def write_summary(df: pd.DataFrame, n_checked: int) -> None:
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    L = ["# E21 (post hoc, descriptive): the carbide fraction counted two ways", "",
         "> Descriptive and post hoc: the labels, images and errors of these 12 fields had been seen before the "
         "choices were written (`logs/e21_choices_before_run.md`, 16 Dec 16:32 EST). Nothing here is tuned on "
         "model errors; no rule, stop rule or headline changes. CPU only; no model was run.", "",
         "What is counted. **Dark band** (Detail fields only): a band at the carbide edge darker in slow BSE than both "
         "the carbide and the matrix. *With band* counts every band pixel as carbide, *without band* counts none; "
         "the range is the band area. **Light shell** (the two Q980_9h_AC Overviews only): the lighter carbide "
         "around a darker core, which fits M23C6 on M7C3. *With shell* is the official label; *without shell* "
         "removes the light-tone carbide inside the label; the range is that area. All values are area fractions "
         "of the 1024 x 1024 crop in percent; ranges and errors in points (percentage points).", "",
         "Starter-only error = mean signed error of the three starter-only trainings (fast scan `bse_low`, slow "
         f"scan `bse_high`), read from `results/e1_seeds012/roi_results.csv` (not recomputed; {n_checked} values "
         "agree with `results/e16_shells/tables.md`). Negative = fewer carbide pixels called than labelled.", "",
         "## Main table", "",
         "| Field | Official (%) | Band not counted / counted (%) | Band range (points) | Shell not counted / counted (%) | Shell range (points) | Starter-only error, fast / slow (points) |",
         "|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        if not r.band_applies:
            bw, br = "not resolved (pixel too coarse)", ""
        elif r.field in DETECTION_FAILS:
            bw, br = "detection fails, see note", ""
        elif not bool(r.band_measurable):
            bw, br = "band not measurable", ""
        elif not bool(r.band_resolved):
            bw, br = "not resolved (no band above noise)", ""
        else:
            bw, br = f"{r.without_band_pct:.1f} / {r.with_band_pct:.1f}", f"**{r.band_range_pts:.1f}**"
        if not r.shell_applies:
            sw, sr = "not applicable", ""
        elif r.field in DETECTION_FAILS:
            sw, sr = "detection fails, see note", ""
        elif not bool(r.shell_resolved):
            sw, sr = "not resolved (two tones not separated)", ""
        else:
            sw, sr = f"{r.without_shell_pct:.1f} / {r.with_shell_pct:.1f}", f"**{r.shell_range_pts:.1f}**"
        L.append(f"| {r.field} | {r.official_pct:.1f} | {bw} | {br} | {sw} | {sr} | "
                 f"{r.fast_err_pp:+.2f} / {r.slow_err_pp:+.2f} |")

    g = df.set_index("field")
    an, av = g.loc["AsCast_Detail_Nital"], g.loc["AsCast_Detail_Vilella"]
    sn, sv = g.loc["Q980_9h_AC_Overview_Nital"], g.loc["Q980_9h_AC_Overview_Vilella"]
    L += ["", "**In plain words.** In the two as-cast Detail fields the dark band changes the carbide fraction by "
          f"{an.band_range_pts:.1f} and {av.band_range_pts:.1f} points, depending only on whether it is counted. "
          f"That is larger than the starter-only fast-scan errors there ({an.fast_err_pp:+.1f} and "
          f"{av.fast_err_pp:+.1f} points) and several times the slow-scan errors ({an.slow_err_pp:+.1f} and "
          f"{av.slow_err_pp:+.1f}). The official labels count most of the band in the Nital field "
          f"({an.band_in_pts:.1f} of {an.band_pts:.1f} points inside the label) and about half in the Vilella field. "
          "Part of each number is soft flank, matrix etch pits or dark patches next to the band (see the overlay "
          "notes and the black-core diagnostic). In the four heat-treated Detail fields the band is at most a thin "
          "line, under about 2 points in each: 0.6 points where it is resolved (Q980_9h_AC_Detail_Vilella, outside "
          "the label), not resolved in two fields, and the detection fails in one (a thin band is visible there). "
          f"In the two Q980_9h_AC Overviews the light shell is {sn.shell_range_pts:.1f} and "
          f"{sv.shell_range_pts:.1f} points of area inside the label. The starter-only fast scan under-calls these "
          f"fields by {sn.fast_err_pp:+.1f} and {sv.fast_err_pp:+.1f} points: about the whole shell in the Nital "
          "field and about half of it in the Vilella field, which fits the E16 finding that the models miss 81 % and "
          "38 % of the light interior on the fast scan. These ranges are "
          "an uncertainty of the definition of carbide, not of the model; E21 does not say which definition is right "
          "(the band may be an etched groove, as a teammate suggests; that is not shown)."]

    det = df[df.band_applies].copy()
    L += ["", "## Dark band, Detail fields: details", "",
          "Band split by the official label edge (inside = already counted as carbide by the label). The label is not "
          "moved; the window is widened by the offset size o, so the split is not trusted where o is about the band "
          "width (the two as-cast fields). Noise floor = expected false band from the false-alarm rate far from edges.",
          "", "| Field | Offset (dy, dx) px, o | C / M / T (grey) | Band (points): inside / outside label | Mean width (µm) | Edge lined by band | Noise floor (points) | Resolved |",
          "|---|---|---|---|---|---|---|---|"]
    for r in det.itertuples():
        L.append(f"| {r.field} | ({r.offset_dy:+d}, {r.offset_dx:+d}), {r.offset_o_px} | "
                 f"{r.band_C:.0f} / {r.band_M:.0f} / {r.band_T:.0f} | {r.band_in_pts:.2f} / {r.band_out_pts:.2f} | "
                 f"{r.band_width_um:.3f} | {100 * r.band_coverage:.0f} % | {r.band_false_pts:.2f} | "
                 f"{'detection fails' if r.field in DETECTION_FAILS else 'yes' if r.band_resolved else 'no'} |")
    L += ["", "**Sensitivity check (the darkness margin k, the main parameter) and offset check.** Band area in points; "
          "k = 3 is the fixed choice. o = 0: window not widened for the offset.", "",
          "| Field | k = 2 | **k = 3** | k = 5 | k = 3, o = 0 |", "|---|---|---|---|---|"]
    for r in det.itertuples():
        def cell(v, ok):
            return f"{v:.2f}" + ("" if ok else " (not resolved)")
        L.append(f"| {r.field} | {cell(r.band_range_k2, r.band_resolved_k2)} | **{cell(r.band_range_pts, r.band_resolved)}** | "
                 f"{cell(r.band_range_k5, r.band_resolved_k5)} | {cell(r.band_range_o0, r.band_resolved_o0)} |")

    L += ["", "**Post-run diagnostic (added after the overlays were seen; not a fixed choice): the black core of the "
          "band.** Band pixels darker than half-way between the band's median grey level and the lower reference "
          "level. It shows how much of the band area is the black core and how much is the soft dark-grey flank and "
          "other dark matter next to it. Band area in points.", "",
          "| Field | Whole band (k = 3) | Black core | Black core inside the label |", "|---|---|---|---|"]
    for r in det.itertuples():
        if r.band_pts > 0 and r.band_T_half < r.band_T:  # elsewhere the core is the whole band
            L.append(f"| {r.field} | {r.band_pts:.2f} | {r.band_core_pts:.2f} | {r.band_core_in_pts:.2f} |")

    sh = df[df.shell_applies]
    L += ["", "## Light shell, Q980_9h_AC Overviews: details", "",
          "Tones from a two-part mixture of slow-BSE grey levels inside the label (moved by the measured offset), "
          "as the pilot; rim pixels take the tone of the nearest interior pixel. The light shell outside the label is "
          "not measured (its tone is close to the matrix's), so *with shell* is the official label.", "",
          "| Field | Offset (dy, dx) | Dark / light tone, mean (grey) | Cut (grey) | Separation | Light area (points): on a dark core / alone | Without the shell on a core only (%) |",
          "|---|---|---|---|---|---|---|"]
    for r in sh.itertuples():
        L.append(f"| {r.field} | ({r.offset_dy:+d}, {r.offset_dx:+d}) | {r.shell_m0:.0f} / {r.shell_m1:.0f} | "
                 f"{r.shell_t:.0f} | {r.shell_sep:.2f} | {r.shell_on_core_pts:.2f} / {r.shell_alone_pts:.2f} | "
                 f"{r.without_shell_on_core_only_pct:.1f} |")
    L += ["", "**Sensitivity check (the tone cut, the main parameter), offset check and reproduction.** Light area in "
          "points. The pilot recipe (unmoved label, no rim rule) must give 3.32 and 6.15 points for the light interior.",
          "", "| Field | Cut at 1/3 | **Main cut** | Cut at 2/3 | Label not moved | Pilot: light interior / light in whole label |",
          "|---|---|---|---|---|---|"]
    for r in sh.itertuples():
        L.append(f"| {r.field} | {r.shell_range_cut_third:.2f} | **{r.shell_range_pts:.2f}** | "
                 f"{r.shell_range_cut_two_thirds:.2f} | {r.shell_range_not_moved:.2f} | "
                 f"{r.pilot_light_interior_pts:.2f} / {r.pilot_light_label_pts:.2f} |")

    L += ["", "## Do the detected band and shell look real? (overlays at full zoom)", ""]
    if VISUAL_CHECK or DETECTION_FAILS:
        L.append("Written after looking at `overlays/<field>.png` (left: slow BSE; right: band magenta, light tone "
                 "orange, official label edge yellow) at 1:1, 2:1 and 3:1 zoom. The light tone is found on the label "
                 "moved by the measured offset, so orange can sit a few pixels off the yellow line.")
        L.append("")
        for f in FIELDS:
            if f in DETECTION_FAILS:
                L.append(f"- **{f}: detection fails.** {DETECTION_FAILS[f]}")
            elif f in VISUAL_CHECK:
                L.append(f"- **{f}.** {VISUAL_CHECK[f]}")
    else:
        L.append("(not yet looked at)")
    L += ["", "Files: `rows.csv` (every number above and more), `figure_e21.png` (three fields, plain words), "
          "`overlays/` (check images). Choices and notes: `logs/e21_choices_before_run.md`.", "", "---",
          f"Written {now} by `scripts/e21_count_both_ways.py`."]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
