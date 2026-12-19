"""One height scale per material instead of one per area, and what limits the height.

The software of the instrument stores the recipe of its own height map. We repeat it (no AFM, no fit): subtract the stored detector
offset from each quadrant, and divide the normalised differences by the contrast per unit slope that a cosine-law emitter gives on the
stored detector ring. Against this absolute scale we measure, with the AFM, the contrast per unit slope of every material.
All choices, the stored offset included, were fixed on the brass and then applied unchanged to the two polymer areas. Added after seeing all
three fields: every result with the offset at zero, one scale with the material ratio of the fine area, two scales by steepness instead of
material, and the second AFM scan of the fine area.
Also here: the same test for every way of levelling the maps, and with the AFM position refined on the calibration half.
Output: phases.json, phases.npz
"""
import copy
import json
import os
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, shift
from skimage.filters import threshold_otsu
from fsdata import BR, FIELDS, OUT, PO, ROOT, afm, integrate, level, load, read, warp
from geometry import bands, crop, halves, pit_mask

SIDE = {"brass": BR + "SEM_BSD_AFM/bsd_SE.json", "polymer_fine": PO + "fine_area/SEM_BSD_AFM/bsd_height_shape_from_shading.json",
        "polymer_broad": PO + "broad_area/SEM_BSD_AFM/bsd_height_broad.json"}
PHASES = {"brass": ("Cu-rich", "Zn-rich"), "polymer_fine": ("dark", "bright"), "polymer_broad": ("dark", "bright")}
BAND = slice(2, 4)          # 0.8-3.2 um, the same for every field
ALL = slice(1, None)        # everything above 0.4 um
SMOOTH = 0.2                # um, smoothing of the brightness before the threshold
DARK = {0.048: "", 0: ", offset zero"}      # detector offset: as stored (fixed beforehand), or not subtracted (seen to do better on the broad area, so not a blind choice)
GRID = 4                    # the field is cut into 4 x 4 regions; uncertainty comes from drawing regions, not pixels
DRAWS = 4000


def recipe(name):
    """Detector numbers stored by the instrument with the height map."""
    d = json.load(open(os.path.join(ROOT, SIDE[name]))); f = d.get("source_frame_info") or d["frame_info"]
    obj = lambda s: json.loads(s) if isinstance(s, str) else s
    c = next(p for p in (obj(x) for x in obj(f["pipeline_string"])["components"]) if p["componentName"] == "Shape From Shading Height")["componentParameters"]
    return dict(dark=c["Detector Signal Offset"], r=(c["Detector Inner Radius"], c["Detector Outer Radius"]), z=obj(f["meta_data_raw_0"])["workingDistance"] - c["Detector Height Offset"],
                azimuth={k: c[f"{k} Channel Azimuth"] for k in ("NE", "NW", "SE", "SW")}, slope_gain=c["Slope Gain"])


def cosine_law(r, z):
    """Contrast (A - B) / (A + B) per unit slope for a ring r[0]..r[1] at distance z, if electrons leave with a cosine distribution."""
    a, b = (np.arctan(x / z) for x in r); I = lambda t: t / 2 - np.sin(2 * t) / 4
    return float((I(b) - I(a)) / (np.pi / 4 * (np.sin(b) ** 2 - np.sin(a) ** 2)))


def slopes(q, dark):
    """Contrast along x (right) and y (down) and the third combination, which a tilted surface leaves at zero."""
    ne, nw, se, sw = q - dark; s = ne + nw + se + sw; f = lambda a: (a / s) - (a / s).mean()
    return f(ne + sw - nw - se), -f(ne + se - nw - sw), f(se + sw - ne - nw)


def labels(name, d, reg, maps):
    """First material = 1. Brass: EDS map. Polymer: BSD brightness alone (Otsu). The AFM height is never used."""
    if name == "brass":
        return (maps["brass_phase"] > float(maps["brass_t"])).astype(float)
    s = gaussian_filter(d["q"].sum(0), SMOOTH / d["px"])
    return (s < threshold_otsu(s)).astype(float)


def split(reg, px, lines=False):
    """Level a region and cut it into detail bands. lines=True only for the AFM."""
    return bands(level(reg, lines), px)


class Field:
    def __init__(self, name, reg, maps):
        self.name, self.d = name, load(name); d = self.d; self.T = np.array(reg[name]["T"]); self.sl = crop(d, self.T); self.px = d["afm_px"]
        self.r = recipe(name); self.law = cosine_law(self.r["r"], self.r["z"]); self.m = labels(name, d, reg, maps)
        self.h, self.noise = d["h"][self.sl], d["noise"][self.sl]
        self.keep = ~pit_mask(dict(h=self.h)) if name == "brass" else np.ones(self.h.shape, bool)      # False: the deep hole and 1 um around it
        self.sfs = self.put(d["sfs"]); self.mask = self.put(self.m) > 0.5
        g = np.minimum((np.mgrid[:self.h.shape[0], :self.h.shape[1]] * GRID / np.array(self.h.shape)[:, None, None]).astype(int), GRID - 1); self.block = g[0] * GRID + g[1]

    def put(self, a):
        return warp(a, self.T)[0][self.sl]

    def surface(self, m=None, dark=None, third=False):
        """Integrated contrast (um, before the division by contrast per slope), restricted to the pixels with weight m."""
        x, y, t = slopes(self.d["q"], self.r["dark"] if dark is None else dark); m = 1 if m is None else m
        if third:
            return self.put(integrate(t, np.zeros_like(t), (self.d["px"],) * 2))
        return self.put(integrate(x * m, y * m, (self.d["px"],) * 2))

    def afm_parts(self, m):
        """AFM height rebuilt from its own slopes inside m and outside m."""
        gy, gx = np.gradient(self.h); gx, gy = gx / self.px[0], gy / self.px[1]
        return [integrate(gx * w, gy * w, self.px) for w in (m, ~m)]


def lsq(A, y):
    A = np.stack([a.ravel() for a in A], 1); return np.linalg.lstsq(A, y.ravel(), rcond=None)[0]


def held_out(F, models, use):
    """models: name -> (list of surfaces, fitted?). Fit on one half, squared error summed per region of the other half."""
    E = {k: np.zeros(GRID ** 2) for k in models}; HH = np.zeros(GRID ** 2); co = {k: [] for k in models}
    for a, b in halves(F.h.shape):
        cut = lambda z, r, lines=False: split(z[r], F.px, lines)[use].sum(0)
        ha, hb = cut(F.h, a, True), cut(F.h, b, True); bl = F.block[b].ravel(); HH += np.bincount(bl, (hb ** 2).ravel(), GRID ** 2)
        for k, (S, fitted) in models.items():
            c = lsq([cut(s, a) for s in S], ha) if fitted else np.ones(len(S)); co[k].append(c.tolist())
            E[k] += np.bincount(bl, ((sum(ci * cut(s, b) for ci, s in zip(c, S)) - hb) ** 2).ravel(), GRID ** 2)
    return E, HH, co


def draws(n=DRAWS):
    return np.random.default_rng(0).integers(0, GRID ** 2, (n, GRID ** 2))


def ci(a):
    return np.round(np.percentile(a, [2.5, 97.5]), 3).tolist()


def compare(E, HH):
    i = draws(); R = lambda k: "one scale" + (DARK[0] if DARK[0] in k else "")      # each result against one scale with the same offset
    ex = lambda e: 1 - e / HH.sum(); B = {k: 1 - e[i].sum(1) / HH[i].sum(1) for k, e in E.items()}
    return {k: dict(explained=round(float(1 - e.sum() / HH.sum()), 3), range95=ci(B[k]), minus_one_scale=round(float((E[R(k)].sum() - e.sum()) / HH.sum()), 3), minus_one_scale_95=ci(B[k] - B[R(k)])) for k, e in E.items()}


def contrast(F, m, use=BAND, dark=None, keep=None):
    """Contrast per unit slope in each material, as a share of the cosine law. The BSD is fitted on the AFM, so BSD noise does not bias it."""
    z = split(F.surface(dark=dark), F.px)[use].sum(0); P = [split(a, F.px, True)[use].sum(0) for a in F.afm_parts(m)]; h = split(F.h, F.px, True)[use].sum(0)
    n = GRID ** 2; bl = F.block.ravel(); k = 1.0 if keep is None else keep; s = lambda a, b: np.bincount(bl, (a * b * k).ravel(), n)
    XX = np.array([[s(a, b) for b in P] for a in P]); XY = np.array([s(a, z) for a in P]); hh, hz, zz = s(h, h), s(h, z), s(z, z); i = draws()
    two = np.linalg.solve(XX.sum(-1), XY.sum(-1)) / F.law; B = np.array([np.linalg.solve(XX[..., j].sum(-1), XY[..., j].sum(-1)) for j in i]) / F.law
    return dict(one=float(hz.sum() / hh.sum() / F.law), one_95=ci(hz[i].sum(1) / hh[i].sum(1) / F.law), per_material=two.round(3).tolist(), per_material_95=[ci(B[:, k]) for k in (0, 1)],
                ratio=float(two[0] / two[1]), ratio_95=ci(B[:, 0] / B[:, 1]), correlation=float(hz.sum() / np.sqrt(hh.sum() * zz.sum())), area_share_first=float(m.mean()),
                afm_noise_share=float((split(F.noise, F.px, True)[use].sum(0) ** 2).mean() / (h ** 2).mean()))


def analyse(F, other=None, ratio=None):
    o = dict(recipe=F.r, cosine_law=F.law); d, sfs = F.d, F.sfs
    # the recipe, repeated without any fit, against the saved height map (no AFM involved)
    x, y, _ = slopes(d["q"], F.r["dark"]); z = integrate(x, y, (d["px"],) * 2) / F.law
    A, B = (bands(level(a, lines=False), (d["px"],) * 2)[ALL] for a in (z, d["sfs"]))
    o["recipe_against_saved_map"] = dict(correlation=[round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 4) for a, b in zip(A, B)], ratio=[round(float((a * b).sum() / (b * b).sum()), 3) for a, b in zip(A, B)])
    m = F.m; parts = lambda w, k: [F.surface(w, k) / F.law, F.surface(1 - w, k) / F.law]; one, two = {k: F.surface(dark=k) / F.law for k in DARK}, {k: parts(m, k) for k in DARK}
    M = {"flat": ([np.zeros_like(sfs)], False), "saved, as it is": ([sfs], False), "saved, one scale": ([sfs], True)}
    # control without any material: two scales for steep and gentle places of the BSD itself, with the same area shares
    x, y, _ = slopes(d["q"], F.r["dark"]); sm = lambda a: gaussian_filter(a, SMOOTH / d["px"]); st = np.hypot(sm(x), sm(y)); st = gaussian_filter(st, 2 * SMOOTH / d["px"])
    steep = (st > np.percentile(st, 100 * (1 - m.mean()))).astype(float)
    for k, n in DARK.items():
        M["one scale" + n] = ([one[k]], True); M["scale per material" + n] = (two[k], True); M["scale for steep and for gentle places" + n] = (parts(steep, k), True)
        if ratio is not None:       # no new number to fit: the ratio of the two scales comes from another field
            M["one scale, ratio of the materials from the fine area" + n] = ([ratio[k] * two[k][0] + two[k][1]], True)
        if other is not None:
            M["scale per material (stiffness)" + n] = (parts(other, k), True)
    o["held_out"] = {}
    for n, use in (("0.8-3.2 um", BAND), ("above 0.4 um", ALL)):
        E, HH, co = held_out(F, M, use); o["held_out"][n] = compare(E, HH); o["held_out"][n]["height_rms_nm"] = round(1e3 * float(np.sqrt(HH.sum() / sum(F.h[b].size for _, b in halves(F.h.shape)))), 2)
        if use is BAND:
            o["scales_by_fold"] = {k: np.round(v, 3).tolist() for k, v in co.items() if M[k][1]}
            # does a second scale help only because it is a second number? The same map, moved to 40 random places
            for k, s in DARK.items():
                rng = np.random.default_rng(0); g = []; gr = []; rk = 1 if ratio is None else ratio[k]
                for _ in range(40):
                    w = np.roll(m, rng.integers(100, 900, 2), (0, 1)); q = parts(w, k); e, hh, _ = held_out(F, {"x": (q, True), "r": ([rk * q[0] + q[1]], True)}, use); g.append(1 - e["x"].sum() / hh.sum()); gr.append(1 - e["r"].sum() / hh.sum())
                o["moved_material_map" + s] = dict(median=round(float(np.median(g)), 3), best=round(float(max(g)), 3), range=ci(g), share_at_least_as_good=float(np.mean(np.array(g) >= o["held_out"][n]["scale per material" + s]["explained"])))
                if ratio is not None:
                    o["moved_material_map_fixed_ratio" + s] = dict(median=round(float(np.median(gr)), 3), best=round(float(max(gr)), 3), share_at_least_as_good=float(np.mean(np.array(gr) >= o["held_out"][n]["one scale, ratio of the materials from the fine area" + s]["explained"])))
    o["contrast_over_cosine_law"] = {f"{n}, offset {k}": contrast(F, F.mask, u, k) for k in DARK for n, u in (("0.4-0.8 um", slice(1, 2)), ("0.8-1.6 um", slice(2, 3)), ("1.6-3.2 um", slice(3, 4)), ("3.2-6.4 um", slice(4, 5)), ("0.8-3.2 um", BAND))}
    if not F.keep.all():
        o["contrast_over_cosine_law"]["0.8-3.2 um, offset 0, hole left out"] = contrast(F, F.mask, BAND, 0, F.keep)
    z = split(F.surface(dark=0), F.px); h = split(F.h, F.px, True); g = lambda u: float((z[u].sum(0) ** 2).sum() / (z[u].sum(0) * h[u].sum(0)).sum() / F.law)
    o["where_the_old_gain_came_from"] = {"height fitted on the BSD, all sizes": g(ALL), "height fitted on the BSD, 0.8-3.2 um": g(BAND), "BSD fitted on the height, 0.8-3.2 um": o["contrast_over_cosine_law"]["0.8-3.2 um, offset 0"]["one"]}
    return o


def limits(F):
    """One test per candidate limit."""
    o = {}; px = F.px; use = BAND; cut = lambda a: split(a, px)[use].sum(0)
    h = split(F.h, px, True)[use].sum(0); gy, gx = np.gradient(gaussian_filter(F.h, 2)); tilt = np.degrees(np.arctan(np.hypot(gx / px[0], gy / px[1])))
    q = np.percentile(tilt, [50, 95, 99]); o["tilt_deg_50_95_99"] = q.round(1).tolist(); o["sine_instead_of_slope_error_at_99"] = round(float(1 - np.cos(np.radians(q[2]))), 4)
    # dark level: shape and scale for other offsets
    o["dark_level"] = {}
    low = float(F.d["q"].min())
    for off in (0, 0.024, 0.048, 0.06, 0.08):
        if off < 0.95 * np.percentile(F.d["q"], 0.1):
            c = contrast(F, F.mask, dark=off); E, HH, _ = held_out(F, {"x": ([F.surface(dark=off)], True)}, use)
            o["dark_level"][str(off)] = dict(contrast_over_law=round(c["one"], 3), correlation=round(c["correlation"], 3), held_out=round(float(1 - E["x"].sum() / HH.sum()), 3))
    med = float(np.median(F.d["q"])); o["dark_level"]["offset needed to reach the cosine law"] = round(med * (1 - o["dark_level"]["0"]["contrast_over_law"]), 3); o["dark_level"]["darkest pixel, the highest offset possible"] = round(low, 3)
    # detector: the third combination should be zero. Integrated like a slope, it shows how much false height noise and shadows can make
    z, t = split(F.surface(), px), split(F.surface(third=True), px) * np.sqrt(2); hb = split(F.h, px, True); c = [(a * b).sum() / (b * b).sum() for a, b in zip(z, hb)]
    res = [np.sqrt(((a - k * b) ** 2).mean()) for a, b, k in zip(z, hb, c)]
    o["false_height"] = dict(third_combination_over_misfit=np.round([float(a.std() / r) for a, r in zip(t, res)], 3).tolist(), misfit_over_height_signal=np.round([float(r / (abs(k) * b.std())) for r, k, b in zip(res, c, hb)], 3).tolist())
    # composition: share of the misfit (BSD minus scaled AFM) that follows the brightness
    k = 3; zz, hh = z[use].sum(0), hb[use].sum(0); r = zz - (zz * hh).sum() / (hh * hh).sum() * hh; s = cut(F.put(gaussian_filter(F.d["q"].sum(0) / F.d["q"].sum(0).mean(), 1)))
    o["misfit_explained_by_brightness"] = round(float(np.corrcoef(r[F.keep], s[F.keep])[0, 1] ** 2), 3)
    if not F.keep.all():
        o["misfit_explained_by_brightness_with_hole"] = round(float(np.corrcoef(r.ravel(), s.ravel())[0, 1] ** 2), 3)
    # material borders on flat ground: contrast across the border, against that on equally flat ground elsewhere
    x, y, _ = slopes(F.d["q"], F.r["dark"]); w = gaussian_filter(F.m, SMOOTH / F.d["px"]); wy, wx = np.gradient(w); n = np.hypot(wx, wy) + 1e-12
    cross = F.put((x * wx + y * wy) / n); edge = F.put(n) > 0.5 * F.put(n).max(); flat = tilt < np.percentile(tilt, 30); ny, nx = np.gradient(F.put(w)); nn = np.hypot(nx, ny) + 1e-12
    along = (gx / px[0] * nx + gy / px[1] * ny) / nn; a = cross[edge & flat]; b = along[edge & flat]; bl = F.block[edge & flat]
    v = [a[bl == i].mean() / F.law - b[bl == i].mean() for i in np.unique(bl) if (bl == i).sum() > 20]
    o["step_at_flat_borders"] = dict(false_slope=round(float(np.mean(v)), 4), error=round(float(np.std(v) / np.sqrt(len(v))), 4), regions=len(v), typical_slope=round(float(np.median(np.tan(np.radians(tilt)))), 4))
    # shadowing: is the misfit larger in hollows than on tops, at equal steepness?
    e = (zz / ((zz * hh).sum() / (hh * hh).sum()) - hh) ** 2; lo, hi = np.percentile(hh, [10, 90]); o["misfit_rms_nm"] = {n: round(1e3 * float(np.sqrt(e[k].mean())), 2) for n, k in (("lowest tenth", hh < lo), ("middle", (hh > lo) & (hh < hi)), ("highest tenth", hh > hi))}
    # linearity: contrast along the AFM slope, in four classes of tilt
    sx, sy = (F.put(gaussian_filter(i, 0.08 / F.d["px"])) for i in (x, y)); ax, ay = gx / px[0], gy / px[1]; S = np.tan(np.radians(tilt)); e = np.percentile(S, [0, 50, 80, 95, 100])
    o["contrast_over_law_by_tilt"] = [[round(float(np.degrees(np.arctan(np.median(S[j])))), 1), round(float((sx * ax + sy * ay)[j].sum() / (S[j] ** 2).sum() / F.law), 3)] for j in ((S >= a) & (S < b) for a, b in zip(e[:-1], e[1:]))]
    return o


def repeat(raw, sl, px):
    """How well do the two directions of one AFM scan agree in the 0.8-3.2 um band, as recorded and after the lag is taken out?"""
    from scipy.ndimage import median_filter
    h, d, s = afm(*raw); c = lambda a, b: round(float(np.corrcoef(*(split(x[sl], px, True)[BAND].sum(0).ravel() for x in (a, b)))[0, 1]), 3)
    return dict(lag_px=round(s, 2), correlation_as_recorded=c(*(median_filter(x, 3) for x in raw)), correlation_without_lag=c(h + d, h - d))


def levelling(F):
    """The same held-out test under every defensible way to level the two maps: how fragile is the number?"""
    o = {}; w = lambda a, lines: bands(level(a, lines), F.px)[BAND].sum(0); S = {"saved": F.sfs, "ours": F.surface() / F.law, "ours, offset zero": F.surface(dark=0) / F.law}
    for n, lh, ls in (("line offsets removed from the AFM only", True, False), ("from both maps", True, True), ("from none", False, False)):
        for whole in (False, True):
            e = {k: [0.0, 0.0] for k in S}; hh = 0.0; co = {k: [] for k in S}; H = w(F.h, lh); Z = {k: w(s, ls) for k, s in S.items()}
            for a, b in halves(F.h.shape):
                ha, hb = (H[r] if whole else w(F.h[r], lh) for r in (a, b)); hh += (hb ** 2).sum()
                for k, s in S.items():
                    za, zb = (Z[k][r] if whole else w(s[r], ls) for r in (a, b)); c = (za * ha).sum() / (za ** 2).sum(); co[k].append(round(float(c), 2)); e[k][0] += ((zb - hb) ** 2).sum(); e[k][1] += ((c * zb - hb) ** 2).sum()
            o[n + (", bands cut on the whole field" if whole else ", bands cut inside each half")] = {k: dict(as_it_is=round(float(1 - e[k][0] / hh), 3), one_scale=round(float(1 - e[k][1] / hh), 3), scales=co[k]) for k in S}
    return o


def position(F, reach=8):
    """The AFM position comes from the brightness, which on the brass is only loosely tied to the height. Here the calibration half may also move the AFM
    (whole pixels, at most 8 = 0.35 um) to fit the BSD height; the other half is scored with that move and that scale."""
    w = lambda a, r, lines: bands(level(a[r], lines), F.px)[BAND].sum(0); S = {"saved": F.sfs, "ours": F.surface() / F.law, "ours, offset zero": F.surface(dark=0) / F.law}; o = {}
    mv = lambda s, y, x: shift(s, (y, x), order=1, mode="nearest"); grid = range(-reach, reach + 1, 2)
    for k, s in S.items():
        e = hh = 0.0; moves = []; parts = {(y, x): mv(s, y, x) for y in grid for x in grid}
        for a, b in halves(F.h.shape):
            ha, hb = w(F.h, a, True), w(F.h, b, True); q = {m: w(z, a, False) for m, z in parts.items()}; m = max(q, key=lambda m: float((q[m] * ha).sum() / np.sqrt((q[m] ** 2).sum()))); c = (q[m] * ha).sum() / (q[m] ** 2).sum()
            e += ((c * w(parts[m], b, False) - hb) ** 2).sum(); hh += (hb ** 2).sum(); moves.append(list(m))
        o[k] = dict(one_scale=round(float(1 - e / hh), 3), moves_px_row_column=moves)
    return o


def second_scan(F):
    """The polymer fine area was scanned twice by the AFM: FIRE (mode 3 in the files, our reference) and a four times faster scan (mode 1)."""
    raw = [read(PO + f"fine_area/SEM_BSD_AFM/afm_topography_{x}.tif") for x in ("trace", "retrace")]; fast, half, gap = (x if np.isscalar(x) else x[F.sl] for x in afm(*raw))
    a, b, n, z = (split(x, F.px, lines)[BAND].sum(0) for x, lines in ((F.h, True), (fast, True), (half, True), (F.surface(dark=0), False))); r = lambda p, q: round(float(np.corrcoef(p.ravel(), q.ravel())[0, 1]), 3)
    w = F.mask; from scipy.ndimage import binary_erosion
    core, rim = binary_erosion(w, iterations=8), w & ~binary_erosion(w, iterations=4)
    G = copy.copy(F); G.h = fast; M = {"flat": ([np.zeros_like(F.h)], False), "saved, as it is": ([F.sfs], False), "saved, one scale": ([F.sfs], True)}
    for k, s in DARK.items():
        M["one scale" + s] = ([F.surface(dark=k) / F.law], True); M["scale per material" + s] = ([F.surface(v, k) / F.law for v in (F.m, 1 - F.m)], True)
    E, HH, co = held_out(G, M, BAND); other = compare(E, HH); other["scales_by_fold"] = {k: np.round(v, 3).tolist() for k, v in co.items() if M[k][1]}
    other["contrast_over_cosine_law"] = {str(k): round(contrast(G, G.mask, dark=k)["one"], 3) for k in DARK}
    return dict(lag_px=round(gap, 2), trace_against_retrace=repeat(raw, F.sl, F.px), same_for_fire=repeat((F.d["trace"], F.d["retrace"]), F.sl, F.px), held_out_against_the_fast_scan=other, correlation_of_the_two_scans=r(a, b), bsd_with_fire=r(z, a), bsd_with_fast_scan=r(z, b), rms_nm=dict(fire=round(1e3 * float(a.std()), 1), fast=round(1e3 * float(b.std()), 1), fast_trace_minus_retrace_half=round(1e3 * float(n.std()), 1)),
                height_of_domain_centre_over_rim_nm={k: round(1e3 * float(x[core].mean() - x[rim].mean()), 1) for k, x in (("fire", a), ("fast scan", b))})


def transfer(Fs, dark):
    """The scale of one field (and the two scales of one polymer area) used on another, in the same band."""
    o = {}; W = {}
    for n, F in Fs.items():
        c = lambda z, lines=False: split(z, F.px, lines)[BAND].sum(0); W[n] = c(F.h, True), c(F.surface(dark=dark) / F.law), [c(F.surface(w, dark) / F.law) for w in (F.m, 1 - F.m)]
    ex = lambda h, p: round(float(1 - ((h - p) ** 2).sum() / (h ** 2).sum()), 3)
    for a in W:
        one, two = lsq([W[a][1]], W[a][0])[0], lsq(W[a][2], W[a][0])
        for b in W:
            h, z, P = W[b]; o[f"{a} -> {b}"] = dict(scale=round(float(one), 3), one=ex(h, one * z), **(dict(scales=two.round(3).tolist(), per_material=ex(h, two[0] * P[0] + two[1] * P[1])) if ("polymer" in a) == ("polymer" in b) else {}))
    return o


def stiffness(name, d, reg, maps):
    """Second material map for the polymer, from the AFM stiffness channel; outside the AFM field the brightness label is kept."""
    if name == "brass":
        return None
    from skimage.transform import warp as sk
    T = np.vstack([reg[name]["T"], [0, 0, 1]]); s = maps[name + "_soft"].astype(float); inv = np.linalg.inv(T)
    return np.array(sk(np.where(s < 0, np.nan, s), inv, output_shape=d["q"].shape[1:], order=0, cval=np.nan, preserve_range=True))


def main():
    reg, maps = json.load(open(f"{OUT}/registration.json")), dict(np.load(f"{OUT}/maps.npz")); names = sys.argv[1:] or list(reg); res = {}; save = {}; Fs = {}
    for n in names:
        F = Fs[n] = Field(n, reg, maps); st = stiffness(n, F.d, reg, maps)
        if st is not None:
            k = ~np.isnan(st); agree = float((st[k] == F.m[k]).mean()); flip = agree < 0.5; st = 1 - st if flip else st; st = np.where(k, st, F.m)
        r = {k: 1 / res["polymer_fine"]["contrast_over_cosine_law"][f"0.8-3.2 um, offset {k}"]["ratio"] for k in DARK} if n == "polymer_broad" and "polymer_fine" in res else None
        res[n] = dict(materials=PHASES[n], **analyse(F, st, r), limits=limits(F), levelling=levelling(F), position_refined_on_the_calibration_half=position(F), trace_against_retrace=repeat((F.d["trace"], F.d["retrace"]), F.sl, F.px))
        if n == "polymer_fine":
            res[n]["second_afm_scan"] = second_scan(F)
        if st is not None:
            res[n]["brightness_and_stiffness_labels_agree"] = max(agree, 1 - agree)
        save.update({f"{n}_mask": F.mask, f"{n}_h": F.h})
        print("\n##", n); [print(k, json.dumps(v)) for k, v in res[n].items()]; sys.stdout.flush()
    if not sys.argv[1:]:
        res["transfer"] = {f"offset {k}": transfer(Fs, k) for k in DARK}; print(json.dumps(res["transfer"], indent=0))
        json.dump(res, open(f"{OUT}/phases.json", "w"), indent=1); np.savez_compressed(f"{OUT}/phases.npz", **{k: v.astype("f4") for k, v in save.items()})


if __name__ == "__main__":
    main()
