"""Microstructure sample class: semiconductor-like test structures (one etched layer) with full truth.

    surface = microstructure_surface((512, 512), 2.0, seed=3, kind="lines")      # true surface, nm
    params  = microstructure_params(3, "lines", 2.0)                               # the drawn truth labels
    out     = microstructure_scan(3, "lines", line_rate_hz=2.0)                    # imaged and scanned
    mask    = edge_mask(surface, 2.0)                                              # where the edges are

Units and conventions (`copilot.contracts`): lengths in nm, angles in degrees, arrays [row y = slow axis,
column x = fast axis], pixel (i, j) is the point x = j * pixel, y = i * pixel.

Model
- One layer of height `height_nm` on a flat substrate: the lowest level is z = 0, the top is z = height.
  Every pattern is a signed distance d(x, y) to the feature edge (the mid-height contour, d > 0 inside the
  material); the profile across an edge is a straight sidewall at `sidewall_deg` from the horizontal, i.e.
  a ramp of horizontal run `sidewall_run_nm` = height / tan(sidewall). Tops and floors are flat.
- Rendering is analytic: a pixel holds the mean of that ramp over a box `antialias_px` (1 pixel) wide
  along the edge normal, so an edge at any rotation is anti-aliased instead of a staircase of pixels
  (exact for edges along an axis, the usual box approximation otherwise).
- The pattern frame (u, v) has its origin at the image centre and is rotated by `angle_deg` (u axis from
  +x toward +y). Lines, trenches and step edges run along v: at angle 0 the fast axis crosses them at a
  right angle, at 90 they lie along the fast axis.
- Kinds
    lines     periodic ridges of width `width_nm` = duty * pitch (measured at mid-height)
    trenches  periodic grooves of that width in a plateau
    vias      round holes of diameter `width_nm` on a square or hexagonal lattice (nearest-neighbour
              distance = pitch); each hole has its own position jitter and radius deviation
    pillars   round raised dots, the inverse of vias
    steps     terraces of width `pitch_nm` on `levels` levels: up levels - 1 steps of `height_nm` each,
              then down again; total relief `relief_nm` = (levels - 1) * height
    mixed     3 or 4 rectangular blocks around the image centre, separated by `gap_nm` of substrate, each
              with its own structure (lines, trenches, vias, pillars, or a plain pad), pitch and 0 / 90
              degree orientation; one height and sidewall angle for all, as from one etch step
  Line-edge roughness: every line / trench / step edge is displaced along its length by its own random
  function (`ler_nm` rms, correlation length `ler_corr_nm`); for vias and pillars `ler_nm` is the rms
  deviation of each feature's radius.
- Roughness: Gaussian-correlated noise (`roughness_corr_nm`, 1/e length of its autocorrelation) is added
  everywhere and scaled so that its rms over the image is exactly `roughness_nm`.

Ranges of the drawn parameters (a parameter left at None is drawn from `seed`; each has its own random
stream, so fixing one does not change the others)
    angle_deg      uniform 0 .. 180
    sidewall_deg   uniform 70 .. 88
    duty           uniform; lines 0.35 .. 0.65, trenches 0.30 .. 0.50, vias and pillars 0.35 .. 0.55
    pitch_nm       log-uniform 40 .. 400; the lower end is raised so that feature and gap are both at
                   least 6 pixels wide. steps: 80 .. 400 / (levels - 1); mixed: 40 .. 200 per block.
                   (If the raised lower end passes the upper end, the range is lower .. 2 * lower.)
    height_nm      log-uniform 5 .. cap, cap = min(100, smallest feature width (aspect ratio <= 1),
                   tan(sidewall) * (smallest feature - 4 pixels)): both sidewalls of a feature fit and at
                   least 4 pixels of flat top and floor remain. steps: also relief <= 100.
    ler_nm         uniform 0 .. min(1.5, 4 % of the smallest feature);  ler_corr_nm  uniform 15 .. 50
    jitter_nm      vias / pillars: uniform 0 .. 3 % of the pitch (std per axis); steps: 0 .. 10 % of the
                   terrace width (std of each edge position, cut at 15 %)
    lattice        "square" or "hex";  levels  2 .. 4;  mixed: 3 or 4 blocks, gap 40 .. 120 (>= 12 px)
  Values given by the caller are used as they are, also where they break these rules (e.g. a trench
  narrower than its two sidewalls is simply shallower than `height_nm`).

Determinism: all randomness comes from `np.random.SeedSequence(seed)` children (PCG64) addressed by spawn
key; no global RNG. The same arguments give the same array bit for bit. The random tables are sized by the
field of view, so a different `shape` is a different realisation, not a crop.

Needs numpy and scipy; `microstructure_scan` also the simulator (numba).
Self-check, from the repo root: `conda run -n microhack python -m copilot.samples.microstructure`
(ends with the line `all checks passed`).
"""
from __future__ import annotations

import json
import math
import time
from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy import ndimage

from copilot.contracts import NOMINAL_TIP, TipParams

if TYPE_CHECKING:
    from copilot.sim.afm_sim import LoopParams, NoiseParams

__all__ = ["KINDS", "HEIGHT_RANGE_NM", "PITCH_RANGE_NM", "SIDEWALL_RANGE_DEG", "microstructure_surface",
           "microstructure_params", "microstructure_scan", "edge_mask"]

KINDS = ("lines", "trenches", "vias", "steps", "pillars", "mixed")
HEIGHT_RANGE_NM = (5.0, 100.0)
PITCH_RANGE_NM = (40.0, 400.0)
SIDEWALL_RANGE_DEG = (70.0, 88.0)

_BLOCK_KINDS = ("lines", "trenches", "vias", "pillars", "pad")
_DUTY_RANGE = {"lines": (0.35, 0.65), "trenches": (0.30, 0.50), "vias": (0.35, 0.55), "pillars": (0.35, 0.55)}
_MIN_FEATURE_PX = 6.0          # feature and gap width, at mid-height
_MIN_FLAT_PX = 4.0             # flat top / floor left between the two sidewalls of a feature
_MAX_ASPECT = 1.0              # height / smallest feature width
_STEP_PITCH_MIN_NM = 80.0
_MIXED_PITCH_MAX_NM = 200.0
_STEP_JITTER_CUT = 0.15        # of the terrace width
_SIZE_CUT = 2.5                # radius deviations are cut at this many sigma

# optional keyword arguments of the three public functions (None = drawn or default as documented)
_OPTIONS = {"sidewall_deg": None, "duty": None, "width_nm": None, "ler_nm": None, "ler_corr_nm": None,
            "jitter_nm": None, "lattice": None, "levels": None, "n_regions": None, "gap_nm": None,
            "roughness_corr_nm": 4.0, "antialias_px": 1.0}
_SURFACE_KW = frozenset(_OPTIONS) | {"height_nm", "pitch_nm", "roughness_nm", "angle_deg"}

_PARAMS, _PATTERN, _ROUGH = 0, 1, 2                     # first element of the spawn key
_DRAWS = ("angle", "sidewall", "duty", "pitch", "height", "offset_u", "offset_v", "ler", "ler_corr",
          "jitter", "lattice", "levels", "n_regions", "block_kinds", "split", "unsplit_side", "gap", "rot")


# ----------------------------------------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------------------------------------
def _rng(seed, *key: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))


def _seed(seed):
    if isinstance(seed, (int, np.integer)):
        if seed < 0:
            raise ValueError("seed must be >= 0")
        return int(seed)
    return [int(s) for s in seed]


class _Draw:
    """One independent random stream per named parameter (and block), so overrides do not shift others."""

    def __init__(self, seed):
        self.seed = seed

    def rng(self, name: str, block: int = 0) -> np.random.Generator:
        return _rng(self.seed, _PARAMS, _DRAWS.index(name), block)

    def u(self, name: str, block: int = 0) -> float:
        return float(self.rng(name, block).random())

    def uniform(self, name: str, lo: float, hi: float, block: int = 0) -> float:
        return lo + (hi - lo) * self.u(name, block)

    def log(self, name: str, lo: float, hi: float, block: int = 0) -> float:
        return float(lo * (hi / lo) ** self.u(name, block))


def _positive(value, name: str) -> float:
    value = float(value)
    if not (value > 0 and math.isfinite(value)):
        raise ValueError(f"{name} must be positive and finite")
    return value


def _pattern(draw: _Draw, kind: str, px: float, block: int, pitch_nm, o: dict, pitch_hi: float) -> dict:
    """Lateral layout of one periodic pattern (lines, trenches, vias, pillars) or a pad."""
    spec = {"kind": kind, "pitch_nm": None, "duty": None, "width_nm": None, "offset": None, "rot_deg": 0.0,
            "lattice": None, "jitter_nm": 0.0}
    if kind == "pad":
        return spec
    width, duty = o["width_nm"], o["duty"]
    if pitch_nm is not None and width is not None and duty is not None:
        raise ValueError("give at most two of pitch_nm, duty and width_nm")
    if duty is None:
        if pitch_nm is not None and width is not None:
            duty = float(width) / float(pitch_nm)
        else:
            duty = draw.uniform("duty", *_DUTY_RANGE[kind], block)
    duty = float(duty)
    if not 0 < duty < 1:
        raise ValueError("duty (feature width / pitch) must lie strictly between 0 and 1")
    if pitch_nm is not None:
        pitch = _positive(pitch_nm, "pitch_nm")
    elif width is not None:
        pitch = _positive(width, "width_nm") / duty
    else:
        lo = max(PITCH_RANGE_NM[0], _MIN_FEATURE_PX * px / min(duty, 1 - duty))
        pitch = draw.log("pitch", lo, max(pitch_hi, 2 * lo), block)
    spec.update(pitch_nm=pitch, duty=duty, width_nm=duty * pitch,
                offset=[draw.u("offset_u", block), draw.u("offset_v", block)])
    if kind in ("vias", "pillars"):
        lattice = o["lattice"]
        if lattice is None:
            lattice = ("square", "hex")[draw.u("lattice", block) < 0.5]
        if lattice not in ("square", "hex"):
            raise ValueError("lattice must be 'square' or 'hex'")
        jitter = o["jitter_nm"]
        jitter = draw.uniform("jitter", 0.0, 0.03, block) * pitch if jitter is None else float(jitter)
        if not jitter >= 0:
            raise ValueError("jitter_nm must be >= 0")
        spec.update(lattice=lattice, jitter_nm=jitter)
    return spec


def _feature(spec: dict) -> float:
    return min(spec["width_nm"], spec["pitch_nm"] - spec["width_nm"])


def microstructure_params(seed, kind: str = "mixed", pixel_size_nm: float = 2.0, *, height_nm=None,
                          pitch_nm=None, roughness_nm: float = 0.2, angle_deg=None, **kw) -> dict:
    """The parameters of the surface `microstructure_surface` builds from the same arguments (truth
    labels), as a JSON-able dict. Ranges of the drawn ones: module docstring.

    kw: sidewall_deg, duty, width_nm, ler_nm, ler_corr_nm, jitter_nm, lattice ("square" / "hex"), levels
    (steps), n_regions (mixed: 3 or 4), gap_nm (mixed), roughness_corr_nm (4), antialias_px (1; 0 = point
    sampling). For "mixed", pitch_nm / duty / width_nm / lattice / jitter_nm apply to every block.

    Keys: kind, seed, pixel_size_nm, height_nm (one step for "steps"), relief_nm (nominal peak to valley
    without roughness), sidewall_deg, sidewall_run_nm, angle_deg, roughness_nm, roughness_corr_nm, ler_nm,
    ler_corr_nm, antialias_px, min_feature_nm (smallest lateral feature or gap, at mid-height), pitch_nm,
    duty, width_nm, offset (pattern origin in fractions of the period, from the image centre), lattice,
    jitter_nm, levels, and for "mixed" gap_nm and regions: a list of blocks with kind, pitch_nm, duty,
    width_nm, offset, rot_deg (0 / 90, added to angle_deg), lattice, jitter_nm and bounds_frac =
    [u_lo, u_hi, v_lo, v_hi] in units of half the shorter image side (None = open).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    px = _positive(pixel_size_nm, "pixel_size_nm")
    unknown = sorted(set(kw) - set(_OPTIONS))
    if unknown:
        raise TypeError(f"unknown microstructure option(s): {', '.join(unknown)}")
    o = {**_OPTIONS, **kw}
    seed = _seed(seed)
    draw = _Draw(seed)
    roughness = float(roughness_nm)
    if not (roughness >= 0 and math.isfinite(roughness)):
        raise ValueError("roughness_nm must be >= 0 and finite")
    angle = draw.uniform("angle", 0.0, 180.0) if angle_deg is None else float(angle_deg)
    sidewall = (draw.uniform("sidewall", *SIDEWALL_RANGE_DEG) if o["sidewall_deg"] is None
                else float(o["sidewall_deg"]))
    if not 0 < sidewall <= 90:
        raise ValueError("sidewall_deg must lie in (0, 90]")

    p = {"kind": kind, "seed": seed, "pixel_size_nm": px}
    top = {"pitch_nm": None, "duty": None, "width_nm": None, "offset": None, "lattice": None,
           "jitter_nm": None, "levels": None, "gap_nm": None, "regions": []}
    relief_cap = HEIGHT_RANGE_NM[1]
    levels = 2
    if kind == "steps":
        levels = (2 + int(draw.rng("levels").integers(0, 3))) if o["levels"] is None else int(o["levels"])
        if levels < 2:
            raise ValueError("levels must be >= 2")
        if pitch_nm is None:
            lo = max(_STEP_PITCH_MIN_NM, 2 * _MIN_FEATURE_PX * px)
            pitch = draw.log("pitch", lo, max(PITCH_RANGE_NM[1] / (levels - 1), 2 * lo))
        else:
            pitch = _positive(pitch_nm, "pitch_nm")
        jitter = o["jitter_nm"]
        jitter = draw.uniform("jitter", 0.0, 0.10) * pitch if jitter is None else float(jitter)
        if not jitter >= 0:
            raise ValueError("jitter_nm must be >= 0")
        top.update(pitch_nm=pitch, width_nm=pitch, offset=[draw.u("offset_u"), 0.0], jitter_nm=jitter,
                   levels=levels)
        feature = 0.5 * pitch                  # room one edge has for its jitter, wiggle and sidewall
        relief_cap /= levels - 1
    elif kind == "mixed":
        n = (3 + int(draw.rng("n_regions").integers(0, 2))) if o["n_regions"] is None else int(o["n_regions"])
        if n not in (3, 4):
            raise ValueError("n_regions must be 3 or 4")
        kinds = [_BLOCK_KINDS[i] for i in draw.rng("block_kinds").permutation(len(_BLOCK_KINDS))[:n]]
        u0, v_left, v_right = (float(s) for s in draw.rng("split").uniform(-0.25, 0.25, 3))
        whole = None if n == 4 else ("left", "right")[draw.u("unsplit_side") < 0.5]
        bounds = []
        for side, lo_u, hi_u, cut in (("left", None, u0, v_left), ("right", u0, None, v_right)):
            if side == whole:
                bounds.append([lo_u, hi_u, None, None])
            else:
                bounds += [[lo_u, hi_u, None, cut], [lo_u, hi_u, cut, None]]
        gap = o["gap_nm"]
        if gap is None:
            gap = draw.uniform("gap", max(40.0, 12 * px), max(120.0, 24 * px))
        gap = _positive(gap, "gap_nm")
        regions = []
        for b, (block_kind, bound) in enumerate(zip(kinds, bounds)):
            spec = _pattern(draw, block_kind, px, b + 1, pitch_nm, o, _MIXED_PITCH_MAX_NM)
            spec["rot_deg"] = 90.0 if draw.u("rot", b + 1) < 0.5 else 0.0
            spec["bounds_frac"] = bound
            regions.append(spec)
        top.update(gap_nm=gap, regions=regions)
        feature = min([gap] + [_feature(s) for s in regions if s["kind"] != "pad"])
    else:
        spec = _pattern(draw, kind, px, 0, pitch_nm, o, PITCH_RANGE_NM[1])
        top.update({k: spec[k] for k in ("pitch_nm", "duty", "width_nm", "offset", "lattice")})
        top["jitter_nm"] = spec["jitter_nm"] if kind in ("vias", "pillars") else None
        feature = _feature(spec)

    tan = math.tan(math.radians(sidewall)) if sidewall < 90 else math.inf
    if height_nm is None:
        flat = feature - _MIN_FLAT_PX * px
        cap = min(relief_cap, _MAX_ASPECT * feature, tan * flat if flat > 0 else 0.0)
        height = draw.log("height", HEIGHT_RANGE_NM[0], max(cap, HEIGHT_RANGE_NM[0]))
    else:
        height = _positive(height_nm, "height_nm")
    ler = draw.uniform("ler", 0.0, min(1.5, 0.04 * feature)) if o["ler_nm"] is None else float(o["ler_nm"])
    ler_corr = (draw.uniform("ler_corr", 15.0, 50.0) if o["ler_corr_nm"] is None
                else _positive(o["ler_corr_nm"], "ler_corr_nm"))
    if not ler >= 0:
        raise ValueError("ler_nm must be >= 0")
    antialias = float(o["antialias_px"])
    if not antialias >= 0:
        raise ValueError("antialias_px must be >= 0")
    p.update(height_nm=height, relief_nm=height * (levels - 1), sidewall_deg=sidewall,
             sidewall_run_nm=height / tan, angle_deg=angle, roughness_nm=roughness,
             roughness_corr_nm=_positive(o["roughness_corr_nm"], "roughness_corr_nm"), ler_nm=ler,
             ler_corr_nm=ler_corr, antialias_px=antialias, min_feature_nm=float(feature))
    p.update(top)
    return p


# ----------------------------------------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------------------------------------
def _cover(d: np.ndarray, run: float, box: float) -> np.ndarray:
    """Height fraction 0 .. 1 at signed distance d (nm, > 0 inside the material) from the mid-height
    contour of an edge whose sidewall has horizontal run `run`: the mean of clip(0.5 + d / run, 0, 1) over
    a box of width `box` centred on d (box 0: the point value)."""
    run = max(float(run), 1e-9)
    if box <= 0:
        return np.clip(0.5 + d / run, 0.0, 1.0)
    reach = 0.5 * run + box                               # beyond it the value is 0 or 1
    d = np.clip(d, -reach, reach)
    half = 0.5 * run

    def integral(t):                                      # of the point ramp, from far outside up to t
        c = np.clip(t + half, 0.0, run)
        c *= c
        c *= 0.5 / run
        c += np.maximum(t - half, 0.0)
        return c

    out = integral(d + 0.5 * box)
    out -= integral(d - 0.5 * box)
    out /= box
    return out


def _wiggle(rng: np.random.Generator, n_edges: int, v: np.ndarray, rms_nm: float, corr_nm: float,
            px: float) -> Callable[[np.ndarray], np.ndarray]:
    """Edge displacement along the edge: at(edge)[...] = displacement (nm) of edge number `edge[...]` at
    position v[...]. Each edge has its own Gaussian-correlated random function (1/e length corr_nm)."""
    step = max(0.25 * corr_nm, 0.5 * px)
    pos = (v - float(v.min())) / step
    i0 = pos.astype(np.int64)
    frac = pos - i0
    table = rng.standard_normal((n_edges, int(i0.max()) + 2))
    sigma = 0.5 * corr_nm / step
    if sigma > 0.3:
        table = ndimage.gaussian_filter1d(table, sigma, axis=1, mode="wrap")
    table *= rms_nm / table.std()

    def at(edge: np.ndarray) -> np.ndarray:
        a = table[edge, i0]
        return a + (table[edge, i0 + 1] - a) * frac

    return at


def _sdf_stripes(u, v, spec: dict, ler_nm: float, ler_corr_nm: float, px: float, rng) -> np.ndarray:
    """Signed distance (> 0 inside) to stripes of width spec["width_nm"] running along v."""
    pitch = spec["pitch_nm"]
    q = u / pitch - spec["offset"][0]
    k = np.rint(q)
    t = (q - k) * pitch                                   # across the stripe, from its centre line
    half = 0.5 * spec["width_nm"]
    if ler_nm > 0:
        ki = k.astype(np.int64)
        ki -= ki.min()
        at = _wiggle(rng, 2 * (int(ki.max()) + 1), v, ler_nm, ler_corr_nm, px)
        ki *= 2
        return np.minimum(half + t + at(ki), half - t + at(ki + 1))
    return half - np.abs(t)


def _sdf_dots(u, v, spec: dict, size_nm: float, run: float, px: float, rng) -> np.ndarray:
    """Signed distance (> 0 inside) to discs of diameter spec["width_nm"] on a lattice; `size_nm` = rms
    deviation of each disc's radius. Jitter is cut so that a disc and its sidewall stay in its own cell."""
    pitch = spec["pitch_nm"]
    radius = 0.5 * spec["width_nm"]
    a = u / pitch - spec["offset"][0]
    sub = 0
    if spec["lattice"] == "hex":                          # two rectangular lattices, the nearer site wins
        row = math.sqrt(3.0) * pitch
        b = v / row - spec["offset"][1]
        k, l = np.rint(a), np.rint(b)
        du, dv = (a - k) * pitch, (b - l) * row
        k2, l2 = np.rint(a - 0.5), np.rint(b - 0.5)
        du2, dv2 = (a - 0.5 - k2) * pitch, (b - 0.5 - l2) * row
        second = du2 * du2 + dv2 * dv2 < du * du + dv * dv
        du, dv = np.where(second, du2, du), np.where(second, dv2, dv)
        k, l = np.where(second, k2, k), np.where(second, l2, l)
        sub = second.astype(np.int64)
    else:
        b = v / pitch - spec["offset"][1]
        k, l = np.rint(a), np.rint(b)
        du, dv = (a - k) * pitch, (b - l) * pitch
    jitter = spec["jitter_nm"]
    if jitter > 0 or size_nm > 0:
        ki, li = k.astype(np.int64), l.astype(np.int64)
        ki -= ki.min()
        li -= li.min()
        g = rng.standard_normal((2, int(ki.max()) + 1, int(li.max()) + 1, 3))[sub, ki, li]
        cut = max(0.0, 0.5 * pitch - radius - _SIZE_CUT * size_nm - 0.5 * run - px)
        if jitter > 0:
            du = du - np.clip(jitter * g[..., 0], -cut, cut)
            dv = dv - np.clip(jitter * g[..., 1], -cut, cut)
        radius = radius + np.clip(size_nm * g[..., 2], -_SIZE_CUT * size_nm, _SIZE_CUT * size_nm)
    return radius - np.hypot(du, dv)


def _sdf(spec: dict, u, v, p: dict, rng) -> np.ndarray:
    """Signed distance to the material (> 0 inside) of one periodic pattern in its own frame."""
    kind = spec["kind"]
    if kind in ("lines", "trenches"):
        d = _sdf_stripes(u, v, spec, p["ler_nm"], p["ler_corr_nm"], p["pixel_size_nm"], rng)
    else:
        d = _sdf_dots(u, v, spec, p["ler_nm"], p["sidewall_run_nm"], p["pixel_size_nm"], rng)
    if kind in ("trenches", "vias"):
        np.negative(d, out=d)
    return d


def _step_levels(u, v, p: dict, box: float, rng) -> np.ndarray:
    """Terrace level (0 .. levels - 1, fractional on the sidewalls) of the up-and-down staircase."""
    pitch, levels, px = p["pitch_nm"], p["levels"], p["pixel_size_nm"]
    q = u / pitch - p["offset"][0]
    e = np.rint(q)
    t = (q - e) * pitch                                   # distance past the nearest nominal edge
    edge = e.astype(np.int64)
    first = int(edge.min())
    local = edge - first
    n = int(local.max()) + 1
    if p["jitter_nm"] > 0:
        cut = _STEP_JITTER_CUT * pitch
        t -= np.clip(p["jitter_nm"] * rng.standard_normal(n), -cut, cut)[local]
    if p["ler_nm"] > 0:
        t -= _wiggle(rng, n, v, p["ler_nm"], p["ler_corr_nm"], px)(local)
    period = 2 * (levels - 1)
    m = np.mod(edge, period)
    left = np.where(m <= levels - 1, m, period - m).astype(np.float64)   # level before the edge
    rise = _cover(t, p["sidewall_run_nm"], box)
    return left + np.where(m < levels - 1, rise, -rise)


def _shape(shape) -> tuple:
    ny, nx = (int(n) for n in shape)
    if ny < 2 or nx < 2:
        raise ValueError("shape must be (ny, nx) with at least 2 pixels each way")
    return ny, nx


def _build(shape, p: dict) -> tuple:
    """(smooth, rough): the structure without roughness, and the roughness field (None if rms 0)."""
    ny, nx = _shape(shape)
    px, seed, kind = p["pixel_size_nm"], p["seed"], p["kind"]
    x = (np.arange(nx) - 0.5 * (nx - 1)) * px
    y = ((np.arange(ny) - 0.5 * (ny - 1)) * px)[:, None]
    cos, sin = math.cos(math.radians(p["angle_deg"])), math.sin(math.radians(p["angle_deg"]))
    u = x * cos + y * sin
    v = y * cos - x * sin
    run, box = p["sidewall_run_nm"], p["antialias_px"] * px
    if kind == "steps":
        smooth = _step_levels(u, v, p, box, _rng(seed, _PATTERN, 0))
    elif kind == "mixed":
        d = np.full((ny, nx), -np.inf)
        half_side = 0.5 * min(ny, nx) * px
        reach = 0.5 * run + box
        for b, spec in enumerate(p["regions"]):
            lo_u, hi_u, lo_v, hi_v = (None if f is None else f * half_side for f in spec["bounds_frac"])
            inside = np.full((ny, nx), np.inf)            # distance to the block's border, > 0 inside
            for coord, lo, hi in ((u, lo_u, hi_u), (v, lo_v, hi_v)):
                if lo is not None:
                    np.minimum(inside, coord - lo, out=inside)
                if hi is not None:
                    np.minimum(inside, hi - coord, out=inside)
            inside -= 0.5 * p["gap_nm"]
            sel = inside > -reach
            if not sel.any():
                continue
            part = inside[sel]
            if spec["kind"] != "pad":
                ub, vb = u[sel], v[sel]
                if spec["rot_deg"]:
                    ub, vb = vb, -ub
                np.minimum(part, _sdf(spec, ub, vb, p, _rng(seed, _PATTERN, b + 1)), out=part)
            d[sel] = np.maximum(d[sel], part)
        smooth = _cover(d, run, box)
    else:
        smooth = _cover(_sdf(p, u, v, p, _rng(seed, _PATTERN, 0)), run, box)
    smooth *= p["height_nm"]

    rough = None
    if p["roughness_nm"] > 0:
        rough = _rng(seed, _ROUGH).standard_normal((ny, nx))
        sigma = 0.5 * p["roughness_corr_nm"] / px         # ACF of the filtered noise: exp(-r^2 / (4 sigma^2))
        if sigma > 0.3:
            rough = ndimage.gaussian_filter(rough, sigma, mode="wrap", truncate=3.0)
        rough -= rough.mean()
        rough *= p["roughness_nm"] / rough.std()
    return smooth, rough


def microstructure_surface(shape, pixel_size_nm: float, seed, kind: str = "mixed", *, height_nm=None,
                           pitch_nm=None, roughness_nm: float = 0.2, angle_deg=None, **kw) -> np.ndarray:
    """True surface, float64 (ny, nx), nm; lowest level at 0. Deterministic in `seed` (int >= 0 or a
    sequence of ints). Parameters left at None are drawn from the seed within the ranges of the module
    docstring; `microstructure_params` with the same arguments returns them. kw: see there."""
    p = microstructure_params(seed, kind, pixel_size_nm, height_nm=height_nm, pitch_nm=pitch_nm,
                              roughness_nm=roughness_nm, angle_deg=angle_deg, **kw)
    smooth, rough = _build(shape, p)
    if rough is not None:
        smooth += rough
    return smooth


def edge_mask(surface, pixel_size_nm: float, slope_threshold: float = 0.2, *, halo_nm: float | None = None,
              smooth_px: float = 1.0) -> np.ndarray:
    """Where the edges of a surface are: bool (ny, nx), True within `halo_nm` of a pixel whose slope
    exceeds `slope_threshold`.

    slope: gradient magnitude (nm / nm, dimensionless) of the surface, by Gaussian derivatives of width
        `smooth_px` pixels (0: central differences). A sharp step of height h peaks at about
        h / (2.5 * smooth_px * pixel), so the default 0.2 (11 degrees) finds steps down to about half a
        pixel size in height, and 0.2 nm rms roughness stays below it. Pass the surface without roughness
        (roughness_nm=0) or raise the threshold for rougher samples.
    halo_nm: None = 2 pixels. `microstructure_scan` uses max(sidewall run, 2 pixels) on the surface
        without roughness: "within one sidewall of an edge".
    """
    s = np.asarray(surface, dtype=np.float64)
    px = _positive(pixel_size_nm, "pixel_size_nm")
    if s.ndim != 2:
        raise ValueError("surface must be 2D (ny, nx)")
    if smooth_px > 0:
        gy = ndimage.gaussian_filter(s, smooth_px, order=(1, 0), mode="nearest")
        gx = ndimage.gaussian_filter(s, smooth_px, order=(0, 1), mode="nearest")
    else:
        gy, gx = np.gradient(s)
    core = np.hypot(gx, gy) > slope_threshold * px
    halo = 2.0 * px if halo_nm is None else float(halo_nm)
    if halo <= 0 or not core.any() or core.all():
        return core
    return ndimage.distance_transform_edt(~core) * px <= halo


def microstructure_scan(seed=0, kind: str = "mixed", *, shape=(512, 512), pixel_size_nm: float = 2.0,
                        line_rate_hz: float | None = 1.0, tip=NOMINAL_TIP, loop: "LoopParams | None" = None,
                        noise: "NoiseParams | None" = None, scan_seed=None, **kw) -> dict:
    """A microstructure surface imaged by `tip` (one `TipParams` or one per line) and run through the
    feedback loop: `copilot.samples.scan.scan_sample` on `microstructure_surface(shape, pixel_size_nm,
    seed, kind, ...)`.

    kw: the surface options (height_nm, pitch_nm, roughness_nm, angle_deg and those of
    `microstructure_params`) go to the surface, everything else to `scan_sample` (speed, dwell, gains,
    turnaround_s, fixed_line_time). noise None = the simulator's default noise (pass
    `copilot.sim.afm_sim.NOISE_OFF` for none); scan_seed None = `seed`.

    Returns the `scan_sample` dict (height_trace, height_retrace, error_trace, error_retrace, ..., truth:
    surface, ideal, tips, kernels, line_kernel, pixel_size_nm) plus
        params     the `microstructure_params` dict
        edge_mask  bool (ny, nx): within one sidewall run (at least 2 pixels) of an edge of the true
                   surface, found on the surface without roughness. It marks the surface's edges; in
                   `ideal` a blunt tip moves and widens them.
    """
    from copilot.samples.scan import scan_sample

    surface_kw = {k: kw.pop(k) for k in list(kw) if k in _SURFACE_KW}
    p = microstructure_params(seed, kind, pixel_size_nm, **surface_kw)
    smooth, rough = _build(shape, p)
    surface = smooth if rough is None else smooth + rough
    out = scan_sample(surface, tip, pixel_size_nm=p["pixel_size_nm"], line_rate_hz=line_rate_hz, loop=loop,
                      noise=noise, scan_seed=p["seed"] if scan_seed is None else scan_seed, **kw)
    out["params"] = p
    out["edge_mask"] = edge_mask(smooth, p["pixel_size_nm"],
                                 halo_nm=max(p["sidewall_run_nm"], 2.0 * p["pixel_size_nm"]))
    return out


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
def _self_check() -> int:
    from copilot.sim.afm_sim import NOISE_OFF

    t_all = time.perf_counter()
    failed = []

    def report(ok: bool, text: str) -> None:
        print(("ok   " if ok else "FAIL ") + text, flush=True)
        if not ok:
            failed.append(text)

    # 1. every kind, 3 seeds, 2 pixel sizes: finite, relief, roughness, determinism, drawn ranges
    shape, rms = (512, 512), 0.2
    for px in (2.0, 5.0):
        for kind in KINDS:
            ok, flat_err, rough_err, heights = True, 0.0, 0.0, []
            for seed in (0, 1, 2):
                p = microstructure_params(seed, kind, px)
                json.loads(json.dumps(p, allow_nan=False))
                s = microstructure_surface(shape, px, seed, kind)
                flat = microstructure_surface(shape, px, seed, kind, roughness_nm=0.0)
                again = microstructure_surface(shape, px, seed, kind)
                other = microstructure_surface(shape, px, seed + 100, kind)
                flat_err = max(flat_err, abs(float(np.ptp(flat)) - p["relief_nm"]), abs(float(flat.min())))
                rough_err = max(rough_err, abs(float(np.ptp(s)) - p["relief_nm"]))
                heights.append(p["height_nm"])
                pitches = [r["pitch_nm"] for r in p["regions"] if r["pitch_nm"]] or [p["pitch_nm"]]
                ok = (ok and s.dtype == np.float64 and s.shape == shape and bool(np.isfinite(s).all())
                      and abs(float((s - flat).std()) - rms) < 1e-9
                      and np.array_equal(s, again) and not np.array_equal(s, other)
                      and HEIGHT_RANGE_NM[0] <= p["height_nm"] <= p["relief_nm"] <= HEIGHT_RANGE_NM[1]
                      and p["min_feature_nm"] >= _MIN_FEATURE_PX * px - 1e-9
                      and all(PITCH_RANGE_NM[0] <= q <= PITCH_RANGE_NM[1] for q in pitches)
                      and SIDEWALL_RANGE_DEG[0] <= p["sidewall_deg"] <= SIDEWALL_RANGE_DEG[1])
            ok = ok and flat_err < 1e-6 and rough_err <= 12 * rms
            report(ok, f"{kind:8s} {px:.0f} nm/px, seeds 0-2: finite, deterministic, ranges kept; heights "
                       f"{', '.join(f'{h:.1f}' for h in heights)} nm; |relief - drawn| <= {flat_err:.1e} nm "
                       f"without roughness, <= {rough_err:.2f} nm with {rms} nm rms")

    # 2. scans: channels and truth present; slow = tracks `ideal`; fast = error sits on the edges
    slow_hz, fast_hz, scan_shape = 0.5, 10.0, (256, 256)
    channels = ("height_trace", "height_retrace", "error_trace", "error_retrace", "surface", "ideal",
                "edge_mask")
    for kind in KINDS:
        slow = microstructure_scan(4, kind, shape=scan_shape, line_rate_hz=slow_hz, noise=NOISE_OFF)
        fast = microstructure_scan(4, kind, shape=scan_shape, line_rate_hz=fast_hz, noise=NOISE_OFF)
        p, mask = slow["params"], slow["edge_mask"]
        ok = (all(slow[c].shape == scan_shape and fast[c].shape == scan_shape for c in channels)
              and mask.dtype == np.bool_ and isinstance(p, dict)
              and np.array_equal(slow["surface"], fast["surface"]) and np.array_equal(mask, fast["edge_mask"])
              and bool((slow["ideal"] >= slow["surface"] - 1e-9).all()))
        rmse = [float(np.sqrt(np.mean((slow[c] - slow["ideal"]) ** 2))) for c in ("height_trace", "height_retrace")]
        err = np.abs(np.stack([fast["error_trace"], fast["error_retrace"]]))
        on, off = float(err[:, mask].mean()), float(err[:, ~mask].mean())
        frac = float(mask.mean())
        ok = ok and max(rmse) < 0.02 * p["relief_nm"] + 0.1 and 0.01 < frac < 0.9 and on > 2 * off
        report(ok, f"scan {kind:8s} 256 x 256, 2 nm/px, relief {p['relief_nm']:.1f} nm: {slow_hz} Hz height - ideal "
                   f"RMSE {rmse[0]:.3f} / {rmse[1]:.3f} nm (trace / retrace); {fast_hz:.0f} Hz mean |error| "
                   f"{on:.3f} nm on the edge mask ({100 * frac:.0f} % of the pixels), {off:.3f} nm off it")

    # 3. dilation: a trench narrower than a blunt tip is shallower in `ideal` than in `surface`
    trench = dict(shape=(64, 256), height_nm=50.0, pitch_nm=120.0, width_nm=30.0, sidewall_deg=85.0,
                  angle_deg=0.0, roughness_nm=0.0, ler_nm=0.0, noise=NOISE_OFF)
    blunt = microstructure_scan(0, "trenches", tip=TipParams(radius_nm=20.0), **trench)
    sharp = microstructure_scan(0, "trenches", tip=NOMINAL_TIP, **trench)
    depth = float(np.ptp(blunt["surface"]))
    depth_blunt, depth_sharp = float(np.ptp(blunt["ideal"])), float(np.ptp(sharp["ideal"]))
    report(abs(depth - 50.0) < 1e-6 and depth_blunt < 0.5 * depth and depth_blunt < depth_sharp <= depth + 1e-9
           and bool((blunt["ideal"] >= sharp["ideal"] - 1e-9).all()),
           f"30 nm wide, 50 nm deep trenches: depth {depth:.2f} nm in surface, {depth_blunt:.2f} nm in ideal with a "
           f"20 nm radius tip, {depth_sharp:.2f} nm with the nominal 2 nm tip")

    # 4. speed of a 1024 x 1024 surface
    for kind in KINDS:
        best = math.inf
        for _ in range(3):
            t0 = time.perf_counter()
            microstructure_surface((1024, 1024), 2.0, 5, kind)
            best = min(best, time.perf_counter() - t0)
        report(best < 1.0, f"1024 x 1024 {kind:8s} surface in {1e3 * best:.0f} ms (best of 3)")

    print(f"self-check took {time.perf_counter() - t_all:.1f} s")
    if failed:
        print(f"FAILED ({len(failed)} check(s))")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
