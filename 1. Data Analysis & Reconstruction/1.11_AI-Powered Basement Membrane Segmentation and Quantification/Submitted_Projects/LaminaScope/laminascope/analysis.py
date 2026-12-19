"""One image in, measurements and flagged sites out.

Everything here is rule based and every rule reads its numbers from ``Params``. Flags are *candidates* for a
person to look at: each carries its position, its size, the value that triggered it and a confidence that
says how clearly the band was seen at that spot.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .config import Params
from .ribbon import BETWEEN_LINES, DARK_BAND, EDGE, LINE, NONE, Ribbon, band_polarity, make_ribbon, runs
from .trace import Path, TraceResult, trace_mask

FLAG_KINDS = ["gap", "uncertain_gap", "thinning", "thickening", "branching", "infolding", "deposit",
              "multilayer", "reduplication", "lamellation"]
FLAG_LABEL = {
    "gap": "Gap",
    "uncertain_gap": "Unclear stretch",
    "thinning": "Thinning",
    "thickening": "Thickening",
    "branching": "Branch point",
    "infolding": "Curved stretch",
    "deposit": "Dense deposit*",
    "multilayer": "Multilamination*",
    "reduplication": "Reduplication*",
    "lamellation": "Lamellation*",
}
EXPERIMENTAL = ("deposit", "multilayer", "reduplication", "lamellation")   # labelled with *; Params.experimental_flags switches them
FLAG_COLOR = {
    "gap": (255, 40, 40),
    "uncertain_gap": (255, 150, 60),
    "thinning": (80, 170, 255),
    "thickening": (255, 60, 220),
    "branching": (255, 230, 40),
    "infolding": (60, 230, 120),
    "deposit": (160, 90, 255),
    "multilayer": (0, 230, 230),
    "reduplication": (255, 255, 255),
    "lamellation": (255, 170, 120),
}


@dataclass
class Flag:
    kind: str
    path_id: int
    s0_nm: float
    s1_nm: float
    y: float
    x: float
    length_nm: float
    value: float
    unit: str
    confidence: str            # "high", "medium" or "low"
    note: str = ""
    slice: int = 0
    id: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = FLAG_LABEL.get(self.kind, self.kind)
        return d


@dataclass
class ImageResult:
    name: str
    px_nm: float
    shape: tuple
    trace: TraceResult
    ribbons: list[Ribbon]
    sites: pd.DataFrame
    flags: list[Flag]
    summary: dict
    params: Params
    bridges: list[dict] = field(default_factory=list)
    organ: str = ""
    sample: str = ""
    source: str = ""           # where the mask came from: "annotation", "painted", "model", ...
    slice: int = 0

    def ribbon(self, path_id: int) -> Ribbon | None:
        for rb in self.ribbons:
            if rb.path.id == path_id:
                return rb
        return None


# ----------------------------------------------------------------------------------------------
# geometry along a path
# ----------------------------------------------------------------------------------------------
def path_geometry(path: Path, px_nm: float, p: Params) -> dict:
    yx = path.yx
    n = len(yx)
    d = np.gradient(yx, axis=0)
    theta = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    ds = max(path.step_nm, 1e-6)
    curv = np.gradient(ndi.gaussian_filter1d(theta, max(40.0 / ds, 1.0), mode="nearest")) / ds * 1e3  # rad / um

    def window(half_nm):
        h = max(1, int(round(half_nm / ds)))
        lo = np.clip(np.arange(n) - h, 0, n - 1)
        hi = np.clip(np.arange(n) + h, 0, n - 1)
        return lo, hi

    lo, hi = window(p.tortuosity_window_nm / 2)
    chord = np.hypot(*(yx[hi] - yx[lo]).T) * px_nm
    arc = path.s_nm[hi] - path.s_nm[lo]
    tort = np.where(chord > 1e-6, arc / np.maximum(chord, 1e-6), 1.0)
    tort[arc < 0.6 * p.tortuosity_window_nm] = 1.0          # too close to an end to judge
    lo, hi = window(p.turn_window_nm / 2)
    turn = np.degrees(np.abs(theta[hi] - theta[lo]))
    return {"curvature": curv, "tortuosity": tort, "turn": turn}


def _run_flags(mask: np.ndarray, path: Path, min_nm: float):
    """(start, stop) index runs of ``mask`` that are at least ``min_nm`` long along the path."""
    out = []
    for a, b in runs(mask):
        if path.s_nm[b - 1] - path.s_nm[a] + path.step_nm >= min_nm:
            out.append((a, b))
    return out


def _mid(path: Path, a: int, b: int):
    m = (a + b - 1) // 2
    return float(path.yx[m, 0]), float(path.yx[m, 1])


def _nanmedfilt(x: np.ndarray, size: int) -> np.ndarray:
    if size <= 1:
        return x.copy()
    if not np.isnan(x).any():
        return ndi.median_filter(x, size=size, mode="nearest")
    h = size // 2
    padded = np.pad(x, h, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(win, axis=1)


def _confidence(rb: Ribbon, a: int, b: int, p: Params) -> str:
    z = np.minimum(rb.left_z[a:b], rb.right_z[a:b])
    lines = (rb.left_kind[a:b] == LINE) & (rb.right_kind[a:b] == LINE)
    if rb.extra.get("mode") == DARK_BAND:
        lines = (rb.left_kind[a:b] != NONE) & (rb.right_kind[a:b] != NONE)
    if np.nanmedian(z) >= p.boundary_z and lines.mean() > 0.7:
        return "high"
    if np.nanmedian(z) >= p.boundary_z_low:
        return "medium"
    return "low"


# ----------------------------------------------------------------------------------------------
# layers: how many parallel bands a line across the membrane meets
# ----------------------------------------------------------------------------------------------
def count_layers(path: Path, label: np.ndarray, px_nm: float, p: Params, skip_ids=()) -> np.ndarray:
    """Number of separate traced bands met within ``layer_search_nm`` either side (the path itself counts
    as one). Bands of the same path met again (a hairpin fold) are not counted as extra layers."""
    n = len(path.yx)
    out = np.ones(n, np.int16)
    if label is None:
        return out
    H, W = label.shape
    m = max(2, int(np.ceil(p.layer_search_nm / px_nm)))
    off = np.arange(1, m + 1, dtype=np.float64)
    stride = max(1, int(round(20.0 / max(path.step_nm, 1e-6))))
    idx = np.arange(0, n, stride)
    counts = np.ones(len(idx), np.int16)
    for side in (-1.0, 1.0):
        yy = np.round(path.yx[idx, 0, None] + side * path.normal[idx, 0, None] * off[None, :]).astype(np.int64)
        xx = np.round(path.yx[idx, 1, None] + side * path.normal[idx, 1, None] * off[None, :]).astype(np.int64)
        ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        lab = np.where(ok, label[np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)], -1)
        lab[lab == path.id] = -1
        for sid in skip_ids:                   # arms that meet this path at a junction are branches, not layers
            lab[lab == sid] = -1
        for i in range(len(idx)):
            row = lab[i]
            row = row[row >= 0]
            if row.size:
                counts[i] += len(np.unique(row))
    out = counts[np.minimum(np.arange(n) // stride, len(idx) - 1)]
    # where this path meets others at a junction, the branches lie side by side for a short way: that is
    # branching (flagged separately), not layering
    near = 1.5 * p.layer_search_nm
    for which, node in ((0, path.nodes[0]), (1, path.nodes[1])):
        if node is not None and node[0] == "J":
            d_end = path.s_nm if which == 0 else path.s_nm[-1] - path.s_nm
            out = np.where(d_end <= near, 1, out)
    return out


# ----------------------------------------------------------------------------------------------
# deposits
# ----------------------------------------------------------------------------------------------
def find_deposits(rb: Ribbon, p: Params) -> list[dict]:
    """Compact electron-dense masses that reach into the core of the band."""
    ds, dt = max(rb.ds_nm, 1e-6), rb.dt_nm
    t = rb.t_nm[None, :]
    S, T = rb.raw.shape
    filled = np.where(np.isnan(rb.raw), np.nanmedian(rb.raw), rb.raw)
    sm = ndi.gaussian_filter(filled, (10.0 / ds, 5.0 / dt), mode="nearest")
    hw = rb.path.half_width_nm
    left = np.where(rb.resolved, rb.left_nm, -0.8 * hw)
    right = np.where(rb.resolved, rb.right_nm, 0.8 * hw)
    # a dense mass can pull the boundaries in around itself; take the band from its wider surroundings
    k = max(3, int(round(300.0 / ds)) | 1)
    left, right = _nanmedfilt(left, k), _nanmedfilt(right, k)
    # a dense mass can pull the boundaries in around itself; take the band from its wider surroundings
    k = max(3, int(round(300.0 / ds)) | 1)
    left, right = _nanmedfilt(left, k), _nanmedfilt(right, k)
    centre, half = 0.5 * (left + right), 0.5 * (right - left)
    core = np.abs(t - centre[:, None]) <= 0.5 * half[:, None]
    band = np.abs(t - centre[:, None]) <= np.maximum(half[:, None] - p.feature_scale_nm * 0.5, 0.3 * half[:, None])
    if core.sum() < 20:
        return []
    ref = float(np.median(sm[core]))
    sig = float(max(1.4826 * np.median(np.abs(sm[core] - ref)), 1.0))
    dark = sm < ref - p.deposit_z * sig
    ns = max(1, int(round(p.deposit_min_nm / ds)))
    nt = max(1, int(round(p.deposit_min_nm / dt)))
    dark = ndi.binary_opening(dark, structure=np.ones((ns, nt), bool))
    lab, n = ndi.label(dark)
    out = []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        comp = lab[sl] == k
        if (comp & core[sl]).sum() < max(4, 0.15 * comp.sum()) and (comp & core[sl]).sum() < ns * nt:
            continue
        s_ext = (sl[0].stop - sl[0].start) * ds
        t_ext = (sl[1].stop - sl[1].start) * dt
        if s_ext > 0.5 * max(rb.path.length_nm, 1.0) and s_ext > 1500.0:
            continue                                   # a whole dark region, not a compact mass
        inside = (comp & band[sl]).sum() / comp.sum()
        if inside < p.deposit_inside_min:
            continue                                   # mostly outside the band: something lying against it
        depth = (ref - float(sm[sl][comp].mean())) / sig
        out.append({"a": int(sl[0].start), "b": int(sl[0].stop), "along_nm": float(s_ext), "across_nm": float(t_ext),
                    "depth_z": float(depth), "inside": float(inside),
                    "t_nm": float(rb.t_nm[(sl[1].start + sl[1].stop - 1) // 2])})
    return out


# ----------------------------------------------------------------------------------------------
# gaps between the ends of neighbouring traces
# ----------------------------------------------------------------------------------------------
def _free_ends(trace: TraceResult, shape, px_nm: float, p: Params) -> list[dict]:
    H, W = shape
    margin = p.edge_margin_nm / px_nm
    ends = []
    for path in trace.paths:
        if path.closed:
            continue
        for which, node in ((0, path.nodes[0]), (1, path.nodes[1])):
            if node is None or node[0] != "E":
                continue
            i = 0 if which == 0 else len(path.yx) - 1
            j = min(len(path.yx) - 1, max(0, i + (1 if which == 0 else -1) * max(1, int(60.0 / max(path.step_nm, 1e-6)))))
            y, x = path.yx[i]
            if min(y, x, H - 1 - y, W - 1 - x) <= margin:
                continue                                # the membrane leaves the picture: not an end
            out = path.yx[i] - path.yx[j]
            norm = np.hypot(*out)
            ends.append({"path": path, "which": which, "i": i, "yx": path.yx[i].copy(),
                         "dir": out / norm if norm > 0 else np.zeros(2), "hw": float(np.median(path.half_width_nm))})
    return ends


def find_bridges(image_f32: np.ndarray, trace: TraceResult, px_nm: float, p: Params,
                 prob: np.ndarray | None = None, mode: str = BETWEEN_LINES) -> list[dict]:
    """Pairs of trace ends that face each other, and whether a band is visible in the image between them."""
    ends = _free_ends(trace, image_f32.shape, px_nm, p)
    cand = []
    cos_thr = np.cos(np.radians(p.bridge_angle_deg))
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            a, b = ends[i], ends[j]
            if a["path"].id == b["path"].id:
                continue
            v = b["yx"] - a["yx"]
            d = np.hypot(*v)
            d_nm = d * px_nm
            if d_nm > p.max_bridge_nm or d < 1.0:
                continue
            u = v / d
            if float(a["dir"] @ u) < cos_thr or float(b["dir"] @ -u) < cos_thr:
                continue
            cand.append((d_nm, i, j))
    cand.sort()
    used, out = set(), []
    for d_nm, i, j in cand:
        if i in used or j in used:
            continue
        used.update((i, j))
        a, b = ends[i], ends[j]
        step = max(a["path"].step_nm, 1e-6)
        n = max(int(round(d_nm / step)) + 1, 3)
        yx = np.linspace(a["yx"], b["yx"], n)
        tang = (b["yx"] - a["yx"]) / np.hypot(*(b["yx"] - a["yx"]))
        normal = np.tile(np.array([-tang[1], tang[0]]), (n, 1))
        hw = np.full(n, 0.5 * (a["hw"] + b["hw"]))
        bp = Path(-1, yx, np.linspace(0.0, d_nm, n), normal, hw)
        intact = 0.0
        if n >= 5:
            rb = make_ribbon(image_f32, bp, px_nm, p, mode=mode)
            intact = float(rb.resolved.mean())
        mean_prob = None
        if prob is not None:
            yy = np.clip(np.round(yx[:, 0]).astype(int), 0, prob.shape[0] - 1)
            xx = np.clip(np.round(yx[:, 1]).astype(int), 0, prob.shape[1] - 1)
            mean_prob = float(prob[yy, xx].mean())
        out.append({"a_path": a["path"].id, "b_path": b["path"].id, "a_yx": a["yx"], "b_yx": b["yx"],
                    "length_nm": float(d_nm), "intact": intact, "is_gap": intact < p.bridge_intact_fraction,
                    "prob": mean_prob})
    return out


# ----------------------------------------------------------------------------------------------
# the whole analysis of one image
# ----------------------------------------------------------------------------------------------
def analyse(image: np.ndarray, mask: np.ndarray, px_nm: float, p: Params | None = None, name: str = "",
            prob: np.ndarray | None = None, reference_thickness_nm: float | None = None,
            progress=None, organ: str = "", sample: str = "", source: str = "", slice_index: int = 0,
            trace: TraceResult | None = None) -> ImageResult:
    """Trace ``mask`` and measure the basal lamina along it on ``image``.

    ``prob`` is an optional detector probability map; it is only used to grade gaps. ``trace`` lets a caller
    supply ready-made paths (used when membranes are followed from slice to slice in a stack).
    """
    p = p or Params()
    if not px_nm or px_nm <= 0:
        raise ValueError("a pixel size in nm is required: nothing is measured without a scale")
    say = progress or (lambda *_: None)
    img = np.asarray(image, np.float32)
    say("tracing", 0.05)
    if trace is None:
        trace = trace_mask(mask, px_nm, p)
    mode, polarity = p.appearance, 0.0
    if mode not in (BETWEEN_LINES, DARK_BAND):
        mode, polarity = band_polarity(img, trace.paths, px_nm)
    joined: dict = {}                          # path id -> ids of the paths it meets at a junction
    for j in trace.junctions:
        for a in j["paths"]:
            joined.setdefault(a, set()).update(b for b in j["paths"] if b != a)
    ribbons: list[Ribbon] = []
    rows = []
    flags: list[Flag] = []
    n_paths = max(len(trace.paths), 1)
    for k, path in enumerate(trace.paths):
        say(f"measuring trace {k + 1} of {len(trace.paths)}", 0.1 + 0.7 * k / n_paths)
        rb = make_ribbon(img, path, px_nm, p, mode=mode)
        ribbons.append(rb)
        geo = path_geometry(path, px_nm, p)
        layers = count_layers(path, trace.label, px_nm, p, joined.get(path.id, ()))
        rb.extra.update(geo)
        rb.extra["layers"] = layers
        pr = None
        if prob is not None:
            yy = np.clip(np.round(path.yx[:, 0]).astype(int), 0, prob.shape[0] - 1)
            xx = np.clip(np.round(path.yx[:, 1]).astype(int), 0, prob.shape[1] - 1)
            pr = prob[yy, xx]
            rb.extra["prob"] = pr
        n = len(path.yx)
        rows.append(pd.DataFrame({
            "path_id": np.full(n, path.id), "s_nm": path.s_nm, "y_px": path.yx[:, 0], "x_px": path.yx[:, 1],
            "thickness_nm": rb.thickness_nm, "resolved": rb.resolved, "in_image": rb.valid,
            "left_kind": rb.left_kind, "right_kind": rb.right_kind,
            "left_z": rb.left_z, "right_z": rb.right_z,
            "rara_left_nm": rb.rara_left_nm, "rara_right_nm": rb.rara_right_nm, "densa_nm": rb.densa_nm,
            "band_grey": rb.interior, "curvature_rad_per_um": geo["curvature"], "tortuosity": geo["tortuosity"],
            "turn_deg": geo["turn"], "layers": layers,
            "detector_prob": pr if pr is not None else np.full(n, np.nan),
        }))
    sites = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["path_id", "s_nm", "y_px", "x_px", "thickness_nm", "resolved", "in_image", "layers"])

    # ---- baseline thickness -----------------------------------------------------------------
    th_all = sites["thickness_nm"].to_numpy(dtype=float) if len(sites) else np.zeros(0)
    th_ok = th_all[np.isfinite(th_all)]
    base = reference_thickness_nm or (p.reference_thickness_nm if p.reference_thickness_nm > 0 else None)
    own_median = float(np.median(th_ok)) if th_ok.size else float("nan")
    if base is None:
        base = own_median
    spread = float(1.4826 * np.median(np.abs(th_ok - np.median(th_ok)))) if th_ok.size else 0.0

    say("looking for irregularities", 0.82)
    for rb in ribbons:
        path = rb.path
        ds = max(path.step_nm, 1e-6)
        geo = rb.extra
        # -- possible gaps inside a trace: the band is lost on both sides ----------------------
        lost = (rb.left_kind == NONE) & (rb.right_kind == NONE) & rb.valid
        for a, b in _run_flags(lost, path, p.min_gap_nm):
            y, x = _mid(path, a, b)
            length = path.s_nm[b - 1] - path.s_nm[a] + ds
            pr = rb.extra.get("prob")
            if pr is not None and float(np.mean(pr[a:b])) < 0.3:
                flags.append(Flag("gap", path.id, path.s_nm[a], path.s_nm[b - 1], y, x, length, length, "nm", "medium",
                                  "no band in the image and the detector does not see one either"))
            else:
                flags.append(Flag("uncertain_gap", path.id, path.s_nm[a], path.s_nm[b - 1], y, x, length, length, "nm",
                                  "low", "inside a traced stretch, but no boundary is visible on either side"))
        # -- thickening / thinning --------------------------------------------------------------
        if np.isfinite(base) and base > 0:
            th = _nanmedfilt(rb.thickness_nm, max(3, int(round(100.0 / ds)) | 1))
            thick = np.isfinite(th) & (th > p.thick_ratio * base) & (th > base + p.thick_mad_k * spread)
            thin = np.isfinite(th) & (th < p.thin_ratio * base) & (th < base - p.thick_mad_k * spread)
            for kind, m in (("thickening", thick), ("thinning", thin)):
                for a, b in _run_flags(m, path, p.thickness_run_nm):
                    y, x = _mid(path, a, b)
                    val = float(np.nanmedian(th[a:b]))
                    flags.append(Flag(kind, path.id, path.s_nm[a], path.s_nm[b - 1], y, x,
                                      path.s_nm[b - 1] - path.s_nm[a] + ds, val, "nm", _confidence(rb, a, b, p),
                                      f"{val:.0f} nm against a reference of {base:.0f} nm ({val / base:.2f}x)"))
        # -- infolding ----------------------------------------------------------------------------
        fold = (geo["tortuosity"] > p.tortuosity_thr) | (geo["turn"] > p.turn_thr_deg)
        for a, b in _run_flags(fold, path, p.infold_run_nm):
            y, x = _mid(path, a, b)
            tort = float(np.max(geo["tortuosity"][a:b]))
            turn = float(np.max(geo["turn"][a:b]))
            flags.append(Flag("infolding", path.id, path.s_nm[a], path.s_nm[b - 1], y, x,
                              path.s_nm[b - 1] - path.s_nm[a] + ds, tort, "tortuosity", "medium",
                              f"path is {tort:.2f}x longer than the straight line; turns {turn:.0f} deg within "
                              f"{p.turn_window_nm:.0f} nm"))
        # -- deposits -----------------------------------------------------------------------------
        for dep in (find_deposits(rb, p) if p.experimental_flags else []):
            a, b = dep["a"], dep["b"]
            y0, x0 = _mid(path, a, b)
            m = (a + b - 1) // 2
            y = y0 + path.normal[m, 0] * dep["t_nm"] / px_nm
            x = x0 + path.normal[m, 1] * dep["t_nm"] / px_nm
            flags.append(Flag("deposit", path.id, path.s_nm[a], path.s_nm[b - 1], y, x, dep["along_nm"],
                              dep["across_nm"], "nm across",
                              "medium" if dep["depth_z"] >= 1.5 * p.deposit_z else "low",
                              f"dense mass {dep['along_nm']:.0f} x {dep['across_nm']:.0f} nm, "
                              f"{dep['depth_z']:.1f} sigma darker than the band"))
        # -- layers -------------------------------------------------------------------------------
        many = rb.extra["layers"] >= p.layer_flag_count
        for a, b in (_run_flags(many, path, p.layer_run_nm) if p.experimental_flags else []):
            y, x = _mid(path, a, b)
            nl = int(np.max(rb.extra["layers"][a:b]))
            flags.append(Flag("multilayer", path.id, path.s_nm[a], path.s_nm[b - 1], y, x,
                              path.s_nm[b - 1] - path.s_nm[a] + ds, nl, "layers", "medium",
                              f"{nl} parallel bands within {p.layer_search_nm:.0f} nm either side"))
        # -- a dark line inside the band --------------------------------------------------------
        margin = p.feature_scale_nm + 8.0
        tt = rb.t_nm[None, :]
        inner = (tt > (rb.left_nm + margin)[:, None]) & (tt < (rb.right_nm - margin)[:, None]) & rb.resolved[:, None]
        zmax = np.where(inner, rb.line_z, -np.inf).max(1)
        for a, b in (_run_flags(zmax >= p.redup_z, path, p.redup_run_nm) if p.experimental_flags else []):
            y, x = _mid(path, a, b)
            flags.append(Flag("reduplication", path.id, path.s_nm[a], path.s_nm[b - 1], y, x,
                              path.s_nm[b - 1] - path.s_nm[a] + ds, float(np.median(zmax[a:b])), "sigma",
                              _confidence(rb, a, b, p), "an extra dark line runs inside the band"))

    # ---- branching --------------------------------------------------------------------------
    for j in trace.junctions:
        pid = j["paths"][0] if j["paths"] else -1
        flags.append(Flag("branching", pid, 0.0, 0.0, j["yx"][0], j["yx"][1], 0.0, j["degree"], "branches",
                          "medium", f"{j['degree']} branches meet here (traces {j['paths']})"))

    # ---- lamellation: the lamina splits into strands that rejoin ---------------------------------
    if p.experimental_flags:
        strands: dict = {}
        for path in trace.paths:
            u, v = path.nodes
            if u is None or v is None or u[0] != "J" or v[0] != "J" or path.length_nm > p.lamellation_max_nm:
                continue
            strands.setdefault(frozenset((u, v)), []).append(path)
        for ends, group in strands.items():
            n = len(group) if len(ends) == 2 else len(group) + 1          # a loop back to one junction is two strands
            if n < 2:
                continue
            mid = np.mean([pth.yx[len(pth.yx) // 2] for pth in group], axis=0)
            longest = max(pth.length_nm for pth in group)
            flags.append(Flag("lamellation", group[0].id, 0.0, 0.0, float(mid[0]), float(mid[1]), longest, n, "strands", "low",
                              f"{n} strands split and rejoin within {longest:.0f} nm (traces {[pth.id for pth in group]})"))

    # ---- gaps between traces ----------------------------------------------------------------
    say("checking gaps between traces", 0.9)
    bridges = find_bridges(img, trace, px_nm, p, prob, mode)
    for br in bridges:
        if not br["is_gap"]:
            continue
        y, x = 0.5 * (br["a_yx"] + br["b_yx"])
        conf = "medium"
        if br["prob"] is not None:
            conf = "high" if br["prob"] < 0.3 else "low"
        flags.append(Flag("gap", br["a_path"], 0.0, 0.0, float(y), float(x), br["length_nm"], br["length_nm"], "nm",
                          conf, f"no band visible between traces {br['a_path']} and {br['b_path']} "
                                f"(band seen over {100 * br['intact']:.0f}% of the stretch)"))

    for i, f in enumerate(flags):
        f.id = i
        f.slice = slice_index
    summary = summarise(sites, flags, trace, bridges, px_nm, p, base, own_median)
    summary["appearance"] = mode
    summary["reference_given"] = bool(p.reference_thickness_nm > 0)
    summary["band_minus_border_grey"] = float(polarity)
    say("done", 1.0)
    return ImageResult(name, px_nm, tuple(img.shape), trace, ribbons, sites, flags, summary, p, bridges,
                       organ, sample, source, slice_index)


def bootstrap_median(sites: pd.DataFrame, block_nm: float, n_boot: int = 400, seed: int = 0):
    """95 % range of the median thickness. Neighbouring points on a membrane are alike, so whole stretches
    of ``block_nm`` are resampled, not single points. Returns (low, high, number of stretches)."""
    if not len(sites):
        return float("nan"), float("nan"), 0
    ok = np.isfinite(sites["thickness_nm"].to_numpy(float))
    if ok.sum() < 3:
        return float("nan"), float("nan"), 0
    sub = sites.loc[ok, ["path_id", "s_nm", "thickness_nm"]]
    key = sub["path_id"].to_numpy() * 100000 + (sub["s_nm"].to_numpy() // max(block_nm, 1.0)).astype(np.int64)
    order = np.argsort(key, kind="stable")
    vals = sub["thickness_nm"].to_numpy(float)[order]
    bounds = np.concatenate([[0], np.nonzero(np.diff(key[order]))[0] + 1, [len(vals)]])
    blocks = [vals[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    nb = len(blocks)
    if nb < 3:
        return float("nan"), float("nan"), nb
    rng = np.random.default_rng(seed)
    meds = [np.median(np.concatenate([blocks[i] for i in rng.integers(nb, size=nb)])) for _ in range(n_boot)]
    lo, hi = np.percentile(meds, (2.5, 97.5))
    return float(lo), float(hi), nb


def summarise(sites: pd.DataFrame, flags: list[Flag], trace: TraceResult, bridges: list[dict], px_nm: float,
              p: Params, reference_nm: float, own_median: float) -> dict:
    s: dict = {"pixel_size_nm": float(px_nm), "n_traces": len(trace.paths)}
    traced = float(sum(pth.length_nm for pth in trace.paths))
    s["traced_length_um"] = traced / 1e3
    th = sites["thickness_nm"].to_numpy(dtype=float) if len(sites) else np.zeros(0)
    ok = np.isfinite(th)
    in_img = sites["in_image"].to_numpy(dtype=bool) if len(sites) else np.zeros(0, bool)
    s["measured_fraction_pct"] = float(100.0 * ok.sum() / max(in_img.sum(), 1))
    if ok.any():
        v = th[ok]
        s["thickness_median_nm"] = float(np.median(v))
        s["thickness_mean_nm"] = float(v.mean())
        s["thickness_harmonic_mean_nm"] = float(len(v) / np.sum(1.0 / v))
        s["thickness_p10_nm"], s["thickness_p90_nm"] = (float(q) for q in np.percentile(v, (10, 90)))
        s["thickness_cv"] = float(v.std() / v.mean()) if v.mean() > 0 else float("nan")
    else:
        for k in ("thickness_median_nm", "thickness_mean_nm", "thickness_harmonic_mean_nm", "thickness_p10_nm",
                  "thickness_p90_nm", "thickness_cv"):
            s[k] = float("nan")
    lo, hi, nb = bootstrap_median(sites, p.window_nm)
    s["thickness_median_ci_low_nm"], s["thickness_median_ci_high_nm"], s["n_independent_windows"] = lo, hi, nb
    s["thickness_reference_nm"] = float(reference_nm) if reference_nm is not None else float("nan")
    s["thickness_resolution_nm"] = float(2.0 * px_nm)       # features below about two pixels cannot be sized
    for col, key in (("rara_left_nm", "rara_nm"), ("densa_nm", "densa_nm")):
        if col in sites and len(sites):
            if col == "rara_left_nm":
                v = np.concatenate([sites["rara_left_nm"].to_numpy(float), sites["rara_right_nm"].to_numpy(float)])
            else:
                v = sites[col].to_numpy(float)
            v = v[np.isfinite(v)]
            s[f"{key}_median"] = float(np.median(v)) if v.size else float("nan")
        else:
            s[f"{key}_median"] = float("nan")
    s["layers_resolved_pct"] = float(100.0 * np.isfinite(sites["densa_nm"].to_numpy(float)).sum() / max(ok.sum(), 1)) \
        if len(sites) and "densa_nm" in sites else 0.0
    s["layers_attempted"] = bool(p.split_layers and px_nm <= p.rara_max_px_nm)

    gaps = [f for f in flags if f.kind == "gap"]
    unc = [f for f in flags if f.kind == "uncertain_gap"]
    gap_len = float(sum(f.length_nm for f in gaps))
    unc_len = float(sum(f.length_nm for f in unc))
    in_trace_gap = float(sum(f.length_nm for f in gaps if f.s1_nm > f.s0_nm))
    intact = max(traced - in_trace_gap, 0.0)
    total = intact + gap_len
    s["continuity_pct"] = float(100.0 * intact / total) if total > 0 else float("nan")
    s["continuity_lower_bound_pct"] = float(100.0 * max(intact - unc_len, 0.0) / total) if total > 0 else float("nan")
    s["n_gaps"] = len(gaps)
    s["n_possible_gaps"] = len(unc)
    s["gap_length_total_nm"] = gap_len
    s["gap_length_median_nm"] = float(np.median([f.length_nm for f in gaps])) if gaps else float("nan")
    s["gaps_per_10um"] = float(len(gaps) / (total / 1e4)) if total > 0 else float("nan")
    s["bridged_detector_misses"] = int(sum(1 for b in bridges if not b["is_gap"]))
    for kind in FLAG_KINDS:
        s[f"n_{kind}"] = int(sum(1 for f in flags if f.kind == kind))
    if len(sites) and "layers" in sites:
        lay = sites["layers"].to_numpy()
        s["length_two_layers_pct"] = float(100.0 * np.mean(lay == 2))
        s["length_three_plus_layers_pct"] = float(100.0 * np.mean(lay >= 3))
        s["max_layers"] = int(lay.max())
    if len(sites) and "tortuosity" in sites:
        s["tortuosity_median"] = float(np.nanmedian(sites["tortuosity"]))
        s["curvature_abs_median_rad_per_um"] = float(np.nanmedian(np.abs(sites["curvature_rad_per_um"])))
    s["own_thickness_median_nm"] = float(own_median)
    return s
