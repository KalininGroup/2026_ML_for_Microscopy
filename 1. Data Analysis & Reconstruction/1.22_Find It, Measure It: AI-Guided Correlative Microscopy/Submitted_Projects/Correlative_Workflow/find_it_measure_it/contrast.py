"""Contrast of SE and BSD composition (design, 7.5): per band, how much of the response composition and
relief explain alone and together, out of fit, with the label per band and per feature.

The predictors are the k composition columns and |∇h| and ∇²h from the AFM height. Everything comes from
block sums over the domain's checkerboard: even blocks fit, odd ones evaluate, and the draws redo the sums
with replacement.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi
from scipy.special import softmax

from find_it_measure_it import geometry
from find_it_measure_it.geometry import PIT_DILATION_UM, N_BOOT, N_CHECKERBOARD, even_blocks, checkerboard
from find_it_measure_it.imaging import band_pass
from find_it_measure_it.core import Channel, Scene, Evidence, state_from_fraction, format_number
from find_it_measure_it.registration import on_grid
from find_it_measure_it.sensors.afm import height_nm

if TYPE_CHECKING:  # the pipeline imports this module to build STAGES; importing the pipeline here would create a cycle
    from find_it_measure_it.features import Feature
    from find_it_measure_it.pipeline import Context

BANDS_UM = geometry.BANDS_UM + ((1.115, 3.345),)  # the fourth band: the brass EDS (0.444 µm) only applies to it
EROSION_PX = 3  # the domain loses 3 px of border: the gradient and band-pass do not read outside it
MIN_FREQUENCY = 0.70  # fraction of draws with the same label
NULL_QUANTILE = 95
LABELS = ("composition", "relief", "both", "undecidable")
RELIEF = ["|∇h|", "∇²h"]
IDS = np.arange(N_CHECKERBOARD**2)  # the checkerboard blocks


def relief_predictors(h_nm: np.ndarray, px_um: float) -> np.ndarray:
    """(2, y, x): |∇h| from np.gradient and ∇²h from ndi.laplace ÷ px², with height in nm and pixel in µm.
    NaN in the height becomes the median beforehand so it does not spread through the differences, and returns
    to NaN afterwards."""
    ok = np.isfinite(h_nm)
    h = np.where(ok, h_nm, np.median(h_nm[ok]))
    gy, gx = np.gradient(h, px_um)
    return np.where(ok, np.stack([np.hypot(gy, gx), ndi.laplace(h) / px_um**2]), np.nan)


def _parts(R: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(composition-unique, relief-unique, shared) in each draw: shared is the remainder of the full."""
    uc, ur = R["full"] - R["without composition"], R["full"] - R["without relief"]
    return uc, ur, R["full"] - uc - ur


def label(R: dict[str, np.ndarray], eps: float, composition_applies: bool = True, relief_applies: bool = True) -> dict:
    """The label by the unique parts exceeding ε in each of the N_BOOT draws: 'composition', 'relief', 'both',
    or 'none'. The most frequent wins; it becomes 'undecidable' if that is 'none' or if the frequency falls
    below MIN_FREQUENCY. The part that does not apply does not count. The parts come from draw 0, and the
    not-separable warning also: shared exceeds ε and is not less than any of the uniques."""
    uc, ur, sh = _parts(R)
    c, r = (uc > eps) & composition_applies, (ur > eps) & relief_applies
    by_draw = np.where(c & r, "both", np.where(c, "composition", np.where(r, "relief", "none")))[1:]
    names, n = np.unique(by_draw, return_counts=True)
    most_common, freq = str(names[n.argmax()]), float(n.max() / n.sum())
    return {
        "label": "undecidable" if most_common == "none" or freq < MIN_FREQUENCY else most_common,
        "freq": freq,
        "unique_composition": float(uc[0]),
        "unique_relief": float(ur[0]),
        "shared": float(sh[0]),
        "not_separable": bool(sh[0] > eps and sh[0] >= max(uc[0], ur[0])),
    }


def _sums(y: np.ndarray, X: np.ndarray, m: np.ndarray) -> dict[str, np.ndarray]:
    """Σxxᵀ (block, p, p), Σxy (block, p), and Σy² (block,) for each checkerboard block of m.shape,
    over the pixels of m."""
    b, x, yy = checkerboard(m.shape)[m], X[m], y[m]
    p = x.shape[1]
    total = lambda w: np.bincount(b, w, minlength=IDS.size)
    G = np.stack([total(x[:, i] * x[:, j]) for i in range(p) for j in range(p)], -1).reshape(-1, p, p)
    return {"G": G, "h": np.stack([total(x[:, i] * yy) for i in range(p)], -1), "s": total(yy * yy)}


def _draws(rng: np.random.Generator, ids: np.ndarray) -> np.ndarray:
    """(1 + N_BOOT, len(ids)): draw 0 with each block once, and the N_BOOT with replacement."""
    return np.vstack([ids, rng.choice(ids, (N_BOOT, ids.size))])


def _per_draw(S: dict[str, np.ndarray], drawn: np.ndarray) -> dict[str, np.ndarray]:
    """The sums for each draw: the sum of the sums of the drawn blocks."""
    return {c: v[drawn].sum(1) for c, v in S.items()}


def _coef(T: dict[str, np.ndarray], cols: list[int]) -> np.ndarray:
    """(draw, len(cols)): least squares without intercept from the sums T of each draw."""
    return np.linalg.solve(T["G"][:, cols][:, :, cols], T["h"][:, cols][..., None])[..., 0]


def _r2(E: dict[str, np.ndarray], b: np.ndarray, cols: list[int]) -> np.ndarray:
    """Uncentered R², 1 − SSE ÷ Σy², of coefficients b on columns cols, from the sums E of each draw:
    the band-pass already removes the mean."""
    G, h = E["G"][:, cols][:, :, cols], E["h"][:, cols]
    sse = E["s"] - 2 * np.einsum("di,di->d", b, h) + np.einsum("di,dij,dj->d", b, G, b)
    return 1 - sse / E["s"]


def _decompose(y: np.ndarray, X: np.ndarray, m: np.ndarray, k: int, nr: int, seed: int) -> dict[str, np.ndarray]:
    """R² of the full, without composition and without relief, fitted on even blocks and evaluated on odd blocks,
    in draw 0 and the N_BOOT. Without one of the terms, the fit without it is the full itself, and its unique
    part is 0."""
    S = _sums(y, X, m)
    rng = np.random.default_rng(seed)
    fit = _draws(rng, IDS[even_blocks(IDS)])
    T, E = _per_draw(S, fit), _per_draw(S, _draws(rng, IDS[~even_blocks(IDS)]))
    cc, cr = list(range(k)), list(range(k, k + nr))
    r2 = lambda cols: _r2(E, _coef(T, cols), cols) if cols else np.zeros(N_BOOT + 1)
    R = {"full": r2(cc + cr)}
    R["without composition"] = r2(cr) if k else R["full"]
    R["without relief"] = r2(cc) if nr else R["full"]
    return R


def _rolled(X: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The null control: predictors rolled by (ny ÷ 2, nx ÷ 3) within the box, and the mask where the domain
    holds in both positions."""
    step = (m.shape[0] // 2, m.shape[1] // 3)
    return np.roll(X, step, (0, 1)), m & np.roll(m, step, (0, 1))


def _eps(R_null: dict[str, np.ndarray], k: int, nr: int) -> float:
    """The NULL_QUANTILE percentile of the unique parts that apply, over the 1 + N_BOOT draws of the null
    control."""
    uc, ur, _ = _parts(R_null)
    return float(np.percentile(np.concatenate([u for u, n in ((uc, k), (ur, nr)) if n]), NULL_QUANTILE))


def _bounding_box(mask: np.ndarray) -> tuple[slice, slice]:
    """Bounding box of the mask as slices."""
    ys, xs = np.nonzero(mask)
    return slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)


def _in_band(a: np.ndarray, m: np.ndarray, px_um: float, band_um: tuple[float, float]) -> np.ndarray:
    """a, already in the box, band-passed from σ1 to σ2 in grid pixels, with the domain mask m."""
    return band_pass(a, m, band_um[0] / px_um, band_um[1] / px_um)


def _columns(
    comps, h_nm: np.ndarray | None, sl: tuple[slice, slice], m: np.ndarray, px_um: float, band_um: tuple[float, float]
) -> np.ndarray:
    """(y, x, p) in the box: the k composition columns and, with height, |∇h| and ∇²h, all band-passed.
    The gradient comes from the whole grid, before cropping."""
    cols = list(comps) + ([] if h_nm is None else list(relief_predictors(h_nm, px_um)))
    return np.stack([_in_band(c[sl], m, px_um, band_um) for c in cols], -1)


def _contrast_in_band(yb: np.ndarray, X: np.ndarray, m: np.ndarray, k: int, nr: int, seed: int) -> dict:
    """The contrast of a response in a band, with y and predictors already band-passed in the box."""
    R = _decompose(yb, X, m, k, nr, seed)
    eps = _eps(_decompose(yb, *_rolled(X, m), k, nr, seed), k, nr)
    interval = lambda v: tuple(np.percentile(v[1:], [5, 95]).tolist())
    uc, ur, sh = _parts(R)
    return {
        **label(R, eps, k > 0, nr > 0),
        "r2": R,
        "residual": float(1 - R["full"][0]),
        "eps": eps,
        "intervals": {
            "full": interval(R["full"]),
            "unique_composition": interval(uc),
            "unique_relief": interval(ur),
            "shared": interval(sh),
        },
    }


def band_contrast(
    y: np.ndarray,
    comps: np.ndarray,
    h_nm: np.ndarray | None,
    mask: np.ndarray,
    px_um: float,
    band_um: tuple[float, float],
    seed: int = 0,
) -> dict:
    """R² of response y by the k composition columns of comps (k, y, x) and by the relief from h_nm, in the
    band, with the domain in the mask; h_nm None: relief does not apply in this band. Returns `label` plus
    r2, residual, intervals (5th and 95th percentiles of the N_BOOT draws), and ε, the NULL_QUANTILE
    percentile of unique parts with shifted predictors."""
    sl = _bounding_box(mask)
    m = mask[sl]
    return _contrast_in_band(
        _in_band(y[sl], m, px_um, band_um),
        _columns(comps, h_nm, sl, m, px_um, band_um),
        m,
        len(comps),
        0 if h_nm is None else 2,
        seed,
    )


def feature_band(area_um2: float, elongation: float, bands: list[tuple[float, float]]) -> tuple[float, float]:
    """The band with σ1 ≤ semi-axis < σ2, using the minor semi-axis of the equivalent ellipse,
    √(area ÷ (π × elongation)); below the thinnest, the thinnest, and above the thickest, the thickest."""
    r = np.sqrt(area_um2 / (np.pi * elongation))
    return next((f for f in bands if f[0] <= r < f[1]), bands[0] if r < bands[0][0] else bands[-1])


def _in_window(
    yb: np.ndarray, X: np.ndarray, m: np.ndarray, W: np.ndarray, k: int, nr: int, seed: int
) -> dict[str, np.ndarray]:
    """The three R² in window W: the full model fitted on even blocks outside it, in each draw, and evaluated
    on it with those fixed coefficients; the without composition and without relief zero out the term
    coefficients."""
    T = _per_draw(_sums(yb, X, m & ~W), _draws(np.random.default_rng(seed), IDS[even_blocks(IDS)]))
    J = {c: np.repeat(v.sum(0)[None], N_BOOT + 1, 0) for c, v in _sums(yb, X, W).items()}
    all_columns = list(range(k + nr))
    b = _coef(T, all_columns)
    rel = np.arange(k + nr) >= k  # the relief columns
    R = {"full": _r2(J, b, all_columns)}
    R["without composition"] = _r2(J, b * rel, all_columns) if k else R["full"]
    R["without relief"] = _r2(J, b * ~rel, all_columns) if nr else R["full"]
    return R


def _window(feature: np.ndarray, px_um: float, band_um: tuple[float, float]) -> np.ndarray:
    """The feature dilated by round(σ2 ÷ px) pixels."""
    return ndi.binary_dilation(feature, iterations=round(band_um[1] / px_um))


def _contrast_in_window(
    yb: np.ndarray, X: np.ndarray, m: np.ndarray, W: np.ndarray, k: int, nr: int, band_eps: float, seed: int
) -> dict:
    """The label of a window W inside domain m, with y and predictors already band-passed in the box.
    ε is the larger between the null control in the same window and the band one; with no null pixel in the
    window, the band one."""
    Xn, mn = _rolled(X, m)
    eps = band_eps
    if (W & mn).any():
        eps = max(_eps(_in_window(yb, Xn, mn, W & mn, k, nr, seed), k, nr), band_eps)
    return {**label(_in_window(yb, X, m, W, k, nr, seed), eps, k > 0, nr > 0), "eps": eps, "window_px": int(W.sum())}


def feature_contrast(y, comps, h_nm, mask, px_um, band_um, feature: np.ndarray, band_eps: float, seed: int = 0) -> dict:
    """The label of a feature (mask on the grid) in its band, with the `band_contrast` model. The window is
    the feature dilated by round(σ2 ÷ px), inside the domain, too small to refit. Returns `label` plus ε and
    window_px."""
    sl = _bounding_box(mask)
    m = mask[sl]
    return _contrast_in_window(
        _in_band(y[sl], m, px_um, band_um),
        _columns(comps, h_nm, sl, m, px_um, band_um),
        m,
        _window(feature, px_um, band_um)[sl] & m,
        len(comps),
        0 if h_nm is None else 2,
        band_eps,
        seed,
    )


def _required_on_grid(scene: Scene, frame: list[str], channel: Channel, grid: str) -> np.ndarray:
    """`on_grid` of a channel required by the contrast in the frame: the height and composition maps."""
    v = on_grid(scene, frame, channel)
    if v is None:
        raise ValueError(f"{channel.name} is not in the frame of {grid} and has no bridge to it: missing registration")
    return v


def _composition(
    scene: Scene, mat: dict, frame: list[str], grid: str
) -> tuple[list[str], list[np.ndarray], str | None]:
    """(column names, maps on the grid, reason for 'not applicable'), from the materials output, without looking
    at the sample: with `fractions`, the fractions minus the first, which is the reference; with `logv`, the
    posterior of each class minus the first, softmax of logv + log weights."""
    channel = mat["channel"]
    if not channel.startswith("eds"):
        return [], [], f"the material comes from {channel}, which does not measure composition"
    if mat.get("fractions") is not None:
        maps = list(mat["fractions"][1:])
    elif mat["logv"] is not None:
        z = np.stack([mat["logv"][c] + np.log(mat["weights"][c]) for c in mat["classes"]])
        maps = list(softmax(z, axis=0)[1:])
    else:
        return [], [], f"a single class in {channel}"
    c = scene.channels[channel]
    return (
        mat["classes"][1 : 1 + len(maps)],
        [_required_on_grid(scene, frame, replace(c, data=a), grid) for a in maps],
        None,
    )


def _mask_on_grid(scene: Scene, frame: list[str], f: Feature) -> np.ndarray | None:
    """The mask of a feature on the frame grid (> 0.5); None without a bridge from its channel to the frame."""
    v = on_grid(scene, frame, replace(scene.channels[f.channel], data=f.mask.astype(float)))
    return None if v is None else v > 0.5


def _band_reason(s1: float, pixels: dict[str, float]) -> str:
    """The 'not applicable' reason of a band: the pixels above σ1."""
    above = [f"{name} ({format_number(p, 4)} µm)" for name, p in pixels.items() if s1 < p]
    return f"σ1 of {format_number(s1)} µm below the " + (
        above[0] if len(above) == 1 else ", ".join(above[:-1]) + " and " + above[-1]
    )


def contrast_stage(ctx: Context) -> None:
    """Decomposes the contrast of each configured response by band and labels the catalog features; the result,
    with the ledger, goes to results['contrast']."""
    scene, cfg = ctx.scene, ctx.cfg.contrast
    frame = ctx.cfg.frame(cfg.grid)
    px = scene.channels[cfg.grid].px_um[0]
    no_bridge = lambda name: f"{name} is not in the frame of {cfg.grid} and has no bridge to it"
    not_applicable: dict[str, str] = {}

    height = scene.channels[cfg.height]
    h = _required_on_grid(scene, frame, replace(height, data=height_nm(height), unit="nm"), cfg.grid)
    ys = {}
    for r in cfg.responses:
        v = on_grid(scene, frame, scene.channels[r])
        if v is None:
            not_applicable[r] = no_bridge(r)
        else:
            ys[r] = v
    mat = ctx.results["materials"]
    names, comps, reason = _composition(scene, mat, frame, cfg.grid)
    if reason:
        not_applicable["composition"] = reason

    features = ctx.results["feature_objects"]
    features_on_grid = [_mask_on_grid(scene, frame, f) for f in features]
    pit = np.zeros(h.shape, bool)
    for f, g in zip(features, features_on_grid):
        if f.kind == "pit":
            if g is None:
                raise ValueError(f"pit in channel {f.channel}, without a bridge to the frame of {cfg.grid}")
            pit |= g
    pit = ndi.binary_dilation(pit, iterations=max(1, round(PIT_DILATION_UM / px)))  # as in geometry_stage
    domain = np.logical_and.reduce([np.isfinite(a) for a in [h, *ys.values(), *comps]]) & ~pit
    domain = ndi.binary_erosion(domain, iterations=EROSION_PX)

    pixels = {"grid": px, "height": max(height.px_um)}
    if comps:
        pixels["composition"] = max(scene.channels[mat["channel"]].px_um)
    apply = {
        band: {
            "composition": bool(comps) and band[0] >= px and band[0] >= pixels["composition"],
            "relief": band[0] >= px and band[0] >= pixels["height"],
        }
        for band in BANDS_UM
    }
    applicable = [band for band in BANDS_UM if any(apply[band].values())]

    reasons, band_of = {}, {}
    for i, (f, g) in enumerate(zip(features, features_on_grid)):
        if f.kind == "pit":
            reasons[i] = "pit: outside the contrast domain"
        elif g is None:
            reasons[i] = no_bridge(f.channel)
        elif not (g & domain).any():
            reasons[i] = "outside the contrast domain"
        else:
            band_of[i] = feature_band(f.area_um2, f.elongation, applicable)

    sl = _bounding_box(domain)
    m = domain[sl]
    bands, ledger, by_feature = [], [], {}
    for band in BANDS_UM:
        s1, s2 = band
        if band not in applicable:
            reason = _band_reason(s1, pixels)
            not_applicable[f"band {format_number(s1)} to {format_number(s2)} µm"] = reason
            bands += [{"response": r, "band_um": band, "applies": False, "reason": reason} for r in ys]
            continue
        ap = apply[band]
        k, nr = len(comps) if ap["composition"] else 0, 2 if ap["relief"] else 0
        X = _columns(comps[:k], h if nr else None, sl, m, px, band)
        windows = {i: _window(features_on_grid[i], px, band)[sl] & m for i, fx in band_of.items() if fx == band}
        for r, y in ys.items():
            yb = _in_band(y[sl], m, px, band)
            o = _contrast_in_band(yb, X, m, k, nr, 0)
            bands.append({"response": r, "band_um": band, "applies": dict(ap), **o})
            test = (
                f"R² without intercept on odd blocks; ε {format_number(o['eps'], 4)} with the predictors shifted; "
                f"label in {format_number(o['freq'], 2)} of the draws"
            )
            if o["not_separable"]:
                test += "; shared part not separable"
            # channel → unique part of the variance; the shared and residual are not from a channel and stay in the band
            contrib = {mat["channel"]: o["unique_composition"]} if k else {}
            if nr:
                contrib[cfg.height] = o["unique_relief"]
            ledger.append(
                Evidence(
                    f"contrast of {r} between {format_number(s1)} and {format_number(s2)} µm: {o['label']}",
                    o["label"],
                    o["intervals"]["full"],
                    contrib,
                    s2,
                    test,
                    "undecidable" if o["label"] == "undecidable" else state_from_fraction(o["freq"]),
                )
            )
            for i, W in windows.items():
                by_feature[i, r] = _contrast_in_window(yb, X, m, W, k, nr, o["eps"], 0)

    feature_output = []
    field_names = ("label", "freq", "eps", "unique_composition", "unique_relief", "shared")
    for i, f in enumerate(features):
        base = {"index": i, "kind": f.kind, "channel": f.channel}
        if i in reasons:
            feature_output.append({**base, "not_applicable": reasons[i]})
            continue
        feature_output += [
            {**base, "response": r, "band_um": band_of[i], **{c: by_feature[i, r][c] for c in field_names}} for r in ys
        ]
    ctx.results["contrast"] = {
        "grid": cfg.grid,
        "domain_px": int(domain.sum()),
        "predictors": {"composition": names, "relief": RELIEF},
        "bands": bands,
        "features": feature_output,
        "not_applicable": not_applicable,
        "ledger": ledger,
    }
