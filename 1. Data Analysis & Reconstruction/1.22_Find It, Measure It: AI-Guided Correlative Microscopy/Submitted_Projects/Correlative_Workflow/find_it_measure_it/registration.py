"""Registration between channels: exhaustive coarse search, block affine validated out-of-fit, Gaussian distribution
of parameters and state by block agreement.

The µm of pixel (i, j) is (i · dy, j · dx), with origin at the center of pixel (0, 0); Transform.A maps moving µm to
fixed µm.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.imaging import peak_width, masked_ncc, band_pass, pearson, peaks, subpixel, peak_z
from find_it_measure_it.core import (
    Channel,
    Scene,
    EvidenceState,
    Evidence,
    Transform,
    state_from_fraction,
    format_number,
)
from find_it_measure_it.shadow import register_eds_by_shadow

if TYPE_CHECKING:  # the pipeline imports this module to build STAGES; importing the pipeline here would create a cycle
    from find_it_measure_it.pipeline import Context

SCALES = [0.98, 0.99, 1.0, 1.01, 1.02]  # around the metadata scale
ROTATIONS_DEG = list(np.arange(-3.0, 3.01, 0.5))  # ±3°
SEARCH_BAND = (1.5, 20.0)  # σ in px, as in studies/probe_rigor.py
BLOCK_BAND = (1.5, 12.0)  # σ in px
COARSE_SIDE = 256  # px of the side of the reduced level of the coarse search
BLOCK_RADIUS = 30  # px of search around each block


def _rotation(degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _mask(c: Channel, physics: str) -> np.ndarray:
    """For the 'height' physics the pit appears on both sides, 80 nm below the median and dilated by 1 µm: with about
    390 nm against 10 nm of the scratches, it would dominate the correlation."""
    if physics != "height":
        return c.mask
    pit = np.where(c.mask, c.data, np.inf) < np.median(c.data[c.mask]) - 0.08
    return c.mask & ~ndi.binary_dilation(pit, iterations=max(1, round(1.0 / min(c.px_um))))


def _working_grid(
    fixed: Channel, moving: Channel, physics: str, k: int | None = None, sign: int = 1
) -> tuple[Channel, int]:
    """The fixed on the working grid: its own reduced by integer k. Without k, k is how many times the moving is
    coarser, to avoid measuring on a grid finer than the coarsest channel; with k, the caller's grid applies, as a
    single grid for two scale hypotheses of the moving. Reduces by smoothing with σ = k/2 and taking every k-th pixel,
    which keeps pixel 0 at µm 0. Data are multiplied by the sign and are 0 outside the mask."""
    m = _mask(fixed, physics)
    a = np.where(m, sign * fixed.data, 0.0)
    k = max(1, int(min(moving.px_um) / max(fixed.px_um))) if k is None else k
    if k > 1:
        a, m = _masked_smooth(a, m, k / 2)[::k, ::k], m[::k, ::k]
    return replace(fixed, data=a, mask=m, px_um=tuple(np.array(fixed.px_um) * k)), k


def _masked_smooth(a: np.ndarray, m: np.ndarray, sigma) -> np.ndarray:
    """Gaussian mean of σ px (one per axis, or a single one) weighted by the mask: `a` is 0 outside it, and dividing by
    the smoothed mask prevents those zeros from pulling the mean down at the border."""
    g = lambda u: ndi.gaussian_filter(u, sigma)
    return g(a) / np.maximum(g(m.astype(float)), 1e-6)


def resample(moving: Channel, t: Transform, fixed: Channel, order: int = 1) -> np.ndarray:
    """2D data of the moving on the fixed grid: each fixed pixel goes to the moving by t.inverse(). NaN outside the
    coverage or mask of the moving."""
    inv = t.inverse().A
    p = np.indices(fixed.data.shape[:2], dtype=float) * np.array(fixed.px_um)[:, None, None]
    q = (np.tensordot(inv[:, :2], p, 1) + inv[:, 2, None, None]) / np.array(moving.px_um)[:, None, None]
    v = ndi.map_coordinates(np.where(moving.mask, moving.data, 0.0), q, order=order, cval=0.0)
    ok = ndi.map_coordinates(moving.mask.astype(float), q, order=1, cval=0.0) > 0.999
    return np.where(ok, v, np.nan)


def bridge_to_frame(scene: Scene, frame: list[str], name: str) -> tuple[str, Transform] | None:
    """The bridge that takes channel `name` to a frame: the first scene.transforms[(f, name)] with f in the frame
    order, along with that f; None without a bridge. With two bridges to the same channel (the wire AFM), the one from
    whoever comes first wins."""
    return next(((f, scene.transforms[(f, name)]) for f in frame if (f, name) in scene.transforms), None)


def on_grid(scene: Scene, frame: list[str], channel: Channel) -> np.ndarray | None:
    """2D data of the channel on the frame grid (`SampleConfig.frame`: the grid and channels of the same acquisition),
    NaN outside coverage or mask. Frame channel: its own data. Outside it: via the bridge of `bridge_to_frame`; if the
    channel is k times finer than the grid on an axis, first smooth on that axis with σ = k/2 px of the channel, as
    `_working_grid` when reducing. No bridge to the frame: None. The channel can be derived (dataclasses.replace with
    other data): the name selects the bridge."""
    if channel.name in frame:
        return np.where(channel.mask, channel.data, np.nan)
    bridge = bridge_to_frame(scene, frame, channel.name)
    if bridge is None:
        return None
    f, t = bridge
    k = np.array(scene.channels[f].px_um) / np.array(channel.px_um)
    if (k > 1).any():
        sigma = np.where(k > 1, k / 2, 0.0)  # the σ 0 axis is not filtered
        channel = replace(channel, data=_masked_smooth(np.where(channel.mask, channel.data, 0.0), channel.mask, sigma))
    return resample(channel, t, scene.channels[f])


def _on_frame(moving: Channel, M: np.ndarray, px) -> tuple[np.ndarray, np.ndarray]:
    """The moving placed by linear map M on a grid of step px that contains it. Pixel q of that grid is at q · px + b0
    µm of the fixed, up to translation; returns the data (NaN outside) and b0."""
    h, w = moving.data.shape
    corners = (np.array([[0, 0], [0, w - 1], [h - 1, 0], [h - 1, w - 1]]) * np.array(moving.px_um)) @ M.T
    b0 = corners.min(0)
    n = tuple(np.ceil((corners.max(0) - b0) / px).astype(int) + 1)
    frame = Channel("frame", np.empty(n), np.ones(n, bool), tuple(px), moving.unit, {})
    return resample(moving, Transform("frame", moving.name, np.c_[M, -b0], np.zeros((6, 6)), {}), frame), b0


def _in_block_band(placed: np.ndarray) -> np.ndarray:
    """A channel placed on the working grid (NaN outside) in the block band-pass filter."""
    return band_pass(np.nan_to_num(placed), np.isfinite(placed), *BLOCK_BAND)


def _preparation(scene: Scene, t: Transform) -> tuple[Channel, int, Channel, np.ndarray, list[np.ndarray], np.ndarray]:
    """What blocks and out-of-fit scores share: the working grid and its k; the moving with the physics mask; in the
    block band-pass, the working fixed and the moving channels placed by t (the moving and the confirming one); and the
    common part where the fixed and placed channels are valid."""
    physics, confirming = t.diag["physics"], t.diag["confirming"]
    working, k = _working_grid(
        scene.channels[t.fixed], scene.channels[t.moving], physics, t.diag["working_k"], t.diag["sign"]
    )
    moving_channels = [
        replace(c, mask=_mask(c, physics))
        for c in [scene.channels[t.moving]] + ([scene.channels[confirming]] if confirming else [])
    ]
    placed_channels = [resample(c, t, working) for c in moving_channels]
    common = working.mask & np.logical_and.reduce([np.isfinite(p) for p in placed_channels])
    return (
        working,
        k,
        moving_channels[0],
        band_pass(working.data, working.mask, *BLOCK_BAND),
        [_in_block_band(p) for p in placed_channels],
        common,
    )


def _blocks(t: Transform, preparation: tuple, n: int) -> list[dict]:
    """Local shift of each block of an n × n grid over the common part, in fixed µm: where the block of the moving,
    placed by t, matches the fixed. With a confirming channel, also measured there: the difference removes the
    systematic offset (which remains that of the moving) and gives the block noise. Without it, the noise is the margin.
    The block deviation combines the noise and the peak width in quadrature. preparation is the _preparation of t."""
    working, k, _, Fb, Gb, common = preparation
    px = np.array(working.px_um)
    ys, xs = np.nonzero(common)
    y0, x0 = int(ys.min()), int(xs.min())
    hy, wx = (int(ys.max()) + 1 - y0) // n, (int(xs.max()) + 1 - x0) // n
    blocks, estimates = [], []
    for i in range(n):
        for j in range(n):
            sy, sx = slice(y0 + i * hy, y0 + (i + 1) * hy), slice(x0 + j * wx, x0 + (j + 1) * wx)
            mk = common[sy, sx]
            if mk.mean() < 0.5:
                continue
            win = (
                slice(max(0, sy.start - BLOCK_RADIUS), sy.stop + BLOCK_RADIUS),
                slice(max(0, sx.start - BLOCK_RADIUS), sx.stop + BLOCK_RADIUS),
            )
            a0, c0 = -(mk.shape[0] - 1), -(mk.shape[1] - 1)
            e = []
            for G in Gb:
                r = masked_ncc(Fb[win], np.where(mk, G[sy, sx], 0.0), working.mask[win], mk, 0.95)
                ((py, qx, _),) = peaks(r, a0, c0, n=1)
                dy, dx = subpixel(r, py - a0, qx - c0)
                e.append(
                    (
                        py + dy + win[0].start - sy.start,
                        qx + dx + win[1].start - sx.start,
                        peak_width(r, py - a0, qx - c0),
                    )
                )
            estimates.append(e)
            blocks.append(
                {
                    "lines": [sy.start * k, sy.stop * k],
                    "columns": [sx.start * k, sx.stop * k],
                    "is_even": (i + j) % 2 == 0,
                    "center_um": [(sy.start + sy.stop - 1) / 2 * px[0], (sx.start + sx.stop - 1) / 2 * px[1]],
                }
            )
    estimates = np.array(estimates)  # (block, channel, [dy, dx, width]) in working px
    if t.diag["confirming"]:
        var = estimates[:, 0, :2] - estimates[:, 1, :2]
        var -= var.mean(0)
        shifts, noise = estimates[:, 0, :2] - var / 2, np.hypot(*var.T) / np.sqrt(2)
    else:
        shifts, noise = estimates[:, 0, :2], np.full(len(estimates), t.diag["margin_um"] / px.mean())
    for b, d, s in zip(blocks, shifts, np.hypot(estimates[:, :, 2].max(1), noise)):
        b["shift_um"], b["sigma_um"] = (d * px).tolist(), float(s * px.mean())
    return blocks


def _fit(blocks: list[dict], sel: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Local affine by weighted least squares with weight 1/σ²: shift = t0 + G · center. Returns coefficients (3 × 2,
    [t0; Gᵀ]) and the covariance of each column, inflated by the reduced χ² when blocks spread more than the σ."""
    X = np.array([[1.0, *b["center_um"]] for b in blocks])[sel]
    Y = np.array([b["shift_um"] for b in blocks])[sel]
    w = 1 / np.array([b["sigma_um"] for b in blocks])[sel, None]
    cf = np.linalg.lstsq(X * w, Y * w, rcond=None)[0]
    chi2 = (((Y - X @ cf) * w) ** 2).sum(0) / max(len(Y) - 3, 1)
    base = np.linalg.pinv((X * w).T @ (X * w))
    return cf, [base * max(1.0, c) for c in chi2]


def _affine(A: np.ndarray, cf: np.ndarray) -> np.ndarray:
    """Composes with A the fitted local affine: fixed µm = (I + G)(A · p) + t0."""
    IG = np.eye(2) + cf[1:].T
    return np.c_[IG @ A[:, :2], IG @ A[:, 2] + cf[0]]


def _validate(blocks: list[dict]) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit on even blocks and evaluation on odd, and vice versa. Marks in each block whether it is within 2 deviations
    of the fit of the others; returns the fraction that agrees and the fits of even and odd."""
    is_even = np.array([b["is_even"] for b in blocks])
    fits = []
    for subset in (is_even, ~is_even):
        cf = _fit(blocks, subset)[0]
        for b, a in zip(blocks, subset):
            if not a:
                res = np.array(b["shift_um"]) - np.array([1.0, *b["center_um"]]) @ cf
                b["agrees"] = bool(np.hypot(*res) <= 2 * b["sigma_um"])
        fits.append(cf)
    return float(np.mean([b["agrees"] for b in blocks])), fits[0], fits[1]


def _held_out_scores(
    t: Transform, preparation: tuple, blocks: list[dict], cf_even: np.ndarray, cf_odd: np.ndarray
) -> dict[str, float]:
    """Out-of-fit correlation of the rigid t and the block affine. For each parity, the Pearson between the working
    fixed and the placed moving, both in the block band-pass, only on the common part of the blocks of that parity.
    Rigid uses t.A; affine uses the fit on the other parity; both count the same pixels. The score of each is the mean
    of the two parities. preparation is the _preparation of t."""
    working, k, moving, Fb, Gb, common = preparation
    held_out = []
    for is_even, cf in ((True, cf_odd), (False, cf_even)):
        region = np.zeros_like(common)
        for b in blocks:
            if b["is_even"] == is_even:  # lines and columns in full fixed px
                region[b["lines"][0] // k : b["lines"][1] // k, b["columns"][0] // k : b["columns"][1] // k] = True
        placed = resample(moving, replace(t, A=_affine(t.A, cf)), working)
        m = common & region & np.isfinite(placed)
        held_out.append([pearson(Fb, Gb[0], m), pearson(Fb, _in_block_band(placed), m)])
    rigid, affine = np.mean(held_out, axis=0)
    return {"rigid": float(rigid), "affine": float(affine)}


def block_agreement(scene: Scene, t: Transform, n_blocks=4) -> float:
    """Fraction of out-of-fit blocks whose local shift is within 2 deviations of the affine fitted on the others."""
    return _validate(_blocks(t, _preparation(scene, t), n_blocks))[0]


def register_pair(
    scene: Scene,
    fixed: str,
    moving: str,
    physics: str,
    scales: list[float],
    rotations_deg: list[float],
    rng: np.random.Generator,
    confirming: str | None = None,
    margin_um: float | None = None,
    working_k: int | None = None,
    sign: int = 1,
) -> Transform:
    """Registers moving to fixed in three stages.

    1. Exhaustive coarse search in scale × rotation × translation by masked correlation of band-pass images, on a
       reduced level. The best (scale, rotation) is redone on the working grid, which gives translation, z, the
       runner-up and the width; and on each half (columns) of the moving, giving z_halves and half_difference_um.
    2. Block affine 4 × 4 on top of the rigid, weighted by each block's deviation; covariance comes from their
       dispersion.
    3. Out-of-fit validation: fit on even blocks and evaluation on odd, and vice versa. The agreement tells whether
       local shifts fit an affine and gives the state. The choice comes from the correlation (_held_out_scores): the
       affine of all blocks is adopted only if its score is strictly above the rigid's; otherwise, tie included,
       rigid stays. diag["r_outside"] stores the two scores and diag["affine_adopted"], the choice.
    The covariance is that of the affine fitted on all blocks, in both cases: it says how well the linear part is
    known from the blocks, and that also holds for the rigid.

    Without a confirming channel, the block deviation uses margin_um (default: one pixel of the coarsest grid, the
    working or the moving) and diag["single_estimate"] becomes true.
    working_k fixes the reduction factor of the fixed (_working_grid). sign multiplies the fixed: the sign between an
    element map and height is a hypothesis, and the caller compares the z of both. rng is for the plan signature:
    nothing here is drawn."""
    cf, cm = scene.channels[fixed], scene.channels[moving]
    working, k = _working_grid(cf, cm, physics, working_k, sign)
    margin_um = float(max(*working.px_um, *cm.px_um)) if margin_um is None else margin_um
    px = np.array(working.px_um)
    moving_masked = replace(cm, mask=_mask(cm, physics))

    # the isotropic filter commutes with rotation: the moving goes through the band-pass once, on its own grid
    f = max(1, round(max(working.data.shape) / COARSE_SIDE))
    s1, s2 = max(SEARCH_BAND[0], f / 2), SEARCH_BAND[1]
    Fg, mFg = band_pass(working.data, working.mask, s1, s2)[::f, ::f], working.mask[::f, ::f]
    ratio = px / np.array(cm.px_um)
    moving_band = replace(moving_masked, data=band_pass(cm.data, moving_masked.mask, s1 * ratio, s2 * ratio))
    best = (-np.inf, 1.0, 0.0)
    for e in scales:
        for g in rotations_deg:
            img, _ = _on_frame(moving_band, e * _rotation(g), px * f)
            v = np.nanmax(masked_ncc(Fg, np.nan_to_num(img), mFg, np.isfinite(img)))
            if v > best[0]:
                best = (v, float(e), float(g))
    _, e, g = best
    M = e * _rotation(g)
    Fb = band_pass(working.data, working.mask, *SEARCH_BAND)

    def peak(mask):
        img, b0 = _on_frame(replace(moving_masked, mask=mask), M, px)
        mk = np.isfinite(img)
        r = masked_ncc(Fb, band_pass(np.nan_to_num(img), mk, *SEARCH_BAND), working.mask, mk)
        y0, x0 = -(img.shape[0] - 1), -(img.shape[1] - 1)
        (py, qx, pr), (_, _, r2) = peaks(r, y0, x0, radius=12, n=2)
        o = np.array([py, qx]) + subpixel(r, py - y0, qx - x0)
        return o * px - b0, peak_z(r, pr), peak_z(r, r2), peak_width(r, py - y0, qx - x0)

    b, z, z2, width = peak(moving_masked.mask)
    left_half = np.arange(cm.data.shape[1]) < cm.data.shape[1] // 2
    (b_e, z_e, _, _), (b_d, z_d, _, _) = (peak(moving_masked.mask & left_half), peak(moving_masked.mask & ~left_half))
    A_rigid = np.c_[M, b]

    base = {
        "physics": physics,
        "confirming": confirming,
        "margin_um": None if confirming else margin_um,
        "working_k": k,
        "sign": sign,
    }
    t_rig = Transform(fixed, moving, A_rigid, np.zeros((6, 6)), base)
    preparation = _preparation(scene, t_rig)
    blocks = _blocks(t_rig, preparation, 4)
    agreement, cf_even, cf_odd = _validate(blocks)
    cf_all, covs = _fit(blocks, np.ones(len(blocks), bool))
    r_outside = _held_out_scores(t_rig, preparation, blocks, cf_even, cf_odd)
    A_affine = _affine(A_rigid, cf_all)
    affine_adopted = r_outside["affine"] > r_outside["rigid"]  # tie, or NaN score of a parity without blocks,
    # keeps rigid
    # Jacobian of each line of A with respect to (t0, G0, G1) of the same line, by the composition in _affine
    J = np.array([[0.0, M[0, 0], M[1, 0]], [0.0, M[0, 1], M[1, 1]], [1.0, b[0], b[1]]])
    cov = np.zeros((6, 6))
    for c in range(2):
        cov[3 * c : 3 * c + 3, 3 * c : 3 * c + 3] = J @ covs[c] @ J.T
    diag = {
        **base,
        "single_estimate": confirming is None,
        "z": z,
        "z_runner_up": z2,
        "z_halves": [z_e, z_d],
        "half_difference_um": float(np.hypot(*(b_e - b_d))),
        "width_um": width * float(px.mean()),
        "block_agreement": agreement,
        "r_outside": r_outside,
        "affine_adopted": affine_adopted,
        "scale": e,
        "rotation_deg": g,
        "A_rigid": A_rigid.tolist(),
        "A_affine": A_affine.tolist(),
        "A_even": _affine(A_rigid, cf_even).tolist(),
        "A_odd": _affine(A_rigid, cf_odd).tolist(),
        "blocks": blocks,
    }
    return Transform(fixed, moving, A_affine if affine_adopted else A_rigid, cov, diag)


def draw_transforms(t: Transform, n: int, rng: np.random.Generator) -> np.ndarray:
    """n transforms (n, 2, 3) drawn from the Gaussian distribution of the registration."""
    return rng.multivariate_normal(t.A.ravel(), t.cov, size=n).reshape(n, 2, 3)


def parameters(t: Transform) -> tuple[float, float, float, float]:
    """(dy, dx) in µm, rotation in degrees and scale of the closest similarity to t.A."""
    M = t.A[:, :2]
    rotation = float(np.degrees(np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1])))
    return float(t.A[0, 2]), float(t.A[1, 2]), rotation, float(np.hypot(M[0, 0] + M[1, 1], M[1, 0] - M[0, 1]) / 2)


def center_um(channel: Channel) -> np.ndarray:
    """(2,) µm: the geometric center of the channel, in its physical coordinates."""
    return (np.array(channel.data.shape[:2]) - 1) / 2 * np.array(channel.px_um)


def registration_state(t: Transform) -> EvidenceState:
    return state_from_fraction(t.diag["block_agreement"])


def registration_evidence(t: Transform) -> Evidence:
    """The evidence of a bridge in the ledger: value is the peak z, scale is the peak width, state is the
    registration's."""
    d = t.diag
    test = [
        f"correlation peak with z {format_number(d['z'], 1)} (runner-up {format_number(d['z_runner_up'], 1)})",
        f"out-of-fit block agreement {format_number(d['block_agreement'], 2)}",
    ]
    if "r_outside" in d:  # pit shadow only translates: does not choose between rigid and affine
        test.append(
            f"{'affine' if d['affine_adopted'] else 'rigid'} adopted by out-of-fit correlation: "
            f"{format_number(d['r_outside']['affine'], 3)} affine against "
            f"{format_number(d['r_outside']['rigid'], 3)} rigid"
        )
    if d["half_difference_um"] is not None:
        test.append(f"halves at {format_number(d['half_difference_um'], 2)} µm")
    if "sign" in d and d["sign"] == -1:
        test.append("sign −1 between channels")
    if d["single_estimate"]:
        test.append("single estimate: peak width and margin in quadrature")
    return Evidence(
        f"registration of {t.moving} on {t.fixed}",
        float(d["z"]),
        None,
        {},
        float(d["width_um"]),
        "; ".join(test),
        registration_state(t),
    )


def registration_stage(ctx: Context) -> None:
    """Registers the bridges of the configuration: each transform goes to scene.transforms; the summary, with state,
    and the ledger go to results["registration"]."""
    rng = np.random.default_rng(0)
    summary, ledger = [], []
    for fixed, moving, physics, confirming in ctx.cfg.bridges:
        if physics == "pit shadow":
            t = register_eds_by_shadow(ctx.scene, rng)
        else:
            t = register_pair(ctx.scene, fixed, moving, physics, SCALES, ROTATIONS_DEG, rng, confirming=confirming)
        ctx.scene.transforms[(t.fixed, t.moving)] = t
        summary.append(
            {
                "fixed": t.fixed,
                "moving": t.moving,
                "physics": physics,
                "state": registration_state(t),
                "A": t.A.tolist(),
                "cov": t.cov.tolist(),
                "diag": t.diag,
            }
        )
        ledger.append(registration_evidence(t))
    ctx.results["registration"] = {"bridges": summary, "ledger": ledger, "not_applicable": {}}
