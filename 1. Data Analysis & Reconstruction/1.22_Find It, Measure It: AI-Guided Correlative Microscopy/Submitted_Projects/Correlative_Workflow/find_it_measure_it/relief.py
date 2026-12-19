"""AFM relief and anomalies: RMS per block, notable and relative relief, and regions outside the null."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.features import MIN_AREA_PX, Z_LIMIT, Feature, robust_std, robust_z
from find_it_measure_it.core import Channel, Evidence, format_number
from find_it_measure_it.sensors.afm import BAND_UM, height_nm, noise_background, passes_in_band, afm_band_noise

if TYPE_CHECKING:  # only for the annotation: the pipeline imports this stage, and importing at runtime
    # would create a cycle
    from find_it_measure_it.pipeline import Context

BLOCK_UM = 1.35  # 28 px on brass (case_relief.py, line 34; findings, section 3)
NOISE_FACTOR = 3.0  # R1: RMS above 3 × noise
Z_RELIEF = 3.0  # R2: robust z of the log RMS above 3 (case_relief.py, lines 53 and 54)
RING_UM = BLOCK_UM  # depth reference: the ring of one block around the feature
BOTTOM_FRACTION = 0.10  # the bottom of the feature: the lowest 10% inside it
WITH_DEPTH = ("pit", "scratch")
N_NULL = 9  # shifts per axis in the null control of depth


def block_rms(b: np.ndarray, px_um: tuple[float, float], block_um: float = BLOCK_UM) -> np.ndarray:
    """(ny, nx): blocks of round(block_um ÷ px) pixels per axis, from the origin; the rest of the image is left out."""
    by, bx = (round(block_um / p) for p in px_um)
    ny, nx = b.shape[0] // by, b.shape[1] // bx
    return np.sqrt((b[: ny * by, : nx * bx] ** 2).reshape(ny, by, nx, bx).mean((1, 3)))


def _depth(h: np.ndarray, m: np.ndarray, ring: np.ndarray) -> tuple[float, tuple[float, float]] | None:
    """The median height in the ring minus the median of the lowest `BOTTOM_FRACTION` inside, and the ring quartiles
    minus the same bottom; None without pixels inside or in the ring."""
    inside, ring = h[m], h[ring]
    if inside.size == 0 or ring.size == 0:
        return None
    bottom = float(np.median(np.sort(inside)[: max(1, int(BOTTOM_FRACTION * inside.size))]))
    q1, q2, q3 = np.percentile(ring, (25, 50, 75))
    return float(q2) - bottom, (float(q1) - bottom, float(q3) - bottom)


def depth_null(h: np.ndarray, m: np.ndarray, valid: np.ndarray, occupied: np.ndarray, ring_px: int) -> list[float]:
    """Null control: the depth of the same mask at `N_NULL` × `N_NULL` shifts within the image, only where the mask and
    the ring are entirely inside the image and the valid part, and without touching `occupied`."""
    ys, xs = np.nonzero(m)
    # Dilation is clipped at the border: the ring is only whole with the mask shifted ring_px px or more from
    # each border.
    dys = [
        d
        for d in np.linspace(-ys.min(), m.shape[0] - 1 - ys.max(), N_NULL).astype(int)
        if ys.min() + d >= ring_px and ys.max() + d <= m.shape[0] - 1 - ring_px
    ]
    dxs = [
        d
        for d in np.linspace(-xs.min(), m.shape[1] - 1 - xs.max(), N_NULL).astype(int)
        if xs.min() + d >= ring_px and xs.max() + d <= m.shape[1] - 1 - ring_px
    ]
    out = []
    for dy in dys:
        for dx in dxs:
            mm = np.roll(m, (dy, dx), axis=(0, 1))
            near = ndi.binary_dilation(mm, iterations=ring_px)
            if valid[near].all() and not (near & occupied).any():
                out.append(_depth(h, mm, near & ~mm)[0])
    return out


def features_relief(fs: list[Feature], trace: Channel, rms: np.ndarray, pit_blocks: np.ndarray) -> list[dict]:
    """For each feature, in the order of `fs`: RMS of the blocks it touches and, for pits and scratches, the depth.

    RMS: the median of the `rms` of the touched blocks, with the smallest and largest as the interval, and the ratio to
    the median of the blocks outside the pit (`~pit_blocks`). Depth: `_depth` with the ring of `RING_UM` around it, and
    the null control of the same mask away from the features of the channel (farther than two rings from them).
    A feature from another channel, or without a measured block or ring, comes out with "not_applicable" and the reason.
    """
    h = height_nm(trace)
    ring_px = max(1, round(RING_UM / trace.px_um[0]))
    background_rms = float(np.median(rms[~pit_blocks & np.isfinite(rms)]))
    own_masks = [f.mask for f in fs if f.channel == trace.name]
    occupied = ndi.binary_dilation(np.logical_or.reduce(own_masks), iterations=2 * ring_px) if own_masks else None
    out = []
    for i, f in enumerate(fs):
        base = {"index": i, "kind": f.kind, "channel": f.channel}
        if f.channel != trace.name:
            out.append(
                base
                | {
                    "not_applicable": f"outside the grid of {trace.name}; the relief of the {f.channel} candidates "
                    "is that of the plane"
                }
            )
            continue
        b = rms[(block_rms(f.mask.astype(float), trace.px_um) > 0) & np.isfinite(rms)]
        p = _depth(h, f.mask & trace.mask, ndi.binary_dilation(f.mask, iterations=ring_px) & ~f.mask & trace.mask)
        if b.size == 0 or p is None:
            out.append(
                base
                | {
                    "not_applicable": f"without a whole block of {format_number(BLOCK_UM)} µm or without a "
                    f"measured ring"
                }
            )
            continue
        m = float(np.median(b))
        # without the per-feature R1 rule: 31.9% of the featureless blocks of brass exceed 3 × noise (probe of 16/12)
        d = base | {
            "n_blocks": int(b.size),
            "rms_nm": m,
            "rms_interval_nm": (float(b.min()), float(b.max())),
            "rms_over_background": m / background_rms,
        }
        if f.kind in WITH_DEPTH:
            null = depth_null(h, f.mask, trace.mask, occupied, ring_px)
            d |= {
                "depth_nm": p[0],
                "depth_interval_nm": p[1],
                "n_null": len(null),
                "null_nm": (float(np.median(null)), float(max(null))) if null else None,
            }
        out.append(d)
    return out


def depth_evidence(d: dict) -> Evidence:
    """Always 'hypothesis': the estimator is not zero at the bottom (null control probe, 16/12: on brass, 89% of null
    positions would exceed 3 × noise), and the grading rule against the null is not fixed."""
    lo, hi = d["depth_interval_nm"]
    null = (
        f"the same mask on the bottom gives median {format_number(d['null_nm'][0], 1)} nm and maximum "
        f"{format_number(d['null_nm'][1], 1)} nm in {d['n_null']} positions"
        if d["null_nm"]
        else "no null position away from the features"
    )
    test = (
        f"ring median of {format_number(RING_UM)} µm minus the median of the lowest "
        f"{format_number(100 * BOTTOM_FRACTION, 0)}% inside, from {format_number(lo, 1)} to "
        f"{format_number(hi, 1)} nm by the ring quartiles; {null}; RMS of "
        f"{format_number(d['rms_nm'], 2)} nm in {d['n_blocks']} block{'s' if d['n_blocks'] != 1 else ''}, "
        f"{format_number(d['rms_over_background'], 2)} times the background"
    )
    return Evidence(
        f"depth of {d['kind']} {d['index']} in {d['channel']}",
        d["depth_nm"],
        (lo, hi),
        {d["channel"]: 1.0},
        RING_UM,
        test,
        "hypothesis",
    )


def notable_relief(rms: np.ndarray, noise_nm: float) -> np.ndarray:
    """R1: block RMS above `NOISE_FACTOR` × the AFM noise in the band."""
    return rms > NOISE_FACTOR * noise_nm


def relative_relief(rms: np.ndarray, floor: np.ndarray | None = None) -> np.ndarray:
    """R2: robust z of the log RMS above `Z_RELIEF`, and the floor (R1) when there is noise.

    Statistics are computed only from measured blocks: a NaN block (without measurement) is excluded from them and not
    marked.
    """
    high = robust_z(np.log(rms), np.isfinite(rms)) > Z_RELIEF
    return high if floor is None else floor & high


def correlation_area_px(r: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Worsley resolution element: 4 ln 2 ÷ √(λy · λx), with λ per axis = (robust std of Δr ÷ robust std of r)²."""
    m = np.ones(r.shape, bool) if mask is None else mask
    s = robust_std(r[m])
    ly = (robust_std(np.diff(r, axis=0)[m[1:] & m[:-1]]) / s) ** 2
    lx = (robust_std(np.diff(r, axis=1)[m[:, 1:] & m[:, :-1]]) / s) ** 2
    return float(4 * np.log(2) / np.sqrt(ly * lx))


def anomalies(
    r: np.ndarray, mask: np.ndarray | None = None, min_area_px: float | None = None
) -> tuple[list[np.ndarray], float]:
    """The regions (masks, in ndi.label order) with |robust z| > `Z_LIMIT`, in 8-neighbourhood and with area ≥ the
    minimum, and the area used. Without `min_area_px`, the minimum is max(`MIN_AREA_PX`, `correlation_area_px`)
    (case e)."""
    m = np.ones(r.shape, bool) if mask is None else mask
    area = max(MIN_AREA_PX, correlation_area_px(r, m)) if min_area_px is None else float(min_area_px)
    flagged = np.abs(robust_z(r, m)) > Z_LIMIT
    label_map, k = ndi.label(flagged, structure=np.ones((3, 3)))
    areas = ndi.sum(flagged, label_map, range(1, k + 1))
    return [label_map == i + 1 for i in range(k) if areas[i] >= area], area


def relief_stage(ctx: Context) -> None:
    """AFM noise in the band, block RMS, and rules R1 and R2 on the AFM pair of `ctx.cfg.features.scratches`.

    The stage does not apply `anomalies` to the pass difference: the real null control fails (plane).
    """
    trace = ctx.scene.channels[ctx.cfg.features.scratches]
    # the retrace: the channel that confirms the trace bridge
    confirming = next(p[3] for p in ctx.cfg.bridges if p[1] == trace.name)
    retrace = ctx.scene.channels[confirming] if confirming else None
    by, bx = (round(BLOCK_UM / p) for p in trace.px_um)
    rel = {
        "channel": trace.name,
        "retrace": confirming,
        "block_px": (by, bx),
        "retrace_shift_px": None,
        "noise_nm": None,
        "rms_nm": None,
        "notable": None,
        "relative": None,
        "pit_blocks": None,
        "not_applicable": {},
        "ledger": [],
    }
    ctx.results["relief"] = rel
    s1 = min(BAND_UM[0] / p for p in trace.px_um)
    if s1 < 1:
        rel["not_applicable"]["relief"] = (
            f"{trace.name}: with {format_number(trace.px_um[0], 3)} µm/px, the σ1 of "
            f"{format_number(BAND_UM[0], 3)} µm falls at {format_number(s1, 2)} px, "
            f"below 1 px"
        )
        return
    pits = [f.mask for f in ctx.results["feature_objects"] if f.kind == "pit" and f.channel == trace.name]
    background, margin = noise_background(trace.data.shape, trace.px_um, np.any(pits, axis=0) if pits else None)
    bt, br, shift = passes_in_band(trace, retrace)
    rms = block_rms(bt, trace.px_um)
    pb = block_rms(margin.astype(float), trace.px_um) > 0
    rel.update(rms_nm=rms, pit_blocks=pb, retrace_shift_px=shift)
    ledger = rel["ledger"]
    if retrace is None:
        rel["not_applicable"]["noise"] = (
            f"{trace.name}: without retrace, there is no measured noise nor the rule of {NOISE_FACTOR:g} × noise"
        )
    else:
        noise = afm_band_noise(bt, br, background)
        robust = robust_std(((bt - br) / np.sqrt(2))[background])
        r1 = notable_relief(rms, noise)
        rel.update(noise_nm=noise, notable=r1)
        ledger.append(
            Evidence(
                "AFM noise in the band",
                noise,
                None,
                {trace.name: 0.5, retrace.name: 0.5},
                BAND_UM[1],
                f"standard deviation of (trace − aligned retrace) ÷ √2 in the band from "
                f"{format_number(BAND_UM[0], 3)} to {format_number(BAND_UM[1], 2)} µm, outside the pit "
                f"and the border; shift ({format_number(shift[0], 2)}; {format_number(shift[1], 2)}) "
                f"px; robust standard deviation of the same difference {format_number(robust, 2)} nm; "
                f"lower limit",
                "established",
            )
        )
        ledger.append(
            Evidence(
                "notable relief",
                float(r1[~pb].mean()),
                None,
                {trace.name: 1.0},
                BLOCK_UM,
                f"block RMS above {NOISE_FACTOR:g} × noise = "
                f"{format_number(NOISE_FACTOR * noise, 2)} nm: {int(r1[~pb].sum())} of "
                f"{int((~pb).sum())} blocks outside the pit and {int(r1[pb].sum())} of "
                f"{int(pb.sum())} in the pit",
                "established",
            )
        )
    r2 = relative_relief(rms, rel["notable"])
    rel["relative"] = r2
    # without the floor, 'probable': in the noise-only field (F0 of case d), R2 without floor marked some block in 15%
    # of the seeds
    ledger.append(
        Evidence(
            "relative relief",
            int(r2[~pb].sum()),
            None,
            {trace.name: 1.0},
            BLOCK_UM,
            f"robust z of the log RMS above {Z_RELIEF:g}, "
            f"{'with' if retrace is not None else 'without'} the floor of {NOISE_FACTOR:g} × noise: "
            f"{int(r2[~pb].sum())} blocks outside the pit and {int(r2[pb].sum())} of {int(pb.sum())} "
            f"in the pit",
            "established" if retrace is not None else "probable",
        )
    )


def feature_relief_stage(ctx: Context) -> None:
    """Depth and RMS of each feature, with interval, in results["feature_relief"].

    Reads what `relief_stage` published; without measured relief, repeats its reason.
    """
    rel = ctx.results["relief"]
    out = {"channel": rel["channel"], "not_applicable": {}, "ledger": []}
    ctx.results["feature_relief"] = out
    if rel["rms_nm"] is None:
        out["not_applicable"] = dict(rel["not_applicable"])
        return
    out["features"] = features_relief(
        ctx.results["feature_objects"], ctx.scene.channels[rel["channel"]], rel["rms_nm"], rel["pit_blocks"]
    )
    out["ledger"] = [depth_evidence(d) for d in out["features"] if "depth_nm" in d]
