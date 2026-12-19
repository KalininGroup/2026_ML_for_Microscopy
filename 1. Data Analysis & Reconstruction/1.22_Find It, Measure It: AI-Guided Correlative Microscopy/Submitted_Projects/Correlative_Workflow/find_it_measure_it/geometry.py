"""The height reconstructed by the BSD quadrants and the saved height, compared per band against the AFM: publishes the
one that tracks it best, with the measured uncertainty."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.imaging import band_pass
from find_it_measure_it.core import Channel, Evidence, Transform, state_from_fraction, format_number
from find_it_measure_it.registration import resample
from find_it_measure_it.sensors.afm import align_retrace, height_nm
from find_it_measure_it.sensors.bsd import wiener_height_fc, calibrate_G, radial_density, slopes, band_variance

if TYPE_CHECKING:
    from find_it_measure_it.pipeline import Context

# σ of the band-pass; in brass, 1 to 4, 4 to 12 and 12 to 40 px
BANDS_UM = ((0.0279, 0.111), (0.111, 0.334), (0.334, 1.115))
PIT_DILATION_UM = 1.1
N_CHECKERBOARD = 8  # blocks per side
N_BOOT = 64
# the source of each height, as key of the contributions: ours comes from the four quadrants together, the saved one
# is a channel
HEIGHT_SOURCE = {"ours": "bsd_quadrants", "saved": "saved_height"}


def checkerboard(shape: tuple[int, int], n: int = N_CHECKERBOARD) -> np.ndarray:
    """Index of each pixel's block: row · n + column, with n blocks per side."""
    return (np.arange(shape[0]) * n // shape[0])[:, None] * n + (np.arange(shape[1]) * n // shape[1])[None, :]


def even_blocks(blocks: np.ndarray, n: int = N_CHECKERBOARD) -> np.ndarray:
    """Even blocks of the checkerboard, where block row + column is even: they fit, and odd ones only evaluate."""
    return (blocks // n + blocks % n) % 2 == 0


def block_sums(x: np.ndarray, y: np.ndarray, blocks: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(n, Σx, Σy, Σx², Σy², Σxy) of each block, in the mask pixels: bootstrap sums blocks with repetition."""
    b, x, y = blocks[mask], x[mask], y[mask]
    return np.stack(
        [np.bincount(b, w, minlength=blocks.max() + 1) for w in (np.ones_like(x), x, y, x * x, y * y, x * y)], axis=-1
    )


def pearson_from_sums(S: np.ndarray) -> np.ndarray:
    n, sx, sy, sxx, syy, sxy = np.moveaxis(np.asarray(S), -1, 0)
    return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx**2) * (n * syy - sy**2))


def _evaluation_mask(mask: np.ndarray, blocks: np.ndarray, s1_px: float) -> np.ndarray:
    """Odd blocks of M eroded by int(σ1) + 4 px."""
    return ndi.binary_erosion(mask, iterations=int(s1_px) + 4) & ~even_blocks(blocks)


def compare_by_band(
    h: np.ndarray,
    afm: np.ndarray,
    afm_retrace: np.ndarray,
    mask: np.ndarray,
    blocks: np.ndarray,
    px_um: float,
    seed: int = 0,
) -> list[dict]:
    """Per band: r(h, AFM), the ceiling √r(trace, retrace) and the ratio, in odd blocks; the bootstrap draws these
    blocks with replacement and recomputes the three from the per-block sums. With the same seed, two heights use
    the same draws."""
    rng = np.random.default_rng(seed)
    output = []
    for s1_um, s2_um in BANDS_UM:
        s1, s2 = s1_um / px_um, s2_um / px_um
        if s1 < 1:
            output.append(
                {
                    "band_um": (s1_um, s2_um),
                    "applies": False,
                    "r": np.nan,
                    "ceiling": np.nan,
                    "ratio": np.nan,
                    "ratio_boot": [],
                    "ratio_interval": (np.nan, np.nan),
                    "frac_r_positive": np.nan,
                }
            )
            continue
        eh, ea, er = (band_pass(a, mask, s1, s2) for a in (h, afm, afm_retrace))
        evaluate = _evaluation_mask(mask, blocks, s1)
        ids = np.unique(blocks[evaluate])
        S_h = block_sums(eh, ea, blocks, evaluate)[ids]
        S_t = block_sums(ea, er, blocks, evaluate)[ids]
        C = np.stack([np.bincount(d, minlength=len(ids)) for d in rng.integers(0, len(ids), (N_BOOT, len(ids)))])
        r, ceiling = float(pearson_from_sums(S_h.sum(0))), float(np.sqrt(max(pearson_from_sums(S_t.sum(0)), 0.0)))
        r_b = pearson_from_sums(C @ S_h)
        ratio_b = r_b / np.sqrt(np.maximum(pearson_from_sums(C @ S_t), 0.0))
        output.append(
            {
                "band_um": (s1_um, s2_um),
                "applies": True,
                "r": r,
                "ceiling": ceiling,
                "ratio": r / ceiling,
                "ratio_boot": ratio_b.tolist(),
                "ratio_interval": tuple(np.percentile(ratio_b, [5, 95])),
                "frac_r_positive": float(np.mean(r_b > 0)),
            }
        )
    return output


def saved_height_scale(
    h_saved: np.ndarray, afm_nm: np.ndarray, mask: np.ndarray, blocks: np.ndarray, px_um: float
) -> float:
    """nm per unit of the saved height: least squares without intercept of the AFM on the saved one, in even blocks
    of M, both in the wide band (from σ1 of the finest applicable band to σ2 of the coarsest)."""
    s1 = next(a for a, _ in BANDS_UM if a / px_um >= 1) / px_um
    s2 = BANDS_UM[-1][1] / px_um
    x, y = band_pass(h_saved, mask, s1, s2), band_pass(afm_nm, mask, s1, s2)
    m = mask & even_blocks(blocks)
    return float(x[m] @ y[m] / (x[m] @ x[m]))


def choose(ours: list[dict], saved: list[dict]) -> str:
    """The height with the highest average ratio in applicable bands; ties go to the saved height, the baseline."""
    ap = [(a["ratio"], b["ratio"]) for a, b in zip(ours, saved) if a["applies"] and b["applies"]]
    return "ours" if np.mean([a for a, _ in ap]) > np.mean([b for _, b in ap]) else "saved"


def choice_fraction(ours: list[dict], saved: list[dict], chosen: str) -> float:
    """Fraction of bootstrap draws in which the same height wins, by the `choose` rule."""
    draw = lambda fs, i: [{"applies": True, "ratio": f["ratio_boot"][i]} if f["applies"] else f for f in fs]
    n_boot = len(next(f["ratio_boot"] for f in ours if f["applies"]))
    return float(np.mean([choose(draw(ours, i), draw(saved, i)) == chosen for i in range(n_boot)]))


def _on_bsd(c: Channel, t: Transform, grid: Channel) -> np.ndarray:
    """Height of an AFM channel in nm, on the BSD grid; NaN outside the coverage."""
    return resample(replace(c, data=height_nm(c), unit="nm"), t, grid)


def geometry_stage(ctx: Context) -> None:
    scene = ctx.scene
    s, m_slopes = slopes(scene)
    saved = scene.channels["saved_height"]  # fixed side of the 'height' bridge; on the BSD grid, not resampled
    if saved.data.shape != m_slopes.shape or tuple(saved.px_um) != tuple(scene.channels["bsd_ne"].px_um):
        raise ValueError("saved_height outside the BSD grid")
    t = scene.transforms[("saved_height", "afm_trace")]
    trace = scene.channels["afm_trace"]
    retrace, d = align_retrace(trace, scene.channels["afm_retrace"])
    at, ar = _on_bsd(trace, t, saved), _on_bsd(retrace, t, saved)
    h_saved_nm = np.where(saved.mask, height_nm(saved), np.nan)
    px = saved.px_um[0]

    pit = np.zeros(m_slopes.shape, bool)
    for f in ctx.results["feature_objects"]:
        if f.kind != "pit":
            continue
        if f.channel == "afm_trace":
            pit |= np.nan_to_num(resample(replace(trace, data=f.mask.astype(float)), t, saved)) > 0
        elif f.mask.shape == pit.shape:  # the feature, on the BSD grid
            pit |= f.mask
        else:
            raise ValueError(f"pit in channel {f.channel}, outside the BSD and AFM grid")
    pit = ndi.binary_dilation(pit, iterations=max(1, round(PIT_DILATION_UM / px)))

    blocks = checkerboard(m_slopes.shape)
    coverage = ndi.binary_erosion(np.isfinite(at) & np.isfinite(ar))  # where the central AFM gradient exists
    M = m_slopes & coverage & np.isfinite(h_saved_nm) & ~pit
    fit = M & even_blocks(blocks)
    G, resid = calibrate_G(s, at, fit, px * 1000)
    m_rec = m_slopes & ~pit  # domain of the linear model, beyond the AFM
    h_ours, V = wiener_height_fc(
        s, m_rec, G, px * 1000, radial_density(resid, fit), radial_density(at[None], fit)
    )  # the height spectrum comes from the AFM, in nm
    scale = saved_height_scale(h_saved_nm, at, M, blocks, px)
    ours = compare_by_band(h_ours, at, ar, M, blocks, px)
    from_saved = compare_by_band(h_saved_nm * scale, at, ar, M, blocks, px)
    chosen = choose(ours, from_saved)
    if chosen == "ours":
        height, height_mask = h_ours, m_rec
    else:
        height, height_mask = h_saved_nm * scale, np.isfinite(h_saved_nm) & ~pit
    frac = choice_fraction(ours, from_saved, chosen)

    bands, ledger, not_applicable = [], [], {}
    for n, b in zip(ours, from_saved):
        a_um, b_um = n["band_um"]
        if not n["applies"]:
            bands.append({"band_um": n["band_um"], "applies": False})
            not_applicable[f"band {format_number(a_um)} to {format_number(b_um)} µm"] = (
                f"σ1 of {format_number(a_um / px, 2)} px, below 1 px"
            )
            continue
        s1, s2 = n["band_um"][0] / px, n["band_um"][1] / px
        evaluate = _evaluation_mask(M, blocks, s1)
        rms = lambda h: float(np.sqrt(np.mean(band_pass(at - h, M, s1, s2)[evaluate] ** 2)))
        bands.append(
            {
                "band_um": n["band_um"],
                "applies": True,
                "r_ours": n["r"],
                "r_saved": b["r"],
                "ceiling": n["ceiling"],
                "ratio_ours": n["ratio"],
                "ratio_saved": b["ratio"],
                "interval_ours": n["ratio_interval"],
                "interval_saved": b["ratio_interval"],
                "uncertainty_nm": rms(height),
                "uncertainty_ours_nm": rms(h_ours),  # measurement, next to the predicted one
                "predicted_uncertainty_nm": float(np.sqrt(band_variance(V, s1, s2))),
            }
        )
        used = n if chosen == "ours" else b
        conclusion = f"the {chosen} height tracks the AFM between {format_number(a_um)} and {format_number(b_um)} µm"
        contrib = {HEIGHT_SOURCE["ours"]: n["r"] ** 2, HEIGHT_SOURCE["saved"]: b["r"] ** 2}
        ledger.append(
            Evidence(
                conclusion,
                used["ratio"],
                used["ratio_interval"],
                contrib,
                n["band_um"][1],
                "Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)",
                state_from_fraction(used["frac_r_positive"]),
            )
        )
    ledger.append(
        Evidence(
            "published height",
            chosen,
            None,
            {},
            BANDS_UM[-1][1],
            "highest average ratio across bands, in blocks outside the fit",
            state_from_fraction(frac),
        )
    )
    ctx.results["geometry"] = {
        "G": G.tolist(),
        "singular_values": np.linalg.svd(G, compute_uv=False).tolist(),
        "retrace_shift_px": d.tolist(),
        "bands": bands,
        "chosen": chosen,
        "frac_choice": frac,
        "height_source": HEIGHT_SOURCE[chosen],
        "scale_nm_per_unit": scale if chosen == "saved" else None,
        "height_nm": np.where(height_mask, height, np.nan),
        "height_mask": height_mask,
        "fit_mask": M,
        "ledger": ledger,
        "not_applicable": not_applicable,
    }
