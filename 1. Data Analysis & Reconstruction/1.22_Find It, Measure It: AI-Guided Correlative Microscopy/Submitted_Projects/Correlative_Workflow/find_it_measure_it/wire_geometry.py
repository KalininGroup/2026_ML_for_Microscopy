"""Wire geometry (planar): without BSD, AFM relief by EDS class and the Dice between EDS filaments and high AFM relief.

The AFM height is mapped to the materials grid via the bridge and high-pass filtered with HIGH_PASS_UM to remove slow
variation. Δh is the mean height of each class minus that of the REFERENCE. The value and interval come from the
checkerboard blocks in the mean transform; the joint draws of registration and blocks give the fraction that decides the
state and the floor under registration error. Without SE confirmation of the AFM position, conclusions remain
'hypothesis'.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from find_it_measure_it.classes import D_THRESHOLD, TwoComponentMixture, fit_mixture
from find_it_measure_it.features import MIN_AREA_PX, dice_and_chance
from find_it_measure_it.geometry import N_BOOT, checkerboard
from find_it_measure_it.imaging import band_pass
from find_it_measure_it.core import Channel, Scene, Evidence, Transform, state_from_fraction, format_number
from find_it_measure_it.registration import resample, draw_transforms
from find_it_measure_it.sensors.afm import height_nm

if TYPE_CHECKING:  # the pipeline imports this module to build STAGES; importing the pipeline here would create a cycle
    from find_it_measure_it.pipeline import Context

REFERENCE = "Cu"  # the reference class for relief: the copper matrix, 43% of the EDS field (measured: 0.434)
HIGH_PASS_UM = 5.0  # sigma of the Gaussian removed from the height in the coverage: the slow AFM curvature is not
# class relief


def missing_bsd(scene: Scene) -> str | None:
    """Return 'the wire has no BSD' when no scene channel starts with 'bsd'; otherwise None. The conclusion comes from
    the channels, not the sample name."""
    return None if any(name.startswith("bsd") for name in scene.channels) else "the wire has no BSD"


def height_on_grid(afm: Channel, t: Transform, grid: Channel) -> np.ndarray:
    """AFM height in nm on the grid, by channel unit, and NaN outside the coverage; inside coverage, minus the
    normalized Gaussian of HIGH_PASS_UM, which is the band-pass with σ1 = 0."""
    h = resample(replace(afm, data=height_nm(afm), unit="nm"), t, grid)
    coverage = np.isfinite(h)
    return np.where(coverage, band_pass(h, coverage, 0, HIGH_PASS_UM / np.array(grid.px_um)), np.nan)


def class_sums(h: np.ndarray, labels: np.ndarray, n_classes: int, blocks: np.ndarray) -> np.ndarray:
    """(blocks, classes, 2): count and Σh of pixels with finite h and label ≥ 0, per block and class."""
    ok = np.isfinite(h) & (labels >= 0)
    i, n = blocks[ok] * n_classes + labels[ok], (int(blocks.max()) + 1) * n_classes
    return np.stack([np.bincount(i, minlength=n), np.bincount(i, h[ok], minlength=n)], -1).reshape(-1, n_classes, 2)


def totals_per_draw(sums: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """sums (1 + N_BOOT, blocks, ...), draw 0 on the mean transform. Returns (joint, blocks), each
    (1 + N_BOOT, ...). In draw 0, both sum all blocks. For k ≥ 1, blocks are sampled with replacement once, as in
    geometry.compare_by_band (counts C and C @ S), and the same blocks are summed over the transform k sums (joint) and
    over the mean ones (blocks)."""
    n = sums.shape[1]
    C = np.stack([np.bincount(d, minlength=n) for d in rng.integers(0, n, (len(sums) - 1, n))])
    all_blocks = sums[:1].sum(1)
    return (
        np.concatenate([all_blocks, np.einsum("kb,kb...->k...", C, sums[1:])]),
        np.concatenate([all_blocks, np.tensordot(C, sums[0], 1)]),
    )


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, NaN where den is 0: a draw without pixel does not count."""
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den > 0)


def _valid(x: np.ndarray) -> np.ndarray:
    """Draws k ≥ 1 with finite value."""
    return x[1:][np.isfinite(x[1:])]


def _interval(x: np.ndarray) -> tuple[float, float]:
    """5th and 95th percentiles."""
    return tuple(float(v) for v in np.percentile(x, [5, 95]))


def relief_by_class(joint: np.ndarray, blocks: np.ndarray, classes: list[str]) -> dict[str, dict]:
    """The two (1 + N_BOOT, classes, 2) from totals_per_draw. For each class ≠ REFERENCE, Δh is the class mean minus
    the REFERENCE mean: delta_nm from draw 0; interval_nm, 5th and 95th percentiles of block draws;
    registration_interval_nm, frac_positive (Δh > 0) and valid_draws, from joint draws. A draw without pixels of the
    class or of the REFERENCE does not count."""
    r = classes.index(REFERENCE)
    dc, db = (m - m[:, [r]] for m in (_ratio(t[..., 1], t[..., 0]) for t in (joint, blocks)))
    output = {}
    for c, name in enumerate(classes):
        if c == r:
            continue
        vc = _valid(dc[:, c])
        output[name] = {
            "delta_nm": float(dc[0, c]),
            "interval_nm": _interval(_valid(db[:, c])),
            "registration_interval_nm": _interval(vc),
            "frac_positive": float(np.mean(vc > 0)),
            "valid_draws": int(vc.size),
        }
    return output


def high_by_mixture(h: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray | None, TwoComponentMixture]:
    """Mask of the higher-mean component of the two-Gaussian mixture on h[mask], by the rule
    (`TwoComponentMixture.n_classes`: two classes only when D > D_THRESHOLD); None when D ≤ D_THRESHOLD."""
    mixture_fit = fit_mixture(h[mask])
    return ((mixture_fit.labels(h) == 1) & mask if mixture_fit.n_classes() == 2 else None), mixture_fit


def wire_geometry_stage(ctx: Context) -> None:
    """AFM relief × composition on the wire, on the materials grid. For each of the N_BOOT registration draws, the
    height is recomputed, and the per-block class and Dice sums go together to totals_per_draw, which applies the same
    blocks to them. Rare class and Dice without two height classes result in not_applicable. Reads the scene and
    materials without modifying them."""
    scene, mat, position = ctx.scene, ctx.results["materials"], ctx.results["registration"]["position"]
    classes, labels, grid = mat["classes"], mat["labels"], scene.channels[mat["channel"]]
    afm, t = scene.channels["afm_60"], scene.transforms[(mat["channel"], "afm_60")]
    filament = classes.index(ctx.cfg.features.class_name)
    rng = np.random.default_rng(0)

    h = height_on_grid(afm, t, grid)
    coverage = np.isfinite(h)
    high, mixture_fit = high_by_mixture(h, coverage)  # fitted once, on the mean transform
    ys, xs = np.nonzero(coverage)
    box = np.s_[
        ys.min() : ys.max() + 1, xs.min() : xs.max() + 1
    ]  # the checkerboard covers the bounding box of the mean
    # coverage
    label_map = labels[box]
    blocks = checkerboard(label_map.shape)
    nb, nc = int(blocks.max()) + 1, len(classes)

    def sums(hk: np.ndarray) -> np.ndarray:
        """(blocks, 2 * classes): class sums; with Dice, additionally |A ∩ B|, |A| and |B| per block."""
        s = [class_sums(hk, label_map, nc, blocks).reshape(nb, -1)]
        if high is not None:
            covered = np.isfinite(hk)
            a, b = (label_map == filament) & covered, (mixture_fit.labels(hk) == 1) & covered
            s.append(np.stack([np.bincount(blocks[m], minlength=nb) for m in (a & b, a, b)], -1))
        return np.concatenate(s, -1)

    S = np.stack(
        [sums(h[box])]
        + [sums(height_on_grid(afm, replace(t, A=A), grid)[box]) for A in draw_transforms(t, N_BOOT, rng)]
    )
    joint, by_blocks = totals_per_draw(S, rng)
    cls_joint, cls_blocks = (x[:, : 2 * nc].reshape(-1, nc, 2) for x in (joint, by_blocks))
    px = {c: int(n) for c, n in zip(classes, cls_joint[0, :, 0])}  # draw 0: all blocks, mean transform

    conclusion = lambda c: f"relief {c} − {REFERENCE} on the wire"
    dice_name = "EDS filaments × high AFM relief (Dice)"
    not_applicable = {}
    reason = missing_bsd(scene)
    if reason:
        not_applicable["geometry from BSD"] = reason
    rare = [c for c in classes if c != REFERENCE and px[c] < MIN_AREA_PX]
    for c in rare:
        not_applicable[conclusion(c)] = (
            f"{format_number(px[c], 0)} pixels in the coverage, below {format_number(MIN_AREA_PX, 0)}"
        )
    sel = [i for i, c in enumerate(classes) if c not in rare]
    rel = relief_by_class(cls_joint[:, sel], cls_blocks[:, sel], [classes[i] for i in sel])

    if high is None:
        dice = None
        not_applicable[dice_name] = (
            f"Ashman D of {format_number(mixture_fit.D, 2)} on high-pass height, not exceeding "
            f"{format_number(D_THRESHOLD)}: high relief does not separate"
        )
    else:
        value, chance = map(float, dice_and_chance(labels == filament, high, coverage))
        dc, db = (_ratio(2 * x[:, -3], x[:, -2] + x[:, -1]) for x in (joint, by_blocks))
        vc = _valid(dc)
        dice = {
            "value": value,
            "interval": _interval(_valid(db)),
            "registration_interval": _interval(vc),
            "chance": chance,
            "D": mixture_fit.D,
            "frac_above_chance": float(np.mean(vc > chance)),
        }

    holds = position["holds"]
    state = lambda f: state_from_fraction(f) if holds else "hypothesis"  # whether SE confirmed the AFM position
    drawn = (
        f"interval from {format_number(N_BOOT, 0)} block draws on the mean transform; with registration drawn jointly"
    )
    pos = f"AFM position {'checked' if holds else 'not checked'} by SE at {format_number(position['dist_um'], 3)} µm"
    ledger = []
    for c, v in rel.items():
        lo, hi = v["registration_interval_nm"]
        test = (
            f"mean of high-pass AFM height by EDS class, in the coverage; {drawn}, from {format_number(lo, 1)} "
            f"to {format_number(hi, 1)} nm, and Δh > 0 in {format_number(v['frac_positive'], 3)} of the draws; "
            f"{pos}"
        )
        ledger.append(
            Evidence(conclusion(c), v["delta_nm"], v["interval_nm"], {}, HIGH_PASS_UM, test, state(v["frac_positive"]))
        )
    if dice is not None:
        lo, hi = dice["registration_interval"]
        test = (
            f"pixels of EDS class {ctx.cfg.features.class_name} against the high component of the two-Gaussian "
            f"mixture on high-pass height in the coverage, rule fixed before the Dice and valid with D > "
            f"{format_number(D_THRESHOLD)} (D of {format_number(dice['D'], 2)}); chance of "
            f"{format_number(dice['chance'], 3)}; {drawn}, from {format_number(lo, 3)} to {format_number(hi, 3)}, "
            f"and above chance in {format_number(dice['frac_above_chance'], 3)} of the draws; {pos}"
        )
        ledger.append(
            Evidence(
                dice_name, dice["value"], dice["interval"], {}, grid.px_um[0], test, state(dice["frac_above_chance"])
            )
        )

    ctx.results["geometry"] = {
        "not_applicable": not_applicable,
        "channel": mat["channel"],
        "high_pass_um": HIGH_PASS_UM,
        "coverage_px": int(coverage.sum()),
        "px_by_class": px,
        "relief_by_class": rel,
        "dice": dice,
        "ledger": ledger,
    }
