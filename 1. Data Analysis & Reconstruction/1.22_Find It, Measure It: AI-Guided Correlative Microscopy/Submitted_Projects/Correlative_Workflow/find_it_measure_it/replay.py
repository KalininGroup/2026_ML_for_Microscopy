"""Replay without leakage on brass: the planner only sees what it bought, via `PurchasedData`.

The EDS comes from nested binomial thinning of the cube counts; the AFM, from the relief windows of plan.py, centered
on the blocks by the registration and cropped to the field. The heuristic, the random order, and the full raster run
on the same seeds, with the counterfactual by cuts against leakage and the negative control.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, get_args

import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit, logit
from scipy.stats import kendalltau

from find_it_measure_it.features import pits
from find_it_measure_it.geometry import PIT_DILATION_UM
from find_it_measure_it.imaging import band_pass
from find_it_measure_it.brass_materials import cu_zn_counts
from find_it_measure_it.core import Channel, Scene, EvidenceState, Evidence, state_from_fraction, format_number
from find_it_measure_it.request_parser import parse_request
from find_it_measure_it.plan import (
    AFM_REPOSITION_S,
    UNDECIDED_RANGE,
    REPOSITION_SENSITIVITY_S,
    candidate_blocks,
    cost_s,
    heuristic_plan,
    replacement_frames,
)
from find_it_measure_it.relief import BLOCK_UM, NOISE_FACTOR
from find_it_measure_it.sensors.afm import BAND_UM, height_nm, noise_background, aligned_retrace
from find_it_measure_it.sensors.eds import WALD_THRESHOLD, llr_binomial

if TYPE_CHECKING:  # only for the annotation: the pipeline will import this stage, and a runtime import would
    # create a cycle
    from find_it_measure_it.pipeline import Context

N_STEPS = 64  # acquired time of each pixel in 64 nested steps: 7.8 ms to 0.5 s per pixel
N_PILOT = 10  # blocks drawn with full time, for the phase fractions (pilot)
SEEDS = tuple(range(20))
GRID_STEP_S = 10.0  # time grid step for curves
EM_ITERATIONS = 300  # iterations of the binomial EM
LINE_MODELS = ("speed", "frequency")  # window line model in cost_s: with width (main) and without it
# ceiling for (a): the victory over the raster changes with two choices (independent review of 16/12); the numbers
# are fixed by tests
PLAN_CEILING = "undecidable"
INTERLACED_CEILING = "probable"  # the idea was born after seeing the brass; the new proof is the invented worlds
INTERLACED_BASELINES = ("full raster", "raster with stopping")
# what the replay of this run does not measure: study on invented worlds
INTERLACED_STUDY = (
    "outside this replay: in 60 invented worlds, it beats the raster with stopping in 58 and the full raster in 56; "
    "with half the lines, the relief class is the same in 0.995 of the polymer blocks and in 0.992 of the wire ones",
    "it does not choose regions: the gain comes from stopping on the EDS and the first pass with half the lines, and "
    "the plan with the same lines arrives before it",
    "not covered: the drift and the repositioning between the two passes",
)
PLAN_CONDITIONS = (
    "the frame rule: with the rule of the plan on the AFM field, where a frame covers all windows, 19 of 20 "
    "seeds; on the state grid, 9 of 20; buying windows until the cost reaches the frame cost, 0 of 20",
    "the measurement positions: with the EDS<->SEM bridge translation shifted by 1 sigma in y, 71 of 100 seeds, "
    "against 94 of 100 without the shift",
)
# the declared exemptions, with all letters in the result and in the tests of (a) and of (b)
EXEMPTIONS = (
    "positions by the registration made with all data (position oracle)",
    "each measurement lands exactly where the planner sent it",
)
NO_REPLAY_REASON = (
    "the replay runs only on brass, by time choice: bringing it to this sample would cost depth on the brass"
)


class UnpurchasedReadError(Exception):
    """A planner read data it did not purchase."""


def binomial_em(zn: np.ndarray, n: np.ndarray, it: int = EM_ITERATIONS) -> tuple[float, float, float]:
    """EM of two binomials per pixel: (f_cu, f_zn, Zn weight). Only pixels with n > 0."""
    ok = n > 0
    zn, n = zn[ok].astype(float), n[ok].astype(float)
    p = np.percentile(zn / n, [25, 75]).astype(float)
    w = 0.5
    for _ in range(it):
        l1 = zn * np.log(p[1]) + (n - zn) * np.log(1 - p[1]) + np.log(w)
        l0 = zn * np.log(p[0]) + (n - zn) * np.log(1 - p[0]) + np.log(1 - w)
        r = expit(l1 - l0)
        w = float(np.clip(r.mean(), 1e-3, 1 - 1e-3))
        p = np.array([((1 - r) * zn).sum() / ((1 - r) * n).sum(), (r * zn).sum() / (r * n).sum()])
    if p[0] > p[1]:
        p, w = p[::-1], 1 - w
    return float(p[0]), float(p[1]), w


@dataclass
class World:
    """What the replay knows about the brass. Fields marked “expensive” only reach the planner through
    PurchasedData."""

    n: int
    bsd_order: np.ndarray  # cheap: RMS of the saved height in the band, per block; NaN in the SE pit
    costs: dict
    block_px: list[np.ndarray]  # indices, in zn_px and cu_px, of the EDS pixels of each block
    zn_px: np.ndarray  # expensive: integer Zn K counts per EDS pixel of the blocks
    cu_px: np.ndarray  # expensive: Cu K
    t_px_s: np.ndarray  # acquired time per EDS pixel (metadata: per_pixel_metadata.realTime)
    raster_px: np.ndarray  # pixel index in the EDS map raster (row × 90 + column)
    window: list[tuple[slice, slice]]  # AFM window of each block, on the AFM grid
    footprint: list[np.ndarray]  # bool, in the window: AFM pixels whose center falls in the block
    background: list[np.ndarray]  # bool, in the window: footprint outside the margin of the SE pit (the noise)
    trace_nm: np.ndarray  # expensive
    retrace_nm: np.ndarray  # expensive
    afm_mask: np.ndarray
    px_afm: tuple[float, float]
    frame_lines: int
    frame_width_um: float  # the width of an AFM frame line, from the scene
    window_lines: int  # the relief window of plan.py: lines and width, equal in all blocks
    window_width_um: float
    t_raster_s: np.ndarray  # time in the EDS map raster at the end of each block pixel (metadata)
    t_map_s: float  # time of the whole EDS map (metadata)
    reposition_s: float = AFM_REPOSITION_S  # declared assumption of plan.py, with its sensitivity
    line_model: str = "speed"  # from LINE_MODELS: the main one; "frequency", the sensitivity
    cache: dict = field(default_factory=dict)

    def window_product(self, i: int, step: int = 1) -> dict:
        """Band RMS over the footprint and noise sums (trace − aligned retrace) ÷ √2 in the window background.
        Deterministic: the AFM has no thinning, and the same window serves all 20 seeds."""
        key = (i, step)
        if key not in self.cache:
            if step < 1 or step != int(step):
                raise ValueError(f"step of {format_number(step)} lines: the acquired resolution is the limit")
            s1 = (BAND_UM[0] / (self.px_afm[0] * step), BAND_UM[0] / self.px_afm[1])
            if min(s1) < 1:
                raise ValueError(
                    f"step of {format_number(step, 0)} lines: the band σ1 becomes "
                    f"{format_number(min(s1), 2)} px, below 1 px"
                )
            s2 = (BAND_UM[1] / (self.px_afm[0] * step), BAND_UM[1] / self.px_afm[1])
            fy, fx = self.window[i]
            row_offset = -fy.start % step  # the lines of one frame pass: 0, step, 2 × step…
            sl = (slice(fy.start + row_offset, fy.stop, step), fx)
            t, r, m = self.trace_nm[sl], self.retrace_nm[sl], self.afm_mask[sl]
            r_al, m_aligned, d = aligned_retrace(t, r, m, m)  # m: both passes together, the world mask
            bt, br = band_pass(t, m, s1, s2), band_pass(r_al, m_aligned, s1, s2)
            foot, noise_area = self.footprint[i][row_offset::step], self.background[i][row_offset::step] & m_aligned
            diff = (bt - br)[noise_area] / np.sqrt(2)
            self.cache[key] = {
                "rms_nm": float(np.sqrt(np.mean(bt[foot] ** 2))),
                "lines": t.shape[0],
                "rms_retrace_nm": float(np.sqrt(np.mean(br[foot & m_aligned] ** 2))),
                "noise_n": int(diff.size),
                "noise_s1": float(diff.sum()),
                "noise_s2": float((diff**2).sum()),
                "shift_px": (float(d[0]), float(d[1])),
            }
        return self.cache[key]

    def window_cost(self, i: int, step: int = 1) -> float:
        """Cost of the relief window of block i (cost_s of plan.py): its lines, decimated by the step, and, with
        the tip speed kept, the width; with the frequency kept, no width. Does not touch data."""
        if self.line_model not in LINE_MODELS:
            raise ValueError(self.line_model)
        width = self.window_width_um if self.line_model == "speed" else None
        return cost_s(
            "afm_window",
            self.costs,
            lines=len(range(0, self.window_lines, step)),
            width_um=width,
            frame_width_um=self.frame_width_um,
            reposition_s=self.reposition_s,
        )

    def permuted(self, perm: np.ndarray) -> World:
        """Negative control: the expensive data of block i come from block perm[i]; the SE and BSD stay in place."""
        take = lambda items: [items[k] for k in perm]
        return replace(
            self,
            block_px=take(self.block_px),
            window=take(self.window),
            footprint=take(self.footprint),
            background=take(self.background),
            cache={},
        )


def prepare(scene: Scene, transforms: dict, t_px_s: np.ndarray, costs: dict, relief_window: dict) -> World:
    """Candidates: blocks of the state grid (bsd_composition) entirely inside the AFM and the EDS (the AFM truth
    only exists in the measured field). Positions by the registration with all data: the declared oracle.
    relief_window: the one from plan.py (ctx.results["plan"]["cost"]["relief_window"]), owner of the lines and
    width; here it is only centered on the block, in the AFM, and cropped to the field."""
    sem, se = scene.channels["bsd_composition"], scene.channels["se"]
    tr, rt, cube, saved = (scene.channels[c] for c in ("afm_trace", "afm_retrace", "eds_cube", "saved_height"))
    t_afm, t_eds = transforms[("saved_height", "afm_trace")], transforms[("bsd_composition", "eds_cube")]
    block_slices, footprints = candidate_blocks(sem.mask, sem.px_um)
    px_s = np.array(sem.px_um)
    # the pit by the SE, which is cheap: dilated as in the geometry (order) and with the AFM noise margin (background)
    pit = np.any([f.mask for f in pits(se)], axis=0)
    pit_geometry = ndi.binary_dilation(pit, iterations=int(round(PIT_DILATION_UM / px_s[0])))
    pit_noise = noise_background(pit.shape, sem.px_um, pit)[1]
    # order: RMS of the saved height in the relief band; only the order matters, so the scale calibrated on the AFM
    # is left out
    s1, s2 = (tuple(f / p for p in sem.px_um) for f in BAND_UM)
    ok = np.isfinite(saved.data) & saved.mask & ~pit_geometry
    b = band_pass(np.nan_to_num(saved.data), ok, s1, s2)
    # AFM and EDS pixels taken to the SEM grid, to find the footprint of each block
    p_afm = np.indices(tr.data.shape, dtype=float).reshape(2, -1).T * np.array(tr.px_um)
    q_afm = (t_afm.apply(p_afm) / px_s).reshape(*tr.data.shape, 2)
    p_eds = np.indices(cube.mask.shape, dtype=float).reshape(2, -1).T * np.array(cube.px_um)
    q_eds = t_eds.apply(p_eds) / px_s
    cu, zn = cu_zn_counts(cube)
    if not (np.array_equal(cu, np.round(cu)) and np.array_equal(zn, np.round(zn))):
        raise ValueError("cube counts not integers: the binomial thinning requires counts")
    cu, zn = cu.astype(np.int64).ravel(), zn.astype(np.int64).ravel()
    afm_ok = tr.mask & rt.mask
    sy, sx = np.floor(q_afm[..., 0] + 0.5).astype(int), np.floor(q_afm[..., 1] + 0.5).astype(int)
    inside = (sy >= 0) & (sy < sem.data.shape[0]) & (sx >= 0) & (sx < sem.data.shape[1])
    afm_noise = np.zeros(tr.data.shape, bool)
    afm_noise[inside] = pit_noise[sy[inside], sx[inside]]
    nl, nc = int(relief_window["lines"]), int(round(relief_window["width_um"] / tr.px_um[1]))
    to_afm, to_eds = t_afm.inverse(), t_eds.inverse()
    order, pxb, win, foot, noise_area = [], [], [], [], []
    for (fy, fx), pg in zip(block_slices, footprints):
        corners = np.array(
            [[fy.start, fx.start], [fy.start, fx.stop - 1], [fy.stop - 1, fx.start], [fy.stop - 1, fx.stop - 1]]
        )
        a_corners = to_afm.apply(corners * px_s) / np.array(tr.px_um)
        e_corners = to_eds.apply(corners * px_s) / np.array(cube.px_um)
        if (
            a_corners.min() < 0
            or a_corners[:, 0].max() > tr.data.shape[0] - 1
            or a_corners[:, 1].max() > tr.data.shape[1] - 1
            or e_corners.min() < 0
            or e_corners[:, 0].max() > cube.mask.shape[0] - 1
            or e_corners[:, 1].max() > cube.mask.shape[1] - 1
        ):
            continue
        in_block = (
            (q_afm[..., 0] >= fy.start - 0.5)
            & (q_afm[..., 0] < fy.stop - 0.5)
            & (q_afm[..., 1] >= fx.start - 0.5)
            & (q_afm[..., 1] < fx.stop - 0.5)
        )
        if not afm_ok[in_block].all():
            continue
        cy, cx = to_afm.apply(np.array([[(pg[0] + pg[2]) / 2, (pg[1] + pg[3]) / 2]]))[0] / np.array(tr.px_um)
        y0, x0 = int(round(cy - (nl - 1) / 2)), int(round(cx - (nc - 1) / 2))
        y0, y1 = max(y0, 0), min(y0 + nl, tr.data.shape[0])
        x0, x1 = max(x0, 0), min(x0 + nc, tr.data.shape[1])
        eds_in_block = (
            (q_eds[:, 0] >= fy.start - 0.5)
            & (q_eds[:, 0] < fy.stop - 0.5)
            & (q_eds[:, 1] >= fx.start - 0.5)
            & (q_eds[:, 1] < fx.stop - 0.5)
            & cube.mask.ravel()
        )
        window = (slice(y0, y1), slice(x0, x1))
        order.append(np.sqrt(np.mean(b[fy, fx] ** 2)) if ok[fy, fx].all() else np.nan)
        pxb.append(np.nonzero(eds_in_block)[0])
        win.append(window)
        foot.append(in_block[window])
        noise_area.append(in_block[window] & ~afm_noise[window])
    used = np.unique(np.concatenate(pxb))
    t_end = np.cumsum(np.asarray(t_px_s, float).ravel())  # the map raster in the raster order
    new_index = -np.ones(cu.size, int)
    new_index[used] = np.arange(used.size)
    return World(
        n=len(win),
        bsd_order=np.array(order),
        costs=dict(costs),
        block_px=[new_index[p] for p in pxb],
        zn_px=zn[used],
        cu_px=cu[used],
        t_px_s=np.asarray(t_px_s, float).ravel()[used],
        raster_px=used,
        window=win,
        footprint=foot,
        background=noise_area,
        trace_nm=height_nm(tr),
        retrace_nm=height_nm(rt),
        afm_mask=afm_ok,
        px_afm=tr.px_um,
        frame_lines=tr.data.shape[0],
        frame_width_um=tr.data.shape[1] * tr.px_um[1],
        window_lines=nl,
        window_width_um=float(relief_window["width_um"]),
        t_raster_s=t_end[used],
        t_map_s=float(t_end[-1]),
    )


class PurchasedData:
    """The planner's only access to expensive data: each purchase charges instrument time and goes into the record;
    reading what was not purchased raises UnpurchasedReadError. The thinning is drawn once per seed, for the whole
    map: the counts of each pixel split into 64 equal steps (multinomial), and the first k are the binomial thinning
    with t ÷ t_acquired = k ÷ 64, nested and independent of the purchase order."""

    def __init__(self, world: World, seed: int):
        self.world = world
        rng = np.random.default_rng(seed)
        uniform = np.full(N_STEPS, 1 / N_STEPS)
        self._zn = rng.multinomial(world.zn_px, uniform)
        self._cu = rng.multinomial(world.cu_px, uniform)
        self.steps = np.zeros(world.n, int)
        self.afm_step = np.zeros(world.n, int)  # 0: window not purchased
        self.t = 0.0
        self.purchases: list[tuple] = []  # (start t, type, block, quantity, cost in s)
        self.reads: list[tuple] = []  # (type, block)

    def _charge(self, kind, i, quantity, cost):
        self.purchases.append((self.t, kind, i, quantity, float(cost)))
        self.t += float(cost)

    def buy_eds(self, i: int, steps: int = 1, cost: float | None = None) -> None:
        if self.steps[i] + steps > N_STEPS:
            raise ValueError(f"block {i}: {self.steps[i] + steps} steps exceed the acquired time ({N_STEPS})")
        px = self.world.block_px[i]
        self._charge("eds", i, steps, steps / N_STEPS * self.world.t_px_s[px].sum() if cost is None else cost)
        self.steps[i] += steps

    def buy_afm(self, i: int, step: int = 1, cost: float | None = None) -> None:
        self._charge("afm", i, step, self.world.window_cost(i, step) if cost is None else cost)
        self.afm_step[i] = step

    def wait(self, cost: float) -> None:
        self._charge("wait", -1, 0, cost)

    def eds_pixels(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(zn, cu) per pixel of the block, in the purchased steps."""
        self.reads.append(("eds", i))
        px, k = self.world.block_px[i], self.steps[i]
        return self._zn[px, :k].sum(1), self._cu[px, :k].sum(1)

    def afm(self, i: int) -> dict:
        self.reads.append(("afm", i))
        if not self.afm_step[i]:
            raise UnpurchasedReadError(f"AFM window of block {i} read without purchase")
        return self.world.window_product(i, int(self.afm_step[i]))


class Knowledge:
    """What the planner knows, only from what it bought: phase fractions by EM on the purchased pixels (refit when
    the blocks with EDS double, starting from the pilot), AFM noise from the purchased windows, base rate of relief."""

    def __init__(self, dc: PurchasedData, fractions: tuple | None = None):
        self.dc, n = dc, dc.world.n
        self.fractions = fractions  # (f_cu, f_zn, Zn weight); given, stay fixed, without the EM
        self.zn_b, self.cu_b = np.zeros(n), np.zeros(n)
        self.has_eds = np.zeros(n, bool)
        self.rms = np.full(n, np.nan)
        self.sums = np.zeros((n, 3))  # n, Σd, Σd² of the noise per window; a new purchase replaces
        self.s_noise = np.zeros(3)
        self._next_fit = N_PILOT if fractions is None else np.inf

    def read_eds(self, i: int) -> None:
        zn, cu = self.dc.eds_pixels(i)
        self.zn_b[i], self.cu_b[i], self.has_eds[i] = zn.sum(), cu.sum(), True
        if self.has_eds.sum() >= self._next_fit or (self.has_eds.all() and self.dc.steps.min() == N_STEPS):
            self._refit()  # and at the end of the map: everything purchased gives the reference
            # fractions
            self._next_fit *= 2

    def _refit(self) -> None:
        blocks = np.nonzero(self.has_eds)[0]
        z, c = zip(*(self.dc.eds_pixels(i) for i in blocks))
        z, c = np.concatenate(z), np.concatenate(c)
        self.fractions = binomial_em(z, z + c)

    def read_afm(self, i: int) -> None:
        p = self.dc.afm(i)
        self.rms[i] = p["rms_nm"]
        # noise varies across the frame: each window is weighted by area, not by lines, or half a pass shifts the
        # threshold
        self.sums[i] = self.dc.afm_step[i] * np.array([p["noise_n"], p["noise_s1"], p["noise_s2"]])
        self.s_noise = self.sums.sum(0)

    def llr(self, i=slice(None)):
        """log ratio “Zn-rich” ÷ “Cu-rich” of the block, without prior (0 before the pilot)."""
        if self.fractions is None:
            return np.zeros(self.dc.world.n)[i]
        return llr_binomial(self.zn_b[i], self.cu_b[i], self.fractions[0], self.fractions[1])

    def p_cu(self, i=slice(None)):
        pz = 0.5 if self.fractions is None else self.fractions[2]
        return expit(logit(1 - pz) - self.llr(i))

    def noise_nm(self) -> float | None:
        n, s1, s2 = self.s_noise
        return None if n < 2 else float(np.sqrt(s2 / n - (s1 / n) ** 2))

    def threshold_nm(self) -> float | None:
        r = self.noise_nm()
        return None if r is None else NOISE_FACTOR * r

    def p_relief(self, i=slice(None)):
        limit, measured = self.threshold_nm(), np.isfinite(self.rms)
        if limit is None:
            return np.full(self.dc.world.n, 0.5)[i]
        high = measured & (self.rms > limit)
        base = (high.sum() + 1) / (measured.sum() + 2)  # base rate with uniform prior: 0.5 without measurement
        return np.where(measured, high.astype(float), base)[i]

    def p(self, i=slice(None)):
        return self.p_cu(i) * self.p_relief(i)

    def estimated_rms(self) -> np.ndarray:
        measured = np.isfinite(self.rms)
        return np.where(measured, self.rms, np.median(self.rms[measured]) if measured.any() else 0.0)


def execute(action: tuple, knowledge: Knowledge) -> None:
    """("eds", i): Wald step by step, without prior; before the fractions, full time (pilot).
    ("eds_full", i[, cost]), ("afm", i[, cost[, step]]) and ("wait", cost), from the rasters."""
    dc, kind = knowledge.dc, action[0]
    if kind == "eds":
        i = action[1]
        if knowledge.fractions is None:
            dc.buy_eds(i, N_STEPS - dc.steps[i])
            knowledge.read_eds(i)
            return
        while dc.steps[i] < N_STEPS and abs(knowledge.llr(i)) < WALD_THRESHOLD:
            dc.buy_eds(i, 1)
            knowledge.read_eds(i)
    elif kind == "eds_full":
        dc.buy_eds(action[1], N_STEPS - dc.steps[action[1]], cost=action[2] if len(action) > 2 else None)
        knowledge.read_eds(action[1])
    elif kind == "afm":
        dc.buy_afm(action[1], action[3] if len(action) > 3 else 1, cost=action[2] if len(action) > 2 else None)
        knowledge.read_afm(action[1])
    elif kind == "wait":
        dc.wait(action[1])
    else:
        raise ValueError(kind)


# ------------------------------------------------------------------ policies: lazy action generators
def pilot(n: int, seed: int) -> list[tuple]:
    """N_PILOT blocks drawn with full time, for the phase fractions."""
    return [("eds_full", int(i)) for i in np.random.default_rng(1000 + seed).choice(n, N_PILOT, replace=False)]


def frame_cost(m: World) -> float:
    """cost_s("afm_frame") of plan.py: the AFM frame lines and the repositioning."""
    return cost_s("afm_frame", m.costs, lines=m.frame_lines, reposition_s=m.reposition_s)


def frame(knowledge: Knowledge) -> Iterator[tuple]:
    """The afm_frame action (plan.py): the repositioning and the whole AFM frame, line by line. Each block enters
    when the last line of its window was acquired; an already purchased window is not bought again."""
    m, dc = knowledge.dc.world, knowledge.dc
    t = 0.0
    for end, i in sorted(
        (m.reposition_s + m.costs["afm_line"] * m.window[i][0].stop, i) for i in range(m.n) if not dc.afm_step[i]
    ):
        yield ("afm", i, end - t)
        t = end
    yield ("wait", frame_cost(m) - t)


def switch_to_frame(knowledge: Knowledge) -> bool:
    """The rule of plan.py (replacement_frames) at the time of an expensive purchase, over the windows of undecided
    blocks without AFM, with full cost. In the coordinates of the AFM field, with the windows cropped to it: the
    replay only has data in the acquired field, and there one frame covers all."""
    m, dc, p = knowledge.dc.world, knowledge.dc, knowledge.p()
    pending = np.nonzero((UNDECIDED_RANGE[0] < p) & (p < UNDECIDED_RANGE[1]) & (dc.afm_step == 0))[0]
    py, px = m.px_afm
    foot = [(fy.start * py, fx.start * px, fy.stop * py, fx.stop * px) for fy, fx in (m.window[i] for i in pending)]
    q = replacement_frames(
        foot, [m.window_cost(i) for i in pending], (m.frame_lines * py, m.frame_width_um), frame_cost(m)
    )
    if len(q) > 1 or (len(q) == 1 and q[0][1].size != pending.size):
        raise ValueError(
            f"replacement_frames returned {len(q)} frames for {pending.size} windows in the AFM field, "
            "where a single frame covers all"
        )
    return bool(q)


def heuristic(knowledge: Knowledge, order: np.ndarray, with_frame: bool = True) -> Iterator[tuple]:
    """The standard plan (plan.py) with the given order: EDS of the block and, if it remains undecided, the AFM: the
    window, or the whole frame when the rule puts it in place of the missing windows (switch_to_frame). Without the
    frame, only windows."""
    dc = knowledge.dc
    n = dc.world.n
    for i, k in heuristic_plan(order, lambda i: float(knowledge.p(i)), np.ones(n, bool), np.ones(n, bool)):
        if k == "cheap":
            yield ("eds", i)
        elif not dc.afm_step[i]:  # the window may already have come in the frame
            yield from (frame(knowledge) if with_frame and switch_to_frame(knowledge) else [("afm", i)])


def full_raster(knowledge: Knowledge) -> Iterator[tuple]:
    """Full raster: the AFM frame and then the EDS map pixel by pixel, in the order of real acquisition
    (SEM, BSD and AFM in one session; the EDS 13.4 h later). Each block enters when its last EDS pixel was acquired."""
    m = knowledge.dc.world
    yield from frame(knowledge)
    t = 0.0
    for te, i in sorted((float(m.t_raster_s[m.block_px[i]].max()), i) for i in range(m.n)):
        yield ("eds_full", i, te - t)
        t = te
    yield ("wait", m.t_map_s - t)


def with_stopping(knowledge: Knowledge) -> Iterator[tuple]:
    """The AFM frame and then the EDS with Wald stopping, without a plan: separates the gain of the stopping from the
    gain of the rest."""
    yield from frame(knowledge)
    yield from (("eds", i) for i in range(knowledge.dc.world.n))


def scan_pass(knowledge: Knowledge, start: int) -> Iterator[tuple]:
    """One pass of the AFM frame with half the lines, the even (start 0) or the odd (1), which complete the window.
    Each pass pays the repositioning."""
    if start and not (knowledge.dc.afm_step == 2).all():  # the full window joins the two passes: the even lines
        # already paid
        raise ValueError("the pass of the odd lines only completes windows with the even lines already purchased")
    m, t = knowledge.dc.world, 0.0
    cost = lambda end: m.reposition_s + m.costs["afm_line"] * len(range(start, end, 2))
    for end, i in sorted((cost(m.window[i][0].stop), i) for i in range(m.n)):
        yield ("afm", i, end - t, 2 - start)
        t = end
    yield ("wait", cost(m.frame_lines) - t)


def interlaced(knowledge: Knowledge) -> Iterator[tuple]:
    """Interlaced raster: the even lines of the frame, the EDS with Wald stopping and the odd lines. No region choice:
    the answer comes after the first pass and ends the same as with_stopping."""
    yield from scan_pass(knowledge, 0)
    yield from (("eds", i) for i in range(knowledge.dc.world.n))
    yield from scan_pass(knowledge, 1)


def random_order(n: int, seed: int) -> np.ndarray:
    """The order of the baseline “random order”, drawn per seed."""
    return np.random.default_rng(2000 + seed).random(n)


# name → generator: the extension point of the tasks that use replays
POLICIES: dict[str, Callable[[Knowledge, int], Iterator[tuple]]] = {
    "heuristic": lambda knowledge, s: heuristic(knowledge, knowledge.dc.world.bsd_order),
    "random order": lambda knowledge, s: heuristic(knowledge, random_order(knowledge.dc.world.n, s)),
    "full raster": lambda knowledge, s: full_raster(knowledge),
    "raster with stopping": lambda knowledge, s: with_stopping(knowledge),
    "interlaced raster": lambda knowledge, s: interlaced(knowledge),
}
# the negative control measures the order, and with the frame the order does not count on brass: it runs only
# with windows
WINDOWS_ONLY: dict[str, Callable] = {
    "heuristic": lambda knowledge, s: heuristic(knowledge, knowledge.dc.world.bsd_order, with_frame=False),
    "random order": lambda knowledge, s: heuristic(knowledge, random_order(knowledge.dc.world.n, s), with_frame=False),
}
WITH_PILOT: set[str] = set(POLICIES) - {"full raster"}


# ------------------------------------------------------------------ reference and metrics
def reference(world: World) -> dict:
    """The answer with all data, through the same path as the planner: everything purchased, full time."""
    dc = PurchasedData(world, 0)
    knowledge = Knowledge(dc)
    for i in range(world.n):
        dc.buy_eds(i, N_STEPS)
        dc.buy_afm(i)
    knowledge._next_fit = np.inf
    for i in range(world.n):
        knowledge.read_eds(i)
        knowledge.read_afm(i)
    knowledge._refit()
    p = knowledge.p()
    return {
        "p": p,
        "target": p > 0.5,
        "rms_nm": knowledge.rms.copy(),
        "noise_nm": knowledge.noise_nm(),
        "fractions": knowledge.fractions,
        "p_cu": knowledge.p_cu(),
    }


def metrics(knowledge: Knowledge, ref: dict) -> np.ndarray:
    """(Brier, accuracy, F1, Kendall τ, median relative error of roughness on targets)."""
    p, a = knowledge.p(), ref["target"]
    pred = p > 0.5
    tp, fp, fn = np.sum(pred & a), np.sum(pred & ~a), np.sum(~pred & a)
    f1 = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    tau = kendalltau(p, ref["p"]).statistic
    error = np.median(np.abs(knowledge.estimated_rms()[a] - ref["rms_nm"][a]) / ref["rms_nm"][a]) if a.any() else 0.0
    return np.array([np.mean((p - a) ** 2), np.mean(pred == a), f1, 0.0 if np.isnan(tau) else tau, error])


METRIC_NAMES = ("brier", "accuracy", "f1", "tau_kendall", "roughness_error")


def run_policy(
    world: World, ref: dict, policy: str, seed: int, generator=None, dc: PurchasedData | None = None
) -> dict:
    """One run: events (t at the end of each action, metrics after it, purchases up to there), the purchases and the
    reads."""
    dc = PurchasedData(world, seed) if dc is None else dc
    knowledge = Knowledge(dc)
    events = [(0.0, metrics(knowledge, ref), 0)]
    gen = generator(knowledge, seed) if generator else POLICIES[policy](knowledge, seed)
    actions = pilot(world.n, seed) if policy in WITH_PILOT else []
    for action in itertools.chain(actions, gen):
        execute(action, knowledge)
        events.append((dc.t, metrics(knowledge, ref), len(dc.purchases)))
    return {
        "events": events,
        "t_end": dc.t,
        "purchases": dc.purchases,
        "reads": dc.reads,
        "p": knowledge.p(),
        "fractions": knowledge.fractions,
        "noise_nm": knowledge.noise_nm(),
    }


def on_grid(events: list, grid: np.ndarray) -> np.ndarray:
    """(len(grid), metrics): at each t of the grid, the metrics of the last action finished by t."""
    t = np.array([e[0] for e in events])
    k = np.searchsorted(t, grid, side="right") - 1
    return np.stack([e[1] for e in events])[k]


def summary(policy_runs: dict, horizon_s: float, grid: np.ndarray) -> dict:
    """Per policy: curves (median and 10% to 90% band over the seeds) and numbers per seed."""
    output = {}
    inside = grid <= horizon_s
    for name, items in policy_runs.items():
        G = np.stack([on_grid(r["events"], grid) for r in items])  # (seeds, grid, metrics)
        f1 = G[:, :, 2]
        t90 = np.array([grid[np.argmax(x >= 0.9)] if (x >= 0.9).any() else np.nan for x in f1])
        output[name] = {
            "curves": {
                m: {
                    "median": np.median(G[:, :, k], 0),
                    "p10": np.percentile(G[:, :, k], 10, 0),
                    "p90": np.percentile(G[:, :, k], 90, 0),
                }
                for k, m in enumerate(METRIC_NAMES)
            },
            "mean_brier": G[:, inside, 0].mean(1),
            "mean_f1": f1[:, inside].mean(1),
            "t90_s": t90,
            "t_end_s": np.array([r["t_end"] for r in items]),
        }
    return output


def counterfactual(world: World, policy_run: dict, seed: int, until: int | None = None) -> PurchasedData:
    """The data from the first “until” purchases of the run (all, without “until”) stay, and everything else becomes
    noise: the EDS steps beyond the purchased ones and the AFM outside the purchased windows. Without leakage, the
    policy repeats the purchases up to the index “until”, which can only depend on the previous ones; with
    “until” = None, it repeats everything and the same answer."""
    rng = np.random.default_rng(99)
    steps, windows = np.zeros(world.n, int), set()
    for _, kind, i, quantity, _ in policy_run["purchases"][:until]:
        if kind == "eds":
            steps[i] += quantity
        elif kind == "afm":
            windows.add((i, quantity))
    purchased = np.zeros(world.trace_nm.shape, bool)
    for i, step in windows:
        fy, fx = world.window[i]
        purchased[fy.start + -fy.start % step : fy.stop : step, fx] = True  # only the lines of the purchased pass
    fake = lambda a: np.where(purchased, a, rng.normal(0.0, 50.0, a.shape))
    dc = PurchasedData(replace(world, trace_nm=fake(world.trace_nm), retrace_nm=fake(world.retrace_nm), cache={}), seed)
    # the thinning has already been drawn: the integer counts of the World, which no purchase delivers, also become
    # noise
    dc.world = replace(
        dc.world,
        zn_px=rng.integers(0, 30 * N_STEPS, world.zn_px.shape),
        cu_px=rng.integers(0, 30 * N_STEPS, world.cu_px.shape),
    )
    for i in range(world.n):
        px = world.block_px[i]
        dc._zn[np.ix_(px, np.arange(steps[i], N_STEPS))] = rng.integers(0, 30, (px.size, N_STEPS - steps[i]))
        dc._cu[np.ix_(px, np.arange(steps[i], N_STEPS))] = rng.integers(0, 30, (px.size, N_STEPS - steps[i]))
    return dc


# ------------------------------------------------------------------ stage
def eds_time_per_pixel(cube: Channel) -> np.ndarray:
    """The acquired time of each pixel of the EDS map (per_pixel_metadata.realTime), from the declared sidecar of
    the cube."""
    return np.asarray(cube.origin["sidecar"]["per_pixel_metadata"]["realTime"], float)


def repeats(
    world: World, ref: dict, name: str, seed: int, policy_run: dict, until: int | None = None, generator=None
) -> bool:
    """In the counterfactual world cut at “until”, the policy repeats the purchases up to the index “until” and the
    metrics of the state before it: a fixed-order strategy repeats the purchases even reading without paying. Without
    “until”, it repeats everything and the same answer."""
    r1 = run_policy(world, ref, name, seed, generator=generator, dc=counterfactual(world, policy_run, seed, until))
    purchases = policy_run["purchases"]
    n = len(purchases) if until is None else until + 1
    state = lambda r: [(t, *v) for t, v, k in r["events"] if until is None or k <= until]
    return (
        r1["purchases"][:n] == purchases[:n]
        and state(r1) == state(policy_run)
        and (until is not None or len(r1["purchases"]) == n and np.array_equal(r1["p"], policy_run["p"]))
    )


def cuts(policy_run: dict) -> tuple:
    """The cuts of the counterfactual: the start, the end of the pilot, the first AFM purchase of each step and the
    end."""
    afm = {}
    for k, c in enumerate(policy_run["purchases"]):
        if c[1] == "afm":
            afm.setdefault(c[3], k)
    return (0, N_PILOT, *afm.values(), None)


def evaluate(world: World, ref: dict, reposition_s: float, line_model: str = "speed", control: bool = False) -> dict:
    """The policies on the 20 seeds with one repositioning and one AFM line model; with control, the counterfactual
    and the negative."""
    m = replace(world, reposition_s=reposition_s, line_model=line_model, cache=world.cache)
    runs = {name: [run_policy(m, ref, name, s) for s in SEEDS] for name in POLICIES}
    H = runs["full raster"][0]["t_end"]
    grid = np.arange(0.0, max(r["t_end"] for v in runs.values() for r in v) + GRID_STEP_S, GRID_STEP_S)
    R = summary(runs, H, grid)
    h, t90 = R["heuristic"], {n: np.nan_to_num(v["t90_s"], nan=np.inf) for n, v in R.items()}  # not reaching: later
    both_true = lambda a, b: float(np.mean((R[a]["mean_brier"] < R[b]["mean_brier"]) & (t90[a] < t90[b])))
    baselines = ("random order", "full raster")
    out = {
        "horizon_s": H,
        "grid_s": grid,
        "policies": R,
        "wins": {b: float(np.mean(h["mean_brier"] < R[b]["mean_brier"])) for b in baselines},
        "arrives_first": {b: float(np.mean(t90["heuristic"] < t90[b])) for b in baselines},
        "both_criteria": {b: both_true("heuristic", b) for b in baselines},
        "interlaced_both_criteria": {b: both_true("interlaced raster", b) for b in INTERLACED_BASELINES},
    }
    if control:
        out["leakage_free"] = {n: all(repeats(m, ref, n, 0, runs[n][0], k) for k in cuts(runs[n][0])) for n in POLICIES}

        # in the mean F1 (the Brier did not separate the two even without shuffling), only with windows
        # (WINDOWS_ONLY)
        def pair(world: World, r: dict, s: int) -> dict:
            return summary({n: [run_policy(world, r, n, s, generator=WINDOWS_ONLY[n])] for n in WINDOWS_ONLY}, H, grid)

        diff = lambda Rx, k: Rx["heuristic"][k] - Rx["random order"][k]
        unshuffled = [pair(m, ref, s) for s in SEEDS]
        shuffled = []
        for s in SEEDS:
            mp = m.permuted(np.random.default_rng(3000 + s).permutation(m.n))
            shuffled.append(pair(mp, reference(mp), s))
        band = lambda d: np.percentile(d, [10, 50, 90]).tolist()
        cn = {
            k: {
                "unshuffled": band([float(diff(x, k)[0]) for x in unshuffled]),
                "shuffled": band([float(diff(x, k)[0]) for x in shuffled]),
                "with_frame_unshuffled": band(diff(R, k)),
            }
            for k in ("mean_f1", "mean_brier")
        }
        f1 = cn["mean_f1"]
        cn["passes"] = bool(f1["unshuffled"][0] > 0 and f1["shuffled"][0] <= 0 <= f1["shuffled"][2])
        q = f1["with_frame_unshuffled"]  # no advantage to erase, the control with the frame is uninformative
        cn["with_frame"] = "uninformative" if q[0] <= 0 <= q[2] else "informative"
        out["negative_control"] = cn
    return out


def verdict(f: float, ceiling: EvidenceState = "established") -> tuple[str, EvidenceState]:
    """The value and the state of “the plan wins” by the fraction f of the seeds, with the same cuts: between 0.2 and
    0.8, or with the ceiling at “undecidable”, there is no winner."""
    if 0.2 < f < 0.8 or ceiling == "undecidable":
        return "no winner", "undecidable"
    state = max(state_from_fraction(max(f, 1 - f)), ceiling, key=get_args(EvidenceState).index)  # the weaker one
    return "wins" if f >= 0.8 else "loses", state


def _format_quantiles(q, decimals=4) -> str:
    """[p10, p50, p90] as “median [10%; 90%]” in the book text."""
    return f"{format_number(q[1], decimals)} [{format_number(q[0], decimals)}; {format_number(q[2], decimals)}]"


def _exemptions_text() -> str:
    return "declared exemptions: " + " and ".join(f'"{i}"' for i in EXEMPTIONS)


def replay_stage(ctx: Context) -> None:
    """Only on brass: the efficiency proof on real data, with the declared exemptions. Three claims: (a) the plan
    reaches the targets before the full raster, and with lower Brier; (b) the BSD order adds information (it beats the
    random order); (c) the interlaced raster reaches the targets before the other rasters, and with lower Brier, in
    all cost variants. The relief window is the one from plan.py, which runs before: without it, KeyError, no fallback
    value. The targets are those of the example request of the brass: with another query, the replay does not prove the
    plan of this run, and the stage publishes the reason without running."""
    example, interpretation = parse_request(ctx.cfg.example_request)
    if ctx.results["plan"]["query"] != example.model_dump():
        reason = (
            f"the replay proves the plan of the example request ({interpretation}); the query of this run is another"
        )
        ctx.results["replay"] = {"not_applicable": {"replay": reason}, "ledger": []}
        return
    relief_window = ctx.results["plan"]["cost"]["relief_window"]
    if relief_window is None:  # the plan_stage publishes None when the plan has no relief window
        raise KeyError("relief_window: the plan_stage did not publish the relief window")
    scene = ctx.scene
    world = prepare(
        scene, scene.transforms, eds_time_per_pixel(scene.channels["eds_cube"]), ctx.cfg.costs_s, relief_window
    )
    ref = reference(world)
    # the six variants are independent and deterministic: one per process, with the same result
    variants = [(model, d) for model in LINE_MODELS for d in REPOSITION_SENSITIVITY_S]
    arguments = zip(*((world, ref, d, model, d == AFM_REPOSITION_S) for model, d in variants))
    with ProcessPoolExecutor(len(variants)) as ex:
        done = list(ex.map(evaluate, *arguments))
    by_model = {}
    for (model, d), r in zip(variants, done):
        by_model.setdefault(model, {})[str(int(d))] = r
    base = by_model["speed"][str(int(AFM_REPOSITION_S))]  # the main one: tip speed kept, declared hypothesis
    R, n = base["policies"], len(SEEDS)
    b = {k: np.percentile(v["mean_brier"], [10, 50, 90]) for k, v in R.items()}
    cost = (
        f"cost of the plan with the tip speed kept (declared hypothesis) and repositioning of "
        f"{format_number(AFM_REPOSITION_S, 0)} s; mean Brier in [0; {format_number(base['horizon_s'], 0)} s], "
        f"median [10%; 90%] in {format_number(n, 0)} seeds: "
        + "; ".join(f"{k} {_format_quantiles(q)}" for k, q in b.items())
    )
    fa = base["both_criteria"]["full raster"]
    value_a, state_a = verdict(fa, PLAN_CEILING)
    leaked = [k for k, v in base["leakage_free"].items() if not v]
    test_a = (
        cost + f"; against the full raster, the heuristic has lower Brier in "
        f"{format_number(100 * base['wins']['full raster'], 0)}% of the seeds, reaches F1 ≥ 0.9 earlier in "
        f"{format_number(100 * base['arrives_first']['full raster'], 0)}% and both in "
        f"{format_number(round(fa * n), 0)} of {format_number(n, 0)} (f = {format_number(fa, 2)}); "
        f'state "{PLAN_CEILING}", because the conclusion depends on two conditions: '
        f"{'; and '.join(PLAN_CONDITIONS)}; the win also only appears "
        f"after afm_frame was added, a change made after seeing the number; counterfactual by cuts: "
        f"{'leakage in ' + ', '.join(leaked) if leaked else 'no leakage'}; " + _exemptions_text()
    )
    fb = base["wins"]["random order"]
    value_b, state_b = verdict(fb)
    d = np.percentile(R["heuristic"]["mean_brier"] - R["random order"]["mean_brier"], [10, 50, 90])
    cn, cf = base["negative_control"], by_model["frequency"][str(int(AFM_REPOSITION_S))]["negative_control"]
    no_advantage = (
        ": the plan does not use the expensive data when it buys the frame"
        if cn["with_frame"] == "uninformative"
        else ""
    )
    test_b = (
        cost + f"; mean Brier of the heuristic − that of the random order, paired: {_format_quantiles(d)}; "
        f"the heuristic wins in {format_number(100 * fb, 0)}% of the seeds; the contract criterion, "
        f'"beats the random order", '
        f"{'was shown' if value_b == 'wins' else 'was not shown'} with the real costs; "
        f"negative control: with the frame, {cn['with_frame']} (F1 without shuffling "
        f"{_format_quantiles(cn['mean_f1']['with_frame_unshuffled'])}{no_advantage}); only with windows, "
        f"{'passes' if cn['passes'] else 'fails'} with the tip speed kept (F1 without shuffling "
        f"{_format_quantiles(cn['mean_f1']['unshuffled'])}) and "
        f"{'passes' if cf['passes'] else 'fails'} with the frequency kept "
        f'({_format_quantiles(cf["mean_f1"]["unshuffled"])}); the F1 and the "only with windows" of the '
        f"control were chosen after the number; " + _exemptions_text()
    )
    # (c) holds by the worst fraction among the cost variants and the two baselines. The line model only changes the
    # cost of individual windows, which no raster buys: the distinct variants are the repositionings
    fc = min(f for v in by_model.values() for r in v.values() for f in r["interlaced_both_criteria"].values())
    value_c, state_c = verdict(fc, INTERLACED_CEILING)
    median = lambda k: "; ".join(
        f"{name} {format_number(float(np.median(R[name][k])), 0)} s"
        for name in ("interlaced raster", *INTERLACED_BASELINES, "heuristic")
    )
    test_c = (
        cost + f"; the interlaced raster reaches F1 ≥ 0.9 earlier and with lower Brier in at least "
        f"{format_number(round(fc * n), 0)} of {format_number(n, 0)} seeds against each of the two rasters, "
        f"with each of the {len(REPOSITION_SENSITIVITY_S)} repositionings (f = {format_number(fc, 2)}); "
        f"median until F1 ≥ 0.9: {median('t90_s')}; end: {median('t_end_s')}; "
        f'ceiling "{INTERLACED_CEILING}": the idea was born after seeing data from this sample; '
        + "; ".join(INTERLACED_STUDY)
        + "; "
        + _exemptions_text()
    )
    ledger = [
        Evidence(
            "the recommended plan reaches the targets before the full raster, and with lower Brier",
            value_a,
            (float(b["heuristic"][0]), float(b["heuristic"][2])),
            {},
            BLOCK_UM,
            test_a,
            state_a,
        ),
        Evidence("the BSD order adds information", value_b, (float(d[0]), float(d[2])), {}, BLOCK_UM, test_b, state_b),
        Evidence(
            "the interlaced raster reaches the targets before the other rasters, and with lower Brier",
            value_c,
            (float(b["interlaced raster"][0]), float(b["interlaced raster"][2])),
            {},
            BLOCK_UM,
            test_c,
            state_c,
        ),
    ]
    ctx.results["replay"] = {
        "candidates": world.n,
        "targets": int(ref["target"].sum()),
        "window": {"lines": world.window_lines, "width_um": world.window_width_um},
        "reference": {
            "noise_nm": ref["noise_nm"],
            "fractions": ref["fractions"],
            "cu_rich_fraction": float(np.mean(ref["p_cu"] > 0.5)),
        },
        "variants": by_model,
        "exemptions": list(EXEMPTIONS),
        "conditions": list(PLAN_CONDITIONS),
        "study": list(INTERLACED_STUDY),
        "not_applicable": {},
        "ledger": ledger,
    }


def no_replay_stage(ctx: Context) -> None:
    """Polymer and wire: no replay, with the reason in the report."""
    ctx.results["replay"] = {"not_applicable": {"replay": NO_REPLAY_REASON}, "ledger": []}
