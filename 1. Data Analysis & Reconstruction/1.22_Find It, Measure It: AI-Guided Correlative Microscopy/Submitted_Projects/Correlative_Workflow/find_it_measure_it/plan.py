"""Measurement plan: action costs, the per-candidate heuristic, replacing AFM windows with full
frames, and the request response. BLOCK_UM comes from relief.py and BAND_UM from
sensors/afm.py; the relief block is also that of case a.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import softmax

from find_it_measure_it.core import Action, Channel, Evidence, state_from_fraction, format_number
from find_it_measure_it.request_parser import QUERY_SCHEMA, parse_request, interpret
from find_it_measure_it.registration import on_grid
from find_it_measure_it.relief import BLOCK_UM, NOISE_FACTOR, notable_relief, relative_relief, block_rms
from find_it_measure_it.sensors.afm import BAND_UM, passes_in_band

if TYPE_CHECKING:  # only for the annotation: the pipeline imports this stage, and a
    # runtime import would create a cycle
    from find_it_measure_it.pipeline import Context

UNDECIDED_RANGE = (0.05, 0.95)  # undecided range for membership probabilities
AFM_REPOSITION_S = 60.0  # stated assumption: the metadata lacks the time to move and re-engage the tip
REPOSITION_SENSITIVITY_S = (0.0, 60.0, 300.0)
SE_IMAGE_S = 30.0  # stated assumption: "tens of seconds"
OBJECTIVE_MEASUREMENT = {"roughness": "afm_window", "stiffness": "fire_frame", "composition": "eds_map"}
CHANNEL_ACTION = {"eds": "eds_block", "afm": "afm_window", "fire": "fire_frame"}  # by channel name prefix
WINDOW_TO_FRAME = {"afm_window": "afm_frame", "fire_frame": "fire_frame"}  # the needle's line-by-line measurements
_COST_KEY = {
    "afm_window": "afm_line",
    "afm_frame": "afm_line",
    "fire_frame": "fire_line",
    "eds_map": "eds_pixel",
    "eds_block": "eds_pixel",
}  # the costs_s key for each action


def cost_s(
    kind: str,
    costs: dict[str, float],
    lines: int = 0,
    pixels: int = 0,
    width_um: float | None = None,
    frame_width_um: float | None = None,
    reposition_s: float = AFM_REPOSITION_S,
) -> float:
    """Seconds of an action; NaN without the action key in `costs`, as in the wire.

    afm_window: lines × the window's line time + repositioning. With `width_um`, the tip scans the window at frame
    speed, and the line costs afm_line × width_um ÷ frame_width_um (the stated assumption); without it, the line costs
    the frame's line time regardless of width (the line frequency kept, the old model).
    """
    if kind == "se_image":
        return SE_IMAGE_S
    unit = costs.get(_COST_KEY[kind], np.nan)
    if kind == "afm_window":
        return lines * unit * (1.0 if width_um is None else width_um / frame_width_um) + reposition_s
    if kind == "afm_frame":
        return lines * unit + reposition_s
    if kind == "fire_frame":
        return lines * unit
    return pixels * unit


def replacement_frames(
    footprints: np.ndarray, costs: np.ndarray, extent_um: tuple[float, float], frame_cost: float
) -> list[tuple[tuple[float, float, float, float], np.ndarray]]:
    """[(frame footprint, indices of the windows it covers)], in the order they come in; [] with any NaN cost.

    The frame, with sides `extent_um` along the footprint axes, goes to the corner that fully covers the windows with
    the highest summed cost. The possible corners are the y0 and x0 of the footprints: the best frame can always slide
    to touch a window above and another to the left without losing any. If the sum exceeds the frame cost, the covered
    windows are removed, and the process repeats with the remaining ones.
    """
    footprints, costs = np.asarray(footprints, float).reshape(-1, 4), np.asarray(costs, float)
    if np.isnan(frame_cost) or np.isnan(costs).any():
        return []
    remaining, output = np.arange(len(costs)), []
    while remaining.size:
        y0, x0, y1, x1 = footprints[remaining].T
        cy, cx = (c.ravel()[:, None] for c in np.meshgrid(np.unique(y0), np.unique(x0), indexing="ij"))
        inside = (y0 >= cy) & (x0 >= cx) & (y1 <= cy + extent_um[0]) & (x1 <= cx + extent_um[1])
        total = inside @ costs[remaining]
        k = int(np.argmax(total))
        if total[k] <= frame_cost:
            break
        y, x = float(cy[k, 0]), float(cx[k, 0])
        output.append(((y, x, y + extent_um[0], x + extent_um[1]), remaining[inside[k]]))
        remaining = remaining[~inside[k]]
    return output


def heuristic_plan(
    order: np.ndarray,
    p_membership: Callable[[int], float],
    has_cheap: np.ndarray,
    has_expensive: np.ndarray,
    band: tuple[float, float] = UNDECIDED_RANGE,
) -> Iterator[tuple[int, str]]:
    """(candidate, "cheap" | "expensive"), in decreasing order of `order` (NaN last, ties by index).

    Skips the candidate already decided, with p outside the range. For each, the cheap measurement and, if still
    undecided, the expensive one. Lazy: the caller measures between one step and the next, and `p_membership` already
    sees the measurement.
    """

    def undecided(i: int) -> bool:
        return band[0] < p_membership(i) < band[1]

    for i in sorted(range(len(order)), key=lambda k: (np.isnan(order[k]), -np.nan_to_num(order[k]), k)):
        if not undecided(i):
            continue
        if has_cheap[i]:
            yield i, "cheap"
            if not undecided(i):
                continue
        if has_expensive[i]:
            yield i, "expensive"


def candidate_blocks(
    mask: np.ndarray, px_um: tuple[float, float], block_um: float = BLOCK_UM
) -> tuple[list[tuple[slice, slice]], list[tuple[float, float, float, float]]]:
    """(slices, footprints) of blocks of round(block_um ÷ px) pixels per axis, counted from the origin as in
    `relief.block_rms`, integer and all inside the mask. The footprint is of the pixel edges, (y0, x0, y1, x1) in µm
    of the grid, with pixel (i, j) centered at (i · dy, j · dx)."""
    by, bx = (round(block_um / p) for p in px_um)
    block_slices, footprints = [], []
    for i in range(0, mask.shape[0] - by + 1, by):
        for j in range(0, mask.shape[1] - bx + 1, bx):
            f = (slice(i, i + by), slice(j, j + bx))
            if mask[f].all():
                block_slices.append(f)
                footprints.append(
                    ((i - 0.5) * px_um[0], (j - 0.5) * px_um[1], (i + by - 0.5) * px_um[0], (j + bx - 0.5) * px_um[1])
                )
    return block_slices, footprints


def _with_margin(footprint: tuple[float, float, float, float], margin: float) -> tuple[float, float, float, float]:
    y0, x0, y1, x1 = footprint
    return (y0 - margin, x0 - margin, y1 + margin, x1 + margin)


def _action(
    kind: str,
    footprint: tuple[float, float, float, float],
    channel: Channel | None,
    costs: dict[str, float],
    target: str,
    constant_speed: bool = True,
    reposition_s: float = AFM_REPOSITION_S,
    step_um: float | None = None,
) -> Action:
    """The action on the footprint. Lines and pixels: the side divided by the measurement channel's pixel (or by
    `step_um`), rounded; the frame width is the pixel × the columns of that channel. `constant_speed` selects the AFM
    window model: the tip at frame speed (the default) or the line frequency kept. Without the measurement channel in
    the sample, the cost is NaN."""
    y0, x0, y1, x1 = (float(v) for v in footprint)
    if channel is None:
        return Action(kind, (y0, x0, y1, x1), float("nan"), target)
    dy, dx = channel.px_um if step_um is None else (step_um, step_um)
    lines, columns = round((y1 - y0) / dy), round((x1 - x0) / dx)
    cost = cost_s(
        kind,
        costs,
        lines=lines,
        pixels=lines * columns,
        width_um=x1 - x0 if constant_speed else None,
        frame_width_um=channel.data.shape[1] * channel.px_um[1],
        reposition_s=reposition_s,
    )
    return Action(kind, (y0, x0, y1, x1), float(cost), target)


def _plan(
    measurements: list[dict],
    footprints: list,
    block: tuple,
    order: np.ndarray,
    p: np.ndarray,
    costs: dict[str, float],
    budget_s: float | None,
    constant_speed: bool,
    reposition_s: float,
) -> list[dict]:
    """Step 6 of the stage in a scenario: the heuristic with fixed p, replacing the needle windows with frames, and
    only then the budget cut. `measurements` come in material, relief order; the cheap one is the lower cost in a block
    (`block`, the footprint of any block), and with NaN cost the comparison is false and the material stays first."""

    def action(m: dict, footprint: tuple) -> Action:
        return _action(
            m["kind"],
            _with_margin(footprint, m["margin"]),
            m["channel"],
            costs,
            m["target"],
            constant_speed,
            reposition_s,
        )

    if len(measurements) == 2 and action(measurements[1], block).cost_s < action(measurements[0], block).cost_s:
        measurements = measurements[::-1]
    needed = [m["needed"] for m in measurements] + [np.zeros(len(footprints), bool)] * (2 - len(measurements))
    steps = []
    for i, k in heuristic_plan(order, lambda i: p[i], *needed):
        m = measurements[0 if k == "cheap" else 1]
        steps.append({"index": i, "covers": [i], "decide": m["decide"], "action": action(m, footprints[i])})

    for m in measurements:
        if m["kind"] not in WINDOW_TO_FRAME or m["channel"] is None:
            continue
        channel, frame = m["channel"], WINDOW_TO_FRAME[m["kind"]]
        windows = [j for j, e in enumerate(steps) if e["decide"] == m["decide"]]
        extent = (channel.data.shape[0] * channel.px_um[0], channel.data.shape[1] * channel.px_um[1])
        frame_cost = cost_s(frame, costs, lines=channel.data.shape[0], reposition_s=reposition_s)
        for footprint, covered_windows in replacement_frames(
            [steps[j]["action"].footprint_um for j in windows],
            [steps[j]["action"].cost_s for j in windows],
            extent,
            frame_cost,
        ):
            js = [windows[c] for c in covered_windows]  # increasing: the frame enters in place of
            # the first window it covers
            steps[js[0]] = {
                "index": None,
                "covers": [steps[j]["index"] for j in js],
                "decide": m["decide"],
                "action": Action(frame, footprint, frame_cost, m["target"]),
            }
            for j in js[1:]:
                steps[j] = None
        steps = [e for e in steps if e is not None]

    for e, cumulative in zip(steps, np.cumsum([e["action"].cost_s for e in steps])):
        e["cumulative_cost_s"] = float(cumulative)
    if budget_s is None:
        return steps
    # NaN cost (without the times in the metadata) is not cut: the stage records the reason in not_applicable["cost"]
    return [e for e in steps if np.isnan(e["cumulative_cost_s"]) or e["cumulative_cost_s"] <= budget_s]


def _summary(steps: list[dict]) -> dict:
    return {
        "plan_s": steps[-1]["cumulative_cost_s"] if steps else 0.0,
        "windows": sum(e["action"].kind == "afm_window" for e in steps),
        "frames": sum(e["index"] is None for e in steps),
    }


def plan_stage(ctx: Context) -> None:
    """Responds to the request (`ctx.request`): the candidates with the probability of satisfying the request, the
    standard plan (the heuristic) and its cost, with the sensitivity to the AFM repositioning and to the window model.

    The frame is `ctx.cfg.frame(ctx.cfg.state.grid)`, and everything is brought to the grid by `registration.on_grid`.
    """
    cfg, scene = ctx.cfg, ctx.scene
    query, _ = parse_request(ctx.request)
    frame = cfg.frame(cfg.state.grid)
    grid = scene.channels[cfg.state.grid]
    block_slices, footprints = candidate_blocks(grid.mask, grid.px_um)
    by, bx = (round(BLOCK_UM / p) for p in grid.px_um)
    blocks = (
        np.array([f[0].start // by for f in block_slices], int),
        np.array([f[1].start // bx for f in block_slices], int),
    )
    n, (lo, hi) = len(block_slices), UNDECIDED_RANGE
    mat, probe = ctx.results["materials"], scene.channels[cfg.state.probe_height[0]]
    material_channel = scene.channels[mat["channel"]]
    not_applicable, measurements = {}, []

    # material: probability of the requested class, per pixel, in the materials channel; on the grid, the block average
    p_mat, material_measured = np.ones(n), None
    class_name = query.material.class_name if query.material else None
    if class_name is not None and class_name not in mat["classes"]:
        not_applicable["material"] = (
            f'the class "{class_name}" does not exist in {ctx.sample}, whose classes are {", ".join(mat["classes"])}'
        )
    elif class_name is not None:
        k = mat["classes"].index(class_name)
        if mat["logv"] is not None and mat["weights"] is not None:
            prob = softmax(np.stack([mat["logv"][c] + np.log(mat["weights"][c]) for c in mat["classes"]]), axis=0)[k]
        else:
            prob = np.where(mat["labels"] >= 0, mat["labels"] == k, np.nan)
        grid_map = on_grid(scene, frame, replace(material_channel, data=prob))
        p_mat = np.array([grid_map[f].mean() for f in block_slices])
        material_measured = np.isfinite(p_mat)
        p_mat[~material_measured] = p_mat[material_measured].mean()
        measurements.append(
            {
                "decide": "material",
                "kind": CHANNEL_ACTION[material_channel.name.split("_")[0]],
                "channel": material_channel,
                "target": class_name,
                "margin": 0.0,
                "needed": ~material_measured | ((p_mat > lo) & (p_mat < hi)),
            }
        )

    # relief (only if the query asks): the RMS of the probe in the band, on the grid blocks
    p_rel, relief_measured, candidate_rms, rule, threshold = np.ones(n), None, None, None, None
    rel = ctx.results.get("relief", {})
    from_probe = rel.get("channel") == probe.name
    if query.relief is not None and from_probe and "relief" in rel["not_applicable"]:
        not_applicable["relief"] = rel["not_applicable"]["relief"]
    elif query.relief is not None:
        b = on_grid(scene, frame, replace(probe, data=passes_in_band(probe, None)[0], unit="nm"))
        if b is None:
            not_applicable["relief"] = f"{probe.name}: no bridge to the frame of {grid.name}"
        else:
            rms = block_rms(b, grid.px_um)
            if query.relief.min_rms_nm is not None:
                rule, threshold, passes = "query", query.relief.min_rms_nm, rms > query.relief.min_rms_nm
            elif from_probe and rel["noise_nm"] is not None:
                rule, threshold, passes = (
                    "3 × noise",
                    NOISE_FACTOR * rel["noise_nm"],
                    notable_relief(rms, rel["noise_nm"]),
                )
            else:  # without retrace (the wire) or with the probe outside the noise band (the polymer)
                rule, passes = "relative", relative_relief(rms)
            candidate_rms, passes = rms[blocks], passes[blocks]
            relief_measured = np.isfinite(candidate_rms)
            # outside the coverage, the base rate of the measured: without calibrating the BSD against the AFM
            p_rel = np.where(relief_measured, passes, passes[relief_measured].mean())
            measurements.append(
                {
                    "decide": "relief",
                    "kind": CHANNEL_ACTION[probe.name.split("_")[0]],
                    "channel": probe,
                    "target": "relief",
                    "margin": BAND_UM[1],
                    "needed": ~relief_measured,
                }
            )
    interpretation = interpret(query, rule)

    # the independence between material and relief is a stated assumption; the missing predicate counts as 1
    p = p_mat * p_rel
    status = np.where(p >= hi, "satisfies", np.where(p <= lo, "does not satisfy", "undecided"))

    # order: the relief predicted by the BSD, in the same band, over the height
    geo = ctx.results.get("geometry")
    if rule is not None and cfg.state.bsd_height and geo is not None:
        height_channel = replace(grid, data=geo["height_nm"], mask=geo["height_mask"], unit="nm")
        order = block_rms(
            on_grid(scene, frame, replace(height_channel, data=passes_in_band(height_channel, None)[0])), grid.px_um
        )[blocks]
    else:
        order = p
        not_applicable["order from BSD"] = (
            "the request has no applicable relief predicate"
            if rule is None
            else f"{ctx.sample} does not have the height from the BSD"
            if not cfg.state.bsd_height
            else "without the height from the geometry via BSD"
        ) + "; the order is the probability of satisfying"

    # the standard plan and sensitivity scenarios
    block = (0.0, 0.0, by * grid.px_um[0], bx * grid.px_um[1])

    def plan_for(constant_speed: bool, reposition_s: float) -> list[dict]:
        return _plan(
            measurements, footprints, block, order, p, cfg.costs_s, query.budget_s, constant_speed, reposition_s
        )

    plan = plan_for(True, AFM_REPOSITION_S)
    cost = {
        "plan_s": _summary(plan)["plan_s"],
        "relief_window": None,
        "reposition_sensitivity_s": {f"{d:g}": _summary(plan_for(True, d)) for d in REPOSITION_SENSITIVITY_S},
        "constant_frequency_s": {f"{d:g}": _summary(plan_for(False, d)) for d in REPOSITION_SENSITIVITY_S},
    }
    if relief_measured is not None and measurements[-1]["kind"] == "afm_window":
        y0, x0, y1, x1 = _with_margin(block, BAND_UM[1])
        # the frequency that keeps the tip speed: frame width ÷ (line time × window width)
        cost["relief_window"] = {
            "lines": round((y1 - y0) / probe.px_um[0]),
            "width_um": x1 - x0,
            "line_frequency_hz": probe.data.shape[1]
            * probe.px_um[1]
            / (cfg.costs_s.get("afm_line", np.nan) * (x1 - x0)),
        }
    missing = sorted({_COST_KEY[e["action"].kind] for e in plan} - cfg.costs_s.keys())
    if missing:  # the wire: costs_s empty
        not_applicable["cost"] = (
            f"the metadata of {ctx.sample} do not include {', '.join(missing)}: "
            "the plan comes out without cost" + (" and without the budget cut" if query.budget_s is not None else "")
        )

    # response: the candidates in decreasing order of p, ties by order, with the objective measurement in each block
    objective_kind = OBJECTIVE_MEASUREMENT[query.objective]
    objective_channel = next(
        (
            c
            for c in (material_channel, probe, *scene.channels.values())
            if c.name.split("_")[0] == objective_kind.split("_")[0]
        ),
        None,
    )
    objective_margin = (
        BAND_UM[1] if query.objective == "roughness" else 0.0
    )  # the roughness window is that of the relief
    # high resolution: the step of the tip diameter, the finest in which two neighboring contacts do not overlap. Only
    # for the objective measurement: the plan resolves the doubt about the candidate, and the channel step suffices for
    # that
    objective_step = None
    if query.high_resolution:
        if objective_kind in WINDOW_TO_FRAME and cfg.tip_radius_um is not None:
            objective_step = 2 * cfg.tip_radius_um
        else:
            not_applicable["high resolution"] = (
                f"the configuration of {ctx.sample} does not provide the physical limit of "
                f"the step of the {objective_kind} measurement; the objective measurement stays at the channel step"
            )
    response = [
        {
            "index": k,
            "footprint_um": footprints[k],
            "order": float(order[k]),
            "p": float(p[k]),
            "p_material": float(p_mat[k]),
            "p_relief": float(p_rel[k]),
            "material_measured": None if material_measured is None else bool(material_measured[k]),
            "relief_measured": None if relief_measured is None else bool(relief_measured[k]),
            "rms_nm": None if candidate_rms is None else float(candidate_rms[k]),
            "status": str(status[k]),
            "objective_action": _action(
                objective_kind,
                _with_margin(footprints[k], objective_margin),
                objective_channel,
                cfg.costs_s,
                query.objective,
                step_um=objective_step,
            ),
        }
        for k in sorted(range(n), key=lambda k: (-p[k], np.isnan(order[k]), -np.nan_to_num(order[k]), k))
    ]

    # the ledger counts as decided only what a measurement decided: does not satisfy when a predicate measured alone
    # gives p ≤ lo, satisfies when all applicable predicates were measured and p ≥ hi; the base rate only orders
    measured_masks = [m for m in (material_measured, relief_measured) if m is not None]
    neg = np.zeros(n, bool)
    for measured, pk in ((material_measured, p_mat), (relief_measured, p_rel)):
        if measured is not None:
            neg |= measured & (pk <= lo)
    pos = (p >= hi) & np.logical_and.reduce([np.ones(n, bool), *measured_masks])
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    test = f"{interpretation}; relief rule: {rule or 'none'}"
    if threshold is not None:
        test += f", threshold of {format_number(threshold, 2)} nm"
    if objective_step is not None:
        test += f"; objective measurement with step of {format_number(objective_step)} µm, the tip diameter"
    test += (
        f"; decided by measurement: {format_number(n_pos, 0)} satisfy and {format_number(n_neg, 0)} do not; "
        f"{format_number(n - n_pos - n_neg, 0)} undecided or only by the base rate"
    )
    ledger = [
        Evidence(
            "request response", n_pos, (n_pos, n - n_neg), {}, BLOCK_UM, test, state_from_fraction((n_pos + n_neg) / n)
        )
    ]
    ctx.results["plan"] = {
        "query": query.model_dump(),
        "interpretation": interpretation,
        "schema": QUERY_SCHEMA,
        "relief_rule": rule,
        "relief_threshold_nm": threshold,
        "response": response,
        "plan": plan,
        "cost": cost,
        "not_applicable": not_applicable,
        "ledger": ledger,
    }
