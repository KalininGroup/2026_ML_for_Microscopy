"""Sample state: per-pixel classes by channel fusion, with registration uncertainty from bridge draws;
feature classes and states; height with variance per band; and Dice of the checking channel's own
phases against the state classes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import repeat
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.classes import D_THRESHOLD, fit_mixture, ashman_separation
from find_it_measure_it.features import dice_and_chance
from find_it_measure_it.geometry import PIT_DILATION_UM, BANDS_UM, N_BOOT
from find_it_measure_it.core import (
    Channel,
    SampleState,
    Evidence,
    Transform,
    state_from_fraction,
    format_number,
)
from find_it_measure_it.registration import on_grid, bridge_to_frame, resample, draw_transforms
from find_it_measure_it.sensors.afm import height_nm, noise_background, passes_in_band, afm_band_noise

# the pipeline imports this module to assemble STAGES; importing the pipeline here would cause a cycle
if TYPE_CHECKING:
    from find_it_measure_it.pipeline import Context

STATES = ("undecidable", "probable", "established")  # from worst to best
N_DRAWS = N_BOOT  # 64 (geometry)
SEED = 0
SOURCES = {"none": 0, "probe": 1, "bsd": 2}
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def worst(*states: str) -> str:
    """The worst of the states, in STATES order."""
    return min(states, key=STATES.index)


def fuse(logvs: list[dict[str, np.ndarray] | None], weights: dict[str, float]) -> dict[str, np.ndarray]:
    """Per-class posterior: softmax(Σ channel logv + log weight), in weight order. A None channel adds 0
    and ratio 1; the weight enters once. NaN where any channel is NaN."""
    classes = list(weights)
    total = sum(np.stack([np.asarray(lv[c], float) for c in classes]) for lv in logvs if lv is not None)
    z = total + np.log([weights[c] for c in classes]).reshape(-1, *([1] * (np.ndim(total) - 1)))
    e = np.exp(z - np.max(z, axis=0))
    return dict(zip(classes, e / e.sum(axis=0)))


def contribution(logv: dict[str, np.ndarray] | None, mask: np.ndarray) -> float:
    """Mean, over the mask, of the largest log-ratio between classes; 0 without logv."""
    if logv is None:
        return 0.0
    L = np.stack(list(logv.values()))
    return float((L.max(0) - L.min(0))[mask].mean())


def posteriors(
    logv, weights, moving: Channel, t: Transform, grid: Channel, As: np.ndarray
) -> Iterator[dict[str, np.ndarray]]:
    """The posterior of each draw on the grid, one per A in As: each logv goes via the moving pixel footprint
    (order-0 resampling) with replace(t, A=A), and the weight enters once, in `fuse`, after resampling."""
    for A in As:
        tk = replace(t, A=A)
        yield fuse([{c: resample(replace(moving, data=logv[c]), tk, grid, order=0) for c in weights}], weights)


def region_mean(P: np.ndarray, points_um: np.ndarray, A: np.ndarray, px_um: tuple[float, float]) -> np.ndarray | None:
    """Mean of P (classes × grid) in feature pixels mapped to the grid by A (µm from source channel to µm of
    grid), nearest neighbor; None if none falls on a pixel with class."""
    ij = np.rint((points_um @ A[:, :2].T + A[:, 2]) / np.asarray(px_um)).astype(int)
    ij = ij[(ij >= 0).all(1) & (ij[:, 0] < P.shape[1]) & (ij[:, 1] < P.shape[2])]
    v = P[:, ij[:, 0], ij[:, 1]]
    v = v[:, np.isfinite(v).all(0)]
    return v.mean(1) if v.shape[1] else None


def draw_variance(h: Channel, t: Transform, grid: Channel, As: np.ndarray) -> np.ndarray:
    """Variance of h on the grid across draws that cover the pixel (at least 2), with replace(t, A=A) for each
    A in As and order-1 resampling; NaN elsewhere."""
    s = s2 = n = 0.0
    for A in As:
        v = resample(h, replace(t, A=A), grid)
        ok = np.isfinite(v)
        v = np.where(ok, v, 0.0)
        s, s2, n = s + v, s2 + v * v, n + ok
    m = np.divide(s, n, out=np.zeros(np.shape(s)), where=n > 0)
    m2 = np.divide(s2, n, out=np.zeros(np.shape(s)), where=n > 0)
    return np.where(n >= 2, np.maximum(m2 - m * m, 0.0), np.nan)


def _ashman(a: np.ndarray, b: np.ndarray) -> float:
    """Ashman separation between two labeled samples, with the mean and standard deviation (ddof 0) of each."""
    return ashman_separation((a.mean(), b.mean()), (a.std(), b.std()))


def sample_state_stage(ctx: Context) -> None:
    """Per-pixel class probability, regions, Dice of the checking channel, and height with variance, on the
    `SampleStateConfig.grid`; the state goes to ctx.state and the summary, with the ledger, to results["state"]."""
    cfg, scene, mat = ctx.cfg.state, ctx.scene, ctx.results["materials"]
    frame, grid = ctx.cfg.frame(cfg.grid), scene.channels[cfg.grid]
    shape, px = grid.data.shape[:2], grid.px_um
    moving, classes, logv, weights = scene.channels[mat["channel"]], mat["classes"], mat["logv"], mat["weights"]
    origin = mat["ledger"][0]  # the evidence of the classes: the first in the materials ledger
    ceiling = origin.state
    features = ctx.results.get("feature_objects", [])
    trace_n, retrace_n = cfg.probe_height
    not_applicable = {}

    # bridges to the frame: (f, t) from registration.bridge_to_frame; t is drawn and the target grid is f's
    outside = {moving.name, trace_n, *(f.channel for f in features)} - set(frame)
    bridges = {n: p for n in sorted(outside) if (p := bridge_to_frame(scene, frame, n)) is not None}
    moves = logv is not None and moving.name in bridges
    if moving.name not in frame and not moves:
        raise ValueError(f"{moving.name}: classes outside the {cfg.grid} frame need likelihood and a bridge")
    rng = np.random.default_rng(SEED)  # one generator per stage; one call per channel, in alphabetical order
    names = {trace_n, *(f.channel for f in features)} | ({moving.name} if moves else set())
    As = {n: draw_transforms(bridges[n][1], N_DRAWS, rng) for n in sorted(names & bridges.keys())}

    # channel roles (criterion A)
    channels = {
        moving.name: {
            "role": "fuse",
            "contribution": contribution(logv, moving.mask),
            "reason": f'likelihood of evidence "{origin.conclusion}"',
        }
    }
    if classes == ["single"]:
        channels[moving.name] = {
            "role": "uninformative",
            "contribution": 0.0,
            "reason": "single class by the Ashman rule",
            "state": ceiling,
        }
    elif logv is None:
        channels[moving.name] = {
            "role": "define",
            "contribution": 0.0,
            "reason": "relative classes, without likelihood: the probability is the label",
        }
    for e in mat["ledger"]:
        for c, v in e.contributions.items():
            if c != moving.name and v == 0.0:
                channels[c] = {
                    "role": "uninformative",
                    "contribution": 0.0,
                    "reason": f'evidence "{e.conclusion}" of materials: {e.test}',
                    "state": e.state,
                }

    # features: pixels in µm of the source channel, moving through that channel's bridge (criterion D)
    regs, regions = [], []
    for i, f in enumerate(features):
        if f.channel in frame or f.channel in bridges:
            regs.append((i, f, np.argwhere(f.mask) * np.asarray(scene.channels[f.channel].px_um)))
        else:
            regions.append(
                {
                    "index": i,
                    "kind": f.kind,
                    "channel": f.channel,
                    "not_applicable": f"no bridge from {f.channel} to the {cfg.grid} frame",
                }
            )

    # the checking channel, in the footprint of the classes channel and outside dilated pits (criteria B and C)
    conf = None
    if cfg.check:
        xb0 = on_grid(scene, frame, scene.channels[cfg.check])
        if xb0 is None:
            not_applicable[f"Dice of {cfg.check}"] = f"{cfg.check}: no bridge to the {cfg.grid} frame"
        elif len(classes) != 2:
            not_applicable[f"Dice of {cfg.check}"] = (
                f"classes in the state: {format_number(len(classes), 0)}; Dice compares two phases"
            )
        else:
            val = np.isfinite(xb0)
            side = max(1, round(moving.px_um[0] / px[0]))
            footprint = lambda u: ndi.uniform_filter(u, side)
            xb = footprint(np.where(val, xb0, 0.0)) / np.maximum(footprint(val.astype(float)), 1e-9)
            pit = np.zeros(shape, bool)
            for f in features:
                if f.kind == "pit":
                    m = on_grid(scene, frame, replace(scene.channels[f.channel], data=f.mask.astype(float)))
                    if m is not None:
                        pit |= np.nan_to_num(m) > 0.5
            domain = val & ~ndi.binary_dilation(pit, iterations=max(1, round(PIT_DILATION_UM / px[0])))
            mb = fit_mixture(xb[domain])
            # polarity by physics, fixed before looking: the brighter component is classes[1] (Zn, Z 30 vs 29)
            conf = {
                "domain": domain,
                "xb": xb,
                "bright": mb.labels(xb) == 1,
                "mb": mb,
                "side": side,
                "dice": [],
                "chance": [],
                "sep": [],
            }

    # per-pixel probability and region votes, with the same draws for each channel
    if moves:
        f_m, t_m = bridges[moving.name]
        Ps = (
            np.stack([p[c] for c in classes])
            for p in posteriors(logv, weights, moving, t_m, scene.channels[f_m], As[moving.name])
        )
    else:
        if logv is None:  # the probability is the label, 1 or 0; NaN without label
            label_map = mat["labels"]
            P0 = np.stack(
                [np.where(label_map >= 0, (label_map == k).astype(float), np.nan) for k in range(len(classes))]
            )
        else:
            p = fuse([logv], weights)
            P0 = np.stack([p[c] for c in classes])
        Ps = repeat(P0, N_DRAWS if any(f.channel in As for _, f, _ in regs) else 0)
    total, covered = np.zeros((len(classes), *shape)), np.zeros(shape)
    votes = {i: [] for i, _, _ in regs}
    for k, Pk in enumerate(Ps):
        if moves:
            ok = np.isfinite(Pk).all(0)
            total += np.where(ok, Pk, 0.0)
            covered += ok
        # a region that does not move and has no moving class keeps fraction 1
        for i, f, pts in regs:
            if moves or f.channel in As:
                mean_prob = region_mean(Pk, pts, As[f.channel][k] if f.channel in As else IDENTITY, px)
                votes[i].append(-1 if mean_prob is None else int(np.argmax(mean_prob)))  # no coverage: vote against
        if conf and moves:
            Dk = conf["domain"] & np.isfinite(Pk[0])
            ek = Pk.argmax(0) == 1
            d, a = dice_and_chance(conf["bright"], ek, Dk)
            conf["dice"].append(d)
            conf["chance"].append(a)
            conf["sep"].append(_ashman(conf["xb"][Dk & ~ek], conf["xb"][Dk & ek]))
    if moves:
        prob_arr, covered = total / N_DRAWS, covered / N_DRAWS  # a draw outside the channel counts as 'no class'
    else:
        prob_arr, covered = np.nan_to_num(P0), np.isfinite(P0).all(0).astype(float)
    valid = covered > 0
    prob_arr = np.where(valid, prob_arr, np.nan)
    prob = dict(zip(classes, prob_arr))
    cls = np.where(valid, np.nan_to_num(prob_arr).argmax(0), -1)
    frac = np.where(valid, np.nan_to_num(prob_arr).max(0), np.nan)
    label = np.vectorize(state_from_fraction, otypes=[str])(frac[valid]) if valid.any() else np.array([], str)
    uncapped = {e: int((label == e).sum()) for e in STATES}
    counts = {e: 0 for e in STATES}
    for e, n in uncapped.items():
        counts[worst(e, ceiling)] += n

    # regions: the published class comes from the mean prob with the mean transform; the fraction, from votes
    for i, f, pts in regs:
        mean_prob = region_mean(prob_arr, pts, bridges[f.channel][1].A if f.channel in bridges else IDENTITY, px)
        if mean_prob is None:
            regions.append(
                {
                    "index": i,
                    "kind": f.kind,
                    "channel": f.channel,
                    "not_applicable": f"outside the grid with class from {cfg.grid}",
                }
            )
            continue
        c = int(np.argmax(mean_prob))
        fr = float(np.mean(np.array(votes[i]) == c)) if votes[i] else 1.0
        regions.append(
            {
                "index": i,
                "kind": f.kind,
                "channel": f.channel,
                "class_name": classes[c],
                "prob": float(mean_prob[c]),
                "frac": fr,
                "n_draws": len(votes[i]),
                "state": worst(state_from_fraction(fr), ceiling),
                "px": len(pts),
            }
        )
    regions.sort(key=lambda r: r["index"])

    # Dice and separation of the checking channel; the channel never enters the fusion
    dice_result, ev_dice = None, []
    if conf:
        D = conf["domain"] & (covered == 1)
        eds = cls == 1
        d, a = dice_and_chance(conf["bright"], eds, D)
        sep = _ashman(conf["xb"][D & ~eds], conf["xb"][D & eds])
        if not conf["dice"]:  # classes without bridge: a single draw, the grid itself
            conf["dice"], conf["chance"], conf["sep"] = [d], [a], [sep]
        dk, ak, sk = np.array(conf["dice"]), np.array(conf["chance"]), np.array(conf["sep"])
        above = float(np.mean(dk > ak))
        blind_frac = float(np.mean(sk <= D_THRESHOLD))
        de, ae = dice_and_chance(np.flip(conf["bright"]), eds, D & np.flip(D))  # control: the mirrored channel
        mb, side, interval = conf["mb"], conf["side"], tuple(np.percentile(dk, [5, 95]).tolist())
        dice_result = {
            "value": d,
            "chance": a,
            "interval": interval,
            "frac_above": above,
            "D_bsd": mb.D,
            "bright_weight": float(mb.weight[1]),
            "separation": sep,
            "frac_not_separated": blind_frac,
            "mirrored": (de, ae),
            "side_px": side,
            "px": int(D.sum()),
        }
        blind = sep <= D_THRESHOLD
        threshold = format_number(D_THRESHOLD, 0)
        channels[cfg.check] = {
            "role": "uninformative" if blind else "check",
            "contribution": 0.0,
            "reason": f"Ashman separation between state classes D = {format_number(sep, 2)} "
            f"{'≤' if blind else '>'} {threshold}, with D ≤ {threshold} in "
            f"{format_number(100 * blind_frac, 0)}% of {format_number(len(sk), 0)} draws; "
            f"a likelihood learned from the labels of {moving.name} would be circular",
            "state": state_from_fraction(blind_frac if blind else 1 - blind_frac),
        }
        two_phases = mb.D > D_THRESHOLD  # a ceiling: it only lowers the state
        circular = moving.name in bridges and bridges[moving.name][0] == cfg.check
        ev_dice = [
            Evidence(
                f"own phases of {cfg.check} × classes of {moving.name} (Dice)",
                d,
                interval,
                {},
                moving.px_um[0],
                f"{cfg.check} in the footprint of {moving.name} ({format_number(side, 0)} × "
                f"{format_number(side, 0)} px), outside dilated pits; Dice {format_number(d, 3)}, from "
                f"{format_number(interval[0], 3)} to {format_number(interval[1], 3)} (5 to 95% of draws); "
                f"own mixture with D = {format_number(mb.D, 2)} and {format_number(100 * mb.weight[1], 1)}% "
                f"in the brighter component ({classes[1]}); chance 2pq ÷ (p + q) = {format_number(a, 3)}; "
                f"above chance in {format_number(100 * above, 0)}% of {format_number(len(dk), 0)} draws; "
                f"mirrored {format_number(de, 3)} against {format_number(ae, 3)} expected by chance"
                + (
                    ""
                    if two_phases
                    else f"; with D ≤ {threshold}, the components are not two phases by the rule of earlier stages, "
                    f'and the state becomes "undecidable"'
                )
                + (
                    "; the bridge used this channel to choose the direction: chance underestimates the null"
                    if circular
                    else ""
                ),
                worst(state_from_fraction(above), "established" if two_phases else "undecidable"),
            )
        ]

    # height (criterion E): probe where it covers, published BSD elsewhere; the zero values of the two are not joined
    trace = scene.channels[trace_n]
    retrace = scene.channels[retrace_n] if retrace_n else None
    h_um = on_grid(scene, frame, replace(trace, data=height_nm(trace) / 1000.0, unit="µm"))
    if h_um is None:
        not_applicable["height from probe"] = f"{trace_n}: no bridge to the {cfg.grid} frame"
        h_um = np.full(shape, np.nan)
    source = np.where(np.isfinite(h_um), SOURCES["probe"], SOURCES["none"])
    geo = ctx.results.get("geometry") if cfg.bsd_height else None
    if geo is not None:
        bsd_only = geo["height_mask"] & (source == SOURCES["none"])
        h_um = np.where(bsd_only, geo["height_nm"] / 1000.0, h_um)
        source = np.where(bsd_only, SOURCES["bsd"], source)
    elif cfg.bsd_height:
        not_applicable["height from BSD"] = "without the geometry results"
    probe = source == SOURCES["probe"]
    pits = [f.mask for f in features if f.kind == "pit" and f.channel == trace_n]
    background, _ = noise_background(trace.data.shape, trace.px_um, np.any(pits, axis=0) if pits else None)
    height_variance, noise = {}, {}
    for s1, s2 in BANDS_UM:
        key = f"{format_number(s1)} to {format_number(s2)} µm"
        if s1 / px[0] < 1:
            not_applicable[f"band {key}"] = f"σ1 of {format_number(s1 / px[0], 2)} px of the grid, below 1 px"
            continue
        v = np.full(shape, np.nan)
        probe_s1 = s1 / min(trace.px_um)
        if probe_s1 >= 1 and probe.any():
            bt, br, _ = passes_in_band(trace, retrace, (s1, s2))
            r = afm_band_noise(bt, br, background) if retrace is not None else None
            noise[key] = r
            if r is None:
                not_applicable[f"probe noise in {key}"] = (
                    f"{trace_n}: no retrace; the variance is only from registration, a lower bound"
                )
            vr = 0.0
            if trace_n in As:
                f_t, t_t = bridges[trace_n]
                vr = draw_variance(replace(trace, data=bt), t_t, scene.channels[f_t], As[trace_n])
            v = np.where(probe, ((r or 0.0) ** 2 + vr) / 1e6, v)
        elif probe.any():
            noise[key] = None
            not_applicable[f"probe height in {key}"] = (
                f"{trace_n}: σ1 of {format_number(probe_s1, 2)} px of the probe, below 1 px"
            )
        if geo is not None:
            gf = next((g for g in geo["bands"] if tuple(g["band_um"]) == (s1, s2) and g["applies"]), None)
            if gf is not None:
                v = np.where(source == SOURCES["bsd"], (gf["uncertainty_nm"] / 1000.0) ** 2, v)
        height_variance[key] = v
    noise_text = "; ".join(
        f"{k}: {'not applicable' if r is None else format_number(r, 3) + ' nm'}" for k, r in noise.items()
    )
    contrib = {trace_n: float(np.mean(probe))}
    if geo is not None:  # the source of the published height, with the name geometry gives it
        contrib[geo["height_source"]] = float(np.mean(source == SOURCES["bsd"]))
    ev_height = Evidence(
        "state height",
        float(np.mean(source > 0)),
        None,
        contrib,
        px[0],
        f"probe {trace_n} where it covers; published BSD elsewhere; the zero values of the two are not joined; "
        f"probe noise per band: {noise_text or 'not applicable'}",
        "established" if geo is None else worst("established", geo["ledger"][-1].state),
    )

    # the ledger, in section order: fusion, Dice, uninformative channels, and height
    ev_fusion = Evidence(
        "per-pixel class (channel fusion)",
        uncapped["established"] / max(int(valid.sum()), 1),
        None,
        {c: info["contribution"] for c, info in channels.items()},
        moving.px_um[0],
        f"mean posterior of {format_number(N_DRAWS if moves else 0, 0)} registration draws; pixels per "
        f"fraction state, without ceiling: "
        f"{', '.join(f'{e} {format_number(n, 0)}' for e, n in uncapped.items())}; ceiling "
        f'"{ceiling}" of evidence "{origin.conclusion}"',
        ceiling,
    )
    ev_uninformative = [
        Evidence(
            f"{c} uninformative",
            "uninformative",
            None,
            {c: 0.0},
            scene.channels[c].px_um[0],
            f"enters with ratio 1; {info['reason']}",
            info["state"],
        )
        for c, info in channels.items()
        if info["role"] == "uninformative"
    ]
    ledger = [ev_fusion, *ev_dice, *ev_uninformative, ev_height]

    mechanics = {k: on_grid(scene, frame, scene.channels[c]) for k, c in cfg.mechanics.items()}
    if not mechanics:  # without a channel, 'mechanics' is None and the report shows this reason
        not_applicable["mechanics"] = "the sample configuration has no mechanical channel"
    ctx.state = SampleState(shape, px, prob, h_um, height_variance, mechanics, ledger)
    ctx.results["state"] = {
        "grid": cfg.grid,
        "classes": classes,
        "prob": prob,
        "coverage": covered,
        "class_name": cls,
        "ceiling": ceiling,
        "pixel_states": counts,
        "uncapped_pixel_states": uncapped,
        "n_draws": N_DRAWS if moves else 0,
        "bridges": {n: (bridges[n][0], n) for n in As},
        "channels": channels,
        "regions": regions,
        "dice": dice_result,
        "height_um": h_um,
        "height_source": source,
        "height_variance": height_variance,
        "probe_noise_nm": noise,
        "mechanics": list(mechanics) or None,
        "not_applicable": not_applicable,
        "ledger": ledger,
    }
