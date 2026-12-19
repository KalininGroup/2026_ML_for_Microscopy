"""Wire registration: the AFM scale from data, the element sign, the single estimate, and
the AFM position checked by SE (hypothesis 4).

The AFM bridges are those of the configuration. Each runs under both field hypotheses (HYPOTHESES) on a single
working grid (GRID_UM), and the scale is the most voted hypothesis among the bridges. The SE → Nb bridge, registered
on the full field, brings the AFM center to Nb by a second path, from another acquisition.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from find_it_measure_it.imaging import band_pass, pearson
from find_it_measure_it.core import Channel, Scene, Evidence, Transform, state_from_fraction, format_number
from find_it_measure_it.registration import (
    SCALES,
    SEARCH_BAND,
    ROTATIONS_DEG,
    center_um,
    registration_state,
    registration_evidence,
    resample,
    register_pair,
)

if TYPE_CHECKING:
    # the pipeline imports this module to assemble STAGES; importing the pipeline here would cause a cycle
    from find_it_measure_it.pipeline import Context

HYPOTHESES = {"60 µm": 1, "20 µm": 3}  # n: the declared AFM px_um divided by n
GRID_UM = 0.12  # working grid: the declared AFM pixel
# hypothesis 4: the two paths to the AFM within 0.5 µm, the half_difference_um limit on brass
MAX_DISTANCE_UM = 0.5


def register_bridge(scene: Scene, fixed: str, moving: str, physics: str, n: int, rng: np.random.Generator) -> Transform:
    """Registers moving to fixed with moving px_um divided by n, in a working scene that only replaces moving; the
    transform takes corrected moving µm to fixed µm. The working grid is GRID_UM under both hypotheses. In the
    "element" physics the sign between map and height is a hypothesis: runs both and keeps the one with higher z,
    with the sign in diag["sign"]."""
    c = scene.channels[moving]
    dy, dx = c.px_um
    working_scene = Scene(scene.sample, {**scene.channels, moving: replace(c, px_um=(dy / n, dx / n))}, {}, [])
    k = round(GRID_UM / max(scene.channels[fixed].px_um))
    signs = (1, -1) if physics == "element" else (1,)
    return max(
        (
            register_pair(working_scene, fixed, moving, physics, SCALES, ROTATIONS_DEG, rng, working_k=k, sign=s)
            for s in signs
        ),
        key=lambda t: t.diag["z"],
    )


def choose_scale(z: dict[str, dict[str, float]]) -> tuple[str, float]:
    """The most voted hypothesis among the bridges and the fraction of votes: each bridge votes for the highest-z
    hypothesis. In a tie, of z or votes, the declared one (n = 1) remains."""
    votes = [max(HYPOTHESES, key=lambda h: (zs[h], HYPOTHESES[h] == 1)) for zs in z.values()]
    chosen = max(HYPOTHESES, key=lambda h: (votes.count(h), HYPOTHESES[h] == 1))
    return chosen, votes.count(chosen) / len(votes)


def _common_corner(moving: Channel, fixed: Channel) -> np.ndarray:
    """The translation, in µm per axis, that takes moving µm to fixed µm with the corners of both fields together,
    as given by the metadata: the center of pixel (0, 0) is half a pixel from the field corner."""
    return np.array(moving.px_um) / 2 - np.array(fixed.px_um) / 2


def _r_at_saved_position(channel: Channel, afm: Channel) -> float:
    """r of the channel with the declared AFM at the saved position: the channel placed on the AFM grid with corners
    together, both in the search band-pass. For EDS, interpolation gives the average of 2 × 2 blocks; for SE, a
    2 × 2 sample from each 8 × 8."""
    t = Transform(afm.name, channel.name, np.c_[np.eye(2), _common_corner(channel, afm)], np.zeros((6, 6)), {})
    g = resample(channel, t, afm)
    m = np.isfinite(g) & afm.mask
    return pearson(band_pass(g, m, *SEARCH_BAND), band_pass(afm.data, m, *SEARCH_BAND), m)


def check_position(scene: Scene, rng: np.random.Generator) -> tuple[Transform, dict]:
    """Hypothesis 4: registers SE to Nb on the full 60 µm field, in a working scene with only those two, and brings
    the AFM field center, in corrected AFM µm, to Nb by both paths: through the Nb bridge, and through the SE bridge
    followed by the SE → Nb bridge. Returns the bridge and {"dist_um", "holds", "bridge_state", "bridge_z",
    "shift_um"}; shift_um is the bridge applied to the AFM center in SE µm, minus that center (Nb − SE)."""
    working_scene = Scene(scene.sample, {name: scene.channels[name] for name in ("eds_nb_60", "se_60")}, {}, [])
    bridge = register_pair(working_scene, "eds_nb_60", "se_60", "element", SCALES, ROTATIONS_DEG, rng)
    afm = scene.channels["afm_60"]
    center = center_um(afm)[None]
    via_nb = scene.transforms[("eds_nb_60", "afm_60")].apply(center)[0]
    on_se = scene.transforms[("se_60", "afm_60")].apply(center)
    via_se = bridge.apply(on_se)[0]
    dist = float(np.hypot(*(via_se - via_nb)))
    state = registration_state(bridge)
    return bridge, {
        "dist_um": dist,
        "holds": dist <= MAX_DISTANCE_UM and state != "undecidable",
        "bridge_state": state,
        "bridge_z": bridge.diag["z"],
        "shift_um": (via_se - on_se[0]).tolist(),
    }


def wire_registration_stage(ctx: Context) -> None:
    """Registers the configuration's AFM bridges under both field hypotheses and keeps the voted scale. With n ≠ 1,
    changes the px_um of afm_60 (the name stays, and wire.json does not change) and records the scale finding. Then
    checks the AFM position with SE and records the shift between SE and EDS finding. results['registration'] contains
    the bridges, the ledger, the empty not_applicable, and the position."""
    scene, rng = ctx.scene, np.random.default_rng(0)
    afm = scene.channels["afm_60"]  # the declared one, before correction
    afm_bridges = [(fixed, moving, physics) for fixed, moving, physics, _ in ctx.cfg.bridges]
    regs = {
        (f, h): register_bridge(scene, f, m, phys, n, rng) for f, m, phys in afm_bridges for h, n in HYPOTHESES.items()
    }
    z = {f: {h: regs[f, h].diag["z"] for h in HYPOTHESES} for f, _, _ in afm_bridges}
    r = {f: _r_at_saved_position(scene.channels[f], afm) for f, _, _ in afm_bridges}
    hypothesis, fraction = choose_scale(z)
    n = HYPOTHESES[hypothesis]
    for f, m, _ in afm_bridges:
        scene.transforms[(f, m)] = regs[f, hypothesis]  # already in corrected AFM µm
    if n != 1:
        dy, dx = afm.px_um
        scene.channels["afm_60"] = replace(
            afm,
            px_um=(dy / n, dx / n),
            origin={
                **afm.origin,
                "px_um_declared": list(afm.px_um),
                "transforms": [
                    *afm.origin["transforms"],
                    f"px_um divided by {format_number(n, 0)}: {hypothesis} field measured by registration",
                ],
            },
        )
        scene.findings.append(
            {
                "kind": "contradicted metadata",
                "channel": "afm_60",
                "detail": f"the AFM declared as a 60 µm field fits as a {hypothesis} field",
                "px_um_declared": list(afm.px_um),
                "px_um_measured": list(scene.channels["afm_60"].px_um),
                "z": z,
                "r_saved_position": r,
                "state": state_from_fraction(fraction),
            }
        )

    bridge, position = check_position(scene, rng)
    scene.transforms[(bridge.fixed, bridge.moving)] = bridge
    declared = _common_corner(scene.channels["se_60"], scene.channels["eds_nb_60"])
    measured = position["shift_um"]
    if position["bridge_state"] != "undecidable" and np.hypot(*(np.array(measured) - declared)) > MAX_DISTANCE_UM:
        scene.findings.append(
            {
                "kind": "contradicted metadata",
                "channels": ["se_60", "eds_nb_60"],
                "detail": "SE and EDS are not at the common origin given by the metadata",
                "declared_shift_um": declared.tolist(),
                "measured_shift_um": measured,
                "bridge_z": position["bridge_z"],
                "state": position["bridge_state"],
            }
        )

    ts = [scene.transforms[(f, m)] for f, m, _ in afm_bridges] + [bridge]
    scale_test = "; ".join(
        f"{f}: "
        + ", ".join(f"z {format_number(z[f][h], 2)} with {h}" for h in HYPOTHESES)
        + f", r at saved position {format_number(r[f], 4)}"
        for f, _, _ in afm_bridges
    )
    position_test = (
        f"SE → Nb bridge with z {format_number(position['bridge_z'], 1)} and block agreement "
        f"{format_number(bridge.diag['block_agreement'], 2)}; Nb − SE shift at the AFM center "
        f"({format_number(measured[0], 3)}; {format_number(measured[1], 3)}) µm"
    )
    ledger = [
        Evidence("wire AFM scale", 1 / n, None, {}, GRID_UM, scale_test, state_from_fraction(fraction)),
        *map(registration_evidence, ts),
        Evidence(
            "wire AFM position by SE (hypothesis 4)",
            position["dist_um"],
            None,
            {},
            MAX_DISTANCE_UM,
            position_test,
            position["bridge_state"] if position["holds"] else "undecidable",
        ),
    ]
    ctx.results["registration"] = {
        "bridges": [
            {
                "fixed": t.fixed,
                "moving": t.moving,
                "physics": t.diag["physics"],
                "state": registration_state(t),
                "A": t.A.tolist(),
                "cov": t.cov.tolist(),
                "diag": t.diag,
            }
            for t in ts
        ],
        "ledger": ledger,
        "not_applicable": {},
        "position": position,
    }
