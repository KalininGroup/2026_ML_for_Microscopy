"""Registration of the thin polymer area modalities and check of the nominal position."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from find_it_measure_it.core import Channel, Transform, format_number
from find_it_measure_it.registration import (
    ROTATIONS_DEG,
    center_um,
    registration_state,
    registration_evidence,
    parameters,
    register_pair,
)

if TYPE_CHECKING:  # the pipeline imports this module to build STAGES; importing the pipeline here would create a cycle
    from find_it_measure_it.pipeline import Context

# from the polymer in studies/probe_rigor.py; registration.SCALES stops at 1.02
SCALES = [0.94, 0.97, 1.0, 1.03, 1.06, 1.09]


def nominal_um(fixed: Channel, moving: Channel) -> np.ndarray | None:
    """(2,) µm, on the fixed grid, from pixel (0, 0) of the moving channel, using the
    source_region_info of both sidecars, with y upward: row 0 is the top of the region
    (regionYOrigin + regionHeight). None if either sidecar lacks source_region_info."""
    fixed_sidecar = fixed.origin.get("sidecar")
    moving_sidecar = moving.origin.get("sidecar")
    if fixed_sidecar is None or moving_sidecar is None:
        return None

    fixed_region = fixed_sidecar.get("source_region_info")
    moving_region = moving_sidecar.get("source_region_info")
    if fixed_region is None or moving_region is None:
        return None

    fixed_top = fixed_region["regionYOrigin"] + fixed_region["regionHeight"]
    moving_top = moving_region["regionYOrigin"] + moving_region["regionHeight"]
    y = fixed_top - moving_top + moving.px_um[0] / 2 - fixed.px_um[0] / 2
    x = moving_region["regionXOrigin"] - fixed_region["regionXOrigin"] + moving.px_um[1] / 2 - fixed.px_um[1] / 2
    return np.array([y, x])


def _record_nominal_finding(ctx: Context, fixed: str, moving: str, t: Transform) -> None:
    """Records the finding "contradicted metadata" if the measured center of the moving channel is more than 2 peak
    widths from the nominal center; the scale is that of the similarity closest to the final A
    (`registration.parameters`)."""
    fixed_channel = ctx.scene.channels[fixed]
    moving_channel = ctx.scene.channels[moving]
    nominal_position = nominal_um(fixed_channel, moving_channel)
    if nominal_position is None:
        return

    moving_center = center_um(moving_channel)
    measured_center = t.apply(moving_center[None])[0]
    nominal_center = nominal_position + moving_center
    distance = float(np.linalg.norm(measured_center - nominal_center))
    if distance <= 2 * t.diag["width_um"]:
        return

    scale = parameters(t)[3]
    ctx.scene.findings.append(
        {
            "kind": "contradicted metadata",
            "channel": moving,
            "fixed": fixed,
            "detail": (
                f"{moving} fits the nominal position from the sidecars at {format_number(distance, 3)} µm, "
                f"with scale {format_number(scale, 3)}"
            ),
            "nominal_center_distance_um": distance,
            "scale": scale,
            "state": registration_state(t),
        }
    )


def polymer_registration_stage(ctx: Context) -> None:
    """Registers each configured bridge and compares the measured center with the nominal position from the sidecars."""
    rng = np.random.default_rng(0)
    bridges, ledger = [], []
    for fixed, moving, physics, confirming in ctx.cfg.bridges:
        t = register_pair(ctx.scene, fixed, moving, physics, SCALES, ROTATIONS_DEG, rng, confirming=confirming)
        ctx.scene.transforms[(fixed, moving)] = t
        _record_nominal_finding(ctx, fixed, moving, t)
        bridges.append(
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

    ctx.results["registration"] = {"bridges": bridges, "ledger": ledger, "not_applicable": {}}
