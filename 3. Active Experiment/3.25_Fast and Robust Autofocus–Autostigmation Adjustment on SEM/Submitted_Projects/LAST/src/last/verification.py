"""Classical history search with paid verification before stopping (historical arm C+E2).

The search runs unchanged until it stops with a scan still available or requests a scan when
only one remains. Then the controller ranks every acquired frame by its first feature channel
(steer_lmin) and, unless the best is the current setting, pays one scan to return there before
an explicit STOP.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from baselines.methods import quadratic_line_search
from sem_fastgym.simulator import SEMSimulator

from .classical import AcquisitionEnded, frame_hash, sharpness
from .protocol import ZERO, Position
from .search_port import SearchPort
from .stopping import reserve_setting


class ReserveReached(Exception):
    """The search requested a scan when only the reserved final scan remained."""


def run_verified(
    sim: SEMSimulator,
    volume: str,
    start: Position,
    cap: int,
    features_of: Callable[[np.ndarray], np.ndarray],
) -> dict[str, Any]:
    sim.max_steps = cap
    frame = sim.reset(volume_id=volume, start=tuple(start), seed=17)
    acquired = ZERO
    acquired_features = {ZERO: features_of(frame)}
    events = [
        dict(
            kind="reset",
            acquired=ZERO,
            charged=1,
            frame=frame_hash(frame),
            origin="recorded",
        )
    ]
    reserve_released = False

    def event(kind: str, target: Position) -> None:
        events.append(
            dict(kind=kind, request=target, acquired=acquired, charged=sim.steps)
        )

    def scan(target: Position) -> np.ndarray:
        nonlocal acquired
        if sim.steps == cap - 1 and not reserve_released:
            raise ReserveReached
        frame, ended, info = sim.move_to(*target)
        if ended:
            event(sim.outcome, target)
            raise AcquisitionEnded
        acquired = tuple(target)
        acquired_features[acquired] = features_of(frame)
        events.append(
            dict(
                kind="acquire",
                request=target,
                acquired=acquired,
                charged=sim.steps,
                frame=frame_hash(frame),
                origin="recorded" if info["in_bounds"] else "rendered",
            )
        )
        return frame

    def best_acquired() -> Position:
        return reserve_setting(
            {position: features[0] for position, features in acquired_features.items()}
        )

    port = SearchPort(scan, sharpness(frame), "history", event, sharpness)
    try:
        try:
            candidate = quadratic_line_search(
                port, dict(measure="tenengrad", offsets=(-1, 1)), None
            )
            if candidate != acquired:
                event("return_requested", candidate)
                scan(candidate)
            if sim.steps < cap:
                best = best_acquired()
                if best != acquired:
                    reserve_released = True
                    event("verify_return", best)
                    scan(best)
            sim.stop()
            event("stop", acquired)
        except ReserveReached:
            best = best_acquired()
            event("reserve", best)
            reserve_released = True
            if best != acquired:
                scan(best)
            sim.stop()
            event("stop", acquired)
    except AcquisitionEnded:
        pass
    result = sim.result
    return dict(
        volume=volume,
        start=start,
        cap=cap,
        arm="verified",
        outcome=result.outcome,
        success=bool(result.success),
        charges=sim.steps,
        distance=result.final_distance,
        last_acquired=acquired,
        events=events,
    )
