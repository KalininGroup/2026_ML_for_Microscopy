"""Matched relative-search policies and raw acquisition ledger."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable

import cv2
import numpy as np
from baselines.methods import hill_climb, quadratic_line_search
from sem_fastgym.simulator import SEMSimulator

from .protocol import ZERO, Position
from .search_port import SearchPort


class AcquisitionEnded(Exception):
    """The evaluator has terminated the episode."""


def sharpness(frame: np.ndarray) -> float:
    z = frame.astype(np.float32) / 255
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def frame_hash(frame: np.ndarray) -> str:
    return hashlib.sha256(frame.tobytes()).hexdigest()[:20]


def run_episode(
    sim: SEMSimulator,
    volume: str,
    start: Position,
    cap: int,
    arm: str,
    on_frame: Callable[[dict[str, Any], np.ndarray], None] | None = None,
) -> dict[str, Any]:
    sim.max_steps = cap
    began = time.perf_counter()
    frame = sim.reset(volume_id=volume, start=start, seed=17)
    assert frame.shape == (388, 388) and frame.dtype == np.uint8 and sim.steps == 1
    acquired = ZERO
    events = [
        {
            "kind": "reset",
            "acquired": ZERO,
            "charged": 1,
            "frame": frame_hash(frame),
            "origin": "recorded",
        }
    ]

    if on_frame:
        on_frame(events[-1], frame)

    def event(kind, target):
        events.append(
            dict(kind=kind, request=target, acquired=acquired, charged=sim.steps)
        )

    def scan(target):
        nonlocal acquired
        frame, done, info = sim.move_to(*target)
        if done:
            event(sim.outcome, target)
            raise AcquisitionEnded
        acquired = target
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
        if on_frame:
            on_frame(events[-1], frame)
        return frame

    port = SearchPort(
        scan,
        sharpness(frame),
        "history" if arm == "hill_history" else arm,
        event,
        sharpness,
    )
    candidate = None
    try:
        if arm in ("hill", "hill_history"):
            candidate = hill_climb(port, dict(measure="tenengrad", steps=(1,)), None)
        else:
            candidate = quadratic_line_search(
                port, dict(measure="tenengrad", offsets=(-1, 1)), None
            )
        if candidate != acquired:
            event("return_requested", candidate)
            scan(candidate)
        stopped = sim.stop()
        event("stop", candidate)
        assert stopped.outcome in ("success", "wrong_stop")
    except AcquisitionEnded:
        stopped = sim.result
        assert stopped is not None and stopped.outcome in ("left_area", "truncated")
    frames = sum(e["kind"] in ("reset", "acquire") for e in events)
    assert sim.steps <= cap and frames <= sim.steps
    assert sim.steps - frames == int(stopped.outcome == "left_area")
    if stopped.success:
        assert acquired == candidate and events[-1]["kind"] == "stop"
    return {
        "volume": volume,
        "start": start,
        "cap": cap,
        "arm": arm,
        "outcome": stopped.outcome,
        "success": bool(stopped.success),
        "charges": sim.steps,
        "returned_frames": frames,
        "rendered_frames": sum(e.get("origin") == "rendered" for e in events),
        "last_acquired": acquired,
        "candidate": candidate,
        "distance": stopped.final_distance,
        "logical_path": port.path,
        "events": events,
        "elapsed": time.perf_counter() - began,
    }
