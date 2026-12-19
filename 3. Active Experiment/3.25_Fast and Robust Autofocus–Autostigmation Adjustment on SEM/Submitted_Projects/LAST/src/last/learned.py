"""Execute the three frozen learned variants against the raw simulator."""

import hashlib
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
from sem_fastgym.simulator import SEMSimulator

from .observations import MOVES, Episode, observe
from .protocol import ASSETS, MODEL_SHA256, ZERO, Position, add
from .stopping import Variant, reserve_setting, select_action, uses_reserve


def load_model() -> dict[str, Any]:
    # Verify the exact bytes that will be deserialized. No arbitrary checkpoint path.
    payload = (ASSETS / "model-plain.pkl").read_bytes()
    if hashlib.sha256(payload).hexdigest() != MODEL_SHA256:
        raise ValueError("SHA-256 mismatch for packaged model")
    return pickle.loads(payload)


def frame_id(frame: np.ndarray) -> str:
    return hashlib.sha256(frame.tobytes()).hexdigest()[:16]


def run_episode(
    sim: SEMSimulator,
    volume: str,
    start: Position,
    cap: int,
    model: dict[str, Any],
    variant: Variant,
    features_of: Callable[[np.ndarray], np.ndarray],
    seed: int = 17,
) -> dict[str, Any]:
    classifier = model["model"]
    labels = list(classifier.classes_)
    sim.max_steps = cap
    first_frame = sim.reset(volume_id=volume, start=start, seed=seed)
    episode = Episode(features_of(first_frame), cap)
    events = [
        dict(
            kind="reset", acquired=ZERO, charged=sim.steps, frame=frame_id(first_frame)
        )
    ]

    def mark(kind: str, requested: Position) -> None:
        events.append(
            dict(kind=kind, request=requested, acquired=episode.u, charged=sim.steps)
        )

    def acquire(requested: Position) -> bool:
        frame, ended, info = sim.move_to(*requested)
        if ended:
            mark(sim.outcome, requested)
            return False
        episode.acquired(requested, features_of(frame))
        mark("acquire", requested)
        events[-1].update(
            frame=frame_id(frame),
            origin="recorded" if info["in_bounds"] else "rendered",
        )
        return True

    while True:
        observation = observe(episode, model["ch"], model["mean"], model["std"])
        scores = classifier.predict_proba(observation[None])[0]
        action = select_action(labels, scores, variant, episode.steps, cap)
        if uses_reserve(variant, action, episode.steps, cap):
            best = reserve_setting(
                {position: features[0] for position, features in episode.seen.items()}
            )
            if best != episode.u:
                mark("return_requested", best)
                if not acquire(best):
                    break
            action = 0
        if action == 0:
            sim.stop()
            mark("stop", episode.u)
            break
        if sim.steps >= cap:
            sim.step(0, 0, 0)
            events.append(dict(kind="truncated", acquired=episode.u, charged=sim.steps))
            break
        if not acquire(add(episode.u, MOVES[action])):
            break

    result = sim.result
    if (
        result is None
        or sim.steps > cap
        or (result.success and events[-1]["kind"] != "stop")
    ):
        raise RuntimeError("Simulator and acquisition ledger disagree")
    return dict(
        volume=volume,
        start=start,
        cap=cap,
        arm=variant,
        outcome=result.outcome,
        success=bool(result.success),
        charges=sim.steps,
        distance=result.final_distance,
        last_acquired=episode.u,
        target_ever_acquired=tuple(-axis for axis in start) in episode.seen,
        events=events,
    )
