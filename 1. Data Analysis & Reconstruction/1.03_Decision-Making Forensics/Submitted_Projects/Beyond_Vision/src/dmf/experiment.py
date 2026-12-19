"""Shared plumbing for experiment scripts: config, DEV design matrices, result files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import __version__, choice, dataset, features, io

SET_A_TRACES = tuple(t for t in io.ALL_TRACES if dataset.SET_OF_TRACE[t] == "A")


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def dev_content(set_name: str = "A") -> dict[str, np.ndarray]:
    """Content features of the DEV candidate sets of one collection. Label-free."""
    cs = dataset.load_candidate_sets()[set_name]
    return features.content_features(cs.patches[dataset.DEV_STEPS])


def dev_display_content(set_name: str = "A") -> dict[str, np.ndarray]:
    """The same features computed on per-patch min-max rescaled patches."""
    cs = dataset.load_candidate_sets()[set_name]
    return features.content_features(features.display_patches(cs.patches[dataset.DEV_STEPS]))


def dev_choices(traces) -> np.ndarray:
    """(A, 70) DEV choices; refuses LOCKED steps and (until allowed) gpt2."""
    return np.stack([dataset.load_choices(t, dataset.DEV_STEPS) for t in traces])


def result_text(payload: dict, config: dict, partition: str = "DEV (steps 0-69)") -> str:
    """A result file's content: version, partition, config, optimiser tally, then the payload."""
    body = {"dmf_version": __version__, "partition": partition, "config": config,
            "optimizer": choice.fit_report(), **payload}
    return json.dumps(body, indent=2, default=_jsonable)


def save_result(path: str | Path, payload: dict, config: dict, partition: str = "DEV (steps 0-69)") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result_text(payload, config, partition))
    print(f"wrote {path}")


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(type(obj))
