"""Loads the AFM scan and the decision traces; locates every candidate in the scan."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from igor2 import binarywave
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
PREVIEW = ROOT / "dataset_preview"
RESULTS = ROOT / "results"
SCAN_PATH = DATASET / "scan_main_0000.ibw"

CHANNELS = ("Height", "Amplitude1", "Amplitude2", "Phase1", "Phase2", "Frequency")
AGENT_CHANNEL = "Amplitude2"
PATCH = 20

GPT_TRACES = tuple(f"gpt_decision_trace_{i}" for i in range(3))
SIM_TRACES = tuple(f"simulated_decision_trace_{i}" for i in range(7))
TRACES = GPT_TRACES + SIM_TRACES


def load_ibw(path: Path) -> np.ndarray:
    """Return the wave data as an array of shape (channels, height, width), as the starter notebook does."""
    data = np.asarray(binarywave.load(path)["wave"]["wData"])
    return np.moveaxis(data, -1, 0)


def normalize(image: np.ndarray) -> np.ndarray:
    """Min-max scale to [0, 1]."""
    return (image - image.min()) / (image.max() - image.min())


def load_scan() -> dict[str, np.ndarray]:
    """All scan channels in display orientation (rows = y), keyed by name."""
    return {name: channel.T for name, channel in zip(CHANNELS, load_ibw(SCAN_PATH))}


def load_trace(name: str) -> list[dict]:
    """Decision steps of a trace, ordered by step index."""
    with open(DATASET / f"{name}.pkl", "rb") as f:
        trace = pickle.load(f)
    return [trace[step] for step in sorted(trace)]


def agent_image() -> np.ndarray:
    """The normalized Amplitude2 image that every candidate patch is cropped from."""
    return normalize(load_scan()[AGENT_CHANNEL]).astype(np.float32)


def candidate_table() -> pd.DataFrame:
    """One row per candidate of every step of every trace, with its top-left corner (`row`, `col`) in the scan.

    Candidates are located by hashing their pixels; a trace's `position` equals (col + 10, row + 10)."""
    windows = sliding_window_view(agent_image(), (PATCH, PATCH))
    lookup = {
        windows[r, c].tobytes(): (r, c)
        for r in range(windows.shape[0])
        for c in range(windows.shape[1])
    }
    rows = []
    for name in TRACES:
        for step, decision in enumerate(load_trace(name)):
            for candidate, patch in enumerate(decision["patches"]):
                r, c = lookup[np.asarray(patch, dtype=np.float32).tobytes()]
                rows.append({
                    "trace": name,
                    "step": step,
                    "candidate": candidate,
                    "row": r,
                    "col": c,
                    "selected": candidate == decision["selected_candidate"],
                    "score": decision.get("score", np.nan),
                })
    return pd.DataFrame(rows)


SHORT = {t: t.replace("_decision_trace_", " ").replace("simulated", "sim").replace("gpt", "GPT") for t in TRACES}
"""Display labels: 'gpt_decision_trace_0' → 'GPT 0', 'simulated_decision_trace_3' → 'sim 3'."""
