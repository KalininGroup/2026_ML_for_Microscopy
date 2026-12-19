"""Feature table of all candidates of all traces, plus helpers to turn it into model arrays."""

from pathlib import Path

import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu

from src.data.loading import PATCH, PREVIEW, ROOT, TRACES, agent_image, candidate_table, load_scan
from src.features.patch import PATCH_GROUPS, describe

LAST_CORNER = 256 - PATCH  # largest top-left row/col of a window
CACHE = PREVIEW / "stats" / "features.csv"
_SOURCES = [Path(__file__), Path(__file__).with_name("loading.py"), Path(__file__).parents[1] / "features" / "patch.py"]

FEATURE_GROUPS = PATCH_GROUPS | {
    "controls": ["candidate_index", "dist_to_scan_edge"],
    "history": ["dist_prev", "dist_nearest_visited", "dist_center"],
    "unseen": ["phase_boundary", "height_std", "Height_mean", "Amplitude1_mean",
               "Phase1_mean", "Phase2_mean", "Frequency_mean"],
}
CIRCULAR = {"stripe_angle"}  # cannot be ranked low-to-high
ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
RANKED_FEATURES = [f for f in ALL_FEATURES if f not in CIRCULAR]


def _window_features(image: np.ndarray, scan: dict[str, np.ndarray], phase_state: np.ndarray,
                     r: int, c: int) -> dict[str, float]:
    window = (slice(r, r + PATCH), slice(c, c + PATCH))
    domain_share = phase_state[window].mean()
    unseen = {
        "phase_boundary": 2 * min(domain_share, 1 - domain_share),
        "height_std": scan["Height"][window].std(),
    } | {f"{name}_mean": scan[name][window].mean()
         for name in ("Height", "Amplitude1", "Phase1", "Phase2", "Frequency")}
    return {"row": r, "col": c} | describe(image[window]) | unseen


def _add_history(table: pd.DataFrame) -> pd.DataFrame:
    """Spatial features that use only selections made before the current step."""
    center = LAST_CORNER / 2
    table["dist_center"] = np.hypot(table["row"] - center, table["col"] - center)
    table["dist_prev"] = np.nan
    table["dist_nearest_visited"] = np.nan
    for name in TRACES:
        in_trace = table["trace"] == name
        visited = table[in_trace & table["selected"]].sort_values("step")[["row", "col"]].to_numpy()
        for step in range(1, len(visited)):
            mask = in_trace & (table["step"] == step)
            here = table.loc[mask, ["row", "col"]].to_numpy()[:, None, :]
            dists = np.hypot(*(here - visited[None, :step]).transpose(2, 0, 1))
            table.loc[mask, "dist_prev"] = dists[:, -1]
            table.loc[mask, "dist_nearest_visited"] = dists.min(axis=1)
    return table


def feature_table() -> pd.DataFrame:
    """One row per candidate per step per trace with every feature in `ALL_FEATURES`; window features are computed once per window."""
    table = candidate_table()
    image, scan = agent_image(), load_scan()
    phase_state = scan["Phase1"] > threshold_otsu(scan["Phase1"])
    windows = table[["row", "col"]].drop_duplicates()
    features = pd.DataFrame([_window_features(image, scan, phase_state, r, c)
                             for r, c in windows.itertuples(index=False)])
    table = table.merge(features, on=["row", "col"], how="left")
    table["candidate_index"] = table["candidate"]
    table["dist_to_scan_edge"] = np.minimum.reduce(
        [table["row"], table["col"], LAST_CORNER - table["row"], LAST_CORNER - table["col"]])
    return _add_history(table)


def load_feature_table() -> pd.DataFrame:
    """`feature_table()`, read from its CSV when that is newer than the code that computes it."""
    if CACHE.exists() and CACHE.stat().st_mtime > max(p.stat().st_mtime for p in _SOURCES):
        return pd.read_csv(CACHE)
    table = feature_table()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(CACHE, index=False)
    print(f"Saved {CACHE.relative_to(ROOT)}")
    return table


def design(rows: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Feature array of one trace, shape (steps, candidates, features)."""
    return rows[columns].to_numpy(dtype=float).reshape(-1, 20, len(columns))


def standardized(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """z-scores over all candidates; missing values become 0."""
    values = table[columns]
    return ((values - values.mean()) / values.std()).fillna(0.0)


def load_table() -> pd.DataFrame:
    """Feature table sorted by trace, step and candidate."""
    return load_feature_table().sort_values(["trace", "step", "candidate"]).reset_index(drop=True)


def chosen_of(table: pd.DataFrame, trace: str) -> np.ndarray:
    """Index of the picked candidate at each step of a trace."""
    return table.loc[table["trace"] == trace, "selected"].to_numpy().reshape(-1, 20).argmax(1)
