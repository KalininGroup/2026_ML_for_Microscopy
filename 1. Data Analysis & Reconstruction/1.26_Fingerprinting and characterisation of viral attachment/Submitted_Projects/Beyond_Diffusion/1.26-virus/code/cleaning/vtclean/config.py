"""Centralised, serialisable configuration for the trajectory cleaning pipeline.

Every numerical threshold lives here so that the whole pipeline can be re-run with
alternative values (see the sensitivity-analysis grid in SENSITIVITY_GRID).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path


# Documented order of the cleaning criteria.  It is used BOTH for the sequential
# retention funnel and for choosing the single "primary exclusion reason".
CRITERION_ORDER: list[str] = [
    "pass_qc",                    # organisers' movie-level QC
    "pass_technical_validation",  # essential technical consistency checks
    "pass_min_spots",
    "pass_min_duration",
    "pass_global_gap",
    "pass_unclassified",
    "pass_local_gap",
]

CRITERION_LABELS: dict[str, str] = {
    "pass_qc": "organiser QC (qc_pass == False)",
    "pass_technical_validation": "failed essential technical validation",
    "pass_min_spots": "fewer than MIN_SPOTS detected positions",
    "pass_min_duration": "observation duration below MIN_DURATION_S",
    "pass_global_gap": "global missing-frame fraction above MAX_GAP_FRAC",
    "pass_unclassified": "unclassified motion fraction above MAX_UNCLASSIFIED_FRAC",
    "pass_local_gap": "bad-window fraction above MAX_BAD_WINDOW_FRAC (or local gap not computable)",
}


@dataclass
class CleaningConfig:
    # ------------------------------------------------------------------ paths
    root: str = r"C:\PROJECT_ROOT\SARS2_surface_dynamics_hackathon"
    out_dir: str = r"C:\PROJECT_ROOT\cleaned_data"
    cache_dir: str = r"C:\PROJECT_ROOT\cleaned_data\_cache"

    # ------------------------------------------------- mandatory thresholds
    MIN_SPOTS: int = 20
    MIN_DURATION_S: float = 0.25
    MAX_GAP_FRAC: float = 0.20
    MAX_UNCLASSIFIED_FRAC: float = 0.0

    LOCAL_WINDOW_S: float = 0.5
    BAD_WINDOW_GAP_THRESHOLD: float = 0.30
    MAX_BAD_WINDOW_FRAC: float = 0.10

    # --------------------------------------------------- behaviour switches
    # The organisers' frac_* columns carry NaN when a state is simply absent from a
    # track (verified: for every such row the remaining fractions sum to exactly 1).
    # With True, NaN is read as 0.0 -> such tracks can satisfy the unclassified
    # criterion.  With False, NaN fails the criterion (this is what the provisional
    # exploratory counts in the brief were based on).  See the cleaning report.
    treat_nan_frac_as_zero: bool = True

    # Numerical tolerances
    frac_sum_tol: float = 1e-6          # |sum(frac_*) - 1| tolerance
    duration_tol_s: float = 1e-6        # duration_s vs (end-start)*dt
    time_frame_tol_s: float = 1e-6      # time_s vs frame*dt
    all_vs_land_rtol: float = 1e-6      # All vs Land float comparison
    all_vs_land_atol: float = 1e-12

    # ------------------------------------------------------------- plumbing
    criterion_order: list[str] = field(default_factory=lambda: list(CRITERION_ORDER))

    # --------------------------------------------------------------- helpers
    @property
    def root_path(self) -> Path:
        return Path(self.root)

    @property
    def out_path(self) -> Path:
        return Path(self.out_dir)

    @property
    def cache_path(self) -> Path:
        return Path(self.cache_dir)

    def window_size(self, frame_interval_s: float) -> int:
        """W = max(1, round(LOCAL_WINDOW_S / frame_interval_s)) -- per movie."""
        return max(1, int(round(self.LOCAL_WINDOW_S / float(frame_interval_s))))

    def local_gap_cache_key(self) -> str:
        """Cache key for the local-gap metrics.

        These metrics depend on LOCAL_WINDOW_S (window size) *and* on
        BAD_WINDOW_GAP_THRESHOLD (bad-window counting).  Both are in the key so a
        change to either forces a correct recomputation instead of silently
        reusing incompatible cached results.
        """
        return f"win{self.LOCAL_WINDOW_S:g}_bad{self.BAD_WINDOW_GAP_THRESHOLD:g}"

    # ------------------------------------------------------------- (de)serial
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "CleaningConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)


# Grid reserved for the *future* sensitivity analysis.  Not executed here.
SENSITIVITY_GRID: dict[str, list] = {
    "MIN_SPOTS": [20, 25, 30, 50],
    "MIN_DURATION_S": [0.25, 0.5, 0.75, 1.0],
    "MAX_GAP_FRAC": [0.05, 0.10, 0.15, 0.20, 0.25],
    "MAX_UNCLASSIFIED_FRAC": [0.0, 0.05, 0.10, 0.20],
    "LOCAL_WINDOW_S": [0.25, 0.5, 1.0],
    "BAD_WINDOW_GAP_THRESHOLD": [0.20, 0.30, 0.40],
    "MAX_BAD_WINDOW_FRAC": [0.05, 0.10, 0.20, None],  # None = no restriction
}
