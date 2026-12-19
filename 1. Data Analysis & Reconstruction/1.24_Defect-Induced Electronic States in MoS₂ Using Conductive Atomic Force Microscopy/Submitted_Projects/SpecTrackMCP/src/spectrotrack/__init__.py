"""SpectroTrack-MCP: Physics-Aware AI & Valency-Grounded cAFM Defect Analysis Framework."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class ScanFrame:
    """Single 8-channel Asylum Research cAFM scan (or standardized equivalent)."""

    file_name: str
    scan_index: int
    bias_v: float
    repeat_id: int  # 0 or 1 for the two scans per voltage
    scan_size_nm: float
    pixel_size_nm: float
    height_trace: np.ndarray
    height_retrace: np.ndarray
    deflection_trace: np.ndarray
    deflection_retrace: np.ndarray
    zsensor_trace: np.ndarray
    zsensor_retrace: np.ndarray
    current_trace: np.ndarray
    current_retrace: np.ndarray
    metadata: Dict[str, str] = field(default_factory=dict)
    sat_mask_trace: Optional[np.ndarray] = None
    sat_mask_retrace: Optional[np.ndarray] = None
    tr_shift_px: Tuple[float, float] = (0.0, 0.0)
    tr_corr: float = 1.0


@dataclass
class DatasetCube:
    """Aligned 4D hyperspectral cAFM dataset across a full bias sweep."""

    name: str
    material: str
    sweep_direction: str  # 'pos_to_neg' or 'neg_to_pos'
    scan_size_nm: float
    pixel_size_nm: float
    biases_v: np.ndarray           # shape (N,)
    repeat_ids: np.ndarray         # shape (N,) 0 or 1
    file_names: List[str]
    height_trace: np.ndarray       # shape (N, H, W)
    height_retrace: np.ndarray
    deflection_trace: np.ndarray
    deflection_retrace: np.ndarray
    zsensor_trace: np.ndarray
    zsensor_retrace: np.ndarray
    current_trace: np.ndarray
    current_retrace: np.ndarray
    sat_mask_trace: np.ndarray     # bool, shape (N, H, W)
    sat_mask_retrace: np.ndarray   # bool, shape (N, H, W)
    valid_fov_mask: np.ndarray     # bool, shape (H, W)
    drift_px: np.ndarray           # shape (N, 2) -> (dy, dx)
    tr_shifts_px: np.ndarray       # shape (N, 2)
    tr_corrs: np.ndarray           # shape (N,)
    asinh_scale_a: float
    rail_current_a: float
    noise_floor_a: float
    qa_records: List[Dict] = field(default_factory=list)
