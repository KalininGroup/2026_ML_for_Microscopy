"""Cycle 10A: Official pycroscopy/DTMicroscope AFM Digital Twin adapter & artefact stress-test suite."""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# Ensure cloned official pycroscopy/DTMicroscope is importable
_DT_ROOT = Path(__file__).resolve().parents[2] / "external" / "DTMicroscope"
if _DT_ROOT.exists() and str(_DT_ROOT) not in sys.path:
    sys.path.insert(0, str(_DT_ROOT))

import sidpy
from DTMicroscope.base.afm import AFM_Microscope

from . import DatasetCube, ScanFrame
from .detect_track import discover_and_segment_defects
from .drift import build_aligned_cube, estimate_drift_multichannel_posegraph
from .midgap import detect_midgap_states
from .preprocess import preprocess_all_frames
from .spectroscopy import extract_defect_spectrum


def _array_to_sidpy_image(arr: np.ndarray, name: str, quantity: str, units: str, scan_size_nm: float) -> sidpy.Dataset:
    """Wrap a 2D numpy scan array into a calibrated sidpy.Dataset for AFM_Microscope."""
    h, w = arr.shape
    ds = sidpy.Dataset.from_array(np.asarray(arr, dtype=np.float64), name=name)
    ds.data_type = "IMAGE"
    ds.quantity = quantity
    ds.units = units
    ds.set_dimension(0, sidpy.Dimension(np.linspace(0.0, scan_size_nm, h), name="y", units="nm", quantity="Length", dimension_type="SPATIAL"))
    ds.set_dimension(1, sidpy.Dimension(np.linspace(0.0, scan_size_nm, w), name="x", units="nm", quantity="Length", dimension_type="SPATIAL"))
    return ds


def apply_dt_modification_to_array(
    arr: np.ndarray,
    modification: Optional[List[Dict]],
    scan_size_nm: float,
    quantity: str = "Current",
    units: str = "A",
    trace: str = "forward",
) -> np.ndarray:
    """Pass a 2D scan through official DTMicroscope AFM_Microscope.get_scan() with physical unit preservation."""
    if not modification:
        return np.asarray(arr, dtype=np.float64).copy()

    raw = np.asarray(arr, dtype=np.float64)
    raw_min = float(np.nanmin(raw))
    raw_ptp = float(np.nanmax(raw) - raw_min)
    if raw_ptp < 1e-18:
        return raw.copy()

    ds = _array_to_sidpy_image(raw, name="Channel_000", quantity=quantity, units=units, scan_size_nm=scan_size_nm)
    mic = AFM_Microscope()
    mic.process_dataset({"Channel_000": ds})
    out = mic.get_scan(channels=["Channel_000"], modification=modification, trace=trace)[0]

    # DTMicroscope's scanning() normalizes to [0, 1] for real_tip / tip_doubling; rescale back to physical units!
    eff = modification[0].get("effect", "")
    if eff in ("real_tip", "tip_doubling"):
        out = raw_min + out * raw_ptp
    return np.asarray(out, dtype=np.float64)


class CAFM_DigitalTwin:
    """Virtual cAFM instrument backed by official pycroscopy/DTMicroscope AFM_Microscope.

    Mounts a real experimental .ibw sweep into AFM_Microscope, tracks experimental acquisition
    budget/time (16.384 s per 256x256 frame from Asylum Cypher header), and optionally injects
    official DTMicroscope artefacts (real_tip, tip_doubling, real_PID).
    """

    def __init__(
        self,
        frames: List[ScanFrame],
        name: str = "MoS2_Twin",
        modification: Optional[List[Dict]] = None,
        frame_time_s: float = 16.384,
    ):
        self.name = name
        self.modification = modification
        self.frame_time_s = frame_time_s
        self.scan_size_nm = frames[0].scan_size_nm
        self.pixel_size_nm = frames[0].pixel_size_nm
        self._frames_by_bias: Dict[float, List[ScanFrame]] = {}
        for f in frames:
            b = round(float(f.bias_v), 3)
            self._frames_by_bias.setdefault(b, []).append(f)
        self.available_biases_v = np.sort(np.array(list(self._frames_by_bias.keys()), dtype=np.float64))

        # Mount a representative overview AFM_Microscope instance for direct inspection/API access
        sample_f = frames[0]
        self.afm_twin = AFM_Microscope()
        self.afm_twin.process_dataset(
            {
                "Channel_000": _array_to_sidpy_image(sample_f.zsensor_trace, "ZSensor", "Height", "m", self.scan_size_nm),
                "Channel_001": _array_to_sidpy_image(sample_f.current_trace, "Current", "Current", "A", self.scan_size_nm),
            }
        )
        self.reset_budget()

    def reset_budget(self) -> None:
        self.acquired_biases: List[float] = []
        self.scans_acquired: int = 0
        self.total_acq_time_s: float = 0.0

    def acquire_bias(self, bias_v: float) -> List[ScanFrame]:
        """Command the digital twin to acquire all repeat scans at the requested bias voltage."""
        idx = int(np.argmin(np.abs(self.available_biases_v - bias_v)))
        b_key = float(self.available_biases_v[idx])
        raw_pair = self._frames_by_bias[b_key]

        out_pair: List[ScanFrame] = []
        for f in raw_pair:
            nf = copy.deepcopy(f)
            if self.modification:
                # Apply DTMicroscope AFM_Microscope artefact to Current Trace & Retrace (and ZSensor if structured)
                nf.current_trace = apply_dt_modification_to_array(
                    f.current_trace, self.modification, f.scan_size_nm, "Current", "A", trace="forward"
                )
                nf.current_retrace = apply_dt_modification_to_array(
                    f.current_retrace, self.modification, f.scan_size_nm, "Current", "A", trace="backward"
                )
            out_pair.append(nf)

        self.acquired_biases.append(b_key)
        self.scans_acquired += len(out_pair)
        self.total_acq_time_s += len(out_pair) * self.frame_time_s
        return out_pair


# Standard calibrated DTMicroscope stress-test suite (all 3 official artefact families)
STRESS_REGIMES: List[Tuple[str, str, Optional[List[Dict]]]] = [
    ("Clean_Reference", "none", None),
    ("BluntTip_r0.05", "real_tip", [{"effect": "real_tip", "kwargs": {"r_tip": 0.05}}]),
    ("BluntTip_r0.12", "real_tip", [{"effect": "real_tip", "kwargs": {"r_tip": 0.12}}]),
    ("BluntTip_r0.22", "real_tip", [{"effect": "real_tip", "kwargs": {"r_tip": 0.22}}]),
    (
        "DoubleTip_w0.40",
        "tip_doubling",
        [{"effect": "tip_doubling", "kwargs": {"r_tip": [0.05, 0.05], "center": [[0.35, 0.5], [0.65, 0.5]], "length_coef": [1.0, 0.40]}}],
    ),
    (
        "DoubleTip_w0.75",
        "tip_doubling",
        [{"effect": "tip_doubling", "kwargs": {"r_tip": [0.06, 0.06], "center": [[0.25, 0.5], [0.75, 0.5]], "length_coef": [1.0, 0.75]}}],
    ),
    (
        "PID_Lag_I8",
        "real_PID",
        [{"effect": "real_PID", "kwargs": {"I": 8.0, "P": 0.0, "buffer_length": 16, "scan_rate": 2.0, "sample_rate": 256}}],
    ),
    (
        "PID_Lag_I1.5",
        "real_PID",
        [{"effect": "real_PID", "kwargs": {"I": 1.5, "P": 0.0, "buffer_length": 20, "scan_rate": 4.0, "sample_rate": 256}}],
    ),
]


def detect_pid_lag_warning(frames: List[ScanFrame], noise_floor_a: float) -> Dict[str, object]:
    """Automated trustworthy-AI detector for severe PI feedback-loop parachuting (real_PID lag).

    Under one-sided PI parachuting, Trace (forward) and Retrace (backward) diverge asymmetrically
    along the fast-scan axis and dark depressions are asymmetrically filled, causing a sharp
    spike in normalized Trace–Retrace current asymmetry.
    """
    asym_scores = []
    for f in frames:
        ct = f.current_trace
        cr = f.current_retrace
        dyn_range = float(np.percentile(ct, 98) - np.percentile(ct, 2))
        # Focus on active scans where dynamic range rises meaningfully above instrument noise
        if dyn_range < 4.0 * noise_floor_a:
            continue
        diff_p95 = float(np.percentile(np.abs(ct - cr), 95))
        asym_scores.append(diff_p95 / max(dyn_range, noise_floor_a))

    med_asym = float(np.median(asym_scores)) if asym_scores else 0.0
    max_asym = float(np.max(asym_scores)) if asym_scores else 0.0
    triggered = med_asym > 0.65 or max_asym > 1.25
    return {
        "pid_lag_warning": bool(triggered),
        "median_tr_asymmetry": round(med_asym, 3),
        "max_tr_asymmetry": round(max_asym, 3),
        "status": "PID_FEEDBACK_LAG_WARNING" if triggered else "OK",
    }


def _run_core_on_frames(frames: List[ScanFrame], name: str, sweep_direction: str):
    """Run Cycles 1–5 on a list of frames and return (cube, defects, spectra, midgaps)."""
    proc, rail_a, noise_a, asinh_a = preprocess_all_frames(frames)
    shifts, _ = estimate_drift_multichannel_posegraph(proc, asinh_scale_a=asinh_a)
    cube = build_aligned_cube(proc, shifts, name, "MoS2", sweep_direction, asinh_a, rail_a, noise_a)
    defects, _, _, _ = discover_and_segment_defects(cube)
    spectra = {d.defect_id: extract_defect_spectrum(cube, d) for d in defects}
    midgaps = {d.defect_id: detect_midgap_states(spectra[d.defect_id], noise_floor_a=cube.noise_floor_a) for d in defects}
    return cube, defects, spectra, midgaps


def run_dt_stress_test(
    frames: List[ScanFrame],
    dataset_name: str,
    sweep_direction: str = "pos_to_neg",
    regimes: Optional[List[Tuple[str, str, Optional[List[Dict]]]]] = None,
) -> pd.DataFrame:
    """Option A: Stress-test SpectroTrack-MCP across official DTMicroscope AFM artefacts on real data."""
    use_regimes = regimes if regimes is not None else STRESS_REGIMES
    ref_cube = None
    ref_defects = None
    ref_spectra = None
    ref_midgaps = None

    rows = []
    for regime_name, family, mod in use_regimes:
        print(f"[DT-StressTest:{dataset_name}] Running regime '{regime_name}' ({family})...", flush=True)
        twin = CAFM_DigitalTwin(frames, name=f"{dataset_name}_{regime_name}", modification=mod)
        # Replay full sweep in original chronological bias order through AFM_Microscope
        ordered_biases = []
        seen_b = set()
        for f in frames:
            bk = round(float(f.bias_v), 3)
            if bk not in seen_b:
                seen_b.add(bk)
                ordered_biases.append(bk)

        mod_frames: List[ScanFrame] = []
        for bv in ordered_biases:
            mod_frames.extend(twin.acquire_bias(bv))

        cube, defects, spectra, midgaps = _run_core_on_frames(mod_frames, f"{dataset_name}_{regime_name}", sweep_direction)

        if ref_defects is None:
            ref_cube, ref_defects, ref_spectra, ref_midgaps = cube, defects, spectra, midgaps

        # Match detected defects against clean reference defects
        tol_nm = max(0.14 * cube.scan_size_nm, 2.0)
        matched_ref = set()
        centroid_shifts = []
        iv_corrs = []
        didv_corrs = []
        mg_shifts_mv = []

        for d in defects:
            if not ref_defects:
                continue
            dists = [
                float(np.hypot(d.centroid_yx_nm[0] - rd.centroid_yx_nm[0], d.centroid_yx_nm[1] - rd.centroid_yx_nm[1]))
                for rd in ref_defects
            ]
            best_i = int(np.argmin(dists))
            if dists[best_i] <= tol_nm and best_i not in matched_ref:
                matched_ref.add(best_i)
                centroid_shifts.append(dists[best_i])
                rd = ref_defects[best_i]
                sp_cur = spectra[d.defect_id]
                sp_ref = ref_spectra[rd.defect_id]

                # I-V and dI/dV correlation on common bias grid
                i_cur = sp_cur.gp_i_def_a
                i_ref = np.interp(sp_cur.bias_grid_v, sp_ref.bias_grid_v, sp_ref.gp_i_def_a)
                g_cur = sp_cur.gp_didv_def_s
                g_ref = np.interp(sp_cur.bias_grid_v, sp_ref.bias_grid_v, sp_ref.gp_didv_def_s)
                iv_c = float(np.corrcoef(i_cur, i_ref)[0, 1]) if np.std(i_cur) > 0 and np.std(i_ref) > 0 else 0.0
                g_c = float(np.corrcoef(g_cur, g_ref)[0, 1]) if np.std(g_cur) > 0 and np.std(g_ref) > 0 else 0.0
                iv_corrs.append(iv_c)
                didv_corrs.append(g_c)

                mg_cur = midgaps[d.defect_id]
                mg_ref = ref_midgaps[rd.defect_id]
                if mg_ref.states and mg_cur.states:
                    ref_vp = mg_ref.states[0].v_peak_v
                    best_err = min(abs(st.v_peak_v - ref_vp) for st in mg_cur.states)
                    mg_shifts_mv.append(best_err * 1000.0)

        tp = len(matched_ref)
        n_ref = len(ref_defects)
        n_det = len(defects)
        prec = tp / max(1, n_det)
        rec = tp / max(1, n_ref)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)

        rows.append(
            {
                "dataset": dataset_name,
                "regime": regime_name,
                "artefact_family": family,
                "ref_defects": n_ref,
                "detected_defects": n_det,
                "precision": round(prec, 3),
                "recall": round(rec, 3),
                "f1": round(f1, 3),
                "mean_centroid_shift_nm": round(float(np.mean(centroid_shifts)), 3) if centroid_shifts else np.nan,
                "mean_iv_corr": round(float(np.mean(iv_corrs)), 4) if iv_corrs else np.nan,
                "mean_didv_corr": round(float(np.mean(didv_corrs)), 4) if didv_corrs else np.nan,
                "midgap_peak_shift_mV": round(float(np.mean(mg_shifts_mv)), 1) if mg_shifts_mv else np.nan,
                "midgap_preserved": bool(mg_shifts_mv and float(np.mean(mg_shifts_mv)) <= 200.0),
            }
        )

    return pd.DataFrame(rows)
