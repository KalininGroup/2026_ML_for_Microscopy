"""Registered multi-frame TEM movie analysis with controls and ROI sensitivity for S1 & S2."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, map_coordinates, shift as nd_shift
from scipy.signal import find_peaks

from mic3.data import resolve_starter_file

MOVIE_URLS = {
    "S1": ("nn1c00571_si_002.mp4", "https://ndownloader.figshare.com/files/27830016"),
    "S2": ("nn1c00571_si_003.mp4", "https://ndownloader.figshare.com/files/27830019"),
}


@dataclass(frozen=True)
class FringeLineProfile:
    """Quantitative intensity profile perpendicular to layered fringes in Movie S1."""

    distances_nm: np.ndarray
    intensity: np.ndarray
    peak_positions_nm: list[float]
    spacings_nm: list[float]
    mean_spacing_nm: float
    line_start_xy: tuple[float, float]
    line_end_xy: tuple[float, float]


@dataclass(frozen=True)
class FrameControlMetric:
    """Registered ROI FFT metric for a single movie frame."""

    frame_index: int
    power_mw: float
    label: str
    shift_dy_px: float
    shift_dx_px: float
    dominant_d_nm: float
    fft_snr: float
    roi_shift_snr_min: float
    roi_shift_snr_max: float


@dataclass
class MovieAnalysisResult:
    """Extracted frames, calibration, registered controls, ROI sensitivity, and staircase data."""

    movies_available: bool
    s1_scale_nm_per_px: float
    s2_scale_nm_per_px: float
    s1_frame_0: np.ndarray | None
    s1_frame_92: np.ndarray | None
    s2_frame_0: np.ndarray | None
    s2_frame_92: np.ndarray | None
    s1_roi_box: tuple[int, int, int, int]       # (x0, y0, x1, y1) edge-on layered ribbon
    s1_basal_box: tuple[int, int, int, int]     # (x0, y0, x1, y1) basal nanocrystallite
    s2_lattice_box: tuple[int, int, int, int]   # (x0, y0, x1, y1) upper-right lattice region
    s2_shell_box: tuple[int, int, int, int]     # (x0, y0, x1, y1) lower-left W cluster & shell
    s1_fft_d_nm: float
    s1_fft_snr: float
    s1_fft_dk_inv_nm: float
    s2_fft_d_nm: float
    s2_fft_snr: float
    s1_controls: list[FrameControlMetric]
    s2_controls: list[FrameControlMetric]
    s2_frame80_over_frame0_ratio: float
    s2_9p2_median_over_frame0_ratio: float
    s1_frame80_over_frame0_ratio: float
    s1_9p2_median_over_frame0_ratio: float
    s1_line_profile: FringeLineProfile | None
    staircase_df: pd.DataFrame | None


def ensure_movies(movies_dir: Path | str, download: bool = False) -> dict[str, Path]:
    """Return local paths for Movie S1 and Movie S2, optionally downloading from Figshare."""
    out_dir = Path(movies_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, (fname, url) in MOVIE_URLS.items():
        fpath = out_dir / fname
        if not fpath.exists() and download:
            urllib.request.urlretrieve(url, fpath)
        paths[key] = fpath
    return paths


def calibrate_scale_bar(frame_rgb: np.ndarray, scale_nm: float) -> tuple[float, int]:
    """Detect the horizontal white scale bar in the lower-left corner and return (nm/px, bar_px)."""
    gray = frame_rgb.mean(axis=2) if frame_rgb.ndim == 3 else frame_rgb.astype(float)
    roi = gray[640:675, 0:260]
    row_counts = (roi > 240).sum(axis=1)
    best_row = int(np.argmax(row_counts))
    cols = np.where(roi[best_row] > 240)[0]
    if len(cols) < 20:
        raise ValueError("Could not detect bright horizontal scale bar in lower-left ROI.")
    bar_len_px = int(cols[-1] - cols[0] + 1)
    return float(scale_nm / bar_len_px), bar_len_px


def register_frame_shift(ref_gray: np.ndarray, mov_gray: np.ndarray, max_shift_px: int = 35) -> tuple[float, float]:
    """Estimate (dy, dx) drift shift to align mov_gray onto ref_gray via windowed FFT phase correlation.

    Uses the clean central micrograph area [100:600, 60:560] to exclude the static
    scalebar (bottom-left) and power overlay (top-right).
    """
    r = ref_gray[100:600, 60:560].astype(float)
    m = mov_gray[100:600, 60:560].astype(float)
    r = r - r.mean()
    m = m - m.mean()
    win = np.outer(np.hanning(r.shape[0]), np.hanning(r.shape[1]))
    fr = np.fft.fft2(r * win)
    fm = np.fft.fft2(m * win)
    cps = fr * np.conj(fm)
    cps /= np.maximum(np.abs(cps), 1e-12)
    corr = np.real(np.fft.ifft2(cps))
    corr_s = np.fft.fftshift(corr)
    cy, cx = corr_s.shape[0] // 2, corr_s.shape[1] // 2
    sub = corr_s[cy - max_shift_px : cy + max_shift_px + 1, cx - max_shift_px : cx + max_shift_px + 1]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    dy = float(iy - max_shift_px)
    dx = float(ix - max_shift_px)
    return dy, dx


def compute_roi_fft(
    gray: np.ndarray,
    box: tuple[int, int, int, int],
    nm_per_px: float,
    k_band: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Compute windowed 2D FFT power spectrum and peak (d_nm, snr, angle_deg) inside k_band [1/nm]."""
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1].astype(float)
    crop = crop - crop.mean()
    win = np.outer(np.hanning(crop.shape[0]), np.hanning(crop.shape[1]))
    f_pow = np.abs(np.fft.fftshift(np.fft.fft2(crop * win))) ** 2
    ky = np.fft.fftshift(np.fft.fftfreq(crop.shape[0], d=nm_per_px))
    kx = np.fft.fftshift(np.fft.fftfreq(crop.shape[1], d=nm_per_px))
    kx_g, ky_g = np.meshgrid(kx, ky)
    kr = np.hypot(kx_g, ky_g)
    mask = (kr >= k_band[0]) & (kr <= k_band[1])
    f_masked = np.where(mask, f_pow, 0.0)
    iy, ix = np.unravel_index(int(np.argmax(f_masked)), f_pow.shape)
    k_peak = float(kr[iy, ix])
    d_nm = float(1.0 / k_peak) if k_peak > 0 else float("nan")
    snr = float(f_pow[iy, ix] / (np.median(f_pow[mask]) + 1e-12))
    ang_deg = float(np.degrees(np.arctan2(ky_g[iy, ix], kx_g[iy, ix])))
    return f_pow, kx, ky, d_nm, snr, ang_deg


def roi_shift_sensitivity(
    gray: np.ndarray,
    box: tuple[int, int, int, int],
    nm_per_px: float,
    k_band: tuple[float, float],
    delta_px: int = 15,
) -> tuple[float, float]:
    """Evaluate min/max FFT peak-to-median ratio under +/- delta_px ROI translations."""
    h, w = gray.shape
    x0, y0, x1, y1 = box
    snrs = []
    for dx, dy in [(0, 0), (-delta_px, 0), (delta_px, 0), (0, -delta_px), (0, delta_px)]:
        nx0, ny0, nx1, ny1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
        if nx0 >= 0 and ny0 >= 0 and nx1 <= w and ny1 <= h:
            _, _, _, _, snr, _ = compute_roi_fft(gray, (nx0, ny0, nx1, ny1), nm_per_px, k_band)
            snrs.append(snr)
    return float(min(snrs)), float(max(snrs))


def extract_s1_fringe_profile(
    gray: np.ndarray,
    nm_per_px: float,
    center_xy: tuple[float, float] = (520.0, 248.0),
    angle_deg: float = -66.0,
    length_px: float = 115.0,
    strip_half_width_px: int = 12,
) -> FringeLineProfile:
    """Extract strip-averaged intensity line profile across the ~0.7 nm layered fringes in S1."""
    theta = np.radians(angle_deg)
    ux, uy = np.cos(theta), np.sin(theta)
    vx, vy = -uy, ux
    s = np.linspace(-length_px / 2.0, length_px / 2.0, 220)
    w_offsets = np.linspace(-strip_half_width_px, strip_half_width_px, 2 * strip_half_width_px + 1)

    profiles = []
    for w in w_offsets:
        xs = center_xy[0] + s * ux + w * vx
        ys = center_xy[1] + s * uy + w * vy
        profiles.append(map_coordinates(gray, [ys, xs], order=1, mode="nearest"))
    prof = np.mean(profiles, axis=0)
    prof_smooth = gaussian_filter1d(prof, sigma=2.5)
    dist_nm = (s - s[0]) * nm_per_px

    min_dist_pts = max(5, int(0.45 / (dist_nm[1] - dist_nm[0])))
    peaks, props = find_peaks(-prof_smooth, distance=min_dist_pts, prominence=8.0)
    if len(peaks) >= 4:
        order = np.argsort(props["prominences"])[::-1][:4]
        peaks = np.sort(peaks[order])
    peak_pos = [float(dist_nm[p]) for p in peaks]
    spacings = [float(peak_pos[i + 1] - peak_pos[i]) for i in range(len(peak_pos) - 1)]
    mean_sp = float(np.mean(spacings)) if spacings else float("nan")

    start_xy = (float(center_xy[0] - (length_px / 2.0) * ux), float(center_xy[1] - (length_px / 2.0) * uy))
    end_xy = (float(center_xy[0] + (length_px / 2.0) * ux), float(center_xy[1] + (length_px / 2.0) * uy))
    return FringeLineProfile(
        distances_nm=dist_nm,
        intensity=prof_smooth,
        peak_positions_nm=peak_pos,
        spacings_nm=spacings,
        mean_spacing_nm=mean_sp,
        line_start_xy=start_xy,
        line_end_xy=end_xy,
    )


def _evaluate_registered_controls(
    frames_by_idx: dict[int, np.ndarray],
    ref_idx: int,
    box: tuple[int, int, int, int],
    scale_nm_per_px: float,
    k_band: tuple[float, float],
) -> list[FrameControlMetric]:
    """Register frames [0, 75, 76, 77, 78, 79, 80] onto ref_idx and measure ROI FFT + shift sensitivity."""
    ref_gray = frames_by_idx[ref_idx].mean(axis=2)
    specs = [
        (0, 0.0, "Untreated baseline (0 mW)"),
        (75, 8.9, "Preceding step (8.9 mW)"),
        (76, 9.2, "9.2 mW pulse 1/5"),
        (77, 9.2, "9.2 mW pulse 2/5"),
        (78, 9.2, "9.2 mW pulse 3/5"),
        (79, 9.2, "9.2 mW pulse 4/5"),
        (80, 9.2, "9.2 mW pulse 5/5"),
    ]
    out: list[FrameControlMetric] = []
    for fidx, p_mw, lbl in specs:
        gray = frames_by_idx[fidx].mean(axis=2)
        if fidx == ref_idx:
            dy, dx = 0.0, 0.0
            aligned = gray
        else:
            dy, dx = register_frame_shift(ref_gray, gray)
            aligned = nd_shift(gray, shift=(dy, dx), order=1, mode="nearest")
        _, _, _, d_nm, snr, _ = compute_roi_fft(aligned, box, scale_nm_per_px, k_band)
        s_lo, s_hi = roi_shift_sensitivity(aligned, box, scale_nm_per_px, k_band, delta_px=15)
        out.append(
            FrameControlMetric(
                frame_index=fidx,
                power_mw=p_mw,
                label=lbl,
                shift_dy_px=dy,
                shift_dx_px=dx,
                dominant_d_nm=d_nm,
                fft_snr=snr,
                roi_shift_snr_min=s_lo,
                roi_shift_snr_max=s_hi,
            )
        )
    return out


def analyze_movies(
    data_dir: Path | str,
    download_if_missing: bool = False,
) -> MovieAnalysisResult:
    """Analyze Movies S1 (graphene) and S2 (MoSe2) with registration, controls, and ROI sensitivity."""
    base = Path(data_dir)
    movies_dir = base / "movies"
    map_csv = resolve_starter_file("movie-frame-pulse-map.csv", base)
    paths = ensure_movies(movies_dir, download=download_if_missing)

    s1_roi_box = (400, 185, 585, 320)      # edge-on layered WSe2 fringes at 9.2 mW
    s1_basal_box = (450, 35, 550, 135)     # basal-plane nanocrystallite
    s2_lattice_box = (315, 25, 525, 235)   # upper-right lattice region
    s2_shell_box = (200, 365, 305, 470)    # lower-left dark cluster with surrounding shell

    if not (paths["S1"].exists() and paths["S2"].exists()):
        return MovieAnalysisResult(
            movies_available=False,
            s1_scale_nm_per_px=5.0 / 168.0,
            s2_scale_nm_per_px=10.0 / 169.0,
            s1_frame_0=None,
            s1_frame_92=None,
            s2_frame_0=None,
            s2_frame_92=None,
            s1_roi_box=s1_roi_box,
            s1_basal_box=s1_basal_box,
            s2_lattice_box=s2_lattice_box,
            s2_shell_box=s2_shell_box,
            s1_fft_d_nm=float("nan"),
            s1_fft_snr=float("nan"),
            s1_fft_dk_inv_nm=float("nan"),
            s2_fft_d_nm=float("nan"),
            s2_fft_snr=float("nan"),
            s1_controls=[],
            s2_controls=[],
            s2_frame80_over_frame0_ratio=float("nan"),
            s2_9p2_median_over_frame0_ratio=float("nan"),
            s1_frame80_over_frame0_ratio=float("nan"),
            s1_9p2_median_over_frame0_ratio=float("nan"),
            s1_line_profile=None,
            staircase_df=None,
        )

    # Stream each movie once to grab both control frames [0, 75..80] and staircase checkpoints
    df_map = pd.read_csv(map_csv)
    control_indices = {0, 75, 76, 77, 78, 79, 80}
    key_powers = {0.0, 4.6, 7.1, 8.2, 9.2, 10.0, 11.5, 13.4, 13.5, 14.9, 16.7, 17.1, 20.0}

    ctrl_frames: dict[str, dict[int, np.ndarray]] = {"S1": {}, "S2": {}}
    staircase_rows: list[dict[str, object]] = []
    scales: dict[str, float] = {}

    for movie_id, fpath, sb_nm, box, k_band in [
        ("S1", paths["S1"], 5.0, s1_roi_box, (1.1, 1.9)),
        ("S2", paths["S2"], 10.0, s2_lattice_box, (3.0, 5.0)),
    ]:
        sub_df = df_map[df_map["movie_id"] == movie_id]
        step_frames = sub_df.groupby("power_label_mW", sort=True)["frame_index_0_based"].max().reset_index()
        stair_map: dict[int, float] = {}
        for i, r_row in step_frames.iterrows():
            p_mw = float(r_row["power_label_mW"])
            f_idx = int(r_row["frame_index_0_based"])
            if (i % 2 == 0) or (p_mw in key_powers):
                stair_map[f_idx] = p_mw
        max_needed = max(max(stair_map.keys()), max(control_indices))

        for idx, frame in enumerate(iio.imiter(fpath)):
            if idx == 0:
                scales[movie_id], _ = calibrate_scale_bar(frame, sb_nm)
            if idx in control_indices:
                ctrl_frames[movie_id][idx] = frame.copy()
            if idx in stair_map:
                fr = frame.mean(axis=2)
                _, _, _, d_pk, snr_pk, _ = compute_roi_fft(fr, box, scales[movie_id], k_band)
                staircase_rows.append(
                    {
                        "movie_id": movie_id,
                        "power_mw": stair_map[idx],
                        "frame_index": idx,
                        "dominant_d_nm": d_pk,
                        "fft_snr": snr_pk,
                    }
                )
            if idx >= max_needed:
                break

    s1_scale, s2_scale = scales["S1"], scales["S2"]
    s1_f0, s1_f80 = ctrl_frames["S1"][0], ctrl_frames["S1"][80]
    s2_f0, s2_f80 = ctrl_frames["S2"][0], ctrl_frames["S2"][80]

    s1_gray_80 = s1_f80.mean(axis=2)
    s2_gray_80 = s2_f80.mean(axis=2)
    _, _, _, s1_d, s1_snr, s1_ang = compute_roi_fft(s1_gray_80, s1_roi_box, s1_scale, (1.1, 1.9))
    _, _, _, s2_d, s2_snr, _ = compute_roi_fft(s2_gray_80, s2_lattice_box, s2_scale, (3.0, 5.0))
    # Frequency bin spacing dk = 1 / L_min [1/nm] explaining finite-ROI FFT quantization
    s1_roi_min_nm = min(s1_roi_box[2] - s1_roi_box[0], s1_roi_box[3] - s1_roi_box[1]) * s1_scale
    s1_dk = float(1.0 / s1_roi_min_nm)

    s1_ctrls = _evaluate_registered_controls(ctrl_frames["S1"], 80, s1_roi_box, s1_scale, (1.1, 1.9))
    s2_ctrls = _evaluate_registered_controls(ctrl_frames["S2"], 80, s2_lattice_box, s2_scale, (3.0, 5.0))

    s1_f0_snr = s1_ctrls[0].fft_snr
    s1_92_snrs = [c.fft_snr for c in s1_ctrls if c.frame_index >= 76]
    s2_f0_snr = s2_ctrls[0].fft_snr
    s2_92_snrs = [c.fft_snr for c in s2_ctrls if c.frame_index >= 76]

    line_prof = extract_s1_fringe_profile(s1_gray_80, s1_scale, center_xy=(520.0, 248.0), angle_deg=s1_ang)

    return MovieAnalysisResult(
        movies_available=True,
        s1_scale_nm_per_px=s1_scale,
        s2_scale_nm_per_px=s2_scale,
        s1_frame_0=s1_f0,
        s1_frame_92=s1_f80,
        s2_frame_0=s2_f0,
        s2_frame_92=s2_f80,
        s1_roi_box=s1_roi_box,
        s1_basal_box=s1_basal_box,
        s2_lattice_box=s2_lattice_box,
        s2_shell_box=s2_shell_box,
        s1_fft_d_nm=s1_d,
        s1_fft_snr=s1_snr,
        s1_fft_dk_inv_nm=s1_dk,
        s2_fft_d_nm=s2_d,
        s2_fft_snr=s2_snr,
        s1_controls=s1_ctrls,
        s2_controls=s2_ctrls,
        s2_frame80_over_frame0_ratio=float(s2_ctrls[-1].fft_snr / max(s2_f0_snr, 1e-9)),
        s2_9p2_median_over_frame0_ratio=float(np.median(s2_92_snrs) / max(s2_f0_snr, 1e-9)),
        s1_frame80_over_frame0_ratio=float(s1_ctrls[-1].fft_snr / max(s1_f0_snr, 1e-9)),
        s1_9p2_median_over_frame0_ratio=float(np.median(s1_92_snrs) / max(s1_f0_snr, 1e-9)),
        s1_line_profile=line_prof,
        staircase_df=pd.DataFrame(staircase_rows),
    )
