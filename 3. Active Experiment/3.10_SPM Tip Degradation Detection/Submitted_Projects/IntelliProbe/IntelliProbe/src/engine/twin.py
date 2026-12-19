"""Line-by-line AFM digital twin. All lengths and heights are in nm.

Scan line y is imaged with its own tip state (D-004),

    I(x, y) = max_{u, v} [S(x - u, y - v) + T_y(u, v)] + z_offset(y),

then feedback parachuting and additive confounders give the trace and retrace
channels. Arrays are indexed [row y, column x] by position for both channels;
the retrace is acquired right to left but stored left to right.

For a perpendicular diagnostic scan (D-012, scan_angle_deg=90 or
rescan_perpendicular), the physical cantilever/tip remains fixed in lab
coordinates relative to the sample S while the fast and slow scan axes rotate
by 90 degrees. Both S and each lab-frame tip kernel T_y are rotated together
into the new scan frame by np.rot90(..., k=1), mapping lab (y, x) to scan
(y', x') = (nx - 1 - x, y). Consequently, any directional tip/debris feature
along original lab +X shifts to the new slow-scan -Y' direction (never to the
new fast-scan X' direction), while parachuting, 1/f line offsets, and height
drift act along the new fast-scan X' and slow-scan Y' axes.

An image line depends on the tip state of that line only, never on a later
one. It does depend on surface rows within the tip reach on both sides, as a
real tip flank touches features ahead of the line. The surface is taken as
absent outside the field of view.

Confounder magnitudes are synthetic and are not calibrated to any instrument.
Lateral (x, y) thermal drift is not modelled; drift acts on height only.
"""

from dataclasses import dataclass, fields
from numbers import Integral, Real

import numpy as np

from .tips import TipState, _positive, half_width_px, hold_tip_state, tip_kernel

SCAN_ANGLES_DEG = (0, 90)


def _validate_scan_angle(scan_angle_deg):
    if isinstance(scan_angle_deg, bool) or not isinstance(scan_angle_deg, Real):
        raise ValueError(f"scan_angle_deg must be one of {SCAN_ANGLES_DEG}")
    if scan_angle_deg == 0:
        return 0
    if scan_angle_deg == 90:
        return 90
    raise ValueError(f"scan_angle_deg must be one of {SCAN_ANGLES_DEG}")


def _orient_for_scan(array, scan_angle_deg):
    """Map a lab-frame 2D array into the scan frame (proper +90 deg rotation)."""
    return np.rot90(array, 1) if scan_angle_deg == 90 else array


def _orient_kernel(kernel, scan_angle_deg):
    """Rotate a lab-frame tip kernel together with S into the scan frame."""
    return np.rot90(kernel, 1) if scan_angle_deg == 90 else kernel


def dilate_rows(surface, schedule, pixel_size_nm, *, half_width=None,
                scan_angle_deg=0):
    """Return the float32 dilation of surface[ny, nx] by one tip per line.

    schedule holds one TipState per scan line in the active scan frame (ny rows
    at scan_angle_deg=0, nx rows at scan_angle_deg=90). The kernel half-width
    in pixels defaults to the smallest one that is exact for the peak-to-valley
    relief of this surface; a smaller explicit half_width truncates the tip.
    """
    angle = _validate_scan_angle(scan_angle_deg)
    surface = np.asarray(surface, dtype=np.float64)
    if surface.ndim != 2 or surface.size == 0 or not np.isfinite(surface).all():
        raise ValueError("surface must be a finite, nonempty 2D array")
    scan_surface = _orient_for_scan(surface, angle)
    ny, nx = scan_surface.shape
    if len(schedule) != ny:
        raise ValueError("schedule needs one tip state per scan line")
    relief = float(np.ptp(scan_surface))
    if half_width is None:
        half_width = half_width_px(schedule, pixel_size_nm, relief) if relief else 0
    elif (not isinstance(half_width, Integral) or isinstance(half_width, bool)
          or half_width < 0):
        raise ValueError("half_width must be a nonnegative integer")
    h = int(half_width)
    padded = np.pad(scan_surface, h, constant_values=-np.inf)
    image = np.empty((ny, nx), dtype=np.float32)
    start = 0
    while start < ny:  # consecutive lines that share a tip are imaged together
        stop = start + 1
        while stop < ny and schedule[stop] == schedule[start]:
            stop += 1
        kernel = _orient_kernel(
            tip_kernel(schedule[start], pixel_size_nm, h).astype(np.float64),
            angle,
        )
        best = np.full((stop - start, nx), -np.inf)
        shifted = np.empty_like(best)
        # Tip points lower than the relief can never be the contact point.
        for i, j in np.argwhere(kernel >= -relief):
            rows = slice(start + 2 * h - i, stop + 2 * h - i)  # surface row y - v
            np.add(padded[rows, 2 * h - j:2 * h - j + nx], kernel[i, j], out=shifted)
            np.maximum(best, shifted, out=best)
        image[start:stop] = best
        start = stop
    return image


@dataclass(frozen=True)
class Confounders:
    """Imaging confounders of one scan. Zero switches a term off.

    Time runs in line periods: line y is traced during [y, y + 0.5) and
    retraced during [y + 0.5, y + 1). Height drift is drift_nm_per_line * t +
    drift_settle_nm * (1 - exp(-t / drift_settle_lines)). Tilt and bow are the
    height at the image edge relative to the centre, linear and quadratic in
    position. line_noise_nm is the rms of one offset per trace or retrace
    line, with a 1/f power spectrum over time. sensor_noise_nm is the rms of
    independent Gaussian noise per pixel. parachute_nm_per_px is the largest
    height drop the feedback follows per pixel at the 2 Hz reference rate, so
    steep descents leave a tail behind them.
    """

    drift_nm_per_line: float = 0.002
    drift_settle_nm: float = 1.0
    drift_settle_lines: float = 100.0
    tilt_x_nm: float = 0.5
    tilt_y_nm: float = 0.5
    bow_x_nm: float = 1.0
    bow_y_nm: float = 0.3
    line_noise_nm: float = 0.1
    sensor_noise_nm: float = 0.05
    parachute_nm_per_px: float = 3.0

    def __post_init__(self):
        values = [getattr(self, f.name) for f in fields(self)]
        if not np.isfinite(values).all():
            raise ValueError("confounder values must be finite")
        if (min(self.line_noise_nm, self.sensor_noise_nm, self.parachute_nm_per_px) < 0
                or self.drift_settle_lines <= 0):
            raise ValueError("noise and parachute values must not be negative, "
                             "and drift_settle_lines must be positive")


NO_CONFOUNDERS = Confounders(0, 0, 1, 0, 0, 0, 0, 0, 0, 0)


def sample_confounders(seed):
    """Draw seeded confounders from synthetic default ranges."""
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.Generator(np.random.PCG64([int(seed), 6]))
    ranges = ((-0.005, 0.005), (-3, 3), (30, 300), (-2, 2), (-2, 2), (-3, 3),
              (-1, 1), (0.03, 0.3), (0.02, 0.15), (2, 8))
    return Confounders(*(float(rng.uniform(*r)) for r in ranges))


def sample_line_rate_hz(seed, pixel_size_nm):
    """D-011 default rate in trace/retrace pairs per second, replayable by seed.

    Use the 1 Hz preset at pitches >= 5 nm/px and the 1.5–2.5 Hz preset
    below that. Pass line_rate_hz to simulate_scan for another acquisition.
    """
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not _positive(pixel_size_nm):
        raise ValueError("pixel_size_nm must be positive and finite")
    if pixel_size_nm >= 5:
        return 1.0
    rng = np.random.Generator(np.random.PCG64([int(seed), 7]))
    return float(rng.uniform(1.5, 2.5))


def _parachute(height, drop, retrace):
    """Limit the descent per pixel along the scan direction to `drop`."""
    out = np.array(height[:, ::-1] if retrace else height, dtype=np.float64)
    if drop:
        for x in range(1, out.shape[1]):
            np.maximum(out[:, x], out[:, x - 1] - drop, out=out[:, x])
    return out[:, ::-1] if retrace else out


def _background(c, ny, nx, retrace):
    """Height drift, tilt and bow at every pixel of one channel."""
    x = np.arange(nx)
    y = np.arange(ny)[:, None]
    time = y + 0.5 * retrace + (nx - 1 - x if retrace else x) / (2 * nx)
    drift = (c.drift_nm_per_line * time
             + c.drift_settle_nm * (1 - np.exp(-time / c.drift_settle_lines)))
    across = 2 * x / max(nx - 1, 1) - 1
    down = 2 * y / max(ny - 1, 1) - 1
    return (drift + c.tilt_x_nm * across + c.tilt_y_nm * down
            + c.bow_x_nm * across ** 2 + c.bow_y_nm * down ** 2)


def _pink(rng, count, rms):
    """Return `count` zero-mean samples with a 1/f power spectrum."""
    spectrum = np.fft.rfft(rng.standard_normal(count))
    frequency = np.arange(spectrum.size)
    frequency[0] = 1
    spectrum /= np.sqrt(frequency)
    spectrum[0] = 0
    series = np.fft.irfft(spectrum, count)
    return series * (rms / series.std())


def simulate_scan(surface, schedule, pixel_size_nm, *, seed,
                  confounders=Confounders(), line_rate_hz=None,
                  scan_angle_deg=0):
    """Scan a surface; return float32 arrays height_trace, height_retrace, ideal.

    ideal is the noise-free contact image, dilate_rows plus the z_offset_nm
    of each line. scan_angle_deg selects 0 (lab frame) or 90 (perpendicular
    scan frame, D-012) where both surface and lab-frame tip kernels rotate
    together by np.rot90(..., k=1) while parachuting, 1/f line offsets, drift,
    tilt, bow, and sensor noise act along the new scan axes. The seed fixes the
    noise and, when omitted, the line rate. Supply a positive line_rate_hz to
    fix acquisition speed independently of pitch. The feedback descent limit is
    its 2 Hz setting times 2 / line_rate_hz. Rerun with identical arguments and
    NumPy version to replay a scan.
    """
    angle = _validate_scan_angle(scan_angle_deg)
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if line_rate_hz is None:
        line_rate_hz = sample_line_rate_hz(seed, pixel_size_nm)
    if not _positive(line_rate_hz):
        raise ValueError("line_rate_hz must be positive and finite")
    c = confounders
    drop = c.parachute_nm_per_px * (2.0 / line_rate_hz)
    ideal = dilate_rows(surface, schedule, pixel_size_nm,
                        scan_angle_deg=angle).astype(np.float64)
    ideal += np.array([s.z_offset_nm for s in schedule])[:, None]
    ny, nx = ideal.shape
    rng = np.random.Generator(np.random.PCG64([int(seed), 5]))
    offsets = _pink(rng, 2 * ny, c.line_noise_nm).reshape(ny, 2)  # time-ordered
    scan = {"ideal": ideal.astype(np.float32)}
    for retrace, name in enumerate(("height_trace", "height_retrace")):
        height = (_parachute(ideal, drop, retrace)
                  + _background(c, ny, nx, retrace) + offsets[:, retrace, None]
                  + c.sensor_noise_nm * rng.standard_normal((ny, nx)))
        scan[name] = height.astype(np.float32)
    return scan


def rescan_perpendicular(surface, tip_or_schedule, pixel_size_nm, *, seed,
                         after_line=None, confounders=Confounders(),
                         line_rate_hz=None):
    """Acquire a 90-degree perpendicular diagnostic scan of the same sample S.

    tip_or_schedule may be a single TipState (held constant across all nx lines
    of the perpendicular scan) or a prior scan schedule, from which
    schedule[after_line] (or schedule[-1] when after_line is None) is held
    unchanged throughout the rescan (D-012, D-013).
    """
    arr = np.asarray(surface, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("surface must be a finite, nonempty 2D array")
    if isinstance(tip_or_schedule, TipState):
        if after_line is not None:
            raise ValueError("after_line is only valid when passing a schedule")
        state = tip_or_schedule
    else:
        if not hasattr(tip_or_schedule, "__len__") or len(tip_or_schedule) == 0:
            raise ValueError("tip_or_schedule must be a TipState or nonempty schedule")
        if after_line is None:
            state = tip_or_schedule[-1]
        else:
            if (not isinstance(after_line, Integral) or isinstance(after_line, bool)
                    or not 0 <= after_line < len(tip_or_schedule)):
                raise ValueError("after_line must index a line of the schedule")
            state = tip_or_schedule[int(after_line)]
        if not isinstance(state, TipState):
            raise TypeError("schedule entries must be TipState instances")
    held = hold_tip_state(state, arr.shape[1])
    return simulate_scan(
        surface,
        held,
        pixel_size_nm,
        seed=seed,
        confounders=confounders,
        line_rate_hz=line_rate_hz,
        scan_angle_deg=90,
    )
