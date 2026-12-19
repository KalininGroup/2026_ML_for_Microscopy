"""AFM as a sensor: the two passes of the same scan."""

from dataclasses import replace

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import window
from skimage.registration import phase_cross_correlation

from find_it_measure_it.imaging import band_pass
from find_it_measure_it.core import Channel

BACKGROUND_SIGMA_PX = 20  # Gaussian removed before alignment: slow variation does not locate the shift
NM_PER_UNIT = {"µm": 1000.0, "nm": 1.0}
BAND_UM = (0.111, 1.11)  # band-pass sigma: 2.3 to 23 px on brass
EDGE_UM = 1.2  # 25 px on brass (case_relief.py, lines 120 to 122): the image edge and the pit margin


def height_nm(channel: Channel) -> np.ndarray:
    """Height channel data in nm, based on the channel unit. Any other unit is a KeyError: not height."""
    return channel.data * NM_PER_UNIT[channel.unit]


def retrace_shift(trace: np.ndarray, retrace: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(dy, dx) in px that aligns retrace to trace: ndi.shift(retrace, d) ≈ trace.
    Cross-correlation with a Hann window and without phase normalization. For a pure shift with white noise,
    with or without normalization it works; on real passes, which differ by more than a shift, normalization
    gave about 1.2 px on brass, far from the maximum r(trace, retrace) of each band."""
    valid = mask & np.isfinite(trace) & np.isfinite(retrace)

    def prepare(a: np.ndarray) -> np.ndarray:
        a = np.where(valid, a, np.median(a[valid]))
        return (a - ndi.gaussian_filter(a, BACKGROUND_SIGMA_PX)) * window("hann", a.shape)

    return phase_cross_correlation(prepare(trace), prepare(retrace), upsample_factor=20, normalization=None)[0]


def aligned_retrace(
    trace: np.ndarray,
    retrace: np.ndarray,
    m_trace: np.ndarray,
    m_retrace: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(retrace shifted over trace by retrace_shift, shifted retrace mask, (dy, dx) in px), on arrays:
    the whole image in `align_retrace` and the purchased window in replay. What enters from the edge is not data."""
    d = retrace_shift(trace, retrace, m_trace & m_retrace)
    data = ndi.shift(np.where(m_retrace, retrace, 0.0), d, order=1, mode="nearest")
    mask = ndi.shift(m_retrace.astype(float), d, order=1, mode="constant", cval=0.0) > 0.999
    return data, mask, d


def align_retrace(trace: Channel, retrace: Channel) -> tuple[Channel, np.ndarray]:
    """The retrace shifted over trace by `aligned_retrace`, and the shift (dy, dx) in px; the mask shifts together."""
    data, mask, d = aligned_retrace(trace.data, retrace.data, trace.mask, retrace.mask)
    return replace(retrace, data=data, mask=mask), d


def passes_in_band(
    trace: Channel, retrace: Channel | None, band_um: tuple[float, float] = BAND_UM
) -> tuple[np.ndarray, np.ndarray | None, tuple[float, float] | None]:
    """(trace in band, aligned retrace in band, shift (dy, dx) in px), in nm, by the package band-pass.

    The σ goes in pixels per axis; the retrace arrives via `align_retrace`, with the mask shifted. Without
    retrace, (trace, None, None).
    """
    s1, s2 = ([f / p for p in trace.px_um] for f in band_um)
    bt = band_pass(height_nm(trace), trace.mask, s1, s2)
    if retrace is None:
        return bt, None, None
    aligned, d = align_retrace(trace, retrace)
    return bt, band_pass(height_nm(aligned), aligned.mask, s1, s2), (float(d[0]), float(d[1]))


def noise_background(
    shape: tuple[int, int], px_um: tuple[float, float], pit: np.ndarray | None = None, edge_um: float = EDGE_UM
) -> tuple[np.ndarray, np.ndarray]:
    """(background, margin): the margin is the pit dilated by n = round(edge_um ÷ px_um[0]) iterations;
    the background is outside the margin and more than n px from the edge."""
    n = round(edge_um / px_um[0])
    margin = np.zeros(shape, bool) if pit is None else ndi.binary_dilation(pit, iterations=n)
    far = np.zeros(shape, bool)
    far[n : shape[0] - n, n : shape[1] - n] = True
    return far & ~margin, margin


def afm_band_noise(bt: np.ndarray, br: np.ndarray, background: np.ndarray | None = None) -> float:
    """Standard deviation of (bt − br) ÷ √2 in the background, in nm: a lower bound of the noise."""
    d = (bt - br) / np.sqrt(2)
    return float(np.std(d if background is None else d[background]))
