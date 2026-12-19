"""Read a series and line its frames up with the stage log."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter


@dataclass
class Series:
    case: str
    specimen: str
    frames: np.ndarray      # each frame divided by its mean
    stage_px: np.ndarray    # logged stage position, pixels, relative to the first frame
    pixel_nm: float
    noise: float            # variance of the counting noise in a normalised frame


def read_cases(data: Path, table: str = "cases.csv") -> list[dict]:
    with open(data / table) as f:
        return list(csv.DictReader(f))


def read_labels(data: Path) -> dict[str, str]:
    with open(data / "dev_labels.csv") as f:
        return {r["case"]: r["origin"] for r in csv.DictReader(f)}


def load(data: Path, case: dict, count: int = 5) -> Series:
    raw = np.load(data / case["file"])
    frames = raw["frames"][:count].astype(float)
    pixel_nm = float(case["pixel_A"]) / 10
    stage = raw["stage_nm"][:count].astype(float) / pixel_nm
    return Series(case["case"], case["specimen"], frames / frames.mean((1, 2), keepdims=True), stage - stage[0],
                  pixel_nm, 1 / frames.mean())


def move(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """The image moved by (dx, dy) pixels, sub-pixel, by a phase ramp in Fourier space."""
    ky, kx = np.meshgrid(np.fft.fftfreq(image.shape[0]), np.fft.fftfreq(image.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(image) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def margin(shift: np.ndarray, reach: int) -> int:
    """Border to leave out so that both frames show the same specimen."""
    return int(np.ceil(np.abs(shift).max())) + reach + 1


def correlation_map(a: np.ndarray, b: np.ndarray, shift: np.ndarray, reach: int) -> np.ndarray:
    """Normalised correlation of b with a after the logged move, for extra displacements up to reach (centre = none)."""
    m = min(margin(shift, 0), 35)
    n = a.shape[0] - 2 * m
    window = np.outer(np.hanning(n), np.hanning(n))
    cut = lambda f: (f[m:m + n, m:m + n] - f[m:m + n, m:m + n].mean()) * window
    x, y = cut(move(a, *shift)), cut(b)
    c = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(y, (256, 256)) * np.conj(np.fft.fft2(x, (256, 256)))).real)
    c = c[128 - reach:129 + reach, 128 - reach:129 + reach]
    return c / np.sqrt((x ** 2).sum() * (y ** 2).sum())


def displacement_peaks(a: np.ndarray, b: np.ndarray, shift: np.ndarray, search: int, count: int = 6):
    """Extra displacements, sub-pixel, where b matches a best: the peak nearest to the logged position, then others."""
    c = correlation_map(a, b, shift, search + 1)
    is_peak = (c >= maximum_filter(c, 3))[1:-1, 1:-1]
    peaks = []
    for r, q in zip(*(np.array(np.nonzero(is_peak)) + 1)):
        fine = lambda lo, mid, hi: 0.5 * (lo - hi) / (lo - 2 * mid + hi - 1e-12)
        dx, dy = fine(c[r, q - 1], c[r, q], c[r, q + 1]), fine(c[r - 1, q], c[r, q], c[r + 1, q])
        peaks.append((c[r, q], np.array([q + dx, r + dy]) - search - 1))
    if not peaks:
        return [np.zeros(2)]
    nearest = min(peaks, key=lambda p: np.hypot(*p[1]))
    others = sorted((p for p in peaks if p is not nearest), key=lambda p: -p[0])[:count]
    return [nearest[1]] + [p[1] for p in others]
