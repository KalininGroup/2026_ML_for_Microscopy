"""A toy microscope for offline tests. NOT physics: it only has the right shape of problem.

A fixed random texture is blurred by an amount that grows with a hidden defocus offset
and a hidden two-fold astigmatism. The best image is at knobs that cancel the hidden
values. Use it to test skills, the gate and the ledger without any simulator installed.
"""

from __future__ import annotations

import numpy as np

KNOBS = ("defocus_nm", "stig_x", "stig_y")


class MockScope:
    name = "mock"

    def __init__(self, seed: int = 0, size: int = 96, noise: float = 0.02):
        rng = np.random.default_rng(seed)
        self._rng = rng
        self._texture = rng.random((size, size))
        self._hidden = {
            "defocus_nm": float(rng.uniform(-60, 60)),
            "stig_x": float(rng.uniform(-30, 30)),
            "stig_y": float(rng.uniform(-30, 30)),
        }
        self._knobs = {k: 0.0 for k in KNOBS}
        self._noise = noise
        fy = np.fft.fftfreq(size)[:, None]
        fx = np.fft.fftfreq(size)[None, :]
        self._fx2, self._fy2 = fx**2, fy**2
        self._spectrum = np.fft.fft2(self._texture)

    def set(self, **knobs: float) -> None:
        for name, value in knobs.items():
            if name not in self._knobs:
                raise KeyError(f"MockScope has no knob {name!r}")
            self._knobs[name] = float(value)

    def state(self) -> dict[str, float]:
        return dict(self._knobs)

    def _errors(self) -> tuple[float, float, float]:
        return tuple(self._knobs[k] + self._hidden[k] for k in KNOBS)  # type: ignore[return-value]

    def acquire(self) -> np.ndarray:
        d, ex, ey = self._errors()
        k = 0.06
        sx = 0.4 + k * float(np.hypot(d + ex, ey))
        sy = 0.4 + k * float(np.hypot(d - ex, ey))
        blur = np.exp(-2 * np.pi**2 * (sx**2 * self._fx2 + sy**2 * self._fy2))
        img = np.fft.ifft2(self._spectrum * blur).real
        return img + self._rng.normal(0.0, self._noise, img.shape)

    def true_error(self) -> float:
        """Distance from perfect alignment. For scoring in tests only; skills must not call it."""
        return float(np.linalg.norm(self._errors()))
