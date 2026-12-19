"""Points where several bands meet: consensus grouping, several candidates, covariance, confidence.

Every pair of bands proposes a crossing. Bands whose centre line passes within `gate` standard deviations support it. The
best-supported point is refined by weighted least squares (weights = 1/variance of each line AT that point, not its
brightness). Its bands are then set aside, apart from the strongest shared ones, and the search is repeated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .band_detection import Band


@dataclass
class Pole:
    xy: np.ndarray                       # (right, DOWN) from the beam centre, px
    cov: np.ndarray                      # px^2
    bands: list = field(default_factory=list)
    chi2: float = float("nan")           # per degree of freedom
    confidence: float = 0.0              # 0 to 1, heuristic, see `_confidence`
    inside: bool = True
    note: str = ""

    @property
    def displacement(self) -> np.ndarray:
        """(right, up)"""
        return np.array([self.xy[0], -self.xy[1]])

    @property
    def sigma(self) -> float:
        return float(np.sqrt(np.linalg.eigvalsh(self.cov)[-1]))


def _fit(bands, p0, model_px):
    p = np.array(p0, float)
    A = np.array([[np.cos(b.theta), np.sin(b.theta)] for b in bands])
    r = np.array([b.rho for b in bands])
    for _ in range(4):
        w = 1 / (np.array([b.sigma_at(p) for b in bands]) ** 2 + model_px ** 2)
        N = (A * w[:, None]).T @ A
        p = np.linalg.solve(N, (A * w[:, None]).T @ r)
    chi = float(np.sum(w * (A @ p - r) ** 2) / max(len(bands) - 2, 1))
    return p, np.linalg.inv(N) * max(1.0, chi), chi


def _confidence(bands, sigma, chi2, rival):
    """Product of four saturating terms: number of directions, spread of directions, precision, lead over the next candidate."""
    t = np.sort([b.theta for b in bands])
    gap = np.max(np.diff(np.r_[t, t[0] + np.pi]))
    return float(np.clip((len(bands) - 2) / 3, 0, 1) * np.clip((np.pi - gap) / np.radians(80), 0, 1) * np.exp(-(sigma / 6) ** 2)
                 * np.exp(-max(chi2 - 1, 0) / 6) * np.clip(1.6 - rival, 0.2, 1))


def find_poles(bands: list[Band], shape, beam, gate: float = 2.5, model_px: float = 0.8, reach: float = 1.0, max_poles: int = 4) -> list[Pole]:
    """Candidates, best first. `reach` allows extrapolated poles up to that many image widths outside the field."""
    h, w = shape
    B, out = list(bands), []
    used = np.zeros(len(B), bool)
    for _ in range(max_poles):
        best = None
        for i in range(len(B)):
            for j in range(i):
                if used[i] and used[j]:
                    continue
                d = abs((B[i].theta - B[j].theta + np.pi / 2) % np.pi - np.pi / 2)
                if d < np.radians(12):
                    continue
                M = np.array([[np.cos(b.theta), np.sin(b.theta)] for b in (B[i], B[j])])
                p = np.linalg.solve(M, [B[i].rho, B[j].rho])
                if not (-reach * w < p[0] + beam[0] < (1 + reach) * w and -reach * h < p[1] + beam[1] < (1 + reach) * h):
                    continue
                s = np.array([np.hypot(b.sigma_at(p), model_px) for b in B])
                z = np.array([abs(b.offset(p)) for b in B]) / s
                k = np.flatnonzero((z < gate) & (s < 12))
                keep = []                                              # one band per direction
                for q in sorted(k, key=lambda q: z[q]):
                    if all(abs((B[q].theta - B[r].theta + np.pi / 2) % np.pi - np.pi / 2) > np.radians(5) for r in keep):
                        keep.append(q)
                if len(keep) < 3:
                    continue
                score = sum((0.4 if used[q] else 1.0) * min(B[q].snr, 12) ** 0.5 * (1 - (z[q] / gate) ** 2) for q in keep)
                if best is None or score > best[0]:
                    best = (score, keep, p)
        if best is None:
            break
        score, k, p = best
        p, cov, chi = _fit([B[q] for q in k], p, model_px)
        used[k] = True
        if not any(np.hypot(*(p - q.xy)) < 10 for q in out):
            x, y = p + beam
            out.append(Pole(p, cov, [B[q] for q in k], chi, score, bool(0 <= x < w and 0 <= y < h)))
    out.sort(key=lambda q: -q.confidence)
    top = [q.confidence for q in out]
    for n, q in enumerate(out):
        rival = (top[1] / top[0] if len(top) > 1 else 0.0) if n == 0 else top[0] / top[n]
        q.confidence = _confidence(q.bands, q.sigma, q.chi2, min(rival, 1.4))
        q.note = "" if q.inside else "outside the image: extrapolated"
    return out
