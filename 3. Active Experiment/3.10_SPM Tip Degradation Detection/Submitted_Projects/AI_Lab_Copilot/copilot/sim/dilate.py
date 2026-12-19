"""Tip imaging by grey dilation with one tip per scan line: surface -> noise-free contact image `ideal`.

    I(x, y) = max_{u, v} [S(x - u, y - v) + T_y(u, v)]        (conventions: `copilot.contracts`)

The surface is absent (-inf) outside the image, as in the Auburn emulator. Only + and max on float64, so
the result does not depend on the thread count. Cost: ny * nx * ky * kx additions (1024^2 with a 31^2
kernel: about a second); for Auburn's own large debris kernels `scripts/auburn_fast.py` is faster.

Self-check, from the repo root: `conda run -n microhack python -m copilot.sim.dilate`.
"""
from __future__ import annotations

import numba
import numpy as np

from copilot.contracts import TipParams, render_tip, tip_half_width_px

__all__ = ["dilate_rows", "dilate_tips"]


@numba.njit(parallel=True, cache=True)
def _dilate(padded, kernels, line_kernel, out):
    ny, nx = out.shape
    ky, kx = kernels.shape[1], kernels.shape[2]
    for y in numba.prange(ny):
        k = kernels[line_kernel[y]]
        for x in range(nx):
            best = -np.inf
            for i in range(ky):
                r = y + ky - 1 - i
                for j in range(kx):
                    v = padded[r, x + kx - 1 - j] + k[i, j]
                    if v > best:
                        best = v
            out[y, x] = best


def dilate_rows(surface, kernels, line_kernel=None) -> np.ndarray:
    """Dilate `surface` (ny, nx) by tip kernels with odd sides.

    kernels: one kernel (ky, kx), used for every line, or a stack (m, ky, kx) with `line_kernel` (ny,)
    giving the stack index of each output line's tip. Returns float64 (ny, nx).
    """
    s = np.ascontiguousarray(surface, dtype=np.float64)
    k = np.ascontiguousarray(kernels, dtype=np.float64)
    if k.ndim == 2:
        k = k[None]
    if s.ndim != 2 or s.size == 0 or not np.isfinite(s).all():
        raise ValueError("surface must be a finite, nonempty 2D array")
    if k.ndim != 3 or k.shape[1] % 2 == 0 or k.shape[2] % 2 == 0:
        raise ValueError("kernels must be (ky, kx) or (m, ky, kx) with odd sides")
    idx = np.zeros(s.shape[0], dtype=np.int64) if line_kernel is None else np.asarray(line_kernel, dtype=np.int64)
    if idx.shape != (s.shape[0],) or idx.min() < 0 or idx.max() >= k.shape[0]:
        raise ValueError("line_kernel needs one valid kernel index per line")
    hy, hx = k.shape[1] // 2, k.shape[2] // 2
    padded = np.pad(s, ((hy, hy), (hx, hx)), constant_values=-np.inf)
    out = np.empty_like(s)
    _dilate(padded, k, idx, out)
    return out


def dilate_tips(surface, tips, pixel_size_nm: float, *, half_width_px: int | None = None,
                return_kernels: bool = False):
    """Image `surface` with `tips`: one `TipParams` for the whole scan or a sequence with one per line.

    half_width_px None: wide enough for the surface's relief (`tip_half_width_px`), so the result equals
    imaging with the full tip. Each distinct tip is rendered once.
    Returns `ideal` float64 (ny, nx), or (ideal, kernels (m, k, k), line_kernel (ny,)) if return_kernels.
    """
    s = np.asarray(surface, dtype=np.float64)
    per_line = [tips] * s.shape[0] if isinstance(tips, TipParams) else list(tips)
    if len(per_line) != s.shape[0]:
        raise ValueError("tips needs one TipParams per scan line")
    distinct: dict = {}
    idx = np.array([distinct.setdefault(t, len(distinct)) for t in per_line], dtype=np.int64)
    if half_width_px is None:
        relief = float(np.ptp(s))
        half_width_px = tip_half_width_px(distinct, pixel_size_nm, relief) if relief > 0 else 0
    kernels = np.stack([render_tip(t, pixel_size_nm, half_width_px) for t in distinct])
    ideal = dilate_rows(s, kernels, idx)
    return (ideal, kernels, idx) if return_kernels else ideal


def _self_check() -> int:
    from scipy import ndimage

    rng = np.random.default_rng(0)
    s = rng.normal(0, 1, (40, 50))
    k = -rng.uniform(0, 3, (2, 7, 9))
    k[:, 3, 4] = 0
    idx = (np.arange(40) >= 17).astype(np.int64)
    out = dilate_rows(s, k, idx)
    for m in (0, 1):                                    # scipy reflects `structure`, so this is S (+) T
        ref = ndimage.grey_dilation(s, structure=k[m], mode="constant", cval=-np.inf)
        assert np.array_equal(out[idx == m], ref[idx == m]), "dilate_rows != scipy grey_dilation"
    spike = np.zeros((41, 41)); spike[20, 20] = 50.0
    tip = TipParams(lobes=())
    from copilot.contracts import Lobe
    double = TipParams(lobes=(Lobe(6, -4, 1.0, 2.0, kind="apex"),))
    img, kern, _ = dilate_tips(spike, double, 1.0, half_width_px=12, return_kernels=True)
    assert np.array_equal(img[8:33, 8:33], np.maximum(kern[0] + 50.0, 0.0)), "a spike is imaged as the kernel"
    assert img[20 - 4, 20 + 6] == 49.0 and img[20, 20] == 50.0, "lobe at (+du, +dv) draws its ghost there"
    sched = [tip] * 20 + [double] * 21
    a = dilate_tips(spike, sched, 1.0)
    nthr = numba.get_num_threads()
    numba.set_num_threads(1)
    b = dilate_tips(spike, sched, 1.0)
    numba.set_num_threads(nthr)
    assert np.array_equal(a, b), "thread count changes the result"
    assert a[15, 26] < 40 and a[20, 26] < 40 and a[24, 14] < 40, "the ghost belongs to the lines that carry the lobe"
    full = dilate_tips(spike, double, 1.0)
    assert np.array_equal(a[20:], full[20:]) and full[16, 26] == 49.0
    print("ok   dilate_rows == scipy grey_dilation per line tip; spike imaged as the kernel; ghost at (+du, +dv); "
          "per-line tips; 1 thread == all threads")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
