"""Causal per-line measurements of a scan (work package A1): one feature vector per scan line.

    from copilot.features.lines import FEATURES, LineMeasurer, measure_scan
    m = LineMeasurer(n_px=1024, pixel_size_nm=1.0)
    f = m.step(row_trace, row_retrace)            # float64 (len(FEATURES),), uses only lines seen so far
    F = measure_scan(trace, retrace, 1.0)         # (n_lines, len(FEATURES)), the same loop over step

    conda run -n microhack --no-capture-output python -m copilot.features.lines   # self-check + plots

Per line, z = min(trace, retrace + off) with off = median(trace - retrace) and
sigma = 1.4826 * MAD(trace - retrace) / sqrt(2) (the organisers' `combine_channels`; removes parachute tails).
Features (FEATURES, fixed order):
  sigma        noise estimate above
  para         mean of max(|trace - retrace - off| - 4*sqrt(2)*sigma, 0): forward/backward residual
  relief       99th minus 1st percentile of z
  up, down     mean positive / negative excess of the line-to-line change over 3*sqrt(2)*sigma
  n_tops       local maxima over +-3 nm that stand out by max(5*sigma, 0.25 nm) against both points 5 nm away
  drop2_h      third largest two-sided drop min(z[i]-z[i-h], z[i]-z[i+h]), h in LAGS px (sharpest top)
  drop1_h      third largest |z[i+h] - z[i]| (steepest edge)
  ghost, ghost_rho, ghost_du_nm, ghost_dv_nm
               gradient correlation of the line with itself and earlier lines over a lag grid (5..40 nm);
               ghost = max over lags of (short-term minus long-term correlation), ghost_rho the short-term
               correlation there, du/dv that lag (px along the line, lines back) in nm. Zero until line m.
  rise2_h      third largest two-sided rise min(z[i-h]-z[i], z[i+h]-z[i]) (sharpest valley). A blunt or doubled
               tip rounds tops but leaves the kinks at the feet of objects sharp; a soft object is soft at both.
               Appended last so the indices of the older measurements stay.

Deterministic and causal: state is a few numpy arrays owned by the LineMeasurer; a fresh object per scan.
Kernels are numba, single-threaded (detectors run in a process pool).
"""
from __future__ import annotations

import math
from pathlib import Path

import numba
import numpy as np

REPO = Path(__file__).resolve().parents[2]
LAGS = (1, 2, 4, 8, 16, 32)  # px
FEATURES: tuple[str, ...] = (
    "sigma", "para", "relief", "up", "down", "n_tops",
    *(f"drop2_{h}" for h in LAGS), *(f"drop1_{h}" for h in LAGS),
    "ghost", "ghost_rho", "ghost_du_nm", "ghost_dv_nm",
    *(f"rise2_{h}" for h in LAGS))
_LAGS = np.array(LAGS, np.int64)
_SQRT2 = math.sqrt(2.0)
TAU_SHORT, TAU_LONG = 16.0, 200.0  # lines, time constants of the two ghost accumulations


@numba.njit(cache=True)
def _third_largest(a: float, b: float, c: float, count: int) -> float:
    """Third of the running top three (a >= b >= c), 0 if fewer than three values were seen."""
    return c if count >= 3 else 0.0


@numba.njit(cache=True)
def _basic(t: np.ndarray, r: np.ndarray, z_prev: np.ndarray, first: bool, w: int, W: int,
           lags: np.ndarray, z: np.ndarray, out: np.ndarray) -> None:
    """Fill z (combined line) and out[0 : 6 + 2 * len(lags)] (everything except the ghost features)."""
    n = t.size
    diff = t - r
    off = np.median(diff)
    sigma = 1.4826 * np.median(np.abs(diff - off)) / _SQRT2
    thr = 4.0 * _SQRT2 * sigma
    para = 0.0
    for i in range(n):
        e = abs(diff[i] - off) - thr
        if e > 0.0:
            para += e
        z[i] = min(t[i], r[i] + off)
    out[0] = sigma
    out[1] = para / n
    srt = np.sort(z)
    out[2] = srt[int(round(0.99 * (n - 1)))] - srt[int(0.01 * (n - 1))]

    up = 0.0
    down = 0.0
    if not first:
        d = z - z_prev
        med = np.median(d)
        thr = 3.0 * _SQRT2 * sigma
        for i in range(n):
            e = d[i] - med
            if e > thr:
                up += e - thr
            elif -e > thr:
                down += -e - thr
    out[3] = up / n
    out[4] = down / n

    prom = max(5.0 * sigma, 0.25)
    tops = 0
    for i in range(W, n - W):
        if min(z[i] - z[i - W], z[i] - z[i + W]) > prom:
            is_max = True
            for j in range(max(0, i - w), min(n, i + w + 1)):
                if z[j] > z[i]:
                    is_max = False
                    break
            if is_max:
                tops += 1
    out[5] = tops

    nl = lags.size
    for k in range(nl):
        h = lags[k]
        a = b = c = -np.inf  # two-sided drop at tops
        count = 0
        for i in range(h, n - h):
            v = min(z[i] - z[i - h], z[i] - z[i + h])
            count += 1
            if v > c:
                if v > a:
                    c = b
                    b = a
                    a = v
                elif v > b:
                    c = b
                    b = v
                else:
                    c = v
        out[6 + k] = _third_largest(a, b, c, count)
        a = b = c = -np.inf  # one-sided step
        count = 0
        for i in range(0, n - h):
            v = abs(z[i + h] - z[i])
            count += 1
            if v > c:
                if v > a:
                    c = b
                    b = a
                    a = v
                elif v > b:
                    c = b
                    b = v
                else:
                    c = v
        out[6 + nl + k] = _third_largest(a, b, c, count)


@numba.njit(cache=True)
def _rise(z: np.ndarray, lags: np.ndarray, out: np.ndarray) -> None:
    """out[k] = third largest two-sided rise of z at lag lags[k] (the mirror of drop2)."""
    n = z.size
    for k in range(lags.size):
        h = lags[k]
        a = b = c = -np.inf
        count = 0
        for i in range(h, n - h):
            v = min(z[i - h] - z[i], z[i + h] - z[i])
            count += 1
            if v > c:
                if v > a:
                    c = b
                    b = a
                    a = v
                elif v > b:
                    c = b
                    b = v
                else:
                    c = v
        out[k] = _third_largest(a, b, c, count)


@numba.njit(cache=True, fastmath=True)
def _dots(ring: np.ndarray, y: int, du: np.ndarray, dv: np.ndarray, num: np.ndarray) -> None:
    """num[k] = sum_x g_y[x] * g_{y-dv[k]}[x - du[k]] over the valid overlap (the cost centre)."""
    rows, ng = ring.shape
    cur = ring[y % rows]
    for k in range(du.size):
        s = 0.0
        if dv[k] <= y:
            prev = ring[(y - dv[k]) % rows]
            u = du[k]
            for x in range(max(0, u), min(ng, ng + u)):
                s += cur[x] * prev[x - u]
        num[k] = s


@numba.njit(cache=True)
def _ghost(z: np.ndarray, y: int, m: int, pixel: float, ring: np.ndarray, energy: np.ndarray,
           du: np.ndarray, dv: np.ndarray, acc: np.ndarray, num: np.ndarray,
           keep_s: float, keep_l: float, out: np.ndarray) -> None:
    """Push the gradient of line y into the ring, update the lag accumulations, fill the 4 ghost features.

    acc rows: num short, den short, num long, den long (exponentially weighted sums per lag).
    """
    out[:] = 0.0
    rows, ng = ring.shape
    if ng == 0:
        return
    slot = y % rows
    g = ring[slot]
    mean = 0.0
    for i in range(ng):
        g[i] = z[i + 2] - z[i]
        mean += g[i]
    mean /= ng
    e = 0.0
    for i in range(ng):
        g[i] -= mean
        e += g[i] * g[i]
    energy[slot] = e
    _dots(ring, y, du, dv, num)
    best = -np.inf
    best_k = -1
    best_rho = 0.0
    for k in range(du.size):
        if dv[k] > y:
            continue
        den = math.sqrt(e * energy[(y - dv[k]) % rows])
        acc[0, k] = acc[0, k] * keep_s + num[k]
        acc[1, k] = acc[1, k] * keep_s + den
        acc[2, k] = acc[2, k] * keep_l + num[k]
        acc[3, k] = acc[3, k] * keep_l + den
        rho_s = acc[0, k] / (acc[1, k] + 1e-12)
        rho_l = acc[2, k] / (acc[3, k] + 1e-12)
        if rho_s - rho_l > best:
            best = rho_s - rho_l
            best_k = k
            best_rho = rho_s
    if y >= m and best_k >= 0:
        out[0] = best
        out[1] = best_rho
        out[2] = du[best_k] * pixel
        out[3] = dv[best_k] * pixel


@numba.njit(cache=True)
def _line(t: np.ndarray, r: np.ndarray, y: int, m: int, w: int, W: int, pixel: float, lags: np.ndarray,
          z: np.ndarray, z_prev: np.ndarray, ring: np.ndarray, energy: np.ndarray, du: np.ndarray,
          dv: np.ndarray, acc: np.ndarray, num: np.ndarray, keep_s: float, keep_l: float) -> np.ndarray:
    """All features of line y; updates the state arrays in place."""
    n_basic = 6 + 2 * lags.size
    out = np.zeros(n_basic + 4 + lags.size)
    if t.size == 0:
        return out
    _basic(t, r, z_prev, y == 0, w, W, lags, z, out)
    _ghost(z, y, m, pixel, ring, energy, du, dv, acc, num, keep_s, keep_l, out[n_basic:n_basic + 4])
    _rise(z, lags, out[n_basic + 4:])
    z_prev[:] = z
    return out


class LineMeasurer:
    """Streaming per-line features of one scan. Make a fresh object for every scan."""

    def __init__(self, n_px: int, pixel_size_nm: float) -> None:
        px = float(pixel_size_nm)
        self.n_px = int(n_px)
        self.pixel = px
        self.w = max(1, int(round(3.0 / px)))   # half window of a top
        self.W = max(1, int(round(5.0 / px)))   # reach of the prominence test
        self.m = int(round(40.0 / px))          # largest ghost lag, px and lines
        step = max(1, int(round(2.0 / px)))
        lags = [(u, v) for v in range(0, self.m + 1, step) for u in range(-self.m, self.m + 1, step)
                if (v > 0 or u > 0) and 5.0 <= px * math.hypot(u, v) <= 40.0]
        self._du = np.array([u for u, _ in lags], np.int64)
        self._dv = np.array([v for _, v in lags], np.int64)
        self._acc = np.zeros((4, len(lags)))
        self._num = np.zeros(len(lags))
        self._ring = np.zeros((self.m + 1, max(self.n_px - 2, 0)))  # gradient rows of the last m+1 lines
        self._energy = np.zeros(self.m + 1)
        self._z = np.zeros(self.n_px)
        self._z_prev = np.zeros(self.n_px)
        self._keep_s = math.exp(-1.0 / TAU_SHORT)
        self._keep_l = math.exp(-1.0 / TAU_LONG)
        self._y = 0

    def step(self, row_trace: np.ndarray, row_retrace: np.ndarray) -> np.ndarray:
        """Features of the next line (float64, len(FEATURES)). Inputs are copied, never modified."""
        t = np.array(row_trace, dtype=np.float64).ravel()
        r = np.array(row_retrace, dtype=np.float64).ravel()
        if t.size != self.n_px or r.size != self.n_px:
            raise ValueError(f"expected rows of {self.n_px} px")
        out = _line(t, r, self._y, self.m, self.w, self.W, self.pixel, _LAGS, self._z, self._z_prev,
                    self._ring, self._energy, self._du, self._dv, self._acc, self._num,
                    self._keep_s, self._keep_l)
        self._y += 1
        return out


def measure_scan(trace: np.ndarray, retrace: np.ndarray, pixel_size_nm: float) -> np.ndarray:
    """Features of a whole scan, (n_lines, len(FEATURES)): a plain loop over LineMeasurer.step."""
    measurer = LineMeasurer(trace.shape[1], pixel_size_nm)
    out = np.empty((trace.shape[0], len(FEATURES)))
    for y in range(trace.shape[0]):
        out[y] = measurer.step(trace[y], retrace[y])
    return out


def _plot(trace: np.ndarray, feats: np.ndarray, lab: dict, path: Path) -> None:
    """Image on top (line number horizontal), feature panels below, onset marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {name: feats[:, i] for i, name in enumerate(FEATURES)}
    lines = np.arange(feats.shape[0])
    panels = [  # title, names, log y
        ("sigma, para [nm]", ("sigma", "para"), True),
        ("relief [nm]", ("relief",), False),
        ("up, down [nm]", ("up", "down"), True),
        ("n_tops", ("n_tops",), False),
        ("drop2_h [nm]", tuple(f"drop2_{h}" for h in LAGS), True),
        ("drop1_h [nm]", tuple(f"drop1_{h}" for h in LAGS), True),
        ("ghost, ghost_rho", ("ghost", "ghost_rho"), False),
        ("ghost lag [nm]", ("ghost_du_nm", "ghost_dv_nm"), False),
    ]
    fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(11, 19), sharex=True,
                             gridspec_kw={"height_ratios": [4] + [1] * len(panels)})
    flat = trace - np.median(trace, axis=1, keepdims=True)
    lo, hi = np.percentile(flat, [1, 99])
    axes[0].imshow(flat.T, aspect="auto", cmap="afmhot", vmin=lo, vmax=hi, origin="lower",
                   extent=(-0.5, trace.shape[0] - 0.5, 0, trace.shape[1]))
    axes[0].set_ylabel("px along the line")
    axes[0].set_title(f"{lab['scan_id']}: class {lab['degradation_class']}, {lab['sample_category']}, "
                      f"{lab['pixel_size_nm']} nm/px, onset {lab['onset_line']} "
                      f"(trace, line medians removed; slow axis horizontal)")
    for ax, (title, names, log) in zip(axes[1:], panels):
        for name in names:
            values = col[name]
            ax.plot(lines, np.where(values > 0, values, np.nan) if log else values, lw=0.7,
                    label=name.replace("drop2_", "h=").replace("drop1_", "h="))
        if log:
            ax.set_yscale("log")
        ax.set_ylabel(title, fontsize=8)
        ax.legend(fontsize=6, ncol=6, loc="upper left")
        ax.grid(alpha=0.3)
    if lab["degradation_class"]:
        for ax in axes:
            ax.axvline(lab["onset_line"], color="tab:cyan" if ax is axes[0] else "k", lw=1, ls="--")
    axes[-1].set_xlabel("line number")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _self_check() -> None:
    import time

    from copilot.official.datasets import generate, label

    nf = len(FEATURES)
    out_dir = REPO / "results" / "track_a"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. real scans: finite, right shape; one plot per class
    scans = {}
    for i in range(6):
        lab = label("tune", i)
        scan = generate(lab)
        feats = measure_scan(scan["height_trace"], scan["height_retrace"], lab["pixel_size_nm"])
        assert feats.shape == (1024, nf) and np.isfinite(feats).all(), f"tune {i}: bad output"
        scans[i] = (lab, scan["height_trace"], scan["height_retrace"], feats)
        if i < 5:
            _plot(scan["height_trace"], feats, lab, out_dir / f"a1_features_class{lab['degradation_class']}.png")
    print(f"tune 0..5: finite, shape (1024, {nf}); plots in {out_dir}", flush=True)

    # 2. speed (the calls above were the warm-up)
    times = {}
    for i in (3, 5):
        lab, trace, retrace, _ = scans[i]
        start = time.perf_counter()
        measure_scan(trace, retrace, lab["pixel_size_nm"])
        times[lab["pixel_size_nm"]] = time.perf_counter() - start
    print(f"measure_scan: {times[1.0]:.3f} s at 1 nm/px, {times[5.0]:.3f} s at 5 nm/px", flush=True)
    assert times[1.0] < 1.0, f"too slow: {times[1.0]:.3f} s per 1 nm/px scan"

    # 3. stream equals batch; causality; read-only rows
    lab, trace, retrace, feats = scans[3]
    trace_ro, retrace_ro = trace.copy(), retrace.copy()
    trace_ro.setflags(write=False)
    retrace_ro.setflags(write=False)
    measurer = LineMeasurer(1024, lab["pixel_size_nm"])
    stream = np.array([measurer.step(trace_ro[y], retrace_ro[y]) for y in range(1024)])
    assert np.array_equal(stream, feats), "stream differs from batch"
    rng = np.random.default_rng(0)
    t2, r2 = trace.copy(), retrace.copy()
    t2[500:] = rng.normal(0, 50, t2[500:].shape)
    r2[500:] = rng.normal(0, 50, r2[500:].shape)
    assert np.array_equal(measure_scan(t2, r2, lab["pixel_size_nm"])[:500], feats[:500]), "not causal"
    print("stream equals batch, first 500 lines independent of later lines, read-only rows work", flush=True)

    # 4. edge cases: flat lines, sigma = 0, lines shorter than a lag
    for n in (1, 2, 5, 40):
        for img in (np.zeros((60, n), np.float32), rng.normal(0, 1, (60, n)).astype(np.float32)):
            assert np.isfinite(measure_scan(img, img, 1.0)).all(), f"non-finite output for {n} px lines"
    print("flat, noise-free and short lines give finite output", flush=True)

    # 5. ghost: random bumps, from line 400 the image is max(I, I shifted by 12 px and 6 lines)
    ny, nx, du, dv = 600, 1024, 12, 6
    yy, xx = np.mgrid[0:ny, 0:nx]
    img = np.zeros((ny, nx))
    for _ in range(500):
        cy, cx, s, h = rng.uniform(0, ny), rng.uniform(0, nx), rng.uniform(3, 6), rng.uniform(3, 10)
        img = np.maximum(img, h * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s)))
    ghosted = img.copy()
    ghosted[400:, du:] = np.maximum(img[400:, du:], img[400 - dv:ny - dv, :nx - du])
    trace_g = (ghosted + rng.normal(0, 0.05, img.shape)).astype(np.float32)
    retrace_g = (ghosted + rng.normal(0, 0.05, img.shape)).astype(np.float32)
    fg = measure_scan(trace_g, retrace_g, 1.0)
    ghost = fg[:, FEATURES.index("ghost")]
    before, after = float(ghost[100:380].mean()), float(ghost[420:].mean())
    lag_u = float(np.median(fg[420:, FEATURES.index("ghost_du_nm")]))
    lag_v = float(np.median(fg[420:, FEATURES.index("ghost_dv_nm")]))
    print(f"ghost check: mean ghost {before:.3f} before line 380, {after:.3f} after 420; "
          f"median lag after 420 = ({lag_u:g}, {lag_v:g}) nm, true ({du}, {dv})", flush=True)
    assert after > 2.0 * before and after - before > 0.1, "ghost does not rise at the double-tip onset"
    assert abs(lag_u - du) <= 2.0 and abs(lag_v - dv) <= 2.0, "ghost lag is off"
    print("all checks passed")


if __name__ == "__main__":
    _self_check()
