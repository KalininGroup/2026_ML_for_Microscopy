"""AFM Trust Score: a 0-100 image-quality score built on trace/retrace agreement.

The tip passes over every point twice, at different times. The relief repeats;
noise that varies in time does not. Neighbouring lines give a second, independent witness.
The weights were set by hand on one simulated set and then frozen; nothing is
trained on the real scans.
"""
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

HEIGHT_NAMES = ("Z-Axis", "Topography", "Z-Axis Sensor", "Height", "Z-Controller Out")
WEIGHTS = {"agreement": 0.30, "continuity": 0.20, "resolution": 0.20, "lines": 0.15, "periodic": 0.10, "scars": 0.05}


# ---------------------------------------------------------------- reading
def load_nhf(path, channel=None):
    """Read the trace and retrace height image. Heights in nm if the file says metres; pixel size in nm."""
    from NSFopen.read.nhf import NHFFile

    with NHFFile(path) as f:
        seen = []
        for m in f.measurements.values():
            fwd, bwd = m.segments.get("Forward"), m.segments.get("Backward")
            if fwd is None or bwd is None:
                continue
            ny, nx = m.shape
            common = [c for c in fwd.channels if c in bwd.channels and len(fwd.channels[c]) == ny * nx]
            seen += common
            if channel:
                pick = channel if channel in common else None
            else:
                pick = next((c for c in HEIGHT_NAMES if c in common), None)
                pick = pick or next((c for c in common if fwd.channels[c].unit == "m"), None)
            if pick is None:
                continue
            ch = fwd.channels[pick]
            scale, unit = (1e9, "nm") if ch.unit == "m" else (1.0, ch.unit)
            sx, sy = m.size                                             # (x, y) in metres
            return {"name": Path(path).stem, "channel": pick, "channels": common, "unit": unit,
                    "size_nm": (sx * 1e9, sy * 1e9), "pixel_nm": sx * 1e9 / nx, "pixel_y_nm": sy * 1e9 / ny,
                    "shape": (ny, nx), "settings": _settings(m.attrs) | _settings(fwd.attrs),
                    "forward": ch.read().reshape(ny, nx) * scale,
                    "backward": bwd.channels[pick].read().reshape(ny, nx) * scale}
    raise ValueError(f"{Path(path).name}: no height image with forward and backward passes. Channels seen: {seen}")


def _settings(attrs):
    """Acquisition settings stored in the file (speed, gains, set point, time, probe), as plain values."""
    wanted = re.compile(r"time|date|rate|speed|gain|set.?point|amplitude|mode|probe|cantilever|tip", re.I)
    out = {}
    for k, v in attrs.items():
        if wanted.search(k) and not isinstance(v, (bytes, dict)) and np.ndim(v) == 0 and len(str(v)) < 60:
            out[k] = v.item() if hasattr(v, "item") else v
    return out


# ---------------------------------------------------------------- preparation
def level(z):
    """Remove the mean and the slope of every scan line."""
    x = np.linspace(-1, 1, z.shape[1])
    z = z - z.mean(axis=1, keepdims=True)
    return z - ((z @ x) / (x @ x))[:, None] * x


def plane_level(z):
    """Remove one plane, as an operator would: jumps between lines stay visible."""
    y, x = np.mgrid[-1:1:z.shape[0] * 1j, -1:1:z.shape[1] * 1j]
    z = z - z.mean()
    return z - (z * x).sum() / (x * x).sum() * x - (z * y).sum() / (y * y).sum() * y


def _prepare(f, b):
    """Keep the lines that are complete in both passes."""
    f, b = np.asarray(f, float), np.asarray(b, float)
    if f.shape != b.shape:
        raise ValueError(f"forward {f.shape} and backward {b.shape} differ in shape")
    ok = np.isfinite(f).all(axis=1) & np.isfinite(b).all(axis=1)
    if ok.sum() < 32:
        raise ValueError("fewer than 32 complete scan lines")
    return f[ok], b[ok], float(1 - ok.mean())


def _xcorr(f, b):
    n = f.shape[1]
    s = (np.fft.rfft(f, axis=1) * np.conj(np.fft.rfft(b, axis=1))).sum(axis=0)
    c = np.fft.irfft(s, n) / np.sqrt((f ** 2).sum() * (b ** 2).sum() + 1e-300)
    k = max(2, n // 20)
    lags = np.arange(-k, k + 1)
    return lags, c[lags % n]


def align(f, b):
    """Undo mirroring (if the file stores the retrace reversed) and the trace/retrace lag."""
    lf, lb = level(f), level(b)
    mirrored = _xcorr(lf, lb[:, ::-1])[1].max() > _xcorr(lf, lb)[1].max() + 0.1
    if mirrored:
        b, lb = b[:, ::-1], lb[:, ::-1]
    lags, c = _xcorr(lf, lb)
    i = int(np.argmax(c))
    lag = float(lags[i])
    if 0 < i < len(c) - 1:
        d = c[i - 1] - 2 * c[i] + c[i + 1]
        if d < 0:
            lag += 0.5 * (c[i - 1] - c[i + 1]) / d
    n = f.shape[1]
    ramp = np.exp(-2j * np.pi * np.fft.rfftfreq(n) * lag)
    lb = np.fft.irfft(np.fft.rfft(lb, axis=1) * ramp, n, axis=1)
    e = int(np.ceil(abs(lag))) + 2
    return level(lf[:, e:-e]), level(lb[:, e:-e]), lag, bool(mirrored)


# ---------------------------------------------------------------- measurements
def ring_correlation(f, b):
    """Fourier ring correlation between the passes. 0.5 means signal = noise in each pass."""
    w = np.outer(np.hanning(f.shape[0]), np.hanning(f.shape[1]))
    F, B = np.fft.fft2(f * w), np.fft.fft2(b * w)
    r = np.hypot(np.fft.fftfreq(f.shape[0])[:, None], np.fft.fftfreq(f.shape[1])[None])
    nb = min(f.shape) // 4
    k = np.minimum((r / 0.5 * nb).astype(int), nb).ravel()
    add = lambda v: np.bincount(k, v.ravel(), nb + 1)[:nb]
    frc = add((F * np.conj(B)).real) / np.sqrt(add(abs(F) ** 2) * add(abs(B) ** 2) + 1e-300)
    return (np.arange(nb) + 0.5) / nb * 0.5, np.convolve(np.pad(frc, 1, mode="edge"), np.ones(3) / 3, "valid")


def _scar_fraction(z, min_run=12, k=4.0):
    """Share of pixels in streaks that stand out from both neighbouring lines."""
    up, dn = z[1:-1] - z[:-2], z[1:-1] - z[2:]
    d = z[1:] - z[:-1]
    s = 1.4826 * np.median(abs(d - np.median(d))) + 1e-300
    total = 0
    for sign in (1, -1):
        hit = (sign * up > k * s) & (sign * dn > k * s)
        p = np.pad(hit.astype(np.int8), ((0, 0), (1, 1)))
        step = np.diff(p, axis=1)
        runs = np.nonzero(step == -1)[1] - np.nonzero(step == 1)[1]
        total += runs[runs >= min_run].sum()
    return float(total / z.size)


def _periodic_share(z):
    """Share of the variance held by narrow spectral peaks along the fast axis (mains hum, vibration)."""
    p = (abs(np.fft.rfft(z * np.hanning(z.shape[1]), axis=1)) ** 2).mean(axis=0)
    base = median_filter(p, size=15, mode="nearest")
    peak = (p > 4 * base) & (np.arange(len(p)) >= 6)
    return float((p - base)[peak].sum() / (p.sum() + 1e-300))


def _corr_lengths(f, b):
    """Half-decay lengths (px) of the noise-free correlation, along and across the scan lines."""
    c = np.fft.ifft2(np.fft.fft2(f) * np.conj(np.fft.fft2(b))).real
    if c[0, 0] <= 0:
        return np.nan, np.nan

    def half(v):
        below = np.nonzero(v < 0.5 * v[0])[0]
        if not len(below):
            return float(len(v))
        i = below[0]
        return float(i - 1 + (v[i - 1] - 0.5 * v[0]) / (v[i - 1] - v[i]))

    return half(c[0, :c.shape[1] // 2]), half(c[:c.shape[0] // 2, 0])


def score(forward, backward):
    """Score one scan. Returns the score, its six parts, physical measurements and plain-language flags."""
    f0, b0, missing = _prepare(forward, backward)
    f, b, lag, mirrored = align(f0, b0)
    cov, vf, vb = (f * b).mean(), (f ** 2).mean(), (b ** 2).mean()
    agree = float(cov / np.sqrt(vf * vb + 1e-300))
    signal, noise = float(np.sqrt(max(cov, 0))), float(np.sqrt(((f - b) ** 2).mean() / 2))

    freq, frc = ring_correlation(f, b)
    good = frc >= 0.5
    if good[:4].any():
        start = int(np.argmax(good))
        bad = np.nonzero(~good[start:])[0]
        cut = freq[start + bad[0]] if len(bad) else 0.5
        res = float(1 / cut)
    else:
        res = np.inf

    med = np.median(f0, axis=1)
    jumps = np.diff(med) - np.median(np.diff(med))
    jitter = float(np.sqrt((jumps ** 2).mean() / 2))
    scars = max(_scar_fraction(f), _scar_fraction(b))
    lx, ly = _corr_lengths(f, b)
    iso = float(min(lx, ly) / max(lx, ly)) if np.isfinite(lx) and max(lx, ly) > 0 else 0.0

    periodic = max(_periodic_share(f), _periodic_share(b))
    cont = float(np.mean([np.corrcoef(z[:-1].ravel(), z[1:].ravel())[0, 1] for z in (f, b)]))

    parts = {
        "agreement": np.clip(agree, 0, 1),
        "continuity": np.clip(cont, 0, 1),
        "resolution": np.clip(np.log2(64 / res) / 4, 0, 1) if np.isfinite(res) else 0.0,
        "lines": signal ** 2 / (signal ** 2 + jitter ** 2 + 1e-300),
        "scars": np.exp(-scars / 0.02),
        "periodic": 1 - np.clip(periodic, 0, 1),
    }
    parts = {k: float(v) for k, v in parts.items()}
    total = 100 * float(np.prod([max(parts[k], 1e-3) ** w for k, w in WEIGHTS.items()])) * (1 - missing)

    flags = []
    if agree < 0.5:
        flags.append("the two passes disagree (noise, streaks or smearing)")
    if not np.isfinite(res) or res > 16:
        flags.append("fine detail is not resolved (noise, speed or blunt tip)")
    if parts["lines"] < 0.5:
        flags.append("height jumps between lines")
    if parts["scars"] < 0.6:
        flags.append("streaks / scars")
    if periodic > 0.1:
        flags.append("regular ripple: electrical hum, vibration or a truly periodic sample")
    if iso < 0.25 and agree >= 0.3:
        flags.append("strongly directional texture (real steps or a scan artefact)")
    if missing > 0:
        flags.append(f"{missing:.0%} of lines incomplete")
    return {"score": total, "parts": parts, "flags": flags or ["no problem detected"],
            "agreement": agree, "signal_rms": signal, "noise_rms": noise,
            "raw_rms": float(np.sqrt((vf + vb) / 2)), "resolution_px": res, "line_jitter": jitter,
            "scar_fraction": scars, "periodic_share": periodic, "continuity": cont,
            "isotropy": iso, "corr_along_px": lx, "corr_across_px": ly, "lag_px": lag, "mirrored": mirrored, "missing": missing,
            "frc": (freq, frc), "images": (f, b), "plane": plane_level(f0)}


def row(name, r):
    """Flat record for a table."""
    keep = ("score", "agreement", "signal_rms", "noise_rms", "raw_rms", "resolution_px", "line_jitter",
            "scar_fraction", "periodic_share", "continuity", "isotropy",
            "corr_along_px", "corr_across_px", "lag_px")
    return {"name": name, **{k: r[k] for k in keep}, "flags": "; ".join(r["flags"])}


def tip_check(r, ref, limit=0.10):
    """Compare a scan with a reference scan of the same sample, size and settings.

    A blunt tip widens the repeatable grains in both directions. A slow feedback widens them mostly along
    the scan line. Noise and line jumps change neither. The score itself cannot tell, because both passes
    carry the same tip shape.
    """
    along = r["corr_along_px"] / ref["corr_along_px"] - 1
    across = r["corr_across_px"] / ref["corr_across_px"] - 1
    if max(along, across) < limit:
        verdict = "no widening"
    elif along > 1.6 * max(across, 0):
        verdict = "feedback too slow"
    else:
        verdict = "tip may be blunter"
    return {"verdict": verdict, "along": along, "across": across,
            "repeatable_rms": r["signal_rms"] / ref["signal_rms"] - 1}


def picture(r, title="", path=None):
    """Trace | retrace | difference, on one colour scale."""
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    f, b = r["images"]
    v = np.percentile(abs(np.concatenate([f.ravel(), b.ravel()])), 99.5) + 1e-12
    fig = Figure(figsize=(12, 4.3), dpi=100, layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    for ax, z, t in zip(axes, (f, b, f - b), ("Trace", "Retrace", "Trace - retrace")):
        im = ax.imshow(z, cmap="gray", vmin=-v, vmax=v, origin="lower", aspect="auto", interpolation="nearest")
        ax.set_title(t); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.8)
    if title:
        fig.suptitle(title)
    if path:
        fig.savefig(path)
    return fig


def picture_for_claude(r):
    """Six panels without any number from the score: jumps stay visible in the first one, grain shape in the last two."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    f, b = r["images"]
    h, w = f.shape[0] // 4, f.shape[1] // 4
    v = np.percentile(abs(np.concatenate([f.ravel(), b.ravel()])), 99.5) + 1e-12
    raw = r["plane"]
    panels = [("A. Trace as acquired (one plane removed)", raw, np.percentile(abs(raw), 99.5) + 1e-12),
              ("B. Trace, each line levelled", f, v), ("C. Retrace, each line levelled", b, v),
              ("D. Trace - retrace (same scale as B, C)", f - b, v),
              ("E. Zoom on B, central quarter", f[h:-h, w:-w][h // 2:-(h // 2), w // 2:-(w // 2)], v),
              ("F. Zoom on C, same place", b[h:-h, w:-w][h // 2:-(h // 2), w // 2:-(w // 2)], v)]
    fig = Figure(figsize=(14, 9.6), dpi=100, layout="constrained")
    FigureCanvasAgg(fig)
    for ax, (t, z, s) in zip(fig.subplots(2, 3).ravel(), panels):
        ax.imshow(z, cmap="gray", vmin=-s, vmax=s, origin="lower", aspect="auto", interpolation="nearest")
        ax.set_title(t, fontsize=13); ax.set_xticks([]); ax.set_yticks([])
    return fig
