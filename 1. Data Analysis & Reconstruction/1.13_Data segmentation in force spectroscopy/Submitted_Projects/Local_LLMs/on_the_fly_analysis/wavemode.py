"""Read Nanosurf WaveMode NMA scans (.nhf) line by line and turn every force curve into a few numbers.

    scan = Scan("my_scan.nhf")
    for row, volts, topo in scan.lines("Forward"):      # one scan line at a time, like the microscope delivers it
        numbers = scan.measure(volts)                   # dict: adhesion, unload_slope, ... one value per pixel
    maps = load_maps("my_scan.nhf", "Forward")          # or the whole image at once

Pixels, samples per curve, frequency, spring constant and baseline window all come from the file.
"""
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import uniform_filter1d

WAVES = "Fast In Deflection (16bit)"
BINS = 96                        # points per shortened force curve (only used by the Curve-PCA method)
UNITS = dict(peak="nN", adhesion="nN", snap_time="µs", release_time="µs", load_slope="slope / k", load_slope_early="slope / k",
             unload_slope="slope / k", dissipation="aJ", ringing="nN", suddenness="ratio", topo="nm")


def text(v):
    return v.decode() if isinstance(v, bytes) else v


def channel(group, name):
    for d in group.values():
        if isinstance(d, h5py.Dataset) and text(d.attrs.get("signal_name")) == name:
            return d
    raise KeyError(name)


def calibrate(d, raw):
    """Stored integers -> the unit named in the file."""
    a = d.attrs
    if "signal_calibration_min" not in a:
        return np.asarray(raw, np.float64)
    (lo, hi), p, q = a["signal_minmax"], a["signal_calibration_min"], a["signal_calibration_max"]
    return (np.asarray(raw, np.float32) - np.float32(lo)) * np.float32((q - p) / (hi - lo)) + np.float32(p)


def line_fit(x, y, use):
    """Least-squares slope of y against x for every row, using only the samples marked in `use`."""
    n = np.maximum(use.sum(1), 1)
    xm, ym = (use * x).sum(1) / n, (use * y).sum(1) / n
    dx = (x - xm[:, None]) * use
    return (dx * (y - ym[:, None])).sum(1) / np.maximum((dx ** 2).sum(1), 1e-12)


class Scan:
    def __init__(self, path):
        self.path = Path(path)
        self.file = h5py.File(path, "r")
        g = self.file["group_0000"]
        a = g.attrs
        self.segments = {text(s.attrs["segment_name"]): s for s in g.values() if isinstance(s, h5py.Group) and "segment_name" in s.attrs}
        fwd = self.segments["Forward"]
        self.nx, self.ny = (int(v) for v in fwd.attrs["rect_axis_size"])
        self.k = float(a["spm_probe_calibration_spring_constant"])                   # N/m
        self.sens = float(a["spm_probe_calibration_deflection_sensitivity"])         # m/V
        self.tapping = float(a["wavemode_frequency"])                                # Hz
        self.resonance = float(a["spm_probe_calibration_resonance_frequency"])       # Hz
        self.line_seconds = 1 / float(a["scan_line_rate"])                           # time the microscope needs per line
        self.width, self.height = (float(v) * 1e6 for v in a["rect_axis_range"])     # µm
        free = channel(g, "WaveMode Free Wave")
        self.M = M = len(free)
        self.us = 1e6 / (self.tapping * M)                                           # µs per sample
        phase, b0, b1 = np.arange(M) / M, a["wavemode_baseline_window_begin"], a["wavemode_baseline_window_end"]
        self.base = (phase >= b0) | (phase < b1) if b0 > b1 else (phase >= b0) & (phase < b1)
        z = np.asarray(calibrate(free, free[:]), np.float64)
        # Studio 16 stores the free wave in metres, Studio 18 in volts. Reading volts as metres makes every force ten million times too big.
        if text(free.attrs.get("signal_calibration_unit", "")).startswith("volt"):
            z = z * self.sens
        self.z = ((z - z[self.base].mean()) * 1e9).astype(np.float32)                # tip position if nothing touched it, nm
        self.dz = np.roll(self.z, -1) - self.z
        self.turn = int(self.z.argmin())                                             # closest approach
        self.ring = max(1, round(self.tapping * M / self.resonance))                 # samples per cantilever resonance period
        self.pixel = np.sqrt(self.width / self.nx * self.height / self.ny)           # µm

    def volts(self, direction, rows):
        w = channel(self.segments[direction], WAVES)
        n = self.nx * self.M
        return calibrate(w, w[rows.start * n:rows.stop * n]).reshape(-1, self.M)

    def lines(self, direction="Forward", start=0, stop=None):
        topo = channel(self.segments[direction], "Topography")
        for row in range(start, stop or self.ny):
            yield row, self.volts(direction, range(row, row + 1)), topo[row * self.nx:(row + 1) * self.nx] * 1e9

    def force(self, volts):
        """Deflection minus the free wave, times k = force between tip and sample, nN. Returns (smoothed, ringing part)."""
        f = (volts - volts[:, self.base].mean(1, keepdims=True)) * np.float32(self.sens * 1e9) - self.z
        f *= np.float32(self.k)
        smooth = uniform_filter1d(f, self.ring, axis=1, mode="wrap")                 # averages out one full ringing period
        return smooth, f - smooth

    def measure(self, volts, curves=False):
        """One force curve per pixel -> one value per pixel for each property in UNITS."""
        f, hp = self.force(volts)
        n, M, k = len(f), self.M, self.k
        rows, at = np.arange(n), lambda start, length: np.clip(start[:, None] + np.arange(length), 0, M - 1)
        lo, hi, end = max(0, self.turn - int(.17 * M)), self.turn + int(.056 * M), min(M, self.turn + int(.46 * M))
        top = f[:, lo:hi].argmax(1) + lo                                             # strongest push
        low = f[:, hi:end].argmin(1) + hi                                            # strongest pull, after the push
        peak, pull = f[rows, top], f[rows, low]
        back = f[:, hi:] > pull[:, None] / 2
        back &= np.arange(hi, M)[None] > low[:, None]
        free = np.where(back.any(1), back.argmax(1) + hi, low)                       # tip lets go

        def slope(start, length):
            j = at(start, length)
            return -line_fit(self.z[j], np.take_along_axis(f, j, 1), np.ones((1, length), bool)) / k
        fu, zu = f[:, self.turn:end], self.z[None, self.turn:end]
        unload = (np.arange(self.turn, end)[None] < low[:, None]) & (fu < .8 * peak[:, None]) & (fu > .4 * pull[:, None])
        ringing = np.take_along_axis(hp, at(low, int(.15 * M)), 1).std(1)
        r = dict(peak=peak, adhesion=-pull, snap_time=(low - top) * self.us, release_time=free * self.us,
                 load_slope=slope(top - round(.04 * M), round(.04 * M) + 1), load_slope_early=slope(top - round(.088 * M), round(.0686 * M)),
                 unload_slope=-line_fit(zu, fu, unload) / k, dissipation=-(f @ self.dz), ringing=ringing,
                 suddenness=ringing / np.maximum(-pull, .5),
                 base_slope=f[:, :int(.05 * M)].mean(1) - f[:, int(.12 * M):int(.17 * M)].mean(1))       # 0 if the tip is free here
        if curves:
            e = np.linspace(0, M, BINS + 1).astype(int)
            r["curve"] = np.add.reduceat(f + hp, e[:-1], axis=1) / np.diff(e)
        return {q: v.astype(np.float32) for q, v in r.items()}

def empty_maps(scan, rows=None):
    """Blank images, to be filled one line at a time."""
    ny = rows or scan.ny
    m = {q: np.full((ny, scan.nx), np.nan, np.float32) for q in [*UNITS, "base_slope"]}
    m["curve"] = np.full(((ny + 1) // 2, (scan.nx + 1) // 2, BINS), np.nan, np.float32)      # every second pixel
    return m


def put_line(m, row, values, topo):
    for q, v in values.items():
        if q != "curve":
            m[q][row] = v
    if row % 2 == 0 and "curve" in values:
        m["curve"][row // 2] = values["curve"][::2]
    m["topo"][row] = topo - np.median(topo)


def part(m, rows):
    """The first `rows` lines of the maps: what is known while the scan is still running."""
    return {q: v[:(rows + 1) // 2] if q == "curve" else v[:rows] for q, v in m.items()}


def load_maps(path, direction="Forward", cache=None):
    npz = Path(cache) / f"{Path(path).stem}_{direction.lower()}.npz" if cache else None
    if npz and npz.exists():
        return dict(np.load(npz))
    scan = Scan(path)
    m = empty_maps(scan)
    for row, volts, topo in scan.lines(direction):
        put_line(m, row, scan.measure(volts, curves=row % 2 == 0), topo)
    if npz:
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz, **m)
    return m
