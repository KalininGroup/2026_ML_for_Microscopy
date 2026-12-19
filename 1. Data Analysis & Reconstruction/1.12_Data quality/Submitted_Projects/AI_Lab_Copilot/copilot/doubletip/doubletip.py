"""Does the tip have a second apex? A classical check for scans of isolated sharp objects, and the tip read from them.

    d = DoubleTip(); d.reset(header)
    for rec in scan: new = d.step(rec)          # a Finding when the answer is new or has changed, else None
    d.finding.tip                               # contracts.TipParams with an extra apex
    d.finding.second_apex                       # (dx, dy, height difference) in nm: all that is claimed about it
    d.finding.kernel                            # the tip as read from the spikes, height map in nm (`tip_map()`)

Idea. A tip with a second apex at offset d, `recess` below the main one, images every object twice: the second image lies at
d and is `recess` lower. The same d and the same recess for every object is what noise, dirt and neighbouring
objects do not give. Only the recorded heights (mean of the two passes, median of each line removed), the pixel size and the
half-angle of the tip as delivered are used.

Steps, every EVERY lines, on lines recorded so far
1. Peaks: local maxima that stand out by more than the noise (`_peaks`, prominence).
2. Vote: all pairs of peaks up to REACH_NM apart, in the last WINDOW lines. The largest group with one common offset
   and height difference is the candidate.
3. Check: a narrow object without its second image at the candidate offset speaks against it. At least MIN_PAIRS pairs, and at
   least MIN_SHARE of the narrow objects must agree. Offsets are only voted on where two separate peaks are seen, so a
   second apex closer than about 4 nm is not found.
4. First line: each row of each expected second image says "there" or "not there"; the split that fits most rows.
   There must be rows without it before: a sample that looks doubled from the start is no tip change.
5. Tip: the surroundings of the main peaks since that line, laid on top of each other, apex on apex; a low quantile per
   pixel, since a spike images the tip and everything else (blunter objects, neighbours) only adds height. The
   scatter of the second apex over the spikes is `spread_nm`. TipParams: offset and recess from the pairs, the main
   radius fitted to the read tip. The second apex is described by its offset and recess alone and drawn
   with the nominal radius (users, 2026-12-16).

Valid for isolated objects that are sharper than, or about as sharp as, the tip, with distances above REACH_NM or at irregular
places. Debris on the tip that touches the sample draws second images too and is reported as a second apex.

Self-check (simulation), from the repo root: `conda run -n microhack python -m copilot.doubletip.doubletip`
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np
from scipy import ndimage, optimize

from copilot import contracts as c

__all__ = ["DoubleTip", "Finding"]

EVERY, WINDOW = 8, 160                   # lines between looks; lines in which pairs are collected
REACH_NM = 42.0                          # longest offset looked for
MIN_PAIRS, MIN_SHARE = 4, 0.75
TOL_PX, TOL_NM = 1.6, 0.8                # two pairs agree within this offset and height difference
MIN_BEFORE = 9                           # rows without a second image that must lie before the first line with one
QUANTILE = 0.25
APEX_NM = 15.0                           # the tip is read this far around each apex
HALF_PX = (40, 72)                       # half sides of the tip map, as in track T's maps


@dataclass(frozen=True, eq=False)
class Finding:
    """line: last line used. first_line: first line imaged with the second apex. n_pairs: doubled objects that agree;
    share: part of the narrow objects that agree. spread_nm: scatter (median absolute deviation) of the second apex's height over
    the spikes. valid_depth_nm: the read tip means something down to this depth."""
    line: int
    first_line: int
    tip: c.TipParams
    kernel: np.ndarray
    valid_depth_nm: float
    n_pairs: int
    share: float
    n_spikes: int
    spread_nm: float
    pixel_size_nm: float

    @property
    def second_apex(self) -> tuple[float, float, float]:
        """(dx, dy, height difference) of the second apex against the main one, nm; dx along the line, dy across."""
        lobe = self.tip.lobes[0]
        return lobe.du_nm, lobe.dv_nm, lobe.recess_nm

    def tip_map(self):
        """The read tip as `contracts.TipMap` (contracts of 2026-12-16 or later)."""
        return c.TipMap(self.line, self.first_line, self.pixel_size_nm, self.kernel, self.valid_depth_nm,
                        radius_nm=self.tip.radius_nm, source="doubletip: read from isolated spikes")


@numba.njit(cache=True)
def _peaks(z, order, prominence):
    """Maxima of z that rise by `prominence` above the saddle to any higher one. order: flat pixel indices by falling
    height, only these pixels are used (the rest is ground). Returns the flat indices of the peaks."""
    ny, nx = z.shape
    parent = np.full(ny * nx, -1, np.int64)
    flat = z.ravel()
    keep = np.zeros(ny * nx, np.bool_)
    for p in order:
        parent[p] = p
        y, x = p // nx, p % nx
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                    continue
                q = yy * nx + xx
                if parent[q] < 0:
                    continue
                a, b = p, q
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                while parent[b] != b:
                    parent[b] = parent[parent[b]]
                    b = parent[b]
                if a == b:
                    continue
                if flat[a] < flat[b]:
                    a, b = b, a
                if flat[b] - flat[p] >= prominence:
                    keep[b] = True                       # b dies here, as a peak of its own
                parent[b] = a
    for p in order:
        if parent[p] == p:
            keep[p] = True
    return np.flatnonzero(keep)


def _at(z, y, x):
    """z at rounded positions, the highest of the 3 x 3 pixels around; NaN outside."""
    y, x = np.rint(y).astype(int), np.rint(x).astype(int)
    out = np.full(y.shape, -np.inf)
    ok = (y >= 1) & (x >= 1) & (y < z.shape[0] - 1) & (x < z.shape[1] - 1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out[ok] = np.maximum(out[ok], z[y[ok] + dy, x[ok] + dx])
    out[~ok] = np.nan
    return out


class DoubleTip:
    name = "classical double-tip check on isolated sharp objects"

    def reset(self, header: c.ScanHeader) -> None:
        self.px, self.nominal = header.pixel_size_nm, header.nominal_tip
        self.z = np.empty((header.n_lines, header.n_px))
        self.n = 0
        self.finding: Finding | None = None

    def step(self, rec: c.LineRecord) -> Finding | None:
        row = 0.5 * (np.asarray(rec.height_trace, float) + np.asarray(rec.height_retrace, float))
        self.z[self.n] = row - np.median(row)
        self.n += 1
        if self.n < 2 * EVERY or self.n % EVERY and self.n != len(self.z):
            return None
        new = self._look()
        if new is None:                                   # a finding once made stays; it is only ever refined
            return None
        self.finding = new
        return new

    # ------------------------------------------------------------------------------------------------------
    def _objects(self, first: int):
        """Peaks of the lines from `first` on: y, x (px, line numbers of the scan), height (nm), width of the top (px)."""
        z = self.z[first:self.n]
        noise = 1.4826 * float(np.median(np.abs(z - np.median(z))))
        relief = float(np.percentile(z, 99.9))
        ground = max(8 * noise, 0.2 * relief)
        prominence = max(8 * noise, 0.05 * relief)
        idx = np.flatnonzero(z > ground)
        if idx.size == 0:
            return np.empty((0, 4)), noise
        order = idx[np.argsort(-z.ravel()[idx], kind="stable")]
        out = []
        for p in _peaks(z, order, prominence):
            y, x = divmod(int(p), z.shape[1])
            y0, x0 = max(0, y - 12), max(0, x - 12)
            cut = z[y0:y + 13, x0:x + 13]
            w = np.maximum(cut - (z[y, x] - prominence), 0.0)
            yy, xx = np.mgrid[:cut.shape[0], :cut.shape[1]]
            w = w * (np.hypot(yy + y0 - y, xx + x0 - x) <= 3.0)  # centre of a sharp top; a flat top moves by < 3 px
            y1, x1 = max(0, y - 24), max(0, x - 24)
            top, _ = ndimage.label(z[y1:y + 25, x1:x + 25] > z[y, x] - prominence)   # its own top, not a neighbour's
            out.append((first + y0 + (w * yy).sum() / w.sum(), x0 + (w * xx).sum() / w.sum(), z[y, x], math.sqrt((top == top[y - y1, x - x1]).sum())))
        return np.array(out), noise

    def _look(self) -> Finding | None:
        known = self.finding
        start = known.first_line if known else max(0, self.n - WINDOW)
        obj, noise = self._objects(max(0, start - 8))
        if len(obj) < 2 * MIN_PAIRS:
            return None
        y, x, h, _ = obj.T
        i, j = np.nonzero(~np.eye(len(obj), dtype=bool))
        dy, dx, dh = y[j] - y[i], x[j] - x[i], h[i] - h[j]
        ok = (np.hypot(dy, dx) * self.px <= REACH_NM) & (dh > -TOL_NM)
        dy, dx, dh, i = dy[ok], dx[ok], dh[ok], i[ok]
        if dy.size < MIN_PAIRS:
            return None
        near = (np.hypot(dy[:, None] - dy, dx[:, None] - dx) <= TOL_PX) & (np.abs(dh[:, None] - dh) <= TOL_NM)
        best = int(np.argmax(near.sum(axis=1)))
        pairs = near[best]
        off = np.array([np.median(dy[pairs]), np.median(dx[pairs])])
        pairs = (np.hypot(dy - off[0], dx - off[1]) <= TOL_PX) & (np.abs(dh - np.median(dh[pairs])) <= TOL_NM)
        if pairs.sum() < MIN_PAIRS:
            return None
        off, recess = np.array([np.median(dy[pairs]), np.median(dx[pairs])]), float(np.median(dh[pairs]))
        if recess < 0:                                    # the two apexes are equally high but for the noise
            off, recess = -off, -recess
        first, before = self._first_line(off, recess)
        if before > -MIN_BEFORE:                          # never seen without it: the sample may be like that
            return None
        share = self._share(off, recess, first, noise)
        if share < MIN_SHARE or self.n - first < 2 * EVERY:
            return None
        return self._read(off, recess, first, int(pairs.sum()), share, noise)

    def _narrow(self, obj, off):
        """Only objects clearly narrower than the offset can tell: on a wide one the second image may lie on its own top."""
        return obj[obj[:, 3] <= max(0.6 * math.hypot(*off), 4.0)]

    def _share(self, off, recess, first, noise) -> float:
        """Part of the objects since `first` that fit: they have a second image at `off`, or they are one."""
        obj = self._narrow(self._objects(first)[0], off)
        z = self.z[:self.n].copy()
        z[:first] = np.nan
        tol = TOL_NM + 3 * noise
        y, x, h, _ = obj.T
        second, main = _at(z, y + off[0], x + off[1]), _at(z, y - off[0], x - off[1])
        judged = np.isfinite(second) & np.isfinite(main)
        fits = (second >= h - recess - tol) | (main >= h + recess - tol)
        return float(fits[judged].mean()) if judged.sum() >= MIN_PAIRS else 0.0

    def _first_line(self, off, recess) -> tuple[int, float]:
        """The line from which on the second images are there, and the sum of the votes before it."""
        lo = max(0, self.n - WINDOW - 64) if self.finding is None else max(0, self.finding.first_line - 64)
        obj, noise = self._objects(lo)
        obj = self._narrow(obj, off)
        votes = np.zeros(self.n + 1)                      # per line: rows with minus rows without the second image
        y, x, h, _ = obj.T
        z = self.z[:self.n]
        is_second = _at(z, y - off[0], x - off[1]) >= h + recess - TOL_NM - 3 * noise
        for yo, xo, ho in zip(y[~is_second], x[~is_second], h[~is_second]):
            for k in range(-6, 7):
                a, b = int(round(yo)) + k, int(round(yo + off[0])) + k
                xa, xb = int(round(xo)), int(round(xo + off[1]))
                if not (lo <= a < self.n and lo <= b < self.n and 2 <= xa < z.shape[1] - 2 and 2 <= xb < z.shape[1] - 2):
                    continue
                expect = z[a, xa - 1:xa + 2].max() - recess
                if expect > 0.35 * ho:
                    votes[b] += 1.0 if z[b, xb - 2:xb + 3].max() > 0.6 * expect else -1.0
        tail = np.cumsum(votes[::-1])[::-1]               # sum from each line to the newest
        if tail[lo:self.n].max() <= 0:
            return self.n - 1, 0.0
        first = int(np.flatnonzero(tail == tail[lo:self.n].max())[-1])
        return first, float(votes[:first].sum())

    def _read(self, off, recess, first, n_pairs, share, noise) -> Finding | None:
        obj, _ = self._objects(first)
        z = self.z[:self.n]
        y, x, h, width = obj.T
        other = _at(z, y - off[0], x - off[1])            # lines before `first` count: a main image is there with any tip
        main = other < h + recess - TOL_NM - 3 * noise    # False where the main image would lie outside the scan
        main &= width <= 1.5 * np.percentile(width, 20) + 1.0      # the sharp objects only: those image the tip
        hy, hx = HALF_PX
        pad = np.full((self.n - first + 2 * hy, z.shape[1] + 2 * hx), np.nan)
        pad[hy:hy + self.n - first, hx:hx + z.shape[1]] = z[first:]
        stack, seen, height = [], [], []
        ky, kx = int(round(off[0])), int(round(off[1]))
        for yo, xo, ho in zip(y[main], x[main], h[main]):
            a, b = int(round(yo)) - first, int(round(xo))
            patch = pad[a:a + 2 * hy + 1, b:b + 2 * hx + 1] - ho
            if np.isnan(patch[hy + ky, hx + kx]):
                continue
            stack.append(patch)
            height.append(ho)
            seen.append(np.nanmax(patch[hy + ky - 1:hy + ky + 2, hx + kx - 1:hx + kx + 2]))
        if len(stack) < MIN_PAIRS:
            return None
        stack, seen = np.array(stack), np.array(seen)
        count = np.isfinite(stack).sum(axis=0)
        filled = np.where(np.isfinite(stack), stack, np.inf)
        rank = np.clip(np.ceil(QUANTILE * count).astype(int) - 1, 0, None)
        kernel = np.take_along_axis(np.sort(filled, axis=0), rank[None], axis=0)[0]
        depth = float(np.median(height)) - 3 * noise
        v, u = np.mgrid[-hy:hy + 1, -hx:hx + 1] * self.px
        near = np.minimum(np.hypot(v, u), np.hypot(v - off[0] * self.px, u - off[1] * self.px)) <= APEX_NM
        known = (count >= 3) & near                       # fewer than three objects, or far away (neighbours): nothing known
        kernel = np.where(known, kernel, -depth)
        kernel = np.clip(kernel, -depth, 0.0)
        kernel[hy, hx] = 0.0
        tip = self._fit(kernel, known, off, recess, depth)
        return Finding(self.n - 1, first, tip, kernel.astype(np.float32), float(min(height)) - 3 * noise, n_pairs, share, len(stack),
                       float(np.median(np.abs(seen - np.median(seen)))), self.px)

    def _fit(self, kernel, known, off, recess, depth) -> c.TipParams:
        """The main radius whose tip is closest to the read one, down to 70 % of its depth. The second apex gets the
        nominal radius: its shape is not modelled."""
        low = -0.7 * depth
        read = np.maximum(kernel, low)
        second = c.Lobe(off[1] * self.px, off[0] * self.px, recess, self.nominal.radius_nm, kind="apex")

        def tip(log_r):
            return c.TipParams(radius_nm=math.exp(log_r), half_angle_deg=self.nominal.half_angle_deg, lobes=(second,))

        def cost(log_r):
            m = np.maximum(c.render_tip(tip(log_r), self.px, HALF_PX), low)
            return float(np.abs(m - read)[((m > low) | (read > low)) & known].mean())

        start = min(np.log((1.0, 2.0, 4.0, 8.0, 16.0)), key=cost)
        return tip(optimize.minimize_scalar(cost, bounds=(start - 0.7, start + 0.7), method="bounded",
                                            options={"xatol": 0.01}).x)


# ----------------------------------------------------------------------------------------------------------
def _self_check() -> int:
    from copilot.mcp.real import spike_surface
    from copilot.samples.scan import sample_world

    n, change, px = 320, 130, 1.0
    fresh, blunt = c.NOMINAL_TIP, c.TipParams(radius_nm=12.0)

    def scan(tip, seed):
        world = sample_world(spike_surface((n, n), px, seed, 77), [fresh] * change + [tip] * (n - change), pixel_size_nm=px,
                             line_rate_hz=3.0, scan_seed=seed)
        d, news = DoubleTip(), []
        d.reset(world.header)
        for _ in range(n):
            found = d.step(world.step())
            news += [found] if found else []
        return d.finding, news

    for seed, lobe in ((1, c.Lobe(17.0, -9.0, 1.0, 2.0, kind="apex")), (2, c.Lobe(-21.0, 8.0, 2.2, 2.0, kind="apex"))):
        f, news = scan(c.TipParams(lobes=(lobe,)), seed)
        assert f is not None, "second apex not found"
        m = f.tip.lobes[0]
        gap = math.hypot(m.du_nm - lobe.du_nm, m.dv_nm - lobe.dv_nm)
        assert gap < 0.6 and abs(m.recess_nm - lobe.recess_nm) < 0.3 and abs(f.tip.radius_nm - 2.0) < 0.8, f.tip
        assert change - 1 <= f.first_line <= change + 64 and all(g.line >= g.first_line >= change - 1 for g in news)
        assert f.kernel.max() == 0 == f.kernel[HALF_PX] and np.isfinite(f.kernel).all()
        print(f"ok   second apex ({lobe.du_nm:g}, {lobe.dv_nm:g}) nm, {lobe.recess_nm:g} nm lower, from line {change}: found at line "
              f"{news[0].line}, dated {f.first_line}, offset off by {gap:.2f} nm, height by {m.recess_nm - lobe.recess_nm:+.2f} nm, "
              f"{f.n_spikes} spikes agree within {f.spread_nm:.2f} nm")
    for name, tip in (("unchanged tip", fresh), ("blunted tip", blunt)):
        assert all(scan(tip, seed)[0] is None for seed in (1, 2)), name
        print(f"ok   {name}: nothing reported (2 scans)")
    f, _ = scan(c.TipParams(lobes=(c.Lobe(17.0, -9.0, 1.0, 2.0, kind="apex"),)), 1)
    g, _ = scan(c.TipParams(lobes=(c.Lobe(17.0, -9.0, 1.0, 2.0, kind="apex"),)), 1)
    assert f.tip == g.tip and np.array_equal(f.kernel, g.kernel)
    if hasattr(c, "TipMap"):
        assert f.tip_map().kernel.shape == (2 * HALF_PX[0] + 1, 2 * HALF_PX[1] + 1)
    print("ok   same scan, same answer")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
