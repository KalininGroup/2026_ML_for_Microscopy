"""Analyse a WaveMode scan while it is being measured.

    live = LiveScan(scan, ["Quick", "Joint"])           # any of METHODS, or ALL of them
    for row, volts, topo in scan.lines("Forward"):
        update = live.feed(row, "Forward", volts, topo)  # None between updates
        if update: print(update["text"])

`feed` is the only entry point. It does not matter where the lines come from: replay() plays back a saved file at any
speed, watch() waits for new files in a folder, and an instrument script can call feed() directly.
"""
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import adjusted_rand_score

import methods as M
import pipelines as L
from wavemode import Scan, empty_maps, part, put_line

PIPELINES, PHASES, FIBRES = list(L.PIPELINES), list(M.PHASE), list(M.FIBRE)
ALL = PIPELINES + PHASES + FIBRES
COLOURS = {0: "#f2a65a", 1: "#1f5fa8", 2: "#3a9e7a", 3: "#b9c94b", L.EDGE: "#d9d9d9", L.FIBRE: "#7a1f5c"}
NAMES = {0: "matrix", 1: "domains", 2: "material 3", 3: "material 4", L.EDGE: "edge, not searched", L.FIBRE: "fibre"}


def run(name, maps, dx, dy, context=None):
    """Any method or pipeline on the lines measured so far. Returns a label image with the codes in NAMES."""
    if name in L.PIPELINES:
        return L.PIPELINES[name](maps, dx, dy)
    c = context or M.Context(maps, dx, dy)
    if name in M.PHASE:
        lab = M.phases(c, name)
        return dict(labels=lab.astype(np.uint8), materials=int(lab.max()) + 1)
    found, ok = M.FIBRE[name](c)
    lab = np.where(found, L.FIBRE, np.where(ok, 0, L.EDGE))
    return dict(labels=lab.astype(np.uint8), materials=None, fibre_area=float(found.sum() / max(ok.sum(), 1)))


def phase_only(lab):
    return np.where(lab >= L.EDGE, 0, lab)


def overlap(a, b, reach=2):
    """Share of fibre pixels with a partner within 2 pixels in the other scan direction, corrected for chance. 0 = chance, 1 = all."""
    if not a.any() or not b.any():
        return 0.
    def dice(p, q):
        return ((p & ndi.binary_dilation(q, iterations=reach)).sum() + (q & ndi.binary_dilation(p, iterations=reach)).sum()) / (p.sum() + q.sum())
    h, w = a.shape
    chance = np.mean([dice(a, np.roll(b, s, (0, 1))) for s in ((h // 3, w // 5), (h // 2, w // 3), (h // 4, -w // 4))])
    return float((dice(a, b) - chance) / max(1 - chance, 1e-9))


class LiveScan:
    def __init__(self, scan, use=("Quick",), every=25, first=None):
        """use: method names. every: scan lines between updates. first: lines before the first update (default 20% of the scan:
        with fewer lines the answers were unreliable in the tests)."""
        self.scan, self.use, self.every, self.first = scan, list(use), every, first or round(.2 * scan.ny)
        self.dx, self.dy = scan.width / scan.nx, scan.height / scan.ny
        self.maps = {d: empty_maps(scan) for d in scan.segments}
        self.lines = dict.fromkeys(scan.segments, 0)
        self.history, self.results, self.measure_seconds = [], {}, []
        self.curves = "9 Curve-PCA + GMM" in self.use

    def feed(self, row, direction, volts, topo):
        """One scan line of raw force curves in; now and then an update out."""
        t = time.perf_counter()
        put_line(self.maps[direction], row, self.scan.measure(volts, curves=self.curves and row % 2 == 0), np.asarray(topo))
        self.measure_seconds.append(time.perf_counter() - t)
        self.lines[direction] = row + 1
        n = min(v for v in self.lines.values() if v) if direction == "Backward" or not self.lines.get("Backward") else 0
        if n >= self.first and (n % self.every == 0 or n == self.scan.ny) and (not self.history or self.history[-1]["lines"] != n):
            return self.update(n)

    def update(self, n):
        """Run the chosen methods on the first n lines."""
        u = dict(lines=n, seconds={}, materials={}, domain_area={}, fibre_area={}, repeat={})
        both = [d for d in ("Forward", "Backward") if self.lines.get(d, 0) >= n]
        for d in both:
            m = part(self.maps[d], n)
            shared = M.Context(m, self.dx, self.dy)
            for name in self.use:
                t = time.perf_counter()
                self.results[name, d] = run(name, m, self.dx, self.dy, shared)
                u["seconds"][name] = u["seconds"].get(name, 0) + time.perf_counter() - t
        for name in self.use:
            r = self.results[name, "Forward"]
            lab = r["labels"]
            if r["materials"]:
                u["materials"][name], u["domain_area"][name] = r["materials"], 100 * float((phase_only(lab) > 0).mean())
            if "fibre_area" in r:
                u["fibre_area"][name] = 100 * r["fibre_area"]
            if len(both) == 2:
                b = self.results[name, "Backward"]["labels"]
                if r["materials"]:
                    # A material only counts if both scan directions find it
                    u["materials"][name] = min(r["materials"], self.results[name, "Backward"]["materials"])
                    u["repeat"][name] = adjusted_rand_score(phase_only(lab).ravel(), phase_only(b).ravel())
                if "fibre_area" in r:
                    u["repeat"][name + " fibres"] = overlap(lab == L.FIBRE, b == L.FIBRE)
        u["warnings"], u["minutes"] = self.warnings(n), n * self.scan.line_seconds / 60
        self.history.append(u)
        u["settled"], u["text"] = self.settled(), ""
        u["text"] = self.describe(u)
        return u

    def settled(self, name=None, window=4, tolerance=1.):
        """True when the last updates agree on the number of materials and the areas move by less than one percentage point."""
        name = name or self.use[0]
        last = self.history[-window:]
        if len(last) < window:
            return False
        same = len({u["materials"].get(name) for u in last}) == 1
        return same and all(np.ptp([u[q].get(name, 0) for u in last]) < tolerance * (1 if q == "domain_area" else 3) for q in ("domain_area", "fibre_area"))

    def verdict(self, u, name):
        """Are there fibres? Needs enough area and, with both scan directions, the same places in both."""
        if name not in u["fibre_area"]:
            return "not searched"
        area, repeat = u["fibre_area"][name], u["repeat"].get(name + " fibres", 1)
        return f"network, {area:.0f}% of the searched matrix" if area > 100 * L.NETWORK and repeat > .4 else f"no network ({area:.1f}%, specks)"

    def describe(self, u):
        s = [f"line {u['lines']:>4} ({u['minutes']:.1f} min)"]
        for n in self.use[:2]:
            s.append(f"{n}: " + (f"{u['materials'][n]} material{'s' * (u['materials'][n] > 1)}, domains {u['domain_area'][n]:.1f}%" if n in u["materials"] else "")
                     + (f", fibres: {self.verdict(u, n)}" if n in u["fibre_area"] else "") + f" [{u['seconds'][n]:.1f} s]")
        return " | ".join(s) + (" | SETTLED" if u["settled"] else "")

    def warnings(self, n):
        m, out = part(self.maps["Forward"], n), []
        stuck = float(np.nanmean(np.abs(m["base_slope"]) > .1 * np.maximum(m["adhesion"], .1)))
        if stuck > .2:
            out.append(f"On {100 * stuck:.0f}% of pixels the tip is still held by the sample at the start of the baseline window, so adhesion there is "
                       "underestimated. A larger amplitude or a lower tapping frequency would let the tip get free.")
        if np.nanmedian(m["peak"]) > 1e4:
            out.append("Forces are impossibly large: check the unit of the free wave and the calibration.")
        if np.nanmean(m["adhesion"] < 3 * np.nanmedian(m["ringing"]) / 10) > .2:
            out.append("Many pixels show no adhesion: the tip may have lost contact.")
        return out

    def spectroscopy_points(self, name=None, each=3):
        """Where to take force spectroscopy next: for every material, the points farthest from any border. Positions in µm."""
        name = name or self.use[0]
        lab, out = self.results[name, "Forward"]["labels"], []
        fibres = self.verdict(self.history[-1], name).startswith("network")
        for c in np.unique(lab):
            if c == L.EDGE or (c == L.FIBRE and not fibres):
                continue
            d = ndi.distance_transform_edt(np.pad(lab == c, 1))[1:-1, 1:-1]
            for _ in range(each):
                r, q = np.unravel_index(d.argmax(), d.shape)
                if d[r, q] < (1 if c == L.FIBRE else 2):
                    break
                out.append(dict(material=NAMES[int(c)], x_um=round(float((q + .5) * self.dx), 2), y_um=round(float((r + .5) * self.dy), 2), distance_to_border_nm=round(1000 * d[r, q] * np.sqrt(self.dx * self.dy))))
                y, x = np.ogrid[:d.shape[0], :d.shape[1]]
                d[(y - r) ** 2 + (x - q) ** 2 < (max(d.shape) / 6) ** 2] = 0
        return out


# ---- Where the lines come from ---------------------------------------------------------------------------
def replay(path, use=("Quick",), every=25, first=None, speed=None, both=True, on_update=None, stop_when_settled=False):
    """Play a saved scan back line by line. speed=1 waits like the microscope, None runs as fast as possible."""
    scan = Scan(path)
    live = LiveScan(scan, use, every, first)
    directions = [d for d in ("Forward", "Backward") if d in scan.segments][:2 if both else 1]
    start = time.perf_counter()
    for row in range(scan.ny):
        for d in directions:
            _, volts, topo = next(scan.lines(d, row, row + 1))
            u = live.feed(row, d, volts, topo)
            if u and on_update:
                on_update(live, u)
        if speed:
            time.sleep(max(0, (row + 1) * scan.line_seconds / speed - (time.perf_counter() - start)))
        if stop_when_settled and live.history and live.history[-1]["settled"]:
            break
    live.wall_seconds = time.perf_counter() - start
    return live


def watch(folder, use=("Quick",), on_update=None, poll=2., stop_after=None, **kw):
    """Wait for new .nhf files (for example Studio's gallery folder) and analyse each one as soon as it is complete."""
    folder, done = Path(folder), {p.name for p in Path(folder).glob("*.nhf")}
    while stop_after is None or stop_after > 0:
        for p in sorted(folder.glob("*.nhf")):
            if p.name in done:
                continue
            size = -1
            while size != p.stat().st_size:                                          # wait until the file stops growing
                size = p.stat().st_size
                time.sleep(poll)
            try:
                live = replay(p, use, on_update=on_update, **kw)
            except OSError:                                                          # still locked by Studio: try again later
                continue
            except KeyError:                                                         # not a WaveMode NMA scan: skip it
                done.add(p.name)
                continue
            done.add(p.name)
            yield p, live
            if stop_after is not None:
                stop_after -= 1
        time.sleep(poll)
