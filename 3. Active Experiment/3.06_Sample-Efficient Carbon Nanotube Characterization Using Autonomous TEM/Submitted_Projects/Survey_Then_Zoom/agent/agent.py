"""Autonomous CNT diameter agent for challenge 3.6 (v1).

Uses only the microscope (`scope`: controls, camera, console readouts) and line 1 of the sample file (reactor log).
Never reads the rest of the sample file and never touches `truth`.

Loop (all times are instrument time, scope.t):
  0. prior from the reactor log -> regime (thin: catalyst < 2.2 nm, else thick) -> zoom setting.
  1. stage move to the next survey field (1 s each, square spiral), survey frame at 5e3 x (4 nm/px, 2 um field),
     find tube segments, link them into strands.
  2. for each strand not yet measured (best first): image+beam shift (<= 2 um, realism cap) to it, zoom frame,
     measure EVERY tube in the zoom (deduplicated), register each in specimen coordinates so no tube is
     counted twice; re-zoom one step higher if a tube is too thin for this pixel size.
  3. after each field: refit the distribution (estimate2.py: prior-anchored median, measured sigma and extra kinds)
     and yield (t, quantiles). Thin (SWCNT) samples keep the reactor-log prior and are not imaged.
Rules kept: camera n = 512 (set by the harness), |shift| <= 2 um, no truth, only line 1 of the sample file.
"""
import json, os, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from prior import prior_params                              # noqa: E402
from measure import measure                                 # noqa: E402
from postprocess import dedupe                              # noqa: E402
from find import find                                       # noqa: E402
from estimate import mixture_quantiles                      # noqa: E402
from estimate2 import estimate2_quantiles                   # noqa: E402

SHIFT_CAP = 2e-6
# measure.py is calibrated for exactly these (mag, focus); c2 21.2 at all three
ZOOM = {"1.0": (2e4, -1e-6), "0.4": (5e4, -4e-7), "0.2": (1e5, -1e-7)}
ZOOM_UP = {"1.0": "0.4", "0.4": "0.2", "0.2": None}
SURVEY = {"thick": dict(mag=5e3, focus=-4e-5, c2=21.5, exposure=0.1),
          "thin": dict(mag=5e3, focus=-4e-5, c2=21.5, exposure=0.5)}
MIN_PX = 6.0          # measure.py is reliable for tubes >= 6 px across
THIN_CATALYST = 2.2   # nm; same cut as the prior's regimes


def spiral(step, n=2000):
    """Square spiral of grid points (m) starting at the origin."""
    pts, x, y, dx, dy, leg = [(0.0, 0.0)], 0, 0, 1, 0, 1
    while len(pts) < n:
        for _ in range(2):
            for _ in range(leg):
                x, y = x + dx, y + dy
                pts.append((x * step, y * step))
            dx, dy = -dy, dx
        leg += 1
    return pts[:n]


def link_segments(segs, gap_px=40, ang=0.6):
    """Group survey segments into strands: end points within gap_px and directions within ang (rad)."""
    n = len(segs); parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    ends = []
    for s in segs:
        a = s["angle_rad"]; u = np.array([np.sin(a), np.cos(a)]); c = np.array(s["center"], float)
        h = s["length_px"] / 2
        ends.append((c - h * u, c + h * u, a))
    for i in range(n):
        for j in range(i + 1, n):
            if abs(np.sin(ends[i][2] - ends[j][2])) > np.sin(ang):
                continue
            if min(np.linalg.norm(p - q) for p in ends[i][:2] for q in ends[j][:2]) < gap_px:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(segs[i])
    return list(groups.values())


class Registry:
    """Tubes already measured, as specimen-plane segments (m). A point near a registered axis is 'seen'."""

    def __init__(self):
        self.segs = []  # (p0, p1, diameter_m): measured chords and survey strands
        self.meas = []  # measured chords only

    def add(self, p0, p1, d_m):
        self.segs.append((np.asarray(p0, float), np.asarray(p1, float), d_m))

    def same_tube(self, p0, p1, d_m, rel=0.012, reach=1.5e-6):
        """A measured tube repeats an earlier MEASURED one if the diameters agree within rel and it lies within
        reach. Tubes are ~1 um long and strongly curved, so geometry alone cannot link distant stretches, but
        measure.py gives the same tube the same diameter to ~0.6 % (checked on S30 with truth, dev only)."""
        m = (np.asarray(p0, float) + np.asarray(p1, float)) / 2
        for a, b, d in self.meas:
            if abs(d - d_m) <= rel * d and np.linalg.norm(m - (a + b) / 2) <= reach:
                return True
        return False

    def seen(self, p, tol=25e-9):
        p = np.asarray(p, float)
        for a, b, d in self.segs:
            u = b - a; L = np.linalg.norm(u)
            if L == 0:
                continue
            u = u / L; w = p - a; s = w @ u
            if -0.25 * L <= s <= 1.25 * L and abs(u[0] * w[1] - u[1] * w[0]) <= max(tol, 1.5 * d):
                return True
        return False


class Agent:
    def __init__(self, scope, line1, budget_s, zoom_exposure=0.2, max_targets=15, min_conf=0.6, max_ratio=4.0, **est_kw):
        self.scope, self.budget = scope, budget_s
        self.mix = prior_params(line1)["mixture"]
        self.cat = cat = float(line1.split("catalyst_nm =")[1].split(",")[0])
        self.reg = "thin" if cat < THIN_CATALYST else "thick"
        self.zoom0 = "0.2" if self.reg == "thin" else "0.4"
        self.ze, self.max_targets, self.min_conf, self.est_kw = zoom_exposure, max_targets, min_conf, est_kw
        self.diams, self.conf, self.log, self.meas_pos, self.meas_t = [], [], [], [], []
        self.line1 = line1
        self.registry = Registry()
        self.d_max = max_ratio * max(k["median_nm"] for k in self.mix)
        self.cur_shift = np.zeros(2)

    def left(self):
        return self.budget - self.scope.t

    def shift(self, sx, sy):
        sx, sy = float(np.clip(sx, -SHIFT_CAP, SHIFT_CAP)), float(np.clip(sy, -SHIFT_CAP, SHIFT_CAP))
        self.scope.set({"image.shift_x": sx, "image.shift_y": sy, "beam.shift_x": sx, "beam.shift_y": sy})
        self.cur_shift = np.array([sx, sy])

    def estimate(self):
        if not self.diams:
            return mixture_quantiles(self.mix)
        return estimate2_quantiles(self.diams, self.mix, self.cat, **self.est_kw)

    @staticmethod
    def to_specimen(frame, view, rc):
        """Pixel (row, col) -> specimen (x, y) m, from the view centre (stage readout + shift)."""
        n = len(frame.data)
        return view + np.array([(rc[1] - n / 2) * frame.dx, (rc[0] - n / 2) * frame.dx])

    def zoom_and_register(self, key, view, target):
        """Zoom at the current shift; measure and register every new tube. Returns whether the target was hit."""
        hit = False
        while key is not None and self.left() >= self.ze:
            mag, foc = ZOOM[key]
            self.scope.set({"mag": mag, "obj.focus": foc, "c2": 21.2})
            f = self.scope.acquire(self.ze)
            dets = [d for d in dedupe(measure(np.asarray(f.data, float), f.dx, foc), f.dx)
                    if d["confidence"] >= self.min_conf]
            too_thin = False
            for d in dets:
                p0 = self.to_specimen(f, view, d["p0"]); p1 = self.to_specimen(f, view, d["p1"])
                mid = (p0 + p1) / 2
                near_target = np.linalg.norm(mid - target) < 0.15e-6
                if d["outer_nm"] * 1e-9 / f.dx < MIN_PX and ZOOM_UP[key] is not None:
                    too_thin = too_thin or near_target
                    continue
                hit = hit or near_target
                if (self.registry.seen(mid) or d["outer_nm"] > self.d_max
                        or self.registry.same_tube(p0, p1, d["outer_nm"] * 1e-9)):
                    continue
                self.registry.add(p0, p1, d["outer_nm"] * 1e-9)
                self.registry.meas.append((p0, p1, d["outer_nm"] * 1e-9))
                self.diams.append(d["outer_nm"]); self.conf.append(d["confidence"]); self.meas_pos.append(mid); self.meas_t.append(self.scope.t)
            if too_thin and not hit:
                key = ZOOM_UP[key]
                continue
            return hit
        return hit

    def run(self):
        sv = SURVEY[self.reg]
        field = 2e-5 / sv["mag"] * 512
        self.shift(0, 0)
        yield self.scope.t, self.estimate()
        if self.reg == "thin":
            return  # thin (SWCNT) samples: our bundle measurements are biased, so the reactor-log prior is kept
        for k, (x, y) in enumerate(spiral(field)):
            if self.left() < 1.0 + sv["exposure"]:
                break
            self.shift(0, 0)
            if k:
                self.scope.move_to(x, y)
            self.scope.set({"mag": sv["mag"], "obj.focus": sv["focus"], "c2": sv["c2"]})
            s = self.scope.acquire(sv["exposure"])
            stage = np.array([s.console["obs.stage_x"], s.console["obs.stage_y"]])
            strands = link_segments(find(np.asarray(s.data, float), s.dx, sv["focus"]))
            strands.sort(key=lambda g: -max(x["score"] for x in g))
            n = len(s.data); zooms = hits = 0; before = len(self.diams)
            for g in strands:
                if zooms >= self.max_targets or self.left() < self.ze:
                    break
                if any(self.registry.seen(self.to_specimen(s, stage, seg["center"])) for seg in g):
                    continue  # this strand already has a registered measurement
                best = max(g, key=lambda x: x["score"])
                r, c = best["center"]
                sx, sy = (c - n / 2) * s.dx, (r - n / 2) * s.dx
                if abs(sx) > SHIFT_CAP or abs(sy) > SHIFT_CAP:
                    continue
                self.shift(sx, sy)
                n_before = len(self.diams)
                hits += bool(self.zoom_and_register(self.zoom0, stage + self.cur_shift, stage + self.cur_shift))
                zooms += 1
                # mark the whole survey strand as done, so other stretches of the same tube are not re-targeted
                d_m = self.diams[-1] * 1e-9 if len(self.diams) > n_before else 10e-9
                for seg in g:
                    a = seg["angle_rad"]; h = seg["length_px"] / 2 * s.dx
                    cen = self.to_specimen(s, stage, seg["center"]); u = np.array([np.cos(a), np.sin(a)])
                    self.registry.add(cen - h * u, cen + h * u, max(d_m, 12e-9))
            self.log.append(dict(field=k, t=round(self.scope.t, 3), strands=len(strands), zooms=zooms, hits=hits,
                                 new=len(self.diams) - before, total=len(self.diams)))
            yield self.scope.t, self.estimate()
        self.shift(0, 0)
        if os.environ.get("AGENT_DUMP_DIR"):  # dev only: raw measurements for offline estimator tuning
            out = pathlib.Path(os.environ["AGENT_DUMP_DIR"]); out.mkdir(parents=True, exist_ok=True)
            key = str(abs(hash(self.line1)) % 10**12)
            (out / f"meas_{key}.json").write_text(json.dumps(dict(line1=self.line1, d=self.diams, conf=self.conf,
                                                                  t=self.meas_t, log=self.log)))


def run(scope, line1, budget_s, **kw):
    yield from Agent(scope, line1, budget_s, **kw).run()
