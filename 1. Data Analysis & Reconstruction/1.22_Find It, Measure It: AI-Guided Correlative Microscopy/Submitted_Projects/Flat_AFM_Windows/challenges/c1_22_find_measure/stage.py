"""A microscope stage for replay: the fast images are open, the slow data are given one rectangle at a time and every request is logged.

    from stage import Stage
    s = Stage("polymer_fine", log="my_run.jsonl")      # brass, polymer_fine, polymer_broad, wire_60um, wire_700um
    f = s.fast()                                       # dict of 1000 x 1000 images on one common grid
    m = s.measure("height", x, y, w, h)                # micrometres from the top left corner of the image
    s.recommend("eds", x, y, w, h, "why")              # a wish that cannot be replayed (EDS, finer scan, outside the AFM field)

Coordinates: x to the right, y down, in micrometres from the top left corner of the image. Heights are in nanometres, levelled only with what is inside
the rectangle, as in a real scan. Time is lines x 2 x width / tip speed, with the recorded speeds; the move to a new place is not included.
"""

import hashlib, json, os, sys, time, traceback
import numpy as np
from scipy.ndimage import map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.environ.get("QD_PACK", os.path.join(os.environ.get("QD_OUT", "outputs/1.22"), "fields"))
SAMPLES = {"brass": ["brass"], "polymer": ["polymer_fine", "polymer_broad"], "wire": ["wire_60um", "wire_700um"]}
GIVES = {"height": ("height",), "stiffness": ("height", "stiffness", "adhesion"), "phase": ("height", "phase")}
# names of the files that hold slow data
SLOW = ("/afm_", "/fire_", "broad_area_afm", ".fsexp", "/slow_")
_inside, _open_log = [0], []


def _watch(event, args):
    """Python calls this for every file opened and every program started: reads of slow data outside Stage go to the log."""
    if event not in ("open", "subprocess.Popen") or _inside[0] or not _open_log:
        return
    _inside[0] += 1
    try:
        if event == "open":
            p = args[0]
            if not isinstance(p, (str, bytes, os.PathLike)):
                return
            p = os.path.realpath(os.fsdecode(p))
            low = p.lower()
            if not any(k in low for k in SLOW) or low.endswith(".py") or low.endswith(".pyc"):
                return
            who = [
                f"{os.path.basename(f.filename)}:{f.lineno}"
                for f in traceback.extract_stack()[:-1]
                if "site-packages" not in f.filename and "/lib/python" not in f.filename
            ][-3:]
            for log in _open_log:
                log("OUTSIDE READ", file=p, by=who)
        else:
            for log in _open_log:
                log("program started", args=str(args[:2])[:300])
    finally:
        _inside[0] -= 1


sys.addaudithook(_watch)


class Stage:
    def __init__(self, sample, log=None):
        _inside[0] += 1
        self.info = json.load(open(os.path.join(PACK, "fields.json")))[sample]
        _inside[0] -= 1
        self.sample, self.px = sample, tuple(self.info["px_um"])
        self.size = (self.info["width_um"], self.info["height_um"])
        self.area_um2 = self.time_s = 0.0
        self.n = 0
        self._slow = None
        self.measured = np.zeros((1000, 1000), bool)
        self.log_path = log or f"stage_{sample}_{time.strftime('%H%M%S')}_{os.getpid()}.jsonl"
        self._h = "start"
        if log != os.devnull and any(f.__self__.log_path == self.log_path for f in _open_log):
            raise ValueError("this log is already in use: give every Stage its own file")
        _open_log.append(self._log)
        self._log(
            "start",
            sample=sample,
            stage_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
            command=sys.argv,
        )

    def _log(self, event, **k):
        """Each line carries a hash of the line before it, so that a line removed or changed later is seen (check_log)."""
        _inside[0] += 1
        try:
            s = json.dumps(dict(t=time.strftime("%F %T"), event=event, **k, before=self._h), default=float)
            self._h = hashlib.sha256(s.encode()).hexdigest()[:16]
            with open(self.log_path, "a" if event != "start" else "w") as f:
                f.write(s + "\n")
        finally:
            _inside[0] -= 1

    def fast(self, eds=True):
        """Fast images, all on the same 1000 x 1000 grid. eds=False leaves the element maps out, to tell what is found without them."""
        _inside[0] += 1
        try:
            with np.load(os.path.join(PACK, f"fast_{self.sample}.npz")) as z:
                d = {k: z[k] for k in z.files if eds or not k.startswith("eds_")}
        finally:
            _inside[0] -= 1
        self._log("fast", channels=sorted(d))
        return d

    def box(self, mask, margin_um=0.5):
        """Smallest rectangle (x, y, w, h in um) around a mask on the image grid, widened by a margin."""
        r, c = np.where(mask)
        x0, x1 = c.min() * self.px[0] - margin_um, (c.max() + 1) * self.px[0] + margin_um
        y0, y1 = r.min() * self.px[1] - margin_um, (r.max() + 1) * self.px[1] + margin_um
        x0, y0 = max(0, x0), max(0, y0)
        return x0, y0, min(self.size[0], x1) - x0, min(self.size[1], y1) - y0

    def pixels(self, x, y, w, h):
        """Rows and columns of a rectangle given in um."""
        c0, c1 = int(round(x / self.px[0])), int(round((x + w) / self.px[0]))
        r0, r1 = int(round(y / self.px[1])), int(round((y + h) / self.px[1]))
        return slice(max(0, r0), min(1000, max(r1, r0 + 1))), slice(max(0, c0), min(1000, max(c1, c0 + 1)))

    def measure(self, instrument, x, y, w, h, level="plane", why=""):
        """Slow data of this rectangle only. instrument: height | stiffness (with height and adhesion) | phase (with height).
        level: 'plane' (best for a window around one object), 'line' (median of each scan line, then plane: best for wide windows), or None; always computed from the lines inside the rectangle.
        Returns status ('ok', 'partly covered', 'not covered'), rows, cols, covered (mask), one array per channel (NaN where not covered), area_um2, time_s.
        """
        if instrument not in GIVES:
            raise ValueError(f"unknown instrument {instrument}: use {list(GIVES)} or recommend()")
        ask = dict(instrument=instrument, x=float(x), y=float(y), w=float(w), h=float(h), why=why)
        rows, cols = self.pixels(x, y, w, h)
        none = dict(status="not covered", rows=rows, cols=cols, area_um2=0.0, time_s=0.0)
        if instrument not in self.info["instruments"]:
            self._log("measure", **ask, status="not covered", area_um2=0, time_s=0)
            return none
        if self._slow is None:
            _inside[0] += 1
            with np.load(os.path.join(PACK, f"slow_{self.sample}.npz")) as z:
                self._slow = {k: z[k] for k in z.files}
            _inside[0] -= 1
        X, Y = self._slow["AX"][rows, cols], self._slow["AY"][rows, cols]
        ok = np.isfinite(X) & np.isfinite(Y)
        if not ok.any():
            self._log("measure", **ask, status="not covered", area_um2=0, time_s=0)
            return none
        c0, c1, r0, r1 = (
            int(np.floor(X[ok].min())),
            int(np.ceil(X[ok].max())) + 1,
            int(np.floor(Y[ok].min())),
            int(np.ceil(Y[ok].max())) + 1,
        )
        out = {}
        for k in GIVES[instrument]:
            a = self._slow[k][r0:r1, c0:c1].astype(float)
            if k == "height" and level:
                if level == "line":
                    a = a - np.median(a, 1, keepdims=True)
                v, u = np.mgrid[: a.shape[0], : a.shape[1]]
                A = np.c_[u.ravel(), v.ravel(), np.ones(a.size)]
                a = a - (A @ np.linalg.lstsq(A, a.ravel(), rcond=None)[0]).reshape(a.shape)
            b = np.full(ok.shape, np.nan)
            b[ok] = map_coordinates(a, [Y[ok] - r0, X[ok] - c0], order=1, mode="nearest")
            out["height_nm" if k == "height" else k] = b
        i = self.info["instruments"][instrument]
        area = float(ok.sum() * self.px[0] * self.px[1])
        wide = np.ptp(np.where(ok.any(0))[0]) + 1
        high = np.ptp(np.where(ok.any(1))[0]) + 1
        sec = float(high * self.px[1] / i["line_pitch_um"] * 2 * wide * self.px[0] / i["speed_um_s"])
        st = "ok" if ok.all() else "partly covered"
        new = float((ok & ~self.measured[rows, cols]).sum() * self.px[0] * self.px[1])
        self.measured[rows, cols] |= ok
        self.area_um2 += area
        self.time_s += sec
        self.n += 1
        self._log(
            "measure",
            **ask,
            status=st,
            area_um2=area,
            new_area_um2=new,
            time_s=sec,
            total_area_um2=self.area_um2,
            total_time_s=self.time_s,
        )
        return dict(status=st, rows=rows, cols=cols, covered=ok, area_um2=area, time_s=sec, **out)

    def recommend(self, instrument, x, y, w, h, why=""):
        """A measurement worth doing that this replay cannot answer: EDS, a finer SEM scan, or AFM outside its field. Costs nothing here, is logged."""
        self._log("recommend", instrument=instrument, x=float(x), y=float(y), w=float(w), h=float(h), why=why)

    def report(self, labels, objects):
        """The program's answer at this moment: label image on the 1000 x 1000 grid (0 = nothing) and, per label, dict(id, cls, p, why).
        cls = one word or short name of the family, p = how sure (0-1), why = the channels behind it. Call it before the first measurement and after each one.
        """
        _inside[0] += 1
        try:
            self._k = getattr(self, "_k", -1) + 1
            d = os.path.splitext(self.log_path)[0] + "_reports"
            if self.log_path != os.devnull:
                os.makedirs(d, exist_ok=True)
                L = np.asarray(labels)
                f = os.path.join(d, f"{self._k:04d}.npz")
                if L.shape != (1000, 1000):
                    raise ValueError("labels must be 1000 x 1000, the image grid of the field")
                np.savez_compressed(
                    f,
                    labels=L.astype(np.uint16),
                    objects=json.dumps(list(objects), default=str),
                    area_um2=self.area_um2,
                    time_s=self.time_s,
                    n=self.n,
                )
                sha = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
        finally:
            _inside[0] -= 1
        if self.log_path != os.devnull:
            self._log("report", file=os.path.basename(f), sha256=sha, objects=len(objects), total_area_um2=self.area_um2)

    def summary(self):
        """Measurements, area scanned (a place scanned twice counts twice), scan time without the time to approach and move."""
        return dict(sample=self.sample, measurements=self.n, area_um2=round(self.area_um2, 2), time_s=round(self.time_s, 1))


def check_log(path):
    """True if no line was changed or removed (the end of the file excepted); and the list of reads outside Stage."""
    h, good, bad = "start", True, []
    for s in open(path).read().splitlines():
        d = json.loads(s)
        good &= d["before"] == h
        h = hashlib.sha256(s.encode()).hexdigest()[:16]
        if d["event"] == "OUTSIDE READ":
            bad.append(d)
    return good, bad


if __name__ == "__main__":
    for k in [v for q in SAMPLES.values() for v in q]:
        s = Stage(k, log=os.devnull)
        f = s.fast()
        print(k, s.size, "um;", ", ".join(sorted(f)))
        print("   ", s.info["instruments"], s.info["note"])
