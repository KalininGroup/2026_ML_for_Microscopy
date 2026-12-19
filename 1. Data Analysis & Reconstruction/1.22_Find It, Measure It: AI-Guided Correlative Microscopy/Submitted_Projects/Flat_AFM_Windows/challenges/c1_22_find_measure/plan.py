"""Which place to measure next, with which instrument, when to stop, and whether the plan is worth it at all.

Value of a window = sum over the objects inside of (doubt) x (what the answer teaches: its own size, and the doubt of the objects that look alike),
divided by the time (scan plus approach). Windows grow to take in neighbours when that is worth the time. Every sixth measurement goes to a place that looks empty.

What can confirm what:
- film: the AFM reading gives a name of its own, which can contradict the prediction. A family is confirmed when two readings in a row agree with the name predicted.
- metal: the name comes from the element maps or from the image; the AFM cannot contradict it. There the AFM answers another question, the relief. A family is
  settled when two reliefs in a row agree with each other, or when five examples show that the relief is not uniform. The name stays "not tested by AFM".
"""

import numpy as np
from scipy import ndimage as ndi
import learn

APPROACH_S = 30.0  # time to move and approach, per measurement: our assumption, the files do not give it
EMPTY_EVERY = 6
MIN_SIDE, MAX_SIDE = 1.5, 4.0  # um, for one object
WIDE = (5.0, 7.0)  # um, windows that take in neighbours
EDS_S = {
    "brass": 4050,
    "polymer_fine": 4050,
}  # recorded time of the element maps (sidecar files); for the wire it is not in the files


class Planner:
    def __init__(self, stage, O, X, d, minutes=20.0, stop=True, temper=None, approach=APPROACH_S, listen=None):
        self.s, self.O, self.X, self.d, self.px = stage, O, X, d, d["px"]
        self.minutes, self.stop, self.approach = minutes, stop, approach
        self.eds_s = EDS_S.get(stage.sample) if d["eds"] else 0
        self.solid = X["solid"]
        self.fixed = temper
        self.temper = temper or 1.0
        self.cut = None
        self.readings = []
        self.order = []
        self.looked = []
        self.big = None
        self.wide = None
        self.S = learn.alike(O)
        self.steps = []
        self.wishes = []
        self.scale = {1: [], -1: []}
        self.extra = []
        Z = lambda: np.zeros((1000, 1000), bool)
        self.known, self.out, self.busy, self.done, self.reached = Z(), Z(), Z(), Z(), Z()
        self.tries = []
        self.closed = {}
        self.relief = {}
        self.varied = set()
        self.maps = []
        self.seen_empty = dict(windows=0, area=0.0, objects=0)
        self.listen = listen
        self.time = 0.0
        self.soft = None
        for o in O:
            if o["kind"] in ("small", "grain", "spot", "body", "void"):
                self.known |= o["mask"]
            if o["kind"] in ("small", "grain", "void"):
                self.busy |= o["mask"]
        self.scratch = ndi.binary_dilation(X["lines"] > 0, iterations=3) if self.solid else Z()
        self.windows = [self.window(o) for o in O]
        learn.update(O, self.S, self.temper)
        self.report()

    # ---- geometry and time
    def window(self, o):
        """Rectangle (x, y, w, h) in um for one object; for a large one, a window across the sharpest, least scratched part of its border."""
        W, H = self.s.size
        r, c = np.where(o["mask"])
        px = self.px
        x0, x1, y0, y1 = c.min() * px[0], (c.max() + 1) * px[0], r.min() * px[1], (r.max() + 1) * px[1]
        side = max(x1 - x0, y1 - y0)
        if side > MAX_SIDE - 1.0:
            rim = o["mask"] ^ ndi.binary_erosion(o["mask"], border_value=1)
            rim[:30] = rim[-30:] = False
            rim[:, :30] = rim[:, -30:] = False
            rim &= self.X["mask"]
            if self.solid:
                rim &= ndi.binary_erosion(self.X["seen"], iterations=25, border_value=1)
            if not rim.any():
                rim = o["mask"]
            n = [max(3, int(3.0 / p)) for p in px]
            bad = ndi.uniform_filter((self.scratch | self.known & ~o["mask"]).astype(float), size=(n[1], n[0]))
            half = ndi.uniform_filter(o["mask"].astype(float), size=(n[1], n[0]))
            far = ndi.uniform_filter(self.out.astype(float), size=(n[1], n[0]))
            q = np.where(rim, -bad - 2 * np.abs(half - 0.5) - 3 * far, -9)
            i, j = np.unravel_index(q.argmax(), q.shape)
            cx, cy, w, h = (j + 0.5) * px[0], (i + 0.5) * px[1], 3.0, 3.0
        else:
            m = max(0.5, 0.3 * side)
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, max(MIN_SIDE, x1 - x0 + 2 * m), max(MIN_SIDE, y1 - y0 + 2 * m)
        return self.fit(cx, cy, w, h)

    def fit(self, cx, cy, w, h):
        W, H = self.s.size
        w, h = min(w, W), min(h, H)
        return (float(np.clip(cx - w / 2, 0, W - w)), float(np.clip(cy - h / 2, 0, H - h)), float(w), float(h))

    def scan(self, w, h, instrument="height"):
        i = self.s.info["instruments"].get(instrument)
        v, p = (i["speed_um_s"], i["line_pitch_um"]) if i else (24.0, 0.05)
        return 2 * w * h / p / v

    def reach(self, x, y):
        """Can the AFM get there? Learnt from the answers so far (the program is not told where the covered field lies)."""
        if not self.tries:
            return 1.0
        T = np.array(self.tries)
        w = np.exp(-((T[:, 0] - x) ** 2 + (T[:, 1] - y) ** 2) / (2 * (0.1 * self.s.size[0]) ** 2))
        return float((0.7 + (w * T[:, 2]).sum()) / (1 + w.sum()))

    # ---- value
    def family(self, o):
        return (o["kind"], o["cls"])

    def settled(self, k):
        return self.closed.get(k, 0) >= 2 or k in self.varied

    def doubt(self):
        """What the AFM can still teach. Film: 1 - certainty of the name. Metal: the relief, unknown until alike objects were measured."""
        M = np.array([1.0 if o["measured"] else 0.0 for o in self.O])
        out = 0.5 / (1 + 2 * (self.S @ M)) if self.solid else np.array([1 - o["sure"] for o in self.O])
        out[M > 0] = 0
        return out

    def worth(self):
        D = self.doubt()
        self.D = D
        A = np.array([min(1.0, np.sqrt(o["area_um2"]) / 3) for o in self.O])
        same = (self.S * D[None]).sum(1)
        lone = 1 - np.minimum(1, np.sort(self.S - np.eye(len(self.O)), 1)[:, -3:].mean(1))
        v = D * (0.15 + A + np.minimum(1, same / 20) + 0.5 * lone)
        for i, o in enumerate(self.O):
            k = self.family(o)
            v[i] *= (
                {"line": 0.0, "mount": 0.0, "spot": 0.0, "void": 0.3}.get(o["kind"], 1.0)
                * (0.15 if self.settled(k) else 1.0)
                * (0.2 if "noise" in o["cls"] else 1.0)
            )
            if o.get("blank"):
                v[i] = 0
        return v

    def best(self):
        v = self.worth()
        C = np.array([(o["x_um"], o["y_um"]) for o in self.O])
        R = np.array([o["length_um"] / 2 for o in self.O])
        fam = [self.family(o) for o in self.O]
        live = np.array([v[i] > 0 and not o["measured"] and not o.get("failed") for i, o in enumerate(self.O)])
        out = None
        if self.big:
            live &= np.array(self.unread())  # after the scan only families that were never read are still worth an approach
        for i in [j for j in np.argsort(-v)[:120] if live[j]]:
            x, y, w, h = self.windows[i]
            boxes = [(x, y, w, h)]
            if self.s.size[0] < 100:
                boxes += [
                    self.fit(x + w / 2 + a * (z - w) / 3, y + h / 2 + b * (z - h) / 3, z, z)
                    for z in WIDE
                    for a in (-1, 0, 1)
                    for b in (-1, 0, 1)
                ]
            for q, (x, y, w, h) in enumerate(boxes):
                r, c = self.s.pixels(x, y, w, h)
                out_share = self.out[r, c].mean()
                if q and out_share > 0.02:
                    continue
                inside = np.where(live & (C[:, 0] - R > x) & (C[:, 0] + R < x + w) & (C[:, 1] - R > y) & (C[:, 1] + R < y + h))[0]
                n = {}
                g = v[i]
                n[fam[i]] = 1
                for j in inside[np.argsort(-v[inside])]:
                    if j != i and n.get(fam[j], 0) < 3:
                        n[fam[j]] = n.get(fam[j], 0) + 1
                        g += 0.7 * v[j] / n[fam[j]]
                g *= (
                    (1 - min(0.7, 2 * self.scratch[r, c].mean()))
                    * (1 - 0.8 * self.done[r, c].mean())
                    * self.reach(x + w / 2, y + h / 2)
                    / (self.scan(w, h) + self.approach)
                )
                if out is None or g > out[0]:
                    out = (float(g), int(i), (x, y, w, h), float(self.scratch[r, c].mean()))
        return out

    def empty(self):
        """The place farthest from every object, scratch and earlier window, weighted with the chance to reach it."""
        b = self.known | self.scratch | self.done | self.out | ~self.X["mask"]
        e = np.ones((1000, 1000), bool)
        e[60:-60, 60:-60] = False
        D = ndi.distance_transform_edt(~(b | e))
        best = None
        for y, x in sorted({tuple(p) for p in np.argwhere((D == ndi.maximum_filter(D, 41)) & (D > 8))}, key=lambda p: -D[p])[:60]:
            q = (
                min(D[y, x], 40)
                * self.reach((x + 0.5) * self.px[0], (y + 0.5) * self.px[1]) ** 2
                * min([1.0] + [0.1 + np.hypot(a - x, b - y) / 250 for a, b in self.looked])
            )  # spread over the field
            if best is None or q > best[0]:
                best = (q, x, y)
        return None if best is None else self.fit((best[1] + 0.5) * self.px[0], (best[2] + 0.5) * self.px[1], 2.5, 2.5)

    # ---- one step
    def why(self, i):
        o = self.O[i]
        n = int((self.S[i] > 0.5).sum() - 1)
        alike = f"; {n} look alike" if n else ""
        if self.solid:
            h = self.relief.get(self.family(o))
            a = "another" if h else "an" if o["cls"][0] in "aeiou" else "a"
            return (
                f"step at one place of the border of {a} {o['cls']}"
                if o["kind"] == "body"
                else (
                    f"height step of {a} {o['cls']}"
                    if o["kind"] != "region"
                    else f"height step at the border of {'another piece of ' if h else ''}{o['cls']}"
                )
            ) + alike
        p = sorted(o["p"].items(), key=lambda t: -t[1])
        return f"{p[0][0]} or {p[1][0]}? ({100 * p[0][1]:.0f} %)" + alike

    def take(self, box, why, i=None, instrument="height", level="plane"):
        x, y, w, h = box
        big = i is not None and self.O[i]["kind"] in ("region", "body") or i is not None and self.O[i]["length_um"] > MAX_SIDE - 1
        m = self.s.measure(instrument, x, y, w, h, level=level, why=why)
        cx, cy = x + w / 2, y + h / 2
        if m["status"] == "not covered":
            self.out[m["rows"], m["cols"]] = True
            self.tries.append((cx, cy, 0.0))
            self.s.recommend(instrument, x, y, w, h, why=why + " (no AFM data here)")
            if i is not None:
                self.move(i, big)
            return None
        self.out[m["rows"], m["cols"]] |= ~m["covered"]
        self.reached[m["rows"], m["cols"]] |= m["covered"]
        self.tries.append((cx, cy, 1.0))
        self.time += m["time_s"] + self.approach
        self.done[m["rows"], m["cols"]] |= m["covered"]
        got = []
        soft_step = instrument == "stiffness"
        for j, o in enumerate(self.O):
            if o["kind"] in ("line", "mount", "spot") or o.get("blank") or o["measured"] and not (soft_step and j == i):
                continue
            sub = o["mask"][m["rows"], m["cols"]]
            if not sub.any() or not (
                sub.sum() >= 0.9 * o["mask"].sum() or j == i or o["kind"] in ("region", "body") and 0.25 < sub.mean() < 0.75
            ):
                continue
            r = learn.read_window(o, m, self.solid, self.px, self.busy, self.cut)
            if r is None:
                continue
            r["predicted"] = o["cls"]
            r["predicted_sure"] = round(o["sure"], 3)
            self.readings += [(j, o["cls"], o["plain_sure"])] if not self.solid and not soft_step else []
            self.order += [j] if not soft_step else []
            o["measured"] = r
            got.append(j)
            f = o["features"]["height"]
            if (
                self.d["hsaved"] is not None
                and o["kind"] in ("small", "grain")
                and abs(f) > 1
                and r["relief"] != "flat"
                and np.sign(f) == np.sign(r["height_nm"])
            ):
                self.scale[int(np.sign(f))].append((r["height_nm"] / f, abs(r["height_nm"])))
        new = learn.only_afm(m, self.known | self.scratch, self.px)
        kept = 0
        for q, sg in new:
            M = np.zeros((1000, 1000), bool)
            M[m["rows"], m["cols"]] = q
            o = self.found_by_afm(M, m)
            if o:
                self.extra.append(o)
                self.known |= M
                kept += 1
        if i is not None and not self.O[i]["measured"]:
            self.move(i, big)
        if (
            self.d["hsaved"] is not None
            and min(m["covered"].shape) > 20
            and m["covered"].mean() > 0.95
            and not soft_step
            and level == "plane"
        ):
            self.maps.append((box, m["height_nm"], m["covered"], m["rows"], m["cols"]))
        if level == "line" and self.d["hsaved"] is not None:
            self.wide = (box, m["height_nm"], m["covered"] & ~self.before_scan[m["rows"], m["cols"]], m["rows"], m["cols"])
        if not soft_step:
            [self.judge(self.O[j]) for j in got]
        if not self.solid:
            self.relearn()
        learn.update(self.O, self.S, self.temper)
        return m, got, kept

    def relearn(self):
        """After each window on film, from the readings of this plan alone: the cut between island and bit, then the exponent on the votes."""
        R = [o for o in self.O + self.extra if o["measured"] and o["measured"].get("steep")]
        new = learn.own_cut([o["measured"]["steep"] for o in R])
        if new is not None and new != self.cut:
            self.cut = new
            for o in R:
                r = o["measured"]
                c, w, _ = learn.raised_name(r["steep"], new, o["prior"])
                if r["cls"] == "hill" and c == "island":
                    continue
                q = r["raised_sure"]
                r.update(cls=c, decided=True, p={c: q * w, "bit" if c == "island" else "island": q * (1 - w), "no relief": 1 - q})
                o.update(cls=c, p=r["p"], sure=min(learn.CAP, r["p"][c])) if o["kind"] == "afm only" else None
            self.closed, self.relief = {}, {}
            [self.judge(self.O[j]) for j in self.order]
        self.temper = self.fixed or learn.own_exponent(
            [(q, self.O[j]["measured"]["cls"] == c) for j, c, q in self.readings if self.O[j]["measured"].get("decided", True)]
        )

    def judge(self, o):
        """Did this reading confirm the family? Only a reading that could have said otherwise counts."""
        r = o["measured"]
        k = (o["kind"], r["predicted"])
        nm, lab = self.relief.setdefault(k, ([], []))
        if self.solid:
            agree = (
                bool(nm)
                and lab[-1] == r["relief"]
                and abs(nm[-1] - r["height_nm"]) <= max(10.0, 0.5 * max(abs(nm[-1]), abs(r["height_nm"])))
            )
            self.closed[k] = 2 if agree or self.closed.get(k, 0) >= 2 else 1
            nm.append(r["height_nm"])
            lab.append(r["relief"])
            if len(nm) >= 5 and (self.closed[k] < 2 or max(lab.count(q) for q in set(lab)) < 0.8 * len(lab)):
                self.varied.add(k)
                self.closed[k] = 0
        elif not r.get("decided", True):
            nm.append(r["height_nm"])
            lab.append("raised")  # raised, but island or bit not decided yet: confirms nothing
        else:
            nm.append(r["height_nm"])
            lab.append(r["cls"])
            self.closed[k] = self.closed.get(k, 0) + 1 if r["cls"] == r["predicted"] else 0

    def move(self, i, big):
        """No answer here. A large object has a long border: try two other places on it, away from where the AFM has no data."""
        o = self.O[i]
        o["moved"] = o.get("moved", 0) + 1
        o["failed"] = not big or o["moved"] > 2
        if not o["failed"]:
            self.windows[i] = self.window(o)

    def found_by_afm(self, M, m):
        r, c = np.where(M)
        px = self.px
        w = np.sqrt(M.sum() * px[0] * px[1] * 4 / np.pi)
        o = dict(
            mask=M,
            kind="afm only",
            how="slow window",
            features={},
            prior={k: 1 / 4 for k in ("island", "bit", "hole", "hill")},
            size_um=float(w),
            length_um=float(w),
            area_um2=float(M.sum() * px[0] * px[1]),
            x_um=float(c.mean() * px[0]),
            y_um=float(r.mean() * px[1]),
            channels=[],
            elements={},
            teacher=None,
        )
        a = learn.read_window(o, m, self.solid, px, self.busy, self.cut)
        if a is None or a["relief"] == "flat":
            return None
        if self.solid:
            a["cls"], a["p"] = "relief only", {
                "relief only": 0.7,
                "scratch": 0.3,
            }  # a step without any contrast in the fast images; on metal the AFM gives no name
        o.update(measured=a, p=a["p"], cls=a["cls"], sure=a["p"][a["cls"]])
        return o

    def run(self, max_steps=200):
        misses = 0
        whole = self.scan(*self.s.size) + self.approach
        while len(self.steps) < max_steps and self.time < 60 * self.minutes:
            if self.big and not any(self.unread()):
                self.reason = "the scan has read its rectangle, and no family is left untried"
                break
            n = len(self.steps)
            instrument = "height"
            todo = (
                []
                if self.solid or self.soft or "stiffness" not in self.s.info["instruments"]
                else [j for j, o in enumerate(self.O) if o["measured"] and o["measured"].get("open")]
            )
            look = not self.big and n % EMPTY_EVERY == EMPTY_EVERY - 1
            box = None
            b = None
            if len(todo) >= 1:
                i = todo[0]
                b = (0, i, self.windows[i], 0.0)
                instrument = "stiffness"
                why = "flat and raised: a soft domain, or film over a hill? Height cannot tell, stiffness can"
            elif look:
                box = self.empty()
            if box is None and b is None:
                b = self.best()
                why = self.why(b[1]) if b else ""
            if box is None and b is None:
                self.reason = "nothing left that the AFM can reach"
                break
            if misses > 25 and not any(t[2] for t in self.tries):
                self.reason = "the data set holds no AFM here"
                break
            if (
                self.stop and box is None and not todo and n > 2 and self.enough()
            ):  # names settled: some time for what the fast images cannot show
                if (
                    self.seen_empty["windows"] < 4
                    and (box := self.empty()) is not None
                    and self.reach(box[0] + 1.2, box[1] + 1.2) > 0.4
                ):
                    pass
                else:
                    self.reason = "families settled"
                    break
            t, w, h = self.one_scan()
            if (
                self.stop and not self.big and self.each_once() and self.time > t
            ):  # the single windows have already cost more than one scan of all these places: take that scan, it reads everything inside
                if self.time + t > 60 * self.minutes:
                    self.reason = "one scan of all these places costs less than going on, but it no longer fits in the time given"
                    break
                self.before_scan = self.done.copy()
                wide = self.rectangle()
                why = "the single windows have cost as much as one scan of all these places: take the scan"
                r = self.take(wide, why, None, "height", "line")
                self.big = (t, n, self.time - t)
                if r:
                    self.note(n, wide, "height", why, None, 0.0, r[1], r[2])
                continue
            i = None if box else b[1]
            why = "looks empty: is there anything the fast images cannot show?" if box else why
            r = self.take(box or b[2], why, i, instrument)
            if r is None:
                misses += 1
                if misses > 150:
                    self.reason = "too many places without AFM data"
                    break
                continue
            m, got, new = r
            if todo and instrument == "stiffness":
                z = self.O[i]["measured"]
                self.soft = "soft" if z.get("softness_z") is not None and z["softness_z"] < -1 else "not softer than the film"
                z["open"] = None
                for o in self.O:
                    if o["measured"] and o["measured"].get("open"):
                        o["measured"]["open"] = None
            if box:
                self.looked.append(((box[0] + box[2] / 2) / self.px[0], (box[1] + box[3] / 2) / self.px[1]))
                self.seen_empty["windows"] += 1
                self.seen_empty["area"] += m["area_um2"]
                self.seen_empty["objects"] += new
            self.note(n, box or b[2], instrument, why, i, 0.0 if box else round(b[3], 2), got, new)
        else:
            self.reason = "time used up"
        self.reason += self.left_open()
        self.dark_grains()
        self.heights()
        self.cost()
        self.verdicts()
        self.other_instruments()
        return self

    def enough(self):
        """Every family that still has unmeasured members is settled; single large pieces count as families."""
        n = {}
        for o in self.O:
            if (
                o["kind"] not in ("line", "mount", "spot")
                and "noise" not in o["cls"]
                and not o["measured"]
                and not o.get("failed")
                and not o.get("blank")
            ):
                n.setdefault(self.family(o), []).append(o["sure"])
        return all(self.settled(k) for k, v in n.items() if len(v) >= 2 or k[0] in ("region", "body"))

    def left_open(self):
        """Families that were never read, or not settled: named, not hidden."""
        n = {}
        for o in self.O:
            if (
                o["kind"] in ("region", "body", "small", "grain", "void", "group")
                and "noise" not in o["cls"]
                and not o.get("blank")
                and not o.get("zone")
            ):
                n.setdefault(self.family(o), []).append(bool(o["measured"]))
        never = sorted({k[1] for k, v in n.items() if not any(v) and k not in self.relief} - {k[1] for k in self.relief})
        half = sorted({k[1] for k, v in n.items() if any(v) and len(v) > 1 and not self.settled(k)})
        return (f"; never measured: {', '.join(never)}" if never and self.steps else "") + (
            f"; not settled: {', '.join(half)}" if half else ""
        )

    def unseen(self):
        """Objects that the fast images miss, per 100 um2, from the windows on empty-looking ground, with the exact 95 % range for counts."""
        from scipy.stats import chi2

        k, a = self.seen_empty["objects"], self.seen_empty["area"]
        return (
            None
            if a <= 0
            else dict(
                objects=k,
                area_um2=round(a, 1),
                per_100um2=round(100 * k / a, 1),
                low=round(100 * (chi2.ppf(0.025, 2 * k) / 2 if k else 0) / a, 1),
                high=round(100 * chi2.ppf(0.975, 2 * k + 2) / 2 / a, 1),
            )
        )

    def note(self, n, box, instrument, why, i, scratched, got, new):
        self.steps.append(
            dict(
                n=n + 1,
                box=box,
                instrument=instrument,
                why=why,
                target=i,
                scratched=scratched,
                objects=got,
                new=new,
                area_um2=self.s.area_um2,
                time_s=self.time,
                sure=float(np.mean([o["sure"] for o in self.O])),
                answers=[
                    dict(
                        id=j + 1,
                        predicted=self.O[j]["measured"]["predicted"],
                        sure=self.O[j]["measured"]["predicted_sure"],
                        found=self.O[j]["measured"]["cls"],
                        relief=self.O[j]["measured"]["relief"],
                        height_nm=self.O[j]["measured"]["height_nm"],
                        softness_z=self.O[j]["measured"]["softness_z"],
                    )
                    for j in got
                ],
            )
        )
        self.report()

    def rectangle(self):
        r, c = np.where(self.reached)
        return (
            float(c.min() * self.px[0]),
            float(r.min() * self.px[1]),
            float((np.ptp(c) + 1) * self.px[0]),
            float((np.ptp(r) + 1) * self.px[1]),
        )

    def unread(self):
        seen = {k[1] for k in self.relief}
        return [
            o["kind"] in ("region", "body", "small", "grain", "void", "group")
            and o["cls"] not in seen
            and "noise" not in o["cls"]
            and not o.get("blank")
            and not o.get("zone")
            and not o["measured"]
            and not o.get("failed")
            for o in self.O
        ]

    def each_once(self):
        """Has every family of two or more been read at least once, or tried without data? Before that a small scan around the first places answers nothing."""
        n = {}
        seen = {k[1] for k in self.relief}
        for o in self.O:
            if (
                o["kind"] in ("region", "body", "small", "grain", "void", "group")
                and "noise" not in o["cls"]
                and not o.get("blank")
                and not o.get("zone")
            ):
                n.setdefault(o["cls"], []).append(bool(o["measured"] or o.get("failed")))
        return all(c in seen or any(v) for c, v in n.items() if len(v) >= 2)

    # ---- after the plan
    def cost(self):
        """The plan against one plain scan, in seconds: of the whole image, and of the smallest rectangle that holds all places where the AFM answered."""
        W, H = self.s.size
        self.costs = dict(
            plan_s=round(self.time),
            windows=len(self.steps),
            eds_map_s=self.eds_s,
            scan_whole_image_s=round(self.scan(W, H) + self.approach),
        )
        t = None
        if self.reached.any():
            t, w, h = self.one_scan()
            self.costs.update(scan_same_places_s=round(t), same_places_um=[round(w, 1), round(h, 1)])
            if self.big:
                t0, n0, before = self.big
                self.costs.update(scan_taken_s=round(t0), windows_before_scan_s=round(before))
                self.costs["advice"] = (
                    f"Scan here, do not pick places: one height scan of {w:.0f} x {h:.0f} um ({t0:.0f} s) reads all of them; the {n0} single windows before it cost {before:.0f} s."
                )
            elif t <= self.time:
                self.costs["advice"] = (
                    f"Scan here, do not pick places: one height scan of {w:.0f} x {h:.0f} um would take {t:.0f} s; the plan took {self.time:.0f} s."
                )
            else:
                self.costs["advice"] = (
                    f"The plan pays: {self.time:.0f} s against {t:.0f} s for one height scan of the {w:.0f} x {h:.0f} um that hold all these places."
                )
            n, single = (self.big[1], self.big[2]) if self.big else (len(self.steps), self.time)
            self.costs["single_windows"] = n
            self.costs["single_windows_s"] = round(single)
            self.costs["break_even_approach_s"] = (
                round((t - self.approach - (single - n * self.approach)) / (n - 1), 1) if n > 1 else None
            )  # the approach time at which picking places and one scan cost the same
        else:
            self.costs["advice"] = "No AFM data in this field: nothing to compare."

    def one_scan(self):
        r, c = np.where(self.reached)
        if not len(r):
            return 1e9, 0.0, 0.0
        w, h = np.ptp(c) * self.px[0], np.ptp(r) * self.px[1]
        return self.scan(w, h) + self.approach, w, h

    def verdicts(self):
        """Per family: what the name rests on, what the AFM said, and whether that could have proved the name wrong."""
        F = {}
        for o in self.O:
            if (
                o["kind"] not in ("line", "mount", "spot")
                and "noise" not in o["cls"]
                and not o.get("blank")
                and not o.get("merged")
            ):
                F.setdefault(self.family(o), []).append(o)
        self.table_v = []
        for k, L in sorted(F.items(), key=lambda t: -len(t[1])):
            nm, lab = self.relief.get(k, ([], []))
            n = len(nm)
            base = ", ".join(L[0]["channels"])
            rng = f"{min(nm):+.0f}" + (f" to {max(nm):+.0f}" if n > 1 else "") + " nm" if n else None
            if not n:
                v = "not measured"
            elif not self.solid:
                v = (
                    f"AFM agreed {lab.count(k[1])} of {n} times"
                    + (", confirmed" if self.settled(k) else ", not confirmed")
                    + (f" ({lab.count('raised')} only 'raised')" if "raised" in lab else "")
                )
            else:
                top = max(set(lab), key=lab.count)
                m = lab.count(top)
                v = f"relief {rng}: " + ("one piece only" if n == 1 else f"{top}, {m} of {n}" if m >= 0.8 * n else "not uniform")
                v += (
                    f"; a {k[1]} must lie lower: {lab.count('sunk')} of {n} do"
                    if k[0] == "void"
                    else "; the name is not tested by AFM"
                )
            self.table_v.append(
                dict(family=k[1], kind=k[0], number=len(L), name_rests_on=base, measured=n, relief_nm=rng, verdict=v)
            )

    def heights(self):
        """Height from the instrument's BSD map, times a factor learnt here, one for raised and one for sunk objects. No number without three examples that agree
        within 40 %, and none beyond 1.3 times the largest height measured."""
        self.height_factor = {}
        for sg, L in self.scale.items():
            a = np.array([q[0] for q in L])
            f = float(np.median(a)) if len(a) else None
            sp = float(1.4826 * np.median(np.abs(a / f - 1))) if len(a) else None
            self.height_factor["raised" if sg > 0 else "sunk"] = dict(
                examples=len(a),
                factor=f,
                spread=sp,
                used=bool(len(a) >= 3 and sp < 0.4),
                largest_nm=float(max((q[1] for q in L), default=0)),
            )
        for o in self.O:
            h = o["features"]["height"]
            F = self.height_factor["raised" if h > 0 else "sunk"]
            e = h * F["factor"] if F["used"] and o["kind"] in ("small", "grain") else None
            o["height_est_nm"] = (
                o["measured"]["height_nm"]
                if o["measured"]
                else round(e, 1) if e is not None and abs(e) <= 1.3 * F["largest_nm"] else None
            )

        for o in self.extra:
            o["height_est_nm"] = o["measured"]["height_nm"]

    def geometry(self):
        """BSD height against AFM height inside the measured windows, for the height saved by the instrument and for our own from the quadrants: share of the height
        variance explained as it is, and with one factor taken from the other windows. The large scan is a second test: only the part that no window had measured before,
        with the factor from the windows."""
        if self.d["hsaved"] is None:
            return dict(
                windows=[],
                explained_as_saved=None,
                explained_with_factor=None,
                explained_as_saved_without_the_strongest_window=None,
            )
        return dict(
            self.compare(1000 * self.d["hsaved"]),
            source="height channel saved by the instrument",
            own=dict(self.compare(1000 * self.d["hown"]), source="our own integration of the four quadrants"),
        )

    def compare(self, B):
        out = []
        P = []
        ss = lambda a: float((a * a).sum())

        def pair(h, ok, r, c, lines=False):
            b = B[r, c]
            a = np.where(ok, h, np.nanmedian(h))
            if lines:
                b = b - np.median(b, 1, keepdims=True)  # the AFM scan was levelled line by line: the same for the BSD height
            y, x = np.mgrid[: h.shape[0], : h.shape[1]]
            A = np.c_[x[ok], y[ok], np.ones(ok.sum())]
            lev = lambda z: z[ok] - A @ np.linalg.lstsq(A, z[ok], rcond=None)[0]
            return lev(ndi.gaussian_filter(a, 2)), lev(ndi.gaussian_filter(b, 2))

        for box, h, ok, r, c in self.maps:
            P.append(pair(h, ok, r, c))
        fit = lambda Q: sum((x * z).sum() for x, z in Q) / max(sum(ss(z) for x, z in Q), 1e-9) if Q else None
        e = lambda a, q, k: None if k is None else float(1 - ss(a - k * q) / ss(a))
        for i, (a, q) in enumerate(P):
            f = fit([p for j, p in enumerate(P) if j != i])
            out.append(
                dict(
                    box=self.maps[i][0],
                    afm_rms_nm=float(a.std()),
                    correlation=float(np.corrcoef(a, q)[0, 1]),
                    explained_as_saved=e(a, q, 1.0),
                    factor_from_other_windows=f,
                    explained_with_factor=e(a, q, f),
                    error_rms_nm=None if f is None else float(np.sqrt(((a - f * q) ** 2).mean())),
                )
            )
        tot = sum(ss(a) for a, q in P)
        pooled = lambda F: float(1 - sum(ss(a - f * q) for (a, q), f in zip(P, F)) / tot) if P else None
        big = int(np.argmax([ss(a) for a, q in P])) if P else None
        rest = [p for j, p in enumerate(P) if j != big]
        R = dict(
            windows=out,
            explained_as_saved_without_the_strongest_window=(
                float(1 - sum(ss(a - q) for a, q in rest) / sum(ss(a) for a, q in rest)) if rest else None
            ),
            explained_as_saved=pooled([1.0] * len(P)),
            explained_with_factor=pooled([w["factor_from_other_windows"] for w in out]) if len(P) > 1 else None,
            large_scan=None,
        )
        if self.wide:
            box, h, ok, r, c = self.wide
            if ok.sum() > 500:
                a, q = pair(h, ok, r, c, True)
                f = fit(P)
                R["large_scan"] = dict(
                    box=box,
                    area_um2=float(ok.sum() * self.px[0] * self.px[1]),
                    afm_rms_nm=float(a.std()),
                    correlation=float(np.corrcoef(a, q)[0, 1]),
                    explained_as_saved=e(a, q, 1.0),
                    factor_from_windows=f,
                    explained_with_factor=e(a, q, f),
                )
        return R

    def dark_grains(self):
        """Grains darker than every material of the sample are voids, whatever the element map says: X-rays also come from the walls and from below. Only where the AFM
        did not contradict it: when it read dark places of this field and none of them lies lower, darkness proves nothing and the names stay.
        """
        read = [o["measured"]["relief"] for o in self.O if o["kind"] == "void" and o["measured"]]
        G_ = [o for o in self.O if o["kind"] == "grain" and not o.get("blank")]
        self.renamed = []
        if not self.solid or len(G_) < 20 or read and "sunk" not in read:
            return
        a = ndi.gaussian_filter(self.d["se"], 1.2)
        C = self.X["comp"]["classes"]
        n = self.X["mask"].sum()
        free = np.zeros(C.shape, bool)
        loc = ndi.median_filter(a[::4, ::4], 31).repeat(4, 0).repeat(4, 1)[: a.shape[0], : a.shape[1]]
        r = a / np.maximum(loc, 1e-9)  # r: against the surroundings, for slow changes of brightness
        for o in self.O:
            if o["kind"] in ("small", "void", "line"):
                free |= o["mask"]
        floor = []
        for i in self.X["comp"]["centres"]:  # the ordinary brightness of every material that fills a tenth of the sample or more
            w = (C == i) & ~free
            q, z = a[w], r[w]
            if len(q) > 0.1 * n:
                m, k = np.median(q), np.median(z)
                floor.append((m - 3 * 1.4826 * np.median(np.abs(q - m)), m, k - 3 * 1.4826 * np.median(np.abs(z - k))))
        if not floor:
            return
        limit, m, near = min(floor)
        for o in G_:
            x = float(np.median(a[o["mask"]]))
            if x >= (m if o["cls"] in ("bundle", "filament") else limit) and np.median(r[o["mask"]]) >= near:
                continue  # niobium and tin are brighter than copper: a bundle darker than copper is none
            p = 0.6 + 0.3 * float(np.clip((m - x) / (0.25 * m), 0, 1))
            was = o["cls"]
            o.update(cls="pore", sure=p, p={"pore": p, was: 1 - p}, channels=["SE darkness", "shape"], teacher=None)
            self.renamed.append((was, round(float(x / m), 2), round(o["area_um2"], 1)))
        for q in self.O:  # a void found twice is one thing
            if q["kind"] == "void":
                for o in G_:
                    if o["cls"] == "pore" and (ndi.binary_dilation(q["mask"], iterations=3) & o["mask"]).any():
                        o["mask"] = o["mask"] | q["mask"]
                        q["merged"] = True
                        break

    def other_instruments(self):
        """Wishes: AFM places that gave no data, then EDS and a finer scan; at most two per reason, the most useful first."""
        v = self.worth()
        n = {}
        self.wishes = []
        afm = bool(self.s.info["instruments"])
        for i in np.argsort(-v) if afm else []:
            o = self.O[i]
            k = (o["kind"] == "grain", o["cls"])
            if v[i] <= 0 or o["measured"] or n.get(k, 0) >= 2 or len(self.wishes) >= 5 or self.settled(self.family(o)):
                continue
            x, y, w, h = self.windows[i]
            if any(abs(x - q["box"][0]) < w and abs(y - q["box"][1]) < h for q in self.wishes):
                continue
            n[k] = n.get(k, 0) + 1
            self.wishes.append(
                dict(
                    instrument="AFM",
                    box=self.windows[i],
                    why=self.why(i),
                    object=int(i),
                    tried=bool(o.get("failed")),
                    seconds=round(self.scan(w, h) + self.approach),
                )
            )
            self.s.recommend("height", *self.windows[i], why=self.why(i))
        W = []
        for i, o in enumerate(self.O):
            if o["kind"] in ("mount", "line") or o.get("blank") or o.get("merged"):
                continue
            box = self.windows[i]
            if o["cls"] == "Si or Ta signal":
                W.append(
                    (
                        0.5 * o["features"]["log_area"] + 3,
                        "EDS full spectrum",
                        box,
                        "silicon or tantalum? The map cannot say (1.74 and 1.71 keV). Ta L-beta at 9.34 keV decides; L-alpha hides under Cu K",
                        i,
                    )
                )
            elif o["cls"] == "inclusion":
                W.append((9, "EDS full spectrum", box, "poor in every mapped element: which elements is it made of?", i))
            elif o["cls"] == "bundle" and o["kind"] == "grain":
                W.append(
                    (
                        1 + 0.1 * o["sure"],
                        "finer SE scan",
                        box,
                        "the filaments inside are not resolved at this scale; then AFM on one bundle",
                        i,
                    )
                )
            elif "barrier" in o["cls"]:
                W.append((2, "finer SE scan", box, "the ring is a few pixels wide here: is it whole, and how thick?", i))
            elif not self.solid and o["cls"] in ("low area", "thick area"):
                W.append(
                    (
                        4 + o["area_um2"] / 1000,
                        "EDS full spectrum",
                        box,
                        "film thin, thick or missing? Compare the silicon line of the substrate inside and outside",
                        i,
                    )
                )
        seen = {}
        for v, ins, box, why, i in sorted(W, key=lambda t: -t[0]):
            if seen.get((ins, why), 0) >= 2:
                continue
            seen[(ins, why)] = seen.get((ins, why), 0) + 1
            self.wishes.append(dict(instrument=ins, box=box, why=why, object=i, seconds=None))
            self.s.recommend(ins, *box, why=why)

        place = {id(o): j for j, o in enumerate(self.everything())}
        for w in self.wishes:
            w["object"] = place.get(id(self.O[w["object"]]), w["object"])

    # ---- evidence
    def contrast(self, o):
        """Is the contrast of this object composition, relief, or both? Evidence from each channel; 'unclear' when no channel decides."""
        f = o["features"]
        e = {}
        comp = rel = None
        if o["kind"] == "grain" and o["cls"] == "pore":
            return "unclear", {"SE": "darker than every material here"}
        if o["eds_seen"] and o["element_contrast"]:
            k = max(o["element_contrast"], key=lambda q: abs(self.unit(o, q)))
            u = self.unit(o, k)
            comp = abs(u) > 0.3
            e["EDS"] = f"{k} {'up' if u > 0 else 'down'}" if comp else "no change"
        if o["teacher"] in ("filament", "bundle"):
            comp = True
            e["EDS"] = "other metals than the copper around it"
        e["SUM" if self.d["q"] else "SE"] = f"{f['bsd']:+.0f} x scatter"
        if self.d["q"] and o["kind"] in ("small", "grain", "void"):
            rel = f["slope"] > 4
            e["SLOPES"] = f"{f['slope']:.1f} x ground"
        if o["measured"]:
            rel = o["measured"]["relief"] != "flat"
            e["AFM"] = f"{o['measured']['height_nm']:+.0f} nm"
            z = o["measured"]["softness_z"]
            e.update({"STIFF": "soft" if z < -1 else "stiff" if z > 1 else "as the film"} if z is not None else {})
        v = (
            "composition and relief"
            if comp and rel
            else "composition" if comp else "relief" if rel else "neither seen" if comp is False and rel is False else "unclear"
        )
        if not self.solid and not rel:
            nm, lab = self.relief.get(self.family(o), ([], []))
            big = [x for x in nm if abs(x) > 2 * learn.FLOOR_NM]
            if len(nm) >= 2 and len(big) >= 0.8 * len(nm):
                e["LIKE"] = f"{len(big)} of {len(nm)} measured look-alikes have relief"
                v = "relief, as in measured look-alikes"
        if not self.solid and rel:
            v = "relief (more or less film)"
        return v, e

    def unit(self, o, k):
        X = self.X["comp"]
        M = X["maps"][k][self.X["seen"]]
        return o["element_contrast"][k] / (np.ptp(np.percentile(M[::17], [2, 98])) + 1e-12)

    # ---- answer so far
    def everything(self):
        return [o for o in self.O if not o.get("merged")] + self.extra

    def labels(self):
        """One label per pixel: large things first, small ones on top. id = position in the list + 1."""
        L = np.zeros((1000, 1000), int)
        E = self.everything()
        rank = {"mount": 0, "region": 1, "body": 2, "group": 3, "line": 4}
        for i in sorted(range(len(E)), key=lambda i: (rank.get(E[i]["kind"], 5), -E[i]["area_um2"])):
            L[E[i]["mask"]] = i + 1
        return L

    def table(self):
        E = self.everything()
        out = []
        for i, o in enumerate(E):
            c = list(o["channels"]) + (o["measured"]["channels"] if o["measured"] else [])
            src = (
                "no EDS data here"
                if o.get("blank")
                else (
                    "relief measured, name from the fast images"
                    if o["measured"] and self.solid
                    else "measured" if o["measured"] else "like measured ones" if o.get("votes", 0) > 0.5 else "fast images only"
                )
            )
            out.append(
                dict(
                    id=i + 1,
                    cls=o["cls"],
                    p=round(float(o["sure"]), 3),
                    why=f"{', '.join(c)} ({src})",
                    kind=o["kind"],
                    x_um=round(o["x_um"], 2),
                    y_um=round(o["y_um"], 2),
                    area_um2=round(o["area_um2"], 3),
                    size_um=round(o["size_um"], 2),
                    other={k: round(v, 3) for k, v in o["p"].items() if k != o["cls"]},
                    height_nm=o.get("height_est_nm"),
                    height_is=None if o.get("height_est_nm") is None else "AFM" if o["measured"] else "BSD, scaled",
                    relief=o["measured"]["relief"] if o["measured"] else None,
                    elements={k: round(v, 3) for k, v in o["elements"].items()},
                )
            )
        for i, o in enumerate(E):  # bundles: one label image cannot hold a bundle and its filaments, so the members are listed
            if o["kind"] == "group":
                out[i]["members"] = [
                    j + 1
                    for j, q in enumerate(E)
                    if q["kind"] == "grain" and o["mask"][int(q["y_um"] / self.px[1]), int(q["x_um"] / self.px[0])]
                ]
        return out

    def report(self):
        if self.listen is not False:
            self.s.report(self.labels(), self.table())
