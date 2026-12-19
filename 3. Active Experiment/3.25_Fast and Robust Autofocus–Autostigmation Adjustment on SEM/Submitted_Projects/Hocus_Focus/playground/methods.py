"""Adapters: run each team's search unchanged on one volume and record every image it asks for.

Positions inside this file are grid indices (z, x, y) = (focus, stigmator x, stigmator y). The search code works in
offsets: from the label (v4 tables, Bayes score maps) or from the start. Conversions happen here only.

Image count: one rule for every method, the team's (night/SCORING.md): each image asked for costs 1, the start
included, and going back to the final setting costs 1 if it was not the last image taken.
"""
import csv
import importlib.util
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
DATA = Path(os.environ["SEM_DATA"])            # set by serve.py
MARGIN = 2                                     # simulated frames the benchmark adds around each recorded grid
sys.path[:0] = [str(HERE / "kyle_dfd"), str(VENDOR / "koandgo_untrained-search" / "untrained_search" / "code")]

import numpy as np

import bench                                   # kyle's volume loader and first Fourier Focus policy
import bench2                                  # kyle's Fourier Focus policy
import dfd2
import combined                                # Kohen's untrained Bayesian search
import beacon
import rl_agent                                # the benchmark's pretrained agent and simulator
from train_v4_heldout import day_of, train_vols


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


MAPS = _load("bayes_maps_search", VENDOR / "koandgo_untrained-search" / "bayes_search" / "search.py")
V4 = _load("v4_ctrl", VENDOR / "jmgerac_night-survey" / "v4" / "ctrl.py")
ENV = sys.modules["env"]                       # v4's episode interface, imported by ctrl.py
LOCK = threading.Lock()                        # the recorders below patch module state, so one run at a time

METHODS = {
    "bayes": {"name": "Bayesian search", "by": "Kohen", "cap": 25},
    "v4": {"name": "Probe-jump v4", "by": "jclmb7", "cap": 50},
    "rl": {"name": "RL agent (benchmark baseline)", "by": "SEM-FASTGym", "cap": rl_agent.MAX_IMAGES},
    "dfd": {"name": "Fourier Focus v1", "by": "kyle", "cap": None, "experimental": True},
    "bayes80": {"name": "Bayesian search with maps, 80% stop", "by": "Kohen", "cap": 25},
}                                              # the first version of the page (ui/baseline) shows these five, as they were then

# Every method under one set of rules: nobody is told where the recorded settings end. Settings up to 2 steps past them give
# the benchmark's simulated image, and going further ends the run as a failure (the team's night/SCORING.md).
FAIR = {
    "beacon": {"name": "BEACON (GP-BO)", "by": "SEM-FASTGym", "cap": beacon.CAP, "group": "variant"},
    "bofocus": {"name": "Hocus Focus", "by": "Kohen", "cap": 25, "group": "main"},
    "v4": {**METHODS["v4"], "group": "main"},
    "rl": {**METHODS["rl"], "group": "main"},
    "dfd2": {"name": "Fourier Focus", "by": "kyle", "cap": 50, "group": "main"},
    "bofocus_nb": {"name": "Hocus Focus, brightness divided out", "by": "Kohen", "cap": 25, "group": "variant"},
    "bayes_fair": {"name": "Bayesian search, uncalibrated (10% stop, full step)", "by": "Kohen", "cap": 25, "group": "variant"},
    "bayes_nb": {"name": "Bayesian search, uncalibrated, brightness divided out", "by": "Kohen", "cap": 25, "group": "variant"},
    "bayes80_fair": {**METHODS["bayes80"], "group": "variant"},
    "dfd2_notie": {"name": "Fourier Focus, no tie-break", "by": "kyle", "cap": 50, "group": "variant"},
    "rl_nb": {"name": "RL agent, brightness divided out", "by": "SEM-FASTGym", "cap": rl_agent.MAX_IMAGES, "group": "variant"},
}
FAIR.update({
    "kms": {"name": "Trained search, then climb", "by": "Kohen", "cap": 25, "group": "variant"},
    "kms_nb": {"name": "Trained search, then climb, brightness divided out", "by": "Kohen", "cap": 25, "group": "variant"},
})
# Hocus Focus is Kohen's calibrated Bayesian search: the same code as bayes_fair (untrained_search/code/combined.py, unchanged since the
# pinned commit) with the stop threshold and step size calibrated on the DeepFocus training fields, as in the paper's runs
# (koandgo/untrained-search, untrained_search/code/h2h_ours.py): stop when no neighbour has a 5% chance of being sharper, and a
# half step as the search's idea of one step. combined.py reads these at import as GAP and GPS; they are set per run below.
BO_FOCUS = {"GAP": 0.05, "GPS": 0.5}
# Only for the before and after comparison in reports/
CHECKS = {"bayes80_nb": {"name": "Bayesian search with maps, brightness divided out (needs a level shift only its GPU version has)", "by": "Kohen", "cap": 25, "group": "check"},
          "dfd2_edge": {"name": "Fourier Focus, edge copies", "by": "kyle", "cap": 50, "group": "check"},
          "v4_all40": {"name": "Probe-jump v4, trained on all 40", "by": "jclmb7", "cap": 50, "group": "check"}}


# ---------------------------------------------------------------- volumes
@lru_cache(maxsize=None)
def info():
    with open(DATA / "volumes.csv", encoding="utf-8") as f:
        rows = {r["volume_id"]: r for r in csv.DictReader(f)}
    return {v: r for v, r in rows.items() if (DATA / v / "dataset_labels.csv").is_file()}


@lru_cache(maxsize=None)
def volume(v):
    if v not in info():
        raise KeyError(f"unknown volume {v}")
    return bench.Volume(DATA / v)              # no cache_dir: spectra are kept in memory only


@lru_cache(maxsize=None)
def sharpness(v):
    """Kohen's score (lmin, blur 2 px) on the recorded grid, from Kohen's table."""
    s = MAPS.scores(v)[MARGIN:-MARGIN, MARGIN:-MARGIN, MARGIN:-MARGIN]
    if s.shape != volume(v).shape:
        raise ValueError(f"{v}: score table {s.shape} does not match the grid {volume(v).shape}")
    return s


def knobs(vol, moves):
    """Knob changes from the start in DAC units, given in (fractional) steps. Never counted from the label: the search does not know it."""
    return ", ".join(f"{n} {i * d:+.0f}" for n, i, d in
                     zip(("focus", "stig X", "stig Y"), moves, (vol.zstep, vol.xstep, vol.ystep))) + " from the start"


def frame_png(v, at):
    """The image a search gets at any setting up to 2 steps past the recorded ones, as PNG bytes."""
    import cv2
    with LOCK:
        img = rl_agent.frame(DATA, v, tuple(a - o for a, o in zip(at, volume(v).opt)))
    return cv2.imencode(".png", img)[1].tobytes()


def recorded(vol, at):
    return tuple(at) in vol.files


# ---------------------------------------------------------------- the searches: each returns (steps, final, outcome, badge)
def step(at, kind, note=""):
    return {"at": tuple(int(a) for a in at), "kind": kind, "note": note}


def run_bayes(v, start):
    vol = volume(v)
    S = combined._C.setdefault(("fastgym", "raw"), dict(S={}, D=None))["S"]      # what combined.env() would load
    if v not in S:
        S[v] = {tuple(int(a - o) for a, o in zip(i, vol.opt)): float(np.log(s + 1e-12)) for i, s in np.ndenumerate(sharpness(v))}
    steps = []

    class Rec(combined.Play):
        chance = None

        def step(self):
            r = super().step()
            self.chance = r[1]
            return r

        def image(self, x):
            super().image(x)
            at = [a + b + o for a, b, o in zip(self.st, x, vol.opt)]
            kind, note = (("start", "") if len(steps) == 0 else ("probe", "Fixed focus probe") if len(steps) < 3 else
                          ("check", f"{100 * self.chance:.0f}% chance of beating the sharpest so far"))
            if x in self.bad:
                note += ". Not recorded: refused, still costs an image"
            steps.append(step(at, kind, note))

    p = Rec("fastgym", "raw", (v, tuple(a - o for a, o in zip(start, vol.opt))))
    r = p.finish()
    final = tuple(int(a + b + o) for a, b, o in zip(p.st, p.best(), vol.opt))
    assert r["right"] == (final == vol.opt)
    return steps, final, "stopped", {"text": "No training", "ok": True}


class Left(Exception):
    """Asked for a setting more than 2 steps past the recorded ones."""


def run_bayes_fair(v, start, measure="lmin"):
    """The same search on the same scores, with the simulated images around the recorded settings instead of refusals."""
    vol, key = volume(v), ("fastgym", measure + " with margin")
    S = combined._C.setdefault(key, dict(S={}, D=None))["S"]
    if v not in S:
        S[v] = {tuple(int(a - o - MARGIN) for a, o in zip(i, vol.opt)): float(np.log(s + 1e-12)) for i, s in np.ndenumerate(MAPS.scores(v, measure))}
    steps, me = [], []

    class Rec(combined.Play):
        chance = None

        def step(self):
            r = super().step()
            self.chance = r[1]
            return r

        def image(self, x):
            if not me:
                me.append(self)
            n = len(steps)
            steps.append(step([a + b + o for a, b, o in zip(self.st, x, vol.opt)], "check" if n > 2 else "probe" if n else "start",
                              f"{100 * self.chance:.0f}% chance of beating the sharpest so far" if n > 2 else "Fixed focus probe" if n else ""))
            super().image(x)
            if x in self.bad:
                raise Left

    badge = {"text": "No training", "ok": True}
    try:
        p = Rec(*key, (v, tuple(a - o for a, o in zip(start, vol.opt))))
        p.finish()
    except Left:
        return steps, steps[-1]["at"], "left the area", badge
    return steps, tuple(int(a + b + o) for a, b, o in zip(p.st, p.best(), vol.opt)), "stopped", badge


def run_bayes80(v, start, params=None):
    r = MAPS.run(v, start, params=params)      # defaults: stop 0.8, cap 25
    steps = []
    for i, at in enumerate(r["settings"]):
        note = ""
        if i < len(r["trace"]):
            _, guess, imaged, p = r["trace"][i]
            note = f"Posterior: {100 * p:.0f}% probability that the optimum is at {knobs(volume(v), guess)}"
        steps.append(step(at, "check" if i else "start", note))
    outcome = {"left_area": "left the area", "truncated": "ran out of images"}.get(r["outcome"], "stopped")
    return steps, tuple(int(a) for a in r["final"]), outcome, {
        "text": "Held out by fold: its maps exclude this volume but can include others recorded the same day", "ok": True}


@lru_cache(maxsize=None)
def v4_models(v, all40=False):
    tr = train_vols(day_of(v))
    f, g = V4._find("models", tr), V4._find("dir_all", tr)
    if f and g and not all40:                                # fit_models only reads these two files when both exist
        return V4.fit_models(tr, verbose=False), {"text": f"Held out: model never saw this volume or any other from {day_of(v)}", "ok": True}
    return V4.joblib.load(V4.FINAL), {"text": "Trained on this volume: score is optimistic. Run train_v4_heldout.py for held-out models", "ok": False}


class _Jump:
    """Passes predict() through and keeps the answer, so the page can show which image was the jump."""
    def __init__(self, model, out):
        self.model, self.out = model, out

    def predict(self, X):
        r = self.model.predict(X)
        self.out.append(float(r[0]))
        return r


def run_v4(v, start, all40=False):
    vol, t = volume(v), ENV.table(v)
    if t.half != tuple(n // 2 for n in vol.shape):
        raise ValueError(f"{v}: feature table does not match the grid")
    models, badge = v4_models(v, all40)
    u, steps = [], [step(start, "start")]

    class Rec(ENV.TableEp):
        def move_to(self, rz, rx, ry):
            rel = (int(rz), int(rx), int(ry))
            n = self.steps
            try:
                return super().move_to(*rel)
            finally:
                if self.steps > n:
                    at = tuple(a + b for a, b in zip(start, rel))
                    land = tuple(int(q) for q in -np.rint(u)) if len(u) == 3 else None
                    seen = {s["at"] for s in steps}
                    if not u:
                        s = step(at, "probe", "Probe: two steps from the start")
                    elif at in seen:
                        s = step(at, "return", "Return to the selected setting")
                    elif rel == land:
                        s = step(at, "jump", "Jump to the predicted optimum: " + knobs(vol, [-a for a in u]))
                    else:
                        s = step(at, "check", "Neighbour check")
                    steps.append(s)

    ep = Rec(t, tuple(a - o for a, o in zip(start, vol.opt)))
    V4.controller({**models, "jump": [_Jump(m, u) for m in models["jump"]]})(ep)
    outcome = {"left_area": "left the area", "truncated": "ran out of images"}.get(ep.outcome, "stopped")
    return steps, tuple(int(a + o) for a, o in zip(ep._abs, vol.opt)), outcome, badge


def run_dfd(v, start):
    order = []

    class Rec(bench.Episode):
        def look(self, key):
            key = tuple(int(a) for a in key)
            if key not in self.seen:
                order.append(key)
            return super().look(key)

    old, bench.Episode = bench.Episode, Rec
    try:
        final, n, hist = bench.dfd_policy(volume(v), start)
    finally:
        bench.Episode = old
    assert n == len(order)
    vol, trip = volume(v), {}
    for i, (zs, x, y, z0, _) in enumerate(hist, 1):
        for z in zs:
            trip.setdefault((z, x, y), f"Focus triplet {i}" + (f": best focus estimated at {(z0 - start[0]) * vol.zstep:+.0f} from the start" if np.isfinite(z0) else ": no usable estimate"))
    steps = [step(a, "start" if i == 0 else "probe" if a in trip else "check", trip.get(a, "Refinement: one step either side compared") if i else "")
             for i, a in enumerate(order)]
    return steps, tuple(int(a) for a in final), "stopped", {"text": "No training. Work in progress", "ok": True}


BINS = dfd2.Bins()
SPECTRA = {}


def dfd2_frame(v, off, sim=True):
    """What Fourier Focus takes from one image: (power, noise, normalised variance). off counts from the label."""
    vol = volume(v)
    if not sim:                                # kyle's own benchmark: past the recorded settings, repeat the nearest image
        off = tuple(a - o for a, o in zip(bench.clipk(vol, [a + o for a, o in zip(off, vol.opt)]), vol.opt))
    if (v, off) not in SPECTRA:
        SPECTRA[v, off] = dfd2_features(rl_agent.frame(DATA, v, off))
    return SPECTRA[v, off]


def dfd2_features(img):
    img = img.astype(np.float64)
    return (*BINS.spectrum(img), img.var() / img.mean() ** 2)


def run_dfd2(v, start, sim=True, log=None, **change):
    vol, cfg = volume(v), {**bench2.CFG, **change}
    seen, steps, log = {}, [], [] if log is None else log

    def look(rel):                             # bench2.World.look, with a note for the page
        rel = tuple(int(a) for a in rel)
        if rel in seen:
            return seen[rel]
        if len(steps) >= cfg["budget"]:
            raise bench2.Budget
        at = tuple(a + b for a, b in zip(start, rel))
        kind, note = "probe", ""
        if not steps:
            kind = "start"
        elif not log:
            note = "Initial probe pattern: 4 settings around the start, focus and both stigmators changed together"
        else:
            est = log[-1][6]
            c = tuple(int(a) for a in np.round(est))
            says = f"Fit to {log[-1][5]} images: estimated optimum at {knobs(vol, est)}"
            if rel == c:
                kind, note = "jump", "Jump. " + says
            elif rel in bench2.tetra(c, cfg["dz"], cfg["ds"]) + bench2.tetra(c, -cfg["dz"], cfg["ds"]):
                note = "Acquisition around the new estimate. " + says
            else:
                kind, note = "check", "Tie-break: estimate near the midpoint of two settings; the setting with higher contrast is kept"
        steps.append(step(at, kind, note))
        if max(max(-a, a - n + 1) for a, n in zip(at, vol.shape)) > MARGIN:
            raise bench2.Left
        seen[rel] = dfd2_frame(v, tuple(a - o for a, o in zip(at, vol.opt)), sim)
        return seen[rel]

    badge = {"text": "No training", "ok": True}
    try:
        rel = bench2.controller(look, BINS, cfg, log)
    except bench2.Left:
        return steps, steps[-1]["at"], "left the area", badge
    except bench2.Budget:
        return steps, steps[-1]["at"], "ran out of images", badge
    return steps, tuple(int(a + b) for a, b in zip(start, rel)), "stopped", badge


@lru_cache(maxsize=1)
def rl_heldout():
    """The benchmark's own test for every start: 3 agents retrained without that sample's fold, limit 50. From Kohen's branch."""
    with open(VENDOR / "koandgo_untrained-search" / "bayes_search" / "results" / "per_start.csv", encoding="utf-8") as f:
        return {(r["volume_id"], int(r["start_z"]), int(r["start_x"]), int(r["start_y"])):
                [(int(r[f"rl_cap50_seed{s}_ok"]), int(r[f"rl_cap50_seed{s}_images"])) for s in range(3)] for r in csv.DictReader(f)}


SCORES = {}


def rl_scores(v, off, img):
    """The agent's two scores and the mean brightness of one image."""
    if (v, off) not in SCORES:
        SCORES[v, off] = rl_agent.load()[1].features(img), float(img.mean())
    return SCORES[v, off]


def run_rl(v, start, brightness=True):
    vol = volume(v)
    first = []

    def scores(off, img):
        f, m = rl_scores(v, tuple(off), img)
        first.append(m)                        # gradient energy grows with brightness squared, spectrum amplitude with brightness
        return f if brightness else f * np.array([(first[0] / m) ** 2, first[0] / m])

    end, rec = rl_agent.play(DATA, v, tuple(a - o for a, o in zip(start, vol.opt)), scores)
    steps = []
    for i, (rel, f, move, p) in enumerate(rec):
        if f is None:
            note = "Moved beyond the simulated range; run ended"
        else:
            note = "" if i == 0 else f"Sharpness scores: {f[0] / rec[0][1][0]:.2f} and {f[1] / rec[0][1][1]:.2f} relative to the start. "
            if move is None:
                note += f"Policy selects stop ({100 * p:.0f}% probability)"
            else:
                a = next(j for j, m in enumerate(move) if m)
                note += f"Picks {('focus', 'stig X', 'stig Y')[a]} {move[a] * (vol.zstep, vol.xstep, vol.ystep)[a]:+.0f} next ({100 * p:.0f}% probability)"
        steps.append(step([a + b for a, b in zip(start, rel)], "check" if i else "start", note))
    outcome = {"left_area": "left the area", "truncated": "ran out of images"}.get(end, "stopped")
    return steps, steps[-1]["at"], outcome, {"text": "Trained on this sample: score is optimistic", "ok": False}


def run_beacon(v, start):
    vol = volume(v)

    def absolute(relative):
        return tuple(a + b for a, b in zip(start, relative))

    def measure(relative):
        offset = tuple(a - o for a, o in zip(absolute(relative), vol.opt))
        return beacon.score(DATA, v, offset)

    trace, final = beacon.search(beacon.controller(DATA), measure)
    steps = [step(absolute(pos), "start" if i == 0 else "probe", note)
             for i, (pos, note) in enumerate(trace)]
    return steps, absolute(final), "stopped", {"text": "No prior training. Fixed two-step radius and seed 11.", "ok": True}


RUN = {"beacon": run_beacon, "bayes": run_bayes, "v4": run_v4, "rl": run_rl, "dfd": run_dfd, "bayes80": run_bayes80,
       "bayes_fair": run_bayes_fair, "bayes_nb": lambda v, s: run_bayes_fair(v, s, "lmin_over_mean2"),
       "bayes80_fair": lambda v, s: run_bayes80(v, s, {"risk": 1.0}),       # risk: avoid settings likely to be off the grid, judged by other samples' grid sizes
       "bayes80_nb": lambda v, s: run_bayes80(v, s, {"risk": 1.0, "measure": "lmin_over_mean2"}),
       "dfd2": run_dfd2, "dfd2_notie": lambda v, s: run_dfd2(v, s, ties=0), "dfd2_edge": lambda v, s: run_dfd2(v, s, sim=False),
       "rl_nb": lambda v, s: run_rl(v, s, False), "v4_all40": lambda v, s: run_v4(v, s, True)}


def bo_focus(run_fn):
    """Run one of the Bayesian-search adapters with Hocus Focus's calibrated stop and step, then put the defaults back."""
    def run_calibrated(v, start, *a, **kw):
        old = combined.GAP, combined.GPS
        combined.GAP, combined.GPS = BO_FOCUS["GAP"], BO_FOCUS["GPS"]
        try:
            return run_fn(v, start, *a, **kw)
        finally:
            combined.GAP, combined.GPS = old
    return run_calibrated


RUN.update(bofocus=bo_focus(run_bayes_fair), bofocus_nb=lambda v, s: bo_focus(run_bayes_fair)(v, s, "lmin_over_mean2"))


# ---------------------------------------------------------------- recorded images only
# Kohen's head-to-head rules (koandgo/untrained-search 3a85fc5, untrained_search/results/h2h/RULES.md, rule 2): asking for a
# setting that was never recorded costs one image and returns nothing; the run goes on. No simulated images, and no method
# is told where the grid ends. Going back to the answer costs an image unless it is the last recorded image.
import v4_recorded


def refused(at, note=""):
    s = step(at, "refused", ("Not recorded: refused, costs one image, no information returned. " + note).strip())
    s["refused"] = True
    return s


def run_bayes_ro(v, start, measure="lmin"):
    vol, key = volume(v), ("fastgym", measure + " recorded only")
    S = combined._C.setdefault(key, dict(S={}, D=None))["S"]
    if v not in S:
        g = MAPS.scores(v, measure)[MARGIN:-MARGIN, MARGIN:-MARGIN, MARGIN:-MARGIN]
        S[v] = {tuple(int(a - o) for a, o in zip(i, vol.opt)): float(np.log(s + 1e-12)) for i, s in np.ndenumerate(g)}
    steps = []

    class Rec(combined.Play):
        chance = None

        def step(self):
            r = super().step()
            self.chance = r[1]
            return r

        def image(self, x):
            n = len(steps)
            at = [a + b + o for a, b, o in zip(self.st, x, vol.opt)]
            note = f"{100 * self.chance:.0f}% chance of beating the sharpest so far" if n > 2 else "Fixed focus probe" if n else ""
            super().image(x)
            steps.append(refused(at, note) if x in self.bad else step(at, "check" if n > 2 else "probe" if n else "start", note))

    p = Rec(*key, (v, tuple(a - o for a, o in zip(start, vol.opt))))
    p.finish()
    return steps, tuple(int(a + b + o) for a, b, o in zip(p.st, p.best(), vol.opt)), "stopped", {"text": "No training", "ok": True}


def run_bayes80_ro(v, start, params=None):
    """Maps search, recorded only: a refused setting is not scored, and is never taken as the answer."""
    vol, B = volume(v), MAPS.Belief
    bad, out = set(), []
    see, post = B.see, B.posterior

    def see_ro(self, x, y):
        if y is not None:
            see(self, x, y)

    def post_ro(self):
        pc = post(self)
        for x in bad:
            i = tuple(a + MAPS.REACH for a in x)
            if all(0 <= a < n for a, n in zip(i, pc.shape)):
                pc[i] = 0
        return pc / pc.sum()

    image = MAPS.Episode.image

    def image_ro(self, offset):
        at = tuple(int(a) + int(b) for a, b in zip(self.start, offset))
        if self.steps >= self.cap:
            raise MAPS.OutOfImages(at)
        if not recorded(vol, at):
            self.steps += 1
            self.order.append(at)
            bad.add(tuple(int(a) for a in offset))
            out.append(len(self.order) - 1)
            return None
        return image(self, offset)

    B.see, B.posterior, MAPS.Episode.image = see_ro, post_ro, image_ro
    try:
        r = MAPS.run(v, start, params={"risk": 1.0, **(params or {})})
    finally:
        B.see, B.posterior, MAPS.Episode.image = see, post, image
    steps = []
    for i, at in enumerate(r["settings"]):
        note = ""
        if i < len(r["trace"]):
            _, guess, imaged, p = r["trace"][i]
            note = f"Posterior: {100 * p:.0f}% probability that the optimum is at {knobs(vol, guess)}"
        steps.append(refused(at, note) if i in out else step(at, "check" if i else "start", note))
    outcome = {"truncated": "ran out of images"}.get(r["outcome"], "stopped")
    return steps, tuple(int(a) for a in r["final"]), outcome, {
        "text": "Held out by fold: its maps exclude this volume but can include others recorded the same day", "ok": True}


@lru_cache(maxsize=None)
def v4_models_ro(v):
    """Held-out models trained on recorded images only (train_v4_recorded.py); the simulated-frame ones if missing."""
    import joblib
    tr, d = sorted(train_vols(day_of(v))), VENDOR / "jmgerac_night-survey" / "v4" / "cache_recorded"
    f, g = d / f"models_{V4.key(tr)}.joblib", d / f"dir_all_{V4.key(tr)}.joblib"
    if f.exists() and g.exists():
        m3 = joblib.load(f)
        return {"jump": m3["jump"], "rank": m3["rank"], "dirs": joblib.load(g)}, {
            "text": f"Held out: model never saw this volume or any other from {day_of(v)}. Trained on recorded images only", "ok": True}
    models, badge = v4_models(v)
    return models, {**badge, "text": badge["text"] + ". Models trained with simulated frames (run train_v4_recorded.py)"}


def run_v4_ro(v, start):
    """v4 with Kohen's recorded-only controller and models trained on recorded images only (train_v4_recorded.py)."""
    vol, t = volume(v), ENV.table(v)
    models, badge = v4_models_ro(v)
    u, steps = [], [step(start, "start")]
    nan = np.full(t.F.shape[1], np.nan, np.float32)

    class Ep(ENV.TableEp):
        def move_to(self, rz, rx, ry):
            if self.done or self.steps >= self.max_steps:
                self._end("truncated")
                raise ENV.Done
            rel = (int(rz), int(rx), int(ry))
            target = tuple(a + b for a, b in zip(self._start, rel))
            at = tuple(a + b for a, b in zip(start, rel))
            self.steps += 1
            r = t.rows([target])[0]
            land = tuple(int(q) for q in -np.rint(u)) if len(u) == 3 else None
            if r < 0 or not t.recorded[r]:
                steps.append(refused(at))
                return nan
            self._abs, self.feat = target, t.F[r]
            seen = {s["at"] for s in steps if not s.get("refused")}
            steps.append(step(at, "return", "Return to the selected setting") if at in seen else
                         step(at, "probe", "Probe: two steps from the start") if not u else
                         step(at, "jump", "Jump to the predicted optimum: " + knobs(vol, [-a for a in u])) if rel == land else
                         step(at, "check", "Neighbour check"))
            return self.feat

    ep = Ep(t, tuple(a - o for a, o in zip(start, vol.opt)))
    b, _ = v4_recorded.controller({**models, "jump": [_Jump(m, u) for m in models["jump"]]}, V4, ENV)(ep)
    outcome = "ran out of images" if ep.outcome == "truncated" else "stopped"
    return steps, tuple(int(a + c) for a, c in zip(start, b)), outcome, badge


def run_dfd2_ro(v, start, **change):
    """Fourier Focus, recorded only: a refused setting gives no frame and is left out of the fit (kyle_dfd/bench2.py, 3 lines).
    If the final setting itself was refused, the answer is the nearest recorded setting acquired (higher contrast on a tie)."""
    vol, cfg = volume(v), {**bench2.CFG, **change}
    steps, log, got = [], [], {}

    def look(rel):
        rel = tuple(int(a) for a in rel)
        if len(steps) >= cfg["budget"]:
            raise bench2.Budget
        at = tuple(a + b for a, b in zip(start, rel))
        note = "" if not steps else "Initial probe pattern" if not log else f"Fit to {log[-1][5]} images: estimated optimum at {knobs(vol, log[-1][6])}"
        if not recorded(vol, at):
            steps.append(refused(at, note))
            return None
        steps.append(step(at, "probe" if steps else "start", note))
        got[rel] = dfd2_frame(v, tuple(a - o for a, o in zip(at, vol.opt)))
        return got[rel]

    badge = {"text": "No training", "ok": True}
    try:
        rel = bench2.controller(look, BINS, cfg, log)
    except bench2.Budget:
        return steps, [s for s in steps if not s.get("refused")][-1]["at"], "ran out of images", badge
    if rel not in got:
        rel = min(got, key=lambda p: (sum((a - b) ** 2 for a, b in zip(p, rel)), -got[p][2]))
    return steps, tuple(int(a + b) for a, b in zip(start, rel)), "stopped", badge


def run_rl_ro(v, start, brightness=True):
    vol, first = volume(v), []

    def scores(off, img):
        f, m = rl_scores(v, tuple(off), img)
        first.append(m)
        return f if brightness else f * np.array([(first[0] / m) ** 2, first[0] / m])

    end, rec = rl_agent.play_recorded(DATA, v, tuple(a - o for a, o in zip(start, vol.opt)), scores)
    steps, f0, fresh = [], rec[0][1], True
    for i, (rel, f, move, p) in enumerate(rec):
        at = [a + b for a, b in zip(start, rel)]
        if move == "refused":
            steps.append(refused(at, "That move is now masked at this setting"))
            fresh = False
            continue
        note = "" if i == 0 else f"Sharpness scores: {f[0] / f0[0]:.2f} and {f[1] / f0[1]:.2f} relative to the start. "
        if move is None:
            note += f"Policy selects stop ({100 * p:.0f}% probability)"
        else:
            a = next(j for j, m in enumerate(move) if m)
            note += f"Picks {('focus', 'stig X', 'stig Y')[a]} {move[a] * (vol.zstep, vol.xstep, vol.ystep)[a]:+.0f} next ({100 * p:.0f}% probability)"
        if fresh:                              # a new image: the first decision after a move that was carried out
            steps.append(step(at, "check" if i else "start", note))
        else:                                  # the same image, decided on again after a refusal
            [s for s in steps if not s.get("refused")][-1]["note"] += " / then: " + note
        fresh = move is not None
    final = [s for s in steps if not s.get("refused")][-1]["at"]
    return steps, final, {"truncated": "ran out of images"}.get(end, "stopped"), {"text": "Trained on this sample: score is optimistic", "ok": False}


def run_kms(v, start, kind="in", sim=True):
    """Kohen's trained search for 4 images, then climb (kohen_ms.py). kind "out" divides brightness out."""
    import kohen_ms
    vol = volume(v)
    out, final, outcome = kohen_ms.run(v, tuple(start), kind, sim)
    steps = [refused(at, note) if not sim and not recorded(vol, at) else step(at, kind_, note) for at, kind_, note in out]
    return steps, tuple(int(a) for a in final), outcome, {"text": f"Held out: maps learned only from samples recorded on days other than {day_of(v)}", "ok": True}


RUN.update(kms=run_kms, kms_nb=lambda v, s: run_kms(v, s, "out"), kms_ro=lambda v, s: run_kms(v, s, sim=False),
           kms_nb_ro=lambda v, s: run_kms(v, s, "out", sim=False))


RECORDED = {"bofocus_ro": {**FAIR["bofocus"], "name": "Hocus Focus, recorded only", "group": "recorded"},
            "bofocus_nb_ro": {**FAIR["bofocus_nb"], "name": "Hocus Focus, brightness divided out, recorded only", "group": "recorded"},
            "bayes_ro": {**METHODS["bayes"], "name": "Bayesian search, recorded only", "group": "recorded"},
            "v4_ro": {**METHODS["v4"], "name": "Probe-jump v4, recorded only", "group": "recorded"},
            "rl_ro": {**METHODS["rl"], "name": "RL agent, recorded only", "group": "recorded"},
            "dfd2_ro": {**FAIR["dfd2"], "name": "Fourier Focus, recorded only", "group": "recorded"},
            "bayes80_ro": {**METHODS["bayes80"], "name": "Bayesian search with maps, recorded only", "group": "recorded"},
            "bayes_nb_ro": {**FAIR["bayes_nb"], "name": "Bayesian search, brightness divided out, recorded only", "group": "recorded"},
            "rl_nb_ro": {**FAIR["rl_nb"], "name": "RL agent, brightness divided out, recorded only", "group": "recorded"},
            "kms_ro": {**FAIR["kms"], "name": "Trained search, then climb, recorded only", "group": "recorded"},
            "kms_nb_ro": {**FAIR["kms_nb"], "name": "Trained search, then climb, brightness divided out, recorded only", "group": "recorded"},
            "dfd2_notie_ro": {**FAIR["dfd2_notie"], "name": "Fourier Focus, no tie-break, recorded only", "group": "recorded"}}
RUN.update(bayes_ro=run_bayes_ro, v4_ro=run_v4_ro, rl_ro=run_rl_ro, dfd2_ro=run_dfd2_ro, bayes80_ro=run_bayes80_ro,
           bayes_nb_ro=lambda v, s: run_bayes_ro(v, s, "lmin_over_mean2"), rl_nb_ro=lambda v, s: run_rl_ro(v, s, False),
           dfd2_notie_ro=lambda v, s: run_dfd2_ro(v, s, ties=0),
           bofocus_ro=bo_focus(run_bayes_ro), bofocus_nb_ro=lambda v, s: bo_focus(run_bayes_ro)(v, s, "lmin_over_mean2"))


# ---------------------------------------------------------------- what the page gets
def run(v, start, method):
    vol = volume(v)
    start = tuple(int(a) for a in start)
    if method not in RUN:
        raise KeyError(f"unknown method {method}")
    if not recorded(vol, start):
        raise ValueError(f"start {start} is outside the {vol.shape} grid of {v}")
    with LOCK:
        steps, final, outcome, badge = RUN[method](v, start)
    if outcome == "stopped" and [s for s in steps if not s.get("refused")][-1]["at"] != final:
        steps.append(step(final, "return", "Return to the selected setting"))
    out = []
    for n, s in enumerate(steps, 1):
        at = s["at"]
        near = bench.clipk(vol, at)
        inside = all(-MARGIN <= a < size + MARGIN for a, size in zip(at, vol.shape))
        out.append({**s, "n": n, "recorded": recorded(vol, at), "inside": inside,
                    "score": float(MAPS.scores(v)[tuple(a + MARGIN for a in at)] / sharpness(v).max()) if inside else None,
                    "img": f"/img/{v}/{near[0]}/{near[1]}/{near[2]}.png",
                    "off": [int(a - o) for a, o in zip(at, vol.opt)]})
    off = [int(a - o) for a, o in zip(final, vol.opt)]
    extra = {"heldout": rl_heldout()[(v, *start)]} if method.startswith("rl") else {}
    return {**extra, "vol": v, "method": method, **{**METHODS, **FAIR, **CHECKS, **RECORDED}[method], "badge": badge, "start": start, "label": vol.opt, "final": final,
            "offset": off, "exact": outcome == "stopped" and not any(off), "outcome": outcome, "images": len(steps), "steps": out}
