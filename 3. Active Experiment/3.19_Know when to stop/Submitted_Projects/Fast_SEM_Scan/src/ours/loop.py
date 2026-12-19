"""The seed-agreement stop rule (E12, post hoc) as a closed loop that drives a microscope, field by field.

For each field the loop asks the microscope for the fast BSE scan (bse_low), and the three trainings of the
field's fold (seeds 0, 1, 2) read it. If their carbide fractions agree within the limit (max - min at most
--tau, default 2.5 pp), the mean is the answer. Otherwise the loop asks for the slow BSE scan (bse_high) of
the same field, fuses it with the fast scan per training (as the "always slow BSE (fused)" control) and
tests the three fused fractions the same way: the mean, or no answer. A field with no answer goes to a
person, who marks 100 dots on it (tools/dot_check). Every decision is ours.agreement.decide; the model
loading and reading are those of ours.measure. Labels are never read.

A microscope is any object with two methods (field: a name you choose; view: "bse_low" or "bse_high"):

    beam(field, view) -> seconds or None   # beam time the scan will take (dwell per pixel x pixels),
                                           # before it is taken; None if not known yet
    acquire(field, view) -> Scan           # take the scan: Scan(image=2-D array, beam_s=beam time it took)

Backends:
  ReplayScope  the simulated microscope: the dataset's saved images, served one at a time and only when
               the loop asks, through the starter's Replay, which checks the size and charges the beam.
               The 12 held-out fields, or the 35 fast BSE images of three other microscopes with their
               slow partners.
  FolderScope  a real SEM without a programming interface: the loop says which scan to take and where to
               save it, waits for the file and checks it (finished writing, readable, 2-D grey, the fast
               scan's size). A timeout ends the session, and so does a file named STOP in the folder or
               Ctrl+C; the log is written field by field, so nothing measured is lost.
  your own     wrap your microscope's Python interface. A sketch, never run on a real microscope;
               `api` stands for your vendor's library and its calls are placeholders:

    from ours import loop

    class MySEM:
        DWELL = {"bse_low": 3e-7, "bse_high": 1e-5}  # s per pixel: fast and slow BSE
        def __init__(self, api):
            self.api = api
        def beam(self, field, view):
            return self.DWELL[view] * 1024 * 1024
        def acquire(self, field, view):
            self.api.move_to(field)  # the stage position you named field
            image = self.api.grab(detector="BSE", dwell=self.DWELL[view], size=(1024, 1024))
            return loop.Scan(image, self.beam(field, view))

    loop.run(MySEM(api), ["pos01", "pos02"], fold="outer_AsCast")

Commands:
    python -m ours.loop --from-cache           # replay of the 12 held-out fields with cached maps (CPU)
    python -m ours.loop                        # the same; the three models read every scan (GPU if present)
    python -m ours.loop --set other-sem --from-cache            # the other microscopes' fast BSE images
    python -m ours.loop --from-cache --beam-limit 25            # stop taking scans past 25 s of beam
    python -m ours.loop --folder D:/scans --fields pos01 pos02 --fold outer_AsCast \\
        --dwell bse_low=3e-7 bse_high=1e-5 [--timeout 600]

Beam: dwell per pixel x pixels, the beam-on time in seconds (the starter's Replay cost / 1e6). "Always slow"
is what the E12 control spends: the fast and the slow scan on every field. --beam-limit S: a scan that
would bring the session past S seconds is not taken; that field gets no answer and the loop goes on. The
limit is checked before every scan whose beam is known in advance (always in the replay; in a folder, the
slow scan, which has the fast scan's size). The 2.5 pp limit was named after the per-field errors had been
seen; the sweep 1.0-4.0 pp is in results/e12_seed_agreement_rule/summary.md.

Exit code: 0 when every field was measured, 3 when the session ended early (STOP, Ctrl+C or timeout).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reliable_sem.core import Dataset, Replay

from . import agreement, card, measure
from .common import now_stamps
from .evaluate import outer_folds, view_cost

FAST, SLOW = agreement.FAST, agreement.SLOW
SEEDS = agreement.SEEDS
SCAN = {FAST: "fast BSE scan", SLOW: "slow BSE scan"}
DOTS = "next: a person marks 100 dots on this field (tools/dot_check)"
SEM_SLUG = {"Helios G4 PFIB CXe": "helios_g4_pfib", "Zeiss Gemini": "zeiss_gemini", "VEGA3 XMH": "vega3_xmh"}
OTHER_CROP = 1024  # the central crop of every other-microscope image, as in scripts/other_sem_eval.py
SETS = ("heldout", "other-sem", "all")
EARLY_EXIT = 3
PAD = " " * 8
BAD_NAME = set('<>:"/\\|?*')
LOG_FIELDS = (
    "session_utc", "backend", "field", "fold", "step", "view", "scan_taken", "scan_beam_s",
    *(f"reading_seed{k}" for k in SEEDS), *(f"mode_seed{k}" for k in SEEDS), "mean", "range_pp", "tau_pp",
    "decision", "rule_decision", "answer", "reason", "beam_so_far_s", "always_slow_so_far_s", "field_seconds",
    "image", "maps", "time_utc",
)


@dataclass
class Scan:
    """One scan from a microscope: the 2-D image, the beam time it took (s; None if not known) and,
    for the log, where it came from."""

    image: np.ndarray
    beam_s: float | None = None
    source: str = ""


class Stop(Exception):
    """A microscope ends the session cleanly with this (STOP file, timeout)."""


# ------------------------------------------------------------------ replay


@dataclass
class Field:
    """A field the replay can serve: its region (as in index.json: roi, crop_yxhw, views with dwell_s),
    the outer fold whose models never saw its specimen, plain words, and the image reader."""

    region: dict
    fold: str
    about: str
    kind: str  # "heldout" or "other-sem"
    load: object  # load(view) -> 2-D image; called only by the starter's Replay, on request


class ReplayScope:
    """The simulated microscope. Each field has its own starter Replay (reliable_sem.core.Replay): an
    image is read from disk only when the loop asks for that scan, its size is checked against the
    crop, and the beam (dwell x pixels) is charged. `reads` lists what was read, in order."""

    def __init__(self, fields: dict):
        self.fields = fields
        self._replays = {}
        self.reads = []

    def beam(self, field: str, view: str) -> float:
        return view_cost(self.fields[field].region, view) / 1e6  # the Replay's charge, in seconds

    def acquire(self, field: str, view: str) -> Scan:
        if field not in self._replays:
            self._replays[field] = Replay(self.fields[field].region, self._load)
        before = self._replays[field].cost
        obs = self._replays[field].request(view)
        if obs.accumulated_cost <= before:
            raise RuntimeError(f"{field}: {view} was served twice")
        return Scan(obs.image, self.beam(field, view), f"replay {field} {view}")

    def _load(self, roi: str, view: str) -> np.ndarray:
        self.reads.append((roi, view))
        return self.fields[roi].load(view)


def heldout_fields(data) -> dict:
    """The dataset's held-out fields (data/processed: the 12 NanoLab fields), each with its outer fold."""
    ds = Dataset(data)  # index.json; images are read only on request, labels never
    out = {}
    for r in ds.regions:
        roi = r["roi"]
        out[roi] = Field(r, f"outer_{r['specimen']}", f"held-out specimen {r['specimen']}", "heldout",
                         lambda view, roi=roi: ds.image(roi, view))
    return out


def gray_crop(path: Path, side: int = OTHER_CROP) -> np.ndarray:
    """An other-microscope PNG as one grey channel (grey stored as RGB(A) is accepted), central side x
    side crop (the starter's rule, as scripts/other_sem_eval.py)."""
    from PIL import Image

    with Image.open(path) as im:
        a = np.asarray(im)
    if a.dtype != np.uint8:
        raise SystemExit(f"{path}: {a.dtype}, expected 8-bit")
    if a.ndim == 3:
        if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])):
            raise SystemExit(f"{path}: not a grey image stored as RGB(A)")
        a = a[..., 0]
    h, w = a.shape
    top, left = (h - min(side, h)) // 2, (w - min(side, w)) // 2
    return np.ascontiguousarray(a[top: top + side, left: left + side])


def other_sem_fields(manifest, images) -> dict:
    """The other microscopes' fast BSE images (results/other_sem/manifest.csv), each paired with the slow
    BSE image of the same field on the same instrument, as E12 pairs them. Only the manifest's
    acquisition columns are used; it holds no label or reference."""
    manifest, images = Path(manifest), Path(images)
    if not manifest.is_file():
        raise SystemExit(f"{manifest} not found (needed for --set other-sem)")
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["detector"] == "BSE"]
    slow = {(r["sem"], r["roi"]): r for r in rows if r["dwell_cat"] == "high"}
    out = {}
    for r in sorted((r for r in rows if r["dwell_cat"] == "low"), key=lambda r: int(r["file_id"])):
        s = slow.get((r["sem"], r["roi"]))
        if s is None:
            continue
        if r["planned_resize"] != "none" or s["planned_resize"] != "none":
            raise SystemExit(f"{manifest}: files {r['file_id']} / {s['file_id']} need a resize; not supported here")
        fid, sfid = int(r["file_id"]), int(s["file_id"])
        name = f"{SEM_SLUG[r['sem']]}_{fid}"
        region = {"roi": name, "specimen": r["specimen"], "crop_yxhw": [0, 0, OTHER_CROP, OTHER_CROP],
                  "sem_slug": SEM_SLUG[r["sem"]],
                  "views": {FAST: {"file_id": fid, "dwell_s": float(r["dwell_s"])},
                            SLOW: {"file_id": sfid, "dwell_s": float(s["dwell_s"])}}}
        files = {FAST: images / f"{fid}.png", SLOW: images / f"{sfid}.png"}
        out[name] = Field(region, f"outer_{r['specimen']}", f"{r['sem']}, {r['roi']}, files {fid} + {sfid}",
                          "other-sem", lambda view, files=files: gray_crop(files[view]))
    return out


class CachedMaps:
    """The three trainings' cached maps of a scan: for held-out fields, measure.cached_seed_maps (each
    meta.json and map checked as E4 checks them); for the other microscopes, the maps E12 used
    (cache/other_sem/<instrument>/seed<k>/<file id>.npy), checked float16, the image's size, in [0, 1].
    Read only after the loop has acquired the scan; torch is never imported."""

    def __init__(self, fields: dict, data, cache_root, other_cache):
        self.fields, self.data, self.cache_root, self.other_cache = fields, data, cache_root, Path(other_cache)
        self._folds, self._read = None, {}

    def describe(self) -> str:
        return "cached maps of the three trainings (--from-cache; no model is run)"

    def __call__(self, field: str, view: str, image) -> list:
        f = self.fields[field]
        if f.kind == "heldout":
            if f.fold not in self._read:
                if self._folds is None:
                    self._folds = {fold: (train, test) for fold, _, train, test in outer_folds(Dataset(self.data))}
                self._read[f.fold] = measure.cached_seed_maps(self.cache_root, self.data, f.fold,
                                                              *self._folds[f.fold])[0]
            return self._read[f.fold](f.region, view)
        maps = []
        for k in SEEDS:
            path = self.other_cache / f.region["sem_slug"] / f"seed{k}" / f"{f.region['views'][view]['file_id']}.npy"
            if not path.is_file():
                raise SystemExit(f"no cached map {path} (run without --from-cache to use the models)")
            p = np.load(path, allow_pickle=False)
            if p.dtype != np.float16 or p.shape != np.shape(image):
                raise SystemExit(f"{path}: {p.dtype} {p.shape}, expected float16 {np.shape(image)}")
            if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
                raise SystemExit(f"{path}: values outside [0, 1]")
            maps.append(p)
        return maps

    def close(self) -> None:
        pass


class ModelMaps:
    """The three trainings of a field's fold read each scan (measure.load_predictors, the code path of
    ours.predict). One fold's models are in memory at a time. A field the models trained on is refused."""

    def __init__(self, fold_of, runs="runs", device="cuda"):
        self.fold_of, self.runs, self.device = fold_of, runs, device
        self.fold, self.predictors = None, []

    def describe(self) -> str:
        return (f"the three trainings of the field's fold read every scan now ({Path(self.runs).as_posix()}/<fold>/"
                "seed0-2/final.pt)")

    def __call__(self, field: str, view: str, image) -> list:
        fold = self.fold_of(field)
        if fold != self.fold:
            self.close()
            self.predictors, self.fold = measure.load_predictors(self.runs, fold, self.device), fold
        for p in self.predictors:
            if field in p.training_rois:
                raise SystemExit(f"refusing: {p.path} was trained on {field}")
        return [p(image)[0] for p in self.predictors]

    def close(self) -> None:
        for p in self.predictors:
            p.close()
        self.fold, self.predictors = None, []


# ------------------------------------------------------------------ folder


def _signature(path: Path):
    """(size, modification time) of a non-empty file, or None."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns) if st.st_size > 0 else None


class FolderScope:
    """A real SEM without a programming interface. For each scan the loop asks for, it says which scan to
    take and the file name to save it as (<folder>/<field>__<view> with .tif, .tiff, .png or .npy), then
    waits. A file is used once it has stopped changing for settle_s, can be read, is a 2-D grey image (8 or
    16 bit, ours.measure.read_image_file) and, for the slow scan, has the fast scan's size. A file that was
    there before the request is used only once it is saved again. A file that fails a check is reported
    once, then the loop waits for it to be saved again. No file in timeout_s, or a file named STOP in the
    folder, ends the session (Stop). The slow file is never opened unless the loop asked for it."""

    EXTENSIONS = (".tif", ".tiff", ".png", ".npy")

    def __init__(self, folder, dwell=None, timeout_s: float = 600.0, poll_s: float = 0.5, settle_s: float = 1.0,
                 say=print, stop_name: str = "STOP"):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.dwell = dict(dwell or {})
        self.timeout_s, self.poll_s, self.settle_s, self.say = timeout_s, poll_s, settle_s, say
        self.stop_file = self.folder / stop_name
        if self.stop_file.exists():
            raise SystemExit(f"{self.stop_file.as_posix()} is there from before; delete it to start a session")
        self.shapes = {}  # field -> shape of its fast scan
        self.opened = []  # files read, in order

    def beam(self, field: str, view: str):
        shape = self.shapes.get(field)
        if view not in self.dwell or shape is None:
            return None
        return self.dwell[view] * shape[0] * shape[1]

    def _ask(self, field: str, view: str, stem: Path) -> None:
        dwell = f"dwell {self.dwell[view] * 1e6:g} microseconds per pixel" if view in self.dwell else \
            ("short dwell" if view == FAST else "long dwell")
        what = f"the {SCAN[view].replace('fast', 'FAST').replace('slow', 'SLOW')} ({view}; {dwell})"
        if view == SLOW:
            h, w = self.shapes[field]
            what += f" of the same field, at the fast scan's magnification and size ({h} x {w} px)"
        self.say(f"{PAD}please take {what}")
        self.say(f"{PAD}and save it as {stem.as_posix()}.tif (or .tiff, .png, .npy; 8- or 16-bit grey)")
        self.say(f"{PAD}waiting up to {self.timeout_s:g} s; to stop, create {self.stop_file.as_posix()} or press "
                 "Ctrl+C")

    def _check(self, path: Path, field: str, view: str):
        """(image, None) or (None, problem); None, None while the file cannot be opened yet."""
        try:
            a = measure.read_image_file(path, view)
        except measure.ImageRefused as refused:
            unreadable = "could not be read" in str(refused) or "not a plain numpy array" in str(refused)
            return None, f"{refused} ({'still being written? ' if unreadable else ''}save it again)"
        except OSError:
            return None, None  # held open by the writer
        finally:
            self.opened.append(path)
        if view == SLOW and a.shape != self.shapes[field]:
            h, w = self.shapes[field]
            return None, (f"{path.name} is {a.shape[0]} x {a.shape[1]} px, but the fast scan of {field} was {h} x "
                          f"{w} px; save the slow scan of the same field at the same size")
        return a, None

    def acquire(self, field: str, view: str) -> Scan:
        if view == SLOW and field not in self.shapes:
            raise ValueError(f"{field}: the slow scan was asked for before the fast scan")
        stem = self.folder / f"{field}__{view}"
        files = [stem.with_name(stem.name + e) for e in self.EXTENSIONS]
        before = {p: _signature(p) for p in files if _signature(p) is not None}
        self._ask(field, view, stem)
        if before:
            self.say(f"{PAD}note: {', '.join(p.name for p in before)} was there before; it is used only once saved "
                     "again")
        start = time.monotonic()
        seen, refused = {}, {}
        while True:
            now = time.monotonic()
            if self.stop_file.exists():
                raise Stop(f"{self.stop_file.as_posix()} found")
            for p in files:
                sig = _signature(p)
                if sig is None or sig == before.get(p) or sig == refused.get(p):
                    continue
                if seen.get(p, (None,))[0] != sig:
                    seen[p] = (sig, now)  # changed: wait until it has been still for settle_s
                    continue
                if now - seen[p][1] < self.settle_s:
                    continue
                image, problem = self._check(p, field, view)
                if problem:
                    self.say(f"{PAD}cannot use it: {problem}")
                    refused[p] = sig
                    continue
                if image is None:
                    continue
                if view == FAST:
                    self.shapes[field] = image.shape
                beam = self.beam(field, view)
                self.say(f"{PAD}got {p.name}: {image.shape[0]} x {image.shape[1]} px, {image.dtype.itemsize * 8}-bit")
                return Scan(image, beam, p.as_posix())
            if now - start > self.timeout_s:
                raise Stop(f"timed out after {self.timeout_s:g} s waiting for {stem.as_posix()}.*")
            time.sleep(self.poll_s)


# ------------------------------------------------------------------- loop


def _pct(values) -> str:
    return "  ".join(f"{100 * float(x):.1f}" for x in values) + " %"


def _s(x) -> str:
    return "not known" if x is None else f"{x:.2f} s"


def _over(limit, spent, beam) -> bool:
    return limit is not None and beam is not None and spent + beam > limit + 1e-9


def check_scan(scan, field: str, view: str, shape=None) -> None:
    """A scan the models can read: a 2-D 8- or 16-bit grey image with sides in measure's range and, for
    the slow scan, the fast scan's size (the fusion aligns the two by at most 32 px)."""
    a = scan.image
    if not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype not in (np.uint8, np.uint16):
        raise SystemExit(f"{field} {view}: the microscope returned {getattr(a, 'dtype', type(a))} "
                         f"{np.shape(a)}; expected a 2-D 8- or 16-bit grey image")
    if min(a.shape) < measure.MIN_SIDE or max(a.shape) > measure.MAX_SIDE:
        raise SystemExit(f"{field} {view}: {a.shape[0]} x {a.shape[1]} px; each side must be between "
                         f"{measure.MIN_SIDE} and {measure.MAX_SIDE} px")
    if shape is not None and a.shape != tuple(shape):
        raise SystemExit(f"{field}: the slow scan is {a.shape[0]} x {a.shape[1]} px, the fast scan "
                         f"{shape[0]} x {shape[1]} px")


def measure_field(scope, read, field: str, tau: float, spent_s: float, limit_s, say, steps: list) -> dict:
    """One field through the rule (ours.agreement.decide). Appends a step per scan asked for to steps
    (so a stop part-way keeps what was done) and returns the field's outcome."""
    field_beam = 0.0

    def taken(view, scan, readings, modes, d, decision, reason):
        nonlocal field_beam
        field_beam = None if field_beam is None or scan.beam_s is None else field_beam + scan.beam_s
        step = {"step": len(steps) + 1, "view": view, "taken": True, "beam_s": scan.beam_s, "readings": readings,
                "modes": modes, "range_pp": agreement.range_pp(readings), "mean": agreement.mean3(readings),
                "decision": decision, "rule_decision": "" if decision.startswith("request") else d["decision"],
                "reason": reason, "source": scan.source,
                "spent_s": None if field_beam is None else spent_s + field_beam}
        steps.append(step)
        return step

    def refused(view, beam, d, why) -> dict:
        steps.append({"step": len(steps) + 1, "view": view, "taken": False, "beam_s": beam, "readings": None,
                      "modes": None, "range_pp": None, "mean": None, "decision": "no answer",
                      "rule_decision": d["decision"] if d else "not measured", "reason": why, "source": "",
                      "spent_s": None if field_beam is None else spent_s + field_beam})
        say(f"{PAD}not taken {SCAN[view]} ({view}), beam {_s(beam)}: {why}")
        say(f"{PAD}NO ANSWER (beam limit)")
        say(f"{PAD}{DOTS}")
        return outcome(d, "no answer", "beam limit")

    def outcome(d, decision, why) -> dict:
        fast = steps[0] if steps and steps[0]["taken"] else None
        slow = steps[1] if len(steps) > 1 and steps[1]["taken"] else None
        return {"field": field, "decision": decision, "why": why,
                "answer": d["final_estimate"] if decision == "accept" else None,
                "rule_decision": d["decision"] if d else "not measured", "estimate": d["final_estimate"] if d else None,
                "fast_fractions": fast["readings"] if fast else None, "fast_modes": fast["modes"] if fast else None,
                "fast_range_pp": d["fast_range_pp"] if d else None,
                "fused_fractions": slow["readings"] if slow else None, "fused_modes": slow["modes"] if slow else None,
                "fused_range_pp": d["fused_range_pp"] if d else None, "slow_scan": slow is not None,
                "beam_s": field_beam, "steps": steps}

    beam = scope.beam(field, FAST)
    if _over(limit_s, spent_s, beam):
        return refused(FAST, beam, None, f"the session would reach {spent_s + beam:.2f} s, past the "
                                         f"{limit_s:g} s limit")
    fast = scope.acquire(field, FAST)
    check_scan(fast, field, FAST)
    fast_maps = read(field, FAST, fast.image)
    fr = [agreement.fast_fraction(m) for m in fast_maps]
    readings = [f for f, _ in fr]
    d = agreement.decide(readings, None, tau)
    said = card.range_words(d["fast_range_pp"], tau)
    h, w = np.shape(fast.image)
    say(f"{PAD}asked for {SCAN[FAST]} ({FAST}): got {h} x {w} px, beam {_s(fast.beam_s)}")
    say(f"{PAD}readings  {_pct(readings)}   {said}")
    if d["accepted"]:
        taken(FAST, fast, readings, [m for _, m in fr], d, "accept", f"{said}; accepted the mean")
        say(f"{PAD}ACCEPT    {100 * d['final_estimate']:.1f} % (mean of the three readings)")
        return outcome(d, "accept", "the readings agree")
    taken(FAST, fast, readings, [m for _, m in fr], d, f"request {SLOW}", f"{said}; asked for {SLOW}")
    beam = scope.beam(field, SLOW)
    spent_now = spent_s + (field_beam or 0.0)
    if _over(limit_s, spent_now, beam):  # no slow image: decide() abstains at step 1 (abstain_no_slow_image)
        return refused(SLOW, beam, d, f"the session would reach {spent_now + beam:.2f} s, past the "
                                      f"{limit_s:g} s limit")
    slow = scope.acquire(field, SLOW)
    check_scan(slow, field, SLOW, np.shape(fast.image))
    fused = [agreement.fused_fraction(f, s) for f, s in zip(fast_maps, read(field, SLOW, slow.image))]
    fused_readings = [f for f, _ in fused]
    d = agreement.decide(readings, fused_readings, tau)
    said = card.range_words(d["fused_range_pp"], tau)
    say(f"{PAD}asked for {SCAN[SLOW]} ({SLOW}): got {h} x {w} px, beam {_s(slow.beam_s)}")
    say(f"{PAD}fused     {_pct(fused_readings)}   {said}")
    if d["accepted"]:
        taken(SLOW, slow, fused_readings, [m for _, m in fused], d, "accept", f"fused {said}; accepted the mean")
        say(f"{PAD}ACCEPT    {100 * d['final_estimate']:.1f} % (mean of the three fused readings)")
        return outcome(d, "accept", "the fused readings agree")
    taken(SLOW, slow, fused_readings, [m for _, m in fused], d, "no answer", f"fused {said}; no answer")
    say(f"{PAD}NO ANSWER (the fused readings still disagree)")
    say(f"{PAD}{DOTS}")
    return outcome(d, "no answer", "the fused readings still disagree")


def stopped(field: str, steps: list, why: str, spent_s) -> dict:
    """The outcome of a field the session ended in: what was done is kept, and the scan being waited for
    is logged as not taken. spent_s: the session's beam before this field (None if not known)."""
    view = SLOW if steps and steps[-1]["decision"] == f"request {SLOW}" else FAST
    beams = [s["beam_s"] for s in steps if s["taken"]]
    beam = None if any(b is None for b in beams) else float(sum(beams))
    steps.append({"step": len(steps) + 1, "view": view, "taken": False, "beam_s": None, "readings": None,
                  "modes": None, "range_pp": None, "mean": None, "decision": "no answer", "rule_decision": "stopped",
                  "reason": f"session ended while waiting for the {SCAN[view]}: {why}", "source": "",
                  "spent_s": None if spent_s is None or beam is None else spent_s + beam})
    fast = steps[0] if steps[0]["taken"] else None
    return {"field": field, "decision": "no answer", "why": f"session ended: {why}", "answer": None,
            "rule_decision": "stopped", "estimate": None, "fast_fractions": fast["readings"] if fast else None,
            "fast_modes": fast["modes"] if fast else None, "fast_range_pp": fast["range_pp"] if fast else None,
            "fused_fractions": None, "fused_modes": None, "fused_range_pp": None, "slow_scan": False,
            "beam_s": beam, "steps": steps}


class LogWriter:
    """The CSV log: one row per scan asked for, written and flushed field by field."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=list(LOG_FIELDS), lineterminator="\n")
        self._w.writeheader()
        self.rows = 0

    def write(self, rows: list) -> None:
        self._w.writerows(rows)
        self._f.flush()
        self.rows += len(rows)

    def close(self) -> None:
        self._f.close()


def _r6(x):
    return None if x is None else round(float(x), 6)


def field_rows(res: dict, common: dict, tau: float) -> list:
    rows = []
    for i, s in enumerate(res["steps"]):
        last = i == len(res["steps"]) - 1
        reads, modes = s["readings"] or [None] * len(SEEDS), s["modes"] or [None] * len(SEEDS)
        rows.append({**common, "field": res["field"], "fold": res["fold"], "step": s["step"], "view": s["view"],
                     "scan_taken": s["taken"], "scan_beam_s": _r6(s["beam_s"]),
                     **{f"reading_seed{k}": r for k, r in zip(SEEDS, reads)},
                     **{f"mode_seed{k}": m for k, m in zip(SEEDS, modes)},
                     "mean": s["mean"], "range_pp": s["range_pp"], "tau_pp": tau, "decision": s["decision"],
                     "rule_decision": s["rule_decision"], "answer": res["answer"] if last else None,
                     "reason": s["reason"], "beam_so_far_s": _r6(s["spent_s"]),
                     "always_slow_so_far_s": _r6(res["always_slow_so_far_s"]) if last else None,
                     "field_seconds": round(res["seconds"], 3) if last else None, "image": s["source"],
                     "time_utc": now_stamps()["utc"]})
    return rows


def run_session(scope, read, fields, *, fold_of, tau: float = agreement.NAMED_TAU, beam_limit_s=None, log=None,
                backend: str = "", maps: str = "", header=(), about=None, say=print) -> dict:
    """The loop over fields, in order: prints a running log, writes the CSV log (if log) field by field and
    ends with a short total. A Stop from the microscope or Ctrl+C ends the session cleanly after the field
    in progress is logged. read(field, view, image) -> the three trainings' maps of a scan."""
    fields = list(fields)
    for line in header:
        say(line)
    writer = LogWriter(log) if log else None
    if writer:
        say(f"log: {writer.path.as_posix()}")
    common = {"session_utc": now_stamps()["utc"], "backend": backend, "maps": maps}
    results, ended = [], None
    spent = fast_sum = always = 0.0
    beam_known = always_known = True
    width = len(str(len(fields)))
    try:
        for i, field in enumerate(fields, 1):
            say("")
            say(f"[{i:>{width}}/{len(fields)}] {field}" + (f"  ({about(field)})" if about else ""))
            steps, t0 = [], time.perf_counter()
            try:
                res = measure_field(scope, read, field, tau, spent, beam_limit_s, say, steps)
            except (Stop, KeyboardInterrupt) as stop:
                ended = str(stop) if isinstance(stop, Stop) else "stopped with Ctrl+C"
                res = stopped(field, steps, ended, spent if beam_known else None)
                say(f"{PAD}STOPPED   {ended}")
            res["fold"], res["seconds"] = fold_of(field), time.perf_counter() - t0
            if res["beam_s"] is None:
                beam_known = False
            else:
                spent += res["beam_s"]
            fast = next((s for s in res["steps"] if s["taken"] and s["view"] == FAST), None)
            res["always_slow_s"] = None
            if fast is not None:
                slow_beam = scope.beam(field, SLOW)
                if fast["beam_s"] is None or slow_beam is None:
                    always_known = False
                else:
                    fast_sum += fast["beam_s"]
                    always += fast["beam_s"] + slow_beam
                    res["always_slow_s"] = fast["beam_s"] + slow_beam
            res["beam_so_far_s"] = spent if beam_known else None
            res["always_slow_so_far_s"] = always if always_known else None
            say(f"{PAD}beam so far {_s(res['beam_so_far_s'])}, always slow {_s(res['always_slow_so_far_s'])}; "
                f"field took {res['seconds']:.1f} s")
            if writer:
                writer.write(field_rows(res, common, tau))
            results.append(res)
            if ended:
                break
    finally:
        if writer:
            writer.close()
    out = totals(results, fields, spent if beam_known else None, fast_sum if always_known else None,
                 always if always_known else None, ended)
    out["log"] = writer.path if writer else None
    out["log_rows"] = writer.rows if writer else 0
    if writer:
        out["lines"].append(f"wrote {writer.path.as_posix()} ({writer.rows} rows)")
    say("")
    for line in out["lines"]:
        say(line)
    return out


def totals(results: list, fields: list, beam, fast_sum, always, ended) -> dict:
    acc = [r for r in results if r["decision"] == "accept"]
    acc1 = sum(not r["slow_scan"] for r in acc)
    none = [r for r in results if r["decision"] != "accept"]
    slow = sum(r["slow_scan"] for r in results)
    answers = "1 answer" if len(acc) == 1 else f"{len(acc)} answers"
    lines = [f"done: {len(results)} of {len(fields)} fields; {answers} ({acc1} at the fast scan, "
             f"{len(acc) - acc1} after the slow scan); {len(none)} without an answer"]
    lines.append(f"slow scans taken: {slow} of {len(results)} fields")
    x_fast = x_always = None
    if beam is not None and fast_sum:
        x_fast = beam / fast_sum
        text = f"beam: {beam:.2f} s = {x_fast:.2f} x the fast scans"
        if always:
            x_always = always / fast_sum
            text += f"; always slow: {always:.2f} s = {x_always:.2f} x; this run used {100 * beam / always:.0f} % of it"
        lines.append(text)
    else:
        lines.append("beam: not known (give the dwell of both scans)")
    if none:
        lines.append("without an answer: " + "; ".join(f"{r['field']} ({r['why']})" for r in none))
        lines.append(f"{DOTS.replace('this field', 'each of them')}")
    rest = fields[len(results):]
    if ended:
        lines.append(f"ended early: {ended}" + (f"; not measured: {' '.join(rest)} (run again with --fields "
                                                f"{' '.join(rest)})" if rest else ""))
    return {"fields": results, "n": len(fields), "measured": len(results), "accepted": len(acc),
            "accepted_fast": acc1, "accepted_slow": len(acc) - acc1, "no_answer": len(none), "slow_scans": slow,
            "beam_s": beam, "fast_s": fast_sum, "always_slow_s": always, "beam_x_fast": x_fast,
            "always_x_fast": x_always, "ended": ended, "not_measured": rest, "lines": lines}


def rule_lines(tau: float) -> list:
    note = measure.TAU_NOTE.format(tau=tau)
    return [f"rule: E12 (ours.agreement), limit {tau:g} pp. Three trainings read the fast BSE scan; if max - min of "
            "their readings is within the limit, accept the mean;",
            "      otherwise ask for the slow BSE scan, fuse it per training and test again: accept, or no answer.",
            f"      {note[0].upper()}{note[1:]}.",
            "beam: dwell x pixels, in seconds; always slow = the fast and the slow scan on every field (the E12 "
            "control). Labels are never read."]


def check_names(fields) -> None:
    if not fields:
        raise SystemExit("no fields to measure")
    if len(set(fields)) != len(fields):
        raise SystemExit("--fields: a field is named twice")
    bad = [f for f in fields if not f or f.strip() != f or set(f) & BAD_NAME or f in (".", "..")]
    if bad:
        raise SystemExit(f"--fields {bad}: a field name is used in file names; no spaces at the ends and none of "
                         f"{''.join(sorted(BAD_NAME))}")


def run(scope, fields, fold: str, *, tau: float = agreement.NAMED_TAU, beam_limit_s=None, log=None, runs="runs",
        device: str = "cuda", say=print) -> dict:
    """Your own microscope (any object with beam(field, view) and acquire(field, view) -> Scan): the three
    trainings of fold (e.g. outer_AsCast) read its scans. Returns the session totals; log: a CSV path."""
    if not str(fold).startswith("outer_"):
        raise SystemExit(f"fold {fold}: use an outer fold, e.g. outer_AsCast (its models never saw that specimen)")
    check_names(list(fields))
    read = ModelMaps(lambda field: fold, runs, device)
    try:
        return run_session(scope, read, fields, fold_of=lambda field: fold, tau=tau, beam_limit_s=beam_limit_s,
                           log=log, backend=type(scope).__name__, maps=read.describe(), say=say,
                           header=[f"closed loop on {type(scope).__name__}; models {fold}", *rule_lines(tau)])
    finally:
        read.close()


# --------------------------------------------------------------------- cli


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ours.loop", description=__doc__.split("\n\n")[0])
    ap.add_argument("--folder", help="a real SEM without a programming interface: the folder its scans are saved to")
    ap.add_argument("--fields", nargs="+", help="fields, in order. Replay: names from the set (default: the whole "
                                                "--set); folder: names you choose (required)")
    ap.add_argument("--set", choices=SETS, default=None,
                    help="replay: heldout (default; the 12 held-out fields), other-sem (the 35 fast BSE images of "
                         "three other microscopes) or all")
    ap.add_argument("--from-cache", action="store_true",
                    help="replay: use the cached maps instead of running the models (torch is not imported)")
    ap.add_argument("--fold", help="folder: the models to use, e.g. outer_AsCast (the replay uses each field's own "
                                   "outer fold)")
    ap.add_argument("--dwell", nargs="+", default=[], metavar="VIEW=SECONDS",
                    help="folder: dwell per pixel of bse_low and bse_high, to report and limit the beam")
    ap.add_argument("--timeout", type=float, default=None, help="folder: seconds to wait for a file (default 600)")
    ap.add_argument("--poll", type=float, default=None, help="folder: seconds between looks at the folder (0.5)")
    ap.add_argument("--settle", type=float, default=None,
                    help="folder: a file is used once it has not changed for this many seconds (1.0)")
    ap.add_argument("--tau", type=float, default=agreement.NAMED_TAU,
                    help=f"largest range (max - min) of the three readings accepted, pp (default "
                         f"{agreement.NAMED_TAU:g})")
    ap.add_argument("--beam-limit", type=float, default=None, metavar="SECONDS",
                    help="total beam for the session; a scan that would go past it is not taken")
    ap.add_argument("--out", default="results/loop", help="folder of the CSV log")
    ap.add_argument("--log", help="CSV log path (default <out>/loop_<replay|folder>_<UTC time>.csv; overwritten)")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--cache-root", default="cache/probs")
    ap.add_argument("--other-cache", default="cache/other_sem")
    ap.add_argument("--manifest", default="results/other_sem/manifest.csv")
    ap.add_argument("--other-images", default="data/other_sem/raw/Images")
    ap.add_argument("--runs", default="runs", help="where <fold>/seed<k>/final.pt is")
    ap.add_argument("--device", default="cuda", help="cuda if available, else cpu")
    return ap.parse_args(argv)


def replay_catalogue(a) -> dict:
    wanted = set(a.fields or [])
    kinds = {"heldout": ("heldout",), "other-sem": ("other-sem",), "all": ("heldout", "other-sem")}[a.set or "heldout"]
    out = heldout_fields(a.data) if "heldout" in kinds or wanted else {}
    if "other-sem" in kinds or (wanted - set(out)):
        out.update(other_sem_fields(a.manifest, a.other_images))
    if not a.fields:
        a.fields = [f for f, x in out.items() if x.kind in kinds]
    unknown = [f for f in a.fields if f not in out]
    if unknown:
        raise SystemExit(f"unknown field(s) {unknown}; fields: {', '.join(out)}")
    return out


def check_options(a) -> None:
    if not (np.isfinite(a.tau) and a.tau >= 0):
        raise SystemExit(f"--tau {a.tau}: a range in pp, 0 or more")
    if a.beam_limit is not None and not (np.isfinite(a.beam_limit) and a.beam_limit > 0):
        raise SystemExit(f"--beam-limit {a.beam_limit}: seconds of beam, more than 0")
    if a.folder:
        if a.from_cache or a.set:
            raise SystemExit("--from-cache and --set are for the replay; a folder's scans are read by the models")
        if not a.fields:
            raise SystemExit("--fields is required with --folder: name the fields in the order you will scan them")
        if not (a.fold or "").startswith("outer_"):
            raise SystemExit("--fold is required with --folder, an outer fold, e.g. outer_AsCast")
        for name, value in (("--timeout", a.timeout), ("--poll", a.poll), ("--settle", a.settle)):
            if value is not None and not (np.isfinite(value) and value > 0):
                raise SystemExit(f"{name} {value}: seconds, more than 0")
    else:
        given = [n for n, v in (("--fold", a.fold), ("--dwell", a.dwell), ("--timeout", a.timeout),
                                ("--poll", a.poll), ("--settle", a.settle)) if v]
        if given:
            raise SystemExit(f"{', '.join(given)}: only with --folder; the replay uses each field's own outer fold, "
                             "dwell and saved images")
    if a.fields:
        check_names(a.fields)


def main(argv=None) -> int:
    a = parse_args(argv)
    check_options(a)
    backend = "folder" if a.folder else "replay"
    log = Path(a.log) if a.log else Path(a.out) / f"loop_{backend}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.csv"
    if a.folder:
        dwell = measure.parse_dwell(a.dwell, (FAST, SLOW))
        scope = FolderScope(a.folder, dwell, 600.0 if a.timeout is None else a.timeout,
                            0.5 if a.poll is None else a.poll, 1.0 if a.settle is None else a.settle)
        read = ModelMaps(lambda field: a.fold, a.runs, a.device)
        about, fold_of = None, (lambda field: a.fold)
        where = (f"closed loop on a real SEM through the folder {Path(a.folder).as_posix()}: {len(a.fields)} fields, "
                 f"models {a.fold}")
        if a.beam_limit is not None and not dwell:
            raise SystemExit("--beam-limit needs --dwell bse_low=SECONDS bse_high=SECONDS: the beam is dwell x pixels")
    else:
        fields = replay_catalogue(a)
        scope = ReplayScope(fields)
        fold_of = lambda field: fields[field].fold  # noqa: E731
        about = lambda field: f"{fields[field].about}; models {fields[field].fold}"  # noqa: E731
        read = (CachedMaps(fields, a.data, a.cache_root, a.other_cache) if a.from_cache
                else ModelMaps(fold_of, a.runs, a.device))
        where = (f"closed loop on the simulated microscope (saved images, served one at a time through the starter's "
                 f"Replay, only when the loop asks): {len(a.fields)} fields")
    try:
        out = run_session(scope, read, a.fields, fold_of=fold_of, tau=a.tau, beam_limit_s=a.beam_limit, log=log,
                          backend=backend, maps=read.describe(), about=about,
                          header=[where, f"maps: {read.describe()}", *rule_lines(a.tau)]
                          + ([f"beam limit: {a.beam_limit:g} s for the session"] if a.beam_limit else []))
    finally:
        read.close()
    return EARLY_EXIT if out["ended"] else 0


if __name__ == "__main__":
    sys.exit(main())
